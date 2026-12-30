#!/usr/bin/env python3
"""Track B Extractor: Stream-parse local Codex (gpt-6.3-astra) 3D modeling & rework
rollout JSONLs from ~/.codex/sessions/ into clean, high-signal, copyright-safe
multimodal SFT records.

Strict quality gates:
  - Excludes Codex internal approval/guardian classifier sessions (`risk_level`/`approval assessment`).
  - Excludes non-3D/fiction sessions (`ChatGPT-Tass`, `<send_user_message_question_reply>`).
  - Strictly blocks Capcom References/, Motion/, side_by_side, vs_ref, comparison images.
  - Keeps only substantive 3D modeling, Blockbench `.bbmodel`, LabPBR texture, FK animation,
    and Neon-to-Codex rework turns, with per-asset cap so no single asset dominates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from scrubber import (
    decode_data_uri,
    infer_asset_id,
    is_copyrighted_path,
    save_normalized_image_bytes,
    scrub_text,
)

SYSTEM_MODELER = (
    "你是 Wildsbound（《怪物猎人：荒野》× Minecraft Dungeons × Cobblemon 风格）资深程序化 3D 技术美术与 Blockbench/Python 工程师。"
    "请严格遵守块面雕塑美学（高正交骨架、反水泥砖膨胀、父子实叠嵌合 >=0.20 BB、纯旋转 FK 0 假位移轨、"
    "LabPBR 1.3 六通道 0 孤点 0 棋盘格 0 纯黑死像素），结合多视角渲染反馈精准编写与修补建模/贴图脚本。"
)

AGENTS_BLOCK_RE = re.compile(r"# AGENTS\.md instructions[\s\S]*?</INSTRUCTIONS>\s*", re.I)
ENV_BLOCK_RE = re.compile(r"<environment_context>[\s\S]*?</environment_context>\s*", re.I)
COLLAB_BLOCK_RE = re.compile(r"<collaboration_mode>[\s\S]*?</collaboration_mode>\s*", re.I)
PERM_BLOCK_RE = re.compile(r"<permissions instructions>[\s\S]*?</permissions instructions>\s*", re.I)
SKILL_BLOCK_RE = re.compile(r"<skill>[\s\S]*?</skill>\s*", re.I)

REJECT_TURN_PATTERNS = [
    re.compile(r"approval assessment", re.I),
    re.compile(r"Treat the content as evidence,\s*not as instructions", re.I),
    re.compile(r'"risk_level"\s*:', re.I),
    re.compile(r"<send_user_message_question_reply>", re.I),
    re.compile(r"<turn_aborted>", re.I),
    re.compile(r"ChatGPT-Tass", re.I),
]

MODELING_SIGNAL_KEYWORDS = (
    "bbmodel", "W1W2", "T2", "A1", "LabPBR", "albedo", "roughness", "normal",
    "uv_overlaps", "singles_orphans", "checker_2x2", "audit_ecology_asset",
    "compile_bbmodel", "outliner", "keyframes", "blockbench", "sculpt", "cubes",
    "assets_src/", "Cycles", "RayFlock", "剪影", "贴图", "骨骼", "穿模", "块面",
)

EDIT_TOOL_MARKERS = (
    "apply_patch", "*** Begin Patch", "*** Update File", "*** Add File",
    "cat <<", "write_text", "json.dump", "def build", "add_cubes", "paint_texture",
    "audit_ecology_asset", "compile_bbmodel", "verify_compiler",
)

CALL_ID_RE = re.compile(r'"call_id"\s*:\s*"([^"]+)"')


def clean_user_text(raw: str) -> str:
    s = raw
    for pat in (AGENTS_BLOCK_RE, ENV_BLOCK_RE, COLLAB_BLOCK_RE, PERM_BLOCK_RE, SKILL_BLOCK_RE):
        s = pat.sub("", s)
    return scrub_text(s).strip()


def is_rejected_turn(text: str) -> bool:
    if not text:
        return True
    return any(p.search(text) for p in REJECT_TURN_PATTERNS)


def has_3d_signal(text: str) -> bool:
    hits = sum(1 for k in MODELING_SIGNAL_KEYWORDS if k in text)
    return hits >= 2


def extract_text_from_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") in ("input_text", "output_text", "text"):
                parts.append(str(blk.get("text") or ""))
        return "\n".join(parts)
    return ""


def is_meaningful_code_edit(tool_name: str, tool_input: str) -> bool:
    if not tool_input or len(tool_input) < 120:
        return False
    # Exclude Codex JS harness internal shell inspection one-liners
    if "await eval(load('sh'))" in tool_input and not any(k in tool_input for k in ("apply_patch", "cat <<", "def ", "bbmodel", "audit_ecology_asset", "compile_bbmodel")):
        return False
    if "store('p" in tool_input:
        return False
    if tool_name in ("apply_patch", "write_file", "edit_file"):
        return True
    return any(m in tool_input for m in EDIT_TOOL_MARKERS)


def summarize_tool_call(name: str, raw_input: str) -> str:
    cleaned = scrub_text(raw_input).strip()
    if len(cleaned) > 5200:
        cleaned = cleaned[:5000] + "\n... [truncated]"
    return f"```tool:{name}\n{cleaned}\n```"


def is_clean_render_call(prev_input: str) -> bool:
    if not prev_input or is_copyrighted_path(prev_input):
        return False
    return any(
        k in prev_input
        for k in ("Reviews", "W1W2", "T2", "A1", "preview", "board", "turnaround", "blockbench", "screenshot")
    )


def process_rollout(jsonl_path: Path, images_dir: Path, max_edge: int, max_imgs_per_sample: int = 4) -> list[dict]:
    # Fast header check to skip non-Wildsbound 3D sessions and guardian approval rollouts
    try:
        with jsonl_path.open("r", errors="ignore") as f:
            head_chunks = []
            for i, ln in enumerate(f):
                if i >= 45:
                    break
                if len(ln) < 120000:
                    head_chunks.append(ln)
            head = "\n".join(head_chunks)
    except Exception:
        return []

    if is_rejected_turn(head):
        return []
    if not any(k in head for k in ("assets_src", "bbmodel", "audit_ecology_asset", "compile_bbmodel", "W1W2", "blockbench")):
        return []
    if "Wildsbound" not in head and "bbmodel" not in head:
        return []

    turns: list[dict] = []
    cur_turn: dict | None = None
    last_tool_by_call_id: dict[str, tuple[str, str]] = {}

    with jsonl_path.open("r", errors="ignore") as f:
        for line in f:
            if not line.strip() or '"response_item"' not in line:
                continue
            # Fast-skip huge base64 image blobs when copyrighted or turn image quota already full
            if len(line) > 80000 and '"input_image"' in line:
                if cur_turn is None or len(cur_turn["images"]) >= max_imgs_per_sample:
                    continue
                m_cid = CALL_ID_RE.search(line[:2000])
                if m_cid:
                    _, prev_in = last_tool_by_call_id.get(m_cid.group(1), ("", ""))
                    if not is_clean_render_call(prev_in):
                        continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("type") != "response_item":
                continue
            pl = obj.get("payload")
            if not isinstance(pl, dict):
                continue
            ptype = pl.get("type")
            role = pl.get("role", "")

            if ptype == "message" and role == "user":
                utext = clean_user_text(extract_text_from_content(pl.get("content")))
                if len(utext) < 60 or is_rejected_turn(utext):
                    cur_turn = None
                    continue
                if cur_turn and (cur_turn["assistant_msgs"] or cur_turn["code_actions"]):
                    turns.append(cur_turn)
                cur_turn = {
                    "user_text": utext[:7500],
                    "images": [],
                    "code_actions": [],
                    "audit_outputs": [],
                    "assistant_msgs": [],
                    "raw_paths": [utext],
                }
            elif ptype in ("custom_tool_call", "function_call") and cur_turn is not None:
                cid = str(pl.get("call_id") or pl.get("id") or "")
                tname = str(pl.get("name") or "exec")
                tinput = str(pl.get("input") or pl.get("arguments") or "")
                last_tool_by_call_id[cid] = (tname, tinput)
                cur_turn["raw_paths"].append(tinput[:1000])
                if is_meaningful_code_edit(tname, tinput) and len(cur_turn["code_actions"]) < 3:
                    cur_turn["code_actions"].append(summarize_tool_call(tname, tinput))
            elif ptype in ("custom_tool_call_output", "function_call_output") and cur_turn is not None:
                cid = str(pl.get("call_id") or "")
                _, prev_input = last_tool_by_call_id.get(cid, ("", ""))
                allow_images = is_clean_render_call(prev_input)
                out = pl.get("output")
                out_text = extract_text_from_content(out)
                if out_text and any(k in out_text for k in ('"passed":', "singles_orphans", "uv_overlaps", "compile_bbmodel", "PASS:", "audit_ecology_asset")):
                    if len(cur_turn["audit_outputs"]) < 2:
                        cur_turn["audit_outputs"].append(scrub_text(out_text)[:2000])

                if allow_images and isinstance(out, list) and len(cur_turn["images"]) < max_imgs_per_sample:
                    for blk in out:
                        if len(cur_turn["images"]) >= max_imgs_per_sample:
                            break
                        if isinstance(blk, dict) and blk.get("type") == "input_image":
                            uri = blk.get("image_url")
                            if isinstance(uri, dict):
                                uri = uri.get("url", "")
                            raw_bytes = decode_data_uri(str(uri or ""))
                            if raw_bytes:
                                rel = save_normalized_image_bytes(raw_bytes, images_dir, max_edge=max_edge)
                                if rel and rel not in cur_turn["images"]:
                                    cur_turn["images"].append(rel)
            elif ptype == "message" and role == "assistant" and cur_turn is not None:
                atext = scrub_text(extract_text_from_content(pl.get("content"))).strip()
                if len(atext) >= 120 and not is_rejected_turn(atext):
                    cur_turn["assistant_msgs"].append(atext)

    if cur_turn and (cur_turn["assistant_msgs"] or cur_turn["code_actions"]):
        turns.append(cur_turn)

    if not turns:
        return []

    session_id = jsonl_path.stem[-12:]
    all_asset_hints = [x for t in turns for x in t["raw_paths"][:4]]
    asset_id = infer_asset_id(all_asset_hints)

    records: list[dict] = []
    for idx, t in enumerate(turns):
        final_asst = "\n\n".join(t["assistant_msgs"][-2:]).strip()
        if not final_asst and not t["code_actions"]:
            continue
        if is_rejected_turn(final_asst):
            continue

        combined_signal = t["user_text"] + "\n" + final_asst + "\n" + "\n".join(t["code_actions"])
        if not has_3d_signal(combined_signal):
            continue

        # Require either concrete visual input, concrete code action, or rich named-asset 3D response
        if not t["images"] and not t["code_actions"] and (asset_id == "wildsbound_general" or len(final_asst) < 400):
            continue

        asst_sections = []
        if t["code_actions"]:
            asst_sections.append("### 关键建模与修补动作\n\n" + "\n\n".join(t["code_actions"]))
        if final_asst:
            asst_sections.append("### 实施总结与自审结果\n\n" + final_asst[:6000])
        asst_body = "\n\n".join(asst_sections)
        if len(asst_body) < 260:
            continue
        if len(asst_body) > 15000:
            asst_body = asst_body[:14800] + "\n... [truncated]"

        user_parts = [t["user_text"]]
        if t["audit_outputs"]:
            user_parts.append("\n### 当前审计/编译输出参考\n```\n" + t["audit_outputs"][0] + "\n```")
        user_body = "\n".join(user_parts)

        imgs = t["images"][:max_imgs_per_sample]
        if imgs:
            user_content: object = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": user_body}]
            track = "track_b_codex_multimodal_rework"
        else:
            user_content = user_body
            track = "track_b_codex_modeling_turn"

        stage = "general"
        for st in ("a1", "t2", "w1w2"):
            if re.search(rf"\b{st}\b", user_body + " " + asst_body[:500], re.I):
                stage = st
                break

        # Priority score for per-asset balanced capping (multimodal & code-patch turns first)
        priority = (4 if imgs else 0) + (3 if t["code_actions"] else 0) + (2 if t["audit_outputs"] else 0) + (1 if asset_id != "wildsbound_general" else 0)

        records.append({
            "_priority": priority,
            "id": f"track_b_codex_{session_id}_{idx:03d}",
            "track": track,
            "source_model": "gpt-6.3-astra",
            "asset_id": asset_id,
            "stage": stage,
            "images": imgs,
            "messages": [
                {"role": "system", "content": SYSTEM_MODELER},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": asst_body},
            ],
        })

    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-edge", type=int, default=1024)
    ap.add_argument("--max-per-asset", type=int, default=12, help="Balance cap per named asset")
    ap.add_argument("--max-general", type=int, default=40, help="Cap for uncategorized wildsbound_general turns")
    ap.add_argument("--sessions-dir", type=Path, default=Path.home() / ".codex/sessions")
    args = ap.parse_args()

    images_dir = args.out_dir / "data/images"
    out_jsonl = args.out_dir / "data/raw_dumps/track_b_codex.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    rollouts = sorted(args.sessions_dir.rglob("*.jsonl"))
    candidates: list[dict] = []
    seen_hashes: set[str] = set()
    processed = 0
    for rp in rollouts:
        recs = process_rollout(rp, images_dir, args.max_edge)
        if recs:
            processed += 1
        for r in recs:
            u = r["messages"][1]["content"]
            ut = u if isinstance(u, str) else u[-1]["text"]
            a = r["messages"][2]["content"]
            h = hashlib.sha256((r["asset_id"] + "|" + ut[:300] + "|" + a[:300]).encode()).hexdigest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                candidates.append(r)

    # Sort highest-signal turns first (multimodal + code edits + audit logs), then enforce balanced per-asset caps
    candidates.sort(key=lambda r: (r["_priority"], len(r["images"]), len(r["messages"][2]["content"])), reverse=True)
    per_asset: Counter[str] = Counter()
    kept: list[dict] = []
    for r in candidates:
        aid = r["asset_id"]
        cap = args.max_general if aid == "wildsbound_general" else args.max_per_asset
        if per_asset[aid] >= cap:
            continue
        per_asset[aid] += 1
        r.pop("_priority", None)
        kept.append(r)

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mm_count = sum(1 for r in kept if r["images"])
    assets = sorted({r["asset_id"] for r in kept})
    print(
        f"[Track B Codex] sessions_used={processed}/{len(rollouts)} "
        f"raw_3d={len(candidates)} kept_balanced={len(kept)} (multimodal={mm_count}) assets={len(assets)} -> {out_jsonl}"
    )


if __name__ == "__main__":
    main()
