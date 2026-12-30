#!/usr/bin/env python3
"""Track A Extractor: Dump Gemini Neon multimodal visual audits & rework dispatches
from local Antigravity transcripts (~/.gemini/antigravity/brain/).

Upgrades:
  - Captures full Art Director reports sent via `send_message(Message=...)` in QA subagents
    (eliminating 1-line "Completed review and sent report to caller" stubs).
  - Keeps pending clean Review PNGs across up to 3 tool-check turns until the substantive
    critique or Codex rework dispatch arrives (eliminating mid-turn teaser stubs).
  - Strictly excludes Capcom References/, Motion/, side_by_side, vs_ref, comparison boards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from scrubber import (
    infer_asset_id,
    is_copyrighted_path,
    save_normalized_image_file,
    scrub_text,
)

SYSTEM_VISUAL_CRITIC = (
    "你是 Wildsbound（《怪物猎人：荒野》× Minecraft Dungeons × Cobblemon 风格）资深 3D 资产美术总监与技术审校专家。"
    "请严格基于提供的多视角 Cycles / Blockbench 渲染审校板进行客观、精准的几何、比例、剪影、表情神韵与 LabPBR 像素贴图审校，"
    "按 10 分制诚实评分，明确给出 PASS 或 REWORK 判定，并按 P0/P1 优先级列出可直接落地的坐标/骨骼/贴图修改清单。"
)

STUB_PATTERNS = [
    re.compile(r"sent the (?:full|verdict|text-only|complete|independent).{0,60}(?:caller|parent) agent", re.I),
    re.compile(r"已将完整(?:审校|审阅)报告发送给", re.I),
    re.compile(r"我先补跑一遍.{0,80}(?:马上|稍后)把完整", re.I),
]

QUALITY_KEYWORDS = (
    "/10", "PASS", "REWORK", "P0", "P1", "剪影", "穿模", "贴图", "比例",
    "W1W2", "T2", "A1", "SEAL", "评分", "silhouette", "proportion", "albedo", "uv_overlaps",
)


def strip_json_quotes(val: object) -> str:
    s = str(val or "").strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return json.loads(s)
        except Exception:
            return s[1:-1]
    return s


def is_stub_reply(text: str) -> bool:
    if len(text) < 300:
        return True
    if len(text) < 700 and any(p.search(text) for p in STUB_PATTERNS):
        return True
    return False


def extract_codex_rework_brief(cmd: str) -> str:
    if "codex exec" not in cmd:
        return ""
    m_here = re.search(r"<<\s*'?([A-Za-z0-9_]+)'?\s*\n([\s\S]+?)\n\1\b", cmd)
    if m_here and len(m_here.group(2).strip()) >= 160:
        return m_here.group(2).strip()
    candidates = re.findall(r"'([^']{200,})'", cmd) + re.findall(r'"([^"]{200,})"', cmd)
    for c in reversed(candidates):
        if any(k in c for k in ("W1W2", "T2", "A1", "P0", "P1", "REWORK", "bbmodel", "audit", "Reviews")):
            return c.strip()
    return ""


def infer_stage(paths: list[str], text: str) -> str:
    blob = " ".join(paths) + "\n" + text[:800]
    for st in ("A1", "T2", "W1W2"):
        if re.search(rf"\b{st}\b", blob, re.I):
            return st.lower()
    return "review"


def process_conversation(transcript_path: Path, images_dir: Path, max_edge: int) -> list[dict]:
    records: list[dict] = []
    cid = transcript_path.parents[2].name
    full_path = transcript_path.parent / "transcript_full.jsonl"
    src_path = full_path if full_path.exists() else transcript_path

    try:
        compact = transcript_path.read_text(errors="ignore")
    except Exception:
        return []
    if "Wildsbound" not in compact or "Reviews" not in compact:
        return []

    steps: list[dict] = []
    with src_path.open("r", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                steps.append(json.loads(line))
            except Exception:
                continue

    pending_pngs: list[Path] = []
    pending_age = 0
    pending_audit_context: list[str] = []
    seen_hashes: set[str] = set()

    for step in steps:
        stype = step.get("type")
        if stype == "USER_INPUT":
            txt = str(step.get("content") or "")
            if "Reviews" not in txt:
                pending_pngs = []
                pending_age = 0
                pending_audit_context = []
            continue

        if stype != "PLANNER_RESPONSE":
            continue

        model = str(step.get("model") or "")
        content = str(step.get("content") or "").strip()
        tool_calls = step.get("tool_calls") or []

        turn_pngs: list[Path] = []
        sent_reports: list[str] = []
        rework_briefs: list[str] = []

        for tc in tool_calls:
            tname = tc.get("name")
            args = tc.get("args") or {}
            if tname == "read_file":
                raw_p = strip_json_quotes(args.get("Path", ""))
                if not raw_p:
                    continue
                p = Path(raw_p)
                if raw_p.lower().endswith(".png") and "Reviews" in raw_p and "Wildsbound" in raw_p:
                    if not is_copyrighted_path(raw_p) and p.is_file():
                        turn_pngs.append(p)
                elif raw_p.lower().endswith(".json") and "audit" in raw_p.lower() and "Wildsbound" in raw_p:
                    if not is_copyrighted_path(raw_p) and p.is_file():
                        try:
                            pending_audit_context.append(p.read_text(errors="ignore")[:3000])
                        except Exception:
                            pass
            elif tname == "send_message":
                msg = strip_json_quotes(args.get("Message", ""))
                if len(msg) >= 320 and any(k in msg for k in QUALITY_KEYWORDS):
                    sent_reports.append(msg)
            elif tname == "run_command":
                cmd = strip_json_quotes(args.get("CommandLine", ""))
                brief = extract_codex_rework_brief(cmd)
                if brief:
                    rework_briefs.append(brief)

        critique_parts: list[str] = []
        # Prefer full `send_message` Art Director report over wrapper completion text
        if sent_reports:
            critique_parts.extend(sent_reports)
        elif not is_stub_reply(content) and any(k in content for k in QUALITY_KEYWORDS):
            critique_parts.append(content)

        for rb in rework_briefs:
            if len(rb) >= 200:
                critique_parts.append("### 定向返修执行单（Codex Rework Brief）\n\n" + rb)

        if pending_pngs and critique_parts:
            chosen_pngs = pending_pngs[:4]
            saved_imgs: list[str] = []
            rel_names: list[str] = []
            for p in chosen_pngs:
                rel_img = save_normalized_image_file(p, images_dir, max_edge=max_edge)
                if rel_img and rel_img not in saved_imgs:
                    saved_imgs.append(rel_img)
                    rel_names.append(scrub_text(str(p)))

            if saved_imgs:
                assistant_reply = scrub_text("\n\n---\n\n".join(critique_parts)).strip()
                asset_id = infer_asset_id(rel_names + [assistant_reply])
                stage = infer_stage(rel_names, assistant_reply)
                dedup_key = hashlib.sha256(
                    (asset_id + "|" + "|".join(saved_imgs) + "|" + assistant_reply[:400]).encode()
                ).hexdigest()[:16]
                if dedup_key not in seen_hashes and 300 <= len(assistant_reply) <= 18000:
                    seen_hashes.add(dedup_key)
                    user_text_lines = [
                        f"请对资产 `{asset_id}`（阶段 `{stage.upper()}`）的以下 {len(saved_imgs)} 张多视角 Cycles / Blockbench 审校图进行独立高分辨率视觉审校：",
                        *[f"- 图 {i+1}：`{n}`" for i, n in enumerate(rel_names)],
                    ]
                    if pending_audit_context:
                        user_text_lines.append(
                            "\n附当前自动化审计 JSON 摘要：\n```json\n" + scrub_text(pending_audit_context[-1]) + "\n```"
                        )
                    user_text_lines.append("\n请输出客观评分（10 分制）、PASS/REWORK 判定以及按 P0/P1 分级的精确修改清单。")

                    user_content = [{"type": "image"} for _ in saved_imgs] + [
                        {"type": "text", "text": "\n".join(user_text_lines)}
                    ]
                    records.append({
                        "id": f"track_a_neon_{cid[:8]}_{dedup_key[:8]}",
                        "track": "track_a_neon_critique",
                        "source_model": model or "gemini-neon",
                        "asset_id": asset_id,
                        "stage": stage,
                        "images": saved_imgs,
                        "messages": [
                            {"role": "system", "content": SYSTEM_VISUAL_CRITIC},
                            {"role": "user", "content": user_content},
                            {"role": "assistant", "content": assistant_reply},
                        ],
                    })
            pending_pngs = []
            pending_age = 0
            pending_audit_context = []
        elif pending_pngs:
            pending_age += 1
            if pending_age > 3:
                pending_pngs = []
                pending_age = 0
                pending_audit_context = []

        if turn_pngs:
            for tp in turn_pngs:
                if tp not in pending_pngs:
                    pending_pngs.append(tp)
            pending_age = 0

    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-edge", type=int, default=1024)
    ap.add_argument("--brain-dir", type=Path, default=Path.home() / ".gemini/antigravity/brain")
    args = ap.parse_args()

    images_dir = args.out_dir / "data/images"
    out_jsonl = args.out_dir / "data/raw_dumps/track_a_neon.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    seen_global: set[str] = set()
    convs = sorted(args.brain_dir.glob("*/.system_generated/logs/transcript.jsonl"))
    for tp in convs:
        recs = process_conversation(tp, images_dir, args.max_edge)
        for r in recs:
            key = hashlib.sha256(
                (r["asset_id"] + "|" + "|".join(r["images"]) + "|" + r["messages"][-1]["content"][:300]).encode()
            ).hexdigest()
            if key not in seen_global:
                seen_global.add(key)
                all_records.append(r)

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    assets = sorted({r["asset_id"] for r in all_records})
    print(f"[Track A Neon] extracted={len(all_records)} samples across {len(assets)} assets -> {out_jsonl}")


if __name__ == "__main__":
    main()
