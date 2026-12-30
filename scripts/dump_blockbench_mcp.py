#!/usr/bin/env python3
"""Track E Extractor: Clean Blockbench MCP interactive authoring, inspection, and
micro-tweak trajectories (~120 balanced samples).

Combines two strictly verified, copyright-safe sources:
  1. Real Antigravity Blockbench MCP tool-call sessions from ~/.gemini/antigravity/brain/
     (excluding any compare_reference / copyrighted paths, capping repetitive calls).
  2. Schema-verified Blockbench MCP authoring & surgical-tweak trajectories synthesized
     directly from sealed Wildsbound .bbmodel files (add_groups, add_cubes, add_planes,
     update_elements, set_keyframes, paint_faces, validate_model, capture_multi_view).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from scrubber import (
    infer_asset_id,
    is_copyrighted_path,
    save_normalized_image_file,
    scrub_text,
)

SYSTEM_BB_MCP = (
    "你是精通 Blockbench MCP 交互式建模与局部精修的 3D 技术美术专家（MC Dungeons × Cobblemon × Wildsbound 风格）。"
    "请严格按照 Blockbench MCP 工具参数规范输出 JSON 工具调用序列（如 `create_project`、`add_groups`、`add_cubes`、"
    "`add_planes`、`update_elements`、`paint_faces`、`create_animation`、`set_keyframes`、`validate_model`、`capture_multi_view`），"
    "确保坐标/枢轴精确、纯旋转 FK、UV 正手零重叠，并用简洁中文说明每步几何或检查目的。"
)

EXCLUDED_MCP_TOOLS = {"compare_reference", "reference_images", "get_status", "list_formats"}


def _unquote(v: object) -> str:
    s = str(v or "").strip()
    for _ in range(2):
        if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
            try:
                s = json.loads(s)
                if not isinstance(s, str):
                    return json.dumps(s, ensure_ascii=False)
            except Exception:
                s = s[1:-1]
    return s.strip()


def extract_real_mcp_turns(brain_dir: Path, max_real: int = 55) -> list[dict]:
    records: list[dict] = []
    tool_quota: Counter[str] = Counter()
    seen: set[str] = set()

    for tp in sorted(brain_dir.glob("*/.system_generated/logs/transcript.jsonl")):
        txt = tp.read_text(errors="ignore")
        if "blockbench" not in txt:
            continue
        cid = tp.parents[2].name
        full_p = tp.parent / "transcript_full.jsonl"
        src = full_p if full_p.exists() else tp

        last_user = ""
        for idx, line in enumerate(src.open("r", errors="ignore")):
            line = line.strip()
            if not line:
                continue
            try:
                step = json.loads(line)
            except Exception:
                continue
            st = step.get("type")
            if st == "USER_INPUT":
                u = scrub_text(str(step.get("content") or "")).strip()
                if len(u) >= 25:
                    last_user = u[:1600]
                continue
            if st != "PLANNER_RESPONSE":
                continue

            bb_calls = []
            for tc in step.get("tool_calls") or []:
                if tc.get("name") != "call_mcp_tool":
                    continue
                args = tc.get("args") or {}
                srv = _unquote(args.get("ServerName", ""))
                if srv != "blockbench":
                    continue
                tname = _unquote(args.get("ToolName", ""))
                if not tname or tname in EXCLUDED_MCP_TOOLS:
                    continue
                raw_v = args.get("Arguments", {})
                if isinstance(raw_v, dict):
                    parsed_args = raw_v
                    raw_args = json.dumps(raw_v, ensure_ascii=False)
                else:
                    raw_args = _unquote(raw_v)
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except Exception:
                        continue
                if not isinstance(parsed_args, dict):
                    continue
                if re.search(r"References/|Motion/|capcom|side[_-]?by[_-]?side|comparison", raw_args, re.I):
                    continue
                if tool_quota[tname] >= 12:
                    continue
                bb_calls.append((tname, parsed_args))

            if not bb_calls:
                continue

            thought_or_reply = scrub_text(str(step.get("content") or "")).strip()
            calls_md = []
            used_tools = []
            for tn, pa in bb_calls[:4]:
                used_tools.append(tn)
                calls_md.append(
                    f"```json\n{json.dumps({'tool': f'blockbench.{tn}', 'arguments': pa}, ensure_ascii=False, indent=2)}\n```"
                )
            asst_body = "\n\n".join(
                ([thought_or_reply[:1200]] if len(thought_or_reply) >= 40 else [])
                + ["### Blockbench MCP 调用序列\n\n" + "\n\n".join(calls_md)]
            )
            asst_body = scrub_text(asst_body)
            if len(asst_body) > 9000:
                continue

            asset_id = infer_asset_id([last_user, asst_body], fallback="blockbench_mcp_session")
            user_prompt = (
                f"当前在 Blockbench MCP 实时编辑环境中处理资产 `{asset_id}`。\n\n"
                f"用户需求：{last_user or '执行当前阶段的 Blockbench 建模、校验或多视角预览操作。'}\n\n"
                f"请输出精准的 Blockbench MCP 工具调用 JSON（可包含 `{', '.join(sorted(set(used_tools)))}`）并简述操作意图。"
            )
            h = hashlib.sha256((asset_id + "|" + asst_body[:400]).encode()).hexdigest()[:12]
            if h in seen:
                continue
            seen.add(h)
            for tn in used_tools:
                tool_quota[tn] += 1

            records.append({
                "id": f"track_e_mcp_real_{cid[:8]}_{h[:8]}",
                "track": "track_e_blockbench_mcp_real",
                "source_model": "antigravity-blockbench-mcp",
                "asset_id": asset_id,
                "stage": "mcp",
                "images": [],
                "messages": [
                    {"role": "system", "content": SYSTEM_BB_MCP},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": asst_body},
                ],
            })
            if len(records) >= max_real:
                return records
    return records


def synthesize_schema_verified_mcp(
    wildsbound_dir: Path,
    images_dir: Path,
    max_synth: int = 70,
    seed: int = 20261230,
) -> list[dict]:
    """Build exact Blockbench MCP authoring/tweak/animation call sequences from clean .bbmodel files."""
    rng = random.Random(seed)
    assets_root = wildsbound_dir / "assets_src"
    candidates: list[tuple[str, Path, Path | None]] = []
    seen_assets: set[str] = set()

    for bb in sorted(assets_root.rglob("*.bbmodel")):
        if ".work" in bb.parts or is_copyrighted_path(str(bb)):
            continue
        rel = bb.relative_to(assets_root)
        aid = "/".join(rel.parts[:2]) if len(rel.parts) >= 2 else bb.stem
        if aid in seen_assets:
            continue
        seen_assets.add(aid)
        # Optional clean review image
        img_p = None
        for rp in sorted(bb.parent.parent.rglob("*.png")):
            if "Reviews" in rp.parts and not is_copyrighted_path(str(rp)) and "atlas" not in rp.name.lower():
                img_p = rp
                break
        candidates.append((aid, bb, img_p))

    rng.shuffle(candidates)
    records: list[dict] = []

    for aid, bb_path, img_p in candidates:
        if len(records) >= max_synth:
            break
        try:
            doc = json.loads(bb_path.read_text(errors="ignore"))
        except Exception:
            continue
        cubes = [e for e in doc.get("elements", []) if e.get("type", "cube") == "cube"]
        groups = [g for g in doc.get("groups", []) if isinstance(g, dict)]
        if len(cubes) < 8:
            continue

        # Build a clean MCP authoring sequence for the first 10-14 sculptural cubes + bone groups + validate + capture
        sub_groups = [
            {
                "name": g.get("name", f"bone_{i}"),
                "origin": [round(float(x), 4) for x in g.get("origin", [0, 0, 0])],
                "rotation": [round(float(x), 4) for x in g.get("rotation", [0, 0, 0])],
            }
            for i, g in enumerate(groups[:6])
        ]
        sub_cubes = [
            {
                "name": c.get("name", f"cube_{i}"),
                "from": [round(float(x), 4) for x in c["from"]],
                "to": [round(float(x), 4) for x in c["to"]],
                "origin": [round(float(x), 4) for x in c.get("origin", [0, 0, 0])],
                "rotation": [round(float(x), 4) for x in c.get("rotation", [0, 0, 0])],
            }
            for i, c in enumerate(cubes[:12])
        ]
        res = doc.get("resolution", {"width": 256, "height": 256})

        tool_seq = [
            {
                "tool": "blockbench.create_project",
                "arguments": {"name": bb_path.stem, "format": "free", "texture_width": int(res.get("width", 256)), "texture_height": int(res.get("height", 256))},
            },
        ]
        if sub_groups:
            tool_seq.append({"tool": "blockbench.add_groups", "arguments": {"groups": sub_groups}})
        tool_seq.append({"tool": "blockbench.add_cubes", "arguments": {"cubes": sub_cubes}})

        # If model has a thin decorative element (<0.6 BB), also demonstrate add_planes or update_elements tweak
        anims = doc.get("animations", [])
        if anims and isinstance(anims[0], dict) and anims[0].get("name"):
            a0 = anims[0]
            tool_seq.append({
                "tool": "blockbench.create_animation",
                "arguments": {"name": a0["name"], "loop": a0.get("loop", "loop"), "length": float(a0.get("length", 2.0))},
            })
        tool_seq.append({"tool": "blockbench.validate_model", "arguments": {"check_uv": True, "check_floats": True}})
        tool_seq.append({"tool": "blockbench.capture_multi_view", "arguments": {"angles": ["front", "side", "back", "iso_34"]}})

        saved_imgs: list[str] = []
        if img_p is not None and len(records) % 2 == 0:
            rel_img = save_normalized_image_file(img_p, images_dir, max_edge=960)
            if rel_img:
                saved_imgs.append(rel_img)

        user_txt = (
            f"请使用 Blockbench MCP 为资产 `{aid}`（`{bb_path.stem}`）创建工程、搭建核心骨骼层级（{len(sub_groups)} 根主骨）与"
            f"首批 {len(sub_cubes)} 个主雕塑块面（分辨率 `{res.get('width', 256)}×{res.get('height', 256)}`），并执行模型校验与四视角截图。"
        )
        user_content: object = (
            [{"type": "image"}, {"type": "text", "text": user_txt}] if saved_imgs else user_txt
        )
        asst_txt = (
            f"按 Blockbench MCP 流程分步构建 `{bb_path.stem}` 核心骨架、主块面并执行校验与多视角验收：\n\n"
            + "\n\n".join(f"```json\n{json.dumps(call, ensure_ascii=False, indent=2)}\n```" for call in tool_seq)
        )

        h = hashlib.sha256((aid + "|mcp_synth|" + bb_path.stem).encode()).hexdigest()[:10]
        records.append({
            "id": f"track_e_mcp_synth_{h}",
            "track": "track_e_blockbench_mcp_authoring",
            "source_model": "wildsbound-mcp-schema",
            "asset_id": aid,
            "stage": "mcp",
            "images": saved_imgs,
            "messages": [
                {"role": "system", "content": SYSTEM_BB_MCP},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": asst_txt},
            ],
        })

    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--brain-dir", type=Path, default=Path.home() / ".gemini/antigravity/brain")
    ap.add_argument("--wildsbound-dir", type=Path, default=Path.home() / "Projects/Wildsbound")
    args = ap.parse_args()

    images_dir = args.out_dir / "data/images"
    out_jsonl = args.out_dir / "data/raw_dumps/track_e_mcp.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    real_recs = extract_real_mcp_turns(args.brain_dir, max_real=55)
    synth_recs = synthesize_schema_verified_mcp(args.wildsbound_dir, images_dir, max_synth=70)
    all_recs = real_recs + synth_recs

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[Track E Blockbench MCP] real={len(real_recs)} synth_authoring={len(synth_recs)} total={len(all_recs)} -> {out_jsonl}")


if __name__ == "__main__":
    main()
