#!/usr/bin/env python3
"""
MC3D v4.1 Phase-3 Surgical SFT Purifier & CoT Thickener.

Reads read-only inputs:
  - data/v4_final/train_sft_v4.jsonl (998 rows)
  - data/v4_final/val_sft_v4.jsonl   (115 rows)

Applies handcrafted asset-specific overrides from data/v4_1_work/:
  - overrides_w1w2_bbmodel.json (20 real-rotation animated W1/W2 rigs)
  - cot_overrides_gold.json     (25 thickened track_c_v4_astra_gold CoTs)
  - cot_overrides_mcp_a.json    (25 track_e_v4_mcp_mt rows, 50 turns)
  - cot_overrides_mcp_b.json    (25 track_e_v4_mcp_mt rows, 50 turns)

Outputs:
  - data/v4_1_work/sft_purified_base.jsonl
  - data/v4_1_work/sft_purify_report.json

Enforces all v4.1 Hard Quality Gates before writing completion status.
"""
from __future__ import annotations

import ast
import collections
import copy
import json
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/tianrui6641/Projects/wildsbound-mc3d-dataset")
V4_FINAL = REPO_ROOT / "data" / "v4_final"
WORK_DIR = REPO_ROOT / "data" / "v4_1_work"

OUT_JSONL = WORK_DIR / "sft_purified_base.jsonl"
OUT_REPORT = WORK_DIR / "sft_purify_report.json"

DROP_SOLVE_IDS = {
    "v4_astra_gold_gathering_mushroom_cluster_solve",
    "v4_astra_gold_weapons_magnet_spike_zoh_shia_solve_4bar",
}

W1W2_SYSTEM_ZH = (
    "你是资深 Minecraft 3D 方块雕塑技术美术与骨骼绑定工程师，专精 W1/W2 阶段的纯几何起型与纯旋转 FK 骨骼动画脚本开发。"
    "你需要编写确定性 `/usr/bin/python3` 脚本（支持 `--out-dir`，依赖 `numpy` 与 `Pillow`），仅输出 Blockbench `.bbmodel` 骨骼几何资产与用于核验块面朝向的轻量受光检查底图 `Textures/albedo.png`。\n\n"
    "### W1/W2 硬性工程规范\n"
    "1. **雕塑体块与比例**：严格锁定方块总数、包络尺寸、接地/悬吊基准与正交/斜切比例，保持清晰剪影与大中小体块层级。\n"
    "2. **真父子骨骼与纯旋转 FK**：所有可动部件建立真实父子层级并将枢轴精准置于关节或铰链旋转轴心；动画关键帧全程走纯旋转 FK（非根骨零位移键、标准时间轴与平滑循环/定格）。\n"
    "3. **检查底图与 UV**：采用整数正方形纹素货架排布（预留 2px 安全间隔、零重叠），仅输出带 `FACE_LIGHT` 面朝向明暗的基础检查底图 `Textures/albedo.png`，不做多通道物理贴图或精细表面绘制。\n"
    "4. **代码纪律**：直接输出干净、确定性、无防御性吞错（禁止 `except: pass`）的完整可执行脚本。"
)

W1W2_SYSTEM_EN = (
    "You are a Principal Minecraft 3D Voxel-Sculpture Technical Artist and Rigging Engineer specializing in W1/W2 pure-geometry blockout and pure-rotation FK skeletal scripts. "
    "Author deterministic `/usr/bin/python3` generators (`--out-dir`, `numpy` + `Pillow`) that emit strictly a Blockbench `.bbmodel` rig and a clean directional-shaded inspection sheet `Textures/albedo.png`.\n\n"
    "### W1/W2 Engineering Contract\n"
    "1. **Geometry & Massing**: Lock exact cube count, bounding envelope, ground/ceiling datum, and orthogonal vs. angled cuboid balance for crisp silhouette readability.\n"
    "2. **True Parent-Child FK Rigging**: Place every bone pivot accurately on its mechanical hinge or anatomical joint; author pure-rotation FK clips with zero non-root translation keys.\n"
    "3. **Check Atlas & UVs**: Shelf-pack integer square-texel UVs with a 2px gutter and zero overlap, rendering only a flat directional-lit check `Textures/albedo.png` via `FACE_LIGHT` without multi-channel surface maps.\n"
    "4. **Code Hygiene**: Output clean, deterministic, self-contained Python with zero defensive swallowing (`except: pass`)."
)

FORBIDDEN_W1W2_RE = re.compile(
    r"labpbr|_s\.png|_n\.png|roughness|metallic|手绘像素画|粗糙度|金属度",
    re.IGNORECASE,
)
THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
COPYRIGHT_LECTURE_RE = re.compile(
    r"(cannot reproduce|as an AI|I must respect|intellectual property rights|"
    r"copyrighted (IP|character|design|material)|cannot create (exact|direct) (copies|replicas))",
    re.IGNORECASE,
)
OLD_MCP_BOILERPLATE_RE = re.compile(r"前期约束已确认")


def extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(str(blk.get("text", "")))
        return "\n".join(parts)
    return ""


def count_image_blocks(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "image":
                    total += 1
    return total


def inspect_bbmodel_anims(code: str) -> tuple[bool, int]:
    """Return (has_nonempty_anims_list, nonzero_rotation_keyframe_count)."""
    if re.search(r"ANIMS\s*=\s*\[\s*\]", code) or re.search(r'"animations"\s*:\s*\[\s*\]', code):
        return False, 0
    src = code.split("```python", 1)[1].rsplit("```", 1)[0] if "```python" in code else code
    tree = ast.parse(src)
    anims = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "ANIMS":
                    anims = ast.literal_eval(node.value)
                    break
    if not anims:
        return False, 0
    nz_kfs = 0
    for _name, _dur, _loop, tracks in anims:
        for _bone, kfs in tracks.items():
            for _t, rot in kfs:
                if any(abs(float(v)) > 1e-4 for v in rot):
                    nz_kfs += 1
    return True, nz_kfs


def approx_token_count(text: str) -> int:
    return max(1, int(round(len(text) / 2.2)))


def load_v4_final() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split, fname in [("train", "train_sft_v4.jsonl"), ("val", "val_sft_v4.jsonl")]:
        path = V4_FINAL / fname
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec["_orig_split"] = split
                rows.append(rec)
    return rows


def load_overrides() -> tuple[dict[str, Any], dict[str, str], dict[str, list[str]]]:
    w1w2_path = WORK_DIR / "overrides_w1w2_bbmodel.json"
    gold_path = WORK_DIR / "cot_overrides_gold.json"
    mcp_a_path = WORK_DIR / "cot_overrides_mcp_a.json"
    mcp_b_path = WORK_DIR / "cot_overrides_mcp_b.json"

    for p in (w1w2_path, gold_path, mcp_a_path, mcp_b_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required override file: {p}")

    w1w2 = json.loads(w1w2_path.read_text(encoding="utf-8"))
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    mcp_a = json.loads(mcp_a_path.read_text(encoding="utf-8"))
    mcp_b = json.loads(mcp_b_path.read_text(encoding="utf-8"))

    overlap = set(mcp_a.keys()) & set(mcp_b.keys())
    if overlap:
        raise ValueError(f"Overlapping IDs between mcp_a and mcp_b: {sorted(overlap)}")
    mcp = {**mcp_a, **mcp_b}
    return w1w2, gold, mcp


def run_purification() -> dict[str, Any]:
    raw_rows = load_v4_final()
    w1w2_ov, gold_ov, mcp_ov = load_overrides()

    purified: list[dict[str, Any]] = []

    stats: dict[str, Any] = {
        "input_total": len(raw_rows),
        "input_by_split": dict(collections.Counter(r["_orig_split"] for r in raw_rows)),
        "dropped": {
            "bbmodel_static_empty_anims": [],
            "bbmodel_zero_rotation_stubs": [],
            "gold_solve_strays": [],
        },
        "modified": {
            "w1w2_rig_blockout_relabeled": [],
            "gold_cot_thickened": [],
            "mcp_mt_cot_upgraded": [],
        },
    }

    for orig in raw_rows:
        rec = copy.deepcopy(orig)
        orig_split = rec.pop("_orig_split")
        rid = rec["id"]
        track = rec.get("track", "")

        # Ensure asset_key is always present alongside asset_id
        if "asset_key" not in rec and "asset_id" in rec:
            rec["asset_key"] = rec["asset_id"]
        rec["orig_split"] = orig_split

        # 1. Prune & Honestly Re-Label track_c_v4_astra_bbmodel
        if track == "track_c_v4_astra_bbmodel":
            asst_code = extract_text(rec["messages"][-1]["content"])
            nonempty, nz_kfs = inspect_bbmodel_anims(asst_code)
            if not nonempty:
                stats["dropped"]["bbmodel_static_empty_anims"].append(rid)
                continue
            if nz_kfs == 0:
                stats["dropped"]["bbmodel_zero_rotation_stubs"].append(rid)
                continue

            if rid not in w1w2_ov:
                raise KeyError(f"Animated bbmodel row missing from overrides_w1w2_bbmodel.json: {rid}")
            ov = w1w2_ov[rid]
            lang = ov.get("lang", "zh")

            # Strip all images & image blocks cleanly
            rec["images"] = []
            # Clean system prompt
            assert rec["messages"][0]["role"] == "system"
            rec["messages"][0]["content"] = W1W2_SYSTEM_EN if lang == "en" else W1W2_SYSTEM_ZH
            # Clean user prompt (plain string for text-only SFT row)
            assert rec["messages"][1]["role"] == "user"
            rec["messages"][1]["content"] = ov["user_prompt"].strip()
            # Clean assistant reasoning_content (keep assistant code 100% untouched!)
            assert rec["messages"][-1]["role"] == "assistant"
            rec["messages"][-1]["reasoning_content"] = ov["reasoning_content"].strip()

            rec["track"] = "track_c_v4_1_w1w2_rig_blockout"
            rec["sub_track"] = "track_c_v4_1_w1w2_rig_blockout"
            rec["sample_weight"] = 0.5
            rec["cot_tokens"] = approx_token_count(rec["messages"][-1]["reasoning_content"])

            stats["modified"]["w1w2_rig_blockout_relabeled"].append(rid)
            purified.append(rec)
            continue

        # 2. Prune 2 solve strays & thicken shallow CoTs in track_c_v4_astra_gold
        if track == "track_c_v4_astra_gold":
            if rid in DROP_SOLVE_IDS:
                stats["dropped"]["gold_solve_strays"].append(rid)
                continue
            if rid in gold_ov:
                new_rc = gold_ov[rid].strip()
                rec["messages"][-1]["reasoning_content"] = new_rc
                rec["cot_tokens"] = approx_token_count(new_rc)
                rec["cot_teacher"] = "v4_1_handcrafted_ta"
                stats["modified"]["gold_cot_thickened"].append(rid)
            purified.append(rec)
            continue

        # 3. Upgrade templated CoTs in track_e_v4_mcp_mt (both assistant turns)
        if track == "track_e_v4_mcp_mt":
            if rid not in mcp_ov:
                raise KeyError(f"MCP MT row missing from cot_overrides_mcp_*.json: {rid}")
            turns = mcp_ov[rid]
            if not isinstance(turns, list) or len(turns) != 2:
                raise ValueError(f"Expected 2 CoT turns for {rid}, got {type(turns)} len={len(turns) if isinstance(turns, list) else 'N/A'}")
            asst_msgs = [m for m in rec["messages"] if m.get("role") == "assistant"]
            if len(asst_msgs) != 2:
                raise ValueError(f"Expected 2 assistant messages for {rid}, got {len(asst_msgs)}")
            asst_msgs[0]["reasoning_content"] = turns[0].strip()
            asst_msgs[1]["reasoning_content"] = turns[1].strip()
            rec["cot_tokens"] = approx_token_count(turns[0] + "\n" + turns[1])
            rec["cot_teacher"] = "v4_1_handcrafted_mcp_ta"
            stats["modified"]["mcp_mt_cot_upgraded"].append(rid)
            purified.append(rec)
            continue

        # 4. Preserve all other valid rows untouched
        purified.append(rec)

    # ---- HARD QUALITY GATES ----
    gates = verify_gates(purified)
    stats["output_total"] = len(purified)
    stats["output_by_split"] = dict(collections.Counter(r["orig_split"] for r in purified))
    stats["output_by_track"] = dict(collections.Counter(r["track"] for r in purified))
    stats["dropped_counts"] = {k: len(v) for k, v in stats["dropped"].items()}
    stats["dropped_total"] = sum(stats["dropped_counts"].values())
    stats["modified_counts"] = {k: len(v) for k, v in stats["modified"].items()}
    stats["gates"] = gates

    if not gates["all_passed"]:
        OUT_REPORT.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        raise AssertionError(f"Quality gates FAILED: {json.dumps(gates, ensure_ascii=False, indent=2)}")

    # Write deterministic output JSONL and report JSON
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for rec in purified:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    OUT_REPORT.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def verify_gates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    w1w2_forbidden_hits = []
    w1w2_image_hits = []
    w1w2_rc_lens = []
    w1w2_weight_bad = []
    solve_strays_found = []
    gold_shallow_hits = []
    gold_rc_lens = []
    mcp_short_turns = []
    mcp_boiler_turns = []
    mcp_t1_lens = []
    mcp_t2_lens = []
    think_hits = []
    copyright_hits = []
    img_placeholder_mismatches = []
    remaining_old_bbmodel = []

    for rec in rows:
        rid = rec["id"]
        track = rec.get("track", "")
        imgs = rec.get("images") or []
        msgs = rec.get("messages") or []

        if rid in DROP_SOLVE_IDS:
            solve_strays_found.append(rid)
        if track == "track_c_v4_astra_bbmodel":
            remaining_old_bbmodel.append(rid)

        # Image placeholder parity check
        img_blocks = count_image_blocks(msgs)
        if len(imgs) != img_blocks:
            img_placeholder_mismatches.append({"id": rid, "images": len(imgs), "blocks": img_blocks})

        # Global text checks across all messages
        all_texts = []
        for m in msgs:
            t_c = extract_text(m.get("content"))
            t_rc = m.get("reasoning_content") or ""
            all_texts.extend([t_c, t_rc])
            if THINK_TAG_RE.search(t_c) or THINK_TAG_RE.search(t_rc):
                think_hits.append(rid)
            if COPYRIGHT_LECTURE_RE.search(t_c) or COPYRIGHT_LECTURE_RE.search(t_rc):
                copyright_hits.append(rid)

        if track == "track_c_v4_1_w1w2_rig_blockout":
            if len(imgs) > 0 or img_blocks > 0:
                w1w2_image_hits.append(rid)
            if rec.get("sample_weight") != 0.5:
                w1w2_weight_bad.append(rid)
            joined = "\n".join(all_texts)
            m = FORBIDDEN_W1W2_RE.search(joined)
            if m:
                w1w2_forbidden_hits.append({"id": rid, "match": m.group(0)})
            rc = msgs[-1].get("reasoning_content") or ""
            w1w2_rc_lens.append(len(rc))

        if track == "track_c_v4_astra_gold":
            rc = msgs[-1].get("reasoning_content") or ""
            gold_rc_lens.append(len(rc))
            if len(rc) < 500:
                gold_shallow_hits.append({"id": rid, "len": len(rc)})

        if track == "track_e_v4_mcp_mt":
            assts = [m for m in msgs if m.get("role") == "assistant"]
            for idx, m in enumerate(assts):
                rc = m.get("reasoning_content") or ""
                if idx == 0:
                    mcp_t1_lens.append(len(rc))
                else:
                    mcp_t2_lens.append(len(rc))
                if len(rc) < 420:
                    mcp_short_turns.append({"id": rid, "turn": idx + 1, "len": len(rc)})
                if OLD_MCP_BOILERPLATE_RE.search(rc):
                    mcp_boiler_turns.append({"id": rid, "turn": idx + 1})

    def summary(vals: list[int]) -> dict[str, Any]:
        if not vals:
            return {"count": 0}
        return {
            "count": len(vals),
            "min": min(vals),
            "median": round(statistics.median(vals), 1),
            "max": max(vals),
        }

    gates = {
        "remaining_old_bbmodel_count": len(remaining_old_bbmodel),
        "w1w2_forbidden_term_count": len(w1w2_forbidden_hits),
        "w1w2_image_attached_count": len(w1w2_image_hits),
        "w1w2_weight_bad_count": len(w1w2_weight_bad),
        "w1w2_rc_stats": summary(w1w2_rc_lens),
        "solve_strays_remaining": len(solve_strays_found),
        "gold_shallow_lt500_count": len(gold_shallow_hits),
        "gold_rc_stats": summary(gold_rc_lens),
        "mcp_turns_lt420_count": len(mcp_short_turns),
        "mcp_old_boilerplate_count": len(mcp_boiler_turns),
        "mcp_t1_rc_stats": summary(mcp_t1_lens),
        "mcp_t2_rc_stats": summary(mcp_t2_lens),
        "think_tag_count": len(think_hits),
        "copyright_lecture_count": len(copyright_hits),
        "broken_image_placeholder_count": len(img_placeholder_mismatches),
        "details_on_failure": {
            "w1w2_forbidden_hits": w1w2_forbidden_hits[:10],
            "w1w2_image_hits": w1w2_image_hits[:10],
            "gold_shallow_hits": gold_shallow_hits[:10],
            "mcp_short_turns": mcp_short_turns[:10],
            "img_placeholder_mismatches": img_placeholder_mismatches[:10],
        },
    }
    gates["all_passed"] = all(
        gates[k] == 0
        for k in (
            "remaining_old_bbmodel_count",
            "w1w2_forbidden_term_count",
            "w1w2_image_attached_count",
            "w1w2_weight_bad_count",
            "solve_strays_remaining",
            "gold_shallow_lt500_count",
            "mcp_turns_lt420_count",
            "mcp_old_boilerplate_count",
            "think_tag_count",
            "copyright_lecture_count",
            "broken_image_placeholder_count",
        )
    )
    return gates


def main() -> int:
    stats = run_purification()
    print(json.dumps(
        {
            "input_total": stats["input_total"],
            "output_total": stats["output_total"],
            "dropped_counts": stats["dropped_counts"],
            "modified_counts": stats["modified_counts"],
            "output_by_split": stats["output_by_split"],
            "gates": stats["gates"],
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
