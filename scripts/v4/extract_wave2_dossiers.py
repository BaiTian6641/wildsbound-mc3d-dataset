#!/usr/bin/env python3
"""Extract ALL 5 training formats from completed Wave-2 31 original MC Blockbench assets:
  1. Pure Text-to-3D Route B (`PLAN.md` summary + sealed `gen_<slug>_r2.py`)
  2. High-Res Blind Visual Critique (`board_r1.png` -> `CRITIQUE_R1.md`, plus `board_r2.png` -> `CRITIQUE_R2.md`)
  3. Patch-Verified R1 -> R2 `unified diff` Surgical Rework (`board_r1.png` + `CRITIQUE_R1.md` + `r1.py` -> verified `diff`)
  4. Closed-Loop 2-Turn Multi-Turn Trajectory (`Critique R1` -> `Surgical R2 Diff / Script`)
  5. Multimodal Visual DPO Pair (`board_r1.png` + brief -> `chosen: r2.py` vs `rejected: r1.py`)
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v2"))
sys.path.insert(0, str(ROOT / "scripts/v4"))
from etl_common import (  # noqa: E402
    DS_ROOT,
    estimate_tokens_messages,
    find_leaks_lib_a,
    is_valid_python,
    save_normalized_image_v2,
    scrub_lib_a,
)
from extract_battle_and_diffs import (  # noqa: E402
    SYSTEM_DIFF_SURGEON,
    SYSTEM_ROUTE_B,
    make_verified_diff,
)

SPECS_PATH = DS_ROOT / "scripts/v4/wave2_specs.json"
WAVE2_ROOT = DS_ROOT / "wave2_assets"
V2_IMAGES_DIR = DS_ROOT / "data/images"
V4_WORK_DIR = DS_ROOT / "data/v4_work"

SYSTEM_CRITIC = (
    "你是 MC Dungeons × Cobblemon × Blockbench 资深 3D 资产美术总监（遵循 RFC-0016 与 DEAI_TEXTURE_GUIDE 七大红线）。"
    "请基于 6 视角 RayFlock Cycles 审校板（Lit + Unlit + 4-View）进行客观严苛的独立视觉审校，给出 10 分制诚实评分、"
    "PASS/REVISE/REWORK 判定以及精确到部位、视角、坐标方向与像素通道的 P0/P1 定向返修清单。"
)


def main() -> None:
    V4_WORK_DIR.mkdir(parents=True, exist_ok=True)
    specs = json.loads(SPECS_PATH.read_text(encoding="utf-8"))
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    counts = Counter()

    for spec in specs:
        slug = spec["slug"]
        cat = spec["category"]
        mode = spec["texture_mode"]
        aid = f"wave2_{cat}/{slug}"
        adir = WAVE2_ROOT / slug
        r1_py = adir / f"gen_{slug}_r1.py"
        r2_py = adir / f"gen_{slug}_r2.py"
        plan_md = adir / "PLAN.md"
        crit1_md = adir / "CRITIQUE_R1.md"
        crit2_md = adir / "CRITIQUE_R2.md"
        b1_png = adir / "board_r1.png"
        b2_png = adir / "board_r2.png"

        best_py = r2_py if r2_py.is_file() else r1_py
        if not best_py.is_file():
            counts["missing_asset"] += 1
            continue

        src_best = scrub_lib_a(best_py.read_text(encoding="utf-8").strip())
        src_r1 = scrub_lib_a(r1_py.read_text(encoding="utf-8").strip()) if r1_py.is_file() else ""
        src_r2 = scrub_lib_a(r2_py.read_text(encoding="utf-8").strip()) if r2_py.is_file() else ""
        plan_txt = scrub_lib_a(plan_md.read_text(encoding="utf-8").strip()) if plan_md.is_file() else ""
        crit1_txt = scrub_lib_a(crit1_md.read_text(encoding="utf-8").strip()) if crit1_md.is_file() else ""
        crit2_txt = scrub_lib_a(crit2_md.read_text(encoding="utf-8").strip()) if crit2_md.is_file() else ""
        rel_b1 = save_normalized_image_v2(b1_png, V2_IMAGES_DIR, max_edge=1024) if b1_png.is_file() else None
        rel_b2 = save_normalized_image_v2(b2_png, V2_IMAGES_DIR, max_edge=1024) if b2_png.is_file() else None

        # 1. Pure Text-to-3D Route B (PLAN + sealed mc3d_craft.py)
        if is_valid_python(src_best):
            u_t23d = (
                f"请采用 **Route B（`mc3d_craft.py` v2.2 薄库）** 从零编写一个完整、零占位符、可直接运行的 Python 3D 资产脚本"
                f"（接收 `--out-dir`），构建原创 MC Dungeons × Cobblemon 资产 `{slug}`（{spec['title']}，品类：`{cat}`，贴图模式：`{mode}`）。\n\n"
                f"### 设计需求\n{spec['brief']}\n\n"
                "### 工程门禁\n"
                "- 使用 `ModelBuilder(\"{slug}\", tex_w=512, tex_h=512, ppu=2.1..2.5)`；\n"
                "- 满足 `min_y == 0.0`、`coplanar_zfight_pairs == 0`（斜切跨轴内缩 0.06–0.10 BB）、`obb_connected_ratio == 1.0`（父子嵌合 >=0.20 BB）；\n"
                "- 至少 1 处高辨识度 `set_chart` 或 `plane` 焦面艺术，以及首尾闭合的纯旋转 FK 循环动画。"
            ).replace("{slug}", slug)
            a_t23d = f"```python\n{src_best}\n```"
            msgs_t23d = [
                {"role": "system", "content": SYSTEM_ROUTE_B},
                {"role": "user", "content": u_t23d},
                {"role": "assistant", "content": a_t23d},
            ]
            est = estimate_tokens_messages(msgs_t23d, 0)
            if est <= 13800 and not find_leaks_lib_a(u_t23d + a_t23d):
                sft_rows.append({
                    "id": f"v4_w2_t23d_{slug}",
                    "library": "A",
                    "track": "track_f_v4_wave2",
                    "sample_kind": "text_to_3d_route_b",
                    "sub_track": f"track_f_wave2_t23d_{cat}",
                    "source_model": "gemini-neon-wave2",
                    "asset_id": aid,
                    "stage": "wave2_seal",
                    "images": [],
                    "messages": msgs_t23d,
                    "evidence": {
                        "astra_commentary": [plan_txt[:2600]] if plan_txt else [],
                        "astra_summaries": [],
                        "after_images": [x for x in [rel_b2 or rel_b1] if x],
                        "audit_outputs": [crit2_txt[:1500] or crit1_txt[:1500]],
                        "modified_files": [best_py.name],
                        "source_origin": f"wave2/{slug}",
                    },
                    "pre_cot_tokens": est,
                })
                counts["w2_t23d"] += 1

        # 2. High-Res Blind Visual Critique (R1 & R2)
        for rnd, rel_b, ctxt in ((1, rel_b1, crit1_txt), (2, rel_b2, crit2_txt)):
            if rel_b and len(ctxt) >= 250:
                u_c = (
                    f"请对原创资产 `{slug}`（{spec['title']}，R{rnd} 阶段，品类 `{cat}`，贴图模式 `{mode}`）的 6 视角 RayFlock Cycles "
                    "（Lit + Unlit + 4-View）审校板进行严格、客观的独立视觉审校，输出 10 分制评分、PASS/REVISE/REWORK 判定以及精确到部位和像素通道的 P0/P1 返修清单。\n\n"
                    f"### 目标设计需求\n{spec['brief']}"
                )
                msgs_c = [
                    {"role": "system", "content": SYSTEM_CRITIC},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": u_c}]},
                    {"role": "assistant", "content": ctxt},
                ]
                est_c = estimate_tokens_messages(msgs_c, 1)
                if est_c <= 13500 and not find_leaks_lib_a(u_c + ctxt):
                    sft_rows.append({
                        "id": f"v4_w2_crit_{slug}_r{rnd}",
                        "library": "A",
                        "track": "track_f_v4_wave2",
                        "sample_kind": "visual_critique",
                        "sub_track": f"track_f_wave2_critique_{cat}",
                        "source_model": "gemini-neon-blind-critic",
                        "asset_id": aid,
                        "stage": f"wave2_r{rnd}_critique",
                        "images": [rel_b],
                        "messages": msgs_c,
                        "evidence": {
                            "astra_commentary": [],
                            "astra_summaries": [],
                            "after_images": [],
                            "audit_outputs": [],
                            "modified_files": [f"CRITIQUE_R{rnd}.md"],
                            "source_origin": f"wave2/{slug}",
                        },
                        "pre_cot_tokens": est_c,
                    })
                    counts["w2_critique"] += 1

        # 3. Patch-Verified R1 -> R2 Unified Diff Surgical Rework
        diff_txt = make_verified_diff(src_r1, src_r2, r1_py.name) if (src_r1 and src_r2) else None
        if diff_txt and rel_b1 and crit1_txt and 150 <= len(diff_txt) <= 18000:
            u_d = (
                f"以下是原创 `mc3d_craft.py` 资产 `{slug}`（{spec['title']}）R1 阶段的 6 视角 RayFlock Cycles 审校板、独立盲审返修单及修改前源码 `{r1_py.name}`。\n"
                "请输出**精准、零截断、可直接应用的标准 `unified diff` 外科补丁**，逐项根治全部 P0 与高收益 P1 缺陷。\n\n"
                f"### R1 独立视觉盲审返修单\n{crit1_txt[:3000]}\n\n"
                f"### 修改前源码 `{r1_py.name}`\n```python\n{src_r1}\n```"
            )
            a_d = f"### 外科修补 Diff `{r1_py.name}`\n```diff\n{diff_txt}\n```"
            msgs_d = [
                {"role": "system", "content": SYSTEM_DIFF_SURGEON},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": u_d}]},
                {"role": "assistant", "content": a_d},
            ]
            est_d = estimate_tokens_messages(msgs_d, 1)
            if est_d <= 14000 and not find_leaks_lib_a(u_d + a_d):
                sft_rows.append({
                    "id": f"v4_w2_diff_{slug}",
                    "library": "A",
                    "track": "track_b_v4_diff",
                    "sample_kind": "unified_diff_rework",
                    "sub_track": f"track_f_wave2_diff_{cat}",
                    "source_model": "gemini-neon-wave2",
                    "asset_id": aid,
                    "stage": "wave2_r1_to_r2_diff",
                    "images": [rel_b1],
                    "messages": msgs_d,
                    "evidence": {
                        "astra_commentary": [plan_txt[:1500]] if plan_txt else [],
                        "astra_summaries": [],
                        "after_images": [rel_b2] if rel_b2 else [],
                        "audit_outputs": [crit2_txt[:1500]] if crit2_txt else [],
                        "modified_files": [r1_py.name],
                        "source_origin": f"wave2/{slug}",
                    },
                    "pre_cot_tokens": est_d,
                })
                counts["w2_diff"] += 1

        # 4. Closed-Loop 2-Turn Multi-Turn Trajectory (Critique R1 -> Surgical R2 Diff or Full R2)
        if rel_b1 and crit1_txt and src_r1 and src_r2:
            asst2 = f"### 外科修补 Diff `{r1_py.name}`\n```diff\n{diff_txt}\n```" if (diff_txt and len(diff_txt) <= 13000) else f"```python\n{src_r2}\n```"
            u_m1 = (
                f"请先对原创资产 `{slug}`（{spec['title']}，`{mode}` 模式）的 R1 六视角 RayFlock Cycles 审校板执行严苛视觉诊断，"
                "给出 10 分制诚实评分与 P0/P1 定向返修清单。"
            )
            u_m2 = (
                f"请严格按上面所有 P0/P1 返修清单，对 R1 源码 `{r1_py.name}` 实施精准外科修补（保持零 Z-fighting、1.0 OBB 连通与 0 像素缺陷）：\n\n"
                f"```python\n{src_r1}\n```"
            )
            msgs_m = [
                {"role": "system", "content": SYSTEM_ROUTE_B},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": u_m1}]},
                {"role": "assistant", "content": crit1_txt[:3400]},
                {"role": "user", "content": u_m2},
                {"role": "assistant", "content": asst2},
            ]
            est_m = estimate_tokens_messages(msgs_m, 1)
            if est_m <= 13500 and not find_leaks_lib_a(json.dumps(msgs_m, ensure_ascii=False)):
                sft_rows.append({
                    "id": f"v4_w2_mt_{slug}",
                    "library": "A",
                    "track": "track_f_v4_wave2",
                    "sample_kind": "multiturn_loop",
                    "sub_track": f"track_f_wave2_multiturn_{cat}",
                    "source_model": "gemini-neon-wave2",
                    "asset_id": aid,
                    "stage": "wave2_multiturn",
                    "images": [rel_b1],
                    "messages": msgs_m,
                    "evidence": {
                        "astra_commentary": [plan_txt[:1500]] if plan_txt else [],
                        "astra_summaries": [],
                        "after_images": [rel_b2] if rel_b2 else [],
                        "audit_outputs": [crit2_txt[:1500]] if crit2_txt else [],
                        "modified_files": [r1_py.name, r2_py.name],
                        "source_origin": f"wave2/{slug}",
                    },
                    "pre_cot_tokens": est_m,
                })
                counts["w2_multiturn"] += 1

        # 5. Multimodal Visual DPO Pair (R1 rejected vs R2 chosen)
        if rel_b1 and crit1_txt and src_r1 and src_r2 and src_r1 != src_r2:
            dpo_prompt = [
                {"role": "system", "content": SYSTEM_ROUTE_B},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {
                            "type": "text",
                            "text": (
                                f"请依据原创资产 `{slug}`（{spec['title']}）的 R1 六视角审校板与盲审返修清单，输出修正后的完整 `mc3d_craft.py` 脚本：\n\n"
                                f"{crit1_txt[:2200]}"
                            ),
                        },
                    ],
                },
            ]
            if estimate_tokens_messages(dpo_prompt + [{"role": "assistant", "content": src_r2}], 1) <= 13500:
                dpo_rows.append({
                    "id": f"dpo_v4_w2_{slug}",
                    "track": "track_f_dpo_wave2",
                    "asset_id": aid,
                    "images": [rel_b1],
                    "prompt": dpo_prompt,
                    "chosen": [{"role": "assistant", "content": f"```python\n{src_r2}\n```"}],
                    "rejected": [{"role": "assistant", "content": f"```python\n{src_r1}\n```"}],
                })
                counts["w2_dpo"] += 1

    out_sft = V4_WORK_DIR / "dossiers_wave2.jsonl"
    with out_sft.open("w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out_dpo = V4_WORK_DIR / "dpo_wave2.jsonl"
    with out_dpo.open("w", encoding="utf-8") as f:
        for r in dpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps({
        "wave2_sft_total": len(sft_rows),
        "wave2_dpo_total": len(dpo_rows),
        "counters": dict(counts),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
