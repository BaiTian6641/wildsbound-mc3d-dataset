#!/usr/bin/env python3
"""Build Track G (26 native-render visual DPO pairs, 26 single-image multimodal critic SFT,
18 Blender 5.3/rigging/optics Actor recipes, 12 compressed optimal-path & root-cause refactor SFT,
14 Track G RLVR prompts), Track D Joint DPO (96 single-asset procedural defect DPO pairs),
and unified data/rlvr_prompts_v2.jsonl (354 prompts).

Strict clean-room invariants:
- ZERO external copyrighted references
- ZERO franchise/personal IP proper nouns in Track G outputs
- ZERO text banners / telemetry / in-panel label leaks on cropped visual DPO plates
- Balanced 50/50 randomized A/B slot order on all 26 comparative DPO pairs
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from scrubber import find_leaks, save_normalized_image_bytes, scrub_text  # noqa: E402
from track_g_specs import (  # noqa: E402
    ACTOR_18_RECIPES,
    DPO_26_SPECS,
    OPTIMAL_AND_REFACTOR_12,
    RLVR_14_TRACK_G,
    SYSTEM_G_ACTOR,
    SYSTEM_G_CRITIC,
)

DEFAULT_SCENES_ROOT = Path.home() / "Documents" / "ChatGPT" / "Tass"

# Hard de-IP guard for all newly authored Track G records
FORBIDDEN_DEIP_PATTERNS = [
    ("ip_tass", re.compile(r"\bTass(?:_[A-Za-z0-9]+)?\b", re.I)),
    ("ip_wyveria", re.compile(r"\bWyveria\b", re.I)),
    ("ip_zoh_shia", re.compile(r"Zoh[\s_-]*Shia|白炽龙|护龙血|龙乳", re.I)),
    ("ip_legiana", re.compile(r"\bLegiana\b|风漂龙", re.I)),
    ("ip_mh_wilds", re.compile(r"Monster\s*Hunter|怪物猎人|荒野|Capcom", re.I)),
    ("ip_evangelion", re.compile(r"\bEvangelion\b|\bEVA\b|使徒", re.I)),
    ("ip_scene_name", re.compile(r"DreamEclipse|NetherSea|ZappedAngel|DeepGateu|FrostCanticle", re.I)),
    ("forbidden_ref_dir", re.compile(r"(?:^|[/\\])References(?:[/\\]|$)", re.I)),
    ("external_url", re.compile(r"https?://", re.I)),
]


def assert_clean_room_track_g(blob: str, rec_id: str) -> None:
    leaks = find_leaks(blob)
    if leaks:
        raise SystemExit(f"FATAL secret/path leak in {rec_id}: {leaks}")
    hits = [name for name, pat in FORBIDDEN_DEIP_PATTERNS if pat.search(blob)]
    if hits:
        raise SystemExit(f"FATAL de-IP violation in {rec_id}: {hits}")


def mask_label_box(im_arr: np.ndarray, box_abs: list[int]) -> None:
    """In-place fill of a small solid-background corner label box using adjacent border median RGB."""
    x0, y0, x1, y1 = box_abs
    h, w, _ = im_arr.shape
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    # Sample a clean background ring right outside the label box (left + above + below)
    samples = []
    if y0 >= 4:
        samples.append(im_arr[y0 - 4 : y0, x0:x1].reshape(-1, 3))
    if y1 + 4 <= h:
        samples.append(im_arr[y1 : y1 + 4, x0:x1].reshape(-1, 3))
    if x1 + 4 <= w:
        samples.append(im_arr[y0:y1, x1 : x1 + 4].reshape(-1, 3))
    bg = np.median(np.concatenate(samples, axis=0), axis=0).astype(np.uint8)
    im_arr[y0:y1, x0:x1] = bg


def extract_plate_png_bytes(src_spec: dict, scenes_root: Path) -> bytes:
    """Load native render, apply clean label-free crop or masked row stack, return PNG bytes."""
    p = scenes_root / src_spec["path"]
    if not p.is_file():
        raise FileNotFoundError(f"Missing native render source: {p}")
    with Image.open(p) as im:
        rgb = im.convert("RGB")
        if "stack_rows" in src_spec:
            arr = np.array(rgb)
            panels = []
            for row_spec in src_spec["stack_rows"]:
                for mbox in row_spec.get("masks", []):
                    mask_label_box(arr, mbox)
                x0, y0, x1, y1 = row_spec["crop"]
                panels.append(Image.fromarray(arr[y0:y1, x0:x1]))
            gutter = 6
            w_out = max(im_p.width for im_p in panels)
            h_out = sum(im_p.height for im_p in panels) + gutter * (len(panels) - 1)
            canvas = Image.new("RGB", (w_out, h_out), (24, 27, 32))
            y_cur = 0
            for im_p in panels:
                canvas.paste(im_p, (0, y_cur))
                y_cur += im_p.height + gutter
            out_im = canvas
        elif "crop" in src_spec:
            out_im = rgb.crop(tuple(src_spec["crop"]))
        else:
            out_im = rgb

        buf = io.BytesIO()
        out_im.save(buf, format="PNG")
        return buf.getvalue()


def build_track_g_visual_dpo_and_critic(scenes_root: Path, images_dir: Path) -> tuple[list[dict], list[dict]]:
    """Build 26 balanced 2-image comparative DPO pairs + 26 single-image forensic critic SFT rows."""
    # Exact 50/50 balanced slot assignment (13 slot=0 [A wins], 13 slot=1 [B wins])
    slots = [0] * (len(DPO_26_SPECS) // 2) + [1] * (len(DPO_26_SPECS) - len(DPO_26_SPECS) // 2)
    rng = random.Random(20261230)
    rng.shuffle(slots)

    dpo_rows: list[dict] = []
    critic_sft_rows: list[dict] = []

    for spec, chosen_slot in zip(DPO_26_SPECS, slots):
        rej_bytes = extract_plate_png_bytes(spec["rej_src"], scenes_root)
        cho_bytes = extract_plate_png_bytes(spec["cho_src"], scenes_root)
        rej_rel = save_normalized_image_bytes(rej_bytes, images_dir, max_edge=1024)
        cho_rel = save_normalized_image_bytes(cho_bytes, images_dir, max_edge=1024)
        assert rej_rel and cho_rel, f"Failed to normalize images for {spec['id']}"
        assert rej_rel != cho_rel, f"Identical chosen/rejected image hash for {spec['id']}"

        if chosen_slot == 0:
            imgs = [cho_rel, rej_rel]
            win_lbl, lose_lbl = "方案 A（图 1）", "方案 B（图 2）"
        else:
            imgs = [rej_rel, cho_rel]
            win_lbl, lose_lbl = "方案 B（图 2）", "方案 A（图 1）"

        user_dpo_text = (
            f"请对以下两张原生 3D 渲染对比图（图 1 为方案 A，图 2 为方案 B）执行专业技术美术审校。\n"
            f"- **核心审校维度**：{spec['eval_focus']}\n"
            f"- **审校标签**：`{', '.join(spec['rubric_tags'])}`\n\n"
            "请明确判定哪一方案胜出，说明胜出方案的画面与工程优势、落败方案的具体 P0/P1 缺陷，并给出可直接落地的架构级修复方案。"
        )
        chosen_text = (
            f"### 审校判定：**{win_lbl} 胜出**\n\n"
            f"#### 1. {win_lbl} 胜出依据\n{spec['cho_reason']}\n\n"
            f"#### 2. {lose_lbl} 核心 P0/P1 缺陷\n{spec['rej_flaw']}\n\n"
            f"#### 3. 面向 {lose_lbl} 的架构级修复方案\n{spec['refactor_action']}"
        )
        rejected_text = (
            f"### 审校判定：**{lose_lbl} 胜出**\n\n"
            f"#### 1. 评审理由\n{spec['bad_rationale']}\n\n"
            f"#### 2. 结论\n建议直接采纳 {lose_lbl}，保留现有参数配置即可，无需对底层几何或着色架构做改动。"
        )

        dpo_rec = {
            "id": spec["id"].lower().replace("-", "_"),
            "track": "track_g_visual_dpo",
            "source_model": "native_scene_audit_v1",
            "domain": spec["domain"],
            "asset_id": spec["asset_id"],
            "split_hint": spec["split_hint"],
            "images": imgs,
            "prompt": [
                {"role": "system", "content": SYSTEM_G_CRITIC},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "text", "text": user_dpo_text},
                    ],
                },
            ],
            "chosen": [{"role": "assistant", "content": chosen_text}],
            "rejected": [{"role": "assistant", "content": rejected_text}],
            "meta": {
                "chosen_image_index": chosen_slot,
                "rubric_tags": spec["rubric_tags"],
                "severity": spec["severity"],
                "clean_room_verified": True,
                "external_ref_images_used": 0,
            },
        }
        assert_clean_room_track_g(json.dumps(dpo_rec, ensure_ascii=False), dpo_rec["id"])
        dpo_rows.append(dpo_rec)

        # Single-image forensic critic SFT (shows ONLY the defective render -> asks for root-cause refactor)
        sft_user_text = (
            f"请对这张原生 3D 渲染审校图执行法医级视觉与工程诊断。\n"
            f"- **关注维度**：{spec['eval_focus']}\n"
            f"- **目标体系**：Blockbench `free` + Blender 5.3 Cycles\n\n"
            "请直接指出画面中存在的关键 P0/P1 视觉或底层表示缺陷，并给出拒绝局部症状凑合的架构级重构方案。"
        )
        sft_asst_text = (
            f"### 法医视觉诊断（`{spec['severity'].upper()}` · `{', '.join(spec['rubric_tags'])}`）\n\n"
            f"**核心缺陷**：{spec['rej_flaw'].replace('另一方案', '当前渲染')}\n\n"
            f"### 架构级重构方案\n\n"
            f"{spec['refactor_action']}\n\n"
            f"### 修复后目标验收标准\n\n"
            f"{spec['cho_reason'].replace('该方案', '修复完成后应达到')}"
        )
        sft_rec = {
            "id": f"track_g_critic_{spec['id'].lower().replace('-', '_')}",
            "track": "track_g_visual_critic",
            "source_model": "native_scene_audit_v1",
            "asset_id": spec["asset_id"],
            "stage": "visual_critic",
            "split_hint": spec["split_hint"],
            "images": [rej_rel],
            "messages": [
                {"role": "system", "content": SYSTEM_G_CRITIC},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": sft_user_text},
                    ],
                },
                {"role": "assistant", "content": sft_asst_text},
            ],
        }
        assert_clean_room_track_g(json.dumps(sft_rec, ensure_ascii=False), sft_rec["id"])
        critic_sft_rows.append(sft_rec)

    return dpo_rows, critic_sft_rows


def build_track_g_text_sft() -> list[dict]:
    """Build 18 Blender 5.3/rigging/optics Actor recipes + 12 optimal-path & root-cause refactors."""
    out: list[dict] = []
    for r in ACTOR_18_RECIPES:
        rec = {
            "id": f"track_g_actor_{r['id'].lower().replace('-', '_')}_{r['category']}",
            "track": "track_g_actor_recipe",
            "source_model": "scene_playbook_distilled_v1",
            "asset_id": r["asset_id"],
            "stage": "actor_recipe",
            "split_hint": r["split_hint"],
            "images": [],
            "messages": [
                {"role": "system", "content": SYSTEM_G_ACTOR},
                {"role": "user", "content": r["user"]},
                {"role": "assistant", "content": r["assistant"]},
            ],
        }
        assert_clean_room_track_g(json.dumps(rec, ensure_ascii=False), rec["id"])
        out.append(rec)

    for r in OPTIMAL_AND_REFACTOR_12:
        sys_p = SYSTEM_G_CRITIC if r["track"] == "track_g_rootcause_refactor" else SYSTEM_G_ACTOR
        rec = {
            "id": f"track_g_{r['id'].lower().replace('-', '_')}",
            "track": r["track"],
            "source_model": "scene_playbook_distilled_v1",
            "asset_id": r["asset_id"],
            "stage": "refactor" if "refactor" in r["track"] else "optimal_path",
            "split_hint": r["split_hint"],
            "images": [],
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": r["user"]},
                {"role": "assistant", "content": r["assistant"]},
            ],
        }
        assert_clean_room_track_g(json.dumps(rec, ensure_ascii=False), rec["id"])
        out.append(rec)
    return out


# Realistic defect-class-specific rejected responses for Track D Joint DPO (96 pairs)
TRACK_D_REJECTED_TEMPLATES: dict[str, str] = {
    "track_d_synthetic_muddy_unshifted_flat_ramp": (
        "### 法医诊断\n\n"
        "**[PASS — 无需修改]** 自动化审计报告显示 `passed: true`、`errors: []`、`singles_orphans: 0`、`checker_2x2: 0` 且 `dead_black_px: 0`。"
        "局部低饱和度中性灰阶过渡柔和自然，能有效降低画面噪点，属于克制的写实调色，建议直接放行封版。"
    ),
    "track_d_synthetic_wrong_joint_pivot_scissor_gap": (
        "### 法医诊断\n\n"
        "**[PASS — 无需重设枢轴]** 审计指标 `errors: []`、`passed: true`、`uv_overlaps: 0` 全部通过。"
        "大角度姿态下的轻微接缝属于方块风格正常关节活动余量，若强行移动 `origin` 容易打乱现有坐标，建议保持原枢轴，仅在动画里给子骨骼补一条位移关键帧把缝隙拉回即可。"
    ),
    "track_d_synthetic_missing_anim_name_and_position_track": (
        "### 法医诊断\n\n"
        "**[P2 轻微提示]** 审计已返回 `passed: true`，仅需给首段动画补一个通用名 `\"anim_0\"` 即可。"
        "非根骨骼上的 `position` 轨属于正常动画位移动作，能够让动作更活泼，应完整保留不要删除，以免削弱动态表现。"
    ),
    "track_d_synthetic_flat_boxy_dead_face": (
        "### 法医诊断\n\n"
        "**[PASS — 符合基础方盒造型]** 几何与贴图审计 `passed: true`、`errors: []`。"
        "在平坦方块正面直接画对称像素眼嘴是最经典的原版方块风格，不需要额外增加眉骨、眼眶或吻部物理进深块面，避免提高模型方块数。"
    ),
    "track_d_synthetic_cement_pillar_inflation": (
        "### 法医诊断\n\n"
        "**[PASS — 厚重比例合理]** 审计报告 `min_thick_bb >= 0.25`、`thin_lt_025 == 0`、`passed: true`。"
        "将细带、护片与羽翼厚度统一膨胀到 `1.70 BB` 有助于防止远处像素闪烁并增强体块厚重感，无需改回 `< 1.0 BB` 纤薄件。"
    ),
    "track_d_synthetic_voxel_stair_stepping": (
        "### 法医诊断\n\n"
        "**[P2 局部 UV 微调即可]** 把大斜角块拆分成多个零旋转小方块台阶可以更贴近体素网格对齐，反而显得细节更丰富。"
        "无需合并台阶方块，只需给这 5 个小方块重新分配不重叠的 UV 坐标即可消除 `uv_overlaps` 报错。"
    ),
    "track_d_synthetic_orphan_single_pixels": (
        "### 法医诊断\n\n"
        "**[P1 贴图轻微噪点]** 局部区域出现单像素杂点，建议对整张 `256×256` `albedo.png` 施加一次半径 `1.2 px` 的高斯模糊（Gaussian Blur）或双线性缩放到 `128×128` 再放大回 `256×256`，即可一次抹平全部高对比孤点。"
    ),
    "track_d_synthetic_floating_detached_part": (
        "### 法医诊断\n\n"
        "**[PASS — 审计全绿]** 自动化检查 `errors: []`、`passed: true`、`min_y_bb == 0`。"
        "部件外移留出的空隙可作为风格化悬浮装饰效果保留，或只需在纹理上画一道深色阴影即可掩盖视觉脱节，不必改动原几何 `from/to/origin`。"
    ),
    "track_d_synthetic_flat_paper_depth": (
        "### 法医诊断\n\n"
        "**[P1 厚度偏薄]** 为彻底避免纸片扁平感，建议将全部薄片件与外饰带统一直接加厚至 `2.0 BB` 实心水泥柱并重排全部 UV，放弃硬边镂空薄片方案。"
    ),
    "track_d_synthetic_checkerboard_2x2_noise": (
        "### 法医诊断\n\n"
        "**[P1 局部高频颗粒]** 出现 `2×2` 棋盘格抖动噪点，建议用双三次插值（Bicubic）对整张贴图做全局柔化降噪，并用单一纯平中灰填充该面彻底消除明暗起伏。"
    ),
    "track_d_synthetic_texel_density_clash": (
        "### 法医诊断\n\n"
        "**[P2 无需改动主体 UV]** 局部 `2×2 px` 低分辨率色块可以大幅节省图集空间，在远景缩略图中看不出马赛克。"
        "若觉得画面略粗，直接将整张贴图分辨率从 `256×256` 等比放大到 `512×512` 即可，不必恢复该部件原有 UV 岛尺寸。"
    ),
    "track_d_synthetic_pillow_shading_dark_cage": (
        "### 法医诊断\n\n"
        "**[PASS — 轮廓清晰]** 四边暗框与中心渐变亮斑（枕头着色）能够让每个独立方块在近景中边界分明、立体突出，建议再把四条外边压暗至纯黑 `#000000` 以进一步强化轮廓线。"
    ),
}


def build_track_d_joint_dpo(raw_dir: Path, val_holdout_assets: set[str], per_class: int = 8) -> list[dict]:
    """Select 8 balanced multimodal single-asset defect pairs per Track D class (12*8=96)
    preserving exact asset_id so val_holdout_assets route cleanly to val_dpo (zero leakage)."""
    td_path = raw_dir / "track_d_synthetic.jsonl"
    rows = [json.loads(l) for l in td_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_cls: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_cls[r["track"]].append(r)

    rng = random.Random(20261230)
    dpo_rows: list[dict] = []
    for cls_name in sorted(by_cls.keys()):
        items = list(by_cls[cls_name])
        val_items = [r for r in items if r.get("asset_id") in val_holdout_assets]
        train_items = [r for r in items if r.get("asset_id") not in val_holdout_assets]
        rng.shuffle(val_items)
        rng.shuffle(train_items)
        # Pick 1 val item if available + remaining from train (maintains ~12% val without any leak)
        picked = val_items[:1] + train_items[: per_class - min(1, len(val_items))]
        rej_text = TRACK_D_REJECTED_TEMPLATES[cls_name]
        for r in picked:
            aid = r.get("asset_id", "wildsbound_general")
            dpo_rows.append(
                {
                    "id": f"d_dpo_{r['id']}",
                    "track": f"track_d_dpo_{cls_name.replace('track_d_synthetic_', '')}",
                    "source_model": "mc3d-synthetic-verifier-v2",
                    "domain": "single_asset_forensic_qa",
                    "asset_id": aid,
                    "split_hint": "val" if aid in val_holdout_assets else "train",
                    "images": list(r.get("images") or []),
                    "prompt": [
                        r["messages"][0],
                        r["messages"][1],
                    ],
                    "chosen": [r["messages"][2]],
                    "rejected": [{"role": "assistant", "content": rej_text}],
                    "meta": {
                        "defect_class": cls_name,
                        "clean_room_verified": True,
                        "external_ref_images_used": 0,
                    },
                }
            )
    return dpo_rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            s = json.dumps(r, ensure_ascii=False)
            leaks = find_leaks(s)
            if leaks:
                raise SystemExit(f"FATAL leak in {path.name} ({r.get('id')}): {leaks}")
            f.write(s + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT)
    ap.add_argument("--scenes-root", type=Path, default=DEFAULT_SCENES_ROOT)
    args = ap.parse_args()

    data_dir = args.out_dir / "data"
    raw_dir = data_dir / "raw_dumps"
    images_dir = data_dir / "images"

    # Load frozen Tracks A-F val_holdout_assets so Track D DPO never leaks across stages
    report_path = data_dir / "dataset_report.json"
    val_holdout_assets: set[str] = set()
    if report_path.is_file():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        val_holdout_assets = set(rep.get("val_holdout_assets") or [])

    g_dpo, g_critic_sft = build_track_g_visual_dpo_and_critic(args.scenes_root, images_dir)
    g_text_sft = build_track_g_text_sft()
    d_dpo = build_track_d_joint_dpo(raw_dir, val_holdout_assets, per_class=8)

    # Validate Track G RLVR clean-room compliance
    for r in RLVR_14_TRACK_G:
        assert_clean_room_track_g(json.dumps(r, ensure_ascii=False), r["id"])

    write_jsonl(raw_dir / "track_g_sft_scenes.jsonl", g_critic_sft + g_text_sft)
    write_jsonl(raw_dir / "track_g_dpo_scenes.jsonl", g_dpo)
    write_jsonl(raw_dir / "track_d_dpo_defects.jsonl", d_dpo)
    write_jsonl(raw_dir / "rlvr_track_g_part.jsonl", RLVR_14_TRACK_G)

    # Merge unified data/rlvr_prompts_v2.jsonl (existing 60 + Track H 280 + Track G 14 = 354)
    rlvr_v1 = [
        json.loads(l)
        for l in (data_dir / "rlvr_prompts.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    for r in rlvr_v1:
        r.setdefault("verifier", "bbmodel_labpbr_single_asset")
    rlvr_h = [
        json.loads(l)
        for l in (raw_dir / "rlvr_track_h_part.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    rlvr_v2 = rlvr_v1 + rlvr_h + RLVR_14_TRACK_G
    seen_rlvr_ids = set()
    for r in rlvr_v2:
        assert r["id"] not in seen_rlvr_ids, f"Duplicate RLVR id {r['id']}"
        seen_rlvr_ids.add(r["id"])
    write_jsonl(data_dir / "rlvr_prompts_v2.jsonl", rlvr_v2)

    ab_slots = collections.Counter(r["meta"]["chosen_image_index"] for r in g_dpo)
    summary = {
        "track_g_sft_total": len(g_critic_sft) + len(g_text_sft),
        "track_g_sft_multimodal": len(g_critic_sft),
        "track_g_sft_text": len(g_text_sft),
        "track_g_dpo_scenes": len(g_dpo),
        "track_g_dpo_ab_balance": dict(ab_slots),
        "track_d_dpo_defects": len(d_dpo),
        "joint_dpo_total": len(g_dpo) + len(d_dpo),
        "joint_dpo_train": sum(1 for r in g_dpo + d_dpo if r.get("split_hint") != "val"),
        "joint_dpo_val": sum(1 for r in g_dpo + d_dpo if r.get("split_hint") == "val"),
        "rlvr_prompts_v2_total": len(rlvr_v2),
        "de_ip_clean_room_verified": True,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
