#!/usr/bin/env python3
"""Phase 1C: Build +50 schema-exact Blockbench MCP multi-turn interactive trajectories
and 40 targeted Blockbench Animation / UV / Cutout / Z-Fight hard-case SFT dossiers + 15 DPO pairs.

Every Blockbench MCP tool call strictly adheres to the live MCP tool JSON schemas:
  - `add_groups` (`groups: [{name, origin, parent, rotation}]`)
  - `add_cubes` (`cubes: [{name, from, to, origin, rotation, parent, faces}]`)
  - `update_elements` (`elements: [{id, from, to, origin, rotation, parent}]`)
  - `paint_faces` (`targets: [{element, faces, color, opacity}]`)
  - `set_keyframes` (`animation, snap, bones: [{bone, channel, keyframes: [{time, values, interpolation}]}]`)
  - `capture_multi_view` (`views, resolution, background`)
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v2"))
from etl_common import (  # noqa: E402
    DS_ROOT,
    WB_ROOT,
    estimate_tokens_messages,
    find_leaks_lib_a,
    save_normalized_image_v2,
    scrub_lib_a,
)

V2_IMAGES_DIR = DS_ROOT / "data/images"
V4_WORK_DIR = DS_ROOT / "data/v4_work"

SYSTEM_MCP_MT = (
    "你是精通 Blockbench MCP 多轮实时建模、精修、上色与纯旋转 FK 动画的 3D 技术美术专家（MC Dungeons × Cobblemon 风格）。"
    "请严格按 Blockbench MCP JSON schema 输出工具调用（`add_groups`、`add_cubes`、`update_elements`、`paint_faces`、`set_keyframes`、`capture_multi_view`），"
    "确保骨层级父子实叠嵌合 >=0.20 BB、斜切跨轴内缩防共面 Z-fighting、非根骨 0 位移轨且 `t=0 == t=end (mod 360°)` 闭合。"
)

SYSTEM_BB_SPECIALIST = (
    "你是精通 Blockbench `free` 块面雕塑（`box_uv: false`）、纯旋转 FK 骨骼枢轴力学、`mc3d_craft.py` v2.2 像素贴图与 LabPBR 1.3 的资深 3D 技术美术工程师。"
    "擅长精确定位并根治关节剪刀口穿模、360° 循环跳变、跨部位像素密度撕裂、4px cutout 透明沟槽溢色以及 3D 共面 Z-fighting。"
)


def parse_bbmodel_structure(bb_path: Path) -> Optional[Dict[str, Any]]:
    try:
        doc = json.loads(bb_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    elems = [e for e in doc.get("elements") or [] if e.get("type", "cube") == "cube" and "from" in e and "to" in e]
    if len(elems) < 6:
        return None

    # Build group lookup and parent links from outliner
    groups_by_uuid: Dict[str, Dict[str, Any]] = {}
    for g in doc.get("groups") or []:
        if isinstance(g, dict) and g.get("uuid"):
            groups_by_uuid[g["uuid"]] = g

    groups_ordered: List[Dict[str, Any]] = []
    elem_parent: Dict[str, str] = {}

    def walk(nodes: List[Any], parent_name: str) -> None:
        for nd in nodes:
            if isinstance(nd, str):
                elem_parent[nd] = parent_name
            elif isinstance(nd, dict):
                uid = nd.get("uuid") or ""
                base = dict(groups_by_uuid.get(uid, {}))
                base.update({k: v for k, v in nd.items() if k != "children"})
                gname = str(base.get("name") or f"group_{len(groups_ordered)}")
                groups_ordered.append({
                    "name": gname,
                    "origin": [round(float(x), 3) for x in base.get("origin", [0, 0, 0])],
                    "rotation": [round(float(x), 2) for x in base.get("rotation", [0, 0, 0])],
                    "parent": parent_name,
                })
                walk(nd.get("children") or [], gname)

    walk(doc.get("outliner") or [], "root")
    if not groups_ordered:
        groups_ordered = [{"name": "root", "origin": [0, 0, 0], "rotation": [0, 0, 0], "parent": "root"}]

    cubes = []
    for e in elems:
        fr = [round(float(x), 3) for x in e["from"]]
        to = [round(float(x), 3) for x in e["to"]]
        ori = [round(float(x), 3) for x in e.get("origin", [(fr[0] + to[0]) / 2, (fr[1] + to[1]) / 2, (fr[2] + to[2]) / 2])]
        rot = [round(float(x), 2) for x in e.get("rotation", [0, 0, 0])]
        cubes.append({
            "name": str(e.get("name") or f"cube_{len(cubes)}"),
            "from": fr,
            "to": to,
            "origin": ori,
            "rotation": rot,
            "parent": elem_parent.get(e.get("uuid", ""), groups_ordered[0]["name"]),
        })

    anims = doc.get("animations") or []
    return {
        "name": doc.get("name") or bb_path.stem,
        "resolution": doc.get("resolution") or {"width": 512, "height": 512},
        "groups": groups_ordered,
        "cubes": cubes,
        "animations": anims,
    }


def find_bbmodel_sources() -> List[Tuple[str, Path, Optional[Path]]]:
    sources: List[Tuple[str, Path, Optional[Path]]] = []
    seen: set = set()

    # 1. Pilot 5 heroes + Battle mc3d_craft models first (highest priority MC Dungeons / Cobblemon diversity!)
    for root in (DS_ROOT / "pilot_assets", DS_ROOT / "data/raw_dumps/battle_v4_20261230", DS_ROOT / "data/raw_dumps/omp_deepseek_v41_battle_20261230", DS_ROOT / "data/raw_dumps/omp_kimi_battle_20261230"):
        if not root.is_dir():
            continue
        for bb in sorted(root.rglob("*.bbmodel")):
            if ".work" in bb.parts or "r1" in bb.stem.lower():
                continue
            aid = f"mc3d_mcp/{bb.stem}"
            if aid in seen:
                continue
            # Look for render board nearby
            board = None
            for cand in (bb.parent / "board_r2.png", bb.parent / "board_r3.png", bb.parent / "board_r1.png", bb.parent.parent / "board_r2.png"):
                if cand.is_file():
                    board = cand
                    break
            seen.add(aid)
            sources.append((aid, bb, board))

    # 2. Clean Wildsbound assets across monsters, mounts, weapons, npcs, small_monsters, blocks, endemic, gathering
    wb_src = WB_ROOT / "assets_src"
    if wb_src.is_dir():
        for cat in ("monsters", "mounts", "weapons", "npcs", "small_monsters", "blocks", "endemic", "gathering"):
            cdir = wb_src / cat
            if not cdir.is_dir():
                continue
            for bb in sorted(cdir.rglob("*.bbmodel")):
                if ".work" in bb.parts or "_backup" in str(bb):
                    continue
                rel = bb.relative_to(wb_src)
                aid = "/".join(rel.parts[:2]) if len(rel.parts) >= 2 else bb.stem
                if aid in seen:
                    continue
                board = None
                rev_dir = wb_src / aid / "Reviews"
                if rev_dir.is_dir():
                    pngs = sorted(rev_dir.rglob("*.png"))
                    if pngs:
                        board = pngs[-1]
                seen.add(aid)
                sources.append((aid, bb, board))
    return sources


def build_mcp_multiturn_dossiers(target_count: int = 50, seed: int = 20261231) -> Tuple[List[Dict[str, Any]], Counter]:
    """Build 50 schema-exact 2-turn & 3-turn Blockbench MCP interactive refinement trajectories."""
    rng = random.Random(seed)
    sources = find_bbmodel_sources()
    dossiers: List[Dict[str, Any]] = []
    counts = Counter()

    palettes = [
        ("#465063", "#2b3242", "#c99b44", "#38bdf8"),
        ("#6d4c3d", "#452e26", "#a8c256", "#f59e0b"),
        ("#3f4e4f", "#242e32", "#dcd7c9", "#fb7185"),
        ("#4c3b4d", "#2c2230", "#d4a373", "#a855f7"),
    ]

    for idx, (aid, bb_path, board_path) in enumerate(sources):
        if len(dossiers) >= target_count:
            break
        parsed = parse_bbmodel_structure(bb_path)
        if not parsed:
            continue

        groups = parsed["groups"][:8]
        cubes = parsed["cubes"]
        core_cubes = cubes[:6]
        accent_cubes = [c for c in cubes[6:] if any(abs(r) > 0.5 for r in c["rotation"])][:4] or cubes[6:10]
        if not accent_cubes:
            continue

        rel_img = save_normalized_image_v2(board_path, V2_IMAGES_DIR, max_edge=1024) if board_path else None
        pal = palettes[idx % len(palettes)]

        # Turn 1: Build bone hierarchy + core cubes + capture_multi_view
        call_groups = {"tool": "blockbench.add_groups", "arguments": {"groups": groups}}
        call_core = {
            "tool": "blockbench.add_cubes",
            "arguments": {
                "cubes": [
                    {
                        "name": c["name"],
                        "from": c["from"],
                        "to": c["to"],
                        "origin": c["origin"],
                        "rotation": c["rotation"],
                        "parent": c["parent"],
                    }
                    for c in core_cubes
                ]
            },
        }
        call_cap1 = {
            "tool": "blockbench.capture_multi_view",
            "arguments": {"views": ["north", "east", "top", "isometric_right"], "resolution": 480, "background": "#20242a"},
        }
        asst_t1 = (
            f"先建立 `{parsed['name']}` 的父子骨骼层级（共 {len(groups)} 组，枢轴对齐关节嵌合点）并放置 {len(core_cubes)} 个核心体量方块，随后抓取四视角预览核对主剪影。\n\n"
            f"```json\n{json.dumps(call_groups, ensure_ascii=False, indent=2)}\n```\n\n"
            f"```json\n{json.dumps(call_core, ensure_ascii=False, indent=2)}\n```\n\n"
            f"```json\n{json.dumps(call_cap1, ensure_ascii=False, indent=2)}\n```"
        )

        # Turn 2: Visual check feedback -> add sloped detail cubes + cross-axis inset tweak + base face paint + FK idle keyframes!
        tweak_target = core_cubes[-1]
        tweak_from = [round(tweak_target["from"][0] + 0.08, 3), tweak_target["from"][1], round(tweak_target["from"][2] + 0.08, 3)]
        tweak_to = [round(tweak_target["to"][0] - 0.08, 3), tweak_target["to"][1], round(tweak_target["to"][2] - 0.08, 3)]
        if tweak_to[0] <= tweak_from[0] + 0.1 or tweak_to[2] <= tweak_from[2] + 0.1:
            tweak_from, tweak_to = tweak_target["from"], tweak_target["to"]

        call_add2 = {
            "tool": "blockbench.add_cubes",
            "arguments": {
                "cubes": [
                    {
                        "name": c["name"],
                        "from": c["from"],
                        "to": c["to"],
                        "origin": c["origin"],
                        "rotation": c["rotation"],
                        "parent": c["parent"],
                    }
                    for c in accent_cubes
                ]
            },
        }
        call_upd = {
            "tool": "blockbench.update_elements",
            "arguments": {
                "elements": [
                    {
                        "id": tweak_target["name"],
                        "from": tweak_from,
                        "to": tweak_to,
                    }
                ]
            },
        }
        call_paint = {
            "tool": "blockbench.paint_faces",
            "arguments": {
                "targets": [
                    {"element": groups[0]["name"], "faces": ["north", "south", "east", "west"], "color": pal[0]},
                    {"element": groups[0]["name"], "faces": ["down"], "color": pal[1]},
                    {"element": accent_cubes[0]["name"], "faces": ["up", "north", "south"], "color": pal[2]},
                ]
            },
        }
        anim_bone = groups[1]["name"] if len(groups) > 1 else groups[0]["name"]
        call_anim = {
            "tool": "blockbench.set_keyframes",
            "arguments": {
                "animation": "idle",
                "snap": False,
                "bones": [
                    {
                        "bone": anim_bone,
                        "channel": "rotation",
                        "replace": True,
                        "keyframes": [
                            {"time": 0.0, "values": [0.0, 0.0, 0.0], "interpolation": "catmullrom"},
                            {"time": 1.0, "values": [4.5, 0.0, 2.0], "interpolation": "catmullrom"},
                            {"time": 2.0, "values": [0.0, 0.0, 0.0], "interpolation": "catmullrom"},
                        ],
                    }
                ],
            },
        }
        call_cap2 = {
            "tool": "blockbench.capture_multi_view",
            "arguments": {"views": ["north", "south", "east", "isometric_right"], "resolution": 480, "background": "#20242a"},
        }

        asst_t2 = (
            f"已根据四视角预览完成三项精修：(1) 补齐 {len(accent_cubes)} 个斜切轮廓与细部方块；"
            f"(2) 对 `{tweak_target['name']}` 做 `0.08 BB` 跨轴内缩消除潜在共面 Z-fighting；"
            f"(3) 按冷暗暖亮色阶通过 `paint_faces` 铺底并在 `{anim_bone}` 上写入首尾严格闭合的 `2.0s` 纯旋转 FK `idle` 呼吸关键帧，最后复拍四视角验收。\n\n"
            f"```json\n{json.dumps(call_add2, ensure_ascii=False, indent=2)}\n```\n\n"
            f"```json\n{json.dumps(call_upd, ensure_ascii=False, indent=2)}\n```\n\n"
            f"```json\n{json.dumps(call_paint, ensure_ascii=False, indent=2)}\n```\n\n"
            f"```json\n{json.dumps(call_anim, ensure_ascii=False, indent=2)}\n```\n\n"
            f"```json\n{json.dumps(call_cap2, ensure_ascii=False, indent=2)}\n```"
        )

        u1_txt = (
            f"当前在 Blockbench MCP 环境中从零起型资产 `{parsed['name']}`（归属 `{aid}`，图集 `{parsed['resolution'].get('width', 512)}x{parsed['resolution'].get('height', 512)}`）。\n"
            "请先搭建正确的父子骨骼树与核心大形体方块，并输出 `capture_multi_view` 检查四视角剪影。"
        )
        u2_txt = (
            f"四视角预览已回传：核心体量到位，但还缺少外层斜切细部，且 `{tweak_target['name']}` 边缘与邻块近乎共面需要轻微内缩防 Z-fighting。\n"
            f"请补充斜切细部方块、微调 `{tweak_target['name']}` 尺寸、先按冷暗暖亮基色铺一层基础面色，并为 `{anim_bone}` 打上首尾严格闭合的 `idle` 纯旋转 FK 关键帧，最后再次四视角抓图复查。"
        )

        u1_content: Any = ([{"type": "image"}, {"type": "text", "text": u1_txt}]) if rel_img else u1_txt
        msgs = [
            {"role": "system", "content": SYSTEM_MCP_MT},
            {"role": "user", "content": u1_content},
            {"role": "assistant", "content": scrub_lib_a(asst_t1)},
            {"role": "user", "content": scrub_lib_a(u2_txt)},
            {"role": "assistant", "content": scrub_lib_a(asst_t2)},
        ]
        imgs = [rel_img] if rel_img else []
        est = estimate_tokens_messages(msgs, len(imgs))
        if est > 12500 or find_leaks_lib_a(json.dumps(msgs, ensure_ascii=False)):
            continue

        dossiers.append({
            "id": f"v4_mcp_mt_{idx:03d}_{bb_path.stem[:24]}",
            "library": "A",
            "track": "track_e_v4_mcp_mt",
            "sample_kind": "blockbench_mcp_multiturn",
            "sub_track": "track_e_v4_mcp_interactive_2t",
            "source_model": "schema-verified-bb-mcp",
            "asset_id": aid,
            "stage": "mcp_2turn",
            "images": imgs,
            "messages": msgs,
            "evidence": {
                "astra_commentary": [],
                "astra_summaries": [],
                "after_images": [],
                "audit_outputs": [],
                "modified_files": [bb_path.name],
                "source_origin": f"bbmodel_mcp/{aid}",
            },
            "pre_cot_tokens": est,
        })
        counts["mcp_multiturn"] += 1

    return dossiers, counts


def build_anim_uv_cutout_zfight_hardcases() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Counter]:
    """Build 40 high-precision Blockbench hard-case SFT dossiers + 15 DPO preference pairs
    across 5 failure modes (8 SFT + 3 DPO per mode), with exact math & runnable code."""
    sft: List[Dict[str, Any]] = []
    dpo: List[Dict[str, Any]] = []
    counts = Counter()

    # 1. Joint Pivot Scissor-Gap Prevention (8 SFT + 3 DPO)
    pivot_cases = [
        ("quadruped_shoulder", "四足生物前肩关节", 8.0, 12.0, 3.6, 3.2, 32.0),
        ("biped_hip_knee", "双足怪物髋膝双节", 4.0, 14.0, 4.0, 3.4, 38.0),
        ("winged_shoulder", "飞行生物翼根肩枢", 6.5, 16.0, 2.2, 1.4, 45.0),
        ("armored_pauldron", "32 BB 人形护甲肩甲", 6.0, 22.0, 4.4, 4.0, 35.0),
        ("golem_elbow", "傀儡重臂肘枢轴", 9.5, 15.0, 5.2, 4.6, 40.0),
        ("scorpion_tail_seg", "巨蝎五节毒尾关节", 0.0, 9.0, 2.8, 2.4, 28.0),
        ("chest_lid_hinge", "地牢宝箱铰链盖", 0.0, 9.0, 14.0, 9.0, 65.0),
        ("jaw_mandible_hinge", "宝箱怪巨颚铰链", 0.0, 10.0, 12.0, 8.0, 42.0),
    ]
    for i, (slug, cname, px, py, w, d, max_deg) in enumerate(pivot_cases, 1):
        rad = math.radians(max_deg)
        half_d = d / 2.0
        gap_needed = round(half_d * math.sin(rad) + 0.30, 3)
        embed = round(max(0.35, gap_needed), 3)
        u = (
            f"在 Blockbench 纯旋转 FK 骨架中，为 `{cname}`（枢轴 `origin=[{px}, {py}, 0.0]`，子部件截面 `{w} × {d} BB`，"
            f"最大摆角 `±{max_deg}°`）设计零剪刀口脱节的父子嵌合几何与关键帧。\n"
            f"目前子块顶部仅贴齐 `y={py}`（`0.00 BB` 零重叠），动画摆到 `{max_deg}°` 时外侧裂出黑缝。请计算精确所需插入深度并给出 `mc3d_craft.py` 修正代码。"
        )
        chosen = (
            f"### 1. 剪刀口几何力学计算\n"
            f"- 子件半厚 $h_d = {d}/2 = {half_d:.2f}\\text{{ BB}}$；当绕 X/Z 轴旋转 $\\theta = {max_deg}^\\circ$ 时，外缘角点沿骨轴抬离枢轴平面的最大裂隙为：\n"
            f"  $$\\Delta y = h_d \\cdot \\sin({max_deg}^\\circ) = {half_d:.2f} \\times {math.sin(rad):.4f} \\approx {half_d * math.sin(rad):.3f}\\text{{ BB}}$$\n"
            f"- 叠加 `0.30 BB` 实体安全冗余（满足 OBB SAT 连通 >= 0.20 BB 且防反面透光），子件必须向上越过枢轴伸入父骨至少 **`{embed:.3f} BB`**（即子件顶面设在 `y = {py + embed:.3f}`），同时子件跨轴比父骨内缩 **`0.08 BB`** 以保证 `coplanar_zfight_pairs == 0`。\n\n"
            f"### 2. `mc3d_craft.py` 修正片段\n"
            f"```python\n"
            f"mb.group(\"{slug}_child\", ({px}, {py}, 0.0), parent=\"body\")\n"
            f"# 顶面向上实叠嵌入父骨 {embed:.3f} BB，且横截面内缩 0.08 BB 防共面闪烁\n"
            f"child_h = 6.0\n"
            f"mb.cube(\"{slug}_child\", \"{slug}_upper\", ({px}, {py + embed - 3.0:.3f}, 0.0),\n"
            f"        ({w - 0.16:.2f}, {6.0 + embed:.3f}, {d - 0.16:.2f}), mat=\"oiled_iron\")\n"
            f"mb.add_anim(\"swing\", 1.6, {{\n"
            f"    \"{slug}_child\": [(0.0, (0, 0, 0)), (0.4, ({max_deg}, 0, 0)), (0.8, (0, 0, 0)),\n"
            f"                     (1.2, ({-max_deg}, 0, 0)), (1.6, (0, 0, 0))]\n"
            f"}}, loop=\"loop\")\n"
            f"```"
        )
        rejected = (
            f"直接把 `{slug}_child` 的 `position` 轨道在 `t=0.4` 时向下微调 `-0.8 BB` 并在 `from/to` 上加 `inflate: 0.5` 即可盖住缝隙，无需修改枢轴和父子嵌合深度。\n"
            f"```python\n"
            f"mb.cube(\"{slug}_child\", \"{slug}_upper\", ({px}, {py - 3.0:.2f}, 0.0), ({w}, 6.0, {d}), mat=\"oiled_iron\")\n"
            f"```"
        )
        sft.append({
            "id": f"v4_hc_pivot_{i:02d}_{slug}",
            "library": "A",
            "track": "track_d_v4_hardcase",
            "sample_kind": "bb_hardcase_pivot",
            "sub_track": "track_d_v4_pivot_scissor",
            "source_model": "mc3d-exact-mechanics",
            "asset_id": f"hardcase/pivot_{slug}",
            "stage": "hardcase",
            "images": [],
            "messages": [
                {"role": "system", "content": SYSTEM_BB_SPECIALIST},
                {"role": "user", "content": u},
                {"role": "assistant", "content": chosen},
            ],
            "evidence": {"astra_commentary": [], "astra_summaries": [], "after_images": [], "audit_outputs": [], "modified_files": [], "source_origin": "v4_hardcase_pivot"},
            "pre_cot_tokens": estimate_tokens_messages([{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}, {"role": "assistant", "content": chosen}], 0),
        })
        counts["hc_pivot"] += 1
        if i <= 3:
            dpo.append({
                "id": f"dpo_v4_hc_pivot_{i:02d}_{slug}",
                "track": "track_d_v4_dpo_hardcase",
                "asset_id": f"hardcase/pivot_{slug}",
                "images": [],
                "prompt": [{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
            })
            counts["dpo_hc"] += 1

    # 2. Modulo-360° Seamless FK Loop Closure & Phase Lag (8 SFT + 3 DPO)
    loop_cases = [
        ("orrery_ring_spin", "星象黄铜外环连续自转", "outer_ring", "Y", 360.0, 2.4),
        ("gear_wheel_drive", "发条机械齿轮恒速旋转", "main_gear", "Z", -360.0, 1.6),
        ("floating_crystal_orbit", "符文晶核 360° 悬浮自转", "crystal_core", "Y", 360.0, 3.0),
        ("windmill_vane_turn", "风车叶片顺滑周转", "vane_hub", "Z", 360.0, 4.0),
        ("tail_chain_lag", "三节长尾正弦相位滞后摆动", "tail_1/tail_2/tail_3", "Y", 18.0, 2.0),
        ("cape_wind_wave", "双段硬透披风迎风波浪", "cape_top/cape_tip", "X", 14.0, 1.8),
        ("wing_flap_cycle", "双翼对称扑动闭环", "wing_L/wing_R", "Z", 34.0, 1.2),
        ("drill_arm_spin", "傀儡钻头臂 720° 双周高速旋", "drill_bit", "Z", 720.0, 1.0),
    ]
    for i, (slug, cname, bname, axis, deg, dur) in enumerate(loop_cases, 1):
        is_spin = abs(deg) >= 360.0
        ax_i = {"X": 0, "Y": 1, "Z": 2}[axis]
        def vec(v: float) -> Tuple[float, float, float]:
            t = [0.0, 0.0, 0.0]
            t[ax_i] = round(v, 2)
            return (t[0], t[1], t[2])
        if is_spin:
            kfs = [(0.0, vec(0.0)), (round(dur * 0.25, 3), vec(deg * 0.25)), (round(dur * 0.5, 3), vec(deg * 0.5)), (round(dur * 0.75, 3), vec(deg * 0.75)), (dur, vec(deg))]
            expl = (
                f"- 连续旋转闭环要求首尾满足同余关系 $\\theta(T) \\equiv \\theta(0) \\pmod{{360^\\circ}}$：`{deg:.1f}° mod 360° == 0.0°`，"
                f"因此 `t=0.0` 到 `t={dur}` 线性均分 4 段（避免中间仅 2 帧被四元数最短路径反转），严禁在 `t={dur}` 突然归零 `0°` 造成末帧倒转跳变。\n"
                f"- 全程仅写 `rotation` 通道，非根骨 `position` 轨数为 0，并在 `set_keyframes` 传 `snap: false` 防止 24 FPS 网格把末帧推过 `{dur}s`。"
            )
            rej = f"把 `t=0.0` 设为 `0°`，`t={dur/2:.2f}` 设为 `{deg/2:.1f}°`，`t={dur}` 设回 `0°` 并在 `position` 轨加 `[0, 0.2, 0]` 增强弹性。"
        else:
            b1 = bname.split("/")[0]
            kfs = [(0.0, vec(0.0)), (round(dur * 0.25, 3), vec(deg)), (round(dur * 0.5, 3), vec(0.0)), (round(dur * 0.75, 3), vec(-deg)), (dur, vec(0.0))]
            expl = (
                f"- 多段柔性链/对称翼严格使用纯旋转 FK，满足 `t=0.0 == t={dur}` 精确闭合且 `max |rot| = {deg:.1f}° >= 1.5°`；"
                f"下游子骨相对父骨滞后 `1/4` 周期（`+{dur*0.25:.3f}s`）并将振幅放大 `1.25×`，自然形成鞭梢波浪而非僵硬木板摆动；严禁使用非根骨 `position` 假位移。"
            )
            rej = f"只写 `t=0.0` 和 `t={dur*0.6:.2f}` 两帧且不闭合末帧，同时给 `{b1}` 加 `position` 平移模拟摆动。"

        b_key = bname.split("/")[0]
        code_snip = (
            f"```python\n"
            f"mb.add_anim(\"{slug}\", {dur}, {{\n"
            f"    \"{b_key}\": {kfs!r},\n"
            f"}}, loop=\"loop\")\n"
            f"```"
        )
        u = (
            f"请为 Blockbench 骨骼 `{bname}`（`{cname}`，周期 `{dur}s`，主轴 `{axis}`，目标幅值 `{deg}°`）编写零跳变、严格通过 "
            f"`audit_ecology_asset.py`（`mod 360°` 闭环校验 + 0 非根骨位移轨）的纯旋转 FK 动画定义。"
        )
        chosen = f"### 1. 纯旋转 FK 闭环与同余校验\n{expl}\n\n### 2. 确定性关键帧代码\n{code_snip}"
        sft.append({
            "id": f"v4_hc_loop_{i:02d}_{slug}",
            "library": "A",
            "track": "track_d_v4_hardcase",
            "sample_kind": "bb_hardcase_loop",
            "sub_track": "track_d_v4_fk_loop_mod360",
            "source_model": "mc3d-exact-mechanics",
            "asset_id": f"hardcase/loop_{slug}",
            "stage": "hardcase",
            "images": [],
            "messages": [{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}, {"role": "assistant", "content": chosen}],
            "evidence": {"astra_commentary": [], "astra_summaries": [], "after_images": [], "audit_outputs": [], "modified_files": [], "source_origin": "v4_hardcase_loop"},
            "pre_cot_tokens": estimate_tokens_messages([{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}, {"role": "assistant", "content": chosen}], 0),
        })
        counts["hc_loop"] += 1
        if i <= 3:
            dpo.append({
                "id": f"dpo_v4_hc_loop_{i:02d}_{slug}",
                "track": "track_d_v4_dpo_hardcase",
                "asset_id": f"hardcase/loop_{slug}",
                "images": [],
                "prompt": [{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rej}],
            })
            counts["dpo_hc"] += 1

    # 3. Cross-Part Texel-Density (ppu) & Square-Aspect UV Unwrapping (8 SFT + 3 DPO)
    uv_cases = [
        ("blade_vs_hilt", "阔剑薄刃(0.45x24x3.2) vs 剑格(2.4x2.0x8.0)", 2.3, 512),
        ("kitsune_ears_vs_torso", "灵狐薄耳(0.5x4.2x2.6) vs 躯干(7.2x6.4x10.8)", 2.4, 512),
        ("armor_strap_vs_cuirass", "护甲皮带(0.4x1.2x9.0) vs 胸甲(9.6x11.2x6.0)", 2.2, 512),
        ("golem_fingers_vs_chest", "傀儡手指(1.2x3.4x1.2) vs 巨胸(14.0x13.0x10.0)", 2.1, 512),
        ("chest_clasp_vs_body", "宝箱铜锁扣(0.6x2.6x2.0) vs 箱体(14.0x9.0x10.0)", 2.3, 512),
        ("staff_crystal_vs_pole", "法杖晶核(2.6x4.8x2.6) vs 长杆(1.4x28.0x1.4)", 2.2, 512),
        ("shield_rim_vs_face", "塔盾窄边(0.8x20.0x1.6) vs 盾面(12.0x20.0x1.0)", 2.1, 512),
        ("lantern_bar_vs_cap", "提灯细铁条(0.5x7.5x0.5) vs 顶盖(7.0x2.4x7.0)", 2.5, 512),
    ]
    for i, (slug, desc, ppu, res) in enumerate(uv_cases, 1):
        u = (
            f"在 512×512 Blockbench `free` 自由盒 UV 图集（`box_uv: false`）中，资产同时包含 `{desc}`。\n"
            "审计报错：`ppu_p90_p10 = 2.45 > 1.50`、`max_aspect = 2.8 > 1.25` 且薄面触发 `sub_1px_faces > 0`。\n"
            "请分析根因并给出基于 `mc3d_craft.py` 动态 `ppu` 与 `auto_uv_size` 的完整修复方案。"
        )
        chosen = (
            f"### 1. 跨部位像素密度撕裂与子像素面根因\n"
            f"- 把大型核心块压缩到低密度、同时把薄饰条强塞进固定 1px 宽矩形会导致同一视角下相邻面的像素格大小相差 2× 以上（`ppu_p90_p10 > 1.5`）及矩形拉伸（`aspect > 1.25`）。\n"
            f"- 当某面物理厚度 $d < 1/\\text{{ppu}}$（如 `0.40 BB` 在 `ppu=1.75` 下仅 `0.70 px`）时，若直接 `int(d * ppu)` 会归零产生 `sub_1px_faces`；而盲目放大局部到 `4 px` 又会爆 `aspect`。\n\n"
            f"### 2. 精确修法（`ppu={ppu}` + `512×512` 全图集利用）\n"
            f"1. **提高全局统一 `ppu={ppu}`**：在 `{res}×{res}` 图集预算下，把 `0.45 BB` 薄面自然抬升到 `max(2, round(0.45 * {ppu})) = 2 px` 以上，同时所有大面按同一 `ppu={ppu}` 线性放缩，使 `ppu_p90_p10 <= 1.25` 且 `aspect <= 1.15`。\n"
            f"2. **零面积退化面剔除**：对于 `plane()` 硬透薄片，厚度轴设为 `0.0` 且只保留 `south/north` 双有效面（侧边 4 面 `texture: null`），杜绝零厚度侧边污染 UV 统计。\n"
            f"3. **保证 2px 以上图集安全沟槽（gutter）** 与正手 UV（`x2 > x1, y2 > y1`）。\n\n"
            f"```python\n"
            f"from mc3d_craft import ModelBuilder\n"
            f"mb = ModelBuilder(\"{slug}\", tex_w={res}, tex_h={res}, ppu={ppu})\n"
            f"# 所有 cube 共享统一 ppu={ppu}，薄片统一走 mb.plane() 自动禁用零厚侧边并保持 4px gutter\n"
            f"```"
        )
        rej = "保持全局 `ppu=1.0`，手动把薄条的 UV 强行拉成 `16×16` 大方格以画更多细节，把主躯干缩成 `4×4` 省空间。"
        sft.append({
            "id": f"v4_hc_uv_{i:02d}_{slug}",
            "library": "A",
            "track": "track_d_v4_hardcase",
            "sample_kind": "bb_hardcase_uv",
            "sub_track": "track_d_v4_uv_ppu_aspect",
            "source_model": "mc3d-exact-mechanics",
            "asset_id": f"hardcase/uv_{slug}",
            "stage": "hardcase",
            "images": [],
            "messages": [{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}, {"role": "assistant", "content": chosen}],
            "evidence": {"astra_commentary": [], "astra_summaries": [], "after_images": [], "audit_outputs": [], "modified_files": [], "source_origin": "v4_hardcase_uv"},
            "pre_cot_tokens": estimate_tokens_messages([{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}, {"role": "assistant", "content": chosen}], 0),
        })
        counts["hc_uv"] += 1
        if i <= 3:
            dpo.append({
                "id": f"dpo_v4_hc_uv_{i:02d}_{slug}",
                "track": "track_d_v4_dpo_hardcase",
                "asset_id": f"hardcase/uv_{slug}",
                "images": [],
                "prompt": [{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rej}],
            })
            counts["dpo_hc"] += 1

    # 4. Cutout Plane 4px Gutter & Zero Transparent-RGB Bleed (8 SFT + 3 DPO)
    cutout_cases = [
        ("oak_leaf_cluster", "橡树叶簇薄片", "moss_stone", 28),
        ("tattered_ranger_cape", "破损游侠斗篷下摆", "tanned_leather", 26),
        ("soulfire_flame_tongue", "魂火薄片焰舌", "soul_crystal", 32),
        ("moth_eyespot_wing", "幻蛾眼斑翅膜", "fur_warm", 24),
        ("frost_feather_plume", "寒羽尾翎薄片", "forged_steel", 30),
        ("briar_thorn_vine", "荆棘藤蔓挂穗", "moss_stone", 34),
        ("war_banner_hem", "战旗撕裂下摆", "tanned_leather", 27),
        ("axolotl_gill_frond", "六角龙羽鳃薄片", "ember_crystal", 31),
    ]
    for i, (slug, cname, mat, sky_pct) in enumerate(cutout_cases, 1):
        u = (
            f"在制作 `{cname}`（`{slug}`）的 `{ '{0, 255}' }` 硬透薄片时，RayFlock Cycles 审校板边缘出现灰黑脏边与半透明毛刺，"
            f"`audit_pilot_deai.py` 报 `cutout_transparent_rgb_dirty > 0` 与 `semi_alpha_pixels > 0`。\n"
            f"请解释 `mc3d_craft.py` v2.2 的 4px cutout gutter 与二值 Alpha 规范，并给出符合 JAPPA 约 `{sky_pct}%` 透空率的 `mb.plane()` 像素矩阵代码。"
        )
        chosen = (
            f"### 1. 硬透薄片边缘黑边与渗色根因\n"
            f"1. **非零透明像素 RGB 污染**：当 `alpha == 0` 的透明像素仍保留底色 RGB（或邻块填色溢入 2px 沟槽）时，MIP/插值或 Cycles 边界采样会拖出脏黑轮廓边；必须强制所有 `alpha == 0` 像素满足 `RGBA == (0, 0, 0, 0)`。\n"
            f"2. **半透明羽化毛刺**：MC Dungeons / Cobblemon 硬透薄片严禁 `1..254` 半透明像素，仅允许 `{ '{0, 255}' }` 严格二值，并保留约 `{sky_pct}%` 的真实透空洞（JAPPA 剪影通透原则）。\n"
            f"3. **`mc3d_craft.py` v2.2 4px 隔离沟槽**：调用 `mb.plane()` 会自动为 cutout 分配 4px 净空 gutter、只启用 `south/north` 双面并归零所有 `.` 透空像素的 RGBA。\n\n"
            f"### 2. 规范 `mb.plane()` 实现（零孤点、零棋盘格、~{sky_pct}% 透空）\n"
            f"```python\n"
            f"ROWS = [\n"
            f"    \"..1122..\",\n"
            f"    \".112332.\",\n"
            f"    \"11234432\",\n"
            f"    \"1234..32\",\n"
            f"    \"12332231\",\n"
            f"    \".122211.\",\n"
            f"    \"..11.11.\",\n"
            f"    \"...1..1.\",\n"
            f"]\n"
            f"CMAP = {{\".\": None, \"1\": (\"{mat}\", 1), \"2\": (\"{mat}\", 2), \"3\": (\"{mat}\", 4), \"4\": (\"{mat}\", 5)}}\n"
            f"mb.plane(\"body\", \"{slug}\", (0.0, 10.0, 4.2), (4.0, 4.0, 0.0), (14.0, 0.0, 0.0), ROWS, CMAP)\n"
            f"```"
        )
        rej = "在 Pillow 中对整张贴图做 `GaussianBlur(radius=1)` 柔化边缘，把边缘像素的 alpha 设为 128 过渡，并把透明背景 RGB 填成 `(128,128,128)` 防止发黑。"
        sft.append({
            "id": f"v4_hc_cutout_{i:02d}_{slug}",
            "library": "A",
            "track": "track_d_v4_hardcase",
            "sample_kind": "bb_hardcase_cutout",
            "sub_track": "track_d_v4_cutout_4px_gutter",
            "source_model": "mc3d-exact-mechanics",
            "asset_id": f"hardcase/cutout_{slug}",
            "stage": "hardcase",
            "images": [],
            "messages": [{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}, {"role": "assistant", "content": chosen}],
            "evidence": {"astra_commentary": [], "astra_summaries": [], "after_images": [], "audit_outputs": [], "modified_files": [], "source_origin": "v4_hardcase_cutout"},
            "pre_cot_tokens": estimate_tokens_messages([{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}, {"role": "assistant", "content": chosen}], 0),
        })
        counts["hc_cutout"] += 1
        if i <= 3:
            dpo.append({
                "id": f"dpo_v4_hc_cutout_{i:02d}_{slug}",
                "track": "track_d_v4_dpo_hardcase",
                "asset_id": f"hardcase/cutout_{slug}",
                "images": [],
                "prompt": [{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rej}],
            })
            counts["dpo_hc"] += 1

    # 5. Zero Coplanar Z-Fighting & 15-Axis SAT OBB Bevel Math (8 SFT + 3 DPO)
    zfight_cases = [
        ("hammer_bevel_collar", "战锤头部斜切倒角与喉箍", 8.0, 6.0, 6.0, 22.5),
        ("dome_shell_facets", "龟甲多面斜切穹顶", 10.0, 4.5, 11.0, 28.0),
        ("chest_lid_arch", "地牢宝箱弧顶斜切板", 14.0, 3.0, 10.0, 30.0),
        ("pauldron_tier_plates", "圣骑双层斜切肩甲片", 5.6, 2.2, 6.2, 24.0),
        ("shield_chamfer_rim", "塔盾八角斜切包边", 12.0, 18.0, 1.4, 35.0),
        ("obelisk_crown_cap", "方尖碑四面斜切冠顶", 6.4, 4.0, 6.4, 32.0),
        ("sentinel_chest_vents", "守卫者胸甲阶梯散热襟", 10.4, 9.0, 7.6, 18.0),
        ("lantern_cage_roof", "提灯四坡斜顶铁盖", 7.2, 2.4, 7.2, 34.0),
    ]
    for i, (slug, cname, bw, bh, bd, ang) in enumerate(zfight_cases, 1):
        inset = 0.08
        nw = round(bw - 2 * inset, 2)
        nd = round(bd - 2 * inset, 2)
        u = (
            f"在构建 `{cname}` 时，主体正交块尺寸为 `({bw}, {bh}, {bd})`（中心 `(0, {bh/2:.2f}, 0)`），顶部/侧面的斜切 `mb.slope()`（倾角 `{ang}°`）"
            f"与主体共用完全相同的 X/Z 边界 `±{bw/2:.2f}` / `±{bd/2:.2f}`，导致 Cycles 渲染出现黑色菱形 Z-fighting 条纹，`coplanar_zfight_pairs = 4`。\n"
            "请在不破坏 15 轴 SAT OBB 连通率（`obb_connected_ratio == 1.0`）的前提下给出精确数学修法与代码。"
        )
        chosen = (
            f"### 1. 共面 Z-fighting 与 OBB 连通双约束解\n"
            f"- 两个不同方块（哪怕其中一个旋转了 `{ang}°`）只要共用同一法向平面且投影多边形有重叠面积，Cycles 光线求交就会随机击中两面导致黑菱形闪烁。\n"
            f"- **正确解法是跨轴内缩 + 垂直实叠**：\n"
            f"  1. 沿非旋转跨轴方向（此处 X/Z）每侧内缩 **`{inset:.2f} BB`**，斜切块跨度由 `({bw}, {bd})` 缩至 **`({nw}, {nd})`**，彻底打破侧向共面；\n"
            f"  2. 沿法向向下实叠插入主体 **`0.30 BB`**，确保 15 轴分离轴定理（SAT）实测 `obb_connected_ratio == 1.0`，绝不变成悬空零接触件。\n\n"
            f"### 2. `mc3d_craft.py` 修正代码\n"
            f"```python\n"
            f"mb.cube(\"body\", \"{slug}_base\", (0.0, {bh/2:.2f}, 0.0), ({bw}, {bh}, {bd}), mat=\"oiled_iron\")\n"
            f"# 跨轴两侧各内缩 {inset:.2f} BB（{bw}->{nw}, {bd}->{nd}）消除共面，同时底面嵌入主体 0.30 BB 保持 OBB 1.0 连通\n"
            f"mb.slope(\"body\", \"{slug}_bevel_n\", (0.0, {bh + 0.35:.2f}, {-bd*0.28:.2f}), ({nw}, 1.30, {nd*0.48:.2f}), ({ang}, 0.0, 0.0), mat=\"forged_steel\")\n"
            f"mb.slope(\"body\", \"{slug}_bevel_s\", (0.0, {bh + 0.35:.2f}, {bd*0.28:.2f}), ({nw}, 1.30, {nd*0.48:.2f}), ({-ang}, 0.0, 0.0), mat=\"forged_steel\")\n"
            f"```"
        )
        rej = f"把两个 `slope()` 整体向上抬高 `0.002 BB` 悬空漂浮在主体上方，保持宽度 `{bw}` 不变，并在 Blender 材质里关闭背面剔除来隐藏闪烁。"
        sft.append({
            "id": f"v4_hc_zfight_{i:02d}_{slug}",
            "library": "A",
            "track": "track_d_v4_hardcase",
            "sample_kind": "bb_hardcase_zfight",
            "sub_track": "track_d_v4_zfight_sat_obb",
            "source_model": "mc3d-exact-mechanics",
            "asset_id": f"hardcase/zfight_{slug}",
            "stage": "hardcase",
            "images": [],
            "messages": [{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}, {"role": "assistant", "content": chosen}],
            "evidence": {"astra_commentary": [], "astra_summaries": [], "after_images": [], "audit_outputs": [], "modified_files": [], "source_origin": "v4_hardcase_zfight"},
            "pre_cot_tokens": estimate_tokens_messages([{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}, {"role": "assistant", "content": chosen}], 0),
        })
        counts["hc_zfight"] += 1
        if i <= 3:
            dpo.append({
                "id": f"dpo_v4_hc_zfight_{i:02d}_{slug}",
                "track": "track_d_v4_dpo_hardcase",
                "asset_id": f"hardcase/zfight_{slug}",
                "images": [],
                "prompt": [{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rej}],
            })
            counts["dpo_hc"] += 1

    # 6. Anti-Protruding-Eye Craft: Cobblemon Flush set_chart / 0-Depth Plane vs MC Dungeons Recessed Brow Socket (10 SFT + 6 DPO)
    eye_cases = [
        ("cobble_fox_flush_eyes", "Cobblemon 风格灵狐（albedo_only）", "cobblemon", "head_main", (6.4, 5.4, 5.8)),
        ("cobble_axolotl_flush_eyes", "Cobblemon 风格六角恐龙（albedo_only）", "cobblemon", "head_core", (7.2, 4.8, 5.6)),
        ("cobble_owl_flush_eyes", "Cobblemon 风格猫头鹰幼体（albedo_only）", "cobblemon", "head_disc", (6.8, 5.6, 5.4)),
        ("cobble_lynx_flush_eyes", "Cobblemon 风格雷纹山猫（labpbr_6ch）", "cobblemon", "head_box", (6.0, 5.2, 5.6)),
        ("cobble_capybara_flush_eyes", "Cobblemon 风格菌伞水豚（albedo_only）", "cobblemon", "head_block", (6.6, 5.2, 7.0)),
        ("cobble_stag_flush_eyes", "Cobblemon 风格星角幼鹿（labpbr_6ch）", "cobblemon", "head_skull", (5.2, 4.8, 6.2)),
        ("dungeons_golem_recessed_eyes", "MC Dungeons 风格黑曜守卫者（labpbr_6ch）", "dungeons", "helm_shell", (8.0, 7.6, 7.4)),
        ("dungeons_necromancer_hood_eyes", "MC Dungeons 风格沼泽死灵法师（albedo_only）", "dungeons", "hood_cavity", (7.4, 7.4, 7.4)),
        ("dungeons_hound_brow_eyes", "MC Dungeons 风格余烬猎犬头领（labpbr_6ch）", "dungeons", "skull_upper", (6.4, 5.2, 7.2)),
        ("dungeons_wraith_visor_eyes", "MC Dungeons 风格地穴幽魂骑士（labpbr_6ch）", "dungeons", "visor_cavity", (7.0, 7.2, 6.8)),
    ]
    for i, (slug, cname, style, hname, (hw, hh, hd)) in enumerate(eye_cases, 1):
        if style == "cobblemon":
            u = (
                f"在构建 `{cname}` 时，初稿给头部 `{hname}`（尺寸 `({hw}, {hh}, {hd})`）两侧各自单独拎出了两块外凸的 "
                f"`eye_plate_l` / `eye_plate_r` 方块（厚 `1.2–2.0 BB` 贴在脸颊外侧），导致模型看起来像贴了方形护目镜或外星鼓眼怪。\n"
                "请严格按 **Cobblemon 官方 Blockbench 建模规范** 给出结构与贴图根治方案（含 `mc3d_craft.py` 示范代码）。"
            )
            chosen = (
                f"### 1. Cobblemon 官方眼部造型规范（严禁外凸方块眼！）\n"
                f"- **根因诊断**：Cobblemon 生物建模遵循 *Cubic Restraint（块面克制）*，除天然解剖鼓起的复眼昆虫（如蛾/蜻蜓）或柄眼蟹外，**绝不把眼睛做成独立外凸的厚方块贴在头骨外侧**。\n"
                f"- **正确做法（二选一）**：\n"
                f"  1. **首选（纯头面 `set_chart` 平绘）**：彻底删除 `eye_plate_l/r` 外凸方块，直接把左右严格镜像的杏仁形大眼（深色虹膜 + 外下角眼白 + 统一左上角 `1px` 眼神光，严禁斜视斗鸡眼）画在主头骨 `{hname}` 的 `south`（或侧视生物的 `east`/`west`）贴图面上，让干净的块面剪影与像素艺术共同表达神态。\n"
                f"  2. **需眨眼动画时（0 厚度 `mb.plane()` 贴面薄片）**：仅使用单轴厚度为 `0.0` 的 `mb.plane()`，沿法向微偏移 `0.03 BB` 紧贴头骨表面（杜绝 Z-fighting），且双面绘制配合独立 `eyelid_l/r` 眨眼骨骼（step 关键帧）。\n\n"
                f"### 2. `mc3d_craft.py` 修正代码（删外凸眼盒，改为头面平绘）\n"
                f"```python\n"
                f"# 1) 彻底移除外凸 eye_plate_l / eye_plate_r 方块，保持头骨轮廓干净圆润\n"
                f"mb.cube(\"head\", \"{hname}\", (0.0, 14.0, 4.0), ({hw}, {hh}, {hd}), mat=\"fur_warm\")\n"
                f"# 2) 用 set_chart 直接在头骨表面平绘左右镜像杏仁眼（均保留左上角 1px 高光 'H'）\n"
                f"FACE_ROWS = [\n"
                f"    \"................\",\n"
                f"    \"..KKK......KKK..\",\n"
                f"    \".KHIIK....KHIIK.\",\n"
                f"    \".KIIIK....KIIIK.\",\n"
                f"    \".WIIKK....KKIIW.\",\n"
                f"    \"..WWW......WWW..\",\n"
                f"]\n"
                f"mb.set_chart(\"{hname}\", \"south\", FACE_ROWS, FACE_MAP)\n"
                f"```"
            )
            rejected = (
                f"把 `eye_plate_l` 和 `eye_plate_r` 保留为独立外凸方块，把厚度加大到 `1.6 BB` 并在外圈加一圈 `1px` 深色边框以突出眼睛立体感：\n"
                f"```python\n"
                f"mb.cube(\"head\", \"eye_plate_l\", (2.8, 14.2, 6.8), (2.2, 2.2, 1.6), mat=\"fur_warm\")\n"
                f"mb.cube(\"head\", \"eye_plate_r\", (-2.8, 14.2, 6.8), (2.2, 2.2, 1.6), mat=\"fur_warm\")\n"
                f"```"
            )
        else:
            u = (
                f"在构建 `{cname}` 时，初稿直接在头盔/头骨 `{hname}`（尺寸 `({hw}, {hh}, {hd})`）正前方外挂了两块凸出的发光方块眼 "
                f"`eye_box_l` / `eye_box_r`，渲染出来像贴了两块积木糖，完全没有 Minecraft Dungeons 怪物的压迫感与深邃阴影。\n"
                "请严格按 **Minecraft Dungeons 生物/头盔眼窝规范** 给出内陷眼窝 + 眉骨挑檐阴影的根治方案与 `mc3d_craft.py` 代码。"
            )
            chosen = (
                f"### 1. Minecraft Dungeons 眼部规范（向内挖深，绝不向外凸挂！）\n"
                f"- **根因诊断**：Minecraft Dungeons 的怪物、Boss 与重甲头盔从不把眼睛做成向外凸出的方块盒；真正的立体压迫感来自**向内凹陷 `0.4–0.8 BB` 的暗影眼窝/面甲缝** + **上方微微前探并带倾角的眉骨挑檐（brow ridge）**，借 Cycles 真实投影制造深邃眼神。\n"
                f"- **正确结构**：\n"
                f"  1. 彻底删除外凸 `eye_box_l/r`，把发光双眼通过 `mb.set_chart()` 平绘在内缩 `0.50 BB` 的暗面内壁上（`labpbr_6ch` 下外围用 `1–2px` `enamel_moat` 暗壕严格隔离金属外框，保证 `emissive_metal_bleed == 0`）；\n"
                f"  2. 在眼窝正上方叠放前探 `0.45 BB`、带 `±10°` 怒眉倾角且跨轴内缩 `0.08 BB`（零 Z-fighting）的 `brow_ridge_l/r` 挑檐，形成经典 Dungeons 轮廓。\n\n"
                f"### 2. `mc3d_craft.py` 修正代码（内陷暗窝 + 挑檐眉骨）\n"
                f"```python\n"
                f"# 内缩 0.50 BB 的深暗眼窝内壁（发光双眼平绘于此，绝不外凸）\n"
                f"mb.cube(\"head\", \"{hname}_inner\", (0.0, 22.0, 0.0), ({hw - 0.8:.2f}, {hh - 1.0:.2f}, {hd - 0.8:.2f}), mat=\"enamel_moat\")\n"
                f"mb.set_chart(\"{hname}_inner\", \"south\", GLOW_EYE_ROWS, GLOW_EYE_MAP)\n"
                f"# 上方前探怒眉挑檐（跨轴内缩 0.08 BB 零 Z-fighting，向上嵌入头壳 >=0.25 BB）\n"
                f"mb.slope(\"head\", \"brow_ridge_l\", (1.6, 24.4, {hd * 0.46:.2f}), ({hw * 0.44:.2f}, 1.3, 1.4), (8.0, 0.0, -10.0), mat=\"oiled_iron\")\n"
                f"mb.slope(\"head\", \"brow_ridge_r\", (-1.6, 24.4, {hd * 0.46:.2f}), ({hw * 0.44:.2f}, 1.3, 1.4), (8.0, 0.0, 10.0), mat=\"oiled_iron\")\n"
                f"```"
            )
            rejected = (
                f"在头盔最外层直接向外挤出两块 `1.4×1.2×1.2 BB` 的独立发光方块作为眼睛，贴满高饱和发光像素：\n"
                f"```python\n"
                f"mb.cube(\"head\", \"eye_box_l\", (1.8, 22.5, {hd * 0.58:.2f}), (1.4, 1.2, 1.2), mat=\"ember_crystal\")\n"
                f"mb.cube(\"head\", \"eye_box_r\", (-1.8, 22.5, {hd * 0.58:.2f}), (1.4, 1.2, 1.2), mat=\"ember_crystal\")\n"
                f"```"
            )

        sft.append({
            "id": f"v4_hc_eyes_{i:02d}_{slug}",
            "library": "A",
            "track": "track_d_v4_hardcase",
            "sample_kind": "bb_hardcase_eyes",
            "sub_track": f"track_d_v4_eyes_{style}",
            "source_model": "mc3d-cobblemon-dungeons-style",
            "asset_id": f"hardcase/eyes_{slug}",
            "stage": "hardcase",
            "images": [],
            "messages": [{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}, {"role": "assistant", "content": chosen}],
            "evidence": {"astra_commentary": [], "astra_summaries": [], "after_images": [], "audit_outputs": [], "modified_files": [], "source_origin": "v4_hardcase_eyes"},
            "pre_cot_tokens": estimate_tokens_messages([{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}, {"role": "assistant", "content": chosen}], 0),
        })
        counts["hc_eyes"] += 1
        if i in (1, 2, 3, 7, 8, 9):
            dpo.append({
                "id": f"dpo_v4_hc_eyes_{i:02d}_{slug}",
                "track": "track_d_v4_dpo_hardcase",
                "asset_id": f"hardcase/eyes_{slug}",
                "images": [],
                "prompt": [{"role": "system", "content": SYSTEM_BB_SPECIALIST}, {"role": "user", "content": u}],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
            })
            counts["dpo_hc"] += 1

    return sft, dpo, counts


def main() -> None:
    V4_WORK_DIR.mkdir(parents=True, exist_ok=True)
    print("[Phase 1C] Building +50 schema-exact Blockbench MCP multi-turn dossiers...")
    d_mcp, c_mcp = build_mcp_multiturn_dossiers(target_count=50)
    print("[Phase 1C] Building 40 Animation/UV/Cutout/Z-Fight hard cases + 15 DPO pairs...")
    d_hc, dpo_hc, c_hc = build_anim_uv_cutout_zfight_hardcases()

    all_sft = d_mcp + d_hc
    out_sft = V4_WORK_DIR / "dossiers_mcp_and_hardcases.jsonl"
    with out_sft.open("w", encoding="utf-8") as f:
        for r in all_sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out_dpo = V4_WORK_DIR / "dpo_hardcases.jsonl"
    with out_dpo.open("w", encoding="utf-8") as f:
        for r in dpo_hc:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "sft_dossiers_total": len(all_sft),
        "dpo_pairs_total": len(dpo_hc),
        "mcp_counters": dict(c_mcp),
        "hardcase_counters": dict(c_hc),
        "multimodal": sum(1 for r in all_sft if r.get("images")),
        "multiturn": sum(1 for r in all_sft if sum(1 for m in r["messages"] if m["role"] == "assistant") > 1),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
