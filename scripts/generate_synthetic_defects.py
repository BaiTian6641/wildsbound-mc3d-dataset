#!/usr/bin/env python3
"""Track D Generator (v2 · 12 Defect Classes): Programmatic defect injection on sealed
Wildsbound .bbmodel assets covering BOTH 7 engineering hard-gate failures AND 5 MC
Dungeons / Cobblemon aesthetic failure modes.

Strictly read-only on Wildsbound: copies selected .bbmodel + Textures into a temp dir,
injects 1 of 12 real failure modes:
  [Engineering 1-7]
    1. floating_detached_part
    2. flat_paper_depth
    3. cement_pillar_inflation
    4. checkerboard_2x2_noise
    5. orphan_single_pixels
    6. pillow_shading_dark_cage
    7. missing_anim_name_and_position_track
  [MC Dungeons x Cobblemon Aesthetic 8-12]
    8. voxel_stair_stepping (MagicaVoxel stepped micro-blocks instead of clean angled slabs)
    9. texel_density_clash (>2.5x pixel-density mismatch across adjacent parts)
   10. muddy_unshifted_flat_ramp (desaturated neutral gray muddy shading without warm/cool hue shift)
   11. wrong_joint_pivot_scissor_gap (anatomical joint pivot shifted to box center causing limb split)
   12. flat_boxy_dead_face (flattening sculpted front facial/focal relief into a dead sticker plane)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scrubber import is_copyrighted_path, save_normalized_image_file

WILDSBOUND_ROOT = Path.home() / "Projects/Wildsbound"
sys.path.insert(0, str(WILDSBOUND_ROOT / "tools/asset_compiler"))
from compile_bbmodel import euler_zyx_matrix  # noqa: E402

SYSTEM_FIXER = (
    "你是 MC Dungeons × Cobblemon × Wildsbound 3D 资产法医审校与定向修复专家。"
    "你会收到一件存在几何拓扑、骨骼枢轴、MC 风格审美或像素/LabPBR 贴图缺陷的 Blockbench 模型四视图、"
    "相关 JSON 片段与审计输出。请直接给出精确的 P0/P1 根因诊断，并输出最小、精确的修复补丁（JSON/Python）。"
)


def render_bbmodel_4view(bb_path: Path, tex_dir: Path, out_png: Path) -> bool:
    try:
        doc = json.loads(bb_path.read_text(errors="ignore"))
        albedo_path = tex_dir / "albedo.png"
        if not albedo_path.is_file():
            cands = [
                p for p in sorted(tex_dir.glob("*.png"))
                if not any(k in p.name for k in ("normal", "rough", "height", "metal", "emiss"))
            ]
            if not cands:
                return False
            albedo_path = cands[0]
        albedo = np.array(Image.open(albedo_path).convert("RGB"), dtype=np.float32)
        em_path = tex_dir / "emissive.png"
        emissive = np.array(Image.open(em_path).convert("RGB"), dtype=np.float32) if em_path.is_file() else np.zeros_like(albedo)
        res_w = float(doc.get("resolution", {}).get("width", albedo.shape[1]))
        res_h = float(doc.get("resolution", {}).get("height", albedo.shape[0]))
        ah, aw = albedo.shape[:2]

        quads = []
        all_pts = []
        face_verts = {
            "north": ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, -1)),
            "south": ((0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)),
            "west":  ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (-1, 0, 0)),
            "east":  ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0), (1, 0, 0)),
            "up":    ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1), (0, 1, 0)),
            "down":  ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0), (0, -1, 0)),
        }

        for el in doc.get("elements", []):
            if el.get("type", "cube") != "cube":
                continue
            fr = np.array(el["from"], dtype=np.float64)
            to = np.array(el["to"], dtype=np.float64)
            orig = np.array(el.get("origin", [0, 0, 0]), dtype=np.float64)
            rot = el.get("rotation", [0, 0, 0])
            R = euler_zyx_matrix(rot)
            corners = {}
            for ix in (0, 1):
                for iy in (0, 1):
                    for iz in (0, 1):
                        p = np.array([fr[0] if ix == 0 else to[0], fr[1] if iy == 0 else to[1], fr[2] if iz == 0 else to[2]])
                        wp = R @ (p - orig) + orig
                        corners[(ix, iy, iz)] = wp
                        all_pts.append(wp)
            faces = el.get("faces", {})
            for fname, (c0, c1, c2, c3, nvec) in face_verts.items():
                fdict = faces.get(fname)
                if not isinstance(fdict, dict) or "uv" not in fdict:
                    continue
                uv = fdict["uv"]
                u0 = max(0, min(aw - 1, int(round(min(uv[0], uv[2]) * aw / res_w))))
                u1 = max(u0 + 1, min(aw, int(round(max(uv[0], uv[2]) * aw / res_w))))
                v0 = max(0, min(ah - 1, int(round(min(uv[1], uv[3]) * ah / res_h))))
                v1 = max(v0 + 1, min(ah, int(round(max(uv[1], uv[3]) * ah / res_h))))
                col = albedo[v0:v1, u0:u1].mean(axis=(0, 1))
                em = emissive[v0:v1, u0:u1].mean(axis=(0, 1)) if emissive.shape[:2] == albedo.shape[:2] else np.zeros(3)
                wn = R @ np.array(nvec, dtype=np.float64)
                quads.append(([corners[c0], corners[c1], corners[c2], corners[c3]], wn, col, em))

        if not all_pts or not quads:
            return False

        pts = np.array(all_pts)
        center = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
        span = max(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))), 8.0)

        def render_view(yaw_deg: float, pitch_deg: float, title: str, size: int = 480) -> Image.Image:
            img = Image.new("RGB", (size, size), (28, 32, 38))
            draw = ImageDraw.Draw(img)
            yr, pr = math.radians(yaw_deg), math.radians(pitch_deg)
            cy, sy = math.cos(yr), math.sin(yr)
            cp, sp = math.cos(pr), math.sin(pr)
            Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
            V = Rx @ Ry
            scale = (size * 0.72) / span
            light = np.array([0.45, 0.80, 0.40])
            light /= np.linalg.norm(light)

            g_ext = max(10, int(span * 0.5))
            for g in range(-g_ext, g_ext + 1, 2):
                for p0, p1 in [([g, 0, -g_ext], [g, 0, g_ext]), ([-g_ext, 0, g], [g_ext, 0, g])]:
                    q0 = V @ (np.array(p0) - center)
                    q1 = V @ (np.array(p1) - center)
                    draw.line([(size / 2 + q0[0] * scale, size / 2 - q0[1] * scale),
                               (size / 2 + q1[0] * scale, size / 2 - q1[1] * scale)], fill=(45, 52, 62), width=1)

            items = []
            for verts, wn, col, em in quads:
                tv = [V @ (v - center) for v in verts]
                depth = sum(v[2] for v in tv) / 4.0
                ndotl = max(0.0, float(np.dot(wn / (np.linalg.norm(wn) + 1e-9), light)))
                shade = 0.48 + 0.52 * ndotl
                rgb = np.clip(col * shade + em * 0.9, 0, 255).astype(int)
                poly = [(size / 2 + v[0] * scale, size / 2 - v[1] * scale) for v in tv]
                items.append((depth, poly, tuple(int(c) for c in rgb)))
            items.sort(key=lambda x: x[0])
            for _, poly, rgb in items:
                draw.polygon(poly, fill=rgb, outline=(18, 20, 24))
            draw.rectangle([8, 8, 170, 28], fill=(16, 19, 24))
            draw.text((14, 12), title, fill=(220, 226, 234))
            return img

        views = [
            render_view(35, 22, "3/4 Front-Iso"),
            render_view(0, 5, "Front (+Z)"),
            render_view(90, 5, "Side (+X)"),
            render_view(45, 52, "Top-3/4"),
        ]
        sheet = Image.new("RGB", (960, 960), (20, 23, 28))
        sheet.paste(views[0], (0, 0))
        sheet.paste(views[1], (480, 0))
        sheet.paste(views[2], (0, 480))
        sheet.paste(views[3], (480, 480))
        sheet.save(out_png, format="PNG", optimize=True)
        return True
    except Exception:
        return False


def run_wildsbound_audit(bb_path: Path, tex_dir: Path) -> str:
    cmd = [
        "/usr/bin/python3",
        str(WILDSBOUND_ROOT / "tools/asset_compiler/audit_ecology_asset.py"),
        "--stage", "a1",
        "--bbmodel", str(bb_path),
        "--textures-dir", str(tex_dir),
        "--asset-id", bb_path.stem,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return (res.stdout or res.stderr or "").strip()[:2200]


def find_sampled_uv_box(doc: dict, aw: int, ah: int) -> tuple[int, int, int, int] | None:
    rw = float(doc.get("resolution", {}).get("width", aw))
    rh = float(doc.get("resolution", {}).get("height", ah))
    best = None
    best_area = 0
    for el in doc.get("elements", []):
        if el.get("type", "cube") != "cube":
            continue
        for fdict in el.get("faces", {}).values():
            if not isinstance(fdict, dict) or "uv" not in fdict:
                continue
            uv = fdict["uv"]
            u0 = max(0, min(aw - 1, int(round(min(uv[0], uv[2]) * aw / rw))))
            u1 = max(u0 + 1, min(aw, int(round(max(uv[0], uv[2]) * aw / rw))))
            v0 = max(0, min(ah - 1, int(round(min(uv[1], uv[3]) * ah / rh))))
            v1 = max(v0 + 1, min(ah, int(round(max(uv[1], uv[3]) * ah / rh))))
            area = (u1 - u0) * (v1 - v0)
            if (u1 - u0) >= 6 and (v1 - v0) >= 6 and area > best_area:
                best_area = area
                best = (u0, v0, u1, v1)
    return best


def inject_defect(defect_kind: str, doc: dict, tex_dir: Path, rng: random.Random) -> tuple[dict, str, str, str] | None:
    d = copy.deepcopy(doc)
    cubes = [e for e in d.get("elements", []) if e.get("type", "cube") == "cube"]
    if len(cubes) < 6:
        return None

    # --- 1..7 Engineering Hard-Gate Defects ---
    if defect_kind == "floating_detached_part":
        target = rng.choice(cubes[len(cubes) // 3:])
        orig_from, orig_to = list(target["from"]), list(target["to"])
        orig_origin = list(target.get("origin", [0, 0, 0]))
        dx, dy = rng.choice([2.4, -2.4]), 2.6
        target["from"] = [round(orig_from[0] + dx, 4), round(orig_from[1] + dy, 4), orig_from[2]]
        target["to"] = [round(orig_to[0] + dx, 4), round(orig_to[1] + dy, 4), orig_to[2]]
        target["origin"] = [round(orig_origin[0] + dx, 4), round(orig_origin[1] + dy, 4), orig_origin[2]]
        flawed = json.dumps({"name": target.get("name"), "from": target["from"], "to": target["to"], "origin": target["origin"]}, indent=2)
        diag = f"**[P0 几何脱节 / 悬空游离块]** 部件 `{target.get('name')}` 相对主结构偏移 `dx={dx:+.1f} BB, dy={dy:+.1f} BB`，四视图中明显悬浮，破坏父子实叠嵌合（>= 0.20 BB）。"
        patch = json.dumps({"name": target.get("name"), "from": orig_from, "to": orig_to, "origin": orig_origin}, indent=2)
        return d, flawed, diag, f"将 `{target.get('name')}` 复位回原实叠坐标：\n```json\n{patch}\n```"

    if defect_kind == "flat_paper_depth":
        changed = []
        for el in cubes:
            fr, to = el["from"], el["to"]
            cz, hz = (fr[2] + to[2]) / 2.0, (to[2] - fr[2]) / 2.0
            if hz > 0.4:
                changed.append((el.get("name"), fr[2], to[2]))
                el["from"][2] = round(cz - hz * 0.22, 4)
                el["to"][2] = round(cz + hz * 0.22, 4)
        if not changed:
            return None
        sample = changed[:5]
        flawed = json.dumps([{"name": n, "z_squashed_scale": 0.22} for n, _, _ in sample], indent=2)
        diag = "**[P0 侧面剪影纸片化 / Z 轴进深塌缩]** 侧视图（+X）暴露整体 Z 轴进深被压缩至原比例 `22%`，侧面退化为扁平纸片，丧失 MC Dungeons × Cobblemon 厚实雕塑体积感。"
        patch = json.dumps([{"name": n, "restore_from_z": z0, "restore_to_z": z1} for n, z0, z1 in sample], indent=2)
        return d, flawed, diag, f"按 `1/0.22` 恢复所有主体块 Z 轴真实进深（前 5 项示例）：\n```json\n{patch}\n```"

    if defect_kind == "cement_pillar_inflation":
        thin_els = [el for el in cubes if min(abs(el["to"][i] - el["from"][i]) for i in range(3)) < 0.95]
        if not thin_els:
            return None
        fixes = []
        for el in thin_els[:6]:
            fr, to = list(el["from"]), list(el["to"])
            dims = [abs(to[i] - fr[i]) for i in range(3)]
            ax = dims.index(min(dims))
            c = (fr[ax] + to[ax]) / 2.0
            fixes.append((el.get("name"), ax, fr[ax], to[ax]))
            el["from"][ax] = round(c - 0.85, 4)
            el["to"][ax] = round(c + 0.85, 4)
        flawed = json.dumps([{"name": n, "inflated_axis": ax, "new_thick_bb": 1.7} for n, ax, _, _ in fixes], indent=2)
        diag = "**[P1 反水泥砖膨胀症违规]** 纤薄件被错误膨胀至 `1.70 BB` 粗水泥柱，剪影变得臃肿呆板。应维持 `< 1.0 BB` 真实纤薄厚度或改用硬边镂空薄片，窄边用 2px 干净色带夹紧 UV。"
        patch = json.dumps([{"name": n, "axis": ax, "from_val": v0, "to_val": v1} for n, ax, v0, v1 in fixes], indent=2)
        return d, flawed, diag, f"将以下纤薄件恢复为 `< 1.0 BB` 真实厚度：\n```json\n{patch}\n```"

    if defect_kind == "missing_anim_name_and_position_track":
        anims = d.get("animations", [])
        if not anims:
            anims = [{"name": "idle", "loop": "loop", "length": 2.0, "animators": {}}]
            d["animations"] = anims
        orig_name = anims[0].get("name") or "idle"
        anims[0].pop("name", None)
        groups = d.get("groups", [])
        bad_gid = groups[-1]["uuid"] if groups else "00000000-0000-4000-8000-000000000099"
        bad_gname = groups[-1].get("name", "limb_bone") if groups else "limb_bone"
        anims[0].setdefault("animators", {})[bad_gid] = {
            "name": bad_gname,
            "type": "bone",
            "keyframes": [
                {"channel": "position", "time": 0.0, "interpolation": "linear", "data_points": [{"x": "0", "y": "0", "z": "0"}]},
                {"channel": "position", "time": 1.0, "interpolation": "linear", "data_points": [{"x": "0", "y": "1.5", "z": "0"}]},
            ],
        }
        flawed = json.dumps({"animation_0_keys": list(anims[0].keys()), "injected_non_root_position_bone": bad_gname}, indent=2)
        diag = f"**[P0 编译崩溃 + 非根骨骼位移假轨]** (1) 动画缺失 `\"name\"` 键触发 `KeyError`；(2) 非根骨骼 `{bad_gname}` 含未闭合 `position` 轨，违反纯旋转 FK 与 `loop_mismatches == 0`。"
        patch = f"1. 补回 `\"name\": \"{orig_name}\"`；\n2. 删除非根骨骼 `{bad_gname}` 的 `position` 轨，改用首尾严格一致的 `rotation` 通道驱动。"
        return d, flawed, diag, patch

    # --- 8..12 MC Dungeons x Cobblemon Aesthetic Failure Modes ---
    if defect_kind == "voxel_stair_stepping":
        # Pick an angled or large sculptural cube and shatter it into 5 orthogonal micro-voxel stairs
        angled = [e for e in cubes if any(abs(float(a)) >= 5.0 for a in e.get("rotation", [0, 0, 0])) and max(abs(e["to"][i] - e["from"][i]) for i in range(3)) >= 2.0]
        target = rng.choice(angled) if angled else max(cubes, key=lambda e: max(abs(e["to"][i] - e["from"][i]) for i in range(3)))
        orig_el = copy.deepcopy(target)
        idx = d["elements"].index(target)
        fr, to = orig_el["from"], orig_el["to"]
        n_steps = 5
        stairs = []
        for s in range(n_steps):
            t0, t1 = s / n_steps, (s + 1) / n_steps
            st = copy.deepcopy(orig_el)
            st["name"] = f"{orig_el.get('name', 'slab')}_voxel_step_{s}"
            st["uuid"] = f"00000000-0000-4000-8000-{idx:04d}000000{s:02d}"
            st["rotation"] = [0.0, 0.0, 0.0]
            st["from"] = [
                round(fr[0] + (to[0] - fr[0]) * t0, 4),
                round(fr[1] + (to[1] - fr[1]) * t0, 4),
                fr[2],
            ]
            st["to"] = [
                round(fr[0] + (to[0] - fr[0]) * t1 + 0.15, 4),
                round(fr[1] + (to[1] - fr[1]) * t1 + 0.15, 4),
                to[2],
            ]
            stairs.append(st)
        d["elements"][idx : idx + 1] = stairs
        flawed = json.dumps({"replaced_sculpted_slab": orig_el.get("name"), "voxel_stair_fragments": len(stairs), "sample_step_0": stairs[0]["from"] + stairs[0]["to"]}, indent=2)
        diag = (
            f"**[P0 MC 块面雕塑违规 / MagicaVoxel 阶梯体素化]** 将完整斜角块面 `{orig_el.get('name')}` 拆碎为 {n_steps} 枚零旋转小正方体阶梯，"
            "在四视图上形成细碎锯齿与冗余面数，严重背离 MC Dungeons × Cobblemon「少量厚实、大面整洁、自由单轴倾角」块面雕塑原则。"
        )
        patch = json.dumps({"name": orig_el.get("name"), "from": orig_el["from"], "to": orig_el["to"], "origin": orig_el.get("origin"), "rotation": orig_el.get("rotation")}, indent=2)
        return d, flawed, diag, f"合并 {n_steps} 枚体素台阶块，恢复为单一干净的斜角雕塑长方体：\n```json\n{patch}\n```"

    if defect_kind == "texel_density_clash":
        # Pick a large visible cube and scale its face UV rects down to 2x2 px -> massive pixel-size clash (>3x)
        big = max(cubes, key=lambda e: (e["to"][0] - e["from"][0]) * (e["to"][1] - e["from"][1]) + (e["to"][1] - e["from"][1]) * (e["to"][2] - e["from"][2]))
        orig_faces = copy.deepcopy(big.get("faces", {}))
        mutated_info = {}
        for fn, fdict in big.get("faces", {}).items():
            if isinstance(fdict, dict) and "uv" in fdict:
                u0, v0, u1, v1 = [float(x) for x in fdict["uv"]]
                if abs(u1 - u0) >= 6 and abs(v1 - v0) >= 6:
                    fdict["uv"] = [u0, v0, round(u0 + 2.0, 4), round(v0 + 2.0, 4)]
                    mutated_info[fn] = {"old_uv": [u0, v0, u1, v1], "clashed_uv": fdict["uv"]}
        if not mutated_info:
            return None
        flawed = json.dumps({"element": big.get("name"), "clashed_faces": mutated_info}, indent=2)
        diag = (
            f"**[P1 跨部位像素密度撕裂（> 2.5×）]** 主体块 `{big.get('name')}` 的 UV 岛被错误压扁至 `2×2 px`，"
            "与相邻部位产生超过 `3×` 的像素大小割裂（违反 RFC-0016 黄金连贯带 `1.0–2.0 px/BB` 且跨部位落差 `<= 2.0×`），近看呈现巨大马赛克砖。"
        )
        patch = json.dumps({"element": big.get("name"), "restore_faces_uv": {k: v["old_uv"] for k, v in mutated_info.items()}}, indent=2)
        return d, flawed, diag, f"按全模型统一 px/BB 密度恢复 `{big.get('name')}` 的 UV 岛尺寸：\n```json\n{patch}\n```"

    if defect_kind == "wrong_joint_pivot_scissor_gap":
        # Shift a limb/child element's origin away from its anatomical joint and apply a 38-deg pose tilt
        target = rng.choice(cubes[len(cubes) // 2:])
        orig_origin = list(target.get("origin", [0, 0, 0]))
        orig_rot = list(target.get("rotation", [0, 0, 0]))
        fr, to = target["from"], target["to"]
        bad_origin = [round((fr[0] + to[0]) / 2.0 + 2.8, 4), round((fr[1] + to[1]) / 2.0 - 2.2, 4), round((fr[2] + to[2]) / 2.0, 4)]
        target["origin"] = bad_origin
        target["rotation"] = [round(float(orig_rot[0]) + 38.0, 4), orig_rot[1], orig_rot[2]]
        flawed = json.dumps({"name": target.get("name"), "wrong_origin": bad_origin, "posed_rotation": target["rotation"]}, indent=2)
        diag = (
            f"**[P0 关节枢轴错位 / 动画极姿剪刀口撕裂]** 部件 `{target.get('name')}` 的旋转枢轴 `origin` 未放在解剖学关节交点，"
            "导致在 `38°` 姿态转动下脱离父骨形成明显剪刀口缝隙。"
        )
        patch = json.dumps({"name": target.get("name"), "origin": orig_origin, "rotation": orig_rot}, indent=2)
        return d, flawed, diag, f"将 `{target.get('name')}` 的 `origin` 复位到父子嵌合关节中心并校回基准角：\n```json\n{patch}\n```"

    if defect_kind == "flat_boxy_dead_face":
        # Flatten the topmost/frontmost focal cubes along Z into a flat dead plane
        front_cubes = sorted(cubes, key=lambda e: max(e["from"][2], e["to"][2]), reverse=True)[:4]
        z_plane = round(max(front_cubes[0]["from"][2], front_cubes[0]["to"][2]), 4)
        saved = []
        for el in front_cubes:
            saved.append({"name": el.get("name"), "from": list(el["from"]), "to": list(el["to"])})
            el["from"][2] = round(z_plane - 0.35, 4)
            el["to"][2] = z_plane
            el["rotation"] = [0.0, 0.0, 0.0]
        flawed = json.dumps({"flattened_front_focal_cubes": [s["name"] for s in saved], "flat_z_plane": z_plane}, indent=2)
        diag = (
            "**[P1 正面焦点/头脸纸面化 / 呆滞平面]** 最前端 4 枚焦点结构件被压平至同一 Z 平面（`0.35 BB` 贴片厚度且清零倾角），"
            "丧失眉骨、鼻吻、眼眶或护甲浮雕的体块进深与受光转折（Cobblemon / MC Dungeons 焦点可读性红线）。"
        )
        patch = json.dumps(saved, indent=2)
        return d, flawed, diag, f"恢复正面焦点件的立体进深与层次错落：\n```json\n{patch}\n```"

    # --- Texture Defects (mutating albedo.png in temp copy) ---
    albedo_path = tex_dir / "albedo.png"
    if not albedo_path.is_file():
        return None
    arr = np.array(Image.open(albedo_path).convert("RGB"), dtype=np.uint8)
    box = find_sampled_uv_box(d, arr.shape[1], arr.shape[0])
    if not box:
        return None
    u0, v0, u1, v1 = box

    if defect_kind == "muddy_unshifted_flat_ramp":
        # Desaturate the entire sampled face into muddy neutral gray with mechanical linear lightness bands
        patch_arr = arr[v0:v1, u0:u1].astype(np.float32)
        gray = (0.299 * patch_arr[:, :, 0] + 0.587 * patch_arr[:, :, 1] + 0.114 * patch_arr[:, :, 2])
        # Push into lifeless muddy mid-gray [95..135] with zero chroma/hue shift
        muddy = np.clip(gray * 0.45 + 62.0, 82, 138).astype(np.uint8)
        arr[v0:v1, u0:u1, 0] = muddy
        arr[v0:v1, u0:u1, 1] = muddy
        arr[v0:v1, u0:u1, 2] = muddy
        Image.fromarray(arr).save(albedo_path)
        flawed = json.dumps({"channel": "albedo.png", "uv_rect": [u0, v0, u1, v1], "defect": "desaturated neutral muddy gray ramp without warm/cool hue-shift"}, indent=2)
        diag = (
            f"**[P1 MC 手绘像素审美违规 / 脏灰无色相偏移]** `albedo.png` 区域 `[{u0},{v0},{u1},{v1}]` 丧失色相偏移，"
            "被机械压成低饱和度脏灰平涂（R≈G≈B）。MC Dungeons / Cobblemon 手绘色阶须遵循「暗部偏冷蓝/紫、亮部偏暖黄/米」的 3–5 阶干净色簇，严禁直接加黑加白压灰。"
        )
        patch = (
            "恢复带冷暗/暖亮色相偏移的手绘 4 阶色板（暗部色相向冷偏 8°–15°、提饱和度；受光面偏暖 6°–12°），用 `>= 2×2` 连通色簇顺块面转折排布：\n"
            "```python\n"
            f"# Apply hue-shifted 4-step hand-painted ramp (cool shadow -> warm mid -> sunlit highlight) on [{v0}:{v1}, {u0}:{u1}]\n"
            "```"
        )
        return d, flawed, diag, patch

    if defect_kind == "checkerboard_2x2_noise":
        for y in range(v0 + 1, min(v1 - 1, v0 + 11)):
            for x in range(u0 + 1, min(u1 - 1, u0 + 11)):
                delta = 26 if ((x + y) % 2 == 0) else -26
                arr[y, x] = np.clip(arr[y, x].astype(int) + delta, 12, 245).astype(np.uint8)
        Image.fromarray(arr).save(albedo_path)
        flawed = json.dumps({"channel": "albedo.png", "uv_rect": [u0, v0, u1, v1], "defect": "per-pixel alternating +-26 noise"}, indent=2)
        diag = f"**[P0 AI 噪点 / 2×2 棋盘格违规]** `albedo.png` `[{u0},{v0},{u1},{v1}]` 存在高频逐像素交替（`checker_2x2 > 0`），违背 De-AI 手绘色簇底线。"
        patch = f"移除逐像素交替噪点，改用 `>= 2×2` 连通色块与顺纹笔触：\n```python\nbase = np.median(albedo[{v0}:{v1}, {u0}:{u1}], axis=(0, 1)).astype(np.uint8)\nalbedo[{v0}:{v1}, {u0}:{u1}] = base\n```"
        return d, flawed, diag, patch

    if defect_kind == "orphan_single_pixels":
        for y in range(v0 + 1, min(v1 - 1, v0 + 12), 2):
            for x in range(u0 + 1, min(u1 - 1, u0 + 12), 2):
                arr[y, x] = np.clip(arr[y, x].astype(int) + 45, 20, 245).astype(np.uint8)
        Image.fromarray(arr).save(albedo_path)
        flawed = json.dumps({"channel": "albedo.png", "uv_rect": [u0, v0, u1, v1], "defect": "isolated 1px bright speckles"}, indent=2)
        diag = f"**[P0 孤立单像素杂点违规]** `albedo.png` `[{u0},{v0},{u1},{v1}]` 含大量 4-邻域孤立单像素（`singles_orphans > 0`）。"
        patch = f"以 4-邻域众数清除全部孤立像素并合并为 `>= 2×2` 笔触：\n```python\nalbedo[{v0}:{v1}, {u0}:{u1}] = clean_orphans(albedo[{v0}:{v1}, {u0}:{u1}])\n```"
        return d, flawed, diag, patch

    if defect_kind == "pillow_shading_dark_cage":
        for x in range(u0, u1):
            arr[v0, x] = np.clip(arr[v0, x].astype(int) - 48, 8, 255).astype(np.uint8)
            arr[v1 - 1, x] = np.clip(arr[v1 - 1, x].astype(int) - 48, 8, 255).astype(np.uint8)
        for y in range(v0, v1):
            arr[y, u0] = np.clip(arr[y, u0].astype(int) - 48, 8, 255).astype(np.uint8)
            arr[y, u1 - 1] = np.clip(arr[y, u1 - 1].astype(int) - 48, 8, 255).astype(np.uint8)
        Image.fromarray(arr).save(albedo_path)
        flawed = json.dumps({"channel": "albedo.png", "uv_rect": [u0, v0, u1, v1], "defect": "1px -48 dark border cage around face UV"}, indent=2)
        diag = f"**[P0 四边暗框 / Pillow-Shading 违规]** `albedo.png` 面区 `[{u0},{v0},{u1},{v1}]` 四周 1px 被整体压暗 `-48`，拼装后出现黑线笼子（`border_darker_faces > 0`）。"
        patch = f"拆除单面四边黑框，仅保留结构真实接缝处的单侧接触暗影：\n```python\ninterior = albedo[{v0}+1:{v1}-1, {u0}+1:{u1}-1].mean(axis=(0, 1)).astype(np.uint8)\nalbedo[{v0}:{v1}, {u0}:{u1}] = interior\n```"
        return d, flawed, diag, patch

    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--wildsbound-dir", type=Path, default=Path.home() / "Projects/Wildsbound")
    ap.add_argument("--max-assets", type=int, default=58)
    ap.add_argument("--defects-per-asset", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    assets_root = args.wildsbound_dir / "assets_src"
    images_dir = args.out_dir / "data/images"
    out_jsonl = args.out_dir / "data/raw_dumps/track_d_synthetic.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[str, Path, Path]] = []
    seen_assets: set[str] = set()
    for bb in sorted(assets_root.rglob("*.bbmodel")):
        if ".work" in bb.parts or is_copyrighted_path(str(bb)):
            continue
        rel = bb.relative_to(assets_root)
        asset_id = "/".join(rel.parts[:2]) if len(rel.parts) >= 2 else bb.stem
        if asset_id in seen_assets:
            continue
        tex_dir = None
        for cand_td in (bb.parent / "Textures", bb.parent.parent / "Textures", bb.parent / "textures"):
            if cand_td.is_dir() and any(cand_td.glob("*.png")):
                tex_dir = cand_td
                break
        if tex_dir is None:
            continue
        seen_assets.add(asset_id)
        candidates.append((asset_id, bb, tex_dir))

    rng.shuffle(candidates)
    candidates = candidates[: args.max_assets]

    defect_kinds = [
        "floating_detached_part",
        "flat_paper_depth",
        "cement_pillar_inflation",
        "checkerboard_2x2_noise",
        "orphan_single_pixels",
        "pillow_shading_dark_cage",
        "missing_anim_name_and_position_track",
        "voxel_stair_stepping",
        "texel_density_clash",
        "muddy_unshifted_flat_ramp",
        "wrong_joint_pivot_scissor_gap",
        "flat_boxy_dead_face",
    ]

    records: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="wb_synth12_") as tmp_root:
        tmp_root_p = Path(tmp_root)
        for asset_id, bb_src, tex_src in candidates:
            try:
                orig_doc = json.loads(bb_src.read_text(errors="ignore"))
            except Exception:
                continue
            chosen_defects = rng.sample(defect_kinds, k=min(args.defects_per_asset, len(defect_kinds)))
            for dk in chosen_defects:
                work = tmp_root_p / f"{asset_id.replace('/', '_')}_{dk}"
                if work.exists():
                    shutil.rmtree(work)
                work_tex = work / "Textures"
                shutil.copytree(tex_src, work_tex)
                res = inject_defect(dk, orig_doc, work_tex, rng)
                if res is None:
                    continue
                mut_doc, flawed_snip, diag, fix_patch = res
                mut_bb = work / bb_src.name
                mut_bb.write_text(json.dumps(mut_doc, ensure_ascii=False), encoding="utf-8")

                preview_png = work / "preview.png"
                if not render_bbmodel_4view(mut_bb, work_tex, preview_png):
                    continue
                rel_img = save_normalized_image_file(preview_png, images_dir, max_edge=960)
                if not rel_img:
                    continue
                audit_out = run_wildsbound_audit(mut_bb, work_tex)

                h = hashlib.sha256(f"{asset_id}|{dk}|{rel_img}".encode()).hexdigest()[:10]
                user_text = (
                    f"请对存在故障或审美缺陷的资产 `{asset_id}` 进行法医审校并给出最小精确修复补丁。\n\n"
                    f"### 故障模型局部片段\n```json\n{flawed_snip}\n```\n\n"
                    f"### 自动化审计实测输出\n```json\n{audit_out}\n```"
                )
                asst_text = f"### 法医诊断\n\n{diag}\n\n### 最小精确修复方案\n\n{fix_patch}"
                records.append({
                    "id": f"track_d_synth_{h}",
                    "track": f"track_d_synthetic_{dk}",
                    "source_model": "mc3d-synthetic-verifier-v2",
                    "asset_id": asset_id,
                    "stage": "rework",
                    "images": [rel_img],
                    "messages": [
                        {"role": "system", "content": SYSTEM_FIXER},
                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
                        {"role": "assistant", "content": asst_text},
                    ],
                })

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[Track D Synthetic v2 (12 classes)] assets={len(candidates)} samples={len(records)} -> {out_jsonl}")


if __name__ == "__main__":
    main()
