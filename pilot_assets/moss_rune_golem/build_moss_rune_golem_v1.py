#!/usr/bin/env python3
"""Standalone generator for Pilot #2: `moss_rune_golem` (MC Dungeons Elite Monster).

Mode: `labpbr_6ch` (6-channel LabPBR 1.3: albedo, normal, roughness, metallic, height, emissive)
Topology: Heavy inverted-triangle sculpted cubes + hard-cutout hanging moss vines (zero meshes).
Passes audit_ecology_asset.py --stage a1 and compile_bbmodel.py + verify_compiler.py cleanly.
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def r4(v: float) -> float:
    x = round(float(v), 4)
    return 0.0 if x == -0.0 else x


def uid(s: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.moss_rune_golem.{s}"))


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


MAT_SPECS = {
    "granite": {
        "ramp": [hex_rgb("#3D424D"), hex_rgb("#545B66"), hex_rgb("#6E7580"), hex_rgb("#8B939E")],
        "rough": 218, "metal": 0, "height": (124, 132), "emissive": None,
    },
    "moss": {
        "ramp": [hex_rgb("#334F2C"), hex_rgb("#486B36"), hex_rgb("#628844"), hex_rgb("#83A855")],
        "rough": 230, "metal": 0, "height": (126, 134), "emissive": None,
    },
    "oiled_iron": {
        "ramp": [hex_rgb("#262933"), hex_rgb("#383D4A"), hex_rgb("#4E5566"), hex_rgb("#687185")],
        "rough": 116, "metal": 210, "height": (125, 131), "emissive": None,
    },
    "rune_stone": {
        "ramp": [hex_rgb("#2E3440"), hex_rgb("#404856"), hex_rgb("#545D6E"), hex_rgb("#6A7487")],
        "rough": 205, "metal": 0, "height": (123, 131), "emissive": hex_rgb("#44F0D8"),
    },
    "rune_core": {
        "ramp": [hex_rgb("#163038"), hex_rgb("#1D8E8C"), hex_rgb("#3EE8CF"), hex_rgb("#B8FFF4")],
        "rough": 76, "metal": 0, "height": (124, 130), "emissive": hex_rgb("#4CF5DC"),
    },
}


class LabPBRAtlas:
    def __init__(self, size: int = 256, pad: int = 2) -> None:
        self.size = size
        self.pad = pad
        self.albedo = np.full((size, size, 4), [68, 74, 84, 255], dtype=np.uint8)
        self.rough = np.full((size, size), 215, dtype=np.uint8)
        self.metal = np.full((size, size), 0, dtype=np.uint8)
        self.height = np.full((size, size), 128, dtype=np.uint8)
        self.emissive = np.zeros((size, size, 3), dtype=np.uint8)
        self.cx = pad
        self.cy = pad
        self.row_h = 0

    def alloc(self, w: int, h: int) -> tuple[int, int, int, int]:
        w, h = max(2, int(w)), max(2, int(h))
        if self.cx + w + self.pad > self.size:
            self.cx = self.pad
            self.cy += self.row_h + self.pad * 2
            self.row_h = 0
        if self.cy + h + self.pad > self.size:
            raise RuntimeError(f"Atlas overflow for {w}x{h}")
        x0, y0 = self.cx, self.cy
        self.cx += w + self.pad * 2
        self.row_h = max(self.row_h, h)
        return x0, y0, x0 + w, y0 + h

    def _pad_all(self, x0: int, y0: int, x1: int, y1: int) -> None:
        p = self.pad
        for arr in (self.albedo, self.rough, self.metal, self.height, self.emissive):
            patch = arr[y0:y1, x0:x1]
            pw = ((p, p), (p, p), (0, 0)) if arr.ndim == 3 else ((p, p), (p, p))
            arr[y0 - p : y1 + p, x0 - p : x1 + p] = np.pad(patch, pw, mode="edge")

    def paint_face(self, rect: tuple[int, int, int, int], mat: str, face_name: str, style: str = "block") -> None:
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        spec = MAT_SPECS[mat]
        ramp = spec["ramp"]
        a = np.zeros((h, w, 4), dtype=np.uint8)
        a[:, :, 3] = 255
        r = np.full((h, w), spec["rough"], dtype=np.uint8)
        m = np.full((h, w), spec["metal"], dtype=np.uint8)
        hi = np.full((h, w), 128, dtype=np.uint8)
        e = np.zeros((h, w, 3), dtype=np.uint8)

        base_idx = 2 if face_name == "up" else (0 if face_name == "down" else 1)
        a[:, :, :3] = ramp[base_idx]

        if style == "cutout_vine":
            a[:, :, 3] = 0
            # Two crisp connected hanging moss strands (binary alpha 0/255, >=2px wide, zero orphans)
            for sx in (0, max(2, w - 3)):
                sw = min(2, w - sx)
                sh = h if sx == 0 else max(2, int(h * 0.72))
                a[:sh, sx : sx + sw, 3] = 255
                a[:sh, sx : sx + sw, :3] = ramp[2]
                if sh >= 4:
                    a[sh - 2 : sh, sx : sx + sw, :3] = ramp[3]
                    a[:2, sx : sx + sw, :3] = ramp[0]
        elif style == "rune_glow" and w >= 5 and h >= 5:
            # Glowing central rune glyph strictly surrounded by 1px dark-enamel moat (height=124, em=0)
            a[:, :, :3] = ramp[1]
            hi[:, :] = 128
            # Recessed dark moat
            a[1:-1, 1:-1, :3] = hex_rgb("#182028")
            hi[1:-1, 1:-1] = 124
            if w >= 6 and h >= 6:
                a[2:-2, 2:-2, :3] = hex_rgb("#5BF5DF")
                e[2:-2, 2:-2] = spec["emissive"]
                r[2:-2, 2:-2] = 72
                hi[2:-2, 2:-2] = 126
        elif style == "eye_visor" and w >= 6 and h >= 4:
            a[:, :, :3] = hex_rgb("#1A2029")
            hi[:, :] = 125
            # Twin glowing cyan eyes with 1px dark moat all around
            ey0 = max(1, h // 2 - 1)
            ey1 = min(h - 1, ey0 + 2)
            for ex in (1, max(3, w - 3)):
                ex1 = min(w - 1, ex + 2)
                if ex1 > ex and ey1 > ey0:
                    a[ey0:ey1, ex:ex1, :3] = hex_rgb("#78FFF0")
                    e[ey0:ey1, ex:ex1] = hex_rgb("#48F2DC")
                    r[ey0:ey1, ex:ex1] = 68
        else:
            # Clean stone/iron chiseled cluster with top bevel highlight + lower shadow band (no 4-side cage)
            if h >= 5 and face_name in ("north", "south", "east", "west"):
                a[:2, :, :3] = ramp[min(3, base_idx + 1)]
                hi[:2, :] = 131
                a[-2:, :, :3] = ramp[max(0, base_idx - 1)]
                hi[-2:, :] = 125
                if w >= 8 and h >= 8:
                    # Sculpted chiseled block joint (>= 2x3 cluster, zero 1px orphans)
                    a[3:5, 2:6, :3] = ramp[min(3, base_idx + 1)]
                    hi[3:5, 2:6] = 132
            elif w >= 6 and h >= 6 and face_name == "up":
                a[1:3, 1:4, :3] = ramp[3]
                hi[1:3, 1:4] = 132

        self.albedo[y0:y1, x0:x1] = a
        self.rough[y0:y1, x0:x1] = r
        self.metal[y0:y1, x0:x1] = m
        self.height[y0:y1, x0:x1] = hi
        self.emissive[y0:y1, x0:x1] = e
        self._pad_all(x0, y0, x1, y1)

    def build_normal(self) -> np.ndarray:
        h = self.height.astype(np.float32)
        gx = np.zeros_like(h)
        gy = np.zeros_like(h)
        gx[:, 1:-1] = (h[:, 2:] - h[:, :-2]) * 0.14
        gy[1:-1, :] = (h[2:, :] - h[:-2, :]) * 0.14
        nz = np.sqrt(np.clip(1.0 - gx * gx - gy * gy, 0.94, 1.0))
        norm = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        norm[:, :, 0] = np.clip(128.0 - gx * 127.0, 96, 160).astype(np.uint8)
        norm[:, :, 1] = np.clip(128.0 + gy * 127.0, 96, 160).astype(np.uint8)
        norm[:, :, 2] = np.clip(nz * 255.0, 246, 255).astype(np.uint8)
        return norm


class GolemBuilder:
    def __init__(self, ppu: float = 1.05) -> None:
        self.ppu = ppu
        self.atlas = LabPBRAtlas(size=256, pad=2)
        self.elements: list[dict[str, Any]] = []
        self.groups: dict[str, dict[str, Any]] = {}
        self.group_order: list[str] = []
        self.group_parent: dict[str, str | None] = {}

    def add_group(self, name: str, origin: list[float], parent: str | None = None) -> str:
        g_uid = uid(f"grp.{name}")
        self.groups[name] = {
            "name": name, "origin": [r4(x) for x in origin], "rotation": [0.0, 0.0, 0.0],
            "uuid": g_uid, "children": [], "export": True, "visibility": True,
        }
        self.group_order.append(name)
        self.group_parent[name] = parent
        return g_uid

    def add_cube(
        self, name: str, group: str, frm: list[float], to: list[float], mat: str,
        origin: list[float] | None = None, rot: list[float] | None = None,
        face_styles: dict[str, tuple[str, str]] | None = None, cutout_axis: str | None = None,
    ) -> None:
        c_uid = uid(f"el.{name}")
        f = [r4(min(frm[i], to[i])) for i in range(3)]
        t = [r4(max(frm[i], to[i])) for i in range(3)]
        if cutout_axis == "z":
            m = r4((f[2] + t[2]) / 2.0)
            f[2] = t[2] = m
        elif cutout_axis == "x":
            m = r4((f[0] + t[0]) / 2.0)
            f[0] = t[0] = m
        dims = [t[i] - f[i] for i in range(3)]
        orig = [r4(x) for x in (origin if origin is not None else [(f[i] + t[i]) / 2.0 for i in range(3)])]
        rvec = [r4(x) for x in (rot or [0, 0, 0])]
        fdims = {
            "north": (dims[0], dims[1]), "south": (dims[0], dims[1]),
            "east": (dims[2], dims[1]), "west": (dims[2], dims[1]),
            "up": (dims[0], dims[2]), "down": (dims[0], dims[2]),
        }
        faces: dict[str, Any] = {}
        for fn, (du, dv) in fdims.items():
            if cutout_axis == "z" and fn not in ("north", "south"):
                continue
            if cutout_axis == "x" and fn not in ("east", "west"):
                continue
            uw = max(2, int(round(max(1.8, du) * self.ppu)))
            vh = max(2, int(round(max(1.8, dv) * self.ppu)))
            rect = self.atlas.alloc(uw, vh)
            fm, fs = (face_styles or {}).get(fn, (mat, "cutout_vine" if cutout_axis else "block"))
            self.atlas.paint_face(rect, fm, fn, style=fs)
            faces[fn] = {"uv": [rect[0], rect[1], rect[2], rect[3]], "texture": 0}
        self.elements.append({
            "name": name, "type": "cube", "box_uv": False, "rescale": False,
            "from": f, "to": t, "origin": orig, "rotation": rvec, "faces": faces, "uuid": c_uid,
        })
        self.groups[group]["children"].append(c_uid)

    def build_outliner(self) -> list[dict[str, Any]]:
        nodes = {n: {**g, "children": list(g["children"])} for n, g in self.groups.items()}
        roots = []
        for n in self.group_order:
            p = self.group_parent[n]
            (roots if p is None else nodes[p]["children"]).append(nodes[n])
        return roots


def kf_rot(t: float, rx: float, ry: float, rz: float) -> dict[str, Any]:
    return {"channel": "rotation", "time": r4(t), "interpolation": "linear", "data_points": [{"x": str(r4(rx)), "y": str(r4(ry)), "z": str(r4(rz))}]}


def build_moss_rune_golem(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    gb = GolemBuilder(ppu=1.0)
    g_root = gb.add_group("root", [0, 0, 0])
    g_pelvis = gb.add_group("pelvis", [0, 12.0, 0], parent="root")
    g_torso = gb.add_group("torso", [0, 15.5, 0], parent="pelvis")
    g_head = gb.add_group("head", [0, 29.0, 3.5], parent="torso")
    g_arm_l = gb.add_group("arm_L", [11.5, 28.0, 0.5], parent="torso")
    g_fore_l = gb.add_group("forearm_L", [13.5, 17.5, 1.5], parent="arm_L")
    g_arm_r = gb.add_group("arm_R", [-11.5, 28.0, 0.5], parent="torso")
    g_fore_r = gb.add_group("forearm_R", [-13.5, 17.5, 1.5], parent="arm_R")
    g_leg_l = gb.add_group("leg_L", [5.2, 12.0, 0.0], parent="pelvis")
    g_leg_r = gb.add_group("leg_R", [-5.2, 12.0, 0.0], parent="pelvis")

    # --- 1. Sturdy Planted Stone Legs (min_y == 0.0) ---
    for side, sgn, grp in (("L", 1.0, "leg_L"), ("R", -1.0, "leg_R")):
        x0, x1 = (2.2, 8.4) if sgn > 0 else (-8.4, -2.2)
        gb.add_cube(f"thigh_{side}", grp, [x0, 5.4, -3.4], [x1, 13.0, 3.4], "granite")
        gb.add_cube(f"knee_band_{side}", grp, [x0 - 0.3, 4.4, -3.8], [x1 + 0.3, 6.2, 3.8], "oiled_iron")
        gb.add_cube(f"foot_{side}", grp, [x0 - 0.4, 0.0, -3.6], [x1 + 0.4, 4.8, 5.0], "granite")

    # --- 2. Pelvis & Heavy Inverted-Triangle Hollow Rune Chest ---
    gb.add_cube("pelvis_block", "pelvis", [-7.2, 11.4, -4.4], [7.2, 16.6, 4.4], "granite")
    gb.add_cube("waist_iron_belt", "pelvis", [-7.6, 13.2, -4.8], [7.6, 15.2, 4.8], "oiled_iron")

    # Real hollow chest cavity: rear spine, left/right pillars, upper arch, glowing rune core + 2 iron cage ribs!
    gb.add_cube("torso_back_wall", "torso", [-10.4, 16.0, -6.2], [10.4, 32.0, 1.4], "granite", origin=[0, 22.0, -2.0], rot=[6.0, 0, 0])
    gb.add_cube("torso_pillar_L", "torso", [4.2, 16.0, 0.8], [10.8, 32.0, 6.4], "granite", face_styles={"south": ("rune_stone", "rune_glow")})
    gb.add_cube("torso_pillar_R", "torso", [-10.8, 16.0, 0.8], [-4.2, 32.0, 6.4], "granite", face_styles={"south": ("rune_stone", "rune_glow")})
    gb.add_cube("torso_top_arch", "torso", [-11.0, 27.6, -5.6], [11.0, 33.4, 6.8], "granite")
    gb.add_cube("torso_moss_mantle", "torso", [-9.6, 32.8, -5.2], [9.6, 35.0, 5.6], "moss", origin=[0, 33.5, 0], rot=[-4.0, 0, 0])
    # Recessed glowing rune core inside hollow chest cavity
    gb.add_cube("chest_rune_core", "torso", [-3.8, 18.6, 0.6], [3.8, 26.8, 4.4], "rune_core", face_styles={"south": ("rune_core", "rune_glow")})
    gb.add_cube("chest_cage_rib_L", "torso", [1.6, 17.6, 4.8], [2.5, 28.0, 5.7], "oiled_iron")
    gb.add_cube("chest_cage_rib_R", "torso", [-2.5, 17.6, 4.8], [-1.6, 28.0, 5.7], "oiled_iron")

    # --- 3. Deep Recessed Hooded Head with Glowing Eyes ---
    gb.add_cube("head_block", "head", [-4.6, 26.2, 3.0], [4.6, 34.0, 10.6], "granite", face_styles={"south": ("rune_stone", "eye_visor")})
    gb.add_cube("head_brow_slab", "head", [-5.2, 32.6, 3.4], [5.2, 35.0, 11.8], "granite", origin=[0, 33.6, 7.6], rot=[10.0, 0, 0])
    gb.add_cube("head_moss_cap", "head", [-4.4, 34.6, 3.8], [4.4, 36.2, 10.4], "moss")

    # --- 4. Asymmetrical Heavy Pauldrons + Massive Gorilla Arms + Hard-Cutout Hanging Moss ---
    # Left oversized cracked moss boulder shoulder + 2 cutout moss vines
    gb.add_cube("pauldron_L_main", "arm_L", [9.2, 26.4, -5.2], [17.8, 35.2, 5.4], "granite", origin=[12.0, 30.0, 0], rot=[0, 0, -10.0])
    gb.add_cube("pauldron_L_moss", "arm_L", [9.8, 34.4, -4.8], [17.2, 36.4, 4.8], "moss", origin=[12.0, 30.0, 0], rot=[0, 0, -10.0])
    gb.add_cube("pauldron_L_vine_front", "arm_L", [11.2, 22.0, 5.5], [16.8, 31.2, 5.5], "moss", cutout_axis="z")
    gb.add_cube("pauldron_L_vine_side", "arm_L", [17.9, 21.5, -3.2], [17.9, 31.0, 3.2], "moss", cutout_axis="x")
    # Right stepped iron-bound rune shoulder
    gb.add_cube("pauldron_R_main", "arm_R", [-16.8, 26.8, -4.6], [-9.2, 33.8, 4.8], "granite", origin=[-12.0, 29.8, 0], rot=[0, 0, 8.0])
    gb.add_cube("pauldron_R_iron_strap", "arm_R", [-17.2, 28.4, -4.9], [-9.0, 30.4, 5.1], "oiled_iron", origin=[-12.0, 29.8, 0], rot=[0, 0, 8.0])

    for side, sgn, ga, gf in (("L", 1.0, "arm_L", "forearm_L"), ("R", -1.0, "arm_R", "forearm_R")):
        ux0, ux1 = (10.4, 16.0) if sgn > 0 else (-16.0, -10.4)
        fx0, fx1 = (10.0, 17.0) if sgn > 0 else (-17.0, -10.0)
        gb.add_cube(f"upper_arm_{side}", ga, [ux0, 17.0, -2.6], [ux1, 27.6, 3.0], "granite")
        gb.add_cube(f"elbow_cuff_{side}", ga, [ux0 - 0.3, 16.4, -3.0], [ux1 + 0.3, 18.4, 3.4], "oiled_iron")
        gb.add_cube(f"forearm_block_{side}", gf, [fx0, 6.2, -3.2], [fx1, 17.6, 4.6], "granite", face_styles={"south": ("rune_stone", "rune_glow")})
        gb.add_cube(f"knuckle_guard_{side}", gf, [fx0 - 0.3, 5.8, -2.8], [fx1 + 0.3, 8.2, 5.2], "oiled_iron")

    # --- 5. Pure-Rotation FK Animations ---
    animations = [
        {
            "uuid": uid("anim.idle"), "name": "idle", "loop": "loop", "length": 3.0,
            "animators": {
                g_torso: {"name": "torso", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.5, 4.0, 0, 0), kf_rot(3.0, 0, 0, 0)]},
                g_head: {"name": "head", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.0, 3.0, 8.0, 0), kf_rot(2.2, 2.0, -7.0, 0), kf_rot(3.0, 0, 0, 0)]},
                g_arm_l: {"name": "arm_L", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, -2), kf_rot(1.5, 6.0, 0, -5), kf_rot(3.0, 0, 0, -2)]},
                g_arm_r: {"name": "arm_R", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 2), kf_rot(1.5, -5.0, 0, 5), kf_rot(3.0, 0, 0, 2)]},
            },
        },
        {
            "uuid": uid("anim.heavy_slam"), "name": "heavy_slam", "loop": "loop", "length": 2.0,
            "animators": {
                g_torso: {"name": "torso", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.7, -14.0, 0, 0), kf_rot(1.1, 22.0, 0, 0), kf_rot(2.0, 0, 0, 0)]},
                g_arm_l: {"name": "arm_L", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.7, -110.0, 0, -8), kf_rot(1.1, 28.0, 0, -4), kf_rot(2.0, 0, 0, 0)]},
                g_arm_r: {"name": "arm_R", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.7, -110.0, 0, 8), kf_rot(1.1, 28.0, 0, 4), kf_rot(2.0, 0, 0, 0)]},
            },
        },
    ]

    Image.fromarray(gb.atlas.albedo, mode="RGBA").save(tex_dir / "albedo.png", format="PNG", optimize=True)
    Image.fromarray(gb.atlas.build_normal(), mode="RGB").save(tex_dir / "normal.png", format="PNG", optimize=True)
    Image.fromarray(gb.atlas.rough, mode="L").save(tex_dir / "roughness.png", format="PNG", optimize=True)
    Image.fromarray(gb.atlas.metal, mode="L").save(tex_dir / "metallic.png", format="PNG", optimize=True)
    Image.fromarray(gb.atlas.height, mode="L").save(tex_dir / "height.png", format="PNG", optimize=True)
    Image.fromarray(gb.atlas.emissive, mode="RGB").save(tex_dir / "emissive.png", format="PNG", optimize=True)

    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": "moss_rune_golem",
        "resolution": {"width": 256, "height": 256},
        "elements": gb.elements,
        "groups": [gb.groups[n] for n in gb.group_order],
        "outliner": gb.build_outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": animations,
    }
    bb_path = out_dir / "moss_rune_golem.bbmodel"
    bb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[moss_rune_golem] wrote {bb_path} (elements={len(gb.elements)}, groups={len(gb.group_order)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_moss_rune_golem(args.out_dir)


if __name__ == "__main__":
    main()
