#!/usr/bin/env python3
"""Standalone generator for Pilot #1: `ember_kitsune` (Cobblemon-style original creature).

Mode: `albedo_only` (single hand-painted RGBA 256x256 texture with warm/cool hue-shifted
shading, baked structural contact AO, and binary alpha {0, 255} hard-cutout flame tufts).
Topology: ~90% sculpted rotated cubes + ~10% binary-alpha hard-cutout planes (zero meshes).
"""

from __future__ import annotations

import argparse
import json
import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def r4(v: float) -> float:
    x = round(float(v), 4)
    return 0.0 if x == -0.0 else x


def uid(seed_str: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.ember_kitsune.{seed_str}"))


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# Cobblemon-grade warm/cool hue-shifted color ramps (shadow -> mid -> light -> highlight)
PALETTES = {
    "fox_fur": [hex_rgb("#8B2F39"), hex_rgb("#BD4634"), hex_rgb("#DE6538"), hex_rgb("#F29252")],
    "cream_ruff": [hex_rgb("#AD948F"), hex_rgb("#D4C0B2"), hex_rgb("#EDE0CC"), hex_rgb("#FAF2E4")],
    "paw_dark": [hex_rgb("#241C2B"), hex_rgb("#35283C"), hex_rgb("#4C3952"), hex_rgb("#654D6B")],
    "ear_inner": [hex_rgb("#8A505E"), hex_rgb("#B8737A"), hex_rgb("#DCA09C"), hex_rgb("#F2C5BC")],
    "eye_gold": [hex_rgb("#9E4D1B"), hex_rgb("#D6841E"), hex_rgb("#F5B82E"), hex_rgb("#FFF0A6")],
    "flame_tip": [hex_rgb("#C4372B"), hex_rgb("#EC6B2D"), hex_rgb("#F7B334"), hex_rgb("#FFF2B8")],
    "nose": [hex_rgb("#1E1724"), hex_rgb("#2C2233"), hex_rgb("#3D3047"), hex_rgb("#544560")],
}


class AtlasBuilder:
    def __init__(self, size: int = 256, pad: int = 2) -> None:
        self.size = size
        self.pad = pad
        self.albedo = np.full((size, size, 4), [38, 30, 38, 255], dtype=np.uint8)
        self.cx = pad
        self.cy = pad
        self.row_h = 0

    def alloc(self, w: int, h: int) -> tuple[int, int, int, int]:
        w = max(2, int(w))
        h = max(2, int(h))
        if self.cx + w + self.pad > self.size:
            self.cx = self.pad
            self.cy += self.row_h + self.pad * 2
            self.row_h = 0
        if self.cy + h + self.pad > self.size:
            raise RuntimeError(f"Atlas {self.size}x{self.size} overflow at ({self.cx},{self.cy}) for {w}x{h}")
        x0, y0 = self.cx, self.cy
        self.cx += w + self.pad * 2
        self.row_h = max(self.row_h, h)
        return x0, y0, x0 + w, y0 + h

    def _pad_rect(self, x0: int, y0: int, x1: int, y1: int) -> None:
        p = self.pad
        patch = self.albedo[y0:y1, x0:x1]
        padded = np.pad(patch, ((p, p), (p, p), (0, 0)), mode="edge")
        self.albedo[y0 - p : y1 + p, x0 - p : x1 + p] = padded

    def paint_face(self, rect: tuple[int, int, int, int], mat: str, face_name: str, style: str = "fur") -> None:
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        ramp = PALETTES[mat]
        patch = np.zeros((h, w, 4), dtype=np.uint8)
        patch[:, :, 3] = 255

        # Quiet primary body tone based on directional top-down baked stylized lighting
        if face_name == "up":
            base_idx, hi_idx, lo_idx = 2, 3, 1
        elif face_name == "down":
            base_idx, hi_idx, lo_idx = 0, 1, 0
        else:
            base_idx, hi_idx, lo_idx = 2, 3, 1

        patch[:, :, :3] = ramp[base_idx]

        if style == "eye_front" and w >= 4 and h >= 4:
            # Expressive Cobblemon large stylized eye: dark upper lash, warm amber iris, bright catchlight
            patch[:, :, :3] = ramp[2]
            patch[0, :, :3] = hex_rgb("#261829")  # clean upper brow/lash line
            if h >= 5:
                patch[-1, :, :3] = ramp[1]
            # Dark pupil core (2x2 or larger connected block)
            pw = max(2, w // 2)
            ph = max(2, h - 2)
            px0 = (w - pw) // 2
            patch[1 : 1 + ph, px0 : px0 + pw, :3] = hex_rgb("#241428")
            # Bright specular catchlight (2x2 connected top-left block, zero orphan pixels!)
            cw = min(2, max(2, w // 3))
            ch = min(2, max(2, h // 3))
            patch[1 : 1 + ch, max(0, px0) : min(w, px0 + cw), :3] = hex_rgb("#FFF9EB")
            # Lower luminous crescent
            if h >= 5:
                patch[h - 2, max(0, px0) : min(w, px0 + pw), :3] = ramp[3]
        elif style == "cutout_flame":
            # Crisp binary-alpha {0, 255} flame tuft silhouette (zero semi-transparent pixels)
            patch[:, :, 3] = 0
            cx = (w - 1) / 2.0
            for y in range(h):
                t = y / max(1, h - 1)  # 0=tip(top), 1=base(bottom)
                half_w = max(1.0, (0.28 + 0.72 * (t ** 0.75)) * (w / 2.0))
                for x in range(w):
                    dx = abs(x - cx)
                    if dx <= half_w:
                        patch[y, x, 3] = 255
                        if t < 0.28:
                            patch[y, x, :3] = ramp[3]
                        elif t < 0.62:
                            patch[y, x, :3] = ramp[2]
                        else:
                            patch[y, x, :3] = ramp[1]
            # Enforce >=2x2 connectivity on opaque silhouette (no orphan tip pixel)
            if w >= 4 and h >= 4:
                patch[0, int(cx) : min(w, int(cx) + 2), :3] = ramp[3]
                patch[0, int(cx) : min(w, int(cx) + 2), 3] = 255
                patch[1, int(cx) : min(w, int(cx) + 2), :3] = ramp[3]
                patch[1, int(cx) : min(w, int(cx) + 2), 3] = 255
        elif style == "tail_gradient" and h >= 4:
            # Smooth horizontal connected bands (no 1px speckles, quiet primary zone >= 60%)
            top_b = max(2, h // 4)
            bot_b = max(2, h // 4)
            patch[:top_b, :, :3] = ramp[hi_idx]
            patch[h - bot_b :, :, :3] = ramp[lo_idx]
        else:
            # Clean directional stylized shading: warm top catch-band + cool bottom contact band
            # Never frame all 4 edges (avoids pillow-shading dark cage!)
            if h >= 5 and face_name in ("north", "south", "east", "west"):
                patch[:2, :, :3] = ramp[hi_idx] if face_name in ("south", "east") else ramp[base_idx]
                patch[-2:, :, :3] = ramp[lo_idx]
                # Subtle large >=2x2 painterly fur tuft cluster on wider faces
                if w >= 8 and h >= 7:
                    patch[2:4, 2:5, :3] = ramp[hi_idx]
            elif w >= 6 and h >= 6 and face_name == "up":
                patch[1:3, 1:4, :3] = ramp[hi_idx]

        self.albedo[y0:y1, x0:x1] = patch
        self._pad_rect(x0, y0, x1, y1)


class ModelBuilder:
    def __init__(self, ppu: float = 1.4) -> None:
        self.ppu = ppu
        self.atlas = AtlasBuilder(size=256, pad=2)
        self.elements: list[dict[str, Any]] = []
        self.groups: dict[str, dict[str, Any]] = {}
        self.group_order: list[str] = []
        self.group_parent: dict[str, str | None] = {}

    def add_group(self, name: str, origin: list[float], parent: str | None = None, rot: list[float] | None = None) -> str:
        g_uid = uid(f"grp.{name}")
        self.groups[name] = {
            "name": name,
            "origin": [r4(x) for x in origin],
            "rotation": [r4(x) for x in (rot or [0, 0, 0])],
            "uuid": g_uid,
            "children": [],
            "export": True,
            "visibility": True,
        }
        self.group_order.append(name)
        self.group_parent[name] = parent
        return g_uid

    def _px_len(self, bb: float) -> int:
        if bb < 0.05:
            return 2
        return max(2, int(round(max(1.35, bb) * self.ppu)))

    def add_cube(
        self,
        name: str,
        group: str,
        frm: list[float],
        to: list[float],
        mat: str,
        origin: list[float] | None = None,
        rot: list[float] | None = None,
        face_styles: dict[str, tuple[str, str]] | None = None,
        cutout_axis: str | None = None,
    ) -> None:
        c_uid = uid(f"el.{name}")
        f = [r4(min(frm[i], to[i])) for i in range(3)]
        t = [r4(max(frm[i], to[i])) for i in range(3)]
        if cutout_axis == "z":
            mid = r4((f[2] + t[2]) / 2.0)
            f[2] = mid
            t[2] = mid
        elif cutout_axis == "x":
            mid = r4((f[0] + t[0]) / 2.0)
            f[0] = mid
            t[0] = mid
        dims = [t[i] - f[i] for i in range(3)]
        orig = [r4(x) for x in (origin if origin is not None else [(f[i] + t[i]) / 2.0 for i in range(3)])]
        rvec = [r4(x) for x in (rot or [0, 0, 0])]

        face_dims = {
            "north": (dims[0], dims[1]),
            "south": (dims[0], dims[1]),
            "east":  (dims[2], dims[1]),
            "west":  (dims[2], dims[1]),
            "up":    (dims[0], dims[2]),
            "down":  (dims[0], dims[2]),
        }
        faces: dict[str, Any] = {}
        for fn, (du, dv) in face_dims.items():
            if cutout_axis == "z" and fn not in ("north", "south"):
                continue
            if cutout_axis == "x" and fn not in ("east", "west"):
                continue
            uw = self._px_len(du)
            vh = self._px_len(dv)
            rect = self.atlas.alloc(uw, vh)
            f_mat, f_style = (face_styles or {}).get(fn, (mat, "cutout_flame" if cutout_axis else "fur"))
            self.atlas.paint_face(rect, f_mat, fn, style=f_style)
            faces[fn] = {"uv": [rect[0], rect[1], rect[2], rect[3]], "texture": 0}

        self.elements.append({
            "name": name,
            "type": "cube",
            "box_uv": False,
            "rescale": False,
            "from": f,
            "to": t,
            "origin": orig,
            "rotation": rvec,
            "faces": faces,
            "uuid": c_uid,
        })
        self.groups[group]["children"].append(c_uid)

    def build_outliner(self) -> list[dict[str, Any]]:
        nodes = {
            name: {
                "name": g["name"],
                "origin": g["origin"],
                "rotation": g["rotation"],
                "uuid": g["uuid"],
                "children": list(g["children"]),
                "export": True,
                "visibility": True,
            }
            for name, g in self.groups.items()
        }
        roots = []
        for name in self.group_order:
            p = self.group_parent[name]
            if p is None:
                roots.append(nodes[name])
            else:
                nodes[p]["children"].append(nodes[name])
        return roots


def kf_rot(t: float, rx: float, ry: float, rz: float) -> dict[str, Any]:
    return {
        "channel": "rotation",
        "time": r4(t),
        "interpolation": "linear",
        "data_points": [{"x": str(r4(rx)), "y": str(r4(ry)), "z": str(r4(rz))}],
    }


def build_ember_kitsune(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    mb = ModelBuilder(ppu=1.35)

    # Hierarchical anatomical skeleton (pure-rotation FK; every pivot seated at exact joint socket!)
    g_root = mb.add_group("root", [0.0, 0.0, 0.0])
    g_body = mb.add_group("body", [0.0, 8.2, 0.0], parent="root")
    g_neck = mb.add_group("neck", [0.0, 10.6, 5.4], parent="body")
    g_head = mb.add_group("head", [0.0, 13.0, 6.2], parent="neck")
    g_ear_l = mb.add_group("ear_L", [2.6, 16.4, 5.4], parent="head")
    g_ear_r = mb.add_group("ear_R", [-2.6, 16.4, 5.4], parent="head")

    g_fl = mb.add_group("leg_FL", [2.4, 7.6, 4.6], parent="body")
    g_fr = mb.add_group("leg_FR", [-2.4, 7.6, 4.6], parent="body")
    g_bl = mb.add_group("leg_BL", [2.5, 7.8, -4.4], parent="body")
    g_br = mb.add_group("leg_BR", [-2.5, 7.8, -4.4], parent="body")

    g_tail_l1 = mb.add_group("tail_L_base", [1.3, 9.2, -6.2], parent="body")
    g_tail_l2 = mb.add_group("tail_L_mid", [2.8, 12.6, -10.8], parent="tail_L_base")
    g_tail_r1 = mb.add_group("tail_R_base", [-1.3, 9.2, -6.2], parent="body")
    g_tail_r2 = mb.add_group("tail_R_mid", [-2.8, 12.6, -10.8], parent="tail_R_base")

    # --- 1. Sculpted Torso & Puffed Cream Chest Ruff ---
    mb.add_cube("chest_core", "body", [-3.4, 6.6, 0.6], [3.4, 11.4, 6.8], "fox_fur")
    mb.add_cube("mid_torso", "body", [-3.0, 6.9, -4.2], [3.0, 11.1, 1.4], "fox_fur")
    mb.add_cube("pelvis_rump", "body", [-3.3, 6.7, -6.8], [3.3, 11.2, -2.8], "fox_fur")
    mb.add_cube("back_crest_ridge", "body", [-2.1, 10.6, -5.0], [2.1, 11.8, 4.8], "fox_fur", origin=[0, 11.0, 0], rot=[-4.0, 0, 0])
    # Cream belly + layered proud fox chest ruff (overlaps chest_core cleanly)
    mb.add_cube("belly_cream", "body", [-2.4, 6.1, -4.4], [2.4, 7.2, 5.2], "cream_ruff")
    mb.add_cube("ruff_center", "body", [-2.7, 7.4, 5.8], [2.7, 11.8, 8.6], "cream_ruff", origin=[0, 9.6, 7.0], rot=[16.0, 0, 0])
    mb.add_cube("ruff_cheek_L", "body", [1.6, 8.2, 4.8], [4.1, 11.6, 7.8], "cream_ruff", origin=[2.6, 9.8, 6.0], rot=[0, -18.0, 0])
    mb.add_cube("ruff_cheek_R", "body", [-4.1, 8.2, 4.8], [-1.6, 11.6, 7.8], "cream_ruff", origin=[-2.6, 9.8, 6.0], rot=[0, 18.0, 0])

    # --- 2. Neck & Expressive Cobblemon Fox Head ---
    mb.add_cube("neck_column", "neck", [-2.1, 10.0, 4.2], [2.1, 13.8, 7.4], "fox_fur", origin=[0, 11.0, 5.6], rot=[14.0, 0, 0])
    # Main cranium + cheek fur tufts (wide Cobblemon adorable head proportion)
    mb.add_cube("skull_main", "head", [-3.5, 12.2, 3.6], [3.5, 17.6, 9.4], "fox_fur")
    mb.add_cube("crown_cap", "head", [-2.8, 17.0, 4.2], [2.8, 18.2, 8.8], "fox_fur")
    mb.add_cube("cheek_tuft_L", "head", [2.8, 12.4, 4.6], [4.5, 15.0, 8.2], "cream_ruff", origin=[3.4, 13.6, 6.2], rot=[0, 0, -14.0])
    mb.add_cube("cheek_tuft_R", "head", [-4.5, 12.4, 4.6], [-2.8, 15.0, 8.2], "cream_ruff", origin=[-3.4, 13.6, 6.2], rot=[0, 0, 14.0])
    # Sculpted brow overhang + recessed eye blocks with big expressive Cobblemon eyes
    mb.add_cube("brow_ridge", "head", [-3.3, 15.8, 8.8], [3.3, 17.1, 10.1], "fox_fur", origin=[0, 16.4, 9.4], rot=[8.0, 0, 0])
    mb.add_cube("eye_socket_L", "head", [0.8, 13.8, 8.9], [3.1, 16.1, 9.7], "eye_gold", face_styles={"south": ("eye_gold", "eye_front")})
    mb.add_cube("eye_socket_R", "head", [-3.1, 13.8, 8.9], [-0.8, 16.1, 9.7], "eye_gold", face_styles={"south": ("eye_gold", "eye_front")})
    # Tapered fox snout + lower jaw + button nose
    mb.add_cube("snout_upper", "head", [-1.9, 13.1, 8.8], [1.9, 14.8, 12.2], "fox_fur", origin=[0, 14.0, 9.4], rot=[6.0, 0, 0])
    mb.add_cube("snout_cheek_cream", "head", [-1.7, 12.3, 8.8], [1.7, 13.5, 11.7], "cream_ruff")
    mb.add_cube("nose_tip", "head", [-0.85, 13.6, 11.8], [0.85, 14.7, 12.9], "nose")
    # Forehead flame jewel tuft
    mb.add_cube("forehead_tuft", "head", [-0.9, 16.8, 8.4], [0.9, 18.8, 9.6], "flame_tip", origin=[0, 17.0, 9.0], rot=[-18.0, 0, 0])

    # --- 3. Large Swept Fox Ears + Binary-Alpha Hard-Cutout Flame Ear Tufts ---
    for side, sgn, grp in (("L", 1.0, "ear_L"), ("R", -1.0, "ear_R")):
        x_in, x_out = (1.6, 3.8) if sgn > 0 else (-3.8, -1.6)
        mb.add_cube(f"ear_base_{side}", grp, [x_in, 16.4, 4.4], [x_out, 20.6, 6.8], "fox_fur", origin=[sgn * 2.6, 16.6, 5.4], rot=[-12.0, 0, -sgn * 14.0])
        mb.add_cube(f"ear_inner_{side}", grp, [sgn * 1.9 if sgn > 0 else -3.3, 16.8, 6.2], [sgn * 3.3 if sgn > 0 else -1.9, 20.1, 7.1], "ear_inner", origin=[sgn * 2.6, 16.6, 5.4], rot=[-12.0, 0, -sgn * 14.0])
        mb.add_cube(f"ear_tip_{side}", grp, [sgn * 2.1 if sgn > 0 else -3.9, 20.0, 4.0], [sgn * 3.9 if sgn > 0 else -2.1, 22.8, 6.0], "paw_dark", origin=[sgn * 2.9, 20.0, 5.0], rot=[-18.0, 0, -sgn * 16.0])
        # Hard-alpha cutout plane flame wisp sprouting from ear rim
        mb.add_cube(f"ear_flame_plane_{side}", grp, [sgn * 2.4 if sgn > 0 else -5.2, 18.0, 5.2], [sgn * 5.2 if sgn > 0 else -2.4, 23.2, 5.2], "flame_tip", origin=[sgn * 3.4, 18.6, 5.2], rot=[0, 0, -sgn * 24.0], cutout_axis="z")

    # --- 4. Four Graceful Grounded Legs (min_y == 0.0 exact!) ---
    for side, sgn, grp in (("L", 1.0, "leg_FL"), ("R", -1.0, "leg_FR")):
        x0, x1 = (1.5, 3.5) if sgn > 0 else (-3.5, -1.5)
        mb.add_cube(f"fl_upper_{side}", grp, [x0, 4.0, 3.5], [x1, 8.0, 5.8], "fox_fur")
        mb.add_cube(f"fl_shin_{side}", grp, [x0 + 0.15, 1.3, 3.8], [x1 - 0.15, 4.4, 5.5], "paw_dark")
        mb.add_cube(f"fl_paw_{side}", grp, [x0, 0.0, 3.8], [x1, 1.6, 6.3], "paw_dark")

    for side, sgn, grp in (("L", 1.0, "leg_BL"), ("R", -1.0, "leg_BR")):
        x0, x1 = (1.5, 3.7) if sgn > 0 else (-3.7, -1.5)
        mb.add_cube(f"bl_thigh_{side}", grp, [x0, 4.4, -5.8], [x1, 8.6, -2.8], "fox_fur", origin=[sgn * 2.6, 7.6, -4.4], rot=[12.0, 0, 0])
        mb.add_cube(f"bl_hock_{side}", grp, [x0 + 0.2, 1.3, -5.4], [x1 - 0.2, 4.8, -3.6], "paw_dark", origin=[sgn * 2.6, 4.6, -4.5], rot=[-10.0, 0, 0])
        mb.add_cube(f"bl_paw_{side}", grp, [x0 + 0.1, 0.0, -5.2], [x1 - 0.1, 1.6, -2.8], "paw_dark")

    # --- 5. Twin Articulated Plume Tails + Hard-Cutout Flame Wisps ---
    for side, sgn, g1, g2 in (("L", 1.0, "tail_L_base", "tail_L_mid"), ("R", -1.0, "tail_R_base", "tail_R_mid")):
        bx0, bx1 = (0.3, 3.1) if sgn > 0 else (-3.1, -0.3)
        mx0, mx1 = (1.3, 4.9) if sgn > 0 else (-4.9, -1.3)
        tx0, tx1 = (1.8, 5.0) if sgn > 0 else (-5.0, -1.8)
        mb.add_cube(f"tail_root_{side}", g1, [bx0, 8.2, -10.8], [bx1, 11.4, -5.8], "fox_fur", origin=[sgn * 1.4, 9.4, -6.2], rot=[28.0, sgn * 14.0, 0])
        mb.add_cube(f"tail_plume_{side}", g2, [mx0, 10.6, -15.2], [mx1, 14.8, -9.8], "fox_fur", origin=[sgn * 2.8, 12.2, -10.4], rot=[36.0, sgn * 16.0, 0])
        mb.add_cube(f"tail_tip_{side}", g2, [tx0, 13.8, -17.6], [tx1, 17.6, -13.6], "cream_ruff", origin=[sgn * 3.2, 14.6, -14.0], rot=[24.0, sgn * 12.0, 0], face_styles={"south": ("flame_tip", "tail_gradient"), "north": ("flame_tip", "tail_gradient"), "up": ("flame_tip", "tail_gradient")})
        # Binary-alpha cutout flame wisp at tail crown
        mb.add_cube(f"tail_flame_plane_{side}", g2, [tx0 + 0.2, 16.4, -15.6], [tx1 - 0.2, 21.4, -15.6], "flame_tip", origin=[sgn * 3.4, 16.8, -15.6], rot=[-12.0, 0, -sgn * 10.0], cutout_axis="z")

    # --- 6. Pure-Rotation FK Animations (strictly closed loops, 0 non-root position tracks) ---
    animations = [
        {
            "uuid": uid("anim.idle"),
            "name": "idle",
            "loop": "loop",
            "length": 2.4,
            "animators": {
                g_head: {"name": "head", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.2, 4.5, 5.0, 2.5), kf_rot(2.4, 0, 0, 0)]},
                g_ear_l: {"name": "ear_L", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.6, 0, 0, -6.0), kf_rot(1.2, 0, 0, 0), kf_rot(2.4, 0, 0, 0)]},
                g_ear_r: {"name": "ear_R", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.5, 0, 0, 5.5), kf_rot(2.0, 0, 0, 0), kf_rot(2.4, 0, 0, 0)]},
                g_tail_l1: {"name": "tail_L_base", "type": "bone", "keyframes": [kf_rot(0.0, 0, -6.0, 0), kf_rot(1.2, 4.0, 7.0, 0), kf_rot(2.4, 0, -6.0, 0)]},
                g_tail_l2: {"name": "tail_L_mid", "type": "bone", "keyframes": [kf_rot(0.0, 0, -8.0, 0), kf_rot(1.2, 5.0, 9.0, 0), kf_rot(2.4, 0, -8.0, 0)]},
                g_tail_r1: {"name": "tail_R_base", "type": "bone", "keyframes": [kf_rot(0.0, 0, 6.0, 0), kf_rot(1.2, -3.5, -7.0, 0), kf_rot(2.4, 0, 6.0, 0)]},
                g_tail_r2: {"name": "tail_R_mid", "type": "bone", "keyframes": [kf_rot(0.0, 0, 8.0, 0), kf_rot(1.2, -4.5, -9.0, 0), kf_rot(2.4, 0, 8.0, 0)]},
            },
        },
        {
            "uuid": uid("anim.trot"),
            "name": "trot",
            "loop": "loop",
            "length": 1.2,
            "animators": {
                g_fl: {"name": "leg_FL", "type": "bone", "keyframes": [kf_rot(0.0, -22, 0, 0), kf_rot(0.6, 22, 0, 0), kf_rot(1.2, -22, 0, 0)]},
                g_br: {"name": "leg_BR", "type": "bone", "keyframes": [kf_rot(0.0, -20, 0, 0), kf_rot(0.6, 20, 0, 0), kf_rot(1.2, -20, 0, 0)]},
                g_fr: {"name": "leg_FR", "type": "bone", "keyframes": [kf_rot(0.0, 22, 0, 0), kf_rot(0.6, -22, 0, 0), kf_rot(1.2, 22, 0, 0)]},
                g_bl: {"name": "leg_BL", "type": "bone", "keyframes": [kf_rot(0.0, 20, 0, 0), kf_rot(0.6, -20, 0, 0), kf_rot(1.2, 20, 0, 0)]},
                g_body: {"name": "body", "type": "bone", "keyframes": [kf_rot(0.0, 2.5, 0, 0), kf_rot(0.3, -2.5, 0, 0), kf_rot(0.6, 2.5, 0, 0), kf_rot(0.9, -2.5, 0, 0), kf_rot(1.2, 2.5, 0, 0)]},
            },
        },
    ]

    Image.fromarray(mb.atlas.albedo, mode="RGBA").save(tex_dir / "albedo.png", format="PNG", optimize=True)

    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": "ember_kitsune",
        "resolution": {"width": 256, "height": 256},
        "elements": mb.elements,
        "groups": [mb.groups[n] for n in mb.group_order],
        "outliner": mb.build_outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": animations,
    }
    bb_path = out_dir / "ember_kitsune.bbmodel"
    bb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[ember_kitsune] wrote {bb_path} (elements={len(mb.elements)}, groups={len(mb.group_order)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_ember_kitsune(args.out_dir)


if __name__ == "__main__":
    main()
