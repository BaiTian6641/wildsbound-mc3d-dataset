#!/usr/bin/env python3
"""Standalone generator for Pilot #4: `soulfire_runeblade` (MC Dungeons Classic Weapon).

Mode: `labpbr_6ch` (6-channel LabPBR 1.3: cold dark steel, oiled forged iron, restrained
antique-gold accents <=6%, matte leather wrap, recessed cyan-azure soulfire fuller with 1px dark moat).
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
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.soulfire_runeblade.{s}"))


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


MAT_SPECS = {
    "cold_steel": {
        "ramp": [hex_rgb("#353F52"), hex_rgb("#4E5C73"), hex_rgb("#6E809B"), hex_rgb("#96ABC4")],
        "rough": 92, "metal": 225, "emissive": None,
    },
    "oiled_iron": {
        "ramp": [hex_rgb("#1E222B"), hex_rgb("#2E3442"), hex_rgb("#434B5E"), hex_rgb("#5C667D")],
        "rough": 122, "metal": 208, "emissive": None,
    },
    "antique_gold": {
        "ramp": [hex_rgb("#5C3D1E"), hex_rgb("#8C622B"), hex_rgb("#BA8A3E"), hex_rgb("#DFB662")],
        "rough": 106, "metal": 215, "emissive": None,
    },
    "leather_wrap": {
        "ramp": [hex_rgb("#382124"), hex_rgb("#543130"), hex_rgb("#73453E"), hex_rgb("#915C50")],
        "rough": 216, "metal": 0, "emissive": None,
    },
    "soulfire_core": {
        "ramp": [hex_rgb("#142638"), hex_rgb("#1D7CB8"), hex_rgb("#48D4FF"), hex_rgb("#C9F7FF")],
        "rough": 74, "metal": 0, "emissive": hex_rgb("#3CCBFF"),
    },
}


class WeaponAtlas:
    def __init__(self, size: int = 256, pad: int = 2) -> None:
        self.size = size
        self.pad = pad
        self.albedo = np.full((size, size, 4), [46, 52, 64, 255], dtype=np.uint8)
        self.rough = np.full((size, size), 120, dtype=np.uint8)
        self.metal = np.full((size, size), 190, dtype=np.uint8)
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

    def paint_face(self, rect: tuple[int, int, int, int], mat: str, face_name: str, style: str = "metal") -> None:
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

        bi = 2 if face_name == "up" else (0 if face_name == "down" else 1)
        a[:, :, :3] = ramp[bi]

        if style == "rune_fuller" and w >= 4 and h >= 6:
            # Recessed dark moat all around outer 1px + luminous cyan soulfire rune bar inside
            a[:, :, :3] = hex_rgb("#161D29")
            hi[:, :] = 124
            m[:, :] = 195
            r[:, :] = 120
            a[1:-1, 1:-1, :3] = hex_rgb("#5CE0FF")
            e[1:-1, 1:-1] = spec["emissive"]
            m[1:-1, 1:-1] = 0
            r[1:-1, 1:-1] = 70
            hi[1:-1, 1:-1] = 126
            # Rhythmic horizontal iron bridge bars across rune fuller (every 6px, 2px thick -> zero orphans)
            for y in range(4, h - 3, 6):
                a[y : min(h - 1, y + 2), 1:-1, :3] = hex_rgb("#1A2230")
                e[y : min(h - 1, y + 2), 1:-1] = 0
                m[y : min(h - 1, y + 2), 1:-1] = 200
                hi[y : min(h - 1, y + 2), 1:-1] = 129
        elif style == "soul_gem" and w >= 4 and h >= 4:
            a[:, :, :3] = hex_rgb("#141C28")
            hi[:, :] = 124
            a[1:-1, 1:-1, :3] = hex_rgb("#7BEBFF")
            e[1:-1, 1:-1] = spec["emissive"]
            m[1:-1, 1:-1] = 0
            r[1:-1, 1:-1] = 64
        elif style == "blade_edge" and w >= 4 and h >= 6:
            # Sharp bright vertical bevel toward cutting edge + darker fuller shadow
            a[:, :, :3] = ramp[1]
            a[:, :2, :3] = ramp[3]
            hi[:, :2] = 131
            a[:, -2:, :3] = ramp[0]
            hi[:, -2:] = 125
        elif style == "grip_wrap" and h >= 6:
            # Diagonal stitched leather grip bands (>=2px bands, clean no checker)
            for y in range(0, h, 4):
                a[y : min(h, y + 2), :, :3] = ramp[2]
                hi[y : min(h, y + 2), :] = 130
                a[min(h, y + 2) : min(h, y + 4), :, :3] = ramp[0]
                hi[min(h, y + 2) : min(h, y + 4), :] = 125
        else:
            if h >= 5 and face_name in ("north", "south", "east", "west"):
                a[:2, :, :3] = ramp[min(3, bi + 1)]
                hi[:2, :] = 131
                a[-2:, :, :3] = ramp[max(0, bi - 1)]
                hi[-2:, :] = 125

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


class WeaponBuilder:
    def __init__(self, ppu: float = 1.65) -> None:
        self.ppu = ppu
        self.atlas = WeaponAtlas(size=256, pad=2)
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
        face_styles: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        c_uid = uid(f"el.{name}")
        f = [r4(min(frm[i], to[i])) for i in range(3)]
        t = [r4(max(frm[i], to[i])) for i in range(3)]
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
            uw = max(2, int(round(max(1.25, du) * self.ppu)))
            vh = max(2, int(round(max(1.25, dv) * self.ppu)))
            rect = self.atlas.alloc(uw, vh)
            fm, fs = (face_styles or {}).get(fn, (mat, "metal"))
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


def build_soulfire_runeblade(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    wb = WeaponBuilder(ppu=1.6)
    g_root = wb.add_group("weapon_root", [0.0, 0.0, 0.0])
    g_hilt = wb.add_group("hilt", [0.0, 7.0, 0.0], parent="weapon_root")
    g_guard = wb.add_group("crossguard", [0.0, 12.0, 0.0], parent="hilt")
    g_blade = wb.add_group("blade", [0.0, 14.5, 0.0], parent="guard" if False else "crossguard")

    # --- 1. Counterweight Pommel & Leather-Wrapped Grip (grounded min_y == 0.0) ---
    wb.add_cube("pommel_base", "hilt", [-1.7, 0.0, -1.7], [1.7, 2.2, 1.7], "oiled_iron")
    wb.add_cube("pommel_facet", "hilt", [-1.4, 0.4, -1.4], [1.4, 2.6, 1.4], "oiled_iron", origin=[0, 1.5, 0], rot=[0, 45.0, 0])
    wb.add_cube("pommel_gem", "hilt", [-0.7, 0.3, -1.9], [0.7, 1.9, 1.9], "soulfire_core", face_styles={"south": ("soulfire_core", "soul_gem"), "north": ("soulfire_core", "soul_gem")})
    wb.add_cube("pommel_collar", "hilt", [-1.35, 2.4, -1.35], [1.35, 3.2, 1.35], "antique_gold")
    wb.add_cube("leather_grip", "hilt", [-1.05, 3.0, -1.15], [1.05, 11.2, 1.15], "leather_wrap", face_styles={"south": ("leather_wrap", "grip_wrap"), "north": ("leather_wrap", "grip_wrap"), "east": ("leather_wrap", "grip_wrap"), "west": ("leather_wrap", "grip_wrap")})
    wb.add_cube("grip_ring_mid", "hilt", [-1.25, 6.8, -1.3], [1.25, 7.6, 1.3], "oiled_iron")
    wb.add_cube("upper_ferrule", "hilt", [-1.4, 10.8, -1.4], [1.4, 11.8, 1.4], "antique_gold")

    # --- 2. Horned Gothic Crossguard + Central Soul-Gem Socket ---
    wb.add_cube("guard_hub", "crossguard", [-3.2, 11.5, -2.0], [3.2, 15.0, 2.0], "oiled_iron")
    wb.add_cube("guard_socket_bezel", "crossguard", [-1.9, 12.1, -2.35], [1.9, 14.5, 2.35], "antique_gold")
    wb.add_cube("guard_soul_gem", "crossguard", [-1.3, 12.4, -2.55], [1.3, 14.2, 2.55], "soulfire_core", face_styles={"south": ("soulfire_core", "soul_gem"), "north": ("soulfire_core", "soul_gem")})
    # Swept wing quillons (left/right angled gothic horns + thin outer barbs < 1.0 BB)
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        x0, x1 = (2.6, 7.6) if sgn > 0 else (-7.6, -2.6)
        wb.add_cube(f"quillon_arm_{side}", "crossguard", [x0, 12.1, -1.4], [x1, 14.6, 1.4], "oiled_iron", origin=[sgn * 3.0, 13.3, 0], rot=[0, 0, sgn * 16.0])
        tx0, tx1 = (6.6, 8.8) if sgn > 0 else (-8.8, -6.6)
        wb.add_cube(f"quillon_horn_{side}", "crossguard", [tx0, 13.6, -0.9], [tx1, 17.6, 0.9], "oiled_iron", origin=[sgn * 7.2, 14.2, 0], rot=[0, 0, -sgn * 22.0])
        # Thin decorative fang spine (< 0.8 BB)
        fx0, fx1 = (4.2, 5.0) if sgn > 0 else (-5.0, -4.2)
        wb.add_cube(f"quillon_fang_{side}", "crossguard", [fx0, 10.2, -0.45], [fx1, 12.8, 0.45], "oiled_iron", origin=[sgn * 4.6, 12.4, 0], rot=[0, 0, sgn * 14.0])

    # --- 3. Stepped Broad-Blade with Real Recessed Soulfire Rune Fuller ---
    # Ricasso heavy collar
    wb.add_cube("ricasso_frame", "blade", [-3.3, 14.6, -1.45], [3.3, 18.6, 1.45], "oiled_iron")
    wb.add_cube("ricasso_rune_slot", "blade", [-1.4, 15.2, -1.55], [1.4, 18.2, 1.55], "soulfire_core", face_styles={"south": ("soulfire_core", "rune_fuller"), "north": ("soulfire_core", "rune_fuller")})

    # Twin recessed steel side rails flanking the glowing central soulfire rune channel
    wb.add_cube("blade_core_spine", "blade", [-1.5, 18.2, -0.78], [1.5, 37.8, 0.78], "soulfire_core", face_styles={"south": ("soulfire_core", "rune_fuller"), "north": ("soulfire_core", "rune_fuller")})
    wb.add_cube("blade_bevel_L", "blade", [1.3, 18.2, -1.15], [3.6, 36.2, 1.15], "cold_steel", face_styles={"south": ("cold_steel", "blade_edge"), "north": ("cold_steel", "blade_edge")})
    wb.add_cube("blade_bevel_R", "blade", [-3.6, 18.2, -1.15], [-1.3, 36.2, 1.15], "cold_steel", face_styles={"south": ("cold_steel", "blade_edge"), "north": ("cold_steel", "blade_edge")})
    # Thin razor outer cutting edges (< 0.65 BB thickness)
    wb.add_cube("cutting_edge_L", "blade", [3.3, 18.6, -0.32], [4.3, 35.6, 0.32], "cold_steel")
    wb.add_cube("cutting_edge_R", "blade", [-4.3, 18.6, -0.32], [-3.3, 35.6, 0.32], "cold_steel")
    # Decorative mid-blade iron clamping band
    wb.add_cube("blade_mid_clamp", "blade", [-3.9, 25.4, -1.35], [3.9, 27.2, 1.35], "oiled_iron")

    # Tapered stepped MC Dungeons sword point
    wb.add_cube("blade_taper_upper", "blade", [-2.7, 35.6, -0.88], [2.7, 39.8, 0.88], "cold_steel")
    wb.add_cube("blade_tip_L", "blade", [0.0, 38.6, -0.42], [2.4, 42.6, 0.42], "cold_steel", origin=[0.0, 39.2, 0], rot=[0, 0, 22.0])
    wb.add_cube("blade_tip_R", "blade", [-2.4, 38.6, -0.42], [0.0, 42.6, 0.42], "cold_steel", origin=[0.0, 39.2, 0], rot=[0, 0, -22.0])
    wb.add_cube("blade_tip_spear", "blade", [-1.1, 39.6, -0.36], [1.1, 44.2, 0.36], "cold_steel")

    animations = [
        {
            "uuid": uid("anim.idle"), "name": "idle", "loop": "loop", "length": 2.4,
            "animators": {
                g_hilt: {"name": "hilt", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.2, 2.5, 4.0, 1.5), kf_rot(2.4, 0, 0, 0)]},
            },
        },
        {
            "uuid": uid("anim.cleave"), "name": "cleave_arc", "loop": "loop", "length": 1.6,
            "animators": {
                g_hilt: {"name": "hilt", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.5, -55.0, 0, -18.0), kf_rot(0.9, 68.0, 0, 24.0), kf_rot(1.6, 0, 0, 0)]},
            },
        },
    ]

    Image.fromarray(wb.atlas.albedo, mode="RGBA").save(tex_dir / "albedo.png", format="PNG", optimize=True)
    Image.fromarray(wb.atlas.build_normal(), mode="RGB").save(tex_dir / "normal.png", format="PNG", optimize=True)
    Image.fromarray(wb.atlas.rough, mode="L").save(tex_dir / "roughness.png", format="PNG", optimize=True)
    Image.fromarray(wb.atlas.metal, mode="L").save(tex_dir / "metallic.png", format="PNG", optimize=True)
    Image.fromarray(wb.atlas.height, mode="L").save(tex_dir / "height.png", format="PNG", optimize=True)
    Image.fromarray(wb.atlas.emissive, mode="RGB").save(tex_dir / "emissive.png", format="PNG", optimize=True)

    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": "soulfire_runeblade",
        "resolution": {"width": 256, "height": 256},
        "elements": wb.elements,
        "groups": [wb.groups[n] for n in wb.group_order],
        "outliner": wb.build_outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": animations,
    }
    bb_path = out_dir / "soulfire_runeblade.bbmodel"
    bb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[soulfire_runeblade] wrote {bb_path} (elements={len(wb.elements)}, groups={len(wb.group_order)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_soulfire_runeblade(args.out_dir)


if __name__ == "__main__":
    main()
