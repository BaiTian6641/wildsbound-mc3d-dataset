#!/usr/bin/env python3
"""Standalone generator for Pilot #5: `gilded_dungeon_chest` (MC Dungeons Interactive Prop).

Mode: `albedo_only` (single hand-painted RGBA 256x256 pixel texture with warm oak woodgrain,
forged dark iron straps, antique gold trim, and real hollow interior with gold treasure + ruby).
Hinge pivot placed strictly along rear hinge line `(0, 10.0, -6.6)` for zero-clipping lid FK!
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
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.gilded_dungeon_chest.{s}"))


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


PALETTES = {
    "aged_oak": [hex_rgb("#4E2E26"), hex_rgb("#734530"), hex_rgb("#965E3B"), hex_rgb("#BD8350")],
    "dark_iron": [hex_rgb("#242733"), hex_rgb("#373D4D"), hex_rgb("#4F576B"), hex_rgb("#6D7891")],
    "gilded_gold": [hex_rgb("#7D4C1E"), hex_rgb("#B57926"), hex_rgb("#E0A838"), hex_rgb("#FFE18C")],
    "ruby_gem": [hex_rgb("#6E172E"), hex_rgb("#B0233C"), hex_rgb("#E03E52"), hex_rgb("#FF8A94")],
    "parchment": [hex_rgb("#9C856B"), hex_rgb("#C7B191"), hex_rgb("#E6D4B3"), hex_rgb("#F7ECD5")],
    "inner_velvet": [hex_rgb("#3B1626"), hex_rgb("#5C2035"), hex_rgb("#7D2E46"), hex_rgb("#9E425C")],
}


class ChestAtlas:
    def __init__(self, size: int = 256, pad: int = 2) -> None:
        self.size = size
        self.pad = pad
        self.albedo = np.full((size, size, 4), [78, 52, 42, 255], dtype=np.uint8)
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

    def _pad(self, x0: int, y0: int, x1: int, y1: int) -> None:
        p = self.pad
        self.albedo[y0 - p : y1 + p, x0 - p : x1 + p] = np.pad(self.albedo[y0:y1, x0:x1], ((p, p), (p, p), (0, 0)), mode="edge")

    def paint_face(self, rect: tuple[int, int, int, int], mat: str, face_name: str, style: str = "oak") -> None:
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        ramp = PALETTES[mat]
        a = np.zeros((h, w, 4), dtype=np.uint8)
        a[:, :, 3] = 255
        bi = 2 if face_name == "up" else (0 if face_name == "down" else 1)
        a[:, :, :3] = ramp[bi]

        if style == "plank" and h >= 6:
            # Horizontal oak planks separated by subtle darker wood seam (2px seam band, quiet plank interior)
            a[:, :, :3] = ramp[2]
            a[-2:, :, :3] = ramp[0]
            mid = h // 2
            a[mid : min(h, mid + 2), :, :3] = ramp[1]
            if w >= 10:
                # Warm wood grain cluster >= 2x4
                a[1:3, 2:6, :3] = ramp[3]
                if mid + 4 <= h:
                    a[mid + 2 : mid + 4, w - 6 : w - 2, :3] = ramp[3]
        elif style == "lockplate" and w >= 4 and h >= 6:
            # Golden sculpted lockplate with recessed dark keyhole slot (2x3 connected, zero orphans)
            a[:, :, :3] = ramp[2]
            a[:2, :, :3] = ramp[3]
            a[-2:, :, :3] = ramp[1]
            kx0 = max(1, w // 2 - 1)
            ky0 = max(2, h // 2 - 1)
            a[ky0 : min(h - 1, ky0 + 3), kx0 : min(w - 1, kx0 + 2), :3] = hex_rgb("#1C1A24")
        elif style == "coin_mound" and w >= 6 and h >= 6:
            # Warm sunlit treasure mound with broad connected gleaming coin clusters (>=2x2)
            a[:, :, :3] = ramp[2]
            a[:2, :, :3] = ramp[3]
            a[-2:, :, :3] = ramp[1]
            a[2:4, 2:5, :3] = ramp[3]
            if w >= 10 and h >= 8:
                a[4:6, 6:9, :3] = ramp[3]
        else:
            if h >= 5 and face_name in ("north", "south", "east", "west"):
                a[:2, :, :3] = ramp[min(3, bi + 1)]
                a[-2:, :, :3] = ramp[max(0, bi - 1)]

        self.albedo[y0:y1, x0:x1] = a
        self._pad(x0, y0, x1, y1)


class ChestBuilder:
    def __init__(self, ppu: float = 1.45) -> None:
        self.ppu = ppu
        self.atlas = ChestAtlas(size=256, pad=2)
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
            uw = max(2, int(round(max(1.35, du) * self.ppu)))
            vh = max(2, int(round(max(1.35, dv) * self.ppu)))
            rect = self.atlas.alloc(uw, vh)
            fm, fs = (face_styles or {}).get(fn, (mat, "oak"))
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


def build_gilded_dungeon_chest(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    cb = ChestBuilder(ppu=1.35)
    g_root = cb.add_group("root", [0, 0, 0])
    g_base = cb.add_group("chest_base", [0, 0, 0], parent="root")
    g_lid = cb.add_group("chest_lid", [0, 10.2, -6.5], parent="chest_base")
    g_clasp = cb.add_group("lock_clasp", [0, 10.6, 7.6], parent="chest_lid")
    g_ring_l = cb.add_group("ring_L", [10.4, 6.4, 0.0], parent="chest_base")
    g_ring_r = cb.add_group("ring_R", [-10.4, 6.4, 0.0], parent="chest_base")

    # --- 1. Grounded Feet + Real Hollow Oak Base (min_y == 0.0) ---
    for sx in (-1, 1):
        for sz in (-1, 1):
            fx0, fx1 = (6.6, 10.0) if sx > 0 else (-10.0, -6.6)
            fz0, fz1 = (4.0, 7.1) if sz > 0 else (-7.1, -4.0)
            cb.add_cube(f"foot_{sx}_{sz}", "chest_base", [fx0, 0.0, fz0], [fx1, 1.6, fz1], "dark_iron")

    # Real hollow interior cavity: bottom floor + 4 thick oak walls!
    cb.add_cube("base_floor", "chest_base", [-9.2, 1.2, -6.4], [9.2, 3.0, 6.4], "aged_oak")
    cb.add_cube("wall_front", "chest_base", [-9.2, 2.6, 4.6], [9.2, 10.2, 6.6], "aged_oak", face_styles={"south": ("aged_oak", "plank")})
    cb.add_cube("wall_back", "chest_base", [-9.2, 2.6, -6.6], [9.2, 10.2, -4.6], "aged_oak", face_styles={"north": ("aged_oak", "plank")})
    cb.add_cube("wall_left", "chest_base", [7.4, 2.6, -4.8], [9.2, 10.2, 4.8], "aged_oak", face_styles={"east": ("aged_oak", "plank")})
    cb.add_cube("wall_right", "chest_base", [-9.2, 2.6, -4.8], [-7.4, 10.2, 4.8], "aged_oak", face_styles={"west": ("aged_oak", "plank")})

    # Interior crimson velvet liner + treasure mound (gold coins, crimson ruby, rolled scroll)
    cb.add_cube("velvet_liner", "chest_base", [-7.5, 2.9, -4.7], [7.5, 3.6, 4.7], "inner_velvet")
    cb.add_cube("treasure_gold_mound", "chest_base", [-6.6, 3.4, -3.9], [6.6, 8.6, 3.9], "gilded_gold", face_styles={"up": ("gilded_gold", "coin_mound")})
    cb.add_cube("treasure_ruby_crown", "chest_base", [-1.6, 7.6, -1.2], [1.6, 10.0, 1.6], "ruby_gem", origin=[0, 8.6, 0], rot=[10.0, 32.0, 0])
    cb.add_cube("treasure_scroll", "chest_base", [2.4, 7.8, -2.6], [6.0, 9.4, 2.6], "parchment", origin=[4.2, 8.6, 0], rot=[0, -14.0, 8.0])

    # Heavy Dark-Iron Corner Brackets + Gilded Front/Rear Trim Straps
    for sx in (-1, 1):
        cx0, cx1 = (7.8, 9.8) if sx > 0 else (-9.8, -7.8)
        cb.add_cube(f"iron_pillar_F_{sx}", "chest_base", [cx0, 1.2, 5.2], [cx1, 10.3, 7.1], "dark_iron")
        cb.add_cube(f"iron_pillar_B_{sx}", "chest_base", [cx0, 1.2, -7.1], [cx1, 10.3, -5.2], "dark_iron")
        gx0, gx1 = (4.0, 5.4) if sx > 0 else (-5.4, -4.0)
        cb.add_cube(f"gold_strap_F_{sx}", "chest_base", [gx0, 1.4, 6.4], [gx1, 10.2, 7.25], "gilded_gold")
        cb.add_cube(f"gold_strap_B_{sx}", "chest_base", [gx0, 1.4, -7.25], [gx1, 10.2, -6.4], "gilded_gold")
    cb.add_cube("base_rim_gold", "chest_base", [-9.6, 9.2, -6.95], [9.6, 10.4, 6.95], "gilded_gold")

    # Twin Side Carry Rings (< 0.8 BB thin forged iron bars)
    for side, sgn, grp in (("L", 1.0, "ring_L"), ("R", -1.0, "ring_R")):
        rx0, rx1 = (9.1, 10.6) if sgn > 0 else (-10.6, -9.1)
        cb.add_cube(f"ring_mount_{side}", grp, [rx0, 5.8, -1.6], [rx1, 7.6, 1.6], "dark_iron")
        ox0, ox1 = (10.1, 10.85) if sgn > 0 else (-10.85, -10.1)
        cb.add_cube(f"ring_bar_{side}", grp, [ox0, 3.6, -2.2], [ox1, 6.4, 2.2], "gilded_gold")

    # --- 2. Domed Multi-Plank Hinged Lid (Exact Rear Hinge at Y=10.2, Z=-6.5) ---
    cb.add_cube("lid_lower_rim", "chest_lid", [-9.6, 10.2, -6.9], [9.6, 12.8, 6.9], "aged_oak", face_styles={"south": ("aged_oak", "plank"), "north": ("aged_oak", "plank")})
    cb.add_cube("lid_dome_mid", "chest_lid", [-9.4, 12.4, -5.8], [9.4, 15.2, 5.8], "aged_oak", face_styles={"south": ("aged_oak", "plank"), "up": ("aged_oak", "plank")})
    cb.add_cube("lid_dome_crown", "chest_lid", [-9.2, 14.8, -3.6], [9.2, 16.8, 3.6], "aged_oak", face_styles={"up": ("aged_oak", "plank")})
    # Lid gilded & iron arch straps
    for sx in (-1, 1):
        ix0, ix1 = (8.0, 9.95) if sx > 0 else (-9.95, -8.0)
        cb.add_cube(f"lid_iron_band_{sx}", "chest_lid", [ix0, 10.2, -7.1], [ix1, 15.6, 7.1], "dark_iron")
        gx0, gx1 = (3.9, 5.5) if sx > 0 else (-5.5, -3.9)
        cb.add_cube(f"lid_gold_arch_{sx}", "chest_lid", [gx0, 10.2, -7.2], [gx1, 17.15, 7.2], "gilded_gold")
    # Rear brass hinges straddling the hinge line
    cb.add_cube("hinge_L", "chest_lid", [3.6, 9.4, -7.45], [5.8, 11.4, -6.4], "dark_iron")
    cb.add_cube("hinge_R", "chest_lid", [-5.8, 9.4, -7.45], [-3.6, 11.4, -6.4], "dark_iron")

    # --- 3. Sculpted Central Lockplate & Articulated Keyhole Clasp ---
    cb.add_cube("lock_shield_back", "lock_clasp", [-2.4, 7.2, 6.8], [2.4, 12.2, 7.8], "dark_iron")
    cb.add_cube("lock_plate_gold", "lock_clasp", [-1.9, 7.6, 7.5], [1.9, 11.8, 8.3], "gilded_gold", face_styles={"south": ("gilded_gold", "lockplate")})
    cb.add_cube("lock_ruby_stud", "lock_clasp", [-0.75, 10.4, 8.1], [0.75, 11.6, 8.85], "ruby_gem")

    animations = [
        {
            "uuid": uid("anim.idle"), "name": "idle", "loop": "loop", "length": 2.4,
            "animators": {
                g_lid: {"name": "chest_lid", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.2, -2.5, 0, 0), kf_rot(2.4, 0, 0, 0)]},
                g_ring_l: {"name": "ring_L", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.2, 0, 0, -4.0), kf_rot(2.4, 0, 0, 0)]},
                g_ring_r: {"name": "ring_R", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.2, 0, 0, 4.0), kf_rot(2.4, 0, 0, 0)]},
            },
        },
        {
            "uuid": uid("anim.open"), "name": "open_reveal", "loop": "loop", "length": 3.0,
            "animators": {
                g_clasp: {"name": "lock_clasp", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.4, -26.0, 0, 0), kf_rot(2.4, -26.0, 0, 0), kf_rot(3.0, 0, 0, 0)]},
                g_lid: {"name": "chest_lid", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.8, -68.0, 0, 0), kf_rot(2.2, -68.0, 0, 0), kf_rot(3.0, 0, 0, 0)]},
            },
        },
    ]

    Image.fromarray(cb.atlas.albedo, mode="RGBA").save(tex_dir / "albedo.png", format="PNG", optimize=True)

    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": "gilded_dungeon_chest",
        "resolution": {"width": 256, "height": 256},
        "elements": cb.elements,
        "groups": [cb.groups[n] for n in cb.group_order],
        "outliner": cb.build_outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": animations,
    }
    bb_path = out_dir / "gilded_dungeon_chest.bbmodel"
    bb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[gilded_dungeon_chest] wrote {bb_path} (elements={len(cb.elements)}, groups={len(cb.group_order)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_gilded_dungeon_chest(args.out_dir)


if __name__ == "__main__":
    main()
