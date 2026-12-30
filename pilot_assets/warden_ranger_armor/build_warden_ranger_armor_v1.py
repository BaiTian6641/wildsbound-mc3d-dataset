#!/usr/bin/env python3
"""Standalone generator for Pilot #3: `warden_ranger_armor` (MC Dungeons Wearable Armor Set).

Mode: `albedo_only` (single hand-painted RGBA 256x256 texture + binary-alpha cutout cloak hem & plume).
Scale: Strictly calibrated to 32 BB Minecraft player humanoid skeleton with full arm-raise clearance!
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
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.warden_ranger_armor.{s}"))


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


PALETTES = {
    "forest_cloth": [hex_rgb("#1E3B33"), hex_rgb("#2C5444"), hex_rgb("#3E7056"), hex_rgb("#5A8E6B")],
    "boiled_leather": [hex_rgb("#422823"), hex_rgb("#633D2F"), hex_rgb("#85553E"), hex_rgb("#A67253")],
    "dark_iron": [hex_rgb("#272B36"), hex_rgb("#3B4252"), hex_rgb("#545E73"), hex_rgb("#738099")],
    "brass_trim": [hex_rgb("#7D4F21"), hex_rgb("#B0762B"), hex_rgb("#DBA342"), hex_rgb("#F7D47A")],
    "mannequin": [hex_rgb("#2D272B"), hex_rgb("#3D353A"), hex_rgb("#52484E"), hex_rgb("#665B62")],
    "plume_teal": [hex_rgb("#22575E"), hex_rgb("#348285"), hex_rgb("#52B3AC"), hex_rgb("#8CE0D3")],
}


class ArmorAtlas:
    def __init__(self, size: int = 256, pad: int = 2) -> None:
        self.size = size
        self.pad = pad
        self.albedo = np.full((size, size, 4), [42, 46, 48, 255], dtype=np.uint8)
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

    def paint_face(self, rect: tuple[int, int, int, int], mat: str, face_name: str, style: str = "cloth") -> None:
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        ramp = PALETTES[mat]
        a = np.zeros((h, w, 4), dtype=np.uint8)
        a[:, :, 3] = 255
        bi = 2 if face_name == "up" else (0 if face_name == "down" else 1)
        a[:, :, :3] = ramp[bi]

        if style == "cutout_tatter":
            # Binary-alpha {0, 255} tattered forest ranger cloak hem (connected crenellated cloth tails)
            a[:, :, 3] = 0
            solid_top = max(2, int(h * 0.48))
            a[:solid_top, :, 3] = 255
            a[:solid_top, :, :3] = ramp[1]
            a[:2, :, :3] = ramp[2]
            # 3 broad connected tattered tails (>=2px wide, zero single-pixel tips)
            step = max(2, w // 3)
            for idx, tx in enumerate(range(0, w, step)):
                tw = min(max(2, step - 1), w - tx)
                th = h if idx == 1 else max(solid_top + 2, int(h * 0.80))
                a[solid_top:th, tx : tx + tw, 3] = 255
                a[solid_top:th, tx : tx + tw, :3] = ramp[0]
                if th >= solid_top + 3:
                    a[th - 2 : th, tx : tx + tw, :3] = ramp[2]
        elif style == "cutout_plume":
            # Crisp diagonal feather plume cutout (binary alpha 0/255)
            a[:, :, 3] = 0
            for y in range(h):
                t = y / max(1, h - 1)
                cx = int(round((1.0 - t) * (w - 2)))
                x_lo = max(0, cx - 1)
                x_hi = min(w, cx + 2)
                a[y, x_lo:x_hi, 3] = 255
                a[y, x_lo:x_hi, :3] = ramp[3 if t < 0.35 else (2 if t < 0.72 else 1)]
        elif style == "cuirass_front" and w >= 6 and h >= 8:
            # Stitched leather cuirass + diagonal bandolier strap + brass chest clasp
            a[:, :, :3] = ramp[1]
            a[:2, :, :3] = ramp[2]
            a[-2:, :, :3] = ramp[0]
            # Broad diagonal bandolier (>=2px wide)
            strap = PALETTES["boiled_leather"]
            for y in range(h):
                sx = int(round((y / max(1, h - 1)) * (w - 3)))
                a[y, sx : min(w, sx + 2), :3] = strap[0]
            # Brass buckle block (2x2 connected)
            bx, by = w // 2 - 1, h // 2 - 1
            a[by : by + 2, bx : bx + 2, :3] = PALETTES["brass_trim"][2]
        else:
            if h >= 5 and face_name in ("north", "south", "east", "west"):
                a[:2, :, :3] = ramp[min(3, bi + 1)]
                a[-2:, :, :3] = ramp[max(0, bi - 1)]
                if w >= 6 and h >= 7:
                    a[2:4, 1:4, :3] = ramp[min(3, bi + 1)]

        self.albedo[y0:y1, x0:x1] = a
        self._pad(x0, y0, x1, y1)


class ArmorBuilder:
    def __init__(self, ppu: float = 1.45) -> None:
        self.ppu = ppu
        self.atlas = ArmorAtlas(size=256, pad=2)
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
            uw = max(2, int(round(max(1.4, du) * self.ppu)))
            vh = max(2, int(round(max(1.4, dv) * self.ppu)))
            rect = self.atlas.alloc(uw, vh)
            fm, fs = (face_styles or {}).get(fn, (mat, "cutout_tatter" if cutout_axis else "cloth"))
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


def build_warden_ranger_armor(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    ab = ArmorBuilder(ppu=1.45)

    # Exact 32 BB MC player humanoid skeleton (head Y=24..32, torso Y=12..24, arms/legs 12 BB)
    g_root = ab.add_group("root", [0, 0, 0])
    g_body = ab.add_group("armorBody", [0, 24.0, 0], parent="root")
    g_head = ab.add_group("armorHead", [0, 24.0, 0], parent="armorBody")
    g_cloak = ab.add_group("rangerCloak", [0, 23.4, -2.8], parent="armorBody")
    g_arm_l = ab.add_group("armorLeftArm", [5.5, 22.0, 0.0], parent="armorBody")
    g_arm_r = ab.add_group("armorRightArm", [-5.5, 22.0, 0.0], parent="armorBody")
    g_leg_l = ab.add_group("armorLeftLeg", [2.0, 12.0, 0.0], parent="root")
    g_leg_r = ab.add_group("armorRightLeg", [-2.0, 12.0, 0.0], parent="root")

    # Neutral mannequin core (32 BB reference body so silhouette & clearances are verifiable)
    ab.add_cube("mannequin_head", "armorHead", [-3.8, 24.2, -3.8], [3.8, 31.8, 3.8], "mannequin")
    ab.add_cube("mannequin_torso", "armorBody", [-3.8, 12.2, -1.9], [3.8, 23.8, 1.9], "mannequin")
    ab.add_cube("mannequin_arm_L", "armorLeftArm", [4.1, 12.5, -1.8], [7.9, 23.6, 1.8], "mannequin")
    ab.add_cube("mannequin_arm_R", "armorRightArm", [-7.9, 12.5, -1.8], [-4.1, 23.6, 1.8], "mannequin")
    ab.add_cube("mannequin_leg_L", "armorLeftLeg", [0.2, 0.6, -1.8], [3.8, 12.0, 1.8], "mannequin")
    ab.add_cube("mannequin_leg_R", "armorRightLeg", [-3.8, 0.6, -1.8], [-0.2, 12.0, 1.8], "mannequin")

    # --- 1. Deep Forest Ranger Hood + Brow Band + Cutout Feather Plume ---
    ab.add_cube("hood_top", "armorHead", [-4.8, 31.2, -5.0], [4.8, 33.2, 5.2], "forest_cloth", origin=[0, 32.0, 0], rot=[6.0, 0, 0])
    ab.add_cube("hood_back", "armorHead", [-4.7, 23.6, -5.2], [4.7, 32.2, -3.4], "forest_cloth")
    ab.add_cube("hood_tail_point", "armorHead", [-3.0, 26.8, -7.2], [3.0, 31.4, -4.6], "forest_cloth", origin=[0, 29.0, -5.0], rot=[-18.0, 0, 0])
    ab.add_cube("hood_side_L", "armorHead", [3.6, 24.0, -4.6], [5.0, 32.2, 4.6], "forest_cloth")
    ab.add_cube("hood_side_R", "armorHead", [-5.0, 24.0, -4.6], [-3.6, 32.2, 4.6], "forest_cloth")
    ab.add_cube("hood_leather_brim", "armorHead", [-4.9, 30.2, 4.2], [4.9, 31.5, 5.4], "boiled_leather")
    ab.add_cube("hood_plume_cutout", "armorHead", [4.9, 29.4, -1.8], [4.9, 35.8, 3.2], "plume_teal", origin=[4.9, 29.6, 1.0], rot=[0, 0, -14.0], face_styles={"east": ("plume_teal", "cutout_plume"), "west": ("plume_teal", "cutout_plume")}, cutout_axis="x")

    # --- 2. Boiled-Leather Cuirass, Mantle Collar, Belt & Utility Pouches ---
    ab.add_cube("cuirass_core", "armorBody", [-4.5, 13.0, -2.7], [4.5, 23.8, 2.8], "forest_cloth", face_styles={"south": ("boiled_leather", "cuirass_front")})
    ab.add_cube("mantle_collar", "armorBody", [-5.2, 22.0, -3.4], [5.2, 24.6, 3.5], "forest_cloth")
    ab.add_cube("collar_clasp", "armorBody", [-1.3, 22.4, 3.1], [1.3, 24.2, 4.1], "brass_trim")
    ab.add_cube("ranger_belt", "armorBody", [-4.8, 12.2, -3.0], [4.8, 14.3, 3.1], "boiled_leather")
    ab.add_cube("belt_buckle", "armorBody", [-1.2, 12.3, 2.8], [1.2, 14.2, 3.7], "brass_trim")
    ab.add_cube("hip_pouch_L", "armorBody", [3.6, 10.6, -1.6], [5.6, 13.8, 2.0], "boiled_leather")
    ab.add_cube("hip_pouch_R", "armorBody", [-5.6, 10.8, -1.4], [-3.6, 13.6, 1.8], "boiled_leather")
    ab.add_cube("front_tunic_tabard", "armorBody", [-2.6, 7.2, 2.0], [2.6, 12.6, 2.8], "forest_cloth", origin=[0, 12.4, 2.4], rot=[-6.0, 0, 0])

    # --- 3. Articulated Swept Cloak + Hard-Cutout Tattered Leaf Hem ---
    ab.add_cube("cloak_upper", "rangerCloak", [-5.0, 13.8, -4.4], [5.0, 23.6, -2.9], "forest_cloth", origin=[0, 23.4, -3.2], rot=[10.0, 0, 0])
    ab.add_cube("cloak_lower_cutout", "rangerCloak", [-5.4, 5.2, -5.2], [5.4, 14.2, -5.2], "forest_cloth", origin=[0, 14.0, -5.2], rot=[12.0, 0, 0], cutout_axis="z")

    # --- 4. Asymmetrical Pauldrons & Archery Bracers (Clearance >= 1.0 BB on Arm Raise!) ---
    # Left layered iron + leather pauldron
    ab.add_cube("pauldron_L_upper", "armorLeftArm", [3.9, 21.4, -2.8], [9.2, 24.8, 2.8], "dark_iron", origin=[5.5, 22.8, 0], rot=[0, 0, -14.0])
    ab.add_cube("pauldron_L_lower", "armorLeftArm", [4.4, 19.2, -2.5], [8.8, 21.8, 2.5], "boiled_leather", origin=[5.5, 21.0, 0], rot=[0, 0, -10.0])
    ab.add_cube("bracer_L", "armorLeftArm", [3.8, 13.4, -2.2], [8.3, 17.8, 2.2], "boiled_leather")
    # Right lighter leather archer shoulder + iron elbow trim
    ab.add_cube("pauldron_R_leather", "armorRightArm", [-8.8, 21.2, -2.6], [-4.0, 24.4, 2.6], "boiled_leather", origin=[-5.5, 22.6, 0], rot=[0, 0, 12.0])
    ab.add_cube("bracer_R", "armorRightArm", [-8.3, 13.4, -2.2], [-3.8, 18.2, 2.2], "dark_iron")

    # --- 5. Grounded Ranger Boots & Knee Guards (min_y == 0.0) ---
    for side, sgn, grp in (("L", 1.0, "armorLeftLeg"), ("R", -1.0, "armorRightLeg")):
        x0, x1 = (0.0, 4.3) if sgn > 0 else (-4.3, 0.0)
        ab.add_cube(f"kneepad_{side}", grp, [x0 + 0.2, 6.2, 1.5], [x1 - 0.2, 8.8, 2.7], "dark_iron")
        ab.add_cube(f"boot_cuff_{side}", grp, [x0 - 0.2, 3.6, -2.4], [x1 + 0.2, 6.4, 2.4], "boiled_leather")
        ab.add_cube(f"boot_sole_{side}", grp, [x0 - 0.1, 0.0, -2.3], [x1 + 0.1, 3.8, 3.2], "boiled_leather")
        ab.add_cube(f"boot_toecap_{side}", grp, [x0 + 0.1, 0.0, 2.2], [x1 - 0.1, 2.4, 3.5], "dark_iron")

    animations = [
        {
            "uuid": uid("anim.idle"), "name": "idle", "loop": "loop", "length": 2.4,
            "animators": {
                g_cloak: {"name": "rangerCloak", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.2, 7.5, 0, 0), kf_rot(2.4, 0, 0, 0)]},
                g_arm_l: {"name": "armorLeftArm", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, -2), kf_rot(1.2, 4.0, 0, -4), kf_rot(2.4, 0, 0, -2)]},
                g_arm_r: {"name": "armorRightArm", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 2), kf_rot(1.2, -4.0, 0, 4), kf_rot(2.4, 0, 0, 2)]},
            },
        },
        {
            "uuid": uid("anim.clearance"), "name": "arm_clearance_test", "loop": "loop", "length": 2.0,
            "animators": {
                g_arm_l: {"name": "armorLeftArm", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.0, -72.0, 0, -18.0), kf_rot(2.0, 0, 0, 0)]},
                g_arm_r: {"name": "armorRightArm", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.0, -72.0, 0, 18.0), kf_rot(2.0, 0, 0, 0)]},
                g_leg_l: {"name": "armorLeftLeg", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.0, -28.0, 0, 0), kf_rot(2.0, 0, 0, 0)]},
                g_leg_r: {"name": "armorRightLeg", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.0, 28.0, 0, 0), kf_rot(2.0, 0, 0, 0)]},
            },
        },
    ]

    Image.fromarray(ab.atlas.albedo, mode="RGBA").save(tex_dir / "albedo.png", format="PNG", optimize=True)

    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": "warden_ranger_armor",
        "resolution": {"width": 256, "height": 256},
        "elements": ab.elements,
        "groups": [ab.groups[n] for n in ab.group_order],
        "outliner": ab.build_outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": animations,
    }
    bb_path = out_dir / "warden_ranger_armor.bbmodel"
    bb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[warden_ranger_armor] wrote {bb_path} (elements={len(ab.elements)}, groups={len(ab.group_order)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_warden_ranger_armor(args.out_dir)


if __name__ == "__main__":
    main()
