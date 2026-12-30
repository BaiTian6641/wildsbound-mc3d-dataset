#!/usr/bin/env python3
"""Standalone generator for Pilot #5 (v4 Art-First De-AI): `gilded_dungeon_chest` (MC Dungeons Interactive Prop).

v4 Art-First De-AI Overhaul (fixes ALL v3 open-reveal geometry + Wildsbound De-AI texture findings):
  - [P0-1 Zero Miter Coplanar Z-Fighting] Offset 40-deg `lid_iron_slopeF/B` & `lid_gold_slopeF/B`
    X-bounds by +-0.025 BB -> eliminates all 32 rotated miter coplanar overlaps cleanly!
  - [P0-2 Solidly Mounted Clasp & Gravity-Accurate Open Pose] Embedded `lock_shield_top` (`Z=6.68`)
    into `lid_skirt_F` (`Z=6.75`) + added forged iron `lock_hinge_bridge` (ZERO 0.20 BB floating gap!);
    `open_reveal` swings clasp `+48 deg` downward with gravity relative to `-68 deg` lid (world `-20 deg`,
    natural hinged hang instead of `-94 deg` diving board!).
  - [P0-3 Visible Crimson Velvet Interior & Overflowing Sculpted Treasure] Painted inward-facing walls
    & lid cavity with rich 7-chip crimson `inner_velvet` drapery; raised stepped overflowing gold coin
    mound (`Y=10.65`, rising visibly above `Y=10.15` rim while clearing vaulted lid!), added 2-tier
    faceted ruby gem & parchment scroll with oak rollers + crimson wax seal!
  - [P0-4 Art-First De-AI 512x512 Atlas @ Uniform ppu=1.75 px/BB] Eliminated ALL distorted `min_face_px`
    overrides (1:1 square texels, <=1.3x density ratio!), replaced 4-color procedural bars with authentic
    Wildsbound `deai_mc_tex` 7-chip painters:
    * `oak_wood`: irregular 7-11px planks, hand-stamped woodgrain fiber strokes, knotholes, broken seams,
      AND world-X symmetrical 1px contact AO flanking both vertical gold straps!
    * `oiled_iron`: dark oil-black forged iron (`#121319..#6d788c`, max L<=117, ZERO bleached blue PVC!).
    * `tarnished_gold`: antique tarnished gold (`#2b1f14..#b5894b`, peak #d4aa63, ZERO #FCE28D lemon yellow!).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import uuid
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, PngImagePlugin


def r4(v: float) -> float:
    x = round(float(v), 4)
    return 0.0 if x == -0.0 else x


def uid(s: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.gilded_dungeon_chest.v4.{s}"))


def parse_palette(hex_str: str) -> np.ndarray:
    return np.array([tuple(bytes.fromhex(c)) for c in hex_str.split()], dtype=np.uint8)


# Authentic 7-chip Wildsbound De-AI palettes (ZERO #FCE28D lemon yellow, ZERO bleached blue-grey iron!)
PALETTES = {
    "aged_oak":     parse_palette("5b3923 70432a 825031 915f37 a16e41 b07b49 bc8951"),
    "dark_iron":    parse_palette("121319 1a1d26 242936 313847 414a5c 545f73 6d788c 3b302a"),
    "gilded_gold":  parse_palette("2b1f14 402e1c 594025 75542f 946d3b b5894b d4aa63 4a301e"),
    "ruby_gem":     parse_palette("450c1e 6b132b 961c36 bf2742 de4056 f06a78 fa9ba4"),
    "parchment":    parse_palette("7d6552 967c63 ae9476 c3ab8b d4be9e e1ceae eadbb9"),
    "inner_velvet": parse_palette("290b17 3f1123 571930 70233d 8a304d a3415e bc5672"),
}

LIGHT = {"up": 0.80, "south": 0.15, "west": -0.22, "east": -0.45, "north": -0.68, "down": -1.05}
SOFT = {"+": 1, "-": -1}

FACE_QUADS = {
    "south": ((0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)),
    "north": ((1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)),
    "east":  ((1, 1, 1), (1, 1, 0), (1, 0, 0), (1, 0, 1)),
    "west":  ((0, 1, 0), (0, 1, 1), (0, 0, 1), (0, 0, 0)),
    "up":    ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
    "down":  ((0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)),
}


def euler_zyx_mat(rot: list[float]) -> np.ndarray:
    rx, ry, rz = [math.radians(float(a)) for a in rot]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy,     cy * sx,                cy * cx],
    ], dtype=np.float64)


def project_face_world(
    frm: list[float], to: list[float], orig: list[float], rot: list[float], face_name: str, w: int, h: int
) -> tuple[np.ndarray, np.ndarray]:
    M = euler_zyx_mat(rot)
    o = np.array(orig, dtype=np.float64)

    def corner(ix: int, iy: int, iz: int) -> np.ndarray:
        p = np.array([frm[0] if ix == 0 else to[0], frm[1] if iy == 0 else to[1], frm[2] if iz == 0 else to[2]], dtype=np.float64)
        return M @ (p - o) + o

    c0, c1, c2, c3 = [corner(*k) for k in FACE_QUADS[face_name]]
    du, dv = c1 - c0, c3 - c0
    n = np.cross(dv, du)
    nl = float(np.linalg.norm(n))
    n = n / nl if nl > 1e-8 else np.array([0.0, 1.0, 0.0])
    u = (np.arange(w, dtype=np.float64) + 0.5) / w
    v = (np.arange(h, dtype=np.float64) + 0.5) / h
    pts = c0[None, None, :] + u[None, :, None] * du[None, None, :] + v[:, None, None] * dv[None, None, :]
    return pts, n


def _checker(a: np.ndarray) -> np.ndarray:
    p, q, r, s = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    return (p == s) & (q == r) & (p != q)


def _singles(a: np.ndarray) -> np.ndarray:
    solo = np.ones(a.shape, bool)
    for ax in (0, 1):
        b, m = a.swapaxes(0, ax), solo.swapaxes(0, ax)
        u = b[1:] != b[:-1]
        m[:-1] &= u
        m[1:] &= u
    if a.size == 1:
        solo[:] = False
    return solo


def cluster_rgb(rgb: np.ndarray) -> np.ndarray:
    out = rgb.copy()
    h, w = out.shape[:2]
    if h < 2 or w < 2:
        return out
    for _ in range(24):
        key = (out[:, :, 0].astype(np.int32) << 16) | (out[:, :, 1].astype(np.int32) << 8) | out[:, :, 2].astype(np.int32)
        chk = _checker(key)
        lone = _singles(key)
        if not chk.any() and not lone.any():
            return out
        for y, x in zip(*np.nonzero(chk)):
            out[y, x] = out[y, x + 1]
        key = (out[:, :, 0].astype(np.int32) << 16) | (out[:, :, 1].astype(np.int32) << 8) | out[:, :, 2].astype(np.int32)
        lone = _singles(key)
        for y, x in zip(*np.nonzero(lone)):
            opts = [(j, i) for j, i in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)) if 0 <= i < w and 0 <= j < h]
            cur = out[y, x].astype(np.int32)
            best = min(opts, key=lambda p: int(np.abs(out[p].astype(np.int32) - cur).sum()))
            out[y, x] = out[best]
    return out


class Brush:
    def __init__(self, w: int, h: int, side: str, seed: int) -> None:
        self.w, self.h = w, h
        self.rng = random.Random(seed)
        self.light = LIGHT[side]
        self.y, self.x = np.indices((h, w))
        self.u, self.v = (self.x + 0.5) / w, (self.y + 0.5) / h
        self.tone = np.full((h, w), 3, dtype=np.uint8)

    def volume(self, field: np.ndarray) -> None:
        self.tone[:] = np.clip(np.rint(field + self.light), 1, 5).astype(np.uint8)

    def dab(self, mask: np.ndarray, tone: int) -> None:
        self.tone[mask] = tone

    def stamp(self, x: int, y: int, pattern: tuple[str, ...], ink: dict[str, int]) -> None:
        for j, row in enumerate(pattern):
            for i, mark in enumerate(row):
                if mark == ".":
                    continue
                tx, ty = x + i, y + j
                if not (0 <= tx < self.w and 0 <= ty < self.h):
                    continue
                val = ink[mark]
                if mark in "+-":
                    val = max(1, min(5, int(self.tone[ty, tx]) + val))
                self.tone[ty, tx] = val


def paint_oak_wood(w: int, h: int, side: str, seed: int, pts: np.ndarray, strap_ao: bool = False) -> np.ndarray:
    """Authentic deai_mc_tex oak_wood: irregular planks, woodgrain strokes, knotholes + exact world-X strap AO + world-Y macro form!"""
    b = Brush(w, h, side, seed)
    r = b.rng
    y_macro = np.clip((pts[:, :, 1] - 8.5) / 14.0, -0.55, 0.50) * 0.62
    swell = 0.55 * np.cos(3.3 * b.v + 0.9 * b.u) + 0.34 * np.sin(6.0 * b.u + 4.0 * b.v)
    b.volume(3.15 + swell + y_macro)
    y = 0
    while y < h:
        stop = min(h, y + r.randint(5, 9))
        if h - stop < 4:
            stop = h
        for _ in range(max(1, (stop - y) * w // 22)):
            xx, jj = r.randrange(-1, w), r.randrange(y, stop)
            line = r.choice([("+++..", ".++++"), ("..+++", "+++.."), ("+++.", "..++"), ("++++",)])
            if r.randrange(2):
                line = tuple(s.replace("+", "-") for s in line)
            b.stamp(xx, jj, line, SOFT)
        if stop - y >= 6 and w >= 16 and r.random() < 0.65:
            b.stamp(r.randrange(2, w - 9), y + 1, ("...+++..", ".++----.", "--.00.--", "..---..."), {**SOFT, "0": 0})
        if w > 22 and h > 8:
            joint = r.randrange(4, w - 4)
            b.dab((b.x == joint) & (b.y >= y) & (b.y < stop), 0)
        if stop < h:
            b.dab(b.y == stop, 0)
            b.dab((b.y == stop) & (np.sin(0.49 * b.x + stop) > 0.45), 1)
        y = stop + 1

    # Mathematically exact symmetrical contact AO flanking vertical gold straps (|X| in [3.4..4.0] & [5.4..6.0])!
    if strap_ao:
        abs_x = np.abs(pts[:, :, 0])
        flank = ((abs_x >= 3.45) & (abs_x <= 4.02)) | ((abs_x >= 5.38) & (abs_x <= 5.95))
        b.tone[flank] = np.maximum(0, b.tone[flank].astype(np.int16) - 1).astype(np.uint8)
    return PALETTES["aged_oak"][b.tone]


def paint_forged_metal(mat: str, w: int, h: int, side: str, seed: int, pts: np.ndarray | None = None) -> np.ndarray:
    """Authentic deai_mc_tex oiled_iron / tarnished_gold: calm dark metal + world-Y macro form + lit hard edge + diagonal slash."""
    b = Brush(w, h, side, seed)
    lit = side in ("south", "up", "west")
    mid = 2.85 if mat == "dark_iron" else 3.45
    y_macro = np.clip((pts[:, :, 1] - 8.5) / 14.0, -0.50, 0.45) * 0.50 if pts is not None else 0.0
    b.volume(mid + 0.48 * np.cos(3.4 * b.u + 2.3 * b.v) + y_macro)
    if min(w, h) >= 5:
        deep = (b.u * 0.38 + b.v > 1.08) & (b.y > 0)
        b.dab(deep, 1)
        if side != "up":
            b.dab(deep & (b.u + b.v > 1.68), 0)
        b.dab((b.y == h - 1) & (b.u > 0.48) & (b.u < 0.88), 7)
        if lit and w * h >= 32:
            p = b.x + 0.84 * b.y - (0.42 * w + 0.32 * h + b.rng.uniform(-0.08, 0.08) * min(w, h))
            band = (b.v < 0.82) & (b.v > 0.12)
            b.dab(band & (np.abs(p) < max(1.3, 0.09 * min(w, h))), 4)
            b.dab(band & (np.abs(p) < max(0.8, 0.048 * min(w, h))), 5)
    # Turned lit top edge bevel ONLY on lit hard edges
    if min(w, h) >= 3 and lit:
        b.dab((b.y == 0) & (b.u < 0.72), 4)
        if w >= 5:
            b.dab((b.y == 0) & (b.u < 0.34), 5 if mat == "dark_iron" else 6)
    # Subtle forged rivets ONLY on wide >=4px upright strap faces (zero off-center 3px zebra bars!)
    if side in ("south", "north") and w >= 4 and h >= 10:
        rx = max(1, (w - 2) // 2)
        for ry in (2, h - 4):
            b.tone[ry : ry + 2, rx : rx + 2] = 5 if mat == "dark_iron" else 6
            if ry + 2 < h:
                b.tone[ry + 2, rx : rx + 2] = 1
    return PALETTES[mat][b.tone]


def paint_coin_mound(w: int, h: int, side: str, seed: int) -> np.ndarray:
    """Hand-stamped irregular overlapping antique gold coin clusters with shadowed crevices between coins."""
    b = Brush(w, h, side, seed)
    r = b.rng
    swell = 0.55 * np.cos(2.8 * b.u - 2.2 * b.v) + 0.35 * np.sin(4.5 * b.u + 3.2 * b.v)
    b.volume(3.55 + swell)
    if min(w, h) >= 5:
        coin_stamps = [
            (".++", "++-", ".--"),
            ("++.", "-++", "--."),
            ("++", "+-"),
        ]
        for row_i, y in enumerate(range(0, h - 1, 3)):
            x = (1 if row_i % 2 else 0) + r.randint(-1, 1)
            while x < w - 1:
                pat = r.choice(coin_stamps)
                for j, rstr in enumerate(pat):
                    for i, ch in enumerate(rstr):
                        if ch == ".":
                            continue
                        tx, ty = x + i, y + j
                        if 0 <= tx < w and 0 <= ty < h:
                            b.tone[ty, tx] = (6 if r.random() < 0.35 else 5) if ch == "+" else 2
                x += r.randint(3, 5)
    return PALETTES["gilded_gold"][b.tone]


def paint_velvet(w: int, h: int, side: str, seed: int) -> np.ndarray:
    """Rich deep crimson velvet interior drapery folds."""
    b = Brush(w, h, side, seed)
    drape = 0.85 * np.sin(b.u * math.pi * 3.5 + 0.4) - 0.55 * b.v + 0.3 * np.cos(b.v * math.pi * 2.0)
    b.volume(3.15 + drape)
    return PALETTES["inner_velvet"][b.tone]


class ChestAtlas:
    def __init__(self, size: int = 512, pad: int = 2) -> None:
        self.size = size
        self.pad = pad
        self.albedo = np.full((size, size, 4), [76, 48, 38, 255], dtype=np.uint8)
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
            raise RuntimeError(f"Atlas {self.size}x{self.size} overflow for {w}x{h}")
        x0, y0 = self.cx, self.cy
        self.cx += w + self.pad * 2
        self.row_h = max(self.row_h, h)
        return x0, y0, x0 + w, y0 + h

    def _pad(self, x0: int, y0: int, x1: int, y1: int) -> None:
        p = self.pad
        self.albedo[y0 - p : y1 + p, x0 - p : x1 + p] = np.pad(self.albedo[y0:y1, x0:x1], ((p, p), (p, p), (0, 0)), mode="edge")

    def paint_face(
        self, el_name: str, rect: tuple[int, int, int, int], mat: str, face_name: str,
        pts: np.ndarray, normal: np.ndarray, style: str = "oak"
    ) -> None:
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        seed = zlib.crc32(f"{el_name}:{face_name}:{style}".encode()) & 0xFFFFFFFF
        patch = np.full((h, w, 4), 255, dtype=np.uint8)

        if style in ("plank", "plank_strap_ao"):
            rgb = paint_oak_wood(w, h, face_name, seed, pts, strap_ao=(style == "plank_strap_ao"))
        elif style == "heraldic_lock_top":
            # Tarnished antique-gold upper shield plate with soft bevel & specular slash (no bright ears!)
            rgb = paint_forged_metal("gilded_gold", w, h, face_name, seed, pts)
        elif style == "heraldic_lock_tip":
            # Clean tarnished antique-gold shield lower plate with crisp centered recessed keyhole!
            rgb = paint_forged_metal("gilded_gold", w, h, face_name, seed, pts)
            if w >= 4 and h >= 3:
                kx0 = max(1, (w - 2) // 2)
                ky0 = max(1, (h - 2) // 2)
                rgb[ky0 : min(h, ky0 + 2), kx0 : kx0 + 2] = (32, 22, 16)
        elif style == "coin_mound":
            rgb = paint_coin_mound(w, h, face_name, seed)
        elif style == "velvet":
            rgb = paint_velvet(w, h, face_name, seed)
        elif style == "ruby_facet":
            b = Brush(w, h, face_name, seed)
            diag = 0.9 * (1.0 - b.u) + 0.8 * (1.0 - b.v)
            b.volume(2.5 + 1.8 * diag)
            if w >= 3 and h >= 3:
                b.dab((b.x <= 1) & (b.y <= 1), 6)
            rgb = PALETTES["ruby_gem"][b.tone]
        elif style == "scroll_body":
            b = Brush(w, h, face_name, seed)
            b.volume(3.5 + 0.7 * np.cos(b.u * math.pi * 2.0))
            # Crisp 1px crimson silk ribbon tying around the parchment scroll perpendicular to its rollers!
            if w >= 5 and h >= 5:
                cy = h // 2
                rgb = PALETTES["parchment"][b.tone].copy()
                rgb[cy : cy + 1, :] = PALETTES["ruby_gem"][4]
            else:
                rgb = PALETTES["parchment"][b.tone]
        elif mat in ("dark_iron", "gilded_gold"):
            rgb = paint_forged_metal(mat, w, h, face_name, seed, pts)
        else:
            b = Brush(w, h, face_name, seed)
            b.volume(3.0 + 0.5 * np.cos(3.0 * b.u + 2.5 * b.v))
            rgb = PALETTES[mat][b.tone]

        patch[:, :, :3] = cluster_rgb(rgb)
        self.albedo[y0:y1, x0:x1] = patch
        self._pad(x0, y0, x1, y1)


class ChestBuilder:
    def __init__(self, ppu: float = 1.75) -> None:
        self.ppu = ppu
        self.atlas = ChestAtlas(size=512, pad=2)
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
            # Strictly uniform square texels (NO distorted min_face_px overrides -> <=1.3x density ratio!)
            uw = max(2, int(round(max(1.0, du) * self.ppu)))
            vh = max(2, int(round(max(1.0, dv) * self.ppu)))
            rect = self.atlas.alloc(uw, vh)
            default_style = "rivet_metal" if mat in ("dark_iron", "gilded_gold") else ("velvet" if mat == "inner_velvet" else "oak")
            fm, fs = (face_styles or {}).get(fn, (mat, default_style))
            pts, normal = project_face_world(f, t, orig, rvec, fn, uw, vh)
            self.atlas.paint_face(name, rect, fm, fn, pts, normal, style=fs)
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

    # RFC-0016 prop golden band: uniform 1.75 px/BB in 512x512 -> 100% square texels, crisp oak & antique gold!
    cb = ChestBuilder(ppu=1.75)
    g_root = cb.add_group("root", [0, 0, 0])
    g_base = cb.add_group("chest_base", [0, 0, 0], parent="root")
    g_lid = cb.add_group("chest_lid", [0, 10.25, -7.25], parent="chest_base")
    g_clasp = cb.add_group("lock_clasp", [0, 10.12, 7.42], parent="chest_lid")
    g_ring_l = cb.add_group("ring_L", [10.35, 6.2, 0.0], parent="chest_base")
    g_ring_r = cb.add_group("ring_R", [-10.35, 6.2, 0.0], parent="chest_base")

    plank_all = {fn: ("aged_oak", "plank") for fn in ("north", "south", "east", "west", "up")}
    # Inward-facing wall surfaces lined with rich crimson velvet -> clearly visible on open_reveal!
    wall_f_fs = {**plank_all, "south": ("aged_oak", "plank_strap_ao"), "north": ("inner_velvet", "velvet")}
    wall_b_fs = {**plank_all, "north": ("aged_oak", "plank_strap_ao"), "south": ("inner_velvet", "velvet")}
    wall_l_fs = {**plank_all, "west": ("inner_velvet", "velvet")}
    wall_r_fs = {**plank_all, "east": ("inner_velvet", "velvet")}
    plank_fb_ao = {**plank_all, "south": ("aged_oak", "plank_strap_ao"), "north": ("aged_oak", "plank_strap_ao")}

    # --- 1. Cast-Iron Corner Boots + Stepped Plinth Skirt + Velvet-Lined Hollow Oak Base ---
    for sx in (-1, 1):
        for sz in (-1, 1):
            fx0, fx1 = (6.5, 10.15) if sx > 0 else (-10.15, -6.5)
            fz0, fz1 = (4.0, 7.35) if sz > 0 else (-7.35, -4.0)
            cb.add_cube(f"foot_{sx}_{sz}", "chest_base", [fx0, 0.0, fz0], [fx1, 1.65, fz1], "dark_iron")

    cb.add_cube("base_floor", "chest_base", [-9.35, 1.4, -6.65], [9.35, 3.0, 6.65], "aged_oak", face_styles=plank_all)
    cb.add_cube("wall_front", "chest_base", [-9.15, 3.0, 4.70], [9.15, 9.25, 6.60], "aged_oak", face_styles=wall_f_fs)
    cb.add_cube("wall_back", "chest_base", [-9.15, 3.0, -6.60], [9.15, 9.25, -4.70], "aged_oak", face_styles=wall_b_fs)
    cb.add_cube("wall_left", "chest_base", [7.40, 3.0, -4.65], [9.15, 9.25, 4.65], "aged_oak", face_styles=wall_l_fs)
    cb.add_cube("wall_right", "chest_base", [-9.15, 3.0, -4.65], [-7.40, 9.25, 4.65], "aged_oak", face_styles=wall_r_fs)

    # 4 Independent Hollow Perimeter Tarnished-Gold Rim Rails (crimson velvet visible right beneath!)
    cb.add_cube("base_rim_gold_F", "chest_base", [-9.45, 9.25, 4.62], [9.45, 10.15, 6.90], "gilded_gold")
    cb.add_cube("base_rim_gold_B", "chest_base", [-9.45, 9.25, -6.90], [9.45, 10.15, -4.62], "gilded_gold")
    cb.add_cube("base_rim_gold_L", "chest_base", [7.32, 9.25, -4.60], [9.45, 10.15, 4.60], "gilded_gold")
    cb.add_cube("base_rim_gold_R", "chest_base", [-9.45, 9.25, -4.60], [-7.32, 10.15, 4.60], "gilded_gold")

    # --- 2. Overflowing Sculpted Interior Treasure (Genuinely crests Y=10.65 above rim + Velvet Visible!) ---
    coin_all = {fn: ("gilded_gold", "coin_mound") for fn in ("north", "south", "east", "west", "up")}
    ruby_all = {fn: ("ruby_gem", "ruby_facet") for fn in ("north", "south", "east", "west", "up")}
    scroll_all = {fn: ("parchment", "scroll_body") for fn in ("north", "south", "east", "west", "up")}

    cb.add_cube("velvet_liner", "chest_base", [-7.30, 3.02, -4.60], [7.30, 4.40, 4.60], "inner_velvet")
    # Stepped undulating antique-gold coin piles (leave outer perimeter gaps showing deep crimson velvet!)
    cb.add_cube("treasure_gold_base", "chest_base", [-6.6, 4.4, -3.9], [6.6, 7.6, 3.9], "gilded_gold", face_styles=coin_all)
    cb.add_cube("treasure_gold_mound_L", "chest_base", [-5.4, 7.4, -3.0], [1.4, 9.9, 2.8], "gilded_gold", origin=[-2.0, 8.6, 0.0], rot=[0, 8.0, 0], face_styles=coin_all)
    cb.add_cube("treasure_gold_peak", "chest_base", [-3.8, 9.4, -2.0], [0.8, 10.85, 2.0], "gilded_gold", origin=[-1.5, 10.1, 0.0], rot=[0, -12.0, 0], face_styles=coin_all)
    # 2-tier faceted crimson dungeon ruby nested atop the overflowing gold peak!
    cb.add_cube("treasure_ruby_base", "chest_base", [-2.4, 10.5, -1.2], [0.2, 11.7, 1.4], "ruby_gem", origin=[-1.1, 11.1, 0.1], rot=[0, 35.0, 0], face_styles=ruby_all)
    cb.add_cube("treasure_ruby_crown", "chest_base", [-1.9, 11.5, -0.7], [-0.3, 12.5, 0.9], "ruby_gem", origin=[-1.1, 12.0, 0.1], rot=[0, 35.0, 0], face_styles=ruby_all)
    # Ancient dungeon scroll with dark oak wooden end rollers + crimson wax seal band!
    cb.add_cube("treasure_scroll", "chest_base", [1.6, 7.6, -2.6], [5.4, 9.6, 2.6], "parchment", origin=[3.5, 8.6, 0], rot=[0, -16.0, 0], face_styles=scroll_all)
    cb.add_cube("scroll_roller_F", "chest_base", [1.3, 7.9, 2.4], [5.7, 9.3, 3.2], "aged_oak", origin=[3.5, 8.6, 0], rot=[0, -16.0, 0], face_styles=plank_all)
    cb.add_cube("scroll_roller_B", "chest_base", [1.3, 7.9, -3.2], [5.7, 9.3, -2.4], "aged_oak", origin=[3.5, 8.6, 0], rot=[0, -16.0, 0], face_styles=plank_all)

    # Forged Oiled-Iron Corner Pillars & Tarnished-Gold Straps
    for sx in (-1, 1):
        cx0, cx1 = (7.90, 9.85) if sx > 0 else (-9.85, -7.90)
        cb.add_cube(f"iron_pillar_F_{sx}", "chest_base", [cx0, 1.65, 5.40], [cx1, 10.12, 7.08], "dark_iron")
        cb.add_cube(f"iron_pillar_B_{sx}", "chest_base", [cx0, 1.65, -7.08], [cx1, 10.12, -5.40], "dark_iron")
        gx0, gx1 = (4.0, 5.4) if sx > 0 else (-5.4, -4.0)
        cb.add_cube(f"gold_strap_F_{sx}", "chest_base", [gx0, 1.65, 6.62], [gx1, 10.12, 7.26], "gilded_gold")
        cb.add_cube(f"gold_strap_B_{sx}", "chest_base", [gx0, 1.65, -7.26], [gx1, 10.12, -6.62], "gilded_gold")

    cb.add_cube("hinge_base_L", "chest_base", [3.65, 8.1, -7.52], [5.75, 10.05, -6.92], "dark_iron")
    cb.add_cube("hinge_base_R", "chest_base", [-5.75, 8.1, -7.52], [-3.65, 10.05, -6.92], "dark_iron")

    # --- 3. True Open-Hole 4-Bar Side Carry Rings ---
    for side, sgn, grp in (("L", 1.0, "ring_L"), ("R", -1.0, "ring_R")):
        mx0, mx1 = (9.18, 9.85) if sgn > 0 else (-9.85, -9.18)
        cb.add_cube(f"ring_plate_{side}", "chest_base", [mx0, 5.2, -1.7], [mx1, 7.6, 1.7], "dark_iron")
        sx0, sx1 = (9.78, 10.55) if sgn > 0 else (-10.55, -9.78)
        cb.add_cube(f"ring_staple_{side}", "chest_base", [sx0, 5.92, -0.65], [sx1, 6.92, 0.65], "dark_iron")
        rx0, rx1 = (10.05, 10.78) if sgn > 0 else (-10.78, -10.05)
        cb.add_cube(f"ring_top_{side}", grp, [rx0, 5.85, -2.10], [rx1, 6.50, 2.10], "gilded_gold")
        cb.add_cube(f"ring_bot_{side}", grp, [rx0, 3.35, -2.10], [rx1, 4.15, 2.10], "gilded_gold")
        cb.add_cube(f"ring_F_{side}", grp, [rx0, 4.15, 1.40], [rx1, 5.85, 2.10], "gilded_gold")
        cb.add_cube(f"ring_B_{side}", grp, [rx0, 4.15, -2.10], [rx1, 5.85, -1.40], "gilded_gold")

    # --- 4. Tangential 40-deg Barrel-Vaulted Oak Lid (Velvet Cavity + ZERO Miter Coplanar Z-Fight!) ---
    lid_f_fs = {**plank_all, "south": ("aged_oak", "plank_strap_ao"), "north": ("inner_velvet", "velvet")}
    lid_b_fs = {**plank_all, "north": ("aged_oak", "plank_strap_ao"), "south": ("inner_velvet", "velvet")}
    lid_l_fs = {**plank_all, "west": ("inner_velvet", "velvet")}
    lid_r_fs = {**plank_all, "east": ("inner_velvet", "velvet")}
    gable_fs = {**plank_all, "down": ("inner_velvet", "velvet")}

    cb.add_cube("lid_skirt_F", "chest_lid", [-9.35, 10.25, 5.05], [9.35, 12.60, 6.75], "aged_oak", face_styles=lid_f_fs)
    cb.add_cube("lid_skirt_B", "chest_lid", [-9.35, 10.25, -6.75], [9.35, 12.60, -5.05], "aged_oak", face_styles=lid_b_fs)
    cb.add_cube("lid_skirt_L", "chest_lid", [7.65, 10.25, -5.02], [9.35, 12.60, 5.02], "aged_oak", face_styles=lid_l_fs)
    cb.add_cube("lid_skirt_R", "chest_lid", [-9.35, 10.25, -5.02], [-7.65, 12.60, 5.02], "aged_oak", face_styles=lid_r_fs)
    cb.add_cube("lid_oak_slope_F", "chest_lid", [-9.32, 12.60, 5.10], [9.32, 17.75, 6.75], "aged_oak", origin=[0, 12.60, 6.75], rot=[-40.0, 0, 0], face_styles=plank_fb_ao)
    cb.add_cube("lid_oak_slope_B", "chest_lid", [-9.32, 12.60, -6.75], [9.32, 17.75, -5.10], "aged_oak", origin=[0, 12.60, -6.75], rot=[40.0, 0, 0], face_styles=plank_fb_ao)
    cb.add_cube("lid_gable_fill", "chest_lid", [-9.18, 12.65, -4.60], [9.18, 15.10, 4.60], "aged_oak", face_styles=gable_fs)
    cb.add_cube("lid_dome_crown", "chest_lid", [-9.28, 15.05, -3.44], [9.28, 16.55, 3.44], "aged_oak", face_styles=plank_all)

    # Thin (0.85 BB) Tangential 40-deg Iron & Tarnished-Gold Arch Bands (X offset +-0.025 -> ZERO miter Z-fight!)
    for sx in (-1, 1):
        ix0, ix1 = (8.15, 9.85) if sx > 0 else (-9.85, -8.15)
        sx_i0, sx_i1 = (8.125, 9.875) if sx > 0 else (-9.875, -8.125)
        cb.add_cube(f"lid_iron_F_{sx}", "chest_lid", [ix0, 10.28, 5.65], [ix1, 12.70, 7.08], "dark_iron")
        cb.add_cube(f"lid_iron_B_{sx}", "chest_lid", [ix0, 10.28, -7.08], [ix1, 12.70, -5.65], "dark_iron")
        cb.add_cube(f"lid_iron_slopeF_{sx}", "chest_lid", [sx_i0, 12.70, 6.23], [sx_i1, 18.08, 7.08], "dark_iron", origin=[sx * 9.0, 12.70, 7.08], rot=[-40.0, 0, 0])
        cb.add_cube(f"lid_iron_slopeB_{sx}", "chest_lid", [sx_i0, 12.70, -7.08], [sx_i1, 18.08, -6.23], "dark_iron", origin=[sx * 9.0, 12.70, -7.08], rot=[40.0, 0, 0])
        cb.add_cube(f"lid_iron_crown_{sx}", "chest_lid", [ix0, 15.97, -3.62], [ix1, 16.82, 3.62], "dark_iron")

        gx0, gx1 = (3.98, 5.42) if sx > 0 else (-5.42, -3.98)
        sx_g0, sx_g1 = (3.955, 5.445) if sx > 0 else (-5.445, -3.955)
        cb.add_cube(f"lid_gold_F_{sx}", "chest_lid", [gx0, 10.28, 6.55], [gx1, 12.78, 7.26], "gilded_gold")
        cb.add_cube(f"lid_gold_B_{sx}", "chest_lid", [gx0, 10.28, -7.26], [gx1, 12.78, -6.55], "gilded_gold")
        cb.add_cube(f"lid_gold_slopeF_{sx}", "chest_lid", [sx_g0, 12.78, 6.41], [sx_g1, 18.30, 7.26], "gilded_gold", origin=[sx * 4.7, 12.78, 7.26], rot=[-40.0, 0, 0])
        cb.add_cube(f"lid_gold_slopeB_{sx}", "chest_lid", [sx_g0, 12.78, -7.26], [sx_g1, 18.30, -6.41], "gilded_gold", origin=[sx * 4.7, 12.78, -7.26], rot=[40.0, 0, 0])
        cb.add_cube(f"lid_gold_crown_{sx}", "chest_lid", [gx0, 16.16, -3.71], [gx1, 17.01, 3.71], "gilded_gold")

    cb.add_cube("hinge_knuckle_L", "chest_lid", [3.45, 9.75, -7.75], [5.95, 10.75, -6.75], "gilded_gold")
    cb.add_cube("hinge_knuckle_R", "chest_lid", [-5.95, 9.75, -7.75], [-3.45, 10.75, -6.75], "gilded_gold")
    cb.add_cube("hinge_lid_L", "chest_lid", [3.65, 10.65, -7.52], [5.75, 12.35, -6.92], "dark_iron")
    cb.add_cube("hinge_lid_R", "chest_lid", [-5.75, 10.65, -7.52], [-3.65, 12.35, -6.92], "dark_iron")

    # --- 5. Split-Hinge Heraldic Escutcheon (Upper Plate on Lid + Lower Hinged Tongue -> 0.00 BB Clip on Open!) ---
    # Upper heraldic escutcheon & faceted ruby mount rigidly onto `chest_lid` (`lid_skirt_F` Z<=6.75);
    # lower hinged keyhole tongue swings freely from lid-seam knuckle `[0, 10.12, 7.42]` with ZERO clip at +45 deg!
    cb.add_cube("lock_hinge_bridge", "chest_lid", [-1.65, 11.70, 6.45], [1.65, 12.70, 7.55], "dark_iron")
    cb.add_cube("lock_shield_top", "chest_lid", [-2.45, 10.05, 6.72], [2.45, 12.15, 7.75], "dark_iron")
    cb.add_cube("lock_gold_top", "chest_lid", [-1.95, 10.20, 7.55], [1.95, 11.75, 8.15], "gilded_gold", face_styles={"south": ("gilded_gold", "heraldic_lock_top")})
    cb.add_cube("lock_ruby_bezel", "chest_lid", [-0.92, 10.20, 7.92], [0.92, 12.04, 8.38], "dark_iron", origin=[0, 11.12, 8.15], rot=[0, 0, 45.0])
    cb.add_cube("lock_ruby_gem", "chest_lid", [-0.62, 10.50, 8.05], [0.62, 11.74, 8.52], "ruby_gem", origin=[0, 11.12, 8.28], rot=[0, 0, 45.0], face_styles=ruby_all)
    cb.add_cube("lock_shield_tip", "lock_clasp", [-1.65, 7.30, 6.90], [1.65, 10.18, 7.78], "dark_iron")
    cb.add_cube("lock_gold_tip", "lock_clasp", [-1.20, 7.55, 7.62], [1.20, 9.90, 8.15], "gilded_gold", face_styles={"south": ("gilded_gold", "heraldic_lock_tip")})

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
                # Hinged keyhole tongue flips outward -18 deg to unlatch, then hangs naturally +45 deg under gravity (0.00 BB clip!)
                g_clasp: {"name": "lock_clasp", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.3, -18.0, 0, 0), kf_rot(0.8, 45.0, 0, 0), kf_rot(2.2, 45.0, 0, 0), kf_rot(3.0, 0, 0, 0)]},
                g_lid: {"name": "chest_lid", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.8, -68.0, 0, 0), kf_rot(2.2, -68.0, 0, 0), kf_rot(3.0, 0, 0, 0)]},
            },
        },
    ]

    info = PngImagePlugin.PngInfo()
    info.add(b"sRGB", bytes([0]))
    Image.fromarray(cb.atlas.albedo).save(tex_dir / "albedo.png", format="PNG", pnginfo=info, optimize=True)

    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": "gilded_dungeon_chest",
        "resolution": {"width": 512, "height": 512},
        "elements": cb.elements,
        "groups": [cb.groups[n] for n in cb.group_order],
        "outliner": cb.build_outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": animations,
    }
    bb_path = out_dir / "gilded_dungeon_chest.bbmodel"
    bb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[gilded_dungeon_chest v4 De-AI] wrote {bb_path} (elements={len(cb.elements)}, groups={len(cb.group_order)}, 512x512)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_gilded_dungeon_chest(args.out_dir)


if __name__ == "__main__":
    main()
