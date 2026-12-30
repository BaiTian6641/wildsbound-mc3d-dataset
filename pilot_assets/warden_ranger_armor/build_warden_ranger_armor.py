#!/usr/bin/env python3
"""Standalone generator for Pilot #3 v5: `warden_ranger_armor` (MC Dungeons 32 BB wearable ranger armor).

v5 hero re-sculpt + hand-authored pixel art (`albedo_only`, one 512x512 RGBA atlas):

  W1/W2 sculpt
    * Pointed woodland cowl: inset crown + four sunk `slope()` facets + four compound corner bevels,
      raised crown ridge, 3-segment sweeping liripipe tail, leather brow lip, angled cheek flaps,
      ranger face scarf, neck wrap, notched teal plume socketed in a tarnished-gold clasp.
    * Contoured boiled-leather cuirass (inset core + front panel + two vertical facets), diagonal
      bandolier with sculpted gold buckle, draped scarf collar with tail, bezel brooch + faceted gem.
    * Sculpted hollow belt buckle (4 bars + recessed prong), angled flapped pouches, layered tabard
      with notched cutout hem.
    * Multi-tier cloak: capelet + cloak slab + tattered cutout hem sharing ONE canvas (flush X=+-4.60,
      identical rotation/pivot, U-aligned rows across the seam).
    * Asymmetric shoulders: 3-plate oiled-iron + gold crest (left), layered stitched leather + strap
      (right); rolled sleeves, iron bracer with flared cuff, laced leather bracer.
    * Legs keep 0.40 BB centre daylight; flared cuffed boots, angled kneepads + ridge, toecaps, heels.
  T2 paint
    * Every hero face is a hand-authored native-resolution index chart (`CHARTS`); every other face is
      quiet pure-linear model-space directional shading. No trigonometric wave fields, no RNG stamps.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, PngImagePlugin

PPU = 1.90
ASSET = "warden_ranger_armor"


def r4(v: float) -> float:
    x = round(float(v), 4)
    return 0.0 if x == -0.0 else x


def uid(s: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.warden_ranger_armor.v5.{s}"))


def parse_palette(hex_str: str) -> np.ndarray:
    return np.array([tuple(bytes.fromhex(c)) for c in hex_str.split()], dtype=np.uint8)


# 7-chip hue-shifted ramps: shadows lean cool/violet, lights lean warm (JAPPA / Saint11 ramps).
PALETTES = {
    "forest_cloth":   parse_palette("14262b 1d3634 284a42 365f4c 48755a 5c8962 769e6f"),
    "boiled_leather": parse_palette("4a2a2f 633631 7a4537 8c5641 9f6a4b b07b55 c29068"),
    "dark_iron":      parse_palette("121319 1b1e27 252a37 323948 434c5e 56617a 6d788c"),
    "brass_trim":     parse_palette("2b1f14 402e1c 594025 75542f 946d3b b5894b d4aa63"),
    "mannequin":      parse_palette("141118 1c1721 26202b 322a38 403647 4f4357 5f5268"),
    "plume_teal":     parse_palette("12333b 1b4d54 276b70 398b8c 50aba5 6ec9bd 92dfd0"),
    "linen":          parse_palette("6b5a45 8a7656 a8936c c2ad84 d6c49c"),
}

# Chart inks. Digits / + / - address the face's own ramp; letters address any ramp.
INK: dict[str, tuple[str, int]] = {}
for _i, _c in enumerate("abcdefg"):
    INK[_c] = ("brass_trim", _i)
for _i, _c in enumerate("hijklmn"):
    INK[_c] = ("dark_iron", _i)
for _i, _c in enumerate("opqrstu"):
    INK[_c] = ("boiled_leather", _i)
for _i, _c in enumerate("vwxyz"):
    INK[_c] = ("linen", _i)
for _i, _c in enumerate("ABCDEFG"):
    INK[_c] = ("forest_cloth", _i)
for _i, _c in enumerate("HIJKLMN"):
    INK[_c] = ("mannequin", _i)
for _i, _c in enumerate("PQRSTUV"):
    INK[_c] = ("plume_teal", _i)

# Quiet model-space key light: upper / front / player-left (the 3/4 hero side). (mid, gain, lo, hi) per ramp.
LDIR = np.array([0.40, 0.80, 0.45]) / np.linalg.norm([0.40, 0.80, 0.45])
SHADE = {
    "forest_cloth": (3.0, 1.10, 1, 5),
    "boiled_leather": (3.0, 1.00, 1, 5),
    "dark_iron": (2.7, 1.00, 1, 4),
    "brass_trim": (3.5, 1.00, 2, 5),
    "mannequin": (1.2, 0.80, 0, 3),
    "plume_teal": (3.5, 1.00, 2, 5),
}

FACE_QUADS = {
    "south": ((0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)),
    "north": ((1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)),
    "east":  ((1, 1, 1), (1, 1, 0), (1, 0, 0), (1, 0, 1)),
    "west":  ((0, 1, 0), (0, 1, 1), (0, 0, 1), (0, 0, 0)),
    "up":    ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
    "down":  ((0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)),
}


def euler_zyx_mat(rot: list[float]) -> np.ndarray:
    """Blockbench cube rotation (applied X, then Y, then Z) as a 3x3 matrix."""
    rx, ry, rz = [math.radians(float(a)) for a in rot]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ], dtype=np.float64)


def project_face_world(frm, to, orig, rot, face_name, w, h):
    M = euler_zyx_mat(rot)
    o = np.array(orig, dtype=np.float64)

    def corner(ix, iy, iz):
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
    """deai_mc_tex cluster cleanup: 0 checkers & 0 orphans (absorbs a lone texel into its closest neighbour)."""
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


def chart_rows(text: str) -> list[str]:
    rows = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    assert all(len(r) == len(rows[0]) for r in rows), rows
    return rows


def base_tone(mat: str, pts: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Quiet pure-linear model-space form shading (light term + linear height/side falloff)."""
    X, Y, Z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
    lam = float(np.dot(normal, LDIR))
    mid, gain, lo, hi = SHADE[mat]
    field = mid + gain * lam + 0.045 * (Y - 17.0) - 0.030 * X + 0.020 * Z
    # Linear light fall-off across the face along its own world-space u / v directions.
    h, w = Y.shape
    du, dv = pts[0, -1] - pts[0, 0], pts[-1, 0] - pts[0, 0]
    if w >= 4 and np.linalg.norm(du) > 1e-6:
        field = field + 1.1 * float(np.dot(du / np.linalg.norm(du), LDIR)) * ((np.arange(w) + 0.5) / w - 0.5)[None, :]
    if h >= 4 and np.linalg.norm(dv) > 1e-6:
        field = field + 1.1 * float(np.dot(dv / np.linalg.norm(dv), LDIR)) * ((np.arange(h) + 0.5) / h - 0.5)[:, None]
    return np.clip(np.rint(field), lo, hi).astype(np.int32)


def metal_accent(tone: np.ndarray, mat: str, lam: float) -> np.ndarray:
    """Lit hard edge + one forged diagonal glint on light-facing metal faces (linear masks only)."""
    h, w = tone.shape
    t = tone.copy()
    if lam < 0.12 or min(w, h) < 3:
        return t
    yy, xx = np.indices((h, w))
    top_cap = 5 if mat == "dark_iron" else 6
    t[0, : max(2, int(round(w * 0.6)))] = np.minimum(t[0, : max(2, int(round(w * 0.6)))] + 2, top_cap)
    if w * h >= 30 and h >= 5:
        line = xx + 0.8 * yy - (0.42 * w + 0.30 * h)
        band = (yy >= 1) & (yy <= h - 2)
        t[band & (np.abs(line) < 1.0)] = np.minimum(t[band & (np.abs(line) < 1.0)] + 1, top_cap - 1)
    return t


class Atlas:
    def __init__(self, size: int = 512, pad: int = 2) -> None:
        self.size, self.pad = size, pad
        self.img = np.zeros((size, size, 4), dtype=np.uint8)
        self.cx = self.cy = pad
        self.row_h = 0

    def alloc(self, w: int, h: int) -> tuple[int, int, int, int]:
        if self.cx + w + self.pad > self.size:
            self.cx = self.pad
            self.cy += self.row_h + self.pad * 2
            self.row_h = 0
        if self.cy + h + self.pad > self.size:
            raise RuntimeError(f"atlas overflow for {w}x{h}")
        x0, y0 = self.cx, self.cy
        self.cx += w + self.pad * 2
        self.row_h = max(self.row_h, h)
        return x0, y0, x0 + w, y0 + h

    def write(self, rect: tuple[int, int, int, int], patch: np.ndarray) -> None:
        x0, y0, x1, y1 = rect
        p = self.pad
        self.img[y0:y1, x0:x1] = patch
        self.img[y0 - p : y1 + p, x0 - p : x1 + p] = np.pad(patch, ((p, p), (p, p), (0, 0)), mode="edge")


# --------------------------------------------------------------------------------------------------
# Hand-authored face charts (filled in below the builder).  key = "element.face"
# --------------------------------------------------------------------------------------------------
CHARTS: dict[str, str] = {}
MIRROR: dict[str, tuple[str, int]] = {}  # "element.face" -> (source key, tone offset) mirrored L/R
CANVAS: dict[str, str] = {}      # shared multi-face canvases


class Builder:
    def __init__(self) -> None:
        self.atlas = Atlas()
        self.elements: list[dict[str, Any]] = []
        self.groups: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self.parent: dict[str, str | None] = {}
        self.face_log: list[tuple[str, str, int, int, float]] = []
        self.chart_hits: set[str] = set()
        self.cluster_edits: dict[str, int] = {}

    def group(self, name: str, origin: list[float], parent: str | None = None) -> str:
        g = uid(f"grp.{name}")
        self.groups[name] = {"name": name, "origin": [r4(x) for x in origin], "rotation": [0.0, 0.0, 0.0],
                             "uuid": g, "children": [], "export": True, "visibility": True}
        self.order.append(name)
        self.parent[name] = parent
        return g

    # ---- painting -------------------------------------------------------------------------------
    def paint(self, name: str, fn: str, mat: str, w: int, h: int, pts: np.ndarray, normal: np.ndarray,
              canvas: tuple[str, int, bool] | None) -> np.ndarray:
        patch = np.zeros((h, w, 4), dtype=np.uint8)
        patch[:, :, 3] = 255
        key = f"{name}.{fn}"
        rows = None
        if canvas is not None:
            cname, row0, flip = canvas
            src = chart_rows(CANVAS[cname])
            rows = [r[:w] for r in src[row0 : row0 + h]]
            if flip:
                rows = [r[::-1] for r in rows]
            self.chart_hits.add(key)
        elif key in CHARTS:
            rows = chart_rows(CHARTS[key])
            self.chart_hits.add(key)
        elif key in MIRROR:
            src, delta = MIRROR[key]
            shift = {str(i): str(max(0, min(6, i + delta))) for i in range(7)}
            rows = ["".join(shift.get(ch, ch) for ch in r[::-1]) for r in chart_rows(CHARTS[src])]
            self.chart_hits.add(key)
        lam = float(np.dot(normal, LDIR))
        tone = base_tone(mat, pts, normal)
        if rows is not None:
            if len(rows) != h or len(rows[0]) != w:
                raise ValueError(f"chart {key} is {len(rows[0])}x{len(rows)} but face is {w}x{h}")
            pal = PALETTES[mat]
            for y, row in enumerate(rows):
                for x, ch in enumerate(row):
                    if ch == "+":
                        tone[y, x] = min(len(pal) - 1, tone[y, x] + 1)
                    elif ch == "-":
                        tone[y, x] = max(0, tone[y, x] - 1)
                    elif ch.isdigit():
                        tone[y, x] = int(ch)
            rgb = pal[np.clip(tone, 0, len(pal) - 1)]
            for y, row in enumerate(rows):
                for x, ch in enumerate(row):
                    if ch in INK:
                        m, i = INK[ch]
                        rgb[y, x] = PALETTES[m][i]
                    elif ch == "_":
                        patch[y, x, 3] = 0
        else:
            if mat in ("dark_iron", "brass_trim"):
                tone = metal_accent(tone, mat, lam)
            rgb = PALETTES[mat][np.clip(tone, 0, len(PALETTES[mat]) - 1)]
        opaque = patch[:, :, 3] == 255
        if opaque.all():
            before = rgb.copy()
            rgb = cluster_rgb(rgb)
            if rows is not None:
                self.cluster_edits[key] = int((before != rgb).any(axis=2).sum())
        patch[:, :, :3] = rgb
        patch[~opaque, :3] = 0
        self.face_log.append((name, fn, w, h, lam))
        return patch

    # ---- geometry -------------------------------------------------------------------------------
    def cube(self, name: str, group: str, frm, to, mat: str, origin=None, rot=None,
             cutout: str | None = None, canvas: dict[str, tuple[str, int, bool]] | None = None,
             face_mat: dict[str, str] | None = None, skip: tuple[str, ...] = ()) -> None:
        f = [r4(min(frm[i], to[i])) for i in range(3)]
        t = [r4(max(frm[i], to[i])) for i in range(3)]
        ax = {"x": 0, "z": 2}.get(cutout or "", None)
        if ax is not None:
            m = r4((f[ax] + t[ax]) / 2.0)
            f[ax] = t[ax] = m
        d = [t[i] - f[i] for i in range(3)]
        orig = [r4(x) for x in (origin if origin is not None else [(f[i] + t[i]) / 2.0 for i in range(3)])]
        rv = [r4(x) for x in (rot or [0, 0, 0])]
        fdims = {"north": (d[0], d[1]), "south": (d[0], d[1]), "east": (d[2], d[1]), "west": (d[2], d[1]),
                 "up": (d[0], d[2]), "down": (d[0], d[2])}
        faces: dict[str, Any] = {}
        for fn, (du, dv) in fdims.items():
            if cutout == "z" and fn != "south":
                continue
            if cutout == "x" and fn != "east":
                continue
            if fn in skip:
                continue
            w = max(2, int(round(max(1.0, du) * PPU)))
            h = max(2, int(round(max(1.0, dv) * PPU)))
            rect = self.atlas.alloc(w, h)
            pts, normal = project_face_world(f, t, orig, rv, fn, w, h)
            fm = (face_mat or {}).get(fn, mat)
            patch = self.paint(name, fn, fm, w, h, pts, normal, (canvas or {}).get(fn))
            self.atlas.write(rect, patch)
            faces[fn] = {"uv": [rect[0], rect[1], rect[2], rect[3]], "texture": 0}
        el_uid = uid(f"el.{name}")
        self.elements.append({"name": name, "type": "cube", "box_uv": False, "rescale": False,
                              "from": f, "to": t, "origin": orig, "rotation": rv, "faces": faces, "uuid": el_uid})
        self.groups[group]["children"].append(el_uid)

    def slope(self, name: str, group: str, point, size, rot, mat: str, axis: int = 1, **kw) -> None:
        """Wildsbound bevel block: `point` is the centre of the exposed face whose outward normal is the
        rotated local `axis`; the bulk of the block is sunk behind it into the neighbouring core."""
        M = euler_zyx_mat(rot)
        e = np.zeros(3)
        e[axis] = 1.0
        n = M @ e
        c = np.array(point, dtype=np.float64) - n * size[axis] / 2.0
        s = np.array(size, dtype=np.float64)
        self.cube(name, group, list(c - s / 2.0), list(c + s / 2.0), mat, origin=list(c), rot=rot, **kw)

    def outliner(self) -> list[dict[str, Any]]:
        nodes = {n: {**g, "children": list(g["children"])} for n, g in self.groups.items()}
        roots: list[dict[str, Any]] = []
        for n in self.order:
            p = self.parent[n]
            (roots if p is None else nodes[p]["children"]).append(nodes[n])
        return roots


def kf_rot(t: float, rx: float, ry: float, rz: float) -> dict[str, Any]:
    return {"channel": "rotation", "time": r4(t), "interpolation": "linear",
            "data_points": [{"x": str(r4(rx)), "y": str(r4(ry)), "z": str(r4(rz))}]}


def build(out_dir: Path, dump: bool = False) -> Builder:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "Textures").mkdir(parents=True, exist_ok=True)
    B = Builder()
    g_root = B.group("root", [0, 0, 0])
    g_body = B.group("armorBody", [0, 24.0, 0], "root")
    g_head = B.group("armorHead", [0, 24.0, 0], "armorBody")
    g_cloak = B.group("rangerCloak", [0, 23.6, -3.0], "armorBody")
    g_arm_l = B.group("armorLeftArm", [6.0, 22.0, 0.0], "armorBody")
    g_arm_r = B.group("armorRightArm", [-6.0, 22.0, 0.0], "armorBody")
    B.group("armorLeftLeg", [2.15, 12.0, 0.0], "root")
    B.group("armorRightLeg", [-2.15, 12.0, 0.0], "root")
    CL, LE, IR, GO, MA, TE = "forest_cloth", "boiled_leather", "dark_iron", "brass_trim", "mannequin", "plume_teal"
    H, BD, CK = "armorHead", "armorBody", "rangerCloak"

    # ---- shadowed mannequin core ----
    B.cube("mannequin_head", H, [-3.6, 24.2, -3.6], [3.6, 31.4, 3.6], MA)
    B.cube("mannequin_torso", BD, [-3.6, 12.2, -1.8], [3.6, 23.6, 1.8], MA)
    B.cube("mannequin_arm_L", "armorLeftArm", [4.55, 12.4, -1.7], [8.05, 23.2, 1.7], MA)
    B.cube("mannequin_arm_R", "armorRightArm", [-8.05, 12.4, -1.7], [-4.55, 23.2, 1.7], MA)
    B.cube("mannequin_leg_L", "armorLeftLeg", [0.35, 0.6, -1.7], [3.85, 11.95, 1.7], MA)
    B.cube("mannequin_leg_R", "armorRightLeg", [-3.85, 0.6, -1.7], [-0.35, 11.95, 1.7], MA)

    # ---- 1. pointed woodland cowl ----
    B.cube("hood_crown", H, [-3.4, 31.2, -3.55], [3.4, 32.8, 3.4], CL)
    B.cube("hood_back", H, [-4.5, 24.4, -4.9], [4.5, 31.6, -3.5], CL)
    B.slope("hood_facet_front", H, [0, 32.05, 4.15], [6.9, 1.0, 2.2], [45.0, 0, 0], CL)
    B.slope("hood_facet_back", H, [0, 32.2, -4.25], [6.9, 1.0, 1.85], [-42.7, 0, 0], CL)
    for sd, s in (("L", 1.0), ("R", -1.0)):
        B.cube(f"hood_side_{sd}", H, [s * 3.5, 24.6, -4.4], [s * 4.6, 31.35, 4.2], CL)
        B.slope(f"hood_facet_{sd}", H, [s * 4.0, 32.1, -0.1], [1.95, 1.0, 7.1], [0, 0, -49.4 * s], CL)
        B.slope(f"hood_corner_F{sd}", H, [s * 3.62, 31.86, 3.52], [1.45, 1.0, 1.45], [38.0, 45.0 * s, 0.0], CL)
        B.slope(f"hood_corner_B{sd}", H, [s * 3.62, 31.90, -3.58], [1.45, 1.0, 1.45], [-38.0, -45.0 * s, 0.0], CL)
        B.cube(f"hood_cheek_{sd}", H, [s * 2.6, 24.8, 3.45], [s * 4.55, 29.9, 4.55], CL,
               origin=[s * 4.55, 27.3, 3.45], rot=[0, -14.0 * s, 0])
    B.cube("hood_ridge", H, [-2.2, 32.4, -3.65], [2.2, 33.6, 2.75], CL, origin=[0, 33.0, -0.45], rot=[7.0, 0, 0])
    B.cube("hood_peak_eave", H, [-2.05, 31.05, 4.15], [2.05, 32.15, 5.20], CL, origin=[0, 31.6, 4.65], rot=[15.0, 0, 0])
    start = np.array([0.0, 32.4, -3.6])
    for nm, w, L, hh, p in (("hood_tail_1", 3.6, 2.4, 1.8, 26.0), ("hood_tail_2", 2.8, 2.4, 1.5, 52.0),
                            ("hood_tail_3", 2.0, 2.4, 1.2, 74.0)):
        ox, oy, oz = [float(v) for v in start]
        B.cube(nm, H, [-w / 2, oy - hh / 2, oz - L], [w / 2, oy + hh / 2, oz], CL, origin=[ox, oy, oz], rot=[-p, 0, 0])
        pr = math.radians(p)
        start = start + (L - 0.60) * np.array([0.0, -math.sin(pr), -math.cos(pr)])
    B.cube("hood_brow", H, [-4.4, 29.95, 3.6], [4.4, 31.45, 4.8], LE, origin=[0, 30.7, 4.15], rot=[12.0, 0, 0])
    B.cube("scarf_mask", H, [-3.7, 24.25, 3.4], [3.7, 26.15, 4.6], CL)
    B.cube("hood_neckwrap", H, [-4.05, 23.5, -3.4], [4.05, 25.0, 4.7], CL)
    B.cube("plume_clasp", H, [4.5, 29.0, 0.8], [5.5, 30.6, 2.6], GO)
    B.cube("hood_plume", H, [5.15, 29.4, -3.4], [5.15, 37.8, 2.4], TE, origin=[5.15, 30.0, 1.7], rot=[0, -26.0, 0], cutout="x")

    # ---- 2. contoured cuirass, bandolier, collar, belt ----
    B.cube("cuirass_core", BD, [-4.1, 13.6, -2.45], [4.1, 22.8, 1.85], LE)
    B.cube("cuirass_front", BD, [-3.0, 13.65, 1.7], [3.0, 22.6, 2.6], LE)
    for sd, s in (("L", 1.0), ("R", -1.0)):
        B.slope(f"cuirass_facet_{sd}", BD, [s * 3.55, 18.1, 2.2], [1.4, 8.8, 1.0], [0, 36.0 * s, 0], LE, axis=2)
    B.cube("bandolier", BD, [-0.4, 13.5, 2.55], [1.0, 22.7, 3.05], LE, origin=[0.3, 18.1, 2.8], rot=[0, 0, 28.0])
    bx, by = 0.3 + 1.0 * math.sin(math.radians(28.0)), 18.1 - 1.0 * math.cos(math.radians(28.0))
    B.cube("bandolier_buckle", BD, [bx - 0.95, by - 0.75, 2.85], [bx + 0.95, by + 0.75, 3.3], GO,
           origin=[bx, by, 3.075], rot=[0, 0, 28.0])
    B.cube("mantle_collar", BD, [-4.2, 21.7, -3.0], [4.2, 23.9, 3.3], CL)
    B.cube("scarf_tail", BD, [1.15, 18.6, 2.95], [2.85, 22.2, 3.55], CL, origin=[2.0, 22.2, 3.25], rot=[0, 0, 8.0])
    B.cube("collar_brooch", BD, [0.9, 21.9, 3.2], [3.1, 23.85, 3.8], GO)
    B.cube("brooch_gem", BD, [1.55, 22.45, 3.7], [2.45, 23.35, 4.1], TE)
    B.cube("ranger_belt", BD, [-4.3, 12.15, -2.75], [4.3, 14.0, 2.85], LE)
    B.cube("buckle_bar_top", BD, [-1.45, 13.6, 2.75], [1.45, 14.25, 3.3], GO)
    B.cube("buckle_bar_bottom", BD, [-1.45, 11.95, 2.75], [1.45, 12.6, 3.3], GO)
    B.cube("buckle_bar_L", BD, [0.85, 12.6, 2.75], [1.45, 13.6, 3.3], GO)
    B.cube("buckle_bar_R", BD, [-1.45, 12.6, 2.75], [-0.85, 13.6, 3.3], GO)
    B.cube("buckle_prong", BD, [-0.22, 12.5, 2.8], [0.22, 13.7, 3.12], GO)
    B.cube("hip_pouch_L", BD, [2.3, 10.4, 2.45], [4.3, 12.8, 3.8], LE, origin=[3.3, 11.6, 3.1], rot=[0, 12.0, 0])
    B.cube("pouch_flap_L", BD, [2.2, 11.95, 2.4], [4.4, 12.95, 3.95], LE, origin=[3.3, 11.6, 3.1], rot=[0, 12.0, 0])
    B.cube("hip_pouch_R", BD, [-4.2, 10.8, 2.4], [-2.4, 13.0, 3.5], LE)
    B.cube("pouch_flap_R", BD, [-4.25, 12.25, 2.37], [-2.3, 13.2, 3.57], LE)
    B.cube("tabard_upper", BD, [-1.9, 9.6, 2.4], [1.9, 12.3, 2.82], CL)
    B.cube("tabard_hem", BD, [-1.9, 7.2, 2.61], [1.9, 9.7, 2.61], CL, origin=[0, 9.6, 2.61], rot=[-6.0, 0, 0], cutout="z")

    # ---- 3. multi-tier cloak (capelet + slab + tattered hem on one canvas) ----
    B.cube("cloak_capelet", CK, [-4.9, 19.6, -4.7], [4.9, 23.9, -3.1], CL, origin=[0, 23.6, -3.0], rot=[6.0, 0, 0])
    B.cube("cloak_main", CK, [-4.6, 8.6, -3.85], [4.6, 23.4, -3.15], CL, origin=[0, 23.6, -3.0], rot=[5.0, 0, 0],
           canvas={"north": ("cloak", 0, False)})
    B.cube("cloak_hem", CK, [-4.6, 3.6, -3.85], [4.6, 8.6, -3.85], CL, origin=[0, 23.6, -3.0], rot=[5.0, 0, 0],
           cutout="z", canvas={"south": ("cloak", 28, True)})

    # ---- 4. arms: asymmetric shoulders ----
    A = "armorLeftArm"
    B.cube("sleeve_L", A, [4.5, 17.4, -2.0], [8.2, 21.6, 2.0], CL)
    B.cube("sleeve_roll_L", A, [4.3, 17.2, -2.2], [8.4, 18.3, 2.2], CL)
    B.cube("pauldron_L_top", A, [4.9, 22.4, -2.75], [9.2, 24.3, 2.75], IR, origin=[6.0, 22.6, 0], rot=[0, 0, -16.0])
    B.cube("pauldron_L_crest", A, [6.2, 24.0, -2.85], [7.2, 24.75, 2.85], GO, origin=[6.0, 22.6, 0], rot=[0, 0, -16.0])
    B.cube("pauldron_L_lame1", A, [5.0, 20.9, -2.6], [9.5, 22.7, 2.6], IR, origin=[6.2, 22.2, 0], rot=[0, 0, -24.0])
    B.cube("pauldron_L_lame2", A, [5.4, 19.4, -2.45], [9.6, 21.1, 2.45], IR, origin=[6.4, 20.8, 0], rot=[0, 0, -32.0])
    B.cube("bracer_L", A, [4.4, 13.5, -2.15], [8.3, 17.7, 2.15], LE)
    B.cube("glove_L", A, [4.5, 12.2, -1.95], [8.2, 13.6, 1.95], LE)
    A = "armorRightArm"
    B.cube("sleeve_R", A, [-8.2, 17.4, -2.0], [-4.5, 21.6, 2.0], CL)
    B.cube("sleeve_roll_R", A, [-8.4, 17.2, -2.2], [-4.3, 18.3, 2.2], CL)
    B.cube("pauldron_R_top", A, [-9.2, 22.2, -2.65], [-4.7, 24.1, 2.65], LE, origin=[-6.0, 22.4, 0], rot=[0, 0, 16.0])
    B.cube("pauldron_R_mid", A, [-9.5, 20.5, -2.5], [-5.0, 22.4, 2.5], LE, origin=[-6.2, 21.8, 0], rot=[0, 0, 26.0])
    B.cube("pauldron_R_strap", A, [-7.35, 21.9, -2.75], [-6.65, 24.25, 2.75], LE, origin=[-6.0, 22.4, 0], rot=[0, 0, 16.0])
    B.cube("bracer_R", A, [-8.35, 13.5, -2.15], [-4.45, 17.6, 2.15], IR)
    B.cube("bracer_R_cuff", A, [-8.55, 16.8, -2.35], [-4.25, 17.9, 2.35], IR)
    B.cube("glove_R", A, [-8.2, 12.2, -1.95], [-4.5, 13.6, 1.95], LE)

    # ---- 5. legs (0.40 BB daylight) + cuffed boots ----
    for sd, s, grp in (("L", 1.0, "armorLeftLeg"), ("R", -1.0, "armorRightLeg")):
        def X(a: float, b: float) -> tuple[float, float]:
            return (min(s * a, s * b), max(s * a, s * b))
        c = s * 2.15
        x0, x1 = X(0.2, 4.1)
        B.cube(f"thigh_wrap_{sd}", grp, [x0, 7.6, -2.05], [x1, 12.0, 2.05], CL)
        x0, x1 = X(0.24, 4.14)
        B.cube(f"knee_strap_{sd}", grp, [x0, 6.6, -2.12], [x1, 7.8, 2.12], LE)
        x0, x1 = X(0.5, 3.8)
        B.cube(f"kneepad_{sd}", grp, [x0, 6.2, 1.8], [x1, 8.8, 2.7], IR, origin=[c, 7.5, 2.25], rot=[-8.0, 0, 0])
        x0, x1 = X(0.7, 3.6)
        B.cube(f"kneepad_ridge_{sd}", grp, [x0, 8.4, 1.5], [x1, 9.3, 2.3], IR, origin=[c, 8.6, 2.0], rot=[28.0, 0, 0])
        x0, x1 = X(0.22, 4.4)
        B.cube(f"boot_cuff_{sd}", grp, [x0, 5.0, -2.45], [x1, 6.7, 2.45], LE)
        x0, x1 = X(0.2, 4.1)
        B.cube(f"boot_shaft_{sd}", grp, [x0, 1.05, -2.2], [x1, 5.4, 2.2], LE)
        x0, x1 = X(0.25, 4.05)
        B.cube(f"boot_vamp_{sd}", grp, [x0, 1.0, -2.15], [x1, 3.4, 3.0], LE)
        x0, x1 = X(0.2, 4.1)
        B.cube(f"boot_sole_{sd}", grp, [x0, 0.08, -2.3], [x1, 1.05, 3.2], IR)
        x0, x1 = X(0.45, 3.85)
        B.cube(f"boot_toecap_{sd}", grp, [x0, 1.02, 2.5], [x1, 2.5, 3.45], IR)
        x0, x1 = X(0.6, 3.7)
        B.cube(f"boot_heel_{sd}", grp, [x0, 0.0, -2.6], [x1, 1.5, -1.6], IR)

    animations = [
        {"uuid": uid("anim.idle"), "name": "idle", "loop": "loop", "length": 2.4, "animators": {
            g_cloak: {"name": "rangerCloak", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.2, 4.0, 0, 0), kf_rot(2.4, 0, 0, 0)]},
            g_arm_l: {"name": "armorLeftArm", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 1.5), kf_rot(1.2, -3.0, 0, 3.5), kf_rot(2.4, 0, 0, 1.5)]},
            g_arm_r: {"name": "armorRightArm", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, -1.5), kf_rot(1.2, 3.0, 0, -3.5), kf_rot(2.4, 0, 0, -1.5)]},
        }},
        {"uuid": uid("anim.clearance"), "name": "arm_clearance_test", "loop": "loop", "length": 2.0, "animators": {
            g_arm_l: {"name": "armorLeftArm", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.0, 0, 0, 24.0), kf_rot(2.0, 0, 0, 0)]},
            g_arm_r: {"name": "armorRightArm", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.0, 0, 0, -24.0), kf_rot(2.0, 0, 0, 0)]},
        }},
    ]

    info = PngImagePlugin.PngInfo()
    info.add(b"sRGB", bytes([0]))
    Image.fromarray(B.atlas.img).save(out_dir / "Textures" / "albedo.png", format="PNG", pnginfo=info, optimize=True)
    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": ASSET,
        "resolution": {"width": 512, "height": 512},
        "elements": B.elements,
        "groups": [B.groups[n] for n in B.order],
        "outliner": B.outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": animations,
    }
    bb = out_dir / f"{ASSET}.bbmodel"
    bb.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    missing = [k for k in list(CHARTS) + list(MIRROR) if k not in B.chart_hits]
    if missing:
        raise SystemExit(f"unused charts (typo?): {missing}")
    edits = {k: v for k, v in B.cluster_edits.items() if v}
    if edits:
        print("cluster edits on charts:", edits)
    if dump:
        for n, fn, w, h, lam in B.face_log:
            print(f"{n}.{fn} {w}x{h} lam={lam:+.2f}")
    print(f"[{ASSET} v5] wrote {bb} (elements={len(B.elements)}, charts={len(B.chart_hits)}, atlas_rows_used={B.atlas.cy + B.atlas.row_h})")
    return B


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dump-faces", action="store_true")
    args = ap.parse_args()
    build(args.out_dir, dump=args.dump_faces)


# CHARTS_BEGIN
# ==================================================================================================
# HAND-AUTHORED PIXEL CHARTS. One character per texel, rows top->bottom as seen facing the face.
#   0-6 own ramp index | + / - one step lighter / darker than the quiet base | . keep base
#   a-g gold  h-n iron  o-u leather  v-z linen  A-G cloth  H-N shadow  P-V teal | _ cut (alpha 0)
# Key light is upper-front on the player's left: front faces lit from the viewer's upper right,
# back faces from the viewer's upper left.
# ==================================================================================================

# ---- cowl -----------------------------------------------------------------------------------------
# Crown seen from above (front edge at the bottom): stitched centre seam, creases fanning outward.
CHARTS["hood_crown.up"] = """
4444443555555
4444443555555
4334443555455
4433443555445
4443343555544
4444333355555
4444443555555
3444443555455
3344443555445
4334443355544
4433443555555
4444443555555
4444443555555
"""
CHARTS["hood_facet_front.up"] = """
5555553555555
5555553555554
4555553555544
4455553555444
"""
CHARTS["hood_ridge.up"] = """
55544555
55544555
55544555
55444555
54445555
55445555
55544555
55544455
55544445
55544555
55544555
44544555
"""
CHARTS["hood_peak_eave.up"] = """
55544555
44544555
"""
CHARTS["hood_peak_eave.south"] = """
55555555
33444433
"""
# Hood side seen from +X (face opening on the left): the drape falls from the crown at the back
# toward the gathered throat at the front; two long folds, darker gathered hem bottom-right.
CHARTS["hood_side_L.east"] = """
5555555555444444
5555555544444444
5555554444443333
5555444444333344
5544444433334444
4444443333444444
4444333344455544
4433334445554444
3333444555444433
4444455544443333
4445554444333333
4555444433333322
4444443333332222
"""
MIRROR["hood_side_R.west"] = ("hood_side_L.east", -1)
CHARTS["hood_back.north"] = """
44444433333333333
44444333333333332
44443333343333322
44433333443333322
44333334433333222
43333344333333222
43333443333332222
33334433333332222
33344333333322222
33443333333222222
33433333332222222
33333333322222222
22333333222222111
22223322222221111
"""
CHARTS["hood_tail_1.up"] = """
5544455
5554455
4554445
4455444
4445544
"""
CHARTS["hood_tail_2.up"] = """
45544
44554
44454
34444
33444
"""
CHARTS["hood_tail_3.up"] = """
3443
3443
3343
2333
2333
"""
# Leather brow lip: lit upper bevel, irregular linen saddle stitch, shaded under-edge.
CHARTS["hood_brow.south"] = """
44455555555555444
33344443333344433
22233322222233322
"""
CHARTS["hood_cheek_L.south"] = """
4554
4554
4544
4443
4443
3443
3443
3433
3333
2222
"""
MIRROR["hood_cheek_R.south"] = ("hood_cheek_L.south", 0)
# Ranger face scarf: lit folded top hem, two shallow U-sags across the muzzle.
CHARTS["scarf_mask.south"] = """
33333333344444
22333333333333
22223333332222
11222222222211
"""
CHARTS["mannequin_head.south"] = """
00000000000000
00000000000000
00000000000000
00000000000000
00000000000000
00111111111100
01111111111110
11111111111111
11112222221111
11222222222211
12222222222221
12222222222221
22222222222222
22222222222222
"""
CHARTS["hood_neckwrap.south"] = """
333444333344433
223344422334442
222233332233332
"""
# Notched teal plume, rachis rooted at bottom-left inside the gold clasp, tip sweeping back.
CHARTS["hood_plume.east"] = """
_________UU
________UUT
______UUQTT
_____VUUQTS
____VVUQTTS
___UVVUQTT_
___UVUQTT__
__UUVUQTTT_
__UVVQTTS__
_UUVVQTSS__
__UUQTSS___
_UUUQTS____
_UUQTT_____
__UQT______
__Q________
__Q________
"""

# ---- cuirass, bandolier, collar, belt --------------------------------------------------------------
# Moulded boiled-leather breast panel: twin pectoral plates split by a centre seam, two ab creases.
CHARTS["cuirass_front.south"] = """
44444244444
44555245554
45555245555
44555244555
44444244444
33333233333
22222222222
34444344445
34444344445
33333333344
34444344445
34444344445
33333333334
34444344444
34444344444
33444344443
22333333333
"""
CHARTS["cuirass_facet_L.south"] = """
444
455
455
444
344
333
222
344
344
333
344
344
333
344
344
333
222
"""
MIRROR["cuirass_facet_R.south"] = ("cuirass_facet_L.south", 0)
CHARTS["cuirass_core.east"] = """
33444433
33444433
33311333
33444433
33311333
33444433
33311333
33444433
33311333
33444433
33311333
33444433
33311333
33444433
33311333
22333322
22222222
"""
MIRROR["cuirass_core.west"] = ("cuirass_core.east", 0)
CHARTS["bandolier.south"] = """
123
123
1w3
1w3
123
123
123
1w3
1w3
123
123
1w3
1w3
123
123
123
123
"""
CHARTS["bandolier_buckle.south"] = """
6665
6pp5
4433
"""
CHARTS["mantle_collar.south"] = """
4555444445554444
4445555444455543
3344455333444553
3333344433334443
"""
CHARTS["scarf_tail.south"] = """
455
455
445
344
344
yy3
yy3
"""
CHARTS["collar_brooch.south"] = """
5666
5aa4
3aa4
3322
"""
CHARTS["brooch_gem.south"] = """
VV
SS
"""
CHARTS["brooch_gem.up"] = """
VV
VV
"""
CHARTS["ranger_belt.south"] = """
3333444444445544
3ww33ww333ww3ww3
2233333344333333
2222333333333322
"""
CHARTS["buckle_bar_top.south"] = """
666555
554444
"""
CHARTS["buckle_bar_bottom.south"] = """
554444
443333
"""
CHARTS["hip_pouch_L.south"] = """
4444
4444
3443
3443
2222
"""
CHARTS["pouch_flap_L.south"] = """
4ff4
4ee4
"""
CHARTS["hip_pouch_R.south"] = """
444
343
343
222
"""
CHARTS["pouch_flap_R.south"] = """
4ff4
4ee4
"""
# Tabard with an embroidered sage leaf; notched three-tongue cutout hem below it.
CHARTS["tabard_upper.south"] = """
4444444
333FF33
33FF333
3EE3333
3333333
"""
CHARTS["tabard_hem.south"] = """
3344333
3333333
33_3_33
33_3_33
3__3__3
"""

# ---- cloak ------------------------------------------------------------------------------------------
# One canvas for cloak_main.north (rows 0-27) and the cutout hem (rows 28-37), seen from behind.
# Asymmetric wind-draped wool: sunlit upper-left shoulder fall, wide central fold sweeping diagonally
# into the wind, cool-pine shadow valleys, and an organic 3-tongue weathered sage tattered hem.
CANVAS["cloak"] = """
44444334444433443
44444334444433443
44554324444432343
44554324454432343
44554324455432343
34544323455432343
34444323455432333
34444323445432332
34444223444432332
33444223444432232
33444222344432232
33444222344432232
23444212344432232
23443212344432222
23343212344422222
22343212344421222
22343211234421232
22343211234421232
22344211234421232
22344211234421232
22344211234421232
12344211234421232
12234211234421232
12234211234421232
12234211223421232
12234211223421232
12234211223421232
12234211223421232
12234211223421232
12234211223421232
12234211223421232
122342__22342_232
12234___2234___32
12344___2244___33
_2344___2344___44
_444_____445_____
_________555_____
_________55______
"""
CHARTS["cloak_main.south"] = "\n".join(["-" * 17] * 28)
CHARTS["cloak_capelet.north"] = """
5555554444444444443
5555444444444444433
4544433444443344433
4444334444433444333
4443344444334443333
4433444443344433332
4433444443344433332
3333333333333333222
"""

# ---- shoulders & arms ---------------------------------------------------------------------------------
CHARTS["pauldron_L_top.south"] = """
44455666
33355533
22355322
11223311
"""
CHARTS["pauldron_L_top.east"] = """
6665544444
4455533333
3334443222
2222333111
"""
CHARTS["pauldron_L_lame1.south"] = """
444555666
333555333
222333222
"""
CHARTS["pauldron_L_lame1.east"] = """
5554444433
3335533322
2222332211
"""
CHARTS["pauldron_L_lame2.south"] = """
44455566
33355533
22223322
"""
CHARTS["pauldron_L_lame2.east"] = """
554444433
334553322
222233311
"""
# Back & top forged oiled-iron plates: readable diagonal specular slashes in Back (-Z) and Top-3/4!
CHARTS["pauldron_L_top.north"] = """
55544333
44553322
22444221
11222211
"""
CHARTS["pauldron_L_lame1.north"] = """
555444333
335553322
222332211
"""
CHARTS["pauldron_L_lame2.north"] = """
55444333
33555222
22233211
"""
CHARTS["pauldron_L_top.up"] = """
44433445
44334455
33344555
33445544
33455443
34454433
44554433
45544332
55443322
44333222
"""
CHARTS["pauldron_L_crest.up"] = """
56
56
66
55
45
45
55
66
55
44
33
"""
CHARTS["pauldron_R_top.south"] = """
445555544
444444443
333344333
111221111
"""
CHARTS["pauldron_R_mid.south"] = """
344444443
333444433
223333322
111112211
"""
MIRROR["pauldron_R_top.north"] = ("pauldron_R_top.south", -1)
MIRROR["pauldron_R_mid.north"] = ("pauldron_R_mid.south", -1)
CHARTS["pauldron_R_top.up"] = """
445555555
345555554
344555554
334554444
333444444
334444443
344443333
334444443
333444433
222333333
"""
CHARTS["pauldron_R_strap.up"] = """
22
22
22
ff
ee
22
22
22
22
22
"""
# Oiled-iron bracer: lit turned top edge, one forged diagonal glint, cold dark lower rim.
CHARTS["bracer_R.south"] = """
4455666
3344555
3335533
2355333
2553332
2443322
1222221
1122211
"""
MIRROR["bracer_R.north"] = ("bracer_R.south", 0)
CHARTS["bracer_L.east"] = """
44555544
2222ff22
1111ee11
34444443
33444443
22ff2222
11ee1111
33333333
"""
CHARTS["bracer_L.south"] = """
4455544
2233222
1111111
3444455
3344444
2222222
1111222
3333333
"""
MIRROR["bracer_L.north"] = ("bracer_L.south", -1)
CHARTS["glove_L.south"] = """
3344433
2233322
2222222
"""
MIRROR["glove_L.north"] = ("glove_L.south", -1)
MIRROR["glove_R.south"] = ("glove_L.south", 0)
MIRROR["glove_R.north"] = ("glove_L.south", -1)
CHARTS["sleeve_L.east"] = """
44554444
45544433
55444333
44443344
44433444
43334443
33344433
33444333
"""
CHARTS["sleeve_L.south"] = """
4445544
4445444
3444443
3344433
4334443
4433444
3443344
3344333
"""
MIRROR["sleeve_R.south"] = ("sleeve_L.south", 0)

# ---- legs & boots -------------------------------------------------------------------------------------
CHARTS["thigh_wrap_L.south"] = """
3444444
3344444
4333444
4443334
4444433
3444443
3334444
4433333
"""
MIRROR["thigh_wrap_R.south"] = ("thigh_wrap_L.south", 0)
CHARTS["thigh_wrap_L.east"] = """
44444433
34444443
33444444
43344444
44334444
44433444
34443344
33444334
"""
CHARTS["kneepad_L.south"] = """
445566
335544
235544
255333
112211
"""
MIRROR["kneepad_R.south"] = ("kneepad_L.south", 0)
CHARTS["boot_cuff_L.south"] = """
45555544
44444444
222ww222
"""
MIRROR["boot_cuff_R.south"] = ("boot_cuff_L.south", 0)
CHARTS["boot_cuff_L.east"] = """
455555444
444444433
22ww222ww
"""
MIRROR["boot_cuff_R.west"] = ("boot_cuff_L.east", 0)
MIRROR["boot_cuff_L.north"] = ("boot_cuff_L.south", -1)
MIRROR["boot_cuff_R.north"] = ("boot_cuff_L.south", -1)
CHARTS["boot_shaft_L.south"] = """
3444443
3344433
3334333
3333333
3333333
3333333
3333333
3333333
"""
MIRROR["boot_shaft_R.south"] = ("boot_shaft_L.south", 0)
CHARTS["boot_shaft_L.north"] = """
3332333
3332333
3332333
3332333
2221222
2221222
2221222
2221222
"""
MIRROR["boot_shaft_R.north"] = ("boot_shaft_L.north", 0)
CHARTS["boot_shaft_L.east"] = """
44444333
34444333
33444332
33443322
33333222
33333222
22332222
22222222
"""
MIRROR["boot_shaft_R.west"] = ("boot_shaft_L.east", 0)
CHARTS["boot_vamp_L.east"] = """
4444433332
4444333322
3344433222
3333332221
2222222111
"""
MIRROR["boot_vamp_R.west"] = ("boot_vamp_L.east", 0)
CHARTS["boot_toecap_L.south"] = """
445566
335544
112211
"""
MIRROR["boot_toecap_R.south"] = ("boot_toecap_L.south", 0)
CHARTS["boot_toecap_L.up"] = """
445566
335544
"""
MIRROR["boot_toecap_R.up"] = ("boot_toecap_L.up", 0)
# CHARTS_END

if __name__ == "__main__":
    main()
