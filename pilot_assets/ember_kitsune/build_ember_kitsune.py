#!/usr/bin/env python3
"""Standalone generator for Pilot #1 v5: `ember_kitsune` (Cobblemon x MC Dungeons creature, albedo_only).

v5 hand-painted faceted sculpt:
  - W1/W2: sunk `slope()` bevel blocks (local +Y = exposed face normal, bulk sunk into the core),
    tapered bridge/muzzle, stepped eye sockets between a proud brow and yawed cheek blocks,
    compound-angled cheek fluffs, tucked belly/haunches, teardrop twin tails built from
    axis-to-axis `seg()` blocks, symmetrical hard-alpha ear/tail flame wisps.
  - T2: one 512x512 RGBA albedo at 2.0 px/BB. Hero faces are hand-authored index charts
    (`PAINT`, one character per texel, right-side faces mirror the left chart). Every other face
    receives quiet linear model-space form shading. No trigonometric noise fields and no
    random scatter anywhere in the painter.
"""

from __future__ import annotations

import argparse
import json
import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, PngImagePlugin


def r4(v: float) -> float:
    x = round(float(v), 4)
    return 0.0 if x == -0.0 else x


def uid(seed_str: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.ember_kitsune.v5.{seed_str}"))


def ramp(hex_str: str) -> list[tuple[int, int, int]]:
    return [tuple(bytes.fromhex(c)) for c in hex_str.split()]


# Seven-chip hue-shifted ramps: plum/violet occlusion -> warm golden light.
# Matte cream peaks strictly at L=216.9 (< 220 ceiling) so zero matte faces trigger white-rim flags.
PALETTES = {
    "fur":   ramp("4d1c2d 72283a 9a383a c2502f dc6c2c ee8d3b f7b25c"),
    "cream": ramp("875a53 a07261 b88b73 cca386 dbb999 e4c9a8 ebd7b7"),
    "dark":  ramp("1f1521 2c1b2a 3c2434 4f2d3c 653a46 7b4a50 905d5a"),
    "pink":  ramp("5c2738 783446 96475a b06170 c77e82 da9c95 e7baa9"),
    "eye":   ramp("3d1a12 6e2a10 a64614 d26c1c ee9628 f9be48 fde08c"),
    "flame": ramp("8a2430 c23e22 ec641e fb9224 ffbe3c ffe27c fff4c8"),
}
# Absolute ink codes shared by every chart.
CODE: dict[str, tuple[int, int, int]] = {}
for _chars, _mat in (("0123456", "fur"), ("abcdefg", "cream"), ("hijklmn", "dark"),
                     ("opqrstu", "pink"), ("ABCDEFG", "eye"), ("PQRSTUV", "flame")):
    for _i, _c in enumerate(_chars):
        CODE[_c] = PALETTES[_mat][_i]
CODE["W"] = (36, 20, 30)      # pupil
CODE["Z"] = (251, 238, 214)   # specular spark
MAT_CODES = {"fur": "0123456", "cream": "abcdefg", "dark": "hijklmn", "pink": "opqrstu",
             "eye": "ABCDEFG", "flame": "PQRSTUV"}

FACE_QUADS = {
    "south": ((0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)),
    "north": ((1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)),
    "east":  ((1, 1, 1), (1, 1, 0), (1, 0, 0), (1, 0, 1)),
    "west":  ((0, 1, 0), (0, 1, 1), (0, 0, 1), (0, 0, 0)),
    "up":    ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
    "down":  ((0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)),
}


def euler_zyx_mat(rot) -> np.ndarray:
    rx, ry, rz = [math.radians(float(a)) for a in rot]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy,     cy * sx,                cy * cx],
    ], dtype=np.float64)


def project_face_world(frm, to, orig, rot, face_name, w, h):
    """Per-texel rest-pose model coordinates (h, w, 3) and the unit outward normal."""
    M = euler_zyx_mat(rot)
    o = np.array(orig, dtype=np.float64)

    def corner(ix, iy, iz):
        p = np.array([frm[0] if ix == 0 else to[0], frm[1] if iy == 0 else to[1], frm[2] if iz == 0 else to[2]])
        return M @ (p - o) + o

    c0, c1, c2, c3 = [corner(*k) for k in FACE_QUADS[face_name]]
    du, dv = c1 - c0, c3 - c0
    normal = np.cross(dv, du)
    nlen = float(np.linalg.norm(normal))
    normal = normal / nlen if nlen > 1e-8 else M @ np.array([0.0, 0.0, 1.0])
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    pts = c0[None, None, :] + u[None, :, None] * du[None, None, :] + v[:, None, None] * dv[None, None, :]
    return pts, normal


def _key(rgb: np.ndarray) -> np.ndarray:
    return (rgb[:, :, 0].astype(np.int32) << 16) | (rgb[:, :, 1].astype(np.int32) << 8) | rgb[:, :, 2].astype(np.int32)


def _checker_mask(a):
    p, q, r, s = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    return (p == s) & (q == r) & (p != q)


def _singles_mask(a):
    solo = np.ones(a.shape, bool)
    for ax in (0, 1):
        b, m = a.swapaxes(0, ax), solo.swapaxes(0, ax)
        unlike = b[1:] != b[:-1]
        m[:-1] &= unlike
        m[1:] &= unlike
    if a.size == 1:
        solo[:] = False
    return solo


def cluster_rgb(rgb: np.ndarray) -> np.ndarray:
    """Merge lone texels and 2x2 checkers into their closest-valued neighbour (deterministic)."""
    out = rgb.copy()
    h, w = out.shape[:2]
    if h < 2 or w < 2:
        return out
    for _ in range(24):
        chk = _checker_mask(_key(out))
        lone = _singles_mask(_key(out))
        if not chk.any() and not lone.any():
            return out
        for y, x in zip(*np.nonzero(chk)):
            out[y, x] = out[y, x + 1]
        lone = _singles_mask(_key(out))
        for y, x in zip(*np.nonzero(lone)):
            opts = [(j, i) for j, i in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)) if 0 <= i < w and 0 <= j < h]
            cur = out[y, x].astype(np.int32)
            best = min(opts, key=lambda p: int(np.abs(out[p].astype(np.int32) - cur).sum()))
            out[y, x] = out[best]
    return out


# ---------------------------------------------------------------------------------------------
# Hand-authored charts. One character per texel, rows top->bottom in the face's own UV order.
#   0-6 fur | a-g cream | h-n dark stocking | o-u inner ear | A-G iris | P-V flame | W pupil | Z spark
#   "." transparent (cutout planes only). Faces of *_R elements mirror the *_L chart.
# ---------------------------------------------------------------------------------------------
PAINT: dict[str, str] = {}
STENCIL: dict[str, str] = {}

# Flame tongues: red tips, orange body, golden-white core rising from the root. Alpha is {0, 255}.
PAINT["tail_flame_a_L.south"] = PAINT["tail_flame_b_L.south"] = """
    ....R....
    ...RS..R.
    ...ST..SR
    ..RTS.RT.
    ..STTRST.
    .RTUUSTS.
    .STUVUTSR
    RTUVVVUTS
    STUVVVVUS
    STUVVVUTS
    RSTUVUTSR
    .RSTTTSR."""
# Expressive Cobblemon almond fox eyes: winged dark plum eyeliner, glowing golden-amber iris,
# soft cream lower lid, and consistent upper-left studio key specular on BOTH eyes (zero wall-eye!).
PAINT["eye_L.south"] = """
    44iiii
    DDWWZi
    DDWWZE
    EEWWEE
    FFGGFF
    eeeeff"""
PAINT["eye_R.south"] = """
    iiii44
    iDWWZD
    EDWWZD
    EEWWEE
    FFGGFF
    ffeeee"""
# ---- head ----
PAINT["cranium.south"] = """
    44444444444444
    44444444444444
    33333333333333
    22222333322222
    22222333322222
    22222333322222
    22222333322222
    33333333333333
    dddddddddddddd
    dddddddddddddd
    bbbbbbbbbbbbbb"""
# Side of the skull, front at the left: an original ember streak sweeps back from the eye.
PAINT["cranium.east"] = """
    55555555444
    55555444444
    44444444333
    66644444333
    44666444333
    44446663333
    dd444433322
    eedd4433222
    eeedd332222
    eeedd322222
    dddcc222111"""
PAINT["cranium.up"] = """
    44444444444444
    44455444445544
    55555555555555
    55566555566555
    55555555555555
    55555665555555
    55555555555555
    55665555556655
    55555555555555
    55555555555555
    55555555555555"""
PAINT["brow_L.south"] = """
    55555
    44444"""
PAINT["brow_L.up"] = """
    55566
    55566"""
PAINT["crest_base.south"] = """
    FFFF
    6666
    5555"""
PAINT["crest_base.up"] = """
    FFFF
    6666
    5555"""
PAINT["crest_base.east"] = """
    FFF
    666
    555"""
PAINT["crest_tip.south"] = """
    FF
    66"""
PAINT["crest_tip.up"] = """
    FF
    66
    55"""
PAINT["crest_tip.east"] = """
    FF6
    F66"""
PAINT["bridge.up"] = """
    55555
    55555
    56655
    55555
    45554
    44444"""
PAINT["cheek_L.south"] = """
    ccdddd
    eeffff
    eeeeff
    dddeee"""
PAINT["muzzle_tip.south"] = """
    eeeee
    ddddd
    ddddd"""
PAINT["jaw.south"] = """
    dkkkd
    dcccd"""
PAINT["nose.south"] = """
    lll
    jjj"""
PAINT["nose.up"] = """
    nnm
    mmm"""
PAINT["cheek_fluff_L.east"] = """
    ffeeeee
    ffffeee
    eeffeed
    eeeeddd
    ddeeddc
    dddddcc"""
# ---- ears ----
PAINT["ear_inner_L.south"] = """
    kkpp
    kqqp
    kqqp
    rqqr
    rrsr
    ssss
    ffee"""
PAINT["ear_mid_L.south"] = """
    kkkkk
    3kkk3
    33333
    44444"""
PAINT["ear_mid_L.north"] = """
    kkkkk
    lllll
    33333
    33333"""
PAINT["ear_mid_L.east"] = PAINT["ear_mid_L.west"] = """
    kkk
    kkk
    333
    444"""
PAINT["ear_fluff_L.south"] = """
    ffee
    eedd
    ddcc"""
# ---- body ----
PAINT["torso.east"] = """
    555555555555555
    555555665555555
    444455444445544
    444444444444444
    443344444334444
    444333444433344
    444444444444444
    444433444443344
    333333333333333"""
PAINT["ruff_top.south"] = """
    ddcccccdd
    eedddddee
    fffffffff
    eefffffee
    ddeeeeedd"""
PAINT["ruff_mid.south"] = """
    eefffee
    efffffe
    eefffee
    ddeeedd
    ccdddcc"""
PAINT["ruff_point.south"] = """
    effe
    effe
    dddd
    cccc"""
PAINT["ruff_side_L.east"] = """
    eeee
    fffe
    ffee
    eedd
    ddcc
    cccc"""
# ---- legs: fur tufts spill over the top of the dark stockings ----
PAINT["fl_fore_L.east"] = """
    333
    33l
    lll
    lll
    kkk
    kkk
    jjj
    jjj"""
PAINT["fl_fore_L.south"] = """
    333
    l33
    lll
    lll
    kkk
    kkk
    jjj
    jjj"""
PAINT["fl_fore_L.west"] = """
    333
    3ll
    lll
    lll
    kkk
    kkk
    jjj
    jjj"""
PAINT["fl_fore_L.north"] = """
    222
    22k
    kkk
    kkk
    kkk
    jjj
    jjj
    jjj"""
PAINT["bl_meta_L.east"] = PAINT["bl_meta_L.south"] = """
    33l
    lll
    kkk
    kkk
    jjj"""
PAINT["bl_meta_L.west"] = PAINT["bl_meta_L.north"] = """
    l33
    lll
    kkk
    kkk
    jjj"""
PAINT["bl_thigh_L.east"] = """
    4444444
    5556655
    5555555
    4444444
    3344444
    4334444
    4433444
    3333333"""
# Shoulder side: cream ruff tufts spill over the front edge.
PAINT["chest.east"] = """
    555555
    555555
    445555
    444455
    d44444
    dd4444
    d44443
    444333
    333333"""
PAINT["fl_upper_L.east"] = """
    3333
    5544
    5544
    4444
    4433
    3333"""
PAINT["fl_upper_L.south"] = """
    3333
    4455
    4455
    4444
    3344
    3333"""
PAINT["fl_paw_L.up"] = PAINT["bl_paw_L.up"] = """
    lll
    lll
    mlm
    mlm"""
PAINT["fl_paw_L.south"] = PAINT["bl_paw_L.south"] = """
    mlm
    mlm"""
PAINT["cranium.north"] = """
    44444444444444
    44445544444554
    44444444444444
    33443333344333
    33333333333333
    33333443333333
    33333333333333
    22332222222332
    22222222222222
    22222222222222
    22222222222222"""
PAINT["mantle.up"] = """
    55555555
    55566555
    55555555
    56655555
    55555665
    55555555
    55665555
    55555555
    55555555
    55555555"""
PAINT["rump.up"] = """
    44444444
    44554444
    44444554
    55444444
    44445544
    44555555
    55555555"""
# Flame-lit tapered tail apex & tip tops (warm ember glow, no pale flat candle plateau!).
PAINT["tail_point_L.up"] = """
    TTT
    TUU
    TTT"""
PAINT["tail_tip_L.up"] = """
    eeFFe
    eFFFe
    FFFFF
    eFFFe
    eeFFe"""
PAINT["tail_tip_x_L.up"] = """
    eeFF
    FFFF
    FFFF
    FFee"""

# ---- tails: strand strokes over form tone, jagged fur->ember->cream->flame transitions ----
STENCIL["tail_plume"] = """
    ......
    .++...
    .+....
    ....-.
    ...--.
    ......
    ++....
    .+..+.
    ....+.
    --..--"""
STENCIL["tail_plume_x"] = """
    ......
    ..++..
    ...++.
    --....
    --....
    ..++..
    ......
    ++..--
    ++..--"""
STENCIL["tail_bulb"] = """
    GGGGGGGG
    GG..GGG.
    G...G...
    ........
    ..++....
    ...+..--
    ++......
    .+...++.
    ......+.
    ---..---"""
STENCIL["tail_bulb_x"] = """
    GGGGGGG
    G..GG.G
    ...G...
    .......
    .++....
    ..+..-.
    .....-.
    -...++.
    ......."""
# Organic jagged fox-fur -> ember-gold -> warm cream tuft transition wrapping all 4 sides!
STENCIL["tail_tip"] = """
    cCCCC
    cCCCC
    CCGGC
    GGGGG
    FFGGF
    FFFFF"""
STENCIL["tail_tip_x"] = """
    cCCC
    cCCC
    CGGC
    GGGG
    FGGF"""
# Tapered flame-embraced tip: flame-kissed amber/gold wrapping down into warm cream!
STENCIL["tail_point"] = """
    UUU
    GUU
    cGc
    CCC"""

# Slender asymmetric ear-tip flame wisp (crossed pair around ear apex, strictly mirrored for R!)
PAINT["ear_flame_a_L.south"] = PAINT["ear_flame_b_L.east"] = PAINT["ear_flame_b_R.east"] = """
    ..R.
    .SR.
    .TS.
    STTR
    TVUS
    .TU."""


def chart(rows: str) -> np.ndarray:
    lines = rows.split()
    assert all(len(r) == len(lines[0]) for r in lines), lines
    return np.array([list(r) for r in lines])


def lookup_chart(name: str, face: str):
    key = f"{name}.{face}"
    if key in PAINT:
        return chart(PAINT[key])
    if name.endswith("_R"):
        opp = {"east": "west", "west": "east"}.get(face, face)
        mkey = f"{name[:-2]}_L.{opp}"
        if mkey in PAINT:
            return chart(PAINT[mkey])[:, ::-1]
    if face == "west" and f"{name}.east" in PAINT and not name.endswith("_L"):
        return chart(PAINT[f"{name}.east"])[:, ::-1]
    return None


# Brush stencils laid over the quiet form tone of every side face of a segment family.
#   "." form tone | "+" / "-" one chip lighter / darker | "G" / "g" ember-gold zone | "C" / "c" cream zone
# East/south faces read the stencil as written, west/north faces mirror it, *_R mirrors *_L.


def lookup_stencil(name: str, face: str):
    base = name[:-2] if name.endswith(("_L", "_R")) else name
    if base not in STENCIL or face not in ("north", "south", "east", "west"):
        return None
    S = chart(STENCIL[base])

    def left(f):
        return S if f in ("east", "south") else S[:, ::-1]

    if name.endswith("_R"):
        return left({"east": "west", "west": "east"}.get(face, face))[:, ::-1]
    return left(face)


def brush(tone: np.ndarray, st: np.ndarray, mat: str) -> np.ndarray:
    pal = PALETTES[mat]
    out = np.zeros(tone.shape + (3,), np.uint8)
    for j in range(tone.shape[0]):
        for i in range(tone.shape[1]):
            t, c = int(tone[j, i]), st[j, i]
            if c == "+":
                col = pal[min(t + 1, 6)]
            elif c == "-":
                col = pal[max(t - 1, 1)]
            elif c == "F":
                col = PALETTES["fur"][int(np.clip(t, 2, 5))]
            elif c in "Gg":
                col = PALETTES["eye"][int(np.clip(t + (0 if c == "G" else 1), 3, 5))]
            elif c == "U":
                col = PALETTES["flame"][int(np.clip(t + 1, 4, 5))]
            elif c in "Cc":
                col = PALETTES["cream"][int(np.clip(t + (0 if c == "C" else 1), 3, 6))]
            else:
                col = pal[t]
            out[j, i] = col
    return out


def ink(codes: np.ndarray) -> np.ndarray:
    h, w = codes.shape
    rgba = np.zeros((h, w, 4), np.uint8)
    for j in range(h):
        for i in range(w):
            c = codes[j, i]
            if c == ".":
                continue
            rgba[j, i, :3] = CODE[c]
            rgba[j, i, 3] = 255
    return rgba


def quiet_tone(name: str, mat: str, pts: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Quiet linear model-space form shading (integer chip index per texel)."""
    X, Y, Z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
    nx, ny, nz = (float(v) for v in n)
    if mat == "fur":
        f = 3.0 + 1.10 * ny + 0.28 * nz + 0.22 * (Y - 9.0) - 0.05 * np.abs(X)
        if name.startswith("tail_"):
            # Warm bounce from tail fire keeps Back (-Z) and undersides rich and readable.
            f = 3.55 + 0.85 * ny + 0.20 * (Y - 12.5) + 0.45 * max(0.0, -nz) + 0.35 * max(0.0, -ny)
            return np.clip(np.rint(f), 2, 5).astype(int)
        if name.startswith(("fl_", "bl_")):
            f = 2.8 + 1.0 * ny + 0.28 * nz + 0.28 * (Y - 5.0)
        return np.clip(np.rint(f), 1, 5).astype(int)
    if mat == "cream":
        f = 4.0 + 0.95 * ny + 0.32 * nz + 0.16 * (Y - 9.5)
        if name.startswith("tail_"):
            f = 4.6 + 0.70 * ny + 0.35 * max(0.0, -nz) + 0.18 * (Y - 16.0)
            return np.clip(np.rint(f), 3, 6).astype(int)
        if name.startswith(("belly", "tuck_")):
            f = 3.1 + 0.55 * ny + 0.18 * (Y - 5.8)
        return np.clip(np.rint(f), 2, 6).astype(int)
    if mat == "dark":
        f = 3.0 + 1.05 * ny + 0.30 * nz + 0.28 * (Y - 2.0)
        return np.clip(np.rint(f), 1, 5).astype(int)
    if mat == "pink":
        f = 3.0 + 0.35 * (Y - 18.0)
        return np.clip(np.rint(f), 1, 5).astype(int)
    f = 3.0 + 1.0 * ny
    return np.clip(np.rint(f), 1, 5).astype(int)


FACE_LOG: list[tuple] = []


def edge_diff(rgb: np.ndarray) -> float:
    if rgb.shape[0] < 5 or rgb.shape[1] < 5:
        return 0.0
    L = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]) / 2.55
    bm = np.ones(L.shape, bool)
    bm[1:-1, 1:-1] = False
    return float(L[1:-1, 1:-1].mean() - L[bm].mean())


class AtlasBuilder:
    def __init__(self, size: int = 512, pad: int = 2) -> None:
        self.size, self.pad = size, pad
        self.albedo = np.zeros((size, size, 4), dtype=np.uint8)
        self.cx = self.cy = pad
        self.row_h = 0

    def alloc(self, w: int, h: int):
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

    def put(self, rect, patch: np.ndarray, cutout: bool) -> None:
        x0, y0, x1, y1 = rect
        p = self.pad
        self.albedo[y0:y1, x0:x1] = patch
        if not cutout:
            self.albedo[y0 - p:y1 + p, x0 - p:x1 + p] = np.pad(patch, ((p, p), (p, p), (0, 0)), mode="edge")


class ModelBuilder:
    def __init__(self, ppu: float = 2.0) -> None:
        self.ppu = ppu
        self.atlas = AtlasBuilder()
        self.elements: list[dict[str, Any]] = []
        self.groups: dict[str, dict[str, Any]] = {}
        self.group_order: list[str] = []
        self.group_parent: dict[str, str | None] = {}

    def add_group(self, name, origin, parent=None) -> str:
        g_uid = uid(f"grp.{name}")
        self.groups[name] = {"name": name, "origin": [r4(x) for x in origin], "rotation": [0, 0, 0],
                             "uuid": g_uid, "children": [], "export": True, "visibility": True}
        self.group_order.append(name)
        self.group_parent[name] = parent
        return g_uid

    def _px(self, bb: float) -> int:
        return max(2, int(round(bb * self.ppu)))

    def cube(self, name, group, frm, to, mat, origin, rot=(0, 0, 0), cutout=None, face_mats=None):
        f = [r4(min(frm[i], to[i])) for i in range(3)]
        t = [r4(max(frm[i], to[i])) for i in range(3)]
        dims = [t[i] - f[i] for i in range(3)]
        orig = [r4(x) for x in origin]
        rvec = [r4(x) for x in rot]
        face_dims = {"north": (0, 1), "south": (0, 1), "east": (2, 1), "west": (2, 1), "up": (0, 2), "down": (0, 2)}
        faces = {}
        for fn, (au, av) in face_dims.items():
            if cutout == "z" and fn != "south":
                continue
            if cutout == "x" and fn != "east":
                continue
            uw, vh = self._px(dims[au]), self._px(dims[av])
            rect = self.atlas.alloc(uw, vh)
            pts, normal = project_face_world(f, t, orig, rvec, fn, uw, vh)
            fmat = (face_mats or {}).get(fn, mat)
            codes = lookup_chart(name, fn)
            authored = codes is not None
            st = None
            if authored:
                assert codes.shape == (vh, uw), f"{name}.{fn} chart {codes.shape} != {(vh, uw)}"
                patch = ink(codes)
            else:
                assert not cutout, f"cutout {name} needs a chart"
                tone = quiet_tone(name, fmat, pts, normal)
                patch = np.zeros((vh, uw, 4), np.uint8)
                st = lookup_stencil(name, fn)
                if st is not None:
                    assert st.shape == (vh, uw), f"{name}.{fn} stencil {st.shape} != {(vh, uw)}"
                    patch[:, :, :3] = brush(tone, st, fmat)
                else:
                    patch[:, :, :3] = np.array(PALETTES[fmat], np.uint8)[tone]
                patch[:, :, 3] = 255
            pre = (0, 0)
            if not cutout:
                k0 = _key(patch[:, :, :3])
                pre = (int(_singles_mask(k0).sum()) if min(uw, vh) >= 2 else 0, int(_checker_mask(k0).sum()))
                patch[:, :, :3] = cluster_rgb(patch[:, :, :3])
            self.atlas.put(rect, patch, bool(cutout))
            tag = "chart" if authored else ("brush" if st is not None else "quiet")
            FACE_LOG.append((name, fn, uw, vh, tag, pre, round(edge_diff(patch[:, :, :3]), 1)))
            faces[fn] = {"uv": list(rect), "texture": 0}
        el = {"name": name, "type": "cube", "box_uv": False, "rescale": False, "from": f, "to": t,
              "origin": orig, "rotation": rvec, "faces": faces, "uuid": uid(f"el.{name}")}
        self.elements.append(el)
        self.groups[group]["children"].append(el["uuid"])

    # Centred block (pivot defaults to its own centre).
    def box(self, name, group, center, size, mat, rot=(0, 0, 0), origin=None, **kw):
        lo = [c - s / 2 for c, s in zip(center, size)]
        hi = [c + s / 2 for c, s in zip(center, size)]
        self.cube(name, group, lo, hi, mat, origin if origin is not None else center, rot, **kw)

    # Bevel located by the centre of its exposed face; local +Y (side=+1) or -Y (side=-1) is the
    # exposed normal and the bulk of the block sinks into the neighbouring core.
    def slope(self, name, group, point, size, mat, rot, side=1, **kw):
        n = euler_zyx_mat(rot) @ np.array([0.0, 1.0, 0.0])
        c = [p - side * k * size[1] / 2 for p, k in zip(point, n)]
        self.box(name, group, c, size, mat, rot, **kw)

    # Block spanning two axis points (local +Y runs p0 -> p1), cross-section w (X) by d (Z),
    # optionally twisted about its own axis (45 deg companions give an octagonal plume).
    def seg(self, name, group, p0, p1, w, d, mat, ext=0.0, twist=0.0, **kw):
        v = np.array(p1, float) - np.array(p0, float)
        L = float(np.linalg.norm(v))
        dx, dy, dz = v / L
        rx = math.degrees(math.asin(dz))
        rz = math.degrees(math.atan2(-dx, dy))
        R = euler_zyx_mat((rx, 0.0, rz)) @ euler_zyx_mat((0.0, twist, 0.0))
        ry = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
        rx = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        rz = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        c = (np.array(p0, float) + np.array(p1, float)) / 2
        self.box(name, group, list(c), (w, L + 2 * ext, d), mat, (rx, ry, rz), **kw)

    def outliner(self):
        nodes = {n: {**g, "children": list(g["children"])} for n, g in self.groups.items()}
        roots = []
        for n in self.group_order:
            p = self.group_parent[n]
            (roots if p is None else nodes[p]["children"]).append(nodes[n])
        return roots


def mirror_pt(p):
    return [-p[0], p[1], p[2]]


def build_geometry(mb: ModelBuilder) -> dict[str, str]:
    G = {}
    G["root"] = mb.add_group("root", [0, 0, 0])
    G["body"] = mb.add_group("body", [0, 8.0, 0], "root")
    G["neck"] = mb.add_group("neck", [0, 10.4, 3.6], "body")
    G["head"] = mb.add_group("head", [0, 12.4, 5.0], "neck")
    for s, k in ((1, "L"), (-1, "R")):
        G[f"ear_{k}"] = mb.add_group(f"ear_{k}", [s * 2.3, 16.9, 5.2], "head")
        G[f"leg_F{k}"] = mb.add_group(f"leg_F{k}", [s * 1.75, 7.6, 2.4], "body")
        G[f"leg_B{k}"] = mb.add_group(f"leg_B{k}", [s * 2.0, 7.8, -3.3], "body")
    tail_pts = [(0.85, 8.6, -4.3), (1.85, 9.9, -7.2), (3.00, 12.6, -9.8), (3.65, 16.0, -11.3),
                (3.80, 18.2, -11.0), (3.62, 19.8, -10.35)]
    for s, k in ((1, "L"), (-1, "R")):
        P = [[s * p[0], p[1], p[2]] for p in tail_pts]
        G[f"tail_{k}1"] = mb.add_group(f"tail_{k}1", P[0], "body")
        G[f"tail_{k}2"] = mb.add_group(f"tail_{k}2", P[1], f"tail_{k}1")
        G[f"tail_{k}3"] = mb.add_group(f"tail_{k}3", P[3], f"tail_{k}2")

    # ---- body: sleek fox torso, anchored chest, flush sunk bevels (zero fender overhang!) ----
    mb.box("torso", "body", (0, 7.9, -0.8), (5.0, 4.4, 7.4), "fur")
    mb.box("chest", "body", (0, 8.35, 2.35), (5.4, 4.6, 3.2), "fur", rot=(-8, 0, 0))
    mb.slope("mantle", "body", (0, 10.35, 0.2), (3.8, 1.2, 5.2), "fur", (-3, 0, 0))
    mb.slope("rump", "body", (0, 9.2, -4.6), (4.2, 1.4, 3.4), "fur", (-44, 0, 0))
    mb.box("belly", "body", (0, 5.95, -0.6), (3.8, 1.1, 6.2), "cream")
    mb.box("neck_core", "neck", (0, 10.7, 4.0), (3.45, 3.2, 3.0), "fur", rot=(-25, 0, 0))
    for s, k in ((1, "L"), (-1, "R")):
        # Strictly tucked flush inside chest (2.70) / torso (2.50) and bridging waist smoothly!
        mb.slope(f"shoulder_{k}", "body", (s * 1.95, 10.05, 1.55), (1.4, 1.3, 3.6), "fur", (0, 0, -40 * s))
        mb.slope(f"hip_{k}", "body", (s * 1.90, 9.95, -2.25), (1.4, 1.3, 4.2), "fur", (0, 0, -40 * s))
        mb.slope(f"tuck_{k}", "body", (s * 1.92, 5.90, -0.6), (1.15, 1.1, 5.6), "cream", (0, 0, 32 * s), side=-1)

    # ---- layered chest ruff ----
    mb.box("ruff_top", "body", (0, 10.3, 4.8), (4.4, 2.6, 2.4), "cream", rot=(15, 0, 0))
    mb.box("ruff_mid", "body", (0, 8.6, 4.8), (3.6, 2.4, 2.2), "cream", rot=(6, 0, 0))
    mb.box("ruff_point", "body", (0, 7.1, 4.45), (2.2, 2.0, 1.8), "cream", rot=(-10, 0, 0))
    for s, k in ((1, "L"), (-1, "R")):
        mb.box(f"ruff_side_{k}", "body", (s * 1.75, 9.6, 4.55), (1.4, 2.8, 2.2), "cream", rot=(0, 16 * s, 10 * s))

    # ---- head: cranium + bevelled crown, forehead crest, stepped eye sockets, tapered muzzle ----
    mb.box("cranium", "head", (0, 14.6, 6.0), (7.0, 5.5, 5.5), "fur")
    mb.slope("crown_front", "head", (0, 17.15, 7.75), (5.4, 1.1, 1.8), "fur", (34, 0, 0))
    mb.slope("crown_back", "head", (0, 17.15, 4.25), (5.4, 1.1, 1.8), "fur", (-34, 0, 0))
    mb.box("crest_base", "head", (0, 17.55, 7.2), (1.8, 1.4, 1.6), "fur", rot=(-28, 0, 0))
    mb.box("crest_tip", "head", (0, 18.25, 6.2), (1.1, 1.1, 1.5), "fur", rot=(-44, 0, 0))
    mb.slope("bridge", "head", (0, 14.0, 10.0), (2.6, 1.0, 2.8), "fur", (14, 0, 0))
    mb.box("muzzle", "head", (0, 12.85, 9.9), (3.2, 1.8, 2.4), "cream")
    mb.box("muzzle_tip", "head", (0, 12.75, 11.6), (2.3, 1.5, 1.4), "cream")
    mb.box("nose", "head", (0, 13.15, 12.15), (1.3, 1.0, 1.0), "dark")
    mb.box("jaw", "head", (0, 11.9, 10.1), (2.4, 1.0, 2.6), "cream")
    for s, k in ((1, "L"), (-1, "R")):
        mb.slope(f"temple_{k}", "head", (s * 3.22, 16.9, 6.0), (1.15, 1.15, 4.6), "fur", (0, 0, -40 * s))
        mb.box(f"brow_{k}", "head", (s * 1.88, 16.75, 8.55), (2.6, 1.0, 1.0), "fur", rot=(6, 0, 2 * s))
        mb.box(f"eye_{k}", "head", (s * 1.78, 15.0, 8.55), (3.0, 2.8, 1.0), "eye")
        mb.box(f"cheek_{k}", "head", (s * 1.85, 13.0, 8.95), (3.2, 1.9, 1.3), "cream", rot=(0, 18 * s, 0))
        mb.box(f"cheek_fluff_{k}", "head", (s * 3.6, 12.9, 6.3), (1.6, 2.8, 3.6), "cream", rot=(0, 12 * s, 16 * s))
        mb.box(f"cheek_spike_{k}", "head", (s * 4.3, 12.1, 5.0), (1.3, 1.3, 2.4), "cream", rot=(0, -30 * s, 25 * s))

    # ---- ears: tapered stack per side, flush inner hollow, cream fluff, crossed tip flame wisps ----
    for s, k in ((1, "L"), (-1, "R")):
        g, piv, tilt = f"ear_{k}", [s * 2.3, 16.9, 5.2], (0, 0, -17 * s)
        mb.box(f"ear_base_{k}", g, (s * 2.5, 18.3, 5.2), (3.4, 2.8, 1.7), "fur", tilt, origin=piv)
        mb.box(f"ear_mid_{k}", g, (s * 2.5, 20.5, 5.1), (2.4, 2.0, 1.4), "fur", tilt, origin=piv)
        mb.box(f"ear_tip_{k}", g, (s * 2.5, 22.05, 5.0), (1.4, 1.6, 1.1), "dark", tilt, origin=piv)
        mb.box(f"ear_apex_{k}", g, (s * 2.5, 22.95, 5.02), (1.0, 1.0, 1.0), "dark", tilt, origin=piv)
        mb.box(f"ear_inner_{k}", g, (s * 2.5, 19.2, 5.58), (2.2, 3.6, 1.0), "pink", tilt, origin=piv)
        mb.box(f"ear_fluff_{k}", g, (s * 2.46, 17.9, 5.95), (1.94, 1.4, 1.0), "cream", tilt, origin=piv)
        # Crossed slender flame wisps anchored directly on the ear apex in ear local space!
        mb.box(f"ear_flame_a_{k}", g, (s * 2.5, 23.6, 5.02), (2.0, 3.0, 0.0), "flame", tilt, origin=piv, cutout="z")
        mb.box(f"ear_flame_b_{k}", g, (s * 2.5, 23.6, 5.02), (0.0, 3.0, 2.0), "flame", tilt, origin=piv, cutout="x")

    # ---- legs ----
    for s, k in ((1, "L"), (-1, "R")):
        g = f"leg_F{k}"
        mb.box(f"fl_upper_{k}", g, (s * 1.82, 6.5, 2.45), (1.9, 2.8, 2.2), "fur", rot=(-6, 0, 0))
        mb.box(f"fl_fore_{k}", g, (s * 1.78, 3.1, 2.7), (1.4, 4.0, 1.5), "dark")
        mb.box(f"fl_paw_{k}", g, (s * 1.78, 0.6, 3.0), (1.7, 1.2, 2.15), "dark")
        g = f"leg_B{k}"
        mb.box(f"bl_thigh_{k}", g, (s * 1.92, 6.7, -3.2), (2.0, 3.8, 3.4), "fur", rot=(-12, 0, 0))
        mb.box(f"bl_shank_{k}", g, (s * 2.0, 4.1, -4.35), (1.4, 2.6, 1.5), "fur", rot=(28, 0, 0))
        mb.box(f"bl_meta_{k}", g, (s * 2.0, 1.75, -4.75), (1.3, 2.3, 1.3), "dark", rot=(-4, 0, 0))
        mb.box(f"bl_paw_{k}", g, (s * 2.0, 0.6, -4.4), (1.7, 1.2, 2.15), "dark")

    # ---- twin teardrop S-curved tails with tapered flame-embraced points ----
    for s, k in ((1, "L"), (-1, "R")):
        P = [[s * p[0], p[1], p[2]] for p in tail_pts]
        g1, g2, g3 = f"tail_{k}1", f"tail_{k}2", f"tail_{k}3"
        mb.seg(f"tail_root_{k}", g1, P[0], P[1], 2.3, 2.3, "fur", ext=0.4)
        mb.seg(f"tail_plume_{k}", g2, P[1], P[2], 3.2, 3.2, "fur", ext=0.5)
        mb.seg(f"tail_plume_x_{k}", g2, P[1], P[2], 2.75, 2.75, "fur", ext=0.3, twist=45 * s)
        mb.seg(f"tail_bulb_{k}", g2, P[2], P[3], 3.9, 3.9, "fur", ext=0.5)
        mb.seg(f"tail_bulb_x_{k}", g2, P[2], P[3], 3.4, 3.4, "fur", ext=0.4, twist=45 * s)
        mb.seg(f"tail_tip_{k}", g3, P[3], P[4], 2.65, 2.65, "cream", ext=0.35)
        mb.seg(f"tail_tip_x_{k}", g3, P[3], P[4], 2.25, 2.25, "cream", ext=0.25, twist=45 * s)
        mb.seg(f"tail_point_{k}", g3, P[4], P[5], 1.45, 1.45, "cream", ext=0.25)
        fc = [P[5][0], P[5][1] + 0.65, P[5][2] + 0.05]
        mb.box(f"tail_flame_a_{k}", g3, fc, (4.5, 5.8, 0.0), "flame", rot=(0, 45 * s, 0), cutout="z")
        mb.box(f"tail_flame_b_{k}", g3, fc, (4.5, 5.8, 0.0), "flame", rot=(0, -45 * s, 0), cutout="z")
    return G


def kf(t, rx, ry, rz):
    return {"channel": "rotation", "time": r4(t), "interpolation": "linear",
            "data_points": [{"x": str(r4(rx)), "y": str(r4(ry)), "z": str(r4(rz))}]}


def track(G, name, keys):
    return G[name], {"name": name, "type": "bone", "keyframes": [kf(*k) for k in keys]}


def build_animations(G):
    idle = dict([
        track(G, "body", [(0, 0, 0, 0), (1.2, -1.5, 0, 0), (2.4, 0, 0, 0)]),
        track(G, "head", [(0, 0, 0, 0), (0.8, 3, 5, 4), (1.6, -2, -3, -2), (2.4, 0, 0, 0)]),
        track(G, "ear_L", [(0, 0, 0, 0), (0.5, 0, 0, -8), (0.8, 0, 0, 0), (2.4, 0, 0, 0)]),
        track(G, "ear_R", [(0, 0, 0, 0), (1.5, 0, 0, 7), (1.8, 0, 0, 0), (2.4, 0, 0, 0)]),
        track(G, "tail_L1", [(0, 0, -6, 0), (1.2, 4, 6, 0), (2.4, 0, -6, 0)]),
        track(G, "tail_L2", [(0, 0, -8, 0), (1.2, 5, 8, 0), (2.4, 0, -8, 0)]),
        track(G, "tail_L3", [(0, 0, -6, 0), (1.2, 4, 7, 0), (2.4, 0, -6, 0)]),
        track(G, "tail_R1", [(0, 0, 6, 0), (1.2, -4, -6, 0), (2.4, 0, 6, 0)]),
        track(G, "tail_R2", [(0, 0, 8, 0), (1.2, -5, -8, 0), (2.4, 0, 8, 0)]),
        track(G, "tail_R3", [(0, 0, 6, 0), (1.2, -4, -7, 0), (2.4, 0, 6, 0)]),
    ])
    trot = dict([
        track(G, "leg_FL", [(0, -24, 0, 0), (0.6, 24, 0, 0), (1.2, -24, 0, 0)]),
        track(G, "leg_BR", [(0, -20, 0, 0), (0.6, 20, 0, 0), (1.2, -20, 0, 0)]),
        track(G, "leg_FR", [(0, 24, 0, 0), (0.6, -24, 0, 0), (1.2, 24, 0, 0)]),
        track(G, "leg_BL", [(0, 20, 0, 0), (0.6, -20, 0, 0), (1.2, 20, 0, 0)]),
        track(G, "body", [(0, 2, 0, 0), (0.3, -2, 0, 0), (0.6, 2, 0, 0), (0.9, -2, 0, 0), (1.2, 2, 0, 0)]),
        track(G, "head", [(0, -2, 0, 0), (0.3, 2, 0, 0), (0.6, -2, 0, 0), (0.9, 2, 0, 0), (1.2, -2, 0, 0)]),
        track(G, "tail_L1", [(0, -6, 4, 0), (0.6, 4, -4, 0), (1.2, -6, 4, 0)]),
        track(G, "tail_L2", [(0, -4, 6, 0), (0.6, 6, -6, 0), (1.2, -4, 6, 0)]),
        track(G, "tail_R1", [(0, -6, -4, 0), (0.6, 4, 4, 0), (1.2, -6, -4, 0)]),
        track(G, "tail_R2", [(0, -4, -6, 0), (0.6, 6, 6, 0), (1.2, -4, -6, 0)]),
    ])
    return [
        {"uuid": uid("anim.idle"), "name": "idle", "loop": "loop", "length": 2.4, "animators": idle},
        {"uuid": uid("anim.trot"), "name": "trot", "loop": "loop", "length": 1.2, "animators": trot},
    ]


def build_ember_kitsune(out_dir: Path, dump: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    mb = ModelBuilder(ppu=2.0)
    G = build_geometry(mb)
    if dump:
        for n, fn, w, h, tag, pre, ed in FACE_LOG:
            flag = "!!" if (pre != (0, 0) and tag == "chart") or abs(ed) > 7.5 else "  "
            if tag != "quiet" or flag == "!!":
                print(f"{flag} {tag} {n}.{fn} {w}x{h} pre={pre} edge={ed}")
    info = PngImagePlugin.PngInfo()
    info.add(b"sRGB", bytes([0]))
    Image.fromarray(mb.atlas.albedo).save(tex_dir / "albedo.png", format="PNG", pnginfo=info, optimize=True)
    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": "ember_kitsune",
        "resolution": {"width": 512, "height": 512},
        "elements": mb.elements,
        "groups": [mb.groups[n] for n in mb.group_order],
        "outliner": mb.outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": build_animations(G),
    }
    bb_path = out_dir / "ember_kitsune.bbmodel"
    bb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[ember_kitsune v5] wrote {bb_path} (elements={len(mb.elements)}, groups={len(mb.group_order)}, 512x512)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dump-faces", action="store_true")
    args = ap.parse_args()
    build_ember_kitsune(args.out_dir, args.dump_faces)


if __name__ == "__main__":
    main()
