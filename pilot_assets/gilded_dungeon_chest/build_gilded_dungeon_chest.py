#!/usr/bin/env python3
"""Standalone generator for Pilot #5 (v5 Hero Craft): `gilded_dungeon_chest` (MC Dungeons interactive prop).

v5 re-sculpt and re-paint (target 9.5+):
  Geometry
  - Stepped two-tier iron feet, two-step chamfered oak plinth molding, recessed middle plank course on
    the front and back walls (real geometric seam steps), 16 riveted iron corner brackets.
  - Split forged rear hinge barrels (base leaf + lid leaf share one axis), beveled ring boss + staple,
    thick open-hole 4-bar carry rings.
  - Stepped heraldic escutcheon: gilded crest, riveted gold plate, 45 deg ruby bezel + raised facet table,
    hinged keyhole tongue with a pointed shield foot.
  - Interior: tufted crimson velvet walls and lid ceiling, five coin clusters cresting above the rim,
    2-tier ruby, emerald, gilded goblet with wine, sealed scroll on oak rollers. Everything clears
    `lid_gable_fill` when closed.
  Texture (albedo_only, 512x512, uniform 2.0 px/BB)
  - No trigonometric noise fields and no random scatter anywhere. Every face is painted from
    hand-authored index charts (grain strings, coin tile, tufting tile, drape string, lock and
    bracket charts) sampled in model space, plus quiet linear form shading (world-Y macro + face normal).
  - Plank seams, butt joints and knots are placed at authored world coordinates, so courses run
    continuously across neighbouring cubes. Strap/pillar contact AO is exactly mirror-symmetric in X.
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

PPU = 1.98


def r4(v: float) -> float:
    x = round(float(v), 4)
    return 0.0 if x == -0.0 else x


def uid(s: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.gilded_dungeon_chest.v5.{s}"))


def parse_palette(hex_str: str) -> np.ndarray:
    return np.array([tuple(bytes.fromhex(c)) for c in hex_str.split()], dtype=np.uint8)


# Seven-chip hue-shifted ramps: shadows lean cool/violet, lights lean warm. No lemon gold, no blue PVC iron.
PAL = {
    "oak":     parse_palette("2f1d18 4a2c21 623b27 7a4b2f 905c38 a66f43 bb8854"),
    "iron":    parse_palette("131419 1c1d24 272932 343742 444955 596070 6f7889"),
    "gold":    parse_palette("2e1d16 4a2e1b 654321 805a2a 9c7334 b68c45 cfa65e"),
    "ruby":    parse_palette("450c1e 6b132b 961c36 bf2742 de4056 f06a78 fa9ba4"),
    "emerald": parse_palette("0b2b22 104233 175c40 1f7a4c 2f9a5a 52bb73 8fd99a"),
    "parch":   parse_palette("6e5446 8a6f58 a58a6c c0a582 d2bb98 e0cba8 eadbb9"),
    "velvet":  parse_palette("290b17 3f1123 571930 70233d 8a304d a3415e bc5672"),
}

# ---------------------------------------------------------------------------------------------
# Hand-authored charts (read left->right, top->bottom; digits are ramp indices)
# ---------------------------------------------------------------------------------------------
# Wood fibre strings: sparse long fibres. Light fibres ride under the lit plank edge, dark fibres sink
# into the lower half of each board. '.' leaves the quiet board colour untouched.
GRAIN_LIGHT = (
    "......++++++.................+++++..............",
    "..................+++++++..........++++.........",
    "....+++++...................................++++",
    "...............++++++++..........+++............",
)
GRAIN_DARK = (
    "...---------..............------------..........",
    "-----..............-----------...........-------",
    ".............---------.......-----..............",
    "......------------.................---------....",
)
# Overlapping antique coins, lit top-left rims, dark crevices (24 x 16, wraps).
COIN_TILE = (
    "132112114311321325143132",
    "354354365436654654543654",
    "132662653254436536621652",
    "116656543543265466546543",
    "154465326626513544651366",
    "443654366565435436543665",
    "526532664653265266325446",
    "435436656543654665454365",
    "213265454326636543652663",
    "111654543266565436546654",
    "466136521654543266365435",
    "325465436545432665654354",
    "143653266365216645432652",
    "116543665654366554326543",
    "165325446632654652166365",
    "354354366546546543665654",
)
# Diamond button tufting (10 x 8, wraps): 0/1 buttons, 2 creases, 4-5 lit pillow crowns.
TUFT_TILE = (
    "0034454433",
    "1123343323",
    "4332232233",
    "4433121334",
    "5443300344",
    "4332311233",
    "3223343322",
    "2133444331",
)
# Vertical velvet drape: ridge / valley values along the hanging direction (40, wraps).
DRAPE = "2334555443322123345554332112334554433221"

# Riveted corner-bracket plate (4 x 4), ring back-plate (7 x 5), iron ramp (gold rivet on bracket via 'g').
BRACKET = ("4443", "3gg2", "3112", "2211")
RING_PLATE = ("5544455", "6633366", "3333333", "6633366", "2221122")
# Escutcheon charts (gold ramp unless noted).
LOCK_TIP = ("555444", "440033", "330022", "322211")                # keyhole tongue, 6 x 4
LOCK_TOP = ("55666655", "33444433", "22333322")                    # gold plate, 8 x 3
LOCK_CREST = ("665566", "443344")                                  # stepped crest, 6 x 2
RUBY_GEM = ("665", "655", "444")                                   # ruby ramp, 3 x 3
RUBY_TABLE = ("66", "55")                                          # ruby ramp, 2 x 2
SCROLL_END = ("5554", "5224", "5224", "4433")                      # parchment ramp, 4 x 4
WINE_CUP = ("5554", "5aa4", "5bb4", "4433")                        # gold ramp, a/b = ruby 1/2

# World-space plank layout. Vertical faces use world Y, up faces use world Z.
V_SEAMS = (5.05, 7.15, 14.55)
V_ALL = (-1.0, 3.0, 5.05, 7.15, 9.25, 10.2, 12.62, 14.55, 18.5)
U_SEAMS = (-1.15, 1.15)
U_ALL = (-9.0, -3.44, -1.15, 1.15, 3.44, 9.0)
# Butt joints {(orientation, plank id): [along-axis world positions]}
JOINTS = {
    ("S", 6): [-1.6], ("S", 5): [2.4, -6.9], ("S", 4): [-0.6, 6.8], ("S", 2): [6.6, -7.1],
    ("S", 1): [-1.3, 6.9], ("S", 0): [2.1, -6.6],
    ("N", 6): [1.9], ("N", 5): [-2.3, 6.9], ("N", 4): [0.8, -6.8], ("N", 2): [-6.6, 7.0],
    ("N", 1): [1.4, -6.9], ("N", 0): [-2.2, 6.5],
    ("E", 6): [-0.6], ("E", 5): [2.6], ("E", 4): [-2.4], ("E", 2): [1.2], ("E", 1): [-2.0], ("E", 0): [0.9],
    ("W", 6): [-0.6], ("W", 5): [2.6], ("W", 4): [-2.4], ("W", 2): [1.2], ("W", 1): [-2.0], ("W", 0): [0.9],
    ("U", 1): [-2.6, 6.6], ("U", 2): [2.9, -6.7], ("U", 3): [-0.7, 6.9],
}
# Knots {orientation: [(along, across)]}, stamped once where they land on a face.
KNOTS = {
    "S": [(-2.6, 8.2), (6.8, 11.4), (1.8, 15.2)],
    "N": [(1.8, 6.1), (-6.8, 11.4), (-1.3, 15.4)],
    "E": [(2.6, 4.0), (-2.6, 8.2)],
    "W": [(2.6, 4.0), (-2.6, 8.2)],
    "U": [(-2.0, 0.1)],
}
KNOT = (".mm.", "mddm")
SLASH_Y = (6.8, 14.4)

FACE_QUADS = {
    "south": ((0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)),
    "north": ((1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)),
    "east":  ((1, 1, 1), (1, 1, 0), (1, 0, 0), (1, 0, 1)),
    "west":  ((0, 1, 0), (0, 1, 1), (0, 0, 1), (0, 0, 0)),
    "up":    ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
    "down":  ((0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)),
}


def chart(rows: tuple[str, ...]) -> np.ndarray:
    return np.array([[int(ch) for ch in row] for row in rows], dtype=np.int16)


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


def project_face_world(frm, to, orig, rot, face_name, w, h):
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


# ---------------------------------------------------------------------------------------------
# Pixel hygiene (merge stray checkers / orphan texels into their closest neighbour)
# ---------------------------------------------------------------------------------------------
def _checker(a):
    p, q, r, s = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    return (p == s) & (q == r) & (p != q)


def _singles(a):
    solo = np.ones(a.shape, bool)
    for ax in (0, 1):
        b, m = a.swapaxes(0, ax), solo.swapaxes(0, ax)
        u = b[1:] != b[:-1]
        m[:-1] &= u
        m[1:] &= u
    if a.size == 1:
        solo[:] = False
    return solo


def _key(rgb):
    return (rgb[:, :, 0].astype(np.int32) << 16) | (rgb[:, :, 1].astype(np.int32) << 8) | rgb[:, :, 2].astype(np.int32)


def cluster_rgb(rgb: np.ndarray) -> np.ndarray:
    out = rgb.copy()
    h, w = out.shape[:2]
    if h < 2 or w < 2:
        return out
    for _ in range(24):
        key = _key(out)
        chk = _checker(key)
        lone = _singles(key)
        if not chk.any() and not lone.any():
            return out
        for y, x in zip(*np.nonzero(chk)):
            out[y, x] = out[y, x + 1]
        key = _key(out)
        lone = _singles(key)
        for y, x in zip(*np.nonzero(lone)):
            opts = [(j, i) for j, i in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)) if 0 <= i < w and 0 <= j < h]
            cur = out[y, x].astype(np.int32)
            best = min(opts, key=lambda p: int(np.abs(out[p].astype(np.int32) - cur).sum()))
            out[y, x] = out[best]
    return out


# ---------------------------------------------------------------------------------------------
# Quiet linear form shading
# ---------------------------------------------------------------------------------------------
def face_light(n: np.ndarray) -> float:
    nx, ny, nz = [float(c) for c in n]
    return 0.62 * max(ny, 0.0) - 0.95 * max(-ny, 0.0) + 0.16 * max(nz, 0.0) - 0.30 * max(-nz, 0.0) - 0.10 * abs(nx)


def macro(Y: np.ndarray) -> np.ndarray:
    return np.clip((Y - 9.0) / 8.0, -1.0, 1.0)


def orient(n: np.ndarray) -> str:
    ax = int(np.argmax(np.abs(n)))
    if ax == 1:
        return "U" if n[1] > 0 else "D"
    if ax == 2:
        return "S" if n[2] > 0 else "N"
    return "E" if n[0] > 0 else "W"


def along_across(pts: np.ndarray, o: str) -> tuple[np.ndarray, np.ndarray]:
    if o in ("U", "D"):
        return pts[:, :, 0], pts[:, :, 2]
    if o in ("S", "N"):
        return pts[:, :, 0], pts[:, :, 1]
    return pts[:, :, 2], pts[:, :, 1]


def row_of(c_rows: np.ndarray, value: float) -> int | None:
    """Index of the texel row whose world span contains `value` (None if outside the face)."""
    h = len(c_rows)
    if h == 1:
        return None
    dc = (c_rows[0] - c_rows[-1]) / (h - 1)
    lo = c_rows - abs(dc) / 2.0
    hi = c_rows + abs(dc) / 2.0
    hit = np.nonzero((value >= lo) & (value < hi))[0]
    return int(hit[0]) if len(hit) else None


def plank_rows(c_rows: np.ndarray, vertical: bool) -> tuple[set[int], set[int], np.ndarray, np.ndarray]:
    """Seam rows, lit edge rows, plank id per row, texel depth into plank per row (all from world c)."""
    seams, lits = set(), set()
    h = len(c_rows)
    s = 1.0 if (h > 1 and c_rows[0] > c_rows[-1]) else -1.0
    for b in (V_SEAMS if vertical else U_SEAMS):
        rs = row_of(c_rows, b + s * 0.01)
        rl = row_of(c_rows, b - s * 0.01)
        if rs is not None:
            seams.add(rs)
        if rl is not None:
            lits.add(rl)
    bounds = np.array(V_ALL if vertical else U_ALL)
    if vertical:
        pid = np.array([int((bounds > c).sum()) for c in c_rows])
        ref = np.array([bounds[bounds > c].min() for c in c_rows])
    else:
        pid = np.array([int((bounds < c).sum()) for c in c_rows])
        ref = np.array([bounds[bounds < c].max() for c in c_rows])
    depth = np.floor(np.abs(ref - c_rows) * PPU).astype(int)
    return seams, lits, pid, depth


# ---------------------------------------------------------------------------------------------
# Material painters (return ramp indices or RGB)
# ---------------------------------------------------------------------------------------------
def paint_oak(pts: np.ndarray, n: np.ndarray, w: int, h: int, plain: bool = False) -> np.ndarray:
    o = orient(n)
    Y = pts[:, :, 1]
    a, c = along_across(pts, o)
    t = 3.35 + 1.0 * macro(Y) + face_light(n)
    if o == "D":
        return np.full((h, w), 1, np.int16)
    base = np.rint(t).astype(np.int16)
    tone = base.copy()
    if plain:
        tone[0, :] += 1
        return np.clip(tone, 0, 6)
    vertical = o != "U"
    c_rows = c.mean(axis=1)
    seams, lits, pid, depth = plank_rows(c_rows, vertical)
    o_shift = {"S": 0, "N": 13, "E": 5, "W": 5, "U": 19}[o]
    o_idx = {"S": 0, "N": 1, "E": 2, "W": 2, "U": 3}[o]
    col = np.floor(a * PPU + 0.5).astype(int)
    for r in range(h):
        dp = int(depth[r])
        if dp == 0:
            continue
        if dp == 1:
            g, sh = GRAIN_LIGHT[(pid[r] + o_idx) % 4], 0
        else:
            g, sh = GRAIN_DARK[(pid[r] * 3 + o_idx + (dp > 2)) % 4], 5 * (dp - 2)
        for x in range(w):
            ch = g[(col[r, x] + pid[r] * 7 + o_shift + sh) % len(g)]
            tone[r, x] += 1 if ch == "+" else (-1 if ch == "-" else 0)
    # Butt joints: subtle dark groove (1 step darker on standard rows, 2 steps on deep mid-row), calm right lip
    for r in range(h):
        if r in seams:
            continue
        for aj in JOINTS.get((o, int(pid[r])), []):
            xs = np.nonzero(np.abs(a[r] - aj) <= 0.5 / PPU)[0]
            for x in xs[:1]:
                tone[r, x] = base[r, x] - 1
                if x + 1 < w and r not in lits:
                    tone[r, x + 1] = min(base[r, x + 1] + 1, tone[r, x + 1] + 1)
    # Compact oak knots at authored world positions
    for ka, kc in KNOTS.get(o, []):
        d = np.abs(a - ka) + np.abs(c - kc)
        r0, x0 = np.unravel_index(int(np.argmin(d)), d.shape)
        if d[r0, x0] > 0.6 / PPU or r0 in seams:
            continue
        for j, row in enumerate(KNOT):
            for i, mk in enumerate(row):
                rr, xx = r0 + j, x0 - 2 + i
                if mk == "." or not (0 <= rr < h and 0 <= xx < w) or rr in seams or rr in lits:
                    continue
                tone[rr, xx] = base[rr, xx] + {"d": -2, "m": -1}[mk]
    # Mirror-exact contact AO beside straps, pillars and lid bands
    ax = np.abs(a)
    if o in ("S", "N", "U"):
        lid = Y > 10.2
        ao = ((ax >= 3.52) & (ax < 3.98)) | ((ax > 5.42) & (ax <= 5.88))
        ao |= (~lid) & (ax >= 7.44) & (ax < 7.90)
        ao |= lid & (ax >= 7.69) & (ax < 8.15)
    else:
        ao = (ax >= 4.94) & (ax < 5.40) & (Y < 10.2)
        ao |= (ax >= 1.70) & (ax < 2.16) & (Y > 5.0) & (Y < 7.8)
    tone[ao] -= 1
    for r in seams:
        tone[r, :] = base[r, :] - 2
    for r in lits:
        if r not in seams:
            tone[r, :] = np.maximum(tone[r, :], base[r, :] + 1)
    return np.clip(tone, 0, 6)


def paint_metal(mat: str, pts: np.ndarray, n: np.ndarray, w: int, h: int) -> np.ndarray:
    o = orient(n)
    Y = pts[:, :, 1]
    base_lvl = 2.75 if mat == "iron" else 3.05
    t = base_lvl + 0.6 * macro(Y) + 0.8 * face_light(n)
    tone = np.rint(t).astype(np.int16)
    if o == "D":
        return np.full((h, w), 1, np.int16)
    if o == "U":
        if h >= 3:
            tone[-1, :] += 1
            tone[0, :] -= 1
        elif h == 2:
            tone[-1, :] += 1
        return np.clip(tone, 0, 6)
    if h >= 3:
        tone[0, :] += 1
    if h >= 5:
        tone[-1, :] -= 1
    if w >= 3:
        tone[1:, 0] += 1
        tone[1:, -1] -= 1
    # Reflected sky slash at shared world heights (one per height band, 2 texels thick, "/" direction)
    if w >= (5 if mat == "iron" else 3) and h >= 6:
        c_rows = Y.mean(axis=1)
        for sy in SLASH_Y:
            r0 = row_of(c_rows, sy)
            if r0 is None:
                continue
            for x in range(w):
                for k, add in ((0, 1), (1, 1)):
                    rr = r0 + (w // 2) - x + k
                    if 1 <= rr < h - 1:
                        tone[rr, x] = np.rint(t[rr, x]) + add
    return np.clip(tone, 0, 6)


def paint_coins(pts: np.ndarray, n: np.ndarray, w: int, h: int, phase: tuple[int, int]) -> np.ndarray:
    o = orient(n)
    Y = pts[:, :, 1]
    if o == "D":
        return np.full((h, w), 1, np.int16)
    if o == "U":
        a, c = pts[:, :, 0], pts[:, :, 2]
    elif o in ("S", "N"):
        a, c = pts[:, :, 0], -Y
    else:
        a, c = pts[:, :, 2], -Y
    tile = chart(COIN_TILE)
    ix = (np.floor(a * PPU).astype(int) + phase[0]) % tile.shape[1]
    iy = (np.floor(c * PPU).astype(int) + phase[1]) % tile.shape[0]
    lift = np.rint(np.clip((Y - 8.6) / 2.4, -1.0, 0.6) + (0.0 if o == "U" else -0.6)).astype(np.int16)
    return np.clip(tile[iy, ix] + lift, 0, 6)


def paint_velvet(pts: np.ndarray, n: np.ndarray, w: int, h: int, mode: str) -> np.ndarray:
    o = orient(n)
    Y = pts[:, :, 1]
    a = pts[:, :, 2] if o in ("E", "W") else pts[:, :, 0]
    col = np.floor(a * PPU).astype(int)
    if mode == "tuft":
        tile = chart(TUFT_TILE)
        if o in ("U", "D"):
            rowc = np.floor(pts[:, :, 2] * PPU).astype(int)
        else:
            rowc = np.floor((12.0 - Y) * PPU).astype(int)
        tone = tile[rowc % tile.shape[0], (col + 3) % tile.shape[1]].astype(np.float64)
        if o not in ("U", "D"):
            tone += np.clip((Y - 9.0) / 5.0, -1.0, 0.0) * 1.2
            tone[Y > 8.95] -= 1.0
    else:
        drape = np.array([int(ch) for ch in DRAPE])
        tone = drape[col % len(drape)].astype(np.float64)
        if o not in ("U", "D"):
            tone -= np.clip((11.9 - Y) / 3.0, 0.0, 1.0) * 0.8
        else:
            tone -= 0.6
    return np.clip(np.rint(tone), 0, 6).astype(np.int16)


def paint_gem(pts: np.ndarray, n: np.ndarray, w: int, h: int) -> np.ndarray:
    y, x = np.indices((h, w))
    u, v = (x + 0.5) / w, (y + 0.5) / h
    t = 3.3 + 1.5 * (0.5 - u) + 1.5 * (0.5 - v) + 0.8 * face_light(n)
    return np.clip(np.rint(t), 1, 6).astype(np.int16)


# ---------------------------------------------------------------------------------------------
# Atlas + builder
# ---------------------------------------------------------------------------------------------
class ChestBuilder:
    def __init__(self) -> None:
        self.size = 512
        self.pad = 2
        self.albedo = np.full((self.size, self.size, 4), [60, 38, 30, 255], dtype=np.uint8)
        self.elements: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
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

    def add_cube(self, name, group, frm, to, mat, origin=None, rot=None, styles=None, style=None):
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
        el = {
            "name": name, "type": "cube", "box_uv": False, "rescale": False,
            "from": f, "to": t, "origin": orig, "rotation": rvec, "faces": {}, "uuid": uid(f"el.{name}"),
        }
        for fn, (du, dv) in fdims.items():
            uw = max(2, int(round(max(0.5, du) * PPU)))
            vh = max(2, int(round(max(0.5, dv) * PPU)))
            st = (styles or {}).get(fn, style or mat)
            self.requests.append({"el": el, "face": fn, "w": uw, "h": vh, "mat": mat, "style": st})
        self.elements.append(el)
        self.groups[group]["children"].append(el["uuid"])

    def pack_and_paint(self) -> None:
        order = sorted(range(len(self.requests)), key=lambda i: (-self.requests[i]["h"], -self.requests[i]["w"], i))
        cx, cy, row_h = self.pad, self.pad, 0
        for i in order:
            rq = self.requests[i]
            w, h = rq["w"], rq["h"]
            if cx + w + self.pad > self.size:
                cx, cy, row_h = self.pad, cy + row_h + 2 * self.pad, 0
            if cy + h + self.pad > self.size:
                raise RuntimeError("atlas overflow")
            rq["rect"] = (cx, cy, cx + w, cy + h)
            cx += w + 2 * self.pad
            row_h = max(row_h, h)
        for rq in self.requests:
            el, fn = rq["el"], rq["face"]
            x0, y0, x1, y1 = rq["rect"]
            pts, n = project_face_world(el["from"], el["to"], el["origin"], el["rotation"], fn, rq["w"], rq["h"])
            rgb = self.paint(el["name"], rq["mat"], rq["style"], fn, pts, n, rq["w"], rq["h"])
            self.albedo[y0:y1, x0:x1, :3] = cluster_rgb(rgb)
            self.albedo[y0:y1, x0:x1, 3] = 255
            p = self.pad
            self.albedo[y0 - p:y1 + p, x0 - p:x1 + p] = np.pad(self.albedo[y0:y1, x0:x1], ((p, p), (p, p), (0, 0)), mode="edge")
            el["faces"][fn] = {"uv": [x0, y0, x1, y1], "texture": 0}
        for el in self.elements:
            el["faces"] = {fn: el["faces"][fn] for fn in ("north", "east", "south", "west", "up", "down")}

    def paint(self, name, mat, style, fn, pts, n, w, h) -> np.ndarray:
        o = orient(n)
        if style == "bracket" and (h, w) == (4, 4):
            dark_shift = -1 if float(pts[:, :, 1].mean()) < 6.0 else 0
            out = np.zeros((4, 4, 3), np.uint8)
            for j, row in enumerate(BRACKET):
                for i, ch in enumerate(row):
                    if ch == "g":
                        out[j, i] = PAL["gold"][max(2, 4 + dark_shift)]
                    else:
                        out[j, i] = PAL["iron"][max(0, min(6, int(ch) + dark_shift))]
            return out[:, ::-1] if o in ("N", "W") else out
        hero = {
            "ring_plate": ("iron", RING_PLATE), "lock_tip": ("gold", LOCK_TIP),
            "lock_top": ("gold", LOCK_TOP), "lock_crest": ("gold", LOCK_CREST), "ruby_gem": ("ruby", RUBY_GEM),
            "ruby_table": ("ruby", RUBY_TABLE), "scroll_end": ("parch", SCROLL_END),
        }
        if style in hero:
            pal, rows = hero[style]
            ink = chart(rows)
            if ink.shape == (h, w):
                if style == "bracket" and float(pts[:, :, 1].mean()) < 6.0:
                    ink = np.clip(ink - 1, 0, 6)
                if o in ("N", "W"):
                    ink = ink[:, ::-1]
                return PAL[pal][ink]
            style = mat
        if style == "wine":
            if (h, w) == (4, 4):
                out = np.zeros((4, 4, 3), np.uint8)
                for j, row in enumerate(WINE_CUP):
                    for i, ch in enumerate(row):
                        out[j, i] = PAL["ruby"][1] if ch == "a" else (PAL["ruby"][2] if ch == "b" else PAL["gold"][int(ch)])
                return out
            style = "gold"
        if style == "oak":
            return PAL["oak"][paint_oak(pts, n, w, h)]
        if style == "oak_plain":
            return PAL["oak"][paint_oak(pts, n, w, h, plain=True)]
        if style in ("iron", "gold"):
            return PAL[style][paint_metal(style, pts, n, w, h)]
        if style.startswith("coins"):
            ph = {"coins_a": (0, 0), "coins_b": (9, 5), "coins_c": (13, 8), "coins_d": (5, 8), "coins_e": (16, 4), "coins_f": (8, 3)}[style]
            return PAL["gold"][paint_coins(pts, n, w, h, ph)]
        if style in ("tuft", "drape"):
            return PAL["velvet"][paint_velvet(pts, n, w, h, style)]
        if style in ("ruby", "emerald"):
            return PAL[style][paint_gem(pts, n, w, h)]
        if style == "parch":
            y, x = np.indices((h, w))
            u, v = (x + 0.5) / w, (y + 0.5) / h
            if o == "U":
                t = 3.2 + 1.8 * (1.0 - np.abs(2.0 * u - 1.0))
                rib = np.abs(v - 0.5) < 0.26
            elif o in ("E", "W"):
                t = 4.4 - 2.0 * v
                rib = np.abs(u - 0.5) < 0.26
            else:
                t = 3.0 - 1.0 * v
                rib = np.zeros_like(v, bool)
            out = PAL["parch"][np.clip(np.rint(t), 0, 6).astype(np.int16)].copy()
            out[rib] = PAL["ruby"][2] if o != "U" else PAL["ruby"][3]
            return out
        raise ValueError(style)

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

    cb = ChestBuilder()
    cb.add_group("root", [0, 0, 0])
    cb.add_group("chest_base", [0, 0, 0], parent="root")
    g_lid = cb.add_group("chest_lid", [0, 10.25, -7.90], parent="chest_base")
    g_clasp = cb.add_group("lock_clasp", [0, 10.10, 7.18], parent="chest_lid")
    g_ring_l = cb.add_group("ring_L", [10.48, 6.25, 0.0], parent="chest_base")
    g_ring_r = cb.add_group("ring_R", [-10.48, 6.25, 0.0], parent="chest_base")
    B, L = "chest_base", "chest_lid"

    def inward(face: str, kind: str = "tuft") -> dict[str, str]:
        return {face: kind}

    # --- 1. Stepped iron feet + two-step chamfered oak plinth -------------------------------------
    for sx in (-1, 1):
        for sz in (-1, 1):
            def X(a, b):
                return (a, b) if sx > 0 else (-b, -a)

            def Z(a, b):
                return (a, b) if sz > 0 else (-b, -a)
            x0, x1 = X(6.40, 10.25)
            z0, z1 = Z(3.90, 7.45)
            cb.add_cube(f"foot_{sx}_{sz}", B, [x0, 0.0, z0], [x1, 0.80, z1], "iron")
            x0, x1 = X(6.65, 10.00)
            z0, z1 = Z(4.15, 7.20)
            cb.add_cube(f"foot_step_{sx}_{sz}", B, [x0, 0.62, z0], [x1, 1.65, z1], "iron")
    cb.add_cube("base_plinth", B, [-9.55, 1.40, -6.90], [9.55, 2.45, 6.90], "oak", style="oak_plain")
    cb.add_cube("base_plinth_step", B, [-9.35, 1.98, -6.75], [9.35, 3.00, 6.75], "oak", style="oak_plain")

    # --- 2. Walls: front/back split into three plank courses (middle course recessed 0.12) -------
    for zs, tag in ((1, "front"), (-1, "back")):
        inner = "north" if zs > 0 else "south"
        for k, (y0, y1, depth) in enumerate(((3.0, 5.05, 6.60), (5.05, 7.15, 6.48), (7.15, 9.25, 6.60))):
            z0, z1 = (4.70, depth) if zs > 0 else (-depth, -4.70)
            cb.add_cube(f"wall_{tag}_{k}", B, [-9.15, y0, z0], [9.15, y1, z1], "oak", styles=inward(inner))
    cb.add_cube("wall_left", B, [7.40, 3.0, -4.70], [9.15, 9.25, 4.70], "oak", styles=inward("west"))
    cb.add_cube("wall_right", B, [-9.15, 3.0, -4.70], [-7.40, 9.25, 4.70], "oak", styles=inward("east"))

    # Hollow tarnished-gold rim
    cb.add_cube("base_rim_gold_F", B, [-9.45, 9.13, 4.62], [9.45, 10.15, 6.90], "gold")
    cb.add_cube("base_rim_gold_B", B, [-9.45, 9.13, -6.90], [9.45, 10.15, -4.62], "gold")
    cb.add_cube("base_rim_gold_L", B, [7.32, 9.13, -4.62], [9.45, 10.15, 4.62], "gold")
    cb.add_cube("base_rim_gold_R", B, [-9.45, 9.13, -4.62], [-7.32, 10.15, 4.62], "gold")

    # --- 3. Interior treasure ----------------------------------------------------------------------
    cb.add_cube("velvet_liner", B, [-7.30, 3.02, -4.60], [7.30, 4.40, 4.60], "velvet", style="drape")
    cb.add_cube("treasure_gold_base", B, [-6.9, 4.40, -4.05], [6.9, 6.75, 4.05], "gold", style="coins_a")
    cb.add_cube("treasure_gold_mound_L", B, [-6.1, 6.60, -3.4], [0.4, 8.75, 3.0], "gold", origin=[-2.85, 7.65, -0.2], rot=[0, 8.0, 0], style="coins_b")
    cb.add_cube("treasure_gold_mound_R", B, [0.5, 6.55, -3.6], [6.5, 8.65, 2.8], "gold", origin=[3.5, 7.6, -0.4], rot=[0, -8.0, 0], style="coins_c")
    cb.add_cube("treasure_gold_spill_F", B, [-5.4, 8.40, 0.7], [-2.5, 10.15, 3.1], "gold", origin=[-3.95, 9.25, 1.9], rot=[0, 14.0, 0], style="coins_f")
    cb.add_cube("treasure_gold_peak", B, [-4.5, 8.60, -2.4], [-0.3, 10.30, 1.8], "gold", origin=[-2.4, 9.45, -0.3], rot=[0, -14.0, 0], style="coins_d")
    cb.add_cube("treasure_gold_crest", B, [-3.6, 10.20, -1.5], [-1.2, 11.00, 0.9], "gold", origin=[-2.4, 10.6, -0.3], rot=[0, 22.0, 0], style="coins_e")
    cb.add_cube("treasure_ruby_base", B, [-3.6, 10.80, -1.3], [-1.2, 12.00, 1.1], "ruby", origin=[-2.4, 11.4, -0.1], rot=[0, 35.0, 0])
    cb.add_cube("treasure_ruby_crown", B, [-3.05, 11.60, -0.75], [-1.75, 12.50, 0.55], "ruby", origin=[-2.4, 11.4, -0.1], rot=[0, 35.0, 0])
    cb.add_cube("treasure_emerald", B, [0.45, 9.50, -2.25], [2.15, 11.20, -0.55], "emerald", origin=[1.3, 10.35, -1.4], rot=[0, 32.0, 0])
    cb.add_cube("goblet_foot", B, [4.25, 8.30, -2.35], [5.55, 9.15, -1.05], "gold")
    cb.add_cube("goblet_stem", B, [4.55, 9.15, -2.05], [5.25, 10.10, -1.35], "gold")
    cb.add_cube("goblet_cup", B, [3.90, 10.10, -2.70], [5.90, 11.80, -0.70], "gold", styles={"up": "wine"})
    scroll_o, scroll_r = [2.4, 9.3, 1.2], [0, -24.0, 0]
    cb.add_cube("treasure_scroll", B, [1.5, 8.4, -0.6], [3.3, 10.2, 3.0], "parch", origin=scroll_o, rot=scroll_r,
                styles={"north": "scroll_end", "south": "scroll_end"})
    cb.add_cube("scroll_roller_F", B, [1.3, 8.2, 3.0], [3.5, 10.4, 3.9], "oak", origin=scroll_o, rot=scroll_r, style="oak_plain")
    cb.add_cube("scroll_roller_B", B, [1.3, 8.2, -1.5], [3.5, 10.4, -0.6], "oak", origin=scroll_o, rot=scroll_r, style="oak_plain")
    cb.add_cube("scroll_wax_seal", B, [1.9, 9.75, 0.70], [2.9, 10.77, 1.72], "ruby", origin=scroll_o, rot=scroll_r)

    # --- 4. Iron corner pillars, gold straps, riveted corner brackets --------------------------------
    for sx in (-1, 1):
        cx0, cx1 = (7.90, 9.85) if sx > 0 else (-9.85, -7.90)
        cb.add_cube(f"iron_pillar_F_{sx}", B, [cx0, 1.65, 5.40], [cx1, 10.12, 7.08], "iron")
        cb.add_cube(f"iron_pillar_B_{sx}", B, [cx0, 1.65, -7.08], [cx1, 10.12, -5.40], "iron")
        gx0, gx1 = (4.0, 5.4) if sx > 0 else (-5.4, -4.0)
        cb.add_cube(f"gold_strap_F_{sx}", B, [gx0, 1.45, 6.20], [gx1, 10.12, 7.26], "gold")
        cb.add_cube(f"gold_strap_B_{sx}", B, [gx0, 1.45, -7.26], [gx1, 10.12, -6.20], "gold")
        for sz in (-1, 1):
            for lvl, (y0, y1) in (("hi", (7.10, 9.10)), ("lo", (3.10, 5.10))):
                bx0, bx1 = (5.95, 7.95) if sx > 0 else (-7.95, -5.95)
                bz0, bz1 = (5.93, 6.95) if sz > 0 else (-6.95, -5.93)
                cb.add_cube(f"bracket_{lvl}_fb_{sx}_{sz}", B, [bx0, y0, bz0], [bx1, y1, bz1], "iron",
                            styles={("south" if sz > 0 else "north"): "bracket"})
                sx0, sx1 = (8.48, 9.50) if sx > 0 else (-9.50, -8.48)
                sz0, sz1 = (3.45, 5.45) if sz > 0 else (-5.45, -3.45)
                cb.add_cube(f"bracket_{lvl}_side_{sx}_{sz}", B, [sx0, y0, sz0], [sx1, y1, sz1], "iron",
                            styles={("east" if sx > 0 else "west"): "bracket"})

    # Forged rear hinge: wide base leaf + split base barrels around the lid barrel (shared axis)
    for sx in (-1, 1):
        def HX(a, b):
            return (a, b) if sx > 0 else (-b, -a)
        x0, x1 = HX(3.25, 6.15)
        cb.add_cube(f"hinge_leaf_base_{sx}", B, [x0, 8.10, -7.95], [x1, 9.45, -6.50], "iron")
        for k, (a, b) in enumerate(((3.30, 3.93), (5.47, 6.10))):
            x0, x1 = HX(a, b)
            cb.add_cube(f"hinge_barrel_base_{sx}_{k}", B, [x0, 9.40, -8.35], [x1, 10.70, -7.45], "iron")

    # --- 5. Open-hole carry rings on beveled boss + staple ------------------------------------------
    for side, sgn, grp in (("L", 1.0, "ring_L"), ("R", -1.0, "ring_R")):
        def RX(a, b):
            return (a, b) if sgn > 0 else (-b, -a)
        face = "east" if sgn > 0 else "west"
        x0, x1 = RX(8.85, 9.87)
        cb.add_cube(f"ring_plate_{side}", B, [x0, 5.20, -1.70], [x1, 7.60, 1.70], "iron", styles={face: "ring_plate"})
        x0, x1 = RX(9.15, 10.10)
        cb.add_cube(f"ring_boss_{side}", B, [x0, 5.65, -1.00], [x1, 7.15, 1.00], "gold")
        x0, x1 = RX(9.60, 10.72)
        cb.add_cube(f"ring_staple_{side}", B, [x0, 6.08, -0.58], [x1, 6.98, 0.58], "iron")
        x0, x1 = RX(10.12, 10.84)
        cb.add_cube(f"ring_top_{side}", grp, [x0, 5.90, -2.05], [x1, 6.60, 2.05], "gold")
        cb.add_cube(f"ring_bot_{side}", grp, [x0, 3.45, -2.05], [x1, 4.15, 2.05], "gold")
        cb.add_cube(f"ring_F_{side}", grp, [x0, 4.15, 1.35], [x1, 5.90, 2.05], "gold")
        cb.add_cube(f"ring_B_{side}", grp, [x0, 4.15, -2.05], [x1, 5.90, -1.35], "gold")

    # --- 6. Tangential 40 deg barrel-vault lid (velvet-lined cavity) ---------------------------------
    cb.add_cube("lid_skirt_F", L, [-9.35, 10.25, 5.05], [9.35, 12.60, 6.75], "oak", styles=inward("north", "drape"))
    cb.add_cube("lid_skirt_B", L, [-9.35, 10.25, -6.75], [9.35, 12.60, -5.05], "oak", styles=inward("south", "drape"))
    cb.add_cube("lid_skirt_L", L, [7.65, 10.25, -5.05], [9.35, 12.60, 5.05], "oak", styles=inward("west", "drape"))
    cb.add_cube("lid_skirt_R", L, [-9.35, 10.25, -5.05], [-7.65, 12.60, 5.05], "oak", styles=inward("east", "drape"))
    cb.add_cube("lid_oak_slope_F", L, [-9.32, 12.60, 5.10], [9.32, 17.75, 6.75], "oak", origin=[0, 12.60, 6.75], rot=[-40.0, 0, 0])
    cb.add_cube("lid_oak_slope_B", L, [-9.32, 12.60, -6.75], [9.32, 17.75, -5.10], "oak", origin=[0, 12.60, -6.75], rot=[40.0, 0, 0])
    cb.add_cube("lid_gable_fill", L, [-9.18, 12.65, -4.60], [9.18, 15.10, 4.60], "oak", styles=inward("down"))
    cb.add_cube("lid_dome_crown", L, [-9.28, 15.05, -3.44], [9.28, 16.55, 3.44], "oak")

    for sx in (-1, 1):
        ix0, ix1 = (8.15, 9.85) if sx > 0 else (-9.85, -8.15)
        si0, si1 = (8.125, 9.875) if sx > 0 else (-9.875, -8.125)
        cb.add_cube(f"lid_iron_F_{sx}", L, [ix0, 10.28, 5.65], [ix1, 12.70, 7.08], "iron")
        cb.add_cube(f"lid_iron_B_{sx}", L, [ix0, 10.28, -7.08], [ix1, 12.70, -5.65], "iron")
        cb.add_cube(f"lid_iron_slopeF_{sx}", L, [si0, 12.70, 6.03], [si1, 18.08, 7.08], "iron", origin=[sx * 9.0, 12.70, 7.08], rot=[-40.0, 0, 0])
        cb.add_cube(f"lid_iron_slopeB_{sx}", L, [si0, 12.70, -7.08], [si1, 18.08, -6.03], "iron", origin=[sx * 9.0, 12.70, -7.08], rot=[40.0, 0, 0])
        cb.add_cube(f"lid_iron_crown_{sx}", L, [ix0, 15.77, -3.62], [ix1, 16.82, 3.62], "iron")

        gx0, gx1 = (3.98, 5.42) if sx > 0 else (-5.42, -3.98)
        sg0, sg1 = (3.955, 5.445) if sx > 0 else (-5.445, -3.955)
        cb.add_cube(f"lid_gold_F_{sx}", L, [gx0, 10.28, 6.24], [gx1, 12.78, 7.26], "gold")
        cb.add_cube(f"lid_gold_B_{sx}", L, [gx0, 10.28, -7.26], [gx1, 12.78, -6.24], "gold")
        cb.add_cube(f"lid_gold_slopeF_{sx}", L, [sg0, 12.78, 6.21], [sg1, 18.30, 7.26], "gold", origin=[sx * 4.7, 12.78, 7.26], rot=[-40.0, 0, 0])
        cb.add_cube(f"lid_gold_slopeB_{sx}", L, [sg0, 12.78, -7.26], [sg1, 18.30, -6.21], "gold", origin=[sx * 4.7, 12.78, -7.26], rot=[40.0, 0, 0])
        cb.add_cube(f"lid_gold_crown_{sx}", L, [gx0, 15.96, -3.71], [gx1, 17.01, 3.71], "gold")

        def HX(a, b):
            return (a, b) if sx > 0 else (-b, -a)
        x0, x1 = HX(3.93, 5.47)
        cb.add_cube(f"hinge_barrel_lid_{sx}", L, [x0, 9.80, -8.35], [x1, 10.70, -7.45], "gold")
        x0, x1 = HX(3.95, 5.45)
        cb.add_cube(f"hinge_leaf_lid_{sx}", L, [x0, 10.70, -7.62], [x1, 12.35, -6.50], "iron")

    # --- 7. Stepped heraldic escutcheon (lid) + hinged keyhole tongue (clasp) ----------------------
    cb.add_cube("lock_hinge_bridge", L, [-1.65, 11.70, 6.45], [1.65, 12.72, 7.55], "iron")
    cb.add_cube("lock_shield_top", L, [-2.45, 10.30, 6.72], [2.45, 12.15, 7.75], "iron")
    cb.add_cube("lock_clasp_knuckle", L, [-1.35, 9.96, 6.86], [1.35, 10.40, 7.46], "iron")
    cb.add_cube("lock_crest", L, [-1.45, 12.15, 6.95], [1.45, 12.95, 7.95], "gold", styles={"south": "lock_crest"})
    cb.add_cube("lock_gold_top", L, [-1.95, 10.45, 7.13], [1.95, 11.95, 8.15], "gold", styles={"south": "lock_top"})
    cb.add_cube("lock_ruby_bezel", L, [-0.85, 10.60, 7.60], [0.85, 12.30, 8.38], "gold", origin=[0, 11.45, 8.15], rot=[0, 0, 45.0])
    cb.add_cube("lock_ruby_gem", L, [-0.65, 10.80, 8.00], [0.65, 12.10, 8.52], "ruby", origin=[0, 11.45, 8.28], rot=[0, 0, 45.0], styles={"south": "ruby_gem"})
    cb.add_cube("lock_ruby_facet", L, [-0.35, 11.10, 8.40], [0.35, 11.80, 8.66], "ruby", origin=[0, 11.45, 8.28], rot=[0, 0, 45.0], styles={"south": "ruby_table"})
    cb.add_cube("lock_shield_tip", "lock_clasp", [-1.65, 7.30, 6.96], [1.65, 10.04, 7.92], "iron")
    cb.add_cube("lock_tip_point", "lock_clasp", [-0.95, 6.68, 6.98], [0.95, 7.70, 7.85], "iron")
    cb.add_cube("lock_gold_tip", "lock_clasp", [-1.40, 7.65, 7.13], [1.40, 9.75, 8.15], "gold", styles={"south": "lock_tip"})

    cb.pack_and_paint()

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
                g_clasp: {"name": "lock_clasp", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.3, -10.0, 0, 0), kf_rot(0.8, 52.0, 0, 0), kf_rot(2.2, 52.0, 0, 0), kf_rot(3.0, 0, 0, 0)]},
                g_lid: {"name": "chest_lid", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.8, -68.0, 0, 0), kf_rot(2.2, -68.0, 0, 0), kf_rot(3.0, 0, 0, 0)]},
            },
        },
    ]

    info = PngImagePlugin.PngInfo()
    info.add(b"sRGB", bytes([0]))
    Image.fromarray(cb.albedo).save(tex_dir / "albedo.png", format="PNG", pnginfo=info, optimize=True)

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
    print(f"[gilded_dungeon_chest v5] wrote {bb_path} (elements={len(cb.elements)}, groups={len(cb.group_order)}, 512x512 @ {PPU} px/BB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_gilded_dungeon_chest(args.out_dir)


if __name__ == "__main__":
    main()
