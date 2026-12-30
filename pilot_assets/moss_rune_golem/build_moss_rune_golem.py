#!/usr/bin/env python3
"""Standalone generator for Pilot #2 v5: `moss_rune_golem` (MC Dungeons elite mob, labpbr_6ch).

v5 rebuild (v4 8.7/10 -> 9.5+ target), modelled on the Wildsbound status_toad / vigorwasp T2 method:

  W1/W2 geometry
    - v4 monolith kept (>= 3 BB armpit daylight, unclipped deep-set eyes, -14 deg forearm + wrist cuff).
    - `slope()` bevel boulders whose exposed face is located by its centre and whose bulk is sunk into
      the core (knee caps, hunch cap, collar boulders, pauldron shoulders, forearm ridges, fist knuckles).
    - Hollow chest: 45 deg faceted crystal + two compound-rotated shards, framed by forged iron ribs,
      an iron cradle and an iron collar under the head.
    - Back rune is no longer bisected: the spine clamp sits above the glyph.
    - Pure-rotation FK `idle` and `ground_slam` clips, closed loops, min_y == 0.

  T2 textures (512x512 albedo / normal / roughness / metallic / height / emissive)
    - NO sine/cosine fields, NO random module. Every value is either
        * a hand-authored pixel index chart (`CHARTS`: cowl face, brow, moss eave lintel, crystal facets,
          vine cutouts, rune glyphs), or
        * quiet linear model-space form light: tone = a + b*n_y + c*(y - y0) on world texel positions,
        * world-space masonry courses (shared course heights => seams continue round corners),
        * world-space contact AO (a texel nudged along its normal that lands inside another block),
        * hand-authored grain / moss / drip tables sampled at world texel coordinates.
    - Pixel inks carry all six channels together; a final multi-channel clean pass guarantees
      0 checkers / 0 orphans per face in every channel.
    - Runes: dilated 1px non-metallic #0b0f1a moat (8-neighbour ring) is locked around every glyph.
    - Islands: 1px edge clamp + neutral gutter (no clamp ever touches a neighbouring island).
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, PngImagePlugin

PPU = 1.45
ATLAS = 512
PAD = 2


def r4(v: float) -> float:
    x = round(float(v), 4)
    return 0.0 if x == -0.0 else x


def uid(s: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.moss_rune_golem.v5.{s}"))


def hexes(s: str) -> list[tuple[int, int, int]]:
    return [tuple(bytes.fromhex(c)) for c in s.split()]


# --------------------------------------------------------------------------------------------
# Pigments (7-chip hue-shifted ramps: cool shadows, warm lights)
# --------------------------------------------------------------------------------------------
GRANITE = hexes("2a2f36 3c4344 4f5752 636b63 788074 8d9283 a3a693")
MOSS = hexes("1d2a26 2a3d2c 3b5430 526b35 6c8440 899b49 a5ad56")
IRON = hexes("121319 1a1d26 242936 313847 414a5c 545f73")  # oiled_iron, capped at L=94
RUST = (59, 48, 42)
CRYSTAL = hexes("071824 0b2d3b 104a54 176f73 219d9a 48d8cc d6fff8")
CRYSTAL_EM = hexes("010a10 031820 062930 0a4044 125e5c 1f8880 96fff4")  # jewel teal-cyan facets; only the fracture vein runs ice-hot
MOAT = (11, 15, 26)  # #0b0f1a
GLYPH_ALB, GLYPH_EM = (30, 104, 98), (14, 72, 66)
EYE_ALB, EYE_EM = (150, 255, 240), (92, 255, 234)

INKS: list[dict[str, Any]] = []
ID: dict[str, int] = {}


def ink(name: str, alb, rough: int, metal: int, height: int, emis=(0, 0, 0), alpha: int = 255) -> None:
    ID[name] = len(INKS)
    INKS.append({"alb": (*alb, alpha), "rough": rough, "metal": metal, "height": height, "emis": emis})


for c in range(7):
    ink(f"G{c}", GRANITE[c], 232 - 4 * c, 0, 125 + c)
ink("GM", GRANITE[1], 236, 0, 124)  # mortar seam
ink("GK", GRANITE[0], 238, 0, 123)  # chisel crack
ink("GS", GRANITE[0], 234, 0, 124)  # 1px moss contact shadow
for c in range(7):
    ink(f"M{c}", MOSS[c], 230 - 4 * c, 0, 129 + (c + 1) // 2 + (1 if c >= 5 else 0))
for c in range(6):
    ink(f"I{c}", IRON[c], 138 - 7 * c, 165 + 8 * c, 125 + c)
ink("IB", IRON[5], 102, 205, 131)  # lit forged edge bevel
ink("IV", IRON[4], 108, 200, 133)  # rivet head
ink("IR", RUST, 136, 165, 126)
for c in range(7):
    ink(f"C{c}", CRYSTAL[c], 104 - 7 * c, 0, 124 + (16 * c) // 10, CRYSTAL_EM[c])
ink("MO", MOAT, 228, 0, 124)
ink("RG", GLYPH_ALB, 112, 0, 126, GLYPH_EM)
ink("EY", EYE_ALB, 60, 0, 126, EYE_EM)
ink("TR", MOSS[1], 230, 0, 128, alpha=0)  # cutout transparent filler

LUT_ALB = np.array([k["alb"] for k in INKS], np.uint8)
LUT_R = np.array([k["rough"] for k in INKS], np.uint8)
LUT_M = np.array([k["metal"] for k in INKS], np.uint8)
LUT_H = np.array([k["height"] for k in INKS], np.int16)
LUT_E = np.array([k["emis"] for k in INKS], np.uint8)
G = np.array([ID[f"G{c}"] for c in range(7)])
M = np.array([ID[f"M{c}"] for c in range(7)])
I = np.array([ID[f"I{c}"] for c in range(6)])
C = np.array([ID[f"C{c}"] for c in range(7)])

CHAR_INK = {str(c): f"G{c}" for c in range(7)}
CHAR_INK.update({"j": "GM", "k": "GK", "m": "MO", "E": "EY", "G": "RG", ".": "TR"})
CHAR_INK.update({ch: f"M{i}" for i, ch in enumerate("abcdefg")})
CHAR_INK.update({ch: f"I{i}" for i, ch in enumerate("pqrstu")})

# --------------------------------------------------------------------------------------------
# Hand-authored pixel charts (each verified: 0 checkers, 0 singles)
# --------------------------------------------------------------------------------------------
CHARTS = {
    # Cowl face: under-brow shadow, two socketed 2x2 rune eyes in #0b0f1a, nose bridge, mouth slit.
    "HEAD_S": [
        "112222222211",
        "223333333322",
        "2mmmm33mmmm2",
        "2mEEm44mEEm2",
        "2mEEm44mEEm2",
        "2mmmm44mmmm2",
        "233334433332",
        "2333jjjj3332",
        "223333333322",
        "112233332211",
    ],
    # Brow ridge: lit lip, one chisel crack.
    "BROW_S": [
        "4455554455544",
        "3333kk3333333",
        "22222k2222222",
    ],
    # Cowl lintel: JAPPA moss eave, 1-4px drips, 1px contact shadow under every drip,
    # two dressed-stone joints and one stepped crack.
    "ARCH_S": [
        "ffeeeddffeeeffdddffeeeffeeddfff",
        "ccddd00ccdddcc000ddcccdddd00ccc",
        "00ccc4400ddd00444cc000ddcc44000",
        "440004j44ccc44444004j4cc0044444",
        "444444j4400044444444j40044kk444",
        "222222j2222222222222j222222kk22",
    ],
    # Hanging vines (binary alpha): notched root band, stems with diagonal leaf step-outs.
    "VINE_F": [
        "eeffeeffee",
        "ddeeddeedd",
        "cc..dd..cc",
        "cc..dd..cc",
        "ccfffdd.cc",
        "cc.ff.dd..",
        "cc....dd..",
        "dd....cc..",
        "ddee..cc..",
        "cc.ee.....",
        "cc........",
        "dd........",
    ],
    "VINE_S": [
        "ffeeffeeff",
        "eeddeeddee",
        "..dd..cc..",
        "..dd..cc..",
        ".dd..ffcc.",
        ".dd.ff.cc.",
        "dd.....cc.",
        "cc....ccff",
        "cc....cc..",
        "ccee..dd..",
        ".cee..dd..",
        ".dd.......",
    ],
    # Hand-authored mossy roof mantle (22x16): organic olive moss hummocks + two peeking granite flagstones.
    "MANTLE_UP": [
        "ccdddddeeeddddccdddeec",
        "ccdddddeeeedddccdddeec",
        "cdddffeeeeedddccdddeec",
        "cdddffeeddddd444ccddcc",
        "dddddeedddcc34444cdddc",
        "ccdddddccbbc33444cdddc",
        "ccddccbbbbbcc333ccdddc",
        "cddddccbbccddccddddddc",
        "cdddeeeddccdddeeeedddc",
        "cddeeeffeddddeeeffeddc",
        "cddeeeffeedddeeeffeddc",
        "cddddeeeeddddddeeedddc",
        "cc334ddddccddccddddddc",
        "c33444ddccbbbccdddeedc",
        "cc3344dddccbbccdddeedc",
        "cccdddddddccccddddddcc",
    ],
    # Hand-authored left pauldron moss cap (9x11): sunlit moss crest flowing naturally across the rim + stone patch.
    "PAULDRON_MOSS_UP": [
        "dddeeeedd",
        "dddeeeedd",
        "ddeeffeed",
        "ddeeffeed",
        "dddddeedc",
        "cc344dddc",
        "c3344dddc",
        "cc333dddc",
        "ccdddeedd",
        "cddeeeedd",
        "ccddeeddd",
    ],
    # Hand-authored back hunch moss bevel (23x7): draped woodland moss + exposed stone ridge corner.
    "HUNCH_UP": [
        "ccdddeeeeddddccdddeedcc",
        "cddeeeffeedddccdddeeddc",
        "cdddeeeeedddccbbccddddc",
        "ccdddddddddd3344ccddddc",
        "ccddccbbccdd33444ccddcc",
        "ccddccbbccddd3344ccddcc",
        "cccddddddddddccccddddcc",
    ],
}

# Crystal facet charts (digits = crystal ramp step). Col 0 of A is the leading front ridge.
CRYSTAL_CHARTS = {
    # Four flat facets per face split by a 2px white-hot vein (no radial pillow): upper facet 5,
    # vein 6, shaded facet 3, lower facet 4, under-cut 2.
    "A": [
        "555566333",
        "555663333",
        "556633333",
        "566333333",
        "663333333",
        "644333332",
        "444433322",
        "444443222",
        "444444222",
        "444444422",
    ],
    "B": [
        "333665555",
        "333366555",
        "333336655",
        "233333665",
        "223333366",
        "222333346",
        "222233444",
        "222224444",
        "222244444",
        "222444444",
    ],
    # Table facet: four quadrants of a low pyramid (lit NW, cool NE, mid SW, shaded SE).
    "TOP": [
        "666664444",
        "666664444",
        "666664444",
        "666664444",
        "555553333",
        "555553333",
        "555553333",
        "555553333",
        "555553333",
    ],
    "BOT": [
        "333332222",
        "333332222",
        "333332222",
        "333332222",
        "222221111",
        "222221111",
        "222221111",
        "222221111",
        "222221111",
    ],
    "SHARD_SIDE": ["554", "554", "443", "433", "332", "322"],
    "SHARD_CAP": ["554", "444", "333"],
}

# Carved rune glyphs (G = glow). The moat is the 8-neighbour dilation ring, painted #0b0f1a.
GLYPHS = {
    "A": ["GG", ".G", ".G", "GG", "G.", "G.", "GG"],
    "B": ["GG.", "GG.", ".G.", ".GG", ".GG", ".G.", "GG."],
    "C": ["G.G", "GGG", ".G.", ".G.", "GGG", "G.G"],
}

# Granite grain (16x16, world-texel sampled): sparse 2-3px flecks (+) and pits (-).
GRAIN = [
    ".--.........++..",
    "..-.........+...",
    "................",
    "......++........",
    ".....++.....--..",
    "...........--...",
    "................",
    "-..........+++..",
    "-...............",
    "....--..........",
    ".....-.....++...",
    "............+...",
    "................",
    ".++......--.....",
    "..+.......-.....",
    "................",
]
# Woodland moss clumps (12x12, world-texel sampled).
MOSS_TILE = [
    "..++....--..",
    ".+++.....-..",
    "......++....",
    "--...+++....",
    ".-..........",
    "......--..++",
    "..++...-...+",
    "..+.........",
    "........++..",
    ".--.....+...",
    "..-..++.....",
    "......+...--",
]
# Moss drip depths, indexed by world perimeter coordinate (x + z) in texels: runs of 2-3.
DRIP = (2, 2, 3, 3, 3, 1, 1, 2, 2, 4, 4, 4, 2, 2, 1, 1, 1, 3, 3, 2, 2, 2, 4, 4, 3, 3, 1, 1, 2, 2, 2, 5, 5, 3, 3)
# Masonry: course height / stone length (BB), per-course stagger, per-stone value pitch.
COURSE_H, STONE_L, COURSE_Y0 = 5.0, 8.6, 0.4
COURSE_SHIFT = (0.0, 4.3, 1.9, 6.1, 3.0, 0.8, 5.2)
PITCH = (0, 0, -1, 0, 1, 0, 0, -1, 0, 0, 1, 0, -1)
CRACK_RULE = "...A.....B..."
CRACKS = {
    "A": ["CC...", ".CC..", "..C..", "..CC.", "...CC"],
    "B": ["..CC", ".CC.", "CC..", "C..."],
    "C": ["CC....", ".CCC..", "...CCC", "..CC.."],
}
LICHEN = ["3344.", ".3344"]


def tab(rows: list[str]) -> np.ndarray:
    return np.array([[{"+": 1, "-": -1}.get(ch, 0) for ch in r] for r in rows], np.int16)


GRAIN_T, MOSS_T = tab(GRAIN), tab(MOSS_TILE)


# --------------------------------------------------------------------------------------------
# Pixel hygiene (exact deai_mc_tex definitions)
# --------------------------------------------------------------------------------------------
def checker(a: np.ndarray) -> np.ndarray:
    p, q, r, s = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    return (p == s) & (q == r) & (p != q)


def singles(a: np.ndarray) -> np.ndarray:
    solo = np.ones(a.shape, bool)
    for ax in (0, 1):
        b, m = a.swapaxes(0, ax), solo.swapaxes(0, ax)
        u = b[1:] != b[:-1]
        m[:-1] &= u
        m[1:] &= u
    if a.size == 1:
        solo[:] = False
    return solo


def isolated(px: np.ndarray, threshold: int = 12) -> np.ndarray:
    p = px.astype(np.int16)
    mask = np.ones(p.shape[:2], bool)
    if mask.size == 1:
        return ~mask
    for ax in (0, 1):
        a, sel = p.swapaxes(0, ax), mask.swapaxes(0, ax)
        far = np.abs(a[1:] - a[:-1]) > threshold
        if far.ndim == 3:
            far = far.any(axis=-1)
        sel[1:] &= far
        sel[:-1] &= far
    return mask


def rgb_key(c: np.ndarray) -> np.ndarray:
    a = c.astype(np.int64)
    out = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
    if c.shape[-1] == 4:
        out = (out << 8) | a[..., 3]
    return out


def nbrs(y: int, x: int, h: int, w: int) -> list[tuple[int, int]]:
    return [(j, i) for j, i in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)) if 0 <= i < w and 0 <= j < h]


def tile_normals(height: np.ndarray) -> np.ndarray:
    """deai_mc_tex normals(): per-island 1px Sobel, edge padded, quantisation ties merged."""
    p = np.pad(height.astype(float), 1, mode="edge")
    du, dv = p[:, 2:] - p[:, :-2], p[2:] - p[:-2]
    dx = (du[:-2] + du[2:] + 2 * du[1:-1]) / 4.0
    dy = (dv[:, :-2] + dv[:, 2:] + 2 * dv[:, 1:-1]) / 4.0
    n = np.stack([-dx * 0.025, dy * 0.025, np.ones_like(dx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    out = np.rint(127.5 * (n + 1.0)).astype(np.uint8)
    for _ in range(16):
        hits, tips = checker(rgb_key(out)), isolated(out)
        if not hits.any() and not tips.any():
            break
        y, x = np.nonzero(hits)
        out[y, x] = out[y, (x + 1) % out.shape[1]]
        for y, x in zip(*np.nonzero(tips)):
            v = out[y, x].astype(int)
            best = min(nbrs(y, x, *height.shape), key=lambda q: int(np.abs(out[q].astype(int) - v).max()))
            out[y, x] = out[best]
    return out


def channels(inks: np.ndarray, sweep: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "albedo": LUT_ALB[inks], "rough": LUT_R[inks], "metal": LUT_M[inks], "emis": LUT_E[inks],
        "height": np.clip(LUT_H[inks] + sweep, 119, 135).astype(np.uint8),
    }


def clean_inks(inks: np.ndarray, locked: np.ndarray, sweep: np.ndarray) -> None:
    """Merge every checker / orphan in ALL channels by copying a neighbouring stroke (never a locked pixel)."""
    h, w = inks.shape
    if h < 2 or w < 2:
        return
    for _ in range(40):
        ch = channels(inks, sweep)
        bad = checker(rgb_key(ch["albedo"])) | checker(ch["rough"]) | checker(ch["metal"]) | checker(rgb_key(ch["emis"]))
        bad = np.pad(bad, ((0, 1), (0, 1)))
        bad |= singles(rgb_key(ch["albedo"])) | isolated(ch["rough"]) | isolated(ch["metal"]) | isolated(ch["emis"])
        bad &= ~locked
        if not bad.any():
            return
        for y, x in zip(*np.nonzero(bad)):
            opts = [q for q in nbrs(y, x, h, w) if inks[q] != inks[y, x]] or nbrs(y, x, h, w)
            cur = LUT_ALB[inks[y, x]].astype(int)
            j, i = min(opts, key=lambda q: (int(locked[q]), int(np.abs(LUT_ALB[inks[q]].astype(int) - cur).sum())))
            inks[y, x] = inks[j, i]


# --------------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------------
def rot_mat(rot) -> np.ndarray:
    rx, ry, rz = [np.radians(float(a)) for a in rot]
    X = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Z @ Y @ X  # Blockbench / renderer euler order ZYX


FACE_CORNERS = {  # (top-left, top-right, bottom-left) corner selectors (ix, iy, iz)
    "south": ((0, 1, 1), (1, 1, 1), (0, 0, 1)),
    "north": ((1, 1, 0), (0, 1, 0), (1, 0, 0)),
    "east": ((1, 1, 1), (1, 1, 0), (1, 0, 1)),
    "west": ((0, 1, 0), (0, 1, 1), (0, 0, 0)),
    "up": ((0, 1, 0), (1, 1, 0), (0, 1, 1)),
    "down": ((0, 0, 1), (1, 0, 1), (0, 0, 0)),
}
FACE_N = {"south": (0, 0, 1), "north": (0, 0, -1), "east": (1, 0, 0), "west": (-1, 0, 0), "up": (0, 1, 0), "down": (0, -1, 0)}


class Cube:
    def __init__(self, name: str, group: str, frm, to, mat: str, origin=None, rot=None, styles=None,
                 cutout: str | None = None, mossy: bool = False, drips=(), min_px=None) -> None:
        f = [r4(min(frm[i], to[i])) for i in range(3)]
        t = [r4(max(frm[i], to[i])) for i in range(3)]
        if cutout == "z":
            f[2] = t[2] = r4((f[2] + t[2]) / 2)
        if cutout == "x":
            f[0] = t[0] = r4((f[0] + t[0]) / 2)
        self.name, self.group, self.mat, self.cutout = name, group, mat, cutout
        self.f, self.t = f, t
        self.origin = [r4(v) for v in (origin if origin is not None else [(f[i] + t[i]) / 2 for i in range(3)])]
        self.rot = [r4(v) for v in (rot or (0, 0, 0))]
        self.R = rot_mat(self.rot)
        self.styles = styles or {}
        self.mossy = mossy
        self.drips = set(drips) | ({"north", "south", "east", "west"} if mossy else set())
        self.min_px = min_px or {}
        self.uuid = uid(f"el.{name}")

    def world(self, local: np.ndarray) -> np.ndarray:
        o = np.array(self.origin)
        return (local - o) @ self.R.T + o

    def to_local(self, pts: np.ndarray) -> np.ndarray:
        o = np.array(self.origin)
        return (pts - o) @ self.R + o

    def faces(self) -> list[str]:
        if self.cutout == "z":
            return ["south"]
        if self.cutout == "x":
            return ["east"]
        return ["north", "south", "east", "west", "up", "down"]

    def face_px(self, fn: str) -> tuple[int, int]:
        d = [self.t[i] - self.f[i] for i in range(3)]
        du, dv = {"north": (d[0], d[1]), "south": (d[0], d[1]), "east": (d[2], d[1]), "west": (d[2], d[1]),
                  "up": (d[0], d[2]), "down": (d[0], d[2])}[fn]
        w = max(2, int(round(max(1.4, du) * PPU)))
        h = max(2, int(round(max(1.4, dv) * PPU)))
        if fn in self.min_px:
            w, h = max(w, self.min_px[fn][0]), max(h, self.min_px[fn][1])
        return w, h

    def texels(self, fn: str, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        def corner(sel):
            return np.array([(self.f, self.t)[sel[k]][k] for k in range(3)], float)
        tl, tr, bl = [self.world(corner(s)) for s in FACE_CORNERS[fn]]
        uu = ((np.arange(w) + 0.5) / w)[None, :, None]
        vv = ((np.arange(h) + 0.5) / h)[:, None, None]
        pts = tl + uu * (tr - tl) + vv * (bl - tl)
        return pts, self.R @ np.array(FACE_N[fn], float)


def slope_center(point, size, rot) -> list[float]:
    """status_toad slope(): locate a bevel by the centre of its exposed (+Y) face, sink the bulk inward."""
    n = rot_mat(rot) @ np.array([0.0, 1.0, 0.0])
    return [point[i] - n[i] * size[1] * 0.5 for i in range(3)]


# --------------------------------------------------------------------------------------------
# Painters -> ink index arrays
# --------------------------------------------------------------------------------------------
class Face:
    def __init__(self, cube: Cube, fn: str, w: int, h: int, part: int, ao: np.ndarray) -> None:
        self.cube, self.fn, self.w, self.h, self.part = cube, fn, w, h, part
        self.P, self.n = cube.texels(fn, w, h)
        self.ao = ao
        self.locked = np.zeros((h, w), bool)
        self.ox = int(round(self.P[0, 0, 0] * PPU + self.P[0, 0, 2] * PPU))
        self.oy = int(round(-self.P[0, 0, 1] * PPU))


def sample(table: np.ndarray, f: Face) -> np.ndarray:
    th, tw = table.shape
    jj = (np.arange(f.h)[:, None] + f.oy) % th
    ii = (np.arange(f.w)[None, :] + f.ox) % tw
    return table[jj, ii]


def stamp(inks: np.ndarray, mask: np.ndarray, rows: list[str], y0: int, x0: int, mapping: dict[str, int]) -> None:
    h, w = inks.shape
    for j, row in enumerate(rows):
        for i, ch in enumerate(row):
            if ch in mapping and 0 <= y0 + j < h and 0 <= x0 + i < w and mask[y0 + j, x0 + i]:
                inks[y0 + j, x0 + i] = mapping[ch]


def form_light(f: Face, base: float) -> np.ndarray:
    """Quiet linear model-space form light: sky-facing planes lift, faces darken toward the ground."""
    n, y = f.n, f.P[..., 1]
    return base + 0.85 * n[1] + 0.15 * n[2] + 0.028 * (y - 21.0)


def paint_granite(f: Face) -> np.ndarray:
    h, w, n, P = f.h, f.w, f.n, f.P
    side = abs(n[1]) < 0.7
    F = form_light(f, 3.05)
    seam = np.zeros((h, w), bool)
    joint = np.zeros((h, w), bool)
    if side and h >= 4:
        s = P[..., 0] if abs(n[2]) >= abs(n[0]) else P[..., 2]
        k = np.floor((P[..., 1] - COURSE_Y0) / COURSE_H).astype(int)
        shift = np.array(COURSE_SHIFT)[k % len(COURSE_SHIFT)]
        col = np.floor((s + shift) / STONE_L).astype(int)
        F = F + np.array(PITCH)[(k * 4 + col * 7) % len(PITCH)]
        seam[1:-1] = k[1:-1] != k[:-2]
        joint[:, 1:-1] = (col[:, 1:-1] != col[:, :-2]) & ~seam[:, 1:-1]
    else:
        k = np.zeros((h, w), int)
        col = np.zeros((h, w), int)
    if min(w, h) >= 6:
        F = F + 0.9 * sample(GRAIN_T, f)
    tone = np.clip(np.rint(F), 1, 5).astype(int)
    if side:  # chiselled arris: the row under each mortar seam catches the light
        lip = np.zeros((h, w), bool)
        lip[1:] = seam[:-1]
        tone[lip & ~seam] += 1
    tone = np.clip(tone - f.ao, 0, 6)
    inks = G[tone]
    inks[seam | joint] = ID["GM"]
    # Cracks: hand-authored stepped motifs on stones picked by a fixed course/stone rule.
    for kk, cc in sorted(set(zip(k.ravel().tolist(), col.ravel().tolist()))):
        stone = (k == kk) & (col == cc) & ~seam & ~joint
        ys, xs = np.nonzero(stone)
        if len(ys) == 0 or np.ptp(ys) < 5 or np.ptp(xs) < 6:
            continue
        motif = CRACK_RULE[(kk * 3 + cc * 5 + f.part) % len(CRACK_RULE)]
        if motif != ".":
            stamp(inks, stone, CRACKS[motif], ys.min() + 1, xs.min() + 1 + (int(np.ptp(xs)) // 3), {"C": ID["GK"]})
        if side and (kk * 5 + cc * 3 + f.part) % 7 == 2 and ys.min() > 0:
            stamp(inks, stone, LICHEN, ys.min(), xs.min() + 1, {"3": M[3], "4": M[4]})
    if f.fn in f.cube.drips and side:
        paint_drips(f, inks)
    return inks


def paint_drips(f: Face, inks: np.ndarray) -> None:
    """JAPPA moss eave: 1-5px drips hanging from the top edge, 1px dark contact shadow beneath each."""
    h, w = inks.shape
    perim = np.floor((f.P[0, :, 0] + f.P[0, :, 2]) * PPU).astype(int)
    for i in range(w):
        d = min(DRIP[perim[i] % len(DRIP)], h - 3)
        if d <= 0:
            continue
        inks[0, i] = M[4] if d > 1 else M[3]
        inks[1:d, i] = M[3]
        if d > 1:
            inks[d - 1, i] = M[2]
        inks[d, i] = ID["GS"]
        if d + 1 < h - 1 and inks[d + 1, i] in G[:6]:  # lit stone lip right under the contact shadow
            inks[d + 1, i] = G[int(np.nonzero(G == inks[d + 1, i])[0][0]) + 1]


def paint_moss_top(f: Face) -> np.ndarray:
    tone = np.clip(np.rint(3.6 + sample(MOSS_T, f) - f.ao), 2, 5).astype(int)
    return M[tone]


def paint_moss(f: Face) -> np.ndarray:
    F = 3.0 + 0.85 * f.n[1] + 0.15 * f.n[2] + 0.02 * (f.P[..., 1] - 32.0) + sample(MOSS_T, f)
    return M[np.clip(np.rint(F) - f.ao, 1, 6).astype(int)]


def paint_iron(f: Face) -> np.ndarray:
    h, w, n = f.h, f.w, f.n
    side = abs(n[1]) < 0.7
    vv = (np.arange(h)[:, None] + 0.5) / h
    # Keep dark gothic oiled_iron readable even on back (-Z) faces (min L>=29, crisp lit edge bevel)
    F = 3.15 + 0.95 * n[1] + 0.18 * n[2] + (0.55 * (0.5 - vv) if side else 0.0) + np.zeros((h, w))
    tone = np.clip(np.rint(F) - f.ao, 1 if n[2] > -0.5 else 2, 5).astype(int)
    tone = np.clip(tone - (f.ao if n[2] <= -0.5 else 0), 1, 5)
    inks = I[tone]
    if side and h >= 3:
        inks[0, :] = ID["IB"]  # crisp lit forged edge bevel (metal hard edge only)
        if w >= 8:  # forged diagonal glint, 2px wide
            c0 = int(w * 0.3)
            jj, ii = np.indices((h, w))
            d = ii + jj - c0
            inks[(d >= 0) & (d <= 1) & (jj > 0)] = ID["IB"] if n[2] > -0.5 else I[4]
        if w >= 12 and h >= 3:
            r = max(1, h // 2 - 1)
            for cx in (2, w - 4):
                inks[r : min(h, r + 2), cx : cx + 2] = ID["IV"]
        if w >= 10:
            x0 = int(w * 0.55)
            inks[h - 1, x0 : x0 + 3] = ID["IR"]
    return inks


def paint_glyph(f: Face, inks: np.ndarray, glyph: str, mirror: bool, row: int) -> None:
    g = np.array([[ch == "G" for ch in r] for r in GLYPHS[glyph]], bool)
    if mirror:
        g = g[:, ::-1]
    gh, gw = g.shape
    x0 = (f.w - gw) // 2
    assert row >= 1 and row + gh + 1 <= f.h and x0 >= 1 and x0 + gw + 1 <= f.w, (f.cube.name, f.fn)
    full = np.zeros((f.h, f.w), bool)
    full[row : row + gh, x0 : x0 + gw] = g
    ring = full.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ring |= np.roll(np.roll(full, dy, 0), dx, 1)
    moat = ring & ~full
    inks[moat] = ID["MO"]
    inks[full] = ID["RG"]
    f.locked |= ring


def paint_face(f: Face) -> np.ndarray:
    cube, fn = f.cube, f.fn
    style = cube.styles.get(fn)
    if style and style[0] == "chart":
        rows = CHARTS[style[1]]
        inks = np.array([[ID[CHAR_INK[ch]] for ch in r] for r in rows], int)
        if len(style) > 2 and style[2]:
            inks = inks[:, ::-1].copy()
        assert inks.shape == (f.h, f.w), (cube.name, fn, inks.shape, (f.h, f.w))
        f.locked |= np.isin(inks, [ID["EY"], ID["MO"]])
        return inks
    if cube.mat == "rune_core":
        key, flip = style[1], style[2] if len(style) > 2 else False
        a = np.array([[C[int(ch)] for ch in r] for r in CRYSTAL_CHARTS[key]], int)
        a = a[:, ::-1].copy() if flip else a
        assert a.shape == (f.h, f.w), (cube.name, fn, a.shape, (f.h, f.w))
        return a
    if cube.mat == "oiled_iron":
        return paint_iron(f)
    if cube.mat == "moss":
        return paint_moss(f)
    if fn == "up" and cube.mossy:
        return paint_moss_top(f)
    inks = paint_granite(f)
    if style and style[0] == "rune":
        paint_glyph(f, inks, style[1], style[2], style[3])
    return inks


STEP_DOWN = {int(G[c]): int(G[c - 1]) for c in range(1, 7)}
STEP_DOWN.update({int(M[c]): int(M[c - 1]) for c in range(1, 7)})
STEP_DOWN.update({int(I[c]): int(I[c - 1]) for c in range(1, 6)})
STEP_UP = {v: k for k, v in STEP_DOWN.items()}


def frame_diff(inks: np.ndarray) -> float:
    a = LUT_ALB[inks]
    L = (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]) / 2.55
    bm = np.ones(L.shape, bool)
    bm[1:-1, 1:-1] = False
    return float(L[1:-1, 1:-1].mean() - L[bm].mean())


def balance_frame(inks: np.ndarray, locked: np.ndarray) -> None:
    """Keep border/inner value parity without a frame: settle the ground-side rows (form light from above),
    or lift the sky-side row, one ramp step at a time, only as far as needed."""
    h, w = inks.shape
    if h < 5 or w < 5:
        return
    passes = [(h - 1, slice(None))]
    for row in range(h - 2, h // 3, -1):
        passes += [(row, slice(0, 1)), (row, slice(w - 1, w))]
    for row, cols in passes:
        if frame_diff(inks) >= -6.8:
            break
        seg = inks[row, cols]
        for i in range(seg.shape[0]):
            if not locked[row, cols][i] and int(seg[i]) in STEP_DOWN:
                seg[i] = STEP_DOWN[int(seg[i])]
    if frame_diff(inks) > 6.8:
        seg = inks[0]
        for i in range(w):
            if not locked[0, i] and int(seg[i]) in STEP_UP:
                seg[i] = STEP_UP[int(seg[i])]


# --------------------------------------------------------------------------------------------
# Builder: two-phase (define all cubes -> pack atlas -> paint with world-space AO)
# --------------------------------------------------------------------------------------------
class GolemBuilder:
    def __init__(self) -> None:
        self.cubes: list[Cube] = []
        self.groups: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self.parent: dict[str, str | None] = {}
        self.albedo = np.zeros((ATLAS, ATLAS, 4), np.uint8)
        self.albedo[:] = (84, 90, 84, 255)
        self.normal = np.full((ATLAS, ATLAS, 3), (128, 128, 255), np.uint8)
        self.rough = np.full((ATLAS, ATLAS), 225, np.uint8)
        self.metal = np.zeros((ATLAS, ATLAS), np.uint8)
        self.height = np.full((ATLAS, ATLAS), 128, np.uint8)
        self.emis = np.zeros((ATLAS, ATLAS, 3), np.uint8)
        self.report: dict[str, Any] = {"edge_cage": [], "ppu_out": []}

    def group(self, name: str, origin, parent: str | None = None) -> str:
        self.groups[name] = {"name": name, "origin": [r4(v) for v in origin], "rotation": [0.0, 0.0, 0.0],
                             "uuid": uid(f"grp.{name}"), "children": [], "export": True, "visibility": True}
        self.order.append(name)
        self.parent[name] = parent
        return self.groups[name]["uuid"]

    def cube(self, name: str, group: str, frm, to, mat: str, **kw) -> Cube:
        c = Cube(name, group, frm, to, mat, **kw)
        self.cubes.append(c)
        self.groups[group]["children"].append(c.uuid)
        return c

    def slope(self, name: str, group: str, point, size, rot, mat: str = "granite", **kw) -> Cube:
        ctr = slope_center(point, size, rot)
        frm = [ctr[i] - size[i] / 2 for i in range(3)]
        to = [ctr[i] + size[i] / 2 for i in range(3)]
        return self.cube(name, group, frm, to, mat, origin=ctr, rot=rot, **kw)

    def contact_ao(self, cube: Cube, pts: np.ndarray, n: np.ndarray) -> np.ndarray:
        """World-space contact AO: nudge each texel 0.45 BB off its face; inside another block -> occluded."""
        q = (pts + n * 0.45).reshape(-1, 3)
        hit = np.zeros(len(q), bool)
        for o in self.cubes:
            if o is cube or o.cutout or o.mat == "rune_core":
                continue
            loc = o.to_local(q)
            lo = np.array(o.f) - 0.12
            hi = np.array(o.t) + 0.12
            hit |= np.all((loc >= lo) & (loc <= hi), axis=1)
        return hit.reshape(pts.shape[:2]).astype(int)

    def pack(self) -> list[tuple[Cube, str, int, int, int, int]]:
        reqs = [(c, fn, *c.face_px(fn)) for c in self.cubes for fn in c.faces()]
        reqs.sort(key=lambda r: (-r[3], -r[2], r[0].name, r[1]))
        out, cx, cy, row_h = [], PAD, PAD, 0
        for c, fn, w, h in reqs:
            if cx + w + PAD > ATLAS:
                cx, cy, row_h = PAD, cy + row_h + 2 * PAD, 0
            if cy + h + PAD > ATLAS:
                raise RuntimeError("atlas overflow")
            out.append((c, fn, cx, cy, w, h))
            cx += w + 2 * PAD
            row_h = max(row_h, h)
        return out

    def paint(self) -> dict[str, dict[str, list[int]]]:
        uvs: dict[str, dict[str, list[int]]] = {}
        parts = {g: i for i, g in enumerate(self.order)}
        for c, fn, x0, y0, w, h in self.pack():
            pts, n = c.texels(fn, w, h)
            skip_ao = c.cutout or c.mat == "rune_core" or (c.styles.get(fn, ("",))[0] == "chart")
            ao = np.zeros((h, w), int) if skip_ao else self.contact_ao(c, pts, n)
            f = Face(c, fn, w, h, parts[c.group] * 3 + len(c.name), ao)
            inks = paint_face(f)
            if not skip_ao:
                balance_frame(inks, f.locked)
            uu = (np.arange(w)[None, :] + 0.5) / w - 0.5
            vv = (np.arange(h)[:, None] + 0.5) / h - 0.5
            sweep = np.floor(1.6 * (uu - vv) + 0.5).astype(np.int16)  # one slanted low relief rise per island
            clean_inks(inks, f.locked, sweep)
            ch = channels(inks, sweep)
            hgt = ch["height"]
            for _ in range(8):  # height-only quantisation ties
                hit = np.pad(checker(hgt), ((0, 1), (0, 1)))
                if not hit.any():
                    break
                ys, xs = np.nonzero(hit)
                hgt[ys, xs] = hgt[ys, np.minimum(xs + 1, w - 1)]
            sl = (slice(y0, y0 + h), slice(x0, x0 + w))
            self.albedo[sl] = ch["albedo"]
            self.rough[sl] = ch["rough"]
            self.metal[sl] = ch["metal"]
            self.height[sl] = hgt
            self.emis[sl] = ch["emis"]
            self.normal[sl] = tile_normals(hgt)
            for arr in (self.albedo, self.normal, self.rough, self.metal, self.height, self.emis):
                patch = arr[sl].copy()
                pw = ((1, 1), (1, 1), (0, 0)) if arr.ndim == 3 else ((1, 1), (1, 1))
                arr[y0 - 1 : y0 + h + 1, x0 - 1 : x0 + w + 1] = np.pad(patch, pw, mode="edge")
            uvs.setdefault(c.uuid, {})[fn] = [x0, y0, x0 + w, y0 + h]
            self.qa(c, fn, ch["albedo"], w, h)
        return uvs

    def qa(self, c: Cube, fn: str, alb: np.ndarray, w: int, h: int) -> None:
        if (alb[..., 3] == 255).all() and w >= 5 and h >= 5:
            L = (0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]) / 2.55
            bm = np.ones(L.shape, bool)
            bm[1:-1, 1:-1] = False
            diff = float(L[1:-1, 1:-1].mean() - L[bm].mean())
            if abs(diff) > 6.5:
                self.report["edge_cage"].append((c.name, fn, round(diff, 1)))
        d = [c.t[i] - c.f[i] for i in range(3)]
        au, av = {"north": (0, 1), "south": (0, 1), "east": (2, 1), "west": (2, 1), "up": (0, 2), "down": (0, 2)}[fn]
        if d[au] >= 1.2 and d[av] >= 1.2:
            pu, pv = w / d[au], h / d[av]
            if max(pu / pv, pv / pu) > 1.28 or not (1.25 <= 0.5 * (pu + pv) <= 1.72):
                self.report["ppu_out"].append((c.name, fn, round(pu, 2), round(pv, 2)))

    def outliner(self) -> list[dict[str, Any]]:
        nodes = {n: {**g, "children": list(g["children"])} for n, g in self.groups.items()}
        roots = []
        for n in self.order:
            p = self.parent[n]
            (roots if p is None else nodes[p]["children"]).append(nodes[n])
        return roots


# --------------------------------------------------------------------------------------------
# Sculpt
# --------------------------------------------------------------------------------------------
def sculpt(gb: GolemBuilder) -> None:
    gb.group("root", [0, 0, 0])
    gb.group("pelvis", [0, 12.5, 0], "root")
    gb.group("torso", [0, 16.5, 0], "pelvis")
    gb.group("head", [0, 30.0, 3.2], "torso")
    gb.group("arm_L", [15.5, 31.0, 0.5], "torso")
    gb.group("forearm_L", [16.8, 19.5, 2.0], "arm_L")
    gb.group("arm_R", [-15.5, 31.0, 0.5], "torso")
    gb.group("forearm_R", [-16.8, 19.5, 2.0], "arm_R")
    gb.group("leg_L", [5.6, 12.5, 0.0], "pelvis")
    gb.group("leg_R", [-5.6, 12.5, 0.0], "pelvis")

    # 1. Planted pillar legs: thigh, forged knee band, beveled knee boulder, foot, mossy toe.
    for s, sg, grp in (("L", 1.0, "leg_L"), ("R", -1.0, "leg_R")):
        x0, x1 = (2.6, 8.8) if sg > 0 else (-8.8, -2.6)
        gb.cube(f"thigh_{s}", grp, [x0, 5.8, -3.2], [x1, 13.4, 3.2], "granite", origin=[sg * 5.7, 12.0, 0], rot=[-5, 0, 0])
        gb.cube(f"knee_band_{s}", grp, [x0 - 0.35, 4.6, -3.6], [x1 + 0.35, 6.4, 3.8], "oiled_iron")
        gb.slope(f"knee_cap_{s}", grp, [sg * 5.7, 8.0, 3.9], [5.0, 1.8, 3.4], [48, 0, 0])
        gb.cube(f"foot_{s}", grp, [x0 - 0.4, 0.0, -3.4], [x1 + 0.4, 5.0, 4.4], "granite")
        gb.cube(f"toe_block_{s}", grp, [x0 + 0.1, 0.0, 4.4], [x1 - 0.1, 2.8, 6.4], "granite", mossy=True)

    # 2. Narrow waist + inverted-triangle torso.
    gb.cube("pelvis_block", "pelvis", [-6.0, 12.0, -3.9], [6.0, 17.2, 3.9], "granite")
    gb.cube("waist_iron_belt", "pelvis", [-6.6, 13.8, -4.3], [6.6, 15.9, 4.3], "oiled_iron")
    gb.cube("torso_core_back", "torso", [-8.4, 16.8, -4.8], [8.4, 33.4, 0.6], "granite")
    gb.cube("torso_pillar_L", "torso", [3.8, 16.8, 0.2], [8.9, 33.6, 6.0], "granite", origin=[6.3, 17.0, 3.0], rot=[0, 0, -5],
            styles={"south": ("rune", "A", True, 12)}, drips=("east",))
    gb.cube("torso_pillar_R", "torso", [-8.9, 16.8, 0.2], [-3.8, 33.6, 6.0], "granite", origin=[-6.3, 17.0, 3.0], rot=[0, 0, 5],
            styles={"south": ("rune", "A", False, 12)}, drips=("west",))
    gb.cube("torso_top_arch", "torso", [-10.8, 33.2, -5.8], [10.8, 37.2, 8.6], "granite", origin=[0, 35.0, 1.4], rot=[3.5, 0, 0],
            styles={"south": ("chart", "ARCH_S")}, mossy=True)
    gb.cube("torso_arch_crown", "torso", [-8.0, 36.8, -5.2], [8.0, 38.8, 6.8], "granite", origin=[0, 37.6, 0.8], rot=[3.5, 0, 0], drips=("south", "east", "west"))
    gb.cube("torso_moss_mantle", "torso", [-7.6, 38.2, -5.0], [7.6, 40.0, 5.8], "moss", origin=[0, 38.8, 0.4], rot=[3.5, 0, 0],
            styles={"up": ("chart", "MANTLE_UP")})
    for s, sg in (("L", 1.0), ("R", -1.0)):  # compound-bevel collar boulders sunken cleanly into the cowl step
        gb.slope(f"collar_boulder_{s}", "torso", [sg * 8.75, 37.25, 6.45], [3.6, 2.2, 3.8], [22, 0, -sg * 28], mossy=True)

    # 3. Hollow chest: faceted crystal + compound shards nestled inside forged ribs, cradle and collar.
    cf = {"south": ("crystal", "A"), "west": ("crystal", "A", True), "east": ("crystal", "B"), "north": ("crystal", "B", True),
          "up": ("crystal", "TOP"), "down": ("crystal", "BOT")}
    gb.cube("chest_rune_core", "torso", [-3.0, 19.5, 0.1], [3.0, 26.1, 6.1], "rune_core", origin=[0, 22.8, 3.1], rot=[0, 45, 0], styles=cf)
    sf = {fn: ("crystal", "SHARD_SIDE", fn in ("west", "north")) for fn in ("north", "south", "east", "west")}
    sf.update({"up": ("crystal", "SHARD_CAP"), "down": ("crystal", "SHARD_CAP", True)})
    gb.cube("chest_shard_L", "torso", [0.1, 19.3, 3.6], [2.1, 23.1, 5.6], "rune_core", origin=[1.1, 21.2, 4.6], rot=[0, 45, -26], styles=sf)
    gb.cube("chest_shard_R", "torso", [-2.0, 22.0, 3.5], [0.0, 25.8, 5.5], "rune_core", origin=[-1.0, 23.9, 4.5], rot=[0, 45, 24], styles=sf)
    gb.cube("chest_rib_L", "torso", [2.75, 17.6, 4.9], [3.65, 26.2, 6.2], "oiled_iron", origin=[3.2, 22.0, 5.5], rot=[0, 0, -6])
    gb.cube("chest_rib_R", "torso", [-3.65, 17.6, 4.9], [-2.75, 26.2, 6.2], "oiled_iron", origin=[-3.2, 22.0, 5.5], rot=[0, 0, 6])
    gb.cube("chest_cradle", "torso", [-3.6, 18.4, 1.2], [3.6, 19.6, 6.4], "oiled_iron")
    gb.cube("collar_iron", "torso", [-4.6, 25.9, 1.2], [4.6, 27.0, 6.6], "oiled_iron")

    # 4. Back: hunch boulder with hand-painted moss bevel cap, unbisected spine rune under the clamp.
    gb.cube("back_hunch_boulder", "torso", [-8.2, 26.2, -8.8], [8.2, 36.2, -4.0], "granite", origin=[0, 31.2, -6.0], rot=[-12, 0, 0],
            drips=("north", "east", "west"))
    gb.slope("hunch_bevel", "torso", [0, 36.6, -7.7], [15.6, 2.0, 4.6], [-27, 0, 0], mat="moss", styles={"up": ("chart", "HUNCH_UP")})
    gb.cube("back_spine_ridge", "torso", [-3.4, 17.2, -7.2], [3.4, 27.4, -4.2], "granite", styles={"north": ("rune", "C", False, 4)})
    gb.cube("back_iron_clamp", "torso", [-9.2, 25.6, -8.4], [9.2, 28.2, -4.0], "oiled_iron")

    # 5. Recessed hooded head.
    gb.cube("hood_cheek_L", "torso", [4.1, 26.8, 2.2], [6.4, 33.8, 8.2], "granite", drips=("south",))
    gb.cube("hood_cheek_R", "torso", [-6.4, 26.8, 2.2], [-4.1, 33.8, 8.2], "granite", drips=("south",))
    gb.cube("head_block", "head", [-4.0, 26.6, 1.4], [4.0, 33.2, 7.2], "granite", styles={"south": ("chart", "HEAD_S")})
    gb.cube("head_brow_slab", "head", [-4.4, 32.6, 2.4], [4.4, 34.4, 8.0], "granite", origin=[0, 33.4, 5.2], rot=[4, 0, 0],
            styles={"south": ("chart", "BROW_S")})

    # 6. Asymmetric pauldrons with sunken beveled shoulder boulders, vines, iron horn.
    gb.cube("pauldron_L_base", "arm_L", [12.0, 28.6, -5.0], [20.6, 36.8, 5.2], "granite", origin=[16.0, 32.0, 0], rot=[0, 0, -9], mossy=True)
    gb.slope("pauldron_L_bevel", "arm_L", [19.75, 36.75, 0.1], [3.6, 2.2, 9.2], [0, 0, -52], mossy=True)
    gb.cube("pauldron_L_crag", "arm_L", [13.0, 35.8, -4.2], [19.4, 39.2, 4.0], "granite", origin=[16.2, 37.2, 0], rot=[0, 0, -11], drips=("south", "north", "east", "west"))
    gb.cube("pauldron_L_moss", "arm_L", [12.8, 38.4, -4.0], [19.2, 40.4, 3.6], "moss", origin=[16.2, 39.0, 0], rot=[0, 0, -11],
            styles={"up": ("chart", "PAULDRON_MOSS_UP")})
    gb.cube("pauldron_L_vine_front", "arm_L", [13.4, 21.4, 4.85], [19.4, 29.4, 4.85], "moss", cutout="z",
            styles={"south": ("chart", "VINE_F")}, min_px={"south": (10, 12)})
    gb.cube("pauldron_L_vine_side", "arm_L", [19.55, 21.0, -3.0], [19.55, 29.2, 3.0], "moss", cutout="x",
            styles={"east": ("chart", "VINE_S")}, min_px={"east": (10, 12)})
    gb.cube("pauldron_R_base", "arm_R", [-20.2, 28.8, -4.6], [-12.0, 36.0, 4.8], "granite", origin=[-16.0, 32.0, 0], rot=[0, 0, 8])
    gb.slope("pauldron_R_bevel", "arm_R", [-19.45, 35.85, 0.1], [3.2, 2.2, 8.6], [0, 0, 50])
    gb.cube("pauldron_R_iron_rim", "arm_R", [-20.8, 30.4, -5.1], [-11.8, 33.0, 5.2], "oiled_iron", origin=[-16.0, 32.0, 0], rot=[0, 0, 8])
    gb.cube("pauldron_R_spike_base", "arm_R", [-19.6, 34.4, -2.0], [-16.2, 37.4, 2.0], "oiled_iron", origin=[-17.8, 35.4, 0], rot=[0, 0, 22])
    gb.cube("pauldron_R_spike_tip", "arm_R", [-19.45, 36.8, -1.1], [-17.4, 40.0, 1.1], "oiled_iron", origin=[-17.8, 35.4, 0], rot=[0, 0, 22])
    gb.cube("shoulder_axle_L", "torso", [8.2, 31.4, -2.6], [13.2, 34.8, 2.6], "oiled_iron")
    gb.cube("shoulder_axle_R", "torso", [-13.2, 31.4, -2.6], [-8.2, 34.8, 2.6], "oiled_iron")

    # 7. Gorilla arms: -14 deg forearm + aligned wrist cuff, flush outer forearm boulder bevel, knuckle bevel.
    for s, sg, ga, gf in (("L", 1.0, "arm_L", "forearm_L"), ("R", -1.0, "arm_R", "forearm_R")):
        ux0, ux1 = (13.4, 18.8) if sg > 0 else (-18.8, -13.4)
        fx0, fx1 = (13.6, 21.0) if sg > 0 else (-21.0, -13.6)
        gb.cube(f"upper_arm_{s}", ga, [ux0, 19.0, -2.6], [ux1, 29.6, 3.0], "granite", origin=[sg * 16.0, 29.0, 0.2], rot=[0, 0, sg * 3.5])
        gb.cube(f"elbow_cuff_{s}", ga, [ux0 - 0.15 * sg if sg > 0 else ux0 - 0.35, 18.2, -3.1],
                [ux1 + 0.35 if sg > 0 else ux1 + 0.15, 20.4, 3.5], "oiled_iron")
        gb.cube(f"forearm_block_{s}", gf, [fx0, 9.2, -2.2], [fx1, 19.6, 5.8], "granite", origin=[sg * 17.2, 19.0, 1.8], rot=[-14, 0, 0],
                styles={"south": ("rune", "B", sg > 0, 3)})
        gb.slope(f"forearm_ridge_{s}", gf, [sg * 20.55, 14.9, 2.75], [4.8, 2.2, 5.4], [-14, 0, -sg * 72])
        gb.cube(f"wrist_iron_{s}", gf, [fx0 - 0.3, 8.4, -2.6], [fx1 + 0.3, 10.7, 6.2], "oiled_iron", origin=[sg * 17.2, 19.0, 1.8], rot=[-14, 0, 0])
        gb.cube(f"fist_knuckles_{s}", gf, [fx0 - 0.2, 4.0, -0.4], [fx1 + 0.2, 9.0, 7.6], "granite")
        gb.slope(f"knuckle_bevel_{s}", gf, [sg * 17.3, 9.14, 7.74], [7.2, 1.8, 3.0], [45, 0, 0])
        tx0, tx1 = (11.6, 13.8) if sg > 0 else (-13.8, -11.6)
        gb.cube(f"thumb_block_{s}", gf, [tx0, 4.4, 4.0], [tx1, 7.8, 7.45], "granite")


def kf(t: float, rx: float, ry: float, rz: float) -> dict[str, Any]:
    return {"channel": "rotation", "time": r4(t), "interpolation": "linear",
            "data_points": [{"x": str(r4(rx)), "y": str(r4(ry)), "z": str(r4(rz))}]}


def animations(gb: GolemBuilder) -> list[dict[str, Any]]:
    g = {n: gb.groups[n]["uuid"] for n in gb.order}

    def track(name: str, keys: list[tuple[float, float, float, float]]) -> tuple[str, dict[str, Any]]:
        return g[name], {"name": name, "type": "bone", "keyframes": [kf(*k) for k in keys]}

    idle = dict([
        track("torso", [(0, 0, 0, 0), (1.5, 2.5, 0, 0), (3.0, 0, 0, 0)]),
        track("head", [(0, 0, 0, 0), (1.0, 2.0, 7.0, 0), (2.2, 1.5, -6.0, 0), (3.0, 0, 0, 0)]),
        track("arm_L", [(0, 0, 0, -2), (1.5, 5.0, 0, -4), (3.0, 0, 0, -2)]),
        track("arm_R", [(0, 0, 0, 2), (1.5, -4.0, 0, 4), (3.0, 0, 0, 2)]),
        track("forearm_L", [(0, 0, 0, 0), (1.5, -4.0, 0, 0), (3.0, 0, 0, 0)]),
        track("forearm_R", [(0, 0, 0, 0), (1.5, -3.0, 0, 0), (3.0, 0, 0, 0)]),
    ])
    slam = dict([
        track("torso", [(0, 0, 0, 0), (0.7, -12, 0, 0), (1.05, 18, 0, 0), (1.35, 14, 0, 0), (2.0, 0, 0, 0)]),
        track("head", [(0, 0, 0, 0), (0.7, -6, 0, 0), (1.05, -10, 0, 0), (2.0, 0, 0, 0)]),
        track("arm_L", [(0, 0, 0, 0), (0.7, -125, 0, -8), (1.05, 24, 0, -4), (1.35, 20, 0, -3), (2.0, 0, 0, 0)]),
        track("arm_R", [(0, 0, 0, 0), (0.7, -125, 0, 8), (1.05, 24, 0, 4), (1.35, 20, 0, 3), (2.0, 0, 0, 0)]),
        track("forearm_L", [(0, 0, 0, 0), (0.7, -18, 0, 0), (1.05, 8, 0, 0), (2.0, 0, 0, 0)]),
        track("forearm_R", [(0, 0, 0, 0), (0.7, -18, 0, 0), (1.05, 8, 0, 0), (2.0, 0, 0, 0)]),
        track("leg_L", [(0, 0, 0, 0), (1.05, 5, 0, 0), (2.0, 0, 0, 0)]),
        track("leg_R", [(0, 0, 0, 0), (1.05, -4, 0, 0), (2.0, 0, 0, 0)]),
    ])
    return [
        {"uuid": uid("anim.idle"), "name": "idle", "loop": "loop", "length": 3.0, "animators": idle},
        {"uuid": uid("anim.ground_slam"), "name": "ground_slam", "loop": "loop", "length": 2.0, "animators": slam},
    ]


def save_png(path: Path, arr: np.ndarray, srgb: bool) -> None:
    info = PngImagePlugin.PngInfo()
    if srgb:
        info.add(b"sRGB", bytes([0]))
    Image.fromarray(arr).save(path, format="PNG", pnginfo=info, optimize=True)


def verify_charts() -> None:
    for name, rows in list(CHARTS.items()) + list(CRYSTAL_CHARTS.items()):
        a = np.array([[ord(ch) for ch in r] for r in rows])
        assert not checker(a).any() and not singles(a).any(), f"chart {name} has checkers/singles"


def build(out_dir: Path) -> None:
    verify_charts()
    tex = out_dir / "Textures"
    tex.mkdir(parents=True, exist_ok=True)
    gb = GolemBuilder()
    sculpt(gb)
    uvs = gb.paint()
    elements = []
    for c in gb.cubes:
        elements.append({
            "name": c.name, "type": "cube", "box_uv": False, "rescale": False, "from": c.f, "to": c.t,
            "origin": c.origin, "rotation": c.rot,
            "faces": {fn: {"uv": uvs[c.uuid][fn], "texture": 0} for fn in c.faces()}, "uuid": c.uuid,
        })
    save_png(tex / "albedo.png", gb.albedo, True)
    save_png(tex / "normal.png", gb.normal, False)
    save_png(tex / "roughness.png", gb.rough, False)
    save_png(tex / "metallic.png", gb.metal, False)
    save_png(tex / "height.png", gb.height, False)
    save_png(tex / "emissive.png", gb.emis, True)
    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": "moss_rune_golem",
        "resolution": {"width": ATLAS, "height": ATLAS},
        "elements": elements,
        "groups": [gb.groups[n] for n in gb.order],
        "outliner": gb.outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": animations(gb),
    }
    bb = out_dir / "moss_rune_golem.bbmodel"
    bb.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[moss_rune_golem v5] wrote {bb} (elements={len(elements)}, groups={len(gb.order)}, {ATLAS}x{ATLAS})")
    if gb.report["edge_cage"] or gb.report["ppu_out"]:
        print("[qa]", json.dumps(gb.report))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    build(ap.parse_args().out_dir)


if __name__ == "__main__":
    main()
