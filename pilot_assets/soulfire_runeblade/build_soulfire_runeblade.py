#!/usr/bin/env python3
"""Standalone generator for Pilot #4 v5.1: `soulfire_runeblade` (MC Dungeons heroic greatsword, labpbr_6ch).

v5.1 Hero re-sculpt + hand-authored indexed LabPBR (zero sin/cos waves, zero random stamps):
  Geometry (~53.8 BB, grounded min_y = 0, zero coplanar Z-fights):
    - Inverted stepped-trapezoid gothic counterweight pommel with sculpted side lugs and an 8x8
      gold-framed recessed soul shard (outer iron chamfer + inset 1px black enamel moat -> edge_cage=0).
    - Lengthened 2H phase-locked double-helix oxblood leather grip (10.0 BB) with sculpted central
      iron/antique-gold waist ring and upper/lower ferrules.
    - Sculpted gothic crossguard: iron hub with stepped upper/lower brows & flanges, recessed 10x10
      45-deg soulfire heart crystal inside a solid dark-iron housing ring over a stepped tarnished-gold
      bezel, multi-segment sweeping horns with paired antique-gold collars, and drooping langet spurs.
    - Stepped ricasso (gold collar -> iron core with engraved gold lozenge -> raised cheeks) bridged to
      the lower blade by 40-deg forged-iron plunge-grind `blade_shoulder_L/R` lugs (zero 90-deg overhang).
    - True stepped diamond cross-section blade (lower +-4.15 -> upper +-3.65, distal Z taper) with deep
      recessed fuller floor (Z=+-0.40) framing 4 unclipped right-reading carved runes on BOTH front and
      back, pure dark iron behind the beveled `blade_mid_clamp` (+ rim, keystone, and gothic spurs).
    - True acute 26.5-deg gothic greatsword point (~7.4 BB tall): symmetric L/R angled bevel, ridge, and
      cutting-edge strips converging cleanly with mathematical zero-overhang flush tip caps and a crisp
      recessed V-chevron fuller termination above Algiz (zero floating stickers, zero white sidewall blowout).
  Textures (512x512, 6 channels):
    - Every pixel is a (material, tone) index; all 6 channels derive strictly via lookup tables.
    - Hand-authored pixel-art matrices on hero faces (fuller rune plate, 10x10 heart crystal, 8x8 pommel
      shard, 12x7 ricasso lozenge); crisp forged upper-bevel catchlights on oiled_iron for full ortho Lit
      readability across Front/Back/Side; monotonic steel tiers + world-space reflection slashes.
    - 0 checkers, 0 orphans across ALL 6 channels both per-face AND whole-atlas gutters, edge_cage={0,0}.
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


def uid(s: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, "mc3d.soulfire_runeblade.v51." + s))


def pal(hex_str: str) -> np.ndarray:
    return np.array([tuple(bytes.fromhex(c)) for c in hex_str.split()], dtype=np.uint8)


# ---------------------------------------------------------------------------------------------
# Material index model: key = MAT * 8 + tone. All 6 channels are exact LUTs of the key.
# ---------------------------------------------------------------------------------------------
MATS = ("iron", "gold", "steel", "leather", "rune", "heart", "enamel")
MI = {m: i for i, m in enumerate(MATS)}

PALETTES = {
    "iron": pal("121319 1a1d26 242936 313847 414a5c 545f73 6d788c 3b302a"),
    "gold": pal("2b1f14 402e1c 594025 75542f 946d3b b5894b d4aa63 4a301e"),
    "steel": pal("352c49 414060 607292 869eb9 a9c8db cde8f0 dff1ff 996c73"),
    "leather": pal("1e0d14 2c131c 3c1b23 4f252b 643134 7a4140 915550 2a1a1e"),
    "rune": pal("0b0f1a 103b66 186aa8 26a0db 56ccf2 9ce8ff d6f8ff 103b66"),
    "heart": pal("0b0f1a 103b66 186aa8 26a0db 56ccf2 9ce8ff d6f8ff 103b66"),
    "enamel": pal("0b0f1a 0b0f1a 0b0f1a 0b0f1a 0b0f1a 0b0f1a 0b0f1a 0b0f1a"),
}
EMIT = {
    # Secondary carved runes stay restrained; the 45-deg crossguard heart crystal is the hero focal light.
    "rune": {2: (10, 56, 108), 3: (16, 95, 165), 4: (26, 125, 188), 5: (52, 168, 218)},
    "heart": {1: (8, 36, 70), 2: (14, 70, 125), 3: (28, 125, 190), 4: (60, 175, 235), 5: (122, 218, 250), 6: (192, 242, 255)},
}


def surface(mat: str, t: int) -> tuple[int, int, int]:
    """(roughness, metallic, height) for a material tone. Higher tone = raised & better burnished."""
    if mat == "iron":
        # Stays strictly inside Wildsbound oiled_iron spec: R 95..145, M 160..210, H 124..131.
        rough = max(95, 145 - 8 * t)
        metal = min(210, 160 + 8 * t)
        return rough, metal, 124 + min(t, 6)
    if mat == "gold":
        return 128 - 6 * t, 182 + 6 * t, 126 + min(t, 6)
    if mat == "steel":
        return 98 - 5 * t, 212 + 4 * t, 125 + min(t, 6)
    if mat == "leather":
        return 238 - 4 * t, 0, 122 + min(t, 6)
    if mat == "rune":
        return 74, 0, 127 if t >= 5 else 126
    if mat == "heart":
        return 112 - 7 * t, 0, 124 + min(t, 6)
    return 175, 0, 123  # non-metallic recessed black enamel moat (M=0, em=0)


NK = len(MATS) * 8
LUT_ALB = np.zeros((NK, 3), np.uint8)
LUT_R = np.zeros(NK, np.uint8)
LUT_M = np.zeros(NK, np.uint8)
LUT_H = np.zeros(NK, np.uint8)
LUT_E = np.zeros((NK, 3), np.uint8)
for _m in MATS:
    for _t in range(8):
        _k = MI[_m] * 8 + _t
        LUT_ALB[_k] = PALETTES[_m][_t]
        LUT_R[_k], LUT_M[_k], LUT_H[_k] = surface(_m, _t)
        LUT_E[_k] = EMIT.get(_m, {}).get(_t, (0, 0, 0))


def K(mat: str, tone: Any) -> Any:
    return MI[mat] * 8 + tone


FACE_LIGHT = {"up": 0.45, "south": 0.15, "north": 0.15, "west": 0.05, "east": 0.05, "down": -0.65}

FACE_QUADS = {
    "south": ((0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)),
    "north": ((1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)),
    "east": ((1, 1, 1), (1, 1, 0), (1, 0, 0), (1, 0, 1)),
    "west": ((0, 1, 0), (0, 1, 1), (0, 0, 1), (0, 0, 0)),
    "up": ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
    "down": ((0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)),
}


def euler_zyx_mat(rot: list[float]) -> np.ndarray:
    rx, ry, rz = [math.radians(float(a)) for a in rot]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ], dtype=np.float64)


def project_face_world(frm, to, orig, rot, face_name, w, h) -> np.ndarray:
    M = euler_zyx_mat(rot)
    o = np.array(orig, dtype=np.float64)

    def corner(ix: int, iy: int, iz: int) -> np.ndarray:
        p = np.array([frm[0] if ix == 0 else to[0], frm[1] if iy == 0 else to[1], frm[2] if iz == 0 else to[2]], dtype=np.float64)
        return M @ (p - o) + o

    c0, c1, _c2, c3 = [corner(*k) for k in FACE_QUADS[face_name]]
    du, dv = c1 - c0, c3 - c0
    u = (np.arange(w, dtype=np.float64) + 0.5) / w
    v = (np.arange(h, dtype=np.float64) + 0.5) / h
    return c0[None, None, :] + u[None, :, None] * du[None, None, :] + v[:, None, None] * dv[None, None, :]


# ---------------------------------------------------------------------------------------------
# Pixel hygiene (identical definitions to deai_mc_tex.py / audit_pilot_deai.py)
# ---------------------------------------------------------------------------------------------
def _rgb_key(c: np.ndarray) -> np.ndarray:
    a = c.astype(np.int32)
    return (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]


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


def _isolated(pixels: np.ndarray, threshold: int = 12) -> np.ndarray:
    p = pixels.astype(np.int16)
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


def _neighbors(y: int, x: int, h: int, w: int) -> list[tuple[int, int]]:
    return [(j, i) for j, i in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)) if 0 <= i < w and 0 <= j < h]


def _defects(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    chk = np.zeros((max(0, keys.shape[0] - 1), max(0, keys.shape[1] - 1)), bool)
    lone = _singles(_rgb_key(LUT_ALB[keys]))
    for arr in (_rgb_key(LUT_ALB[keys]), LUT_R[keys], LUT_M[keys], LUT_H[keys], _rgb_key(LUT_E[keys])):
        chk |= _checker(arr)
    for arr in (LUT_R[keys], LUT_M[keys], LUT_H[keys], LUT_E[keys]):
        lone |= _isolated(arr)
    return chk, lone


def clean_keys(keys: np.ndarray, label: str) -> int:
    h, w = keys.shape
    edits = 0
    if h < 2 or w < 2:
        return 0
    for _ in range(40):
        chk, lone = _defects(keys)
        if not chk.any() and not lone.any():
            return edits
        for y, x in zip(*np.nonzero(chk)):
            keys[y, x] = keys[y, x + 1]
            edits += 1
        _, lone = _defects(keys)
        for y, x in zip(*np.nonzero(lone)):
            cur = int(keys[y, x])
            opts = _neighbors(y, x, h, w)
            j, i = min(opts, key=lambda p: (int(keys[p]) // 8 != cur // 8, abs(int(keys[p]) - cur)))
            keys[y, x] = keys[j, i]
            edits += 1
    raise RuntimeError("unresolved pixel defects on " + label)


def tile_normals(height: np.ndarray) -> np.ndarray:
    """deai_mc_tex normals(): per-island 1px Sobel, exact 127.5*(n+1) unit vectors, 0 orphans."""
    p = np.pad(height.astype(float), 1, mode="edge")
    du, dv = p[:, 2:] - p[:, :-2], p[2:] - p[:-2]
    dx = (du[:-2] + du[2:] + 2 * du[1:-1]) / 4.0
    dy = (dv[:, :-2] + dv[:, 2:] + 2 * dv[:, 1:-1]) / 4.0
    n = np.stack([-dx * 0.025, dy * 0.025, np.ones_like(dx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    out = np.rint(127.5 * (n + 1.0)).astype(np.uint8)
    for _ in range(24):
        hits = _checker(_rgb_key(out))
        tips = _isolated(out)
        if not hits.any() and not tips.any():
            return out
        y, x = np.nonzero(hits)
        out[y, x] = out[y, (x + 1) % out.shape[1]]
        for y, x in zip(*np.nonzero(tips)):
            v = out[y, x].astype(int)
            best = min(_neighbors(y, x, *height.shape), key=lambda q: int(np.abs(out[q].astype(int) - v).max()))
            out[y, x] = out[best]
    raise RuntimeError("unresolved normal quantization")


# ---------------------------------------------------------------------------------------------
# Hand-authored pixel-art index matrices (natively 0 checkers, 0 orphans, 0 edge cages)
# ---------------------------------------------------------------------------------------------
# 5x7 carved gothic Elder Futhark runes: '#' = cyan rune stroke (tone 3), '@' = bright core (tone 5), '.' = black enamel.
# NOTE: Both south (+Z) and north (-Z) Blockbench face quads already map u0->u1 left-to-right when viewed
# directly from outside, so we NEVER fliplr runes on north (fixes P1-1 backwards runes in Back (-Z)!).
GOTHIC_RUNES = {
    "algiz": (
        "#...#",
        "##.##",
        ".#@#.",
        "..@..",
        "..@..",
        ".#@#.",
        ".#.#.",
    ),
    "othala": (
        ".@@@.",
        "##.##",
        "##.##",
        ".@@@.",
        ".#@#.",
        "##.##",
        "#...#",
    ),
    "thurisaz": (
        ".@...",
        ".@...",
        ".@#..",
        ".@##.",
        ".@#..",
        ".@...",
        ".@...",
    ),
    "sowilo": (
        "..###",
        ".##..",
        "##...",
        ".#@@.",
        "...##",
        "..##.",
        "###..",
    ),
}

# 10x10 Hero Crossguard Heart Crystal:
#   - Outer 1px ring: beveled forged iron chamfer ('U'=iron tone 6 upper-left, 'T'=iron tone 5 lower-right)
#     balancing mean border L (~42) with interior L (~42) -> edge_cage = 0!
#   - 2nd ring: unbroken 1px non-metallic #0b0f1a black enamel moat ('m', M=0, em=0) wrapping the crystal!
#   - Inner 6x6: faceted soulfire diamond with lit crown (4..5), white-hot 2x2 table (6), shaded pavilion (2..3).
HEART_GEM = (
    "UUUUUUUUUT",
    "UmmmmmmmmT",
    "Um444444mT",
    "Um455552mT",
    "Um456632mT",
    "Um456632mT",
    "Um453332mT",
    "Um422222mT",
    "UmmmmmmmmT",
    "UTTTTTTTTT",
)

# 8x8 Pommel Soul Shard:
#   - Outer 1px ring: forged iron inner chamfer ('T'=iron tone 5 upper-left, 'S'=iron tone 4 lower-right)
#     balancing mean border L (~32) with interior L (~31) -> edge_cage = 0!
#   - 2nd ring: unbroken 1px non-metallic #0b0f1a black enamel moat ('m', M=0, em=0).
#   - Inner 4x4: dimmer tertiary soulfire shard (rune tones 2..5).
POMMEL_SHARD = (
    "TTTTTTTS",
    "TmmmmmmS",
    "Tm4444mS",
    "Tm4552mS",
    "Tm4552mS",
    "Tm2222mS",
    "TmmmmmmS",
    "TSSSSSSS",
)

# 12x7 Ricasso Core: dark forged oiled iron with an engraved raised antique-gold lozenge.
# digits = iron tones 0..6, letters a..g = gold tones 0..6.
RICASSO = (
    "665554444433",
    "444333333322",
    "3333dddd3322",
    "33ddeeeedd22",
    "33ddeffedd22",
    "3322dddd2222",
    "332222222222",
)


def matrix_keys(rows: tuple[str, ...], base: str, w: int, h: int, label: str) -> np.ndarray:
    if len(rows) != h or any(len(r) != w for r in rows):
        raise RuntimeError(label + " matrix must be " + str(w) + "x" + str(h))
    out = np.zeros((h, w), np.int16)
    iron_map = {"S": 4, "T": 5, "U": 6}
    for j, row in enumerate(rows):
        for i, ch in enumerate(row):
            if ch.isdigit():
                t = int(ch)
                out[j, i] = K("enamel", 0) if (base in ("heart", "rune") and t == 0) else K(base, t)
            elif "a" <= ch <= "g":
                out[j, i] = K("gold", ord(ch) - ord("a"))
            elif ch in iron_map:
                out[j, i] = K("iron", iron_map[ch])
            elif ch == "m":
                out[j, i] = K("enamel", 0)
            else:
                raise RuntimeError("bad matrix char " + ch)
    return out


def fuller_keys(w: int, h: int) -> np.ndarray:
    """9x52 fuller rune plate: symmetric dark iron walls, 4 right-reading carved runes, pure iron behind clamp."""
    if (w, h) != (9, 52):
        raise RuntimeError("fuller face must be 9x52, got " + str((w, h)))
    out = np.full((h, w), K("iron", 2), np.int16)
    # Symmetric forged side walls framing the recessed rune channel (no single-sided bias!)
    out[:, 0] = K("iron", 3)
    out[:, 8] = K("iron", 3)
    # Upper bay r03..21 (Algiz + Othala), pure dark iron r22..28 behind blade_mid_clamp (r23.6..27.4),
    # lower bay r29..47 (Thurisaz + Sowilo), clean bottom buffer r48..51 above ricasso.
    layout = (("algiz", 3), ("othala", 13), ("thurisaz", 29), ("sowilo", 39))
    for name, top in layout:
        glyph = GOTHIC_RUNES[name]
        out[top:top + 9, 1:8] = K("enamel", 0)
        for j, row in enumerate(glyph):
            for i, ch in enumerate(row):
                if ch == "#":
                    out[top + 1 + j, 2 + i] = K("rune", 3)
                elif ch == "@":
                    out[top + 1 + j, 2 + i] = K("rune", 5)
    return out


# ---------------------------------------------------------------------------------------------
# Rule painters (quiet linear model-space form shading; zero trig waves, zero random stamps)
# ---------------------------------------------------------------------------------------------
def metal_keys(mat: str, face: str, w: int, h: int) -> np.ndarray:
    """Authentic forged oiled_iron / tarnished_gold with crisp bevel catchlights in ALL ortho views."""
    y, _x = np.indices((h, w))
    v = (y + 0.5) / h
    if mat == "iron":
        if face == "down":
            tone = np.full((h, w), 1, np.int16)
            return K(mat, tone).astype(np.int16)
        if face == "up":
            tone = np.where(v < 0.45, 4, 3).astype(np.int16)
            if h >= 3 and w >= 3:
                run = max(2, int(round(0.70 * w)))
                if w - run < 2:
                    run = w
                tone[0, :run] = 5
                hi_run = max(2, int(round(0.40 * w)))
                if run - hi_run >= 2 or hi_run == run:
                    tone[0, :hi_run] = 6
            return K(mat, tone).astype(np.int16)
        # Hero & side faces (south, north, east, west): deep quiet belly (tone 1..2) + crisp bevel glint (5..6)!
        # Both south and north receive symmetrical forged catchlights so Front (+Z) & Back (-Z) read cleanly.
        if h >= 5:
            tone = np.where(v < 0.36, 3, np.where(v < 0.78, 2, 1)).astype(np.int16)
        elif h == 4:
            tone = np.where(v < 0.50, 3, 2).astype(np.int16)
        else:
            tone = np.full((h, w), 2, np.int16)
        if h >= 3 and w >= 3:
            run = max(2, int(round(0.74 * w)))
            if w - run < 2:
                run = w
            tone[0, :run] = 5
            hi_run = max(2, int(round(0.42 * w)))
            if run - hi_run < 2:
                hi_run = run
            tone[0, :hi_run] = 6
            # On tall iron faces (h >= 6), step row 1 cleanly to tone 4 under the brightest bevel catchlight.
            if h >= 6 and hi_run >= 2:
                tone[1, :hi_run] = 4
            # On east/west side faces (Side +X readability), add a 2px-wide vertical leading chamfer.
            if face in ("east", "west") and h >= 5 and w >= 5:
                cols = (0, 1) if face == "east" else (w - 2, w - 1)
                top_n = max(3, int(round(0.55 * h)))
                tone[1:top_n, cols[0]] = 4
                tone[1:top_n, cols[1]] = 4
        return K(mat, tone).astype(np.int16)

    # tarnished_gold: rich antique bronze-gold (max tone 6 = #d4aa63, L=173.8 <= 174, zero lemon yellow)
    if face == "down":
        return np.full((h, w), K("gold", 2), np.int16)
    field = 3.25 + FACE_LIGHT[face] + 1.0 * (0.5 - v)
    tone = np.clip(np.rint(field), 2, 4).astype(np.int16)
    if h >= 3 and w >= 3:
        run = max(2, int(round(0.68 * w)))
        if w - run < 2:
            run = w
        tone[0, :run] = 5
        hi_run = max(2, int(round(0.36 * w)))
        if run - hi_run < 2:
            hi_run = run
        tone[0, :hi_run] = 6
    return K("gold", tone).astype(np.int16)


GRIP_OFFSET = {"south": 0, "east": 4, "north": 8, "west": 12}
GRIP_SEQ = (1, 3, 4, 4)  # overlap crevice, under-shadow, quiet oxblood leather body x2


def grip_keys(face: str, w: int, h: int) -> np.ndarray:
    if face not in GRIP_OFFSET:
        return np.full((h, w), K("leather", 2), np.int16)
    if w != 4:
        raise RuntimeError("grip side faces must be 4px wide for exact helix phase lock")
    y, x = np.indices((h, w))
    s = GRIP_OFFSET[face] + x  # continuous 16-texel perimeter index S -> E -> N -> W
    band = (y + s // 2) % 4
    tone = np.array(GRIP_SEQ, np.int16)[band]
    # Subtle warm hand-worn leather crests on upper and lower 2H grip zones
    if face in ("south", "west", "north"):
        rub = (band == 2) & (((y >= 4) & (y <= 7)) | ((y >= 13) & (y <= 16)))
        tone[rub] = 5
    return K("leather", tone).astype(np.int16)


BLADE_SLASHES = (28.6, 41.4)  # world reflection planes: Y = Y0 + 0.85 * X (lower-left -> upper-right)


def blade_keys(el: dict[str, Any], face: str, w: int, h: int, pts: np.ndarray) -> np.ndarray:
    name = el["name"]
    X, Y = pts[:, :, 0], pts[:, :, 1]
    cx = 0.5 * (el["from"][0] + el["to"][0])
    outward = "east" if cx > 0 else "west"
    inward = "west" if cx > 0 else "east"
    kind = "edge" if name.startswith("cutting_edge") else ("ridge" if name.startswith("blade_ridge") else "bevel")
    if face in ("south", "north"):
        ax = np.abs(X)
        lo, hi = abs(el["from"][0]), abs(el["to"][0])
        lo, hi = min(lo, hi), max(lo, hi)
        t = (ax - lo) / max(1e-4, hi - lo)
        if kind == "bevel":
            tone = np.full((h, w), 2)
        elif kind == "ridge":
            tone = np.full((h, w), 4)
        else:
            tone = np.where(t < 0.66, 5, 6)
        if kind != "edge":
            for y0 in BLADE_SLASHES:
                d = Y - (y0 + 0.85 * X)
                slash = (d >= 0.0) & (d < 1.0)
                tone = np.where(slash, np.minimum(tone + 1, 6), tone)
        return K("steel", tone.astype(np.int16)).astype(np.int16)
    if face == outward:
        # Tone 5 on thin honed cutting-edge sidewall avoids pure-white blowout in Top-3/4 while gleaming cleanly.
        tone = {"edge": 5, "ridge": 4, "bevel": 2}[kind]
        return np.full((h, w), K("steel", tone), np.int16)
    if face == inward and kind == "bevel":
        return np.full((h, w), K("iron", 3), np.int16)  # fuller recess wall
    if face == "down":
        return np.full((h, w), K("steel", 2), np.int16)
    return np.full((h, w), K("steel", 3), np.int16)


def tip_strip_keys(el: dict[str, Any], style: str, face: str, w: int, h: int, pts: np.ndarray) -> np.ndarray:
    """Seamless monotonic forged steel continuing bevel (2->3) / ridge (4) / edge (5->6) along 26.5-deg tip."""
    is_left = el["name"].endswith("_L")
    outward = "east" if is_left else "west"
    inward = "west" if is_left else "east"
    Y = pts[:, :, 1]
    if face in ("south", "north"):
        if style == "tip_bevel":
            # Calm cool steel (tone 2) stepping cleanly to tone 3 near the converging spear crown
            tone = np.where(Y > 50.1, 3, 2)
        elif style == "tip_ridge":
            tone = np.full((h, w), 4)
        else:  # tip_edge: inner 66% tone 5, outermost razor 34% tone 6 (world-symmetric L & R!)
            _y, x = np.indices((h, w))
            u = (x + 0.5) / w
            # On south, east (+X) is right (u->1); on north, east (+X) is left (u->0).
            out_u = u if ((face == "south") == is_left) else (1.0 - u)
            tone = np.where(out_u >= 0.64, 6, 5)
        return K("steel", tone.astype(np.int16)).astype(np.int16)
    if face == outward:
        # Tone 5 on thin tip-edge sidewall prevents Top-3/4 white bar blowout while preserving crisp razor edge!
        tone = {"tip_edge": 5, "tip_ridge": 4, "tip_bevel": 2}[style]
        return np.full((h, w), K("steel", tone), np.int16)
    if face == inward and style == "tip_bevel":
        return np.full((h, w), K("iron", 3), np.int16)  # V-chevron fuller wall above Algiz
    return np.full((h, w), K("steel", {"tip_edge": 5, "tip_ridge": 4, "tip_bevel": 2}[style]), np.int16)


def tip_cap_keys(el: dict[str, Any], face: str, w: int, h: int) -> np.ndarray:
    name = el["name"]
    if face in ("south", "north"):
        tone = {"blade_tip_apex": 6, "blade_tip_ridge_cap": 4, "blade_tip_bevel_cap": 3}[name]
    else:
        tone = {"blade_tip_apex": 5, "blade_tip_ridge_cap": 4, "blade_tip_bevel_cap": 3}[name]
    return np.full((h, w), K("steel", tone), np.int16)


# ---------------------------------------------------------------------------------------------
# Atlas + builder (2px edge padding + 2px neutral separator -> 0/0 defects across full atlas!)
# ---------------------------------------------------------------------------------------------
BG = {"albedo": (38, 44, 58, 255), "normal": (128, 128, 255), "rough": 115, "metal": 190, "height": 128}


class Atlas:
    def __init__(self, size: int = 512, pad: int = 2, sep: int = 2) -> None:
        self.size, self.pad, self.sep = size, pad, sep
        self.albedo = np.zeros((size, size, 4), np.uint8)
        self.albedo[:] = BG["albedo"]
        self.normal = np.zeros((size, size, 3), np.uint8)
        self.normal[:] = BG["normal"]
        self.rough = np.full((size, size), BG["rough"], np.uint8)
        self.metal = np.full((size, size), BG["metal"], np.uint8)
        self.height = np.full((size, size), BG["height"], np.uint8)
        self.emissive = np.zeros((size, size, 3), np.uint8)
        self.cx = self.cy = pad
        self.row_h = 0
        self.edits = 0
        self.edit_log: list[str] = []

    def alloc(self, w: int, h: int) -> tuple[int, int, int, int]:
        step = self.pad * 2 + self.sep
        if self.cx + w + self.pad > self.size:
            self.cx = self.pad
            self.cy += self.row_h + step
            self.row_h = 0
        if self.cy + h + self.pad > self.size:
            raise RuntimeError("atlas overflow")
        x0, y0 = self.cx, self.cy
        self.cx += w + step
        self.row_h = max(self.row_h, h)
        return x0, y0, x0 + w, y0 + h

    def put(self, rect: tuple[int, int, int, int], keys: np.ndarray, label: str) -> None:
        x0, y0, x1, y1 = rect
        keys = keys.astype(np.int16)
        n_ed = clean_keys(keys, label)
        self.edits += n_ed
        if n_ed:
            self.edit_log.append(label + ":" + str(n_ed))
        hi = LUT_H[keys]
        n = tile_normals(hi)
        self.albedo[y0:y1, x0:x1, :3] = LUT_ALB[keys]
        self.albedo[y0:y1, x0:x1, 3] = 255
        self.normal[y0:y1, x0:x1] = n
        self.rough[y0:y1, x0:x1] = LUT_R[keys]
        self.metal[y0:y1, x0:x1] = LUT_M[keys]
        self.height[y0:y1, x0:x1] = hi
        self.emissive[y0:y1, x0:x1] = LUT_E[keys]
        p = self.pad
        for arr in (self.albedo, self.normal, self.rough, self.metal, self.height, self.emissive):
            patch = arr[y0:y1, x0:x1]
            pw = ((p, p), (p, p), (0, 0)) if arr.ndim == 3 else ((p, p), (p, p))
            arr[y0 - p:y1 + p, x0 - p:x1 + p] = np.pad(patch, pw, mode="edge")


class WeaponBuilder:
    def __init__(self, ppu: float = 2.10) -> None:
        self.ppu = ppu
        self.atlas = Atlas()
        self.elements: list[dict[str, Any]] = []
        self.groups: dict[str, dict[str, Any]] = {}
        self.group_order: list[str] = []
        self.group_parent: dict[str, Any] = {}

    def add_group(self, name: str, origin: list[float], parent: Any = None) -> str:
        g_uid = uid("grp." + name)
        self.groups[name] = {
            "name": name, "origin": [r4(x) for x in origin], "rotation": [0.0, 0.0, 0.0],
            "uuid": g_uid, "children": [], "export": True, "visibility": True,
        }
        self.group_order.append(name)
        self.group_parent[name] = parent
        return g_uid

    def add_cube(self, name: str, group: str, frm: list[float], to: list[float], style: str,
                 origin: Any = None, rot: Any = None, min_px: Any = None) -> None:
        f = [r4(min(frm[i], to[i])) for i in range(3)]
        t = [r4(max(frm[i], to[i])) for i in range(3)]
        dims = [t[i] - f[i] for i in range(3)]
        orig = [r4(x) for x in (origin if origin is not None else [(f[i] + t[i]) / 2.0 for i in range(3)])]
        rvec = [r4(x) for x in (rot or [0, 0, 0])]
        el = {"name": name, "type": "cube", "box_uv": False, "rescale": False,
              "from": f, "to": t, "origin": orig, "rotation": rvec, "faces": {}, "uuid": uid("el." + name)}
        fdims = {
            "north": (dims[0], dims[1]), "south": (dims[0], dims[1]),
            "east": (dims[2], dims[1]), "west": (dims[2], dims[1]),
            "up": (dims[0], dims[2]), "down": (dims[0], dims[2]),
        }
        for fn, (du, dv) in fdims.items():
            uw = max(3, int(round(max(1.2, du) * self.ppu)))
            vh = max(3, int(round(max(1.2, dv) * self.ppu)))
            if min_px and fn in min_px:
                uw, vh = max(uw, min_px[fn][0]), max(vh, min_px[fn][1])
            rect = self.atlas.alloc(uw, vh)
            pts = project_face_world(f, t, orig, rvec, fn, uw, vh)
            keys = self.paint(el, style, fn, uw, vh, pts)
            self.atlas.put(rect, keys, name + "." + fn)
            el["faces"][fn] = {"uv": [rect[0], rect[1], rect[2], rect[3]], "texture": 0}
        self.elements.append(el)
        self.groups[group]["children"].append(el["uuid"])

    @staticmethod
    def paint(el: dict[str, Any], style: str, face: str, w: int, h: int, pts: np.ndarray) -> np.ndarray:
        hero = face in ("south", "north")
        if style in ("iron", "gold"):
            return metal_keys(style, face, w, h)
        if style == "grip":
            return grip_keys(face, w, h)
        if style == "blade":
            return blade_keys(el, face, w, h, pts)
        if style in ("tip_edge", "tip_ridge", "tip_bevel"):
            return tip_strip_keys(el, style, face, w, h, pts)
        if style == "tip_cap":
            return tip_cap_keys(el, face, w, h)
        if style == "fuller":
            return fuller_keys(w, h) if hero else np.full((h, w), K("iron", 2), np.int16)
        if style == "fuller_floor":
            return np.full((h, w), K("iron", 2), np.int16)
        if style == "heart":
            return matrix_keys(HEART_GEM, "heart", w, h, "heart") if hero else np.full((h, w), K("iron", 2), np.int16)
        if style == "shard":
            return matrix_keys(POMMEL_SHARD, "rune", w, h, "shard") if hero else np.full((h, w), K("iron", 2), np.int16)
        if style == "ricasso":
            return matrix_keys(RICASSO, "iron", w, h, "ricasso") if hero else metal_keys("iron", face, w, h)
        raise RuntimeError("unknown style " + style)

    def build_outliner(self) -> list[dict[str, Any]]:
        nodes = {n: {**g, "children": list(g["children"])} for n, g in self.groups.items()}
        roots = []
        for n in self.group_order:
            p = self.group_parent[n]
            (roots if p is None else nodes[p]["children"]).append(nodes[n])
        return roots


def chain(wb: WeaponBuilder, group: str, tag: str, sgn: float, start: tuple[float, float], segs: list[tuple]) -> None:
    """Sweeping horn / lug: each segment pivots on the previous joint (single-axis Z rotation, mirrored)."""
    jx, jy = start
    for name, style, length, theta, hh, z, ov, advance in segs:
        x0, x1 = jx - ov, jx + length
        if sgn > 0:
            frm, to, orig, rz = [x0, jy - hh / 2, -z], [x1, jy + hh / 2, z], [jx, jy, 0], theta
        else:
            frm, to, orig, rz = [-x1, jy - hh / 2, -z], [-x0, jy + hh / 2, z], [-jx, jy, 0], -theta
        wb.add_cube(name + "_" + tag, group, frm, to, style, origin=orig, rot=[0, 0, rz])
        if advance:
            jx += length * math.cos(math.radians(theta))
            jy += length * math.sin(math.radians(theta))


def kf_rot(t: float, rx: float, ry: float, rz: float) -> dict[str, Any]:
    return {"channel": "rotation", "time": r4(t), "interpolation": "linear",
            "data_points": [{"x": str(r4(rx)), "y": str(r4(ry)), "z": str(r4(rz))}]}


def save_png(path: Path, arr: np.ndarray, is_srgb: bool) -> None:
    info = PngImagePlugin.PngInfo()
    if is_srgb:
        info.add(b"sRGB", bytes([0]))
    Image.fromarray(arr).save(path, format="PNG", pnginfo=info, optimize=True)


def build_soulfire_runeblade(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    wb = WeaponBuilder(ppu=2.10)
    wb.add_group("root", [0, 0, 0])
    g_hilt = wb.add_group("hilt", [0, 9.8, 0], parent="root")
    wb.add_group("crossguard", [0, 16.6, 0], parent="hilt")
    wb.add_group("blade", [0, 22.2, 0], parent="crossguard")

    # --- 1. Inverted stepped-trapezoid gothic counterweight pommel + 8x8 recessed soul shard ---
    wb.add_cube("pommel_finial", "hilt", [-0.85, 0.0, -0.85], [0.85, 0.90, 0.85], "iron")
    wb.add_cube("pommel_base", "hilt", [-1.45, 0.80, -1.18], [1.45, 1.62, 1.18], "iron")
    wb.add_cube("pommel_body", "hilt", [-2.20, 1.50, -1.48], [2.20, 4.10, 1.48], "iron")
    wb.add_cube("pommel_flank_L", "hilt", [2.10, 2.00, -1.14], [2.46, 3.65, 1.14], "iron")
    wb.add_cube("pommel_flank_R", "hilt", [-2.46, 2.00, -1.14], [-2.10, 3.65, 1.14], "iron")
    wb.add_cube("pommel_shoulder", "hilt", [-2.54, 3.90, -1.28], [2.54, 4.52, 1.28], "iron")
    wb.add_cube("pommel_collar", "hilt", [-1.52, 4.42, -1.22], [1.52, 5.02, 1.22], "gold")
    wb.add_cube("pommel_frame_top", "hilt", [-1.14, 3.48, -1.72], [1.14, 3.88, 1.72], "gold")
    wb.add_cube("pommel_frame_bot", "hilt", [-1.14, 1.72, -1.72], [1.14, 2.12, 1.72], "gold")
    wb.add_cube("pommel_frame_L", "hilt", [0.74, 2.06, -1.68], [1.10, 3.54, 1.68], "gold")
    wb.add_cube("pommel_frame_R", "hilt", [-1.10, 2.06, -1.68], [-0.74, 3.54, 1.68], "gold")
    wb.add_cube("pommel_shard", "hilt", [-0.76, 2.10, -1.60], [0.76, 3.50, 1.60], "shard",
                min_px={"south": (8, 8), "north": (8, 8)})

    # --- 2. Lengthened 2H phase-locked double-helix oxblood leather grip (+2.2 BB) + central waist ring ---
    wb.add_cube("leather_grip", "hilt", [-1.00, 4.90, -1.00], [1.00, 14.90, 1.00], "grip")
    wb.add_cube("grip_ferrule_low", "hilt", [-1.28, 5.00, -1.28], [1.28, 5.68, 1.28], "gold")
    wb.add_cube("grip_waist_iron", "hilt", [-1.24, 9.48, -1.24], [1.24, 10.32, 1.24], "iron")
    wb.add_cube("grip_waist_band", "hilt", [-1.36, 9.68, -1.36], [1.36, 10.12, 1.36], "gold")
    wb.add_cube("grip_ferrule_top", "hilt", [-1.32, 13.78, -1.32], [1.32, 14.48, 1.32], "gold")

    # --- 3. Gothic crossguard: hub, brows, flanges, recessed 10x10 45-deg heart crystal in iron housing ---
    wb.add_cube("guard_collar_low", "crossguard", [-2.12, 14.30, -1.58], [2.12, 14.92, 1.58], "gold")
    wb.add_cube("guard_hub", "crossguard", [-3.20, 14.70, -1.45], [3.20, 18.50, 1.45], "iron")
    wb.add_cube("guard_brow_top", "crossguard", [-2.85, 18.18, -1.58], [2.85, 18.62, 1.58], "iron")
    wb.add_cube("guard_brow_bot", "crossguard", [-2.65, 14.58, -1.54], [2.65, 15.02, 1.54], "iron")
    wb.add_cube("guard_flange_L", "crossguard", [3.00, 15.20, -1.62], [3.52, 18.40, 1.62], "iron")
    wb.add_cube("guard_flange_R", "crossguard", [-3.52, 15.20, -1.62], [-3.00, 18.40, 1.62], "iron")

    hc = [0.0, 16.60, 0.0]
    rz45 = [0, 0, 45.0]
    wb.add_cube("guard_heart_bezel", "crossguard", [-1.78, 14.82, -1.64], [1.78, 18.38, 1.64], "gold", origin=hc, rot=rz45)
    wb.add_cube("guard_housing_top", "crossguard", [-1.48, 17.66, -2.20], [1.48, 18.08, 2.20], "iron", origin=hc, rot=rz45)
    wb.add_cube("guard_housing_bot", "crossguard", [-1.48, 15.12, -2.20], [1.48, 15.54, 2.20], "iron", origin=hc, rot=rz45)
    wb.add_cube("guard_housing_L", "crossguard", [1.06, 15.50, -2.14], [1.44, 17.70, 2.14], "iron", origin=hc, rot=rz45)
    wb.add_cube("guard_housing_R", "crossguard", [-1.44, 15.50, -2.14], [-1.06, 17.70, 2.14], "iron", origin=hc, rot=rz45)
    wb.add_cube("guard_soul_heart", "crossguard", [-1.08, 15.52, -2.00], [1.08, 17.68, 2.00], "heart", origin=hc, rot=rz45,
                min_px={"south": (10, 10), "north": (10, 10)})

    horn = [
        ("quillon_arm", "iron", 2.9, 0.0, 2.2, 1.20, 0.4, True),
        ("quillon_collar_a", "gold", 0.25, 10.0, 2.8, 1.38, 0.25, False),
        ("quillon_collar_b", "gold", 0.50, 10.0, 2.45, 1.28, 0.50, False),
        ("quillon_mid", "iron", 2.7, 20.0, 1.75, 0.98, 0.3, True),
        ("quillon_collar_c", "gold", 0.22, 31.0, 2.2, 1.14, 0.22, False),
        ("quillon_collar_d", "gold", 0.43, 31.0, 1.95, 1.06, 0.43, False),
        ("quillon_horn", "iron", 2.3, 42.0, 1.30, 0.80, 0.3, True),
        ("quillon_tip", "iron", 1.7, 62.0, 0.92, 0.60, 0.25, True),
        ("quillon_point", "iron", 1.0, 78.0, 0.56, 0.42, 0.2, True),
    ]
    spur = [("quillon_spur", "iron", 1.9, -60.0, 1.05, 0.78, 0.3, True)]
    for tag, sgn in (("L", 1.0), ("R", -1.0)):
        chain(wb, "crossguard", tag, sgn, (2.9, 16.8), horn)
        chain(wb, "crossguard", tag, sgn, (2.5, 15.1), spur)

    # --- 4. Stepped ricasso + 40-deg gothic plunge-grind blade shoulders (bridging +-2.95 -> +-4.15) ---
    wb.add_cube("ricasso_collar", "blade", [-3.30, 18.30, -1.32], [3.30, 19.10, 1.32], "gold")
    wb.add_cube("ricasso_core", "blade", [-2.75, 19.00, -1.12], [2.75, 22.40, 1.12], "ricasso")
    wb.add_cube("ricasso_cheek_L", "blade", [2.35, 19.04, -1.24], [2.95, 22.30, 1.24], "iron")
    wb.add_cube("ricasso_cheek_R", "blade", [-2.95, 19.04, -1.24], [-2.35, 22.30, 1.24], "iron")
    shoulder = [("blade_shoulder", "iron", 1.68, 40.0, 0.84, 0.86, 0.40, True)]
    for tag, sgn in (("L", 1.0), ("R", -1.0)):
        chain(wb, "blade", tag, sgn, (2.60, 21.60), shoulder)

    # --- 5. Slimmer heroic diamond cross-section blade (lower +-4.15 -> upper +-3.65, zero coplanar faces) ---
    wb.add_cube("blade_fuller", "blade", [-1.74, 22.20, -0.40], [1.74, 46.90, 0.40], "fuller",
                min_px={"south": (9, 52), "north": (9, 52)})
    # Recessed dark-iron V-chevron backing behind the converging 26.5-deg tip bevels (Y=46.8..50.0)
    wb.add_cube("blade_fuller_chevron", "blade", [-1.48, 46.80, -0.38], [1.48, 48.95, 0.38], "fuller_floor")
    wb.add_cube("blade_fuller_apex", "blade", [-0.50, 48.85, -0.36], [0.50, 50.00, 0.36], "fuller_floor")

    lower = (
        ("blade_bevel_lo", 1.70, 2.85, 22.00, 34.90, 0.76),
        ("blade_ridge_lo", 2.80, 3.60, 22.15, 34.82, 0.52),
        ("cutting_edge_lo", 3.55, 4.15, 22.32, 34.74, 0.28),
    )
    upper = (
        ("blade_bevel_hi", 1.70, 2.65, 35.02, 46.85, 0.66),
        ("blade_ridge_hi", 2.60, 3.25, 35.10, 46.75, 0.46),
        ("cutting_edge_hi", 3.20, 3.65, 35.18, 46.65, 0.24),
    )
    for parts in (lower, upper):
        for name, xa, xb, y0, y1, z in parts:
            wb.add_cube(name + "_L", "blade", [xa, y0, -z], [xb, y1, z], "blade")
            wb.add_cube(name + "_R", "blade", [-xb, y0, -z], [-xa, y1, z], "blade")

    # Mid-blade clamp: strictly wider than upper edge (+-3.65) and staggered in X/Y/Z from lower edge (+-4.15)
    wb.add_cube("blade_mid_clamp", "blade", [-3.94, 33.90, -0.98], [3.94, 35.70, 0.98], "iron")
    wb.add_cube("blade_mid_clamp_rim", "blade", [-4.45, 34.25, -0.82], [4.45, 35.35, 0.82], "iron")
    wb.add_cube("blade_mid_keystone", "blade", [-1.05, 34.18, -1.10], [1.05, 35.42, 1.10], "gold")
    clamp_spur = [("blade_clamp_spur", "iron", 1.32, -28.0, 0.76, 0.48, 0.25, True)]
    for tag, sgn in (("L", 1.0), ("R", -1.0)):
        chain(wb, "blade", tag, sgn, (4.25, 34.80), clamp_spur)

    # --- 6. True acute 26.5-deg gothic greatsword point (~7.4 BB tall, zero shelf, zero overhang) ---
    # Each L/R angled strip pivots on its outer-base corner (x_out, y_s), rotates +-26.5 deg inward,
    # and stops at t_max = x_out/sin(a) - w_bar*cot(2a) so its top-inner corner lands flush on the
    # opposite outer bevel line (zero rabbit ears!). L and R stagger by 0.01 BB in Z (zero Z-fighting).
    tip_deg = 26.5
    sa = math.sin(math.radians(tip_deg))
    ca = math.cos(math.radians(tip_deg))
    cot2a = 1.0 / math.tan(math.radians(2.0 * tip_deg))
    tip_layers = (
        ("blade_tip_edge", "tip_edge", 3.65, 46.65, 0.48, 0.22, 0.21),
        ("blade_tip_ridge", "tip_ridge", 3.25, 46.75, 0.72, 0.44, 0.43),
        ("blade_tip_bevel", "tip_bevel", 2.65, 46.85, 1.05, 0.64, 0.63),
    )
    for base_name, style, x_out, y_s, w_bar, z_l, z_r in tip_layers:
        t_len = x_out / sa - w_bar * cot2a
        wb.add_cube(base_name + "_L", "blade",
                    [x_out - w_bar, y_s, -z_l], [x_out, y_s + t_len, z_l],
                    style, origin=[x_out, y_s, 0.0], rot=[0.0, 0.0, tip_deg])
        wb.add_cube(base_name + "_R", "blade",
                    [-x_out, y_s, -z_r], [-(x_out - w_bar), y_s + t_len, z_r],
                    style, origin=[-x_out, y_s, 0.0], rot=[0.0, 0.0, -tip_deg])

    # Flush 45-deg micro-caps sealing the tiny converged crown of each 26.5-deg tier (strictly recessed in Z)
    for cap_name, x_out, y_s, w_bar, z_cap in (
        ("blade_tip_apex", 3.65, 46.65, 0.48, 0.19),
        ("blade_tip_ridge_cap", 3.25, 46.75, 0.72, 0.41),
        ("blade_tip_bevel_cap", 2.65, 46.85, 1.05, 0.60),
    ):
        t_len = x_out / sa - w_bar * cot2a
        x_top = x_out - t_len * sa
        y_top = y_s + t_len * ca
        # Half-diagonal d = 2 * x_top places the 45-deg upper edge flush through (+-x_top, y_top)
        # with peak at y_top + x_top (strictly inside the 26.5-deg wedge!).
        d = 2.0 * x_top
        s = d / math.sqrt(2.0)
        yc = y_top - x_top
        wb.add_cube(cap_name, "blade", [-s, yc - s, -z_cap], [s, yc + s, z_cap],
                    "tip_cap", origin=[0.0, yc, 0.0], rot=rz45)

    animations = [
        {
            "uuid": uid("anim.idle"), "name": "idle", "loop": "loop", "length": 2.4,
            "animators": {g_hilt: {"name": "hilt", "type": "bone", "keyframes": [
                kf_rot(0.0, 0, 0, 0), kf_rot(0.6, 1.5, 3.0, -1.2), kf_rot(1.2, 0, 6.0, 0),
                kf_rot(1.8, -1.5, 3.0, 1.2), kf_rot(2.4, 0, 0, 0)]}},
        },
        {
            "uuid": uid("anim.heavy_cleave"), "name": "heavy_cleave", "loop": "loop", "length": 1.8,
            "animators": {g_hilt: {"name": "hilt", "type": "bone", "keyframes": [
                kf_rot(0.0, 0, 0, 0), kf_rot(0.5, -62.0, 0, 14.0), kf_rot(0.68, -70.0, 0, 16.0),
                kf_rot(0.86, 78.0, 0, -18.0), kf_rot(1.1, 70.0, 0, -14.0), kf_rot(1.8, 0, 0, 0)]}},
        },
    ]

    at = wb.atlas
    save_png(tex_dir / "albedo.png", at.albedo, True)
    save_png(tex_dir / "normal.png", at.normal, False)
    save_png(tex_dir / "roughness.png", at.rough, False)
    save_png(tex_dir / "metallic.png", at.metal, False)
    save_png(tex_dir / "height.png", at.height, False)
    save_png(tex_dir / "emissive.png", at.emissive, True)

    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": "soulfire_runeblade",
        "resolution": {"width": 512, "height": 512},
        "elements": wb.elements,
        "groups": [wb.groups[n] for n in wb.group_order],
        "outliner": wb.build_outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": animations,
    }
    bb_path = out_dir / "soulfire_runeblade.bbmodel"
    bb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n_rot = sum(1 for e in wb.elements if any(abs(a) > 1e-4 for a in e["rotation"]))
    print("[soulfire_runeblade v5.1] wrote " + str(bb_path) + " elements=" + str(len(wb.elements))
          + " rotated=" + str(n_rot) + " atlas_rows_used=" + str(at.cy + at.row_h) + " cleanup_edits=" + str(at.edits)
          + " " + ",".join(at.edit_log))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_soulfire_runeblade(args.out_dir)


if __name__ == "__main__":
    main()
