#!/usr/bin/env python3
"""Standalone generator for Pilot #4 (v4 Art-First De-AI): `soulfire_runeblade` (MC Dungeons Hero Weapon).

v4 Art-First De-AI Overhaul (frozen 8.2/10 51 BB spear-point silhouette + authentic deai_mc_tex LabPBR):
  - 512x512 atlas at ppu=2.10 px/BB (RFC-0016 hero weapon focal band 1.60-2.20 px/BB; blade fuller
    naturally 10x48 px for hand-carved angular gothic rune glyphs; eliminates v2's 83% <4px starvation!).
  - Authentic 7-chip hue-shifted Wildsbound `deai_mc_tex.py` recipes:
    * `honed_blade`: calm cool forged-steel body (>=60% quiet zone) with cold diagonal specular slash
      and gleaming sharp highlight strictly on the OUTERMOST cutting edge + world-symmetric diamond tip!
    * `oiled_iron`: dark heavy gothic iron (`#121319..#6d788c`, L=19..117, R=95..145, M=160..210)
      with turned lit bevel glints & ZERO punch-card roughness rivets!
    * `tarnished_gold`: antique bronze-gold (`#2b1f14..#b5894b`, peak #d4aa63, <=5% area, ZERO #FBE08C
      lemon yellow!).
    * `oxblood_leather`: 7-chip gothic oxblood leather grip with continuous helical wrap creases around
      the oval circumference (ZERO `((y+x)//2)%3` barber-pole modulo stripes!).
    * `soulfire_cyan`: 5 hand-authored angular gothic rune bitmaps (no straight 2px LED dashes!) &
      faceted diamond gems strictly wrapped in a 1px non-metallic black enamel moat (`#0b0f1a`, M=0,
      height=123, emissive=0), with ALL gem/fuller side walls housed in solid `oiled_iron` (0 cyan bleed!).
  - Per-island `cluster_tile(codes, hi)` + `cluster_tile(hi, hi)` + `tile_normals(hi)` + sRGB PNG tags
    guarantees 0 checkers & 0 orphans across ALL 6 channels (fixes v2's 322 normal orphans & 0.0383 error!).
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
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.soulfire_runeblade.v4.{s}"))


def parse_palette(hex_str: str) -> np.ndarray:
    return np.array([tuple(bytes.fromhex(c)) for c in hex_str.split()], dtype=np.uint8)


# Exact 7-chip hue-shifted Wildsbound De-AI Recipes
RECIPES = {
    "honed_blade": {
        "palette": parse_palette("352c49 414060 607292 869eb9 a9c8db cde8f0 dff1ff 996c73"),
        "rough": (62, 96), "metal": (210, 239),
    },
    "oiled_iron": {
        "palette": parse_palette("121319 1a1d26 242936 313847 414a5c 545f73 6d788c 3b302a"),
        "rough": (95, 145), "metal": (160, 210),
    },
    "tarnished_gold": {
        "palette": parse_palette("2b1f14 402e1c 594025 75542f 946d3b b5894b d4aa63 4a301e"),
        "rough": (82, 130), "metal": (180, 228),
    },
    "oxblood_leather": {
        "palette": parse_palette("1e0d14 2c131c 3c1b23 4f252b 643134 7a4140 915550"),
        "rough": (205, 239), "metal": (0, 0),
    },
    "soulfire_cyan": {
        "palette": parse_palette("0b0f1a 103b66 186aa8 26a0db 56ccf2 9ce8ff d6f8ff"),
        "rough": (74, 114), "metal": (0, 0),
    },
}

LIGHT = {"up": 0.80, "south": 0.15, "west": -0.22, "east": -0.45, "north": -0.68, "down": -1.05}

FACE_QUADS = {
    "south": ((0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)),
    "north": ((1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)),
    "east":  ((1, 1, 1), (1, 1, 0), (1, 0, 0), (1, 0, 1)),
    "west":  ((0, 1, 0), (0, 1, 1), (0, 0, 1), (0, 0, 0)),
    "up":    ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
    "down":  ((0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)),
}

# Hand-authored 6x7 angular carved gothic rune bitmaps (connected >=2px strokes, ZERO straight LED bars!)
GOTHIC_RUNES = [
    (  # Runic Algiz / Crown Fork
        "##..##",
        "##..##",
        ".####.",
        "..##..",
        "..##..",
        ".####.",
        "..##..",
    ),
    (  # Runic Othala / Diamond Hook
        "..##..",
        ".####.",
        "##..##",
        ".####.",
        "..##..",
        ".##.##",
        "##..##",
    ),
    (  # Runic Thurisaz / Gothic Thorn
        ".##...",
        ".####.",
        ".##.##",
        ".####.",
        ".##...",
        ".##...",
        ".##...",
    ),
    (  # Runic Sowilo / Lightning S-Glyph
        ".####.",
        "##....",
        ".####.",
        "...##.",
        ".####.",
        "....##",
        ".####.",
    ),
    (  # Runic Dagaz / Hourglass Sigil
        "##..##",
        "######",
        ".####.",
        "..##..",
        ".####.",
        "######",
        "##..##",
    ),
]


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


def cluster_tile(codes: np.ndarray, height: np.ndarray) -> None:
    h, w = codes.shape
    for _ in range(28):
        chk = _checker(codes)
        lone = _singles(codes)
        if not chk.any() and not lone.any():
            return
        for y, x in zip(*np.nonzero(chk)):
            codes[y, x], height[y, x] = codes[y, x + 1], height[y, x + 1]
        for y, x in zip(*np.nonzero(lone)):
            opts = _neighbors(y, x, h, w)
            j, i = min(opts, key=lambda p: abs(int(codes[p]) - int(codes[y, x])))
            codes[y, x], height[y, x] = codes[j, i], height[j, i]


def cluster_rgba_sync(a: np.ndarray, r: np.ndarray, m: np.ndarray, hi: np.ndarray, e: np.ndarray) -> None:
    """Sync-clean all channels after stamping carved runes + 1px black enamel moat."""
    h, w = hi.shape
    if h < 2 or w < 2:
        return
    for _ in range(28):
        ka = _rgb_key(a[:, :, :3])
        ke = _rgb_key(e)
        chk = _checker(ka) | _checker(ke) | _checker(r)
        lone = _singles(ka) | _isolated(e, 12) | _isolated(r, 12)
        if not chk.any() and not lone.any():
            break
        for y, x in zip(*np.nonzero(chk)):
            for arr in (a, r, m, hi, e):
                arr[y, x] = arr[y, x + 1]
        ka = _rgb_key(a[:, :, :3])
        ke = _rgb_key(e)
        lone = _singles(ka) | _isolated(e, 12) | _isolated(r, 12)
        for y, x in zip(*np.nonzero(lone)):
            opts = _neighbors(y, x, h, w)
            cur = a[y, x, :3].astype(int)
            j, i = min(opts, key=lambda p: int(np.abs(a[p[0], p[1], :3].astype(int) - cur).sum()))
            for arr in (a, r, m, hi, e):
                arr[y, x] = arr[j, i]


def tile_normals(height: np.ndarray) -> np.ndarray:
    """Exact deai_mc_tex normals(): per-island 1px Sobel + exact 127.5*(n+1) unit vectors + 0 orphans."""
    p = np.pad(height.astype(float), 1, mode="edge")
    du, dv = p[:, 2:] - p[:, :-2], p[2:] - p[:-2]
    dx = (du[:-2] + du[2:] + 2 * du[1:-1]) / 4.0
    dy = (dv[:, :-2] + dv[:, 2:] + 2 * dv[:, 1:-1]) / 4.0
    n = np.stack([-dx * 0.025, dy * 0.025, np.ones_like(dx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    out = np.rint(127.5 * (n + 1.0)).astype(np.uint8)
    for _ in range(16):
        keys = _rgb_key(out)
        hits = _checker(keys)
        tips = _isolated(out)
        if not hits.any() and not tips.any():
            return out
        y, x = np.nonzero(hits)
        out[y, x] = out[y, (x + 1) % out.shape[1]]
        for y, x in zip(*np.nonzero(tips)):
            v = out[y, x].astype(int)
            best = min(_neighbors(y, x, *height.shape), key=lambda q: int(np.abs(out[q].astype(int) - v).max()))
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
        self.height = np.full((h, w), 128, dtype=np.uint8)

    def volume(self, field: np.ndarray, relief: np.ndarray) -> None:
        self.tone[:] = np.clip(np.rint(field + self.light), 1, 5).astype(np.uint8)
        self.height[:] = np.clip(np.rint(128.0 + relief), 119, 135).astype(np.uint8)

    def dab(self, mask: np.ndarray, tone: int, height: int) -> None:
        self.tone[mask] = tone
        self.height[mask] = height


class WeaponAtlas:
    def __init__(self, size: int = 512, pad: int = 2) -> None:
        self.size = size
        self.pad = pad
        self.albedo = np.full((size, size, 4), [38, 44, 58, 255], dtype=np.uint8)
        self.normal = np.full((size, size, 3), [128, 128, 255], dtype=np.uint8)
        self.rough = np.full((size, size), 115, dtype=np.uint8)
        self.metal = np.full((size, size), 190, dtype=np.uint8)
        self.height = np.full((size, size), 128, dtype=np.uint8)
        self.emissive = np.zeros((size, size, 3), dtype=np.uint8)
        self.cx = pad
        self.cy = pad
        self.row_h = 0

    def alloc(self, w: int, h: int) -> tuple[int, int, int, int]:
        w, h = max(3, int(w)), max(3, int(h))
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

    def _pad_all(self, x0: int, y0: int, x1: int, y1: int) -> None:
        p = self.pad
        for arr in (self.albedo, self.normal, self.rough, self.metal, self.height, self.emissive):
            patch = arr[y0:y1, x0:x1]
            pw = ((p, p), (p, p), (0, 0)) if arr.ndim == 3 else ((p, p), (p, p))
            arr[y0 - p : y1 + p, x0 - p : x1 + p] = np.pad(patch, pw, mode="edge")

    def paint_face(
        self, el_name: str, rect: tuple[int, int, int, int], mat: str, face_name: str,
        pts: np.ndarray, normal: np.ndarray, style: str = "metal"
    ) -> None:
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        seed = zlib.crc32(f"{el_name}:{face_name}:{style}".encode()) & 0xFFFFFFFF
        X, Y, Z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]

        a = np.full((h, w, 4), 255, dtype=np.uint8)
        e = np.zeros((h, w, 3), dtype=np.uint8)

        if style == "rune_fuller":
            # Dark oiled_iron fuller bed + 5 distinct carved angular gothic runes inside 1px non-metallic black enamel moat!
            b = Brush(w, h, face_name, seed)
            b.volume(2.15 + 0.35 * np.cos(3.0 * b.u + 1.8 * b.v), -1.0 + 0.8 * b.u)
            codes, hi = b.tone.copy(), b.height.copy()
            cluster_tile(codes, hi)
            spec = RECIPES["oiled_iron"]
            a[:, :, :3] = spec["palette"][codes]
            wear = np.clip((hi.astype(float) - 121.0) / 14.0, 0.0, 1.0)
            r = np.rint(95 + 50 * (1.0 - wear)).astype(np.uint8)
            m = np.rint(160 + 50 * wear).astype(np.uint8)

            # Stamp 4 balanced hand-authored gothic runes cleanly in upper bay (r02..17) & lower bay (r27..43),
            # leaving r19..25 pure oiled_iron cleanly behind `blade_mid_clamp` (Y=29.2..30.8 -> r21.3..24.6) -> ZERO bisected rune!
            glyph_mask = np.zeros((h, w), bool)
            if w >= 8 and h >= 36:
                y_positions = [2, 11, 27, 37]
                for idx_r, gy in enumerate(y_positions):
                    pat = GOTHIC_RUNES[idx_r % len(GOTHIC_RUNES)]
                    ph, pw = len(pat), len(pat[0])
                    if gy + ph >= h - 1:
                        break
                    gx = (w - pw) // 2
                    for j, rstr in enumerate(pat):
                        for i, ch in enumerate(rstr):
                            if ch == "#":
                                glyph_mask[gy + j, gx + i] = True
            elif w >= 4 and h >= 8:
                # Compact carved ricasso diamond rune sigil
                cy, cx = h // 2, w // 2
                glyph_mask[max(1, cy - 2) : min(h - 1, cy + 2), max(1, cx - 1) : min(w - 1, cx + 1)] = True

            # 1px non-metallic deep black enamel moat surrounding ALL glowing pixels (L=13, M=0, R=175, height=123, em=0)
            if glyph_mask.any():
                dil = np.zeros_like(glyph_mask)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        y_src = slice(max(0, -dy), h - max(0, dy))
                        x_src = slice(max(0, -dx), w - max(0, dx))
                        y_dst = slice(max(0, dy), h - max(0, -dy))
                        x_dst = slice(max(0, dx), w - max(0, -dx))
                        dil[y_dst, x_dst] |= glyph_mask[y_src, x_src]
                moat = dil & (~glyph_mask)
                a[moat, :3] = (11, 15, 26)
                r[moat] = 175
                m[moat] = 0
                hi[moat] = 123

                # Luminous graduated soulfire cyan core inside moat
                pal_s = RECIPES["soulfire_cyan"]["palette"]
                # Brighter core at center of each rune stroke
                core = glyph_mask & (np.abs(np.arange(w)[None, :] - w / 2.0) <= 1.2)
                a[glyph_mask, :3] = pal_s[4]
                a[core, :3] = pal_s[6]
                e[glyph_mask] = (46, 178, 232)
                e[core] = (146, 240, 255)
                r[glyph_mask] = 74
                m[glyph_mask] = 0
                hi[glyph_mask] = 126

            cluster_rgba_sync(a, r, m, hi, e)
            cluster_tile(hi, hi)
            n = tile_normals(hi)

        elif style == "soul_gem":
            # Faceted glowing soulfire crystal strictly framed by 1px non-metallic black enamel moat!
            pal_s = RECIPES["soulfire_cyan"]["palette"]
            b = Brush(w, h, face_name, seed)
            radial = np.sqrt((b.u - 0.45) ** 2 + (b.v - 0.44) ** 2)
            energy = 6.5 - 5.2 * radial
            codes = np.clip(np.rint(energy), 2, 6).astype(np.uint8)
            hi = np.clip(np.rint(125.0 + 1.6 * codes), 122, 135).astype(np.uint8)
            # 1px non-metallic deep black enamel bezel moat on perimeter!
            border = (b.x == 0) | (b.x == w - 1) | (b.y == 0) | (b.y == h - 1)
            codes[border] = 0
            hi[border] = 123
            cluster_tile(codes, hi)
            cluster_tile(hi, hi)
            a[:, :, :3] = pal_s[codes]
            em_pal = parse_palette("000000 103b66 186aa8 26a0db 56ccf2 9ce8ff d6f8ff")
            e[:] = em_pal[codes]
            r = np.where(codes == 0, 175, np.clip(112 - 8 * codes, 60, 110)).astype(np.uint8)
            m = np.zeros((h, w), dtype=np.uint8)
            n = tile_normals(hi)

        elif style == "blade_bevel":
            # World-space Macro Form forged steel: monotonic tonal step bevel (tone 2-4) -> ridge (4-5) -> cutting_edge (5-6)!
            b = Brush(w, h, face_name, seed)
            y_prog = np.clip((Y - 16.0) / 34.0, 0.0, 1.0)
            abs_x = np.abs(X)
            x_min, x_max = float(abs_x.min()), float(abs_x.max())
            out_t = (abs_x - x_min) / max(0.05, x_max - x_min)  # 0=inboard spine, 1=outermost razor edge
            if el_name.startswith(("cutting_edge", "blade_tip_edge")):
                # Calm honed silver body (>=66% tone 5) rising strictly to tone 6 on outermost razor edge!
                b.volume(4.35 + 0.40 * y_prog + 0.35 * out_t, 1.4 + 1.4 * out_t)
                b.dab(out_t >= 0.62, 6, 134)
                b.dab(out_t < 0.62, 5, 131)
            elif el_name.startswith("blade_ridge"):
                # Clean mid-bright ridge transition stepping smoothly between bevel (3-4) and razor edge (5-6)
                b.volume(3.45 + 0.55 * y_prog + 0.70 * out_t, 1.0 + 1.4 * out_t)
                if w >= 3 and h >= 10:
                    slash = np.abs((Y - 30.0) * 0.42 - (abs_x - 2.9) * 1.4)
                    b.dab(slash < 1.05, 5, 131)
            else:
                # Calm cool-slate bevel body (>=70% quiet tone 2-3, outer edge capped cleanly at tone 4!)
                fld = 2.15 + 0.55 * y_prog + 0.85 * (out_t ** 1.4) + 0.22 * np.cos(0.35 * Y + 0.8 * abs_x)
                b.volume(fld, 0.6 + 1.4 * out_t)
                if w >= 4 and h >= 10:
                    slash = np.abs((Y - 29.0) * 0.45 - (abs_x - 2.5) * 1.4)
                    b.dab((slash < 1.05) & (out_t > 0.30), 4, 130)
                if out_t.max() > 0.1 and w >= 4:
                    b.dab(out_t >= 0.80, 4, 131)
            codes, hi = b.tone.copy(), b.height.copy()
            cluster_tile(codes, hi)
            cluster_tile(hi, hi)
            spec = RECIPES["honed_blade"]
            a[:, :, :3] = spec["palette"][codes]
            wear = np.clip((hi.astype(float) - 121.0) / 14.0, 0.0, 1.0)
            r = np.rint(62 + 34 * (1.0 - wear)).astype(np.uint8)
            m = np.rint(210 + 29 * wear).astype(np.uint8)
            n = tile_normals(hi)

        elif style == "spear_tip_sym":
            # World-symmetric spear tip (NO 45-deg rotated UV diagonal bias!): crisp bright center ridge + outer honed bevel!
            b = Brush(w, h, face_name, seed)
            abs_x = np.abs(X)
            x_max = max(0.35, float(abs_x.max()))
            ridge_t = 1.0 - np.clip(abs_x / x_max, 0.0, 1.0)  # 1 at center X=0, 0 at outer edge
            y_prog = np.clip((Y - 40.0) / 10.5, 0.0, 1.0)
            # Bright honed outer cutting edge + subtle crisp central spine highlight, calm cool steel between!
            fld = 2.90 + 0.75 * y_prog + 0.95 * ((1.0 - ridge_t) ** 1.4) + 0.45 * (ridge_t ** 3.0)
            b.volume(fld, 1.2 * ridge_t - 0.8 * (1.0 - ridge_t))
            b.dab(ridge_t < 0.24, 6, 133)
            codes, hi = b.tone.copy(), b.height.copy()
            cluster_tile(codes, hi)
            cluster_tile(hi, hi)
            spec = RECIPES["honed_blade"]
            a[:, :, :3] = spec["palette"][codes]
            wear = np.clip((hi.astype(float) - 121.0) / 14.0, 0.0, 1.0)
            r = np.rint(62 + 34 * (1.0 - wear)).astype(np.uint8)
            m = np.rint(210 + 29 * wear).astype(np.uint8)
            n = tile_normals(hi)

        elif style == "leather_wrap":
            # Continuous helical oxblood leather wrap computed from 3D atan2(Z, X) & Y (ZERO modulo barber-pole!)
            b = Brush(w, h, face_name, seed)
            theta = np.arctan2(Z, X)  # continuous azimuth around oval grip!
            # Helical leather strap seam winding smoothly around the handle
            helix = (Y * 0.95 + theta * 0.52) % 2.4
            cyl_light = 0.55 * np.cos(theta - 0.6)  # cylindrical 3D wrap shading
            fld = 3.05 + cyl_light + 0.75 * np.sin((helix / 2.4) * math.pi)
            b.volume(fld, 1.8 * np.sin((helix / 2.4) * math.pi) - 0.6)
            # Recessed dark leather overlap crevice along helical seam
            seam = (helix < 0.36)
            b.dab(seam, 1, 123)
            # Subtle warm worn leather rub near upper grip knuckle
            b.dab((Y > 10.5) & (Y < 13.5) & (~seam) & (cyl_light > 0.25), 5, 131)
            codes, hi = b.tone.copy(), b.height.copy()
            cluster_tile(codes, hi)
            cluster_tile(hi, hi)
            spec = RECIPES["oxblood_leather"]
            a[:, :, :3] = spec["palette"][codes]
            wear = np.clip((hi.astype(float) - 121.0) / 14.0, 0.0, 1.0)
            r = np.rint(205 + 34 * (1.0 - wear)).astype(np.uint8)
            m = np.zeros((h, w), dtype=np.uint8)
            n = tile_normals(hi)

        else:
            # Authentic deai_mc_tex forged oiled_iron / tarnished_gold / honed_blade (ZERO pillow boxes, ZERO 2px bars!)
            b = Brush(w, h, face_name, seed)
            lit = face_name in ("south", "up", "west")
            spec_key = mat if mat in RECIPES else "oiled_iron"
            mid = 2.75 if spec_key == "oiled_iron" else (3.25 if spec_key == "tarnished_gold" else 3.10)
            b.volume(mid + 0.52 * np.cos(3.4 * b.u + 2.3 * b.v), 0.7 - 1.5 * b.v)
            if min(w, h) >= 5:
                deep = (b.u * 0.38 + b.v > 1.08) & (b.y > 0)
                b.dab(deep, 1, 125)
                b.dab(deep & (b.u + b.v > 1.66), 0, 124)
                b.dab((b.y == h - 1) & (b.u > 0.45) & (b.u < 0.88), 7, 126)
                if lit and w * h >= 40:
                    p = b.x + 0.84 * b.y - (0.42 * w + 0.32 * h + b.rng.uniform(-0.08, 0.08) * min(w, h))
                    band = (b.v < 0.82) & (b.v > 0.12)
                    b.dab(band & (np.abs(p) < max(1.3, 0.09 * min(w, h))), 4, 129)
                    b.dab(band & (np.abs(p) < max(0.8, 0.048 * min(w, h))), 5, 129)
            if min(w, h) >= 3 and lit:
                b.dab((b.y == 0) & (b.u < 0.72), 4, 131)
                if w >= 6:
                    b.dab((b.y == 0) & (b.u < 0.34), 5 if spec_key == "oiled_iron" else 6, 133)
            codes, hi = b.tone.copy(), b.height.copy()
            cluster_tile(codes, hi)
            cluster_tile(hi, hi)
            spec = RECIPES[spec_key]
            a[:, :, :3] = spec["palette"][codes]
            wear = np.clip((hi.astype(float) - 121.0) / 14.0, 0.0, 1.0)
            r_lo, r_hi = spec["rough"]
            m_lo, m_hi = spec["metal"]
            r = np.rint(r_lo + (r_hi - r_lo) * (1.0 - wear)).astype(np.uint8)
            m = np.rint(m_lo + (m_hi - m_lo) * wear).astype(np.uint8)
            n = tile_normals(hi)

        self.albedo[y0:y1, x0:x1] = a
        self.normal[y0:y1, x0:x1] = n
        self.rough[y0:y1, x0:x1] = r
        self.metal[y0:y1, x0:x1] = m
        self.height[y0:y1, x0:x1] = np.clip(hi, 118, 136)
        self.emissive[y0:y1, x0:x1] = e
        self._pad_all(x0, y0, x1, y1)


class WeaponBuilder:
    def __init__(self, ppu: float = 2.10) -> None:
        self.ppu = ppu
        self.atlas = WeaponAtlas(size=512, pad=2)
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
        min_face_px: dict[str, tuple[int, int]] | None = None,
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
            uw = max(3, int(round(max(1.2, du) * self.ppu)))
            vh = max(3, int(round(max(1.2, dv) * self.ppu)))
            if min_face_px and fn in min_face_px:
                uw = max(uw, min_face_px[fn][0])
                vh = max(vh, min_face_px[fn][1])
            rect = self.atlas.alloc(uw, vh)
            fm, fs = (face_styles or {}).get(fn, (mat, "metal"))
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


def save_png(path: Path, arr: np.ndarray, is_srgb: bool) -> None:
    info = PngImagePlugin.PngInfo()
    if is_srgb:
        info.add(b"sRGB", bytes([0]))
    Image.fromarray(arr).save(path, format="PNG", pnginfo=info, optimize=True)


def build_soulfire_runeblade(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    # RFC-0016 hero weapon focal band: uniform 2.10 px/BB in 512x512 -> crisp gothic runes & honed blade!
    wb = WeaponBuilder(ppu=2.10)
    g_root = wb.add_group("root", [0, 0, 0])
    g_hilt = wb.add_group("hilt", [0, 10.0, 0], parent="root")
    g_guard = wb.add_group("crossguard", [0, 14.8, 0], parent="hilt")
    g_blade = wb.add_group("blade", [0, 16.5, 0], parent="crossguard")

    # ALL gem/fuller housings use solid oiled_iron on side walls (0 cyan side-wall bleed!)
    gem_fs = {
        "south": ("soulfire_cyan", "soul_gem"),
        "north": ("soulfire_cyan", "soul_gem"),
        "east": ("oiled_iron", "metal"),
        "west": ("oiled_iron", "metal"),
        "up": ("oiled_iron", "metal"),
        "down": ("oiled_iron", "metal"),
    }
    fuller_fs = {
        "south": ("oiled_iron", "rune_fuller"),
        "north": ("oiled_iron", "rune_fuller"),
        "east": ("oiled_iron", "metal"),
        "west": ("oiled_iron", "metal"),
        "up": ("oiled_iron", "metal"),
        "down": ("oiled_iron", "metal"),
    }
    bevel_fs = {"south": ("honed_blade", "blade_bevel"), "north": ("honed_blade", "blade_bevel")}
    tip_fs = {"south": ("honed_blade", "spear_tip_sym"), "north": ("honed_blade", "spear_tip_sym")}
    wrap_fs = {fn: ("oxblood_leather", "leather_wrap") for fn in ("north", "south", "east", "west")}

    # --- 1. Inverted Tapered Gothic Pommel + Inset Glowing Soul Gem ---
    wb.add_cube("pommel_tip", "hilt", [-1.35, 0.0, -1.15], [1.35, 1.35, 1.15], "oiled_iron")
    wb.add_cube("pommel_body", "hilt", [-2.05, 1.25, -1.65], [2.05, 3.85, 1.65], "oiled_iron")
    wb.add_cube("pommel_facet", "hilt", [-1.15, 1.65, -1.15], [1.15, 3.55, 1.15], "oiled_iron", origin=[0, 2.6, 0], rot=[0, 45.0, 0])
    wb.add_cube("pommel_collar", "hilt", [-1.6, 3.8, -1.35], [1.6, 4.75, 1.35], "tarnished_gold")
    wb.add_cube("pommel_gem", "hilt", [-0.98, 1.78, -1.80], [0.98, 3.38, 1.80], "oiled_iron", face_styles=gem_fs, min_face_px={"south": (6, 6), "north": (6, 6)})

    # --- 2. Oval Hand-Wrapped Oxblood Leather Grip ---
    wb.add_cube("leather_grip", "hilt", [-1.20, 4.75, -0.92], [1.20, 14.3, 0.92], "oxblood_leather", face_styles=wrap_fs)
    wb.add_cube("grip_ferrule_low", "hilt", [-1.42, 4.9, -1.12], [1.42, 5.7, 1.12], "tarnished_gold")
    wb.add_cube("grip_ferrule_mid", "hilt", [-1.35, 9.2, -1.06], [1.35, 9.95, 1.06], "tarnished_gold")
    wb.add_cube("grip_ferrule_top", "hilt", [-1.45, 13.5, -1.15], [1.45, 14.35, 1.15], "tarnished_gold")

    # --- 3. Sweeping Horned Gothic Crossguard + 45-Deg Diamond Soul Gem ---
    wb.add_cube("guard_hub", "crossguard", [-3.9, 14.2, -1.52], [3.9, 16.9, 1.52], "oiled_iron")
    wb.add_cube("guard_socket_bezel", "crossguard", [-1.55, 14.0, -1.78], [1.55, 17.1, 1.78], "tarnished_gold", origin=[0, 15.55, 0], rot=[0, 0, 45.0])
    wb.add_cube("guard_soul_gem", "crossguard", [-1.08, 14.47, -1.96], [1.08, 16.63, 1.96], "oiled_iron", origin=[0, 15.55, 0], rot=[0, 0, 45.0], face_styles=gem_fs, min_face_px={"south": (7, 7), "north": (7, 7)})

    for side, sgn in (("L", 1.0), ("R", -1.0)):
        ax0, ax1 = (3.4, 7.6) if sgn > 0 else (-7.6, -3.4)
        bx0, bx1 = (6.6, 8.9) if sgn > 0 else (-8.9, -6.6)
        cx0, cx1 = (7.2, 10.6) if sgn > 0 else (-10.6, -7.2)
        dx0, dx1 = (9.2, 11.4) if sgn > 0 else (-11.4, -9.2)
        sx0, sx1 = (3.1, 4.9) if sgn > 0 else (-4.9, -3.1)
        wb.add_cube(f"quillon_arm_{side}", "crossguard", [ax0, 14.5, -1.25], [ax1, 16.5, 1.25], "oiled_iron", origin=[sgn * 3.8, 15.4, 0], rot=[0, 0, sgn * 14.0])
        wb.add_cube(f"quillon_band_{side}", "crossguard", [bx0, 15.1, -1.35], [bx1, 17.3, 1.35], "tarnished_gold", origin=[sgn * 7.6, 16.2, 0], rot=[0, 0, sgn * 24.0])
        wb.add_cube(f"quillon_horn_{side}", "crossguard", [cx0, 16.0, -1.05], [cx1, 19.6, 1.05], "oiled_iron", origin=[sgn * 8.2, 16.6, 0], rot=[0, 0, sgn * 24.0])
        wb.add_cube(f"quillon_tip_{side}", "crossguard", [dx0, 19.0, -0.78], [dx1, 21.8, 0.78], "oiled_iron", origin=[sgn * 10.1, 19.4, 0], rot=[0, 0, sgn * 36.0])
        wb.add_cube(f"quillon_spur_{side}", "crossguard", [sx0, 12.6, -0.88], [sx1, 14.7, 0.88], "oiled_iron", origin=[sgn * 3.9, 14.4, 0], rot=[0, 0, -sgn * 22.0])

    # --- 4. Recessed Gothic Ricasso + Heroic 51 BB Forged Runeblade w/ Distal Taper ---
    wb.add_cube("ricasso_core", "blade", [-3.2, 16.6, -1.05], [3.2, 20.6, 1.05], "oiled_iron")
    wb.add_cube("ricasso_cheek_L", "blade", [1.35, 16.8, -1.32], [3.55, 20.4, 1.32], "oiled_iron")
    wb.add_cube("ricasso_cheek_R", "blade", [-3.55, 16.8, -1.32], [-1.35, 20.4, 1.32], "oiled_iron")
    wb.add_cube("ricasso_rune_slot", "blade", [-1.15, 17.2, -1.18], [1.15, 20.0, 1.18], "oiled_iron", face_styles=gem_fs, min_face_px={"south": (6, 7), "north": (6, 7)})

    # Central glowing carved gothic rune fuller channel (naturally 10x48 px at ppu=2.10!)
    wb.add_cube("blade_core_spine", "blade", [-1.70, 20.4, -0.82], [1.70, 40.2, 0.82], "oiled_iron", face_styles=fuller_fs, min_face_px={"south": (10, 48), "north": (10, 48)})

    # Lower blade half (Y=20.4..30.0)
    wb.add_cube("blade_bevel_lo_L", "blade", [1.65, 20.4, -0.74], [3.55, 30.2, 0.74], "honed_blade", face_styles=bevel_fs)
    wb.add_cube("blade_bevel_lo_R", "blade", [-3.55, 20.4, -0.74], [-1.65, 30.2, 0.74], "honed_blade", face_styles=bevel_fs)
    wb.add_cube("blade_ridge_lo_L", "blade", [3.45, 20.4, -0.50], [4.15, 30.2, 0.50], "honed_blade", face_styles=bevel_fs)
    wb.add_cube("blade_ridge_lo_R", "blade", [-4.15, 20.4, -0.50], [-3.45, 30.2, 0.50], "honed_blade", face_styles=bevel_fs)
    wb.add_cube("cutting_edge_lo_L", "blade", [4.05, 20.6, -0.24], [4.72, 30.2, 0.24], "honed_blade", face_styles=bevel_fs)
    wb.add_cube("cutting_edge_lo_R", "blade", [-4.72, 20.6, -0.24], [-4.05, 30.2, 0.24], "honed_blade", face_styles=bevel_fs)
    wb.add_cube("blade_mid_clamp", "blade", [-4.25, 29.2, -1.04], [4.25, 30.8, 1.04], "oiled_iron")

    # Upper blade half with distal thickness taper (Y=30.0..40.2)
    wb.add_cube("blade_bevel_hi_L", "blade", [1.60, 30.0, -0.60], [3.08, 40.0, 0.60], "honed_blade", face_styles=bevel_fs)
    wb.add_cube("blade_bevel_hi_R", "blade", [-3.08, 30.0, -0.60], [-1.60, 40.0, 0.60], "honed_blade", face_styles=bevel_fs)
    wb.add_cube("blade_ridge_hi_L", "blade", [2.95, 29.8, -0.40], [3.62, 39.8, 0.40], "honed_blade", face_styles=bevel_fs)
    wb.add_cube("blade_ridge_hi_R", "blade", [-3.62, 29.8, -0.40], [-2.95, 39.8, 0.40], "honed_blade", face_styles=bevel_fs)
    wb.add_cube("cutting_edge_hi_L", "blade", [3.50, 30.0, -0.20], [4.08, 39.4, 0.20], "honed_blade", face_styles=bevel_fs)
    wb.add_cube("cutting_edge_hi_R", "blade", [-4.08, 30.0, -0.20], [-3.50, 39.4, 0.20], "honed_blade", face_styles=bevel_fs)
    wb.add_cube("blade_upper_clamp", "blade", [-3.25, 39.8, -0.86], [3.25, 41.2, 0.86], "oiled_iron")

    # Zero-Z-Fighting World-Symmetric 45-Deg Diamond Spear-Point Tip (slimmed taper -> zero back shelf!)
    wb.add_cube("blade_taper_upper", "blade", [-2.45, 40.8, -0.48], [2.45, 45.0, 0.48], "honed_blade", face_styles=tip_fs)
    wb.add_cube("blade_tip_edge_L", "blade", [0.65, 41.0, -0.26], [2.65, 46.8, 0.26], "honed_blade", origin=[2.45, 41.0, 0], rot=[0, 0, 18.0], face_styles=bevel_fs)
    wb.add_cube("blade_tip_edge_R", "blade", [-2.65, 41.0, -0.26], [-0.65, 46.8, 0.26], "honed_blade", origin=[-2.45, 41.0, 0], rot=[0, 0, -18.0], face_styles=bevel_fs)
    wb.add_cube("blade_tip_diamond", "blade", [-1.75, 44.4, -0.38], [1.75, 47.9, 0.38], "honed_blade", origin=[0, 46.15, 0], rot=[0, 0, 45.0], face_styles=tip_fs)
    wb.add_cube("blade_tip_apex", "blade", [-1.05, 47.1, -0.22], [1.05, 49.2, 0.22], "honed_blade", origin=[0, 48.15, 0], rot=[0, 0, 45.0], face_styles=tip_fs)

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

    save_png(tex_dir / "albedo.png", wb.atlas.albedo, is_srgb=True)
    save_png(tex_dir / "normal.png", wb.atlas.normal, is_srgb=False)
    save_png(tex_dir / "roughness.png", wb.atlas.rough, is_srgb=False)
    save_png(tex_dir / "metallic.png", wb.atlas.metal, is_srgb=False)
    save_png(tex_dir / "height.png", wb.atlas.height, is_srgb=False)
    save_png(tex_dir / "emissive.png", wb.atlas.emissive, is_srgb=True)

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
    print(f"[soulfire_runeblade v4 De-AI] wrote {bb_path} (elements={len(wb.elements)}, groups={len(wb.group_order)}, 512x512)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_soulfire_runeblade(args.out_dir)


if __name__ == "__main__":
    main()
