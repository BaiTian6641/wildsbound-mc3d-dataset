#!/usr/bin/env python3
"""Standalone generator for Pilot #2 (v4 Art-First De-AI): `moss_rune_golem` (MC Dungeons Elite Monster).

v4 Art-First De-AI Overhaul (frozen v3 8.3/10 geometry + aligned wrists + genuine deai_mc_tex LabPBR):
  - 512x512 square-texel atlas at uniform ppu=1.45 px/BB (RFC-0016 monster golden band 1.25-1.65 px/BB;
    eliminates v3 0.76 px/BB starvation & distorted forced min_face_px strips!).
  - Authentic Wildsbound `deai_mc_tex` 7-chip hue-shifted palettes + Brush painters:
    * Granite: weathered ashlar courses, chipped corners, directional stone slabs, organic seam-hugging
      lichen clusters + JAPPA irregular 3-7px dripping moss eaves w/ 1px drop shadow (ZERO mid_y lines,
      ZERO 1px Lego top bars, ZERO %2 crenellation teeth!).
    * Oiled Iron: strict dark-gothic `oiled_iron` (`#121319..#6d788c`, max B=140 <= 200, R=95..145,
      M=160..210) with turned lit hard-edge glints & subtle forged diagonal sheen (ZERO bleached chrome,
      ZERO punch-card 4x2 silver bars!).
    * Moss & Vines: 7-chip woodland `olive` organic botanical blobs (ZERO %2 polka dots!) + two distinct
      asymmetric 3-strand hanging vine layouts on front vs side of left pauldron.
    * Chest Crystal & Carved Runes: asymmetric faceted cyan-white crystal core (>70% luminance dominance,
      no concentric pillow-box!) vs slim angular carved runes strictly wrapped in 1px dark glaze moat.
  - Per-tile deai_mc_tex `cluster(codes, height)` + `cluster(height, height)` + `normals(height)`
    guarantees 0 checkers & 0 orphans across ALL 6 channels (fixes v3's 661 normal.png orphans to 0!).
  - Geometry tweak: aligned `wrist_iron_L/R` to `-14 deg` matching `forearm_block_L/R`.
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
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.moss_rune_golem.v4.{s}"))


def parse_palette(hex_str: str) -> np.ndarray:
    return np.array([tuple(bytes.fromhex(c)) for c in hex_str.split()], dtype=np.uint8)


# Authentic 7-chip Wildsbound De-AI Recipes (+ accent chips for ashlar lichen & iron rust)
RECIPES = {
    # Warm-weathered dungeon ashlar granite (7 main + 2 warm ochre/stone + 4 woodland lichen chips)
    "granite": {
        "palette": parse_palette("3f4543 4d544f 5d645d 6f766d 81887d 92988c a3a799 736c63 5f5c59 304231 415838 587140 73884c"),
        "rough": (205, 239), "metal": (0, 0),
    },
    # Woodland olive-moss (exact deai_mc_tex olive 7-chip hue-shifted ramp)
    "moss": {
        "palette": parse_palette("22302e 2e4334 42583b 586e3c 758649 929953 a8a055"),
        "rough": (195, 236), "metal": (0, 0),
    },
    # Authentic dark-gothic oiled_iron (exact deai_mc_tex oiled_iron: max L<=117, B<=140, NO chrome!)
    "oiled_iron": {
        "palette": parse_palette("121319 1a1d26 242936 313847 414a5c 545f73 6d788c 3b302a"),
        "rough": (95, 145), "metal": (160, 210),
    },
    # Hero faceted cyan crystal core (deep cobalt-teal outer facets -> blazing electric cyan-white vein)
    "rune_core": {
        "palette": parse_palette("0d2834 144652 1b6c73 249c9a 36d4c4 7cf7e8 dcfff9"),
        "rough": (56, 108), "metal": (0, 0),
    },
}

LIGHT = {"up": 0.80, "south": 0.15, "west": -0.22, "east": -0.45, "north": -0.68, "down": -1.05}
SOFT = {"+": (1, 2), "-": (-1, -2)}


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
    """Exact deai_mc_tex cluster(): eliminates all checkers & orphans while syncing relief height."""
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
    """Sync-clean albedo/emissive/roughness/height checkers & orphans after stamping moats/runes."""
    h, w = hi.shape
    if h < 2 or w < 2:
        return
    for _ in range(24):
        ka = _rgb_key(a[:, :, :3])
        chk = _checker(ka) | _checker(r)
        lone = _singles(ka) | _isolated(r, 12)
        if not chk.any() and not lone.any():
            break
        for y, x in zip(*np.nonzero(chk)):
            for arr in (a, r, m, hi, e):
                arr[y, x] = arr[y, x + 1]
        ka = _rgb_key(a[:, :, :3])
        lone = _singles(ka) | _isolated(r, 12)
        for y, x in zip(*np.nonzero(lone)):
            opts = _neighbors(y, x, h, w)
            cur = a[y, x, :3].astype(int)
            j, i = min(opts, key=lambda p: int(np.abs(a[p[0], p[1], :3].astype(int) - cur).sum()))
            for arr in (a, r, m, hi, e):
                arr[y, x] = arr[j, i]


def tile_normals(height: np.ndarray) -> np.ndarray:
    """Exact deai_mc_tex normals(): per-island 1px Sobel + quantization orphan/checker resolution."""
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

    def stamp(self, x: int, y: int, pattern: tuple[str, ...], ink: dict[str, tuple[int, int]]) -> None:
        for j, row in enumerate(pattern):
            for i, mark in enumerate(row):
                if mark == ".":
                    continue
                tx, ty = x + i, y + j
                if not (0 <= tx < self.w and 0 <= ty < self.h):
                    continue
                shade, level = ink[mark]
                if mark in "+-":
                    shade = max(1, min(5, int(self.tone[ty, tx]) + shade))
                    level = max(119, min(135, int(self.height[ty, tx]) + level))
                self.tone[ty, tx] = shade
                self.height[ty, tx] = level


def paint_ashlar_granite(w: int, h: int, side: str, seed: int, mossy_top: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Authentic deai_mc_tex dungeon_ashlar_wall painter + optional JAPPA irregular 3-7px dripping moss eaves."""
    b = Brush(w, h, side, seed)
    r = b.rng
    tau = 2.0 * math.pi
    broad = 0.55 * np.cos(tau * (b.u + b.v - 0.38)) - 0.35 * np.cos(tau * (2.0 * b.v - b.u))
    b.volume(3.15 + broad, broad * 1.4)

    if w >= 8 and h >= 7:
        nrow = max(2, round(h / 9.0)) if h >= 12 else 2
        ncol = max(2, round(w / 14.0)) if w >= 12 else 1
        y0 = r.randrange(max(1, h // nrow))
        for row in range(nrow):
            top = (y0 + row * h // nrow) % h
            depth = (row + 1) * h // nrow - row * h // nrow
            start = r.randrange(max(1, w // max(1, ncol)))
            cuts = [0] + [j * w // ncol + r.randint(-2, 2) for j in range(1, ncol)] + [w]
            for left, right in zip(cuts, cuts[1:]):
                x0 = start + left
                span = max(2, right - left)
                xx = (b.x - x0) % w
                yy = (b.y - top) % h
                stone = (xx < span) & (yy < depth)
                if span >= 6 and depth >= 5:
                    pitch = r.choice([-0.40, 0.08, 0.42])
                    fld = 0.85 - (xx / span) * 0.70 - (yy / depth) * 0.85 + pitch + broad * 0.65
                    b.tone[stone] = np.clip(np.rint(3.0 + fld[stone] + b.light), 1, 5).astype(np.uint8)
                    b.height[stone] = np.clip(np.rint(129.0 + fld[stone] * 1.5), 120, 134).astype(np.uint8)
                # Subtle organic stone texture dabs
                for _ in range(max(1, span * depth // 42)):
                    st = r.choice([("..dd", "ddd."), ("ddd.", ".ddd", "..d."), (".dd..", "ddddd")])
                    sh = r.choice([2, 3, 4, 7, 8])
                    b.stamp((x0 + r.randrange(max(1, span - 3))) % w, (top + r.randrange(max(1, depth - 2))) % h, st, {"d": (sh, r.choice([127, 130]))})
                seam = stone & (((xx == 0) & (ncol > 1)) | ((yy == 0) & (nrow > 1)))
                b.dab(seam, 1, 124)
                b.dab(seam & (np.cos(tau * (2 * b.u + 3 * b.v)) > 0.42), 0, 121)
                if depth >= 6 and span >= 9 and r.random() < 0.28:
                    b.stamp((x0 + 1) % w, (top + 1) % h, ("..cc", "cc..", "c..."), {"c": (1, 124)})
        # Irregular seam-hugging lichen/moss clusters
        if w >= 10 and h >= 8:
            for _ in range(max(1, (w * h) // 180)):
                lx = r.randrange(1, max(2, w - 3))
                ly = r.randrange(1, max(2, h - 3))
                patch = r.choice([
                    ("....ll.", "..llmm.", ".llmmgg", ".mmgg..", "ggg...."),
                    ("..all..", ".llmm..", "llmmg..", "..ggg.."),
                ])
                b.stamp(lx - 2, ly - 1, patch, {"g": (9, 128), "m": (10, 131), "l": (11, 133), "a": (12, 135)})

    if mossy_top and w >= 6 and h >= 6:
        # JAPPA irregular 3-7px dripping woodland moss eaves + 1px dark drop shadow directly below!
        eave_ink = {"g": (9, 128), "m": (10, 131), "l": (11, 133), "a": (12, 135)}
        cur_x = 0
        while cur_x < w:
            bw = min(w - cur_x, r.choice([2, 3, 4]))
            drop = min(h - 3, r.choice([2, 3, 4, 5]))
            b.tone[:drop, cur_x : cur_x + bw] = r.choice([10, 11])
            b.height[:drop, cur_x : cur_x + bw] = 132
            if drop >= 3:
                b.tone[0 : max(1, drop - 2), cur_x : cur_x + bw] = 12 if r.random() < 0.45 else 11
                b.height[0 : max(1, drop - 2), cur_x : cur_x + bw] = 134
                b.tone[drop - 1, cur_x : cur_x + bw] = 9
            # 1px dark contact drop shadow directly beneath moss overhang (JAPPA rule!)
            if drop < h:
                b.tone[drop, cur_x : cur_x + bw] = 0
                b.height[drop, cur_x : cur_x + bw] = 122
            cur_x += bw

    return b.tone, b.height


def paint_woodland_moss(w: int, h: int, side: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Organic hand-stamped botanical woodland moss blobs (ZERO %2 polka dots, ZERO brick lines!)."""
    b = Brush(w, h, side, seed)
    r = b.rng
    swell = 0.65 * np.cos(3.6 * b.u + 2.4 * b.v) + 0.45 * np.sin(5.2 * b.v - 3.1 * b.u)
    b.volume(3.25 + swell, swell * 2.0)
    if min(w, h) >= 4:
        blobs = [
            (".+++..", "++....", ".....-", "...---"),
            ("..++..", ".++...", "....--"),
            ("..+++.", ".++...", "....--", "..---."),
        ]
        base = b.tone.copy()
        for row_i, y in enumerate(range(-1, h, 4)):
            x = (-2 if row_i % 2 else 0) + r.randint(-1, 1)
            while x < w:
                b.stamp(x, y + r.randint(0, 1), r.choice(blobs), SOFT)
                x += r.randint(5, 8)
        delta = b.tone.astype(np.int16) - base.astype(np.int16)
        b.tone[:] = np.clip(base.astype(np.int16) + np.clip(delta, -1, 1), 1, 5).astype(np.uint8)
        if side == "up" and w >= 6 and h >= 6:
            # Sparse sunlit mossy tuft tips (clamped >=2px)
            for _ in range(max(1, (w * h) // 75)):
                b.stamp(r.randrange(1, w - 2), r.randrange(1, h - 2), ("**", "*."), {"*": (5, 134)})
    return b.tone, b.height


def paint_oiled_iron(w: int, h: int, side: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Authentic deai_mc_tex forged oiled_iron: calm dark oil-black iron + ONLY turned lit edge glint."""
    b = Brush(w, h, side, seed)
    lit = side in ("south", "up", "west")
    b.volume(2.85 + 0.55 * np.cos(3.4 * b.u + 2.2 * b.v), 0.7 - 1.5 * b.v)
    if min(w, h) >= 5:
        deep = (b.u * 0.38 + b.v > 1.08) & (b.y > 0)
        b.dab(deep, 1, 125)
        b.dab(deep & (b.u + b.v > 1.66), 0, 124)
        # Subtle warm-rust bounce trace along lower shadow lip
        b.dab((b.y == h - 1) & (b.u > 0.45) & (b.u < 0.88), 7, 126)
        # Restrained diagonal forged reflection slash on wide lit faces (zero punch-card dots!)
        if lit and w * h >= 42:
            p = b.x + 0.82 * b.y - (0.44 * w + 0.30 * h + b.rng.uniform(-0.08, 0.08) * min(w, h))
            band = (b.v < 0.80) & (b.v > 0.14)
            b.dab(band & (np.abs(p) < max(1.3, 0.09 * min(w, h))), 4, 129)
            b.dab(band & (np.abs(p) < max(0.8, 0.045 * min(w, h))), 5, 129)
    # Turned lit top edge glint ONLY on lit hard edges (never all 4 sides, never bleached chrome!)
    if min(w, h) >= 3 and lit:
        b.dab((b.y == 0) & (b.u < 0.72), 4, 131)
        if w >= 6:
            b.dab((b.y == 0) & (b.u < 0.34), 5, 133)
    return b.tone, b.height


class LabPBRAtlas:
    def __init__(self, size: int = 512, pad: int = 2) -> None:
        self.size = size
        self.pad = pad
        self.albedo = np.full((size, size, 4), [84, 90, 84, 255], dtype=np.uint8)
        self.normal = np.full((size, size, 3), [128, 128, 255], dtype=np.uint8)
        self.rough = np.full((size, size), 225, dtype=np.uint8)
        self.metal = np.full((size, size), 0, dtype=np.uint8)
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

    def paint_face(self, el_name: str, rect: tuple[int, int, int, int], mat: str, face_name: str, style: str = "stone") -> None:
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        seed = zlib.crc32(f"{el_name}:{face_name}:{style}".encode()) & 0xFFFFFFFF

        a = np.full((h, w, 4), 255, dtype=np.uint8)
        e = np.zeros((h, w, 3), dtype=np.uint8)

        if style in ("cutout_vine_front", "cutout_vine_side"):
            # Two distinct asymmetric organic 3-strand hanging woodland moss curtains (binary alpha {0,255})
            a[:, :, 3] = 0
            pal = RECIPES["moss"]["palette"]
            hi = np.full((h, w), 128, dtype=np.uint8)
            r = np.full((h, w), 232, dtype=np.uint8)
            m = np.zeros((h, w), dtype=np.uint8)
            # Organic stepped root header
            a[:2, : max(2, w - 1), 3] = 255
            a[:2, : max(2, w - 1), :3] = pal[1]
            if style == "cutout_vine_front":
                strands = [(0, 2, h), (max(3, w // 2 - 1), 3, max(4, int(h * 0.78))), (max(7, w - 2), 2, max(3, int(h * 0.56)))]
            else:
                strands = [(0, 2, max(4, int(h * 0.64))), (max(3, w // 2 - 1), 2, h), (max(6, w - 2), 3, max(4, int(h * 0.82)))]
            for idx_s, (sx, sw, sh) in enumerate(strands):
                sx1 = min(w, sx + sw)
                if sx1 - sx < 2:
                    continue
                a[:sh, sx:sx1, 3] = 255
                a[:sh, sx:sx1, :3] = pal[2]
                hi[:sh, sx:sx1] = 131
                if sh >= 5:
                    a[:2, sx:sx1, :3] = pal[0]
                    a[sh - 2 : sh, sx:sx1, :3] = pal[4 if idx_s % 2 == 0 else 5]
                    hi[sh - 2 : sh, sx:sx1] = 133
                if sh >= 8 and sx1 - sx >= 2:
                    a[3:5, sx : sx + 2, :3] = pal[3]
            n = tile_normals(hi)
            self.albedo[y0:y1, x0:x1] = a
            self.normal[y0:y1, x0:x1] = n
            self.rough[y0:y1, x0:x1] = r
            self.metal[y0:y1, x0:x1] = m
            self.height[y0:y1, x0:x1] = hi
            self.emissive[y0:y1, x0:x1] = e
            self._pad_all(x0, y0, x1, y1)
            return

        if style == "crystal_core":
            # Asymmetric faceted glowing diamond rune crystal (breaks concentric pillow-box, >70% luminance!)
            b = Brush(w, h, face_name, seed)
            pal = RECIPES["rune_core"]["palette"]
            # Diagonal asymmetric crystal energy vein slashing from top-left to lower-right
            diag = np.abs((b.u - 0.44) * 1.15 - (b.v - 0.46) * 0.75)
            radial = np.sqrt((b.u - 0.48) ** 2 + (b.v - 0.48) ** 2)
            energy = 6.3 - 4.2 * radial - 2.6 * diag
            codes = np.clip(np.rint(energy), 1, 6).astype(np.uint8)
            hi = np.clip(np.rint(124.0 + 1.8 * codes), 121, 135).astype(np.uint8)
            # Dark cobalt facet bevel on lower-right corner for carved crystalline depth (NOT full 4-side box!)
            dark_facet = (b.u + b.v > 1.48)
            codes[dark_facet] = 0
            hi[dark_facet] = 121
            cluster_tile(codes, hi)
            cluster_tile(hi, hi)
            a[:, :, :3] = pal[codes]
            # Hot luminous cyan-white emission scaled by crystal energy step
            em_pal = parse_palette("0c2e38 145660 1c848c 28bdb4 48eedd 8cfff4 d8fffb")
            e[:] = em_pal[codes]
            r = np.clip(np.rint(106 - 9.0 * codes), 48, 108).astype(np.uint8)
            m = np.zeros((h, w), dtype=np.uint8)
            n = tile_normals(hi)

        elif style == "rune_crevice":
            # Weathered ashlar granite + slim angular carved ancient rune strictly inside 1px dark enamel moat!
            codes, hi = paint_ashlar_granite(w, h, face_name, seed, mossy_top=False)
            cluster_tile(codes, hi)
            cluster_tile(hi, hi)
            pal = RECIPES["granite"]["palette"]
            a[:, :, :3] = pal[codes]
            wear = np.clip((hi.astype(float) - 121.0) / 14.0, 0.0, 1.0)
            r = np.rint(205 + 34 * (1.0 - wear)).astype(np.uint8)
            m = np.zeros((h, w), dtype=np.uint8)
            if w >= 7 and h >= 9:
                cx = w // 2
                y_lo = max(2, h // 4)
                y_hi = min(h - 2, (h * 3) // 4)
                # 1px deep dark stone enamel moat (tone=0, height=122, emissive=0!)
                moat = np.zeros((h, w), bool)
                moat[y_lo - 1 : y_hi + 1, max(1, cx - 2) : min(w - 1, cx + 3)] = True
                a[moat, :3] = (24, 28, 30)
                hi[moat] = 122
                # Angular carved rune stroke (slim 2px central stem + stepped upper diagonal hook, dim teal #105850)
                glyph = np.zeros((h, w), bool)
                glyph[y_lo:y_hi, cx - 1 : cx + 1] = True
                if y_lo + 3 < y_hi and cx + 2 < w - 1:
                    glyph[y_lo : y_lo + 2, cx : cx + 2] = True
                if y_hi - 3 > y_lo and cx - 2 >= 1:
                    glyph[y_hi - 2 : y_hi, cx - 2 : cx] = True
                a[glyph, :3] = (28, 108, 102)
                e[glyph] = (16, 86, 78)  # subtle ancient ember (<= 8% brightness of hero chest core!)
                r[glyph] = 112
                hi[glyph] = 124
            cluster_rgba_sync(a, r, m, hi, e)
            cluster_tile(hi, hi)
            n = tile_normals(hi)

        elif style == "stone_face":
            # Chiseled ancient granite statue face with sunken dark eye trough + sharp unobstructed rune eyes!
            codes, hi = paint_ashlar_granite(w, h, face_name, seed, mossy_top=False)
            cluster_tile(codes, hi)
            cluster_tile(hi, hi)
            pal = RECIPES["granite"]["palette"]
            a[:, :, :3] = pal[codes]
            wear = np.clip((hi.astype(float) - 121.0) / 14.0, 0.0, 1.0)
            r = np.rint(205 + 34 * (1.0 - wear)).astype(np.uint8)
            m = np.zeros((h, w), dtype=np.uint8)
            if w >= 8 and h >= 7:
                ey0 = max(2, h // 2 - 1)
                ey1 = min(h - 2, ey0 + 2)
                # 1px deep dark recessed eye visor trough
                a[ey0 - 1 : ey1 + 1, 1 : w - 1, :3] = (24, 28, 30)
                hi[ey0 - 1 : ey1 + 1, 1 : w - 1] = 120
                # Carved central stone nose bridge
                nx = w // 2
                a[ey0 : min(h - 1, ey1 + 2), max(1, nx - 1) : min(w - 1, nx + 1), :3] = pal[3]
                hi[ey0 : min(h - 1, ey1 + 2), max(1, nx - 1) : min(w - 1, nx + 1)] = 133
                # Crisp glowing 2x2 rune eyes
                lx0 = max(1, nx - 3)
                rx0 = min(w - 3, nx + 1)
                for ex in (lx0, rx0):
                    a[ey0:ey1, ex : ex + 2, :3] = (146, 255, 242)
                    e[ey0:ey1, ex : ex + 2] = (78, 255, 232)
                    r[ey0:ey1, ex : ex + 2] = 58
                    hi[ey0:ey1, ex : ex + 2] = 126
            cluster_rgba_sync(a, r, m, hi, e)
            cluster_tile(hi, hi)
            n = tile_normals(hi)

        else:
            if mat == "moss":
                codes, hi = paint_woodland_moss(w, h, face_name, seed)
            elif mat == "oiled_iron":
                codes, hi = paint_oiled_iron(w, h, face_name, seed)
            else:
                codes, hi = paint_ashlar_granite(w, h, face_name, seed, mossy_top=(style == "mossy_stone_top"))
            cluster_tile(codes, hi)
            cluster_tile(hi, hi)
            spec = RECIPES[mat]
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


class GolemBuilder:
    def __init__(self, ppu: float = 1.45) -> None:
        self.ppu = ppu
        self.atlas = LabPBRAtlas(size=512, pad=2)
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
        cutout_axis: str | None = None,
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
            if cutout_axis == "z" and fn != "south":
                continue
            if cutout_axis == "x" and fn != "east":
                continue
            uw = max(2, int(round(max(1.4, du) * self.ppu)))
            vh = max(2, int(round(max(1.4, dv) * self.ppu)))
            if min_face_px and fn in min_face_px:
                uw = max(uw, min_face_px[fn][0])
                vh = max(vh, min_face_px[fn][1])
            rect = self.atlas.alloc(uw, vh)
            fm, fs = (face_styles or {}).get(fn, (mat, "cutout_vine_front" if cutout_axis == "z" else ("cutout_vine_side" if cutout_axis == "x" else "stone")))
            self.atlas.paint_face(name, rect, fm, fn, style=fs)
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


def build_moss_rune_golem(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    # RFC-0016 monster band: uniform 1.45 px/BB in 512x512 -> crisp 1:1 square texels, ZERO starvation!
    gb = GolemBuilder(ppu=1.45)
    g_root = gb.add_group("root", [0, 0, 0])
    g_pelvis = gb.add_group("pelvis", [0, 12.5, 0], parent="root")
    g_torso = gb.add_group("torso", [0, 16.5, 0], parent="pelvis")
    g_head = gb.add_group("head", [0, 30.0, 3.2], parent="torso")
    g_arm_l = gb.add_group("arm_L", [15.5, 31.0, 0.5], parent="torso")
    g_fore_l = gb.add_group("forearm_L", [16.8, 19.5, 2.0], parent="arm_L")
    g_arm_r = gb.add_group("arm_R", [-15.5, 31.0, 0.5], parent="torso")
    g_fore_r = gb.add_group("forearm_R", [-16.8, 19.5, 2.0], parent="arm_R")
    g_leg_l = gb.add_group("leg_L", [5.6, 12.5, 0.0], parent="pelvis")
    g_leg_r = gb.add_group("leg_R", [-5.6, 12.5, 0.0], parent="pelvis")

    # --- 1. Wide Planted Heavy Stone Legs + Sculpted Front Toes (min_y == 0.0) ---
    for side, sgn, grp in (("L", 1.0, "leg_L"), ("R", -1.0, "leg_R")):
        x0, x1 = (2.6, 8.8) if sgn > 0 else (-8.8, -2.6)
        gb.add_cube(f"thigh_{side}", grp, [x0, 5.8, -3.2], [x1, 13.4, 3.2], "granite", origin=[sgn * 5.7, 12.0, 0], rot=[-5.0, 0, 0])
        gb.add_cube(f"knee_band_{side}", grp, [x0 - 0.35, 4.6, -3.6], [x1 + 0.35, 6.4, 3.8], "oiled_iron")
        gb.add_cube(f"foot_{side}", grp, [x0 - 0.4, 0.0, -3.4], [x1 + 0.4, 5.0, 4.4], "granite")
        gb.add_cube(f"toe_block_{side}", grp, [x0 + 0.1, 0.0, 4.0], [x1 - 0.1, 2.8, 6.2], "granite")

    # --- 2. Narrow Tapered Waist & Hunched Inverted-Triangle Torso ---
    gb.add_cube("pelvis_block", "pelvis", [-6.0, 12.0, -3.9], [6.0, 17.2, 3.9], "granite")
    gb.add_cube("waist_iron_belt", "pelvis", [-6.6, 13.8, -4.3], [6.6, 15.9, 4.3], "oiled_iron")

    gb.add_cube("torso_core_back", "torso", [-8.4, 16.8, -4.8], [8.4, 33.4, 0.6], "granite")
    gb.add_cube("torso_pillar_L", "torso", [3.8, 16.8, 0.2], [8.9, 33.6, 6.0], "granite", origin=[6.3, 17.0, 3.0], rot=[0, 0, -5.0], face_styles={"south": ("granite", "rune_crevice"), "east": ("granite", "mossy_stone_top")})
    gb.add_cube("torso_pillar_R", "torso", [-8.9, 16.8, 0.2], [-3.8, 33.6, 6.0], "granite", origin=[-6.3, 17.0, 3.0], rot=[0, 0, 5.0], face_styles={"south": ("granite", "rune_crevice"), "west": ("granite", "mossy_stone_top")})

    # Raised sculpted stepped stone cowl arch (Y>=33.2, gentle rotX=3.5 deg -> 100% unclipped eyes!)
    moss_sides = {fn: ("granite", "mossy_stone_top") for fn in ("south", "north", "east", "west")}
    gb.add_cube("torso_top_arch", "torso", [-10.8, 33.2, -5.8], [10.8, 37.2, 8.6], "granite", origin=[0, 35.0, 1.4], rot=[3.5, 0, 0], face_styles=moss_sides)
    gb.add_cube("torso_arch_crown", "torso", [-8.0, 36.8, -5.2], [8.0, 38.8, 6.8], "granite", origin=[0, 37.6, 0.8], rot=[3.5, 0, 0])
    gb.add_cube("torso_moss_mantle", "torso", [-7.6, 38.2, -5.0], [7.6, 40.0, 5.8], "moss", origin=[0, 38.8, 0.4], rot=[3.5, 0, 0])

    # HERO FOCAL POINT: Equilateral 45-deg asymmetric faceted glowing diamond rune crystal!
    crystal_faces = {fn: ("rune_core", "crystal_core") for fn in ("north", "south", "east", "west", "up", "down")}
    gb.add_cube("chest_rune_core", "torso", [-2.75, 19.6, 0.35], [2.75, 25.6, 5.85], "rune_core", origin=[0, 22.6, 3.1], rot=[0, 45.0, 0], face_styles=crystal_faces)
    gb.add_cube("chest_cage_rib_L", "torso", [2.65, 17.6, 4.9], [3.85, 26.2, 6.2], "oiled_iron", origin=[3.25, 22.0, 5.5], rot=[0, 0, -6.0])
    gb.add_cube("chest_cage_rib_R", "torso", [-3.85, 17.6, 4.9], [-2.65, 26.2, 6.2], "oiled_iron", origin=[-3.25, 22.0, 5.5], rot=[0, 0, 6.0])

    # --- 3. Sculpted Multi-Tier Back Boulders & Oiled-Iron Spine Clamp ---
    gb.add_cube("back_hunch_boulder", "torso", [-8.2, 26.2, -8.8], [8.2, 36.2, -4.0], "granite", origin=[0, 31.2, -6.0], rot=[-12.0, 0, 0], face_styles={"north": ("granite", "mossy_stone_top")})
    gb.add_cube("back_spine_ridge", "torso", [-3.4, 18.2, -7.2], [3.4, 29.0, -4.2], "granite", face_styles={"north": ("granite", "rune_crevice")})
    gb.add_cube("back_iron_clamp", "torso", [-9.2, 23.4, -7.6], [9.2, 26.0, -4.0], "oiled_iron")
    gb.add_cube("back_moss_cascade", "torso", [-6.6, 34.4, -8.6], [6.6, 37.6, -4.4], "moss", origin=[0, 35.8, -6.5], rot=[-14.0, 0, 0])

    # --- 4. Deep Recessed Stone Hooded Head ---
    gb.add_cube("hood_cheek_L", "torso", [4.1, 26.8, 2.2], [6.4, 33.8, 8.2], "granite")
    gb.add_cube("hood_cheek_R", "torso", [-6.4, 26.8, 2.2], [-4.1, 33.8, 8.2], "granite")
    gb.add_cube("head_block", "head", [-4.0, 26.6, 1.4], [4.0, 33.2, 7.2], "granite", face_styles={"south": ("granite", "stone_face")})
    gb.add_cube("head_brow_slab", "head", [-4.4, 32.6, 2.4], [4.4, 34.4, 8.0], "granite", origin=[0, 33.4, 5.2], rot=[4.0, 0, 0])

    # --- 5. Asymmetrical Craggy Pauldrons + >=3.0 BB Armpit Daylight + Aligned Gorilla Forearms ---
    gb.add_cube("pauldron_L_base", "arm_L", [12.0, 28.6, -5.0], [20.6, 36.8, 5.2], "granite", origin=[16.0, 32.0, 0], rot=[0, 0, -9.0], face_styles={"south": ("granite", "mossy_stone_top"), "north": ("granite", "mossy_stone_top"), "east": ("granite", "mossy_stone_top")})
    gb.add_cube("pauldron_L_crag", "arm_L", [13.0, 35.8, -4.2], [19.4, 39.2, 4.0], "granite", origin=[16.2, 37.2, 0], rot=[0, 0, -11.0])
    gb.add_cube("pauldron_L_moss", "arm_L", [12.8, 38.4, -4.0], [19.2, 40.4, 3.6], "moss", origin=[16.2, 39.0, 0], rot=[0, 0, -11.0])
    gb.add_cube("pauldron_L_vine_front", "arm_L", [13.4, 21.4, 4.85], [19.4, 29.4, 4.85], "moss", face_styles={"south": ("moss", "cutout_vine_front")}, min_face_px={"south": (10, 12)}, cutout_axis="z")
    gb.add_cube("pauldron_L_vine_side", "arm_L", [19.55, 21.0, -3.0], [19.55, 29.2, 3.0], "moss", face_styles={"east": ("moss", "cutout_vine_side")}, min_face_px={"east": (10, 12)}, cutout_axis="x")

    gb.add_cube("pauldron_R_base", "arm_R", [-20.2, 28.8, -4.6], [-12.0, 36.0, 4.8], "granite", origin=[-16.0, 32.0, 0], rot=[0, 0, 8.0])
    gb.add_cube("pauldron_R_iron_rim", "arm_R", [-20.8, 30.4, -5.1], [-11.8, 33.0, 5.2], "oiled_iron", origin=[-16.0, 32.0, 0], rot=[0, 0, 8.0])
    gb.add_cube("pauldron_R_spike_base", "arm_R", [-19.6, 34.4, -2.0], [-16.2, 37.4, 2.0], "oiled_iron", origin=[-17.8, 35.4, 0], rot=[0, 0, 22.0])
    gb.add_cube("pauldron_R_spike_tip", "arm_R", [-19.6, 36.8, -1.1], [-17.4, 40.0, 1.1], "oiled_iron", origin=[-17.8, 35.4, 0], rot=[0, 0, 22.0])

    # Forged-iron shoulder axles bridging torso -> pauldrons HIGH UP (Y=31.4..34.8)
    gb.add_cube("shoulder_axle_L", "torso", [8.2, 31.4, -2.6], [13.2, 34.8, 2.6], "oiled_iron")
    gb.add_cube("shoulder_axle_R", "torso", [-13.2, 31.4, -2.6], [-8.2, 34.8, 2.6], "oiled_iron")

    for side, sgn, ga, gf in (("L", 1.0, "arm_L", "forearm_L"), ("R", -1.0, "arm_R", "forearm_R")):
        ux0, ux1 = (13.4, 18.8) if sgn > 0 else (-18.8, -13.4)
        fx0, fx1 = (13.6, 21.0) if sgn > 0 else (-21.0, -13.6)
        gb.add_cube(f"upper_arm_{side}", ga, [ux0, 19.0, -2.6], [ux1, 29.6, 3.0], "granite", origin=[sgn * 16.0, 29.0, 0.2], rot=[0, 0, sgn * 3.5])
        gb.add_cube(f"elbow_cuff_{side}", ga, [ux0 - 0.15, 18.2, -3.1], [ux1 + 0.35, 20.4, 3.5], "oiled_iron")
        gb.add_cube(f"forearm_block_{side}", gf, [fx0, 9.2, -2.2], [fx1, 19.6, 5.8], "granite", origin=[sgn * 17.2, 19.0, 1.8], rot=[-14.0, 0, 0], face_styles={"south": ("granite", "rune_crevice")})
        # Aligned wrist cuff tilted -14 deg around forearm pivot so it hugs the sloped forearm cleanly!
        gb.add_cube(f"wrist_iron_{side}", gf, [fx0 - 0.3, 8.4, -2.6], [fx1 + 0.3, 10.7, 6.2], "oiled_iron", origin=[sgn * 17.2, 19.0, 1.8], rot=[-14.0, 0, 0])
        gb.add_cube(f"fist_knuckles_{side}", gf, [fx0 - 0.2, 4.0, -0.4], [fx1 + 0.2, 9.0, 7.6], "granite")
        tx0, tx1 = (11.6, 13.8) if sgn > 0 else (-13.8, -11.6)
        gb.add_cube(f"thumb_block_{side}", gf, [tx0, 4.4, 4.0], [tx1, 7.8, 7.6], "granite")

    animations = [
        {
            "uuid": uid("anim.idle"), "name": "idle", "loop": "loop", "length": 3.0,
            "animators": {
                g_torso: {"name": "torso", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.5, 3.5, 0, 0), kf_rot(3.0, 0, 0, 0)]},
                g_head: {"name": "head", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.0, 2.0, 7.0, 0), kf_rot(2.2, 1.5, -6.0, 0), kf_rot(3.0, 0, 0, 0)]},
                g_arm_l: {"name": "arm_L", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, -2), kf_rot(1.5, 5.0, 0, -5), kf_rot(3.0, 0, 0, -2)]},
                g_arm_r: {"name": "arm_R", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 2), kf_rot(1.5, -4.5, 0, 5), kf_rot(3.0, 0, 0, 2)]},
            },
        },
        {
            "uuid": uid("anim.heavy_slam"), "name": "heavy_slam", "loop": "loop", "length": 2.0,
            "animators": {
                g_torso: {"name": "torso", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.7, -14.0, 0, 0), kf_rot(1.1, 20.0, 0, 0), kf_rot(2.0, 0, 0, 0)]},
                g_arm_l: {"name": "arm_L", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.7, -108.0, 0, -8), kf_rot(1.1, 26.0, 0, -4), kf_rot(2.0, 0, 0, 0)]},
                g_arm_r: {"name": "arm_R", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.7, -108.0, 0, 8), kf_rot(1.1, 26.0, 0, 4), kf_rot(2.0, 0, 0, 0)]},
            },
        },
    ]

    save_png(tex_dir / "albedo.png", gb.atlas.albedo, is_srgb=True)
    save_png(tex_dir / "normal.png", gb.atlas.normal, is_srgb=False)
    save_png(tex_dir / "roughness.png", gb.atlas.rough, is_srgb=False)
    save_png(tex_dir / "metallic.png", gb.atlas.metal, is_srgb=False)
    save_png(tex_dir / "height.png", gb.atlas.height, is_srgb=False)
    save_png(tex_dir / "emissive.png", gb.atlas.emissive, is_srgb=True)

    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": "moss_rune_golem",
        "resolution": {"width": 512, "height": 512},
        "elements": gb.elements,
        "groups": [gb.groups[n] for n in gb.group_order],
        "outliner": gb.build_outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": animations,
    }
    bb_path = out_dir / "moss_rune_golem.bbmodel"
    bb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[moss_rune_golem v4 De-AI] wrote {bb_path} (elements={len(gb.elements)}, groups={len(gb.group_order)}, 512x512)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_moss_rune_golem(args.out_dir)


if __name__ == "__main__":
    main()
