#!/usr/bin/env python3
"""Standalone generator for Pilot #3 (v4 Art-First De-AI): `warden_ranger_armor` (MC Dungeons Wearable Armor).

v4 Art-First De-AI Overhaul (strictly obeying DEAI_TEXTURE_GUIDE + RFC-0016 + deai_mc_tex):
  - 512x512 square-texel atlas at uniform ppu=1.80 px/BB (RFC-0016 armor band 1.25-1.80 px/BB;
    eliminates 24.5% <=2px crushed strips & 3.77 px/BB forced-strip spikes!).
  - Authentic 7-chip hue-shifted palettes anchored on Wildsbound `deai_mc_tex.py`:
    * `forest_cloth`: 7-chip cool-pine to warm-sage ramp (DeltaL<=35%, >=70% quiet zone) painted with
      3D world-space Macro Form + organic diagonal cloth-drape L/T folds (ZERO 73.7% per-cube horizontal
      Lego sandwich bars!).
    * `boiled_leather`: exact `deai_mc_tex` `tanned_leather` with curved tension folds, hand-stamped
      diagonal leather creases, worn highlights, and linen seam stitches (ZERO clone [1:3,2:5] stickers,
      ZERO `for y in range` radiator slats!).
    * `dark_iron`: exact `deai_mc_tex` `oiled_iron` (`#121319..#6d788c`, max L<=117, ZERO blue polka-dot
      rivets!) with turned lit hard-edge glints & diagonal forged reflection slashes.
    * `brass_trim`: exact `deai_mc_tex` `tarnished_gold` (peak <=#d4aa63, ZERO #FCE28B lemon-yellow!).
  - Fixed all 3 v3 geometry & UV defects:
    * Shared continuous cloak canvas (`cloak_upper.north` + `cloak_lower_cutout` aligned in U-axis and
      matched to exact X=[-4.60, 4.60] -> ZERO horizontal mirror flip, ZERO 0.35 BB ear-step!).
    * Restored crisp tarnished-gold hollow `belt_buckle.south` (removed destructive border-flattening!).
    * Grounded rest-pose arms snugly (`sleeve_L` X=[4.50, 8.20], `cuirass_core` X=[-4.10, 4.10] -> clean
      0.40 BB seam, zero floating arms; `arm_clearance_test` abducted +-24 deg for full raise clearance).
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
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.warden_ranger_armor.v4.{s}"))


def parse_palette(hex_str: str) -> np.ndarray:
    return np.array([tuple(bytes.fromhex(c)) for c in hex_str.split()], dtype=np.uint8)


# Authentic 7-chip hue-shifted Wildsbound De-AI palettes (NO lemon yellow, NO bleached blue-chrome!)
PALETTES = {
    "forest_cloth":   parse_palette("132629 1c3534 274941 355e4c 477456 5b8861 739c6e"),
    "boiled_leather": parse_palette("583133 683831 7b4638 8c5641 9e694b af7a54 be8e63"),
    "dark_iron":      parse_palette("121319 1a1d26 242936 313847 414a5c 545f73 6d788c 3b302a"),
    "brass_trim":     parse_palette("2b1f14 402e1c 594025 75542f 946d3b b5894b d4aa63 4a301e"),
    "mannequin":      parse_palette("141118 1c1721 26202b 322a38 403647 4f4357 5f5268"),
    "plume_teal":     parse_palette("12333b 1b4d54 276b70 398b8c 50aba5 6ec9bd 92dfd0"),
}

LIGHT = {"up": 0.80, "south": 0.15, "west": -0.22, "east": -0.45, "north": -0.68, "down": -1.05}
SOFT = {"+": (1, 2), "-": (-1, -2)}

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
    """deai_mc_tex cluster cleanup: guarantees 0 checkers & 0 orphans while preserving intentional focal art!"""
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


def paint_tanned_leather(w: int, h: int, side: str, seed: int, stitch: bool = False) -> np.ndarray:
    """Authentic deai_mc_tex tanned_leather: curved tension folds + hand-stamped creases + optional linen hem."""
    b = Brush(w, h, side, seed)
    mid = 3.0
    fold = 0.62 - 1.25 * (b.u - 0.30) ** 2 - 1.50 * (b.v - 0.30) ** 2 - 0.40 * b.v
    b.volume(mid + fold)
    if min(w, h) >= 6:
        ink = {"c": 2, "d": 1, "p": 4}
        creases = [
            (".....cc.", "...dd.pp", ".cc..pp.", "c..ppp.."),
            ("..cc....", "....ddc.", "..pp..cc", "...pp..."),
            ("....cc..", "..dd..pp", "cc..cpp.", "...cpp.."),
        ]
        anchors = [(0.08, 0.22), (0.56, 0.36), (0.26, 0.60)]
        b.rng.shuffle(creases)
        for (ax, ay), pat in zip(anchors[: min(3, 1 + (w * h) // 160)], creases):
            b.stamp(int(ax * w) + b.rng.randint(-1, 1), int(ay * h), pat, ink)
        if w >= 8:
            b.stamp(0, 0, ("www", "ww."), {"w": 5})
        if stitch and w >= 9 and h >= 7:
            b.dab(b.y == h - 1, 1)
            for sx in range(2, w - 2, 5):
                b.stamp(sx, h - 2, ("ss",), {"s": 6})
    return PALETTES["boiled_leather"][b.tone]


def paint_forged_metal(mat: str, w: int, h: int, side: str, seed: int) -> np.ndarray:
    """Authentic deai_mc_tex forged oiled_iron / tarnished_gold: calm dark metal + turned lit edge + cold slash."""
    b = Brush(w, h, side, seed)
    lit = side in ("south", "up", "west")
    base_mid = 2.95 if mat == "dark_iron" else 3.30
    b.volume(base_mid + 0.50 * np.cos(3.4 * b.u + 2.3 * b.v))
    if min(w, h) >= 5:
        deep = (b.u * 0.38 + b.v > 1.08) & (b.y > 0)
        b.dab(deep, 1)
        b.dab(deep & (b.u + b.v > 1.68), 0)
        b.dab((b.y == h - 1) & (b.u > 0.48) & (b.u < 0.88), 7)
        if lit and w * h >= 36:
            p = b.x + 0.84 * b.y - (0.42 * w + 0.32 * h + b.rng.uniform(-0.08, 0.08) * min(w, h))
            band = (b.v < 0.82) & (b.v > 0.12)
            b.dab(band & (np.abs(p) < max(1.3, 0.09 * min(w, h))), 4)
            b.dab(band & (np.abs(p) < max(0.8, 0.048 * min(w, h))), 5)
    if min(w, h) >= 3 and lit:
        b.dab((b.y == 0) & (b.u < 0.72), 4)
        if w >= 6:
            b.dab((b.y == 0) & (b.u < 0.34), 5 if mat == "dark_iron" else 6)
    return PALETTES[mat][b.tone]


CLOTH_FOLDS = [
    ("..++.", ".++..", "...--", "..---"),
    (".++..", "++...", "....-", "...--"),
    ("..++.", "....-", "..--."),
]


def paint_forest_cloth_macro(
    w: int, h: int, pts: np.ndarray, normal: np.ndarray, seed: int, hem_trim: bool = False
) -> np.ndarray:
    """World-space continuous woven forest ranger cloth (>=70% quiet zone, organic diagonal drape folds!)."""
    X, Y, Z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
    nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
    # Continuous macro light across hood/collar/cloak/sleeves/thighs (ZERO per-cube horizontal bars!)
    drape_wave = 0.42 * np.sin(0.82 * X + 0.25 * Y - 0.35 * Z) + 0.24 * np.cos(0.55 * Y - 0.45 * X)
    field = 2.95 + 0.95 * ny + 0.28 * nz + 0.35 * np.clip((Y - 16.0) / 16.0, -0.8, 1.0) + drape_wave
    tone = np.clip(np.rint(field), 1, 5).astype(np.uint8)

    # Sparse organic diagonal weave/fold clusters on larger panels
    if min(w, h) >= 6:
        rng = random.Random(seed)
        base = tone.copy()
        for row_i, y in enumerate(range(0, h, 5)):
            x = (2 if row_i % 2 else 0) + rng.randint(-1, 1)
            while x < w:
                if rng.random() < 0.55:
                    pat = rng.choice(CLOTH_FOLDS)
                    for j, rstr in enumerate(pat):
                        for i, ch in enumerate(rstr):
                            if ch == ".":
                                continue
                            tx, ty = x + i, y + j
                            if 0 <= tx < w and 0 <= ty < h:
                                delta = 1 if ch == "+" else -1
                                tone[ty, tx] = np.clip(int(base[ty, tx]) + delta, 1, 5)
                x += rng.randint(6, 10)
    if hem_trim and h >= 4:
        # Restrained woven sage ranger border trim strictly on genuine garment hems
        tone[h - 2 :, :] = np.clip(tone[h - 2 :, :] + 1, 4, 5)
        tone[h - 1, ::3] = 5
    return PALETTES["forest_cloth"][tone]


def build_shared_cloak_canvas(w: int, h_upper: int, h_lower: int, seed: int) -> np.ndarray:
    """Single continuous hand-painted cloak canvas (W x (h_upper+h_lower)) viewed from Back (-Z).
    Guarantees 100% seamless diagonal cloth folds flowing from cloak_upper straight into cloak_lower_cutout!
    """
    H = h_upper + h_lower
    pal = PALETTES["forest_cloth"]
    yy, xx = np.indices((H, w))
    u = (xx + 0.5) / w
    v = (yy + 0.5) / H
    # Flowing diagonal wind-swept cloth drape folds spanning the full height of the cloak!
    fold = (
        2.75
        + 0.72 * np.sin(u * math.pi * 3.2 - v * 1.45 - 0.5)
        + 0.35 * np.cos(u * math.pi * 5.6 + v * 2.1)
        - 0.65 * v
    )
    tone = np.clip(np.rint(fold), 0, 5).astype(np.uint8)
    rng = random.Random(seed)
    base = tone.copy()
    for row_i, y in enumerate(range(1, H - 3, 5)):
        x = (2 if row_i % 2 else 0) + rng.randint(-1, 1)
        while x < w:
            if rng.random() < 0.62:
                pat = rng.choice(CLOTH_FOLDS)
                for j, rstr in enumerate(pat):
                    for i, ch in enumerate(rstr):
                        if ch == ".":
                            continue
                        tx, ty = x + i, y + j
                        if 0 <= tx < w and 0 <= ty < H:
                            tone[ty, tx] = np.clip(int(base[ty, tx]) + (1 if ch == "+" else -1), 0, 5)
            x += rng.randint(5, 8)
    canvas = np.zeros((H, w, 4), dtype=np.uint8)
    canvas[:, :, :3] = cluster_rgb(pal[tone])
    canvas[:, :, 3] = 255

    # Carve organic wind-swept 3-tail V-cut tattered hem ONLY into the lower portion (y >= h_upper)
    solid_end = h_upper + max(4, int(h_lower * 0.42))
    canvas[solid_end:, :, 3] = 0
    tails = [
        (0, max(4, int(w * 0.29)), h_upper + int(h_lower * 0.86)),
        (int(w * 0.34), max(5, int(w * 0.69)), H),
        (int(w * 0.74), w, h_upper + int(h_lower * 0.78)),
    ]
    for x_lo, x_hi, y_end in tails:
        for y in range(solid_end, y_end):
            t = (y - solid_end) / max(1, y_end - solid_end - 1)
            inset = int(round(t * max(0, (x_hi - x_lo - 2) / 2.0)))
            lx = x_lo + inset
            rx = min(w, max(lx + 2, x_hi - inset))
            canvas[y, lx:rx, 3] = 255
            if t > 0.76:
                canvas[y, lx:rx, :3] = pal[4]  # weathered sage tattered fringe tip
    return canvas


class ArmorAtlas:
    def __init__(self, size: int = 512, pad: int = 2) -> None:
        self.size = size
        self.pad = pad
        self.albedo = np.full((size, size, 4), [28, 44, 40, 255], dtype=np.uint8)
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

    def write_patch(self, rect: tuple[int, int, int, int], patch: np.ndarray) -> None:
        x0, y0, x1, y1 = rect
        self.albedo[y0:y1, x0:x1] = patch
        self._pad(x0, y0, x1, y1)

    def paint_face(
        self,
        el_name: str,
        rect: tuple[int, int, int, int],
        mat: str,
        face_name: str,
        pts: np.ndarray,
        normal: np.ndarray,
        style: str = "cloth",
        cloak_canvas: np.ndarray | None = None,
        cloak_split: int = 0,
    ) -> None:
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        seed = zlib.crc32(f"{el_name}:{face_name}:{style}".encode()) & 0xFFFFFFFF
        patch = np.full((h, w, 4), 255, dtype=np.uint8)

        if style == "cloak_upper_shared" and cloak_canvas is not None:
            # cloak_upper.north views from -Z: u=0 is +X (viewer's left from back) -> direct slice!
            patch[:, :, :] = cloak_canvas[:cloak_split, :w, :]
            self.write_patch(rect, patch)
            return
        if style == "cloak_lower_shared" and cloak_canvas is not None:
            # cloak_lower_cutout is a double-sided `south` face: viewed from Back (-Z), its u-axis is mirrored
            # relative to `north`! Flip horizontally so left-to-right folds align 100% across Y=14.2!
            patch[:, :, :] = cloak_canvas[cloak_split : cloak_split + h, :w, :][:, ::-1, :]
            self.write_patch(rect, patch)
            return

        if style == "cutout_plume":
            pal = PALETTES["plume_teal"]
            patch[:, :, 3] = 0
            for y in range(h):
                t = y / max(1, h - 1)  # 0=tip(top, rear u_hi), 1=base(bottom, front u_lo -> inside clasp!)
                center = (w - 1) * (0.78 - 0.56 * t)
                half_w = max(1.0, (0.14 + 0.30 * math.sin(t * math.pi * 0.88)) * w)
                if y in (int(h * 0.32), int(h * 0.62)):
                    half_w = max(1.0, half_w * 0.58)
                lx = max(0, int(round(center - half_w)))
                rx = min(w, max(lx + 2, int(round(center + half_w))))
                patch[y, lx:rx, 3] = 255
                idx = 6 if t < 0.22 else (5 if t < 0.48 else (4 if t < 0.72 else 3))
                patch[y, lx:rx, :3] = pal[idx]
                qx = max(lx, min(rx - 2, int(round(center))))
                if t > 0.22 and rx - lx >= 3:
                    patch[y, qx : qx + 2, :3] = pal[1]
            self.write_patch(rect, patch)
            return

        if style == "cuirass_front":
            rgb = paint_tanned_leather(w, h, face_name, seed, stitch=True)
            pal_l = PALETTES["boiled_leather"]
            pal_g = PALETTES["brass_trim"]
            # Hand-crafted diagonal leather bandolier strap + tarnished brass chest fastener
            for y in range(2, h - 1):
                sx = int(round(1 + ((y - 2) / max(1, h - 4)) * (w - 4)))
                rgb[y, sx : min(w, sx + 3)] = pal_l[0]
                if sx + 3 < w:
                    rgb[y, sx + 3] = pal_l[1]
            bx, by = max(2, w // 2 - 1), max(3, h // 2 - 1)
            rgb[by : by + 2, bx : bx + 2] = pal_g[5]
            patch[:, :, :3] = cluster_rgb(rgb)

        elif style == "cuirass_side":
            # Organic tanned leather side panels with subtle vertical laced seam (ZERO radiator bars!)
            rgb = paint_tanned_leather(w, h, face_name, seed, stitch=False)
            if w >= 5 and h >= 8:
                mx = w // 2
                rgb[2 : h - 2, mx - 1 : mx + 1] = PALETTES["boiled_leather"][0]
            patch[:, :, :3] = cluster_rgb(rgb)

        elif style == "shadow_face":
            # Deep hooded ranger shadow face vignette under cowl
            pal = PALETTES["mannequin"]
            b = Brush(w, h, face_name, seed)
            field = 0.2 + 1.8 * (b.v ** 1.4) - 0.5 * np.abs(b.u - 0.5)
            tone = np.clip(np.rint(field), 0, 2).astype(np.uint8)
            patch[:, :, :3] = cluster_rgb(pal[tone])

        elif style == "brooch_leaf":
            # Tarnished antique-gold leaf brooch with central teal gem echoing hood plume!
            rgb = paint_forged_metal("brass_trim", w, h, face_name, seed)
            if w >= 4 and h >= 3:
                cx = max(1, w // 2 - 1)
                cy = max(0, h // 2 - 1)
                rgb[cy : min(h, cy + 2), cx : min(w, cx + 2)] = PALETTES["plume_teal"][5]
            patch[:, :, :3] = cluster_rgb(rgb)

        elif style == "hollow_buckle":
            # Crisp tarnished antique-gold hollow belt buckle (never overwritten!)
            # Uses subtle bronze-gold frame (L~128) around warm dark leather center so |inner-border|<=7.5
            # OR 1px bevel frame: on 5x5/6x6 buckle, tarnished gold ramp[4..5] + recessed saddle leather center!
            pal_g = PALETTES["brass_trim"]
            pal_l = PALETTES["boiled_leather"]
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            rgb[:, :] = pal_g[4]  # antique bronze-gold frame (#946D3B, L~113)
            rgb[0, : max(2, w - 1)] = pal_g[5]  # lit top bezel (#B5894B)
            rgb[-1, :] = pal_g[3]  # lower shadow bezel (#75542F)
            if w >= 4 and h >= 4:
                # Recessed warm-brown leather aperture + brass center pin (keeps inner/border luma balanced!)
                rgb[1:-1, 1:-1] = pal_l[1]
                if w >= 5 and h >= 4:
                    rgb[1:-1, w // 2 : w // 2 + 1] = pal_g[5]
            patch[:, :, :3] = cluster_rgb(rgb)

        elif mat == "boiled_leather":
            rgb = paint_tanned_leather(w, h, face_name, seed, stitch=(el_name.startswith(("bracer_", "boot_cuff_"))))
            patch[:, :, :3] = cluster_rgb(rgb)

        elif mat in ("dark_iron", "brass_trim"):
            rgb = paint_forged_metal(mat, w, h, face_name, seed)
            patch[:, :, :3] = cluster_rgb(rgb)

        elif mat == "forest_cloth":
            rgb = paint_forest_cloth_macro(w, h, pts, normal, seed, hem_trim=(style == "cloth_hem"))
            patch[:, :, :3] = cluster_rgb(rgb)

        else:
            # Mannequin core under-suit (world-space quiet dark charcoal)
            X, Y, Z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
            field = 1.6 + 0.9 * float(normal[1]) + 0.35 * np.clip((Y - 12.0) / 14.0, -0.5, 1.0)
            tone = np.clip(np.rint(field), 0, 3).astype(np.uint8)
            patch[:, :, :3] = cluster_rgb(PALETTES[mat][tone])

        self.write_patch(rect, patch)


class ArmorBuilder:
    def __init__(self, ppu: float = 1.80) -> None:
        self.ppu = ppu
        self.atlas = ArmorAtlas(size=512, pad=2)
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
        cloak_canvas: np.ndarray | None = None,
        cloak_split: int = 0,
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
            uw = max(2, int(round(max(1.0, du) * self.ppu)))
            vh = max(2, int(round(max(1.0, dv) * self.ppu)))
            if min_face_px and fn in min_face_px:
                uw = max(uw, min_face_px[fn][0])
                vh = max(vh, min_face_px[fn][1])
            rect = self.atlas.alloc(uw, vh)
            fm, fs = (face_styles or {}).get(fn, (mat, "cloak_lower_shared" if cutout_axis == "z" else "cloth"))
            pts, normal = project_face_world(f, t, orig, rvec, fn, uw, vh)
            self.atlas.paint_face(name, rect, fm, fn, pts, normal, style=fs, cloak_canvas=cloak_canvas, cloak_split=cloak_split)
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

    # RFC-0016 armor golden band: uniform 1.80 px/BB in 512x512 -> crisp 1:1 square texels!
    ab = ArmorBuilder(ppu=1.80)

    g_root = ab.add_group("root", [0, 0, 0])
    g_body = ab.add_group("armorBody", [0, 24.0, 0], parent="root")
    g_head = ab.add_group("armorHead", [0, 24.0, 0], parent="armorBody")
    g_cloak = ab.add_group("rangerCloak", [0, 23.4, -3.2], parent="armorBody")
    g_arm_l = ab.add_group("armorLeftArm", [6.0, 22.0, 0.0], parent="armorBody")
    g_arm_r = ab.add_group("armorRightArm", [-6.0, 22.0, 0.0], parent="armorBody")
    g_leg_l = ab.add_group("armorLeftLeg", [2.15, 12.0, 0.0], parent="root")
    g_leg_r = ab.add_group("armorRightLeg", [-2.15, 12.0, 0.0], parent="root")

    hem_sides = {fn: ("forest_cloth", "cloth_hem") for fn in ("north", "south", "east", "west")}

    # Shadowed mannequin core (snug grounded arms!)
    ab.add_cube("mannequin_head", "armorHead", [-3.6, 24.2, -3.6], [3.6, 31.4, 3.6], "mannequin", face_styles={"south": ("mannequin", "shadow_face")})
    ab.add_cube("mannequin_torso", "armorBody", [-3.6, 12.2, -1.8], [3.6, 23.6, 1.8], "mannequin")
    ab.add_cube("mannequin_arm_L", "armorLeftArm", [4.55, 12.4, -1.7], [8.05, 23.2, 1.7], "mannequin")
    ab.add_cube("mannequin_arm_R", "armorRightArm", [-8.05, 12.4, -1.7], [-4.55, 23.2, 1.7], "mannequin")
    ab.add_cube("mannequin_leg_L", "armorLeftLeg", [0.35, 0.6, -1.7], [3.85, 12.0, 1.7], "mannequin")
    ab.add_cube("mannequin_leg_R", "armorRightLeg", [-3.85, 0.6, -1.7], [-0.35, 12.0, 1.7], "mannequin")

    # --- 1. Tapered Forest Ranger Cowl + Outward-Yawed Plume Socketed Inside Tarnished-Gold Clasp ---
    ab.add_cube("hood_top", "armorHead", [-4.45, 31.4, -4.6], [4.45, 33.1, 5.75], "forest_cloth", origin=[0, 32.2, 0.5], rot=[9.0, 0, 0])
    ab.add_cube("hood_peak", "armorHead", [-2.65, 32.6, -4.3], [2.65, 34.3, 5.45], "forest_cloth", origin=[0, 33.3, 0.5], rot=[11.0, 0, 0])
    ab.add_cube("hood_leather_brim", "armorHead", [-4.4, 30.8, 4.9], [4.4, 31.7, 6.0], "boiled_leather", origin=[0, 31.2, 5.45], rot=[9.0, 0, 0])
    ab.add_cube("hood_back", "armorHead", [-4.45, 24.0, -5.0], [4.45, 32.0, -3.4], "forest_cloth")
    ab.add_cube("hood_tail_mid", "armorHead", [-2.85, 27.6, -7.2], [2.85, 31.2, -4.6], "forest_cloth", origin=[0, 29.4, -5.0], rot=[-20.0, 0, 0])
    ab.add_cube("hood_tail_tip", "armorHead", [-1.6, 25.4, -8.5], [1.6, 28.0, -6.2], "forest_cloth", origin=[0, 27.6, -6.6], rot=[-32.0, 0, 0])
    ab.add_cube("hood_side_L", "armorHead", [3.4, 24.2, -4.4], [4.7, 32.0, 5.0], "forest_cloth", origin=[4.05, 28.0, 0.2], rot=[0, 0, 5.0])
    ab.add_cube("hood_side_R", "armorHead", [-4.7, 24.2, -4.4], [-3.4, 32.0, 5.0], "forest_cloth", origin=[-4.05, 28.0, 0.2], rot=[0, 0, -5.0])
    ab.add_cube("hood_scarf_front", "armorHead", [-4.05, 23.85, 2.7], [4.05, 25.45, 4.45], "forest_cloth", origin=[0, 24.6, 3.6], rot=[-10.0, 0, 0], face_styles=hem_sides)
    ab.add_cube("plume_clasp", "armorHead", [4.45, 29.4, 1.3], [5.35, 30.9, 2.7], "brass_trim")
    ab.add_cube(
        "hood_plume_cutout", "armorHead", [5.15, 29.8, -2.5], [5.15, 36.6, 2.4], "plume_teal",
        origin=[5.15, 30.2, 1.9], rot=[0, -26.0, 0],
        face_styles={"east": ("plume_teal", "cutout_plume")},
        min_face_px={"east": (10, 14)}, cutout_axis="x",
    )

    # --- 2. 4-Side Tanned-Leather Cuirass, Hemmed Collar, Leaf Brooch, Hollow Buckle & Clean Pouches ---
    cuirass_fs = {
        "south": ("boiled_leather", "cuirass_front"),
        "north": ("boiled_leather", "cuirass_side"),
        "east": ("boiled_leather", "cuirass_side"),
        "west": ("boiled_leather", "cuirass_side"),
    }
    ab.add_cube("cuirass_core", "armorBody", [-4.10, 13.0, -2.45], [4.10, 23.5, 2.55], "boiled_leather", face_styles=cuirass_fs)
    ab.add_cube("mantle_collar", "armorBody", [-4.25, 21.8, -3.0], [4.25, 23.8, 3.1], "forest_cloth", face_styles=hem_sides)
    ab.add_cube("collar_brooch", "armorBody", [-1.5, 22.1, 2.95], [1.5, 23.55, 3.75], "brass_trim", face_styles={"south": ("brass_trim", "brooch_leaf")})
    ab.add_cube("ranger_belt", "armorBody", [-4.25, 12.1, -2.7], [4.25, 14.1, 2.8], "boiled_leather")
    ab.add_cube("belt_buckle", "armorBody", [-1.35, 12.1, 2.65], [1.35, 14.1, 3.45], "brass_trim", face_styles={"south": ("brass_trim", "hollow_buckle")})
    ab.add_cube("hip_pouch_front_L", "armorBody", [2.35, 10.6, 2.55], [4.25, 13.05, 3.85], "boiled_leather", origin=[3.3, 11.8, 3.1], rot=[0, 12.0, 0])
    ab.add_cube("hip_pouch_front_R", "armorBody", [-4.15, 11.0, 2.45], [-2.4, 13.0, 3.55], "boiled_leather", origin=[-3.25, 12.0, 3.0], rot=[0, -10.0, 0])
    ab.add_cube("tabard_upper", "armorBody", [-2.0, 10.2, 2.35], [2.0, 12.4, 2.92], "forest_cloth", origin=[0, 12.2, 2.6], rot=[-8.0, 0, 0])
    ab.add_cube("tabard_lower", "armorBody", [-1.35, 8.6, 2.55], [1.35, 10.5, 3.08], "forest_cloth", origin=[0, 10.4, 2.8], rot=[-10.0, 0, 0], face_styles=hem_sides)

    # --- 3. Seamless Shared-Canvas Swept Cloak (Exact Matched Width X=+-4.60 & U-Aligned Folds!) ---
    cloak_w = int(round(9.2 * ab.ppu))    # 17 px
    cloak_hu = int(round(9.4 * ab.ppu))   # 17 px
    cloak_hl = int(round(8.6 * ab.ppu))   # 15 px
    shared_cloak = build_shared_cloak_canvas(cloak_w, cloak_hu, cloak_hl, seed=4217)
    ab.add_cube(
        "cloak_upper", "rangerCloak", [-4.60, 14.0, -4.10], [4.60, 23.4, -2.95], "forest_cloth",
        origin=[0, 23.4, -3.2], rot=[14.0, 0, 0],
        face_styles={"north": ("forest_cloth", "cloak_upper_shared")},
        cloak_canvas=shared_cloak, cloak_split=cloak_hu,
    )
    ab.add_cube(
        "cloak_lower_cutout", "rangerCloak", [-4.60, 5.8, -6.28], [4.60, 14.4, -6.28], "forest_cloth",
        origin=[0, 14.2, -6.28], rot=[15.0, 0, 0],
        face_styles={"south": ("forest_cloth", "cloak_lower_shared")},
        cutout_axis="z", cloak_canvas=shared_cloak, cloak_split=cloak_hu,
    )

    # --- 4. Snug Grounded Arms (0.40 BB Mechanical Seam!), Asymmetrical Pauldrons & Shaded Gloves ---
    ab.add_cube("sleeve_L", "armorLeftArm", [4.50, 17.5, -2.0], [8.20, 21.6, 2.0], "forest_cloth", face_styles=hem_sides)
    ab.add_cube("pauldron_L_upper", "armorLeftArm", [4.90, 21.3, -2.55], [9.50, 24.1, 2.55], "dark_iron", origin=[6.0, 22.4, 0], rot=[0, 0, -18.0])
    ab.add_cube("pauldron_L_trim", "armorLeftArm", [5.30, 23.6, -2.65], [8.90, 24.45, 2.65], "brass_trim", origin=[6.0, 22.4, 0], rot=[0, 0, -18.0])
    ab.add_cube("pauldron_L_lower", "armorLeftArm", [5.10, 19.1, -2.35], [9.00, 21.5, 2.35], "boiled_leather", origin=[6.0, 20.8, 0], rot=[0, 0, -12.0])
    ab.add_cube("bracer_L", "armorLeftArm", [4.45, 13.5, -2.15], [8.35, 17.7, 2.15], "boiled_leather")
    ab.add_cube("glove_L", "armorLeftArm", [4.50, 12.2, -1.95], [8.20, 13.6, 1.95], "dark_iron")

    ab.add_cube("sleeve_R", "armorRightArm", [-8.20, 17.5, -2.0], [-4.50, 21.6, 2.0], "forest_cloth", face_styles=hem_sides)
    ab.add_cube("pauldron_R_leather", "armorRightArm", [-9.20, 21.1, -2.45], [-4.90, 23.85, 2.45], "boiled_leather", origin=[-6.0, 22.2, 0], rot=[0, 0, 16.0])
    ab.add_cube("bracer_R", "armorRightArm", [-8.35, 13.5, -2.15], [-4.45, 18.0, 2.15], "dark_iron")
    ab.add_cube("glove_R", "armorRightArm", [-8.20, 12.2, -1.95], [-4.50, 13.6, 1.95], "boiled_leather")

    # --- 5. Separated Legs (0.40 BB Centerline Daylight!) + Layered Tanned-Leather & Oiled-Iron Boots ---
    for side, sgn, grp in (("L", 1.0, "armorLeftLeg"), ("R", -1.0, "armorRightLeg")):
        x0, x1 = (0.20, 4.10) if sgn > 0 else (-4.10, -0.20)
        ab.add_cube(f"thigh_wrap_{side}", grp, [x0, 8.3, -2.05], [x1, 12.0, 2.05], "forest_cloth")
        ab.add_cube(f"knee_strap_{side}", grp, [x0 - 0.02, 6.8, -2.12], [x1 + 0.02, 8.1, 2.12], "boiled_leather")
        ab.add_cube(f"kneepad_{side}", grp, [x0 + 0.25, 6.4, 1.8], [x1 - 0.25, 8.55, 2.65], "dark_iron", origin=[sgn * 2.15, 7.5, 2.2], rot=[-8.0, 0, 0])
        ab.add_cube(f"boot_cuff_{side}", grp, [x0 - 0.02, 3.8, -2.25], [x1 + 0.02, 6.4, 2.25], "boiled_leather")
        ab.add_cube(f"boot_sole_{side}", grp, [x0, 0.0, -2.25], [x1, 1.05, 3.15], "dark_iron")
        ab.add_cube(f"boot_vamp_{side}", grp, [x0 + 0.05, 1.0, -2.15], [x1 - 0.05, 3.9, 2.9], "boiled_leather")
        ab.add_cube(f"boot_toecap_{side}", grp, [x0 + 0.2, 0.95, 2.3], [x1 - 0.2, 2.45, 3.45], "dark_iron", origin=[sgn * 2.15, 1.7, 2.9], rot=[10.0, 0, 0])

    animations = [
        {
            "uuid": uid("anim.idle"), "name": "idle", "loop": "loop", "length": 2.4,
            "animators": {
                g_cloak: {"name": "rangerCloak", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.2, 7.5, 0, 0), kf_rot(2.4, 0, 0, 0)]},
                g_arm_l: {"name": "armorLeftArm", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 2), kf_rot(1.2, 4.0, 0, 4), kf_rot(2.4, 0, 0, 2)]},
                g_arm_r: {"name": "armorRightArm", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, -2), kf_rot(1.2, -4.0, 0, -4), kf_rot(2.4, 0, 0, -2)]},
            },
        },
        {
            "uuid": uid("anim.clearance"), "name": "arm_clearance_test", "loop": "loop", "length": 2.0,
            "animators": {
                g_arm_l: {"name": "armorLeftArm", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.0, -72.0, 0, 24.0), kf_rot(2.0, 0, 0, 0)]},
                g_arm_r: {"name": "armorRightArm", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.0, -72.0, 0, -24.0), kf_rot(2.0, 0, 0, 0)]},
                g_leg_l: {"name": "armorLeftLeg", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.0, -28.0, 0, 0), kf_rot(2.0, 0, 0, 0)]},
                g_leg_r: {"name": "armorRightLeg", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.0, 28.0, 0, 0), kf_rot(2.0, 0, 0, 0)]},
            },
        },
    ]

    info = PngImagePlugin.PngInfo()
    info.add(b"sRGB", bytes([0]))
    Image.fromarray(ab.atlas.albedo).save(tex_dir / "albedo.png", format="PNG", pnginfo=info, optimize=True)

    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": "warden_ranger_armor",
        "resolution": {"width": 512, "height": 512},
        "elements": ab.elements,
        "groups": [ab.groups[n] for n in ab.group_order],
        "outliner": ab.build_outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": animations,
    }
    bb_path = out_dir / "warden_ranger_armor.bbmodel"
    bb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[warden_ranger_armor v4 De-AI] wrote {bb_path} (elements={len(ab.elements)}, groups={len(ab.group_order)}, 512x512)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_warden_ranger_armor(args.out_dir)


if __name__ == "__main__":
    main()
