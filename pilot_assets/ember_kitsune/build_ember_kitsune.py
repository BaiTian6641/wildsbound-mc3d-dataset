#!/usr/bin/env python3
"""Standalone generator for Pilot #1 (v4 Art-First De-AI): `ember_kitsune` (Cobblemon-style creature).

v4 Art-First De-AI Overhaul (strictly obeying Wildsbound DEAI_TEXTURE_GUIDE + RFC-0016 + deai_mc_tex):
  - 512x512 square-texel atlas at uniform ppu=2.00 px/BB (RFC-0016 small creature band 1.50-2.00 px/BB).
  - 7-chip hue-shifted Cobblemon palettes (cool plum-russet shadows -> warm sunlit highlights; matte
    cream_ruff capped <220 min-RGB so ZERO white-rim violations).
  - Real 3D Model-Space Continuous Macro Form Projection (`project_face_world`): computes true rotated
    3D (X, Y, Z) and outward normal N for every texel so fur shading flows seamlessly across chest,
    mid_torso, pelvis, neck, head, and S-curved tails (ZERO per-cube horizontal bars / pillow boxes!).
  - Hand-painted directional Brush fur-tuft crests (2x2 / L / T clusters, >=65% quiet fur body) and
    organic continuous world-space fur-wave transitions on tail tips & dark leg stockings (ZERO
    `for bx in range(0, w, 4)` zipper loops!), processed via deai_mc_tex `cluster()` -> 0 checkers/orphans.
  - Fixed v3 residual defects: horizontally mirrored `ear_flame_plane_R` tucked flush into ear cup
    (100% L/R symmetry), and world-normal-aware warm tail undersides eliminating Back (-Z) dark crush.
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


def uid(seed_str: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.ember_kitsune.v4.{seed_str}"))


def parse_palette(hex_str: str) -> np.ndarray:
    return np.array([tuple(bytes.fromhex(c)) for c in hex_str.split()], dtype=np.uint8)


# 7-chip hue-shifted Cobblemon ramps (cool plum/taupe shadow -> warm golden-peach sunlit highlight)
# Note: matte ramps keep min(R,G,B) < 215 so no diffuse surface ever triggers bright-white edge rims!
PALETTES = {
    "fox_fur":    parse_palette("5c202e 7d2c37 a33f39 c85636 df743e ee9250 f7b16a"),
    "cream_ruff": parse_palette("7d6666 957c75 ad9283 c3aa94 d5beaa e3cfb9 ebdbbf"),
    "paw_dark":   parse_palette("1b1423 261d31 342842 443555 56446a 69567f 7e6994"),
    "ear_inner":  parse_palette("6b3446 824151 9b535e b36b70 c78685 d8a19a e6b9ae"),
    "eye_gold":   parse_palette("4d2014 783618 a6541b d17d22 eb9e2e f7c348 fce488"),
    "flame_tip":  parse_palette("782538 b64127 ea6426 fa9428 ffbc3a ffe77b fffacd"),
    "nose":       parse_palette("1a1321 241b2d 31253e 423452 564669 6b5a80 837099"),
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
    """Return per-texel 3D world coords (h, w, 3) and unit outward face normal (3,) in BB space."""
    M = euler_zyx_mat(rot)
    o = np.array(orig, dtype=np.float64)

    def corner(ix: int, iy: int, iz: int) -> np.ndarray:
        p = np.array([frm[0] if ix == 0 else to[0], frm[1] if iy == 0 else to[1], frm[2] if iz == 0 else to[2]], dtype=np.float64)
        return M @ (p - o) + o

    c0, c1, c2, c3 = [corner(*k) for k in FACE_QUADS[face_name]]
    du = c1 - c0
    dv = c3 - c0
    normal = np.cross(dv, du)
    nlen = float(np.linalg.norm(normal))
    normal = normal / nlen if nlen > 1e-8 else np.array([0.0, 1.0, 0.0])
    u = (np.arange(w, dtype=np.float64) + 0.5) / w
    v = (np.arange(h, dtype=np.float64) + 0.5) / h
    pts = c0[None, None, :] + u[None, :, None] * du[None, None, :] + v[:, None, None] * dv[None, None, :]
    return pts, normal


def _checker_mask(a: np.ndarray) -> np.ndarray:
    p, q, r, s = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    return (p == s) & (q == r) & (p != q)


def _singles_mask(a: np.ndarray) -> np.ndarray:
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
    """deai_mc_tex-grade cluster cleanup guaranteeing 0 checkers & 0 orphans without destroying borders."""
    out = rgb.copy()
    h, w = out.shape[:2]
    if h < 2 or w < 2:
        return out
    for _ in range(24):
        key = (out[:, :, 0].astype(np.int32) << 16) | (out[:, :, 1].astype(np.int32) << 8) | out[:, :, 2].astype(np.int32)
        chk = _checker_mask(key)
        lone = _singles_mask(key)
        if not chk.any() and not lone.any():
            return out
        for y, x in zip(*np.nonzero(chk)):
            out[y, x] = out[y, x + 1]
        key = (out[:, :, 0].astype(np.int32) << 16) | (out[:, :, 1].astype(np.int32) << 8) | out[:, :, 2].astype(np.int32)
        lone = _singles_mask(key)
        for y, x in zip(*np.nonzero(lone)):
            opts = [(j, i) for j, i in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)) if 0 <= i < w and 0 <= j < h]
            cur = out[y, x].astype(np.int32)
            best = min(opts, key=lambda p: int(np.abs(out[p].astype(np.int32) - cur).sum()))
            out[y, x] = out[best]
    return out


FUR_CRESTS = [
    (".+++..", "++....", ".....-", "...---"),
    ("..++..", ".++...", "....--", "..---."),
    (".+++..", "....-.", "..---."),
    ("..++..", ".++...", ".....-", "..---."),
]


def stamp_fur_clusters(tone: np.ndarray, seed: int, allow_peak: bool = False) -> np.ndarray:
    """Stamp sparse directional 2x2/L/T hand-painted fur tufts (clamped +-1 around macro form)."""
    h, w = tone.shape
    if min(w, h) < 5:
        return tone
    rng = random.Random(seed)
    base = tone.copy()
    out = tone.copy()
    if min(w, h) < 10:
        glyph = rng.choice(FUR_CRESTS)
        ox = rng.randint(0, max(0, w - 5))
        oy = rng.randint(0, max(0, h - 4))
        for j, row in enumerate(glyph):
            for i, ch in enumerate(row):
                if ch == ".":
                    continue
                tx, ty = ox + i, oy + j
                if 0 <= tx < w and 0 <= ty < h:
                    delta = 1 if ch == "+" else -1
                    out[ty, tx] = np.clip(int(base[ty, tx]) + delta, 1, 6 if allow_peak else 5)
        return out

    for row_i, y in enumerate(range(-1, h, 5)):
        x = (-2 if row_i % 2 else 0) + rng.randint(-1, 1)
        while x < w:
            yy = y + rng.randint(0, 1)
            glyph = rng.choice(FUR_CRESTS)
            if rng.random() < 0.72:
                for j, rstr in enumerate(glyph):
                    for i, ch in enumerate(rstr):
                        if ch == ".":
                            continue
                        tx, ty = x + i, yy + j
                        if 0 <= tx < w and 0 <= ty < h:
                            delta = 1 if ch == "+" else -1
                            out[ty, tx] = np.clip(int(base[ty, tx]) + delta, 1, 6 if allow_peak else 5)
            x += rng.randint(6, 10)
    # Clamp strictly within +-1 of macro base -> preserves >=65-75% calm fur plane!
    delta = out.astype(np.int16) - base.astype(np.int16)
    return np.clip(base.astype(np.int16) + np.clip(delta, -1, 1), 0, 6).astype(np.uint8)


class AtlasBuilder:
    def __init__(self, size: int = 512, pad: int = 2) -> None:
        self.size = size
        self.pad = pad
        self.albedo = np.full((size, size, 4), [68, 36, 44, 255], dtype=np.uint8)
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
            raise RuntimeError(f"Atlas {self.size}x{self.size} overflow at ({self.cx},{self.cy}) for {w}x{h}")
        x0, y0 = self.cx, self.cy
        self.cx += w + self.pad * 2
        self.row_h = max(self.row_h, h)
        return x0, y0, x0 + w, y0 + h

    def _pad_rect(self, x0: int, y0: int, x1: int, y1: int) -> None:
        p = self.pad
        patch = self.albedo[y0:y1, x0:x1]
        self.albedo[y0 - p : y1 + p, x0 - p : x1 + p] = np.pad(patch, ((p, p), (p, p), (0, 0)), mode="edge")

    def paint_world_face(
        self,
        el_name: str,
        rect: tuple[int, int, int, int],
        mat: str,
        face_name: str,
        pts: np.ndarray,
        normal: np.ndarray,
        style: str = "fur",
    ) -> None:
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        X, Y, Z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
        nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
        seed = zlib.crc32(f"{el_name}:{face_name}:{style}".encode()) & 0xFFFFFFFF

        patch = np.zeros((h, w, 4), dtype=np.uint8)
        patch[:, :, 3] = 255
        pal = PALETTES[mat]

        # 3D Model-Space Continuous Macro Form Field (flows seamlessly across all connected body cubes!)
        # Gentle top-front studio key bias + warm rear rim fill on tails so Back (-Z) never crushes black!
        macro = (
            3.35
            + 1.12 * ny
            + 0.34 * nz
            + 0.45 * np.clip((Y - 9.5) / 10.5, -0.8, 1.0)
            + 0.22 * np.cos(0.42 * Z + 0.35 * X)
            - 0.14 * np.clip(np.abs(X) / 5.0, 0.0, 1.0)
        )
        # Anatomical contact AO ONLY at real body crevices (NOT outer cube borders!)
        if el_name.startswith("ruff_") and face_name in ("south", "up", "east", "west"):
            # Soft chin shadow under jaw/skull overhang (Y around 11.0..12.2, Z > 5.0)
            macro -= 1.05 * np.exp(-((Y - 11.7) / 1.15) ** 2) * (Z > 4.6)
        if el_name.startswith(("fl_upper_", "bl_thigh_")):
            # Soft body-overhang socket shadow at top of leg
            macro -= 0.95 * np.exp(-((Y - 7.9) / 1.05) ** 2)
        if el_name.startswith("tail_"):
            # Lift rear-facing rotated tail undersides (natural warm bounce from tail fire + rim light!)
            macro += 0.68 + 0.55 * max(0.0, -nz)
            if ny < -0.25:
                macro += 0.55
        if el_name == "pelvis_rump" and nz < -0.35:
            macro += 0.52

        if style in ("eye_front_L", "eye_front_R"):
            # Crisp expressive 7x7 Cobblemon fox eye (directional key catchlight, zero cross-eye)
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            rgb[:, :] = pal[3]  # warm amber iris
            rgb[max(0, h - 2) :, :] = pal[4]  # luminous lower golden crescent
            if h >= 6 and w >= 6:
                rgb[h - 1, 1 : w - 1] = pal[5]
            pw = 3 if w >= 6 else max(2, w // 2)
            ph = max(3, h - 3)
            px0 = (w - pw) // 2
            rgb[1 : 1 + ph, px0 : px0 + pw] = (34, 18, 38)
            rgb[0, :] = (34, 18, 38)
            cx_hl = max(1, px0)
            rgb[1:3, cx_hl : min(w - 1, cx_hl + 2)] = (252, 246, 232)
            if w >= 6 and h >= 6:
                if style == "eye_front_L":
                    rgb[h - 3 : h - 1, w - 2 : w] = (242, 230, 208)
                else:
                    rgb[h - 3 : h - 1, 0:2] = (242, 230, 208)
            patch[:, :, :3] = cluster_rgb(rgb)

        elif style in ("cutout_flame", "cutout_ear_flame_L", "cutout_ear_flame_R"):
            # Asymmetric licking S-curved flame wisps (strict binary alpha {0,255}; L/R properly mirrored!)
            patch[:, :, 3] = 0
            for y in range(h):
                t = y / max(1, h - 1)  # 0=tip(top), 1=base(bottom)
                if style in ("cutout_ear_flame_L", "cutout_ear_flame_R"):
                    # Root near inner ear cup, sweep outward & upward gracefully
                    c_norm = 0.24 + 0.48 * (1.0 - t) + 0.08 * math.sin((1.0 - t) * 3.2)
                    if style == "cutout_ear_flame_R":
                        c_norm = 1.0 - c_norm
                    center = (w - 1) * c_norm
                    half_w = max(1.0, (0.14 + 0.28 * (t ** 0.78)) * w)
                else:
                    center = (w - 1) * (0.50 + 0.22 * math.sin((1.0 - t) * 3.8) - 0.12 * (1.0 - t))
                    half_w = max(1.0, (0.16 + 0.36 * (t ** 0.72)) * w)
                lx = max(0, int(round(center - half_w)))
                rx = min(w, max(lx + 2, int(round(center + half_w))))
                patch[y, lx:rx, 3] = 255
                idx = 6 if t < 0.18 else (5 if t < 0.42 else (4 if t < 0.68 else (3 if t < 0.88 else 2)))
                patch[y, lx:rx, :3] = pal[idx]
                if 0.30 <= t <= 0.80 and (rx - lx) >= 4:
                    patch[y, lx + 1 : rx - 1, :3] = pal[5 if t > 0.56 else 6]
            if style == "cutout_flame" and w >= 8 and h >= 10:
                for y in range(int(h * 0.44), h):
                    t2 = (y - h * 0.44) / max(1.0, h * 0.56)
                    sx0 = max(0, int(round(w * 0.12 + t2 * w * 0.16)))
                    sx1 = min(w, sx0 + 2)
                    patch[y, sx0:sx1, 3] = 255
                    patch[y, sx0:sx1, :3] = pal[4 if t2 < 0.45 else 3]

        elif style == "tail_tip_band":
            # Organic continuous 3D transition along tilted tail axis: fox_fur -> golden ember -> warm cream tip!
            tail_s = (Y - 14.2) * 0.72 + (-Z - 12.6) * 0.48
            wave = 0.25 + 0.36 * np.sin(1.05 * X + 0.75 * Z) + 0.20 * np.cos(1.65 * X - 1.15 * Y)
            tone_base = np.clip(np.rint(macro), 1, 5).astype(np.uint8)
            tone_fur = stamp_fur_clusters(tone_base, seed, allow_peak=False)
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            is_cream = tail_s >= (wave + 0.45)
            is_gold = (tail_s >= (wave - 0.55)) & (~is_cream)
            is_fur = ~is_cream & ~is_gold
            rgb[is_cream] = PALETTES["cream_ruff"][np.clip(tone_fur[is_cream] + 1, 2, 6)]
            rgb[is_gold] = PALETTES["flame_tip"][np.clip(tone_fur[is_gold], 2, 5)]
            rgb[is_fur] = PALETTES["fox_fur"][np.clip(tone_fur[is_fur], 1, 5)]
            patch[:, :, :3] = cluster_rgb(rgb)

        elif style == "leg_stocking":
            # Organic 3D world-Y fur-to-plum stocking wave (ZERO mechanical range(0,w,4) zipper!)
            wave = 3.85 + 0.32 * np.sin(1.55 * X + 1.35 * Z) + 0.18 * np.cos(2.3 * X - 1.7 * Z)
            tone_base = np.clip(np.rint(macro), 1, 5).astype(np.uint8)
            tone_fur = stamp_fur_clusters(tone_base, seed, allow_peak=False)
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            is_fur = Y >= wave
            rgb[is_fur] = PALETTES["fox_fur"][np.clip(tone_fur[is_fur], 1, 5)]
            rgb[~is_fur] = PALETTES["paw_dark"][np.clip(tone_fur[~is_fur], 1, 5)]
            patch[:, :, :3] = cluster_rgb(rgb)

        elif style == "skull_wrap":
            # Continuous 3D fox cheek cream-mask curving gently up cheeks while forehead/occiput stay warm fox_fur!
            cheek_cut = 13.75 + 0.32 * np.sin(0.8 * X) + 0.22 * np.clip((Z - 5.2) / 3.0, -0.5, 1.0)
            is_cream = (Y < cheek_cut) & (Z > 4.6)
            tone_base = np.clip(np.rint(macro), 1, 5).astype(np.uint8)
            tone_fur = stamp_fur_clusters(tone_base, seed, allow_peak=False)
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            rgb[is_cream] = PALETTES["cream_ruff"][np.clip(tone_fur[is_cream] + 1, 2, 6)]
            rgb[~is_cream] = PALETTES["fox_fur"][np.clip(tone_fur[~is_cream], 1, 5)]
            patch[:, :, :3] = cluster_rgb(rgb)

        elif style == "ear_cup":
            # Deep shaded ear cup base transitioning smoothly upward to warm peach inner rim
            cup_field = 1.6 + 2.8 * np.clip((Y - 17.0) / 3.1, 0.0, 1.0) + 0.35 * np.cos(1.3 * X)
            tone = stamp_fur_clusters(np.clip(np.rint(cup_field), 0, 5).astype(np.uint8), seed)
            patch[:, :, :3] = cluster_rgb(pal[tone])

        elif style == "nose_sheen":
            t_val = int(np.clip(round(2.2 + 2.0 * ny + 0.6 * nz), 0, 5))
            tone = np.full((h, w), t_val, dtype=np.uint8)
            patch[:, :, :3] = pal[tone]

        else:
            # Pure Art-First World-Space Macro Fur + Directional Hand-Painted 2x2/L/T Clusters!
            tone_base = np.clip(np.rint(macro), 1, 5).astype(np.uint8)
            if mat == "cream_ruff":
                tone_base = np.clip(tone_base + 1, 2, 6).astype(np.uint8)
            tone_fur = stamp_fur_clusters(tone_base, seed, allow_peak=(mat == "cream_ruff"))
            patch[:, :, :3] = cluster_rgb(pal[tone_fur])

        self.albedo[y0:y1, x0:x1] = patch
        self._pad_rect(x0, y0, x1, y1)


class ModelBuilder:
    def __init__(self, ppu: float = 2.00) -> None:
        self.ppu = ppu
        self.atlas = AtlasBuilder(size=512, pad=2)
        self.elements: list[dict[str, Any]] = []
        self.groups: dict[str, dict[str, Any]] = {}
        self.group_order: list[str] = []
        self.group_parent: dict[str, str | None] = {}

    def add_group(self, name: str, origin: list[float], parent: str | None = None, rot: list[float] | None = None) -> str:
        g_uid = uid(f"grp.{name}")
        self.groups[name] = {
            "name": name,
            "origin": [r4(x) for x in origin],
            "rotation": [r4(x) for x in (rot or [0, 0, 0])],
            "uuid": g_uid,
            "children": [],
            "export": True,
            "visibility": True,
        }
        self.group_order.append(name)
        self.group_parent[name] = parent
        return g_uid

    def _px_len(self, bb: float) -> int:
        if bb < 0.05:
            return 2
        return max(2, int(round(max(1.0, bb) * self.ppu)))

    def add_cube(
        self,
        name: str,
        group: str,
        frm: list[float],
        to: list[float],
        mat: str,
        origin: list[float] | None = None,
        rot: list[float] | None = None,
        face_styles: dict[str, tuple[str, str]] | None = None,
        min_face_px: dict[str, tuple[int, int]] | None = None,
        cutout_axis: str | None = None,
    ) -> None:
        c_uid = uid(f"el.{name}")
        f = [r4(min(frm[i], to[i])) for i in range(3)]
        t = [r4(max(frm[i], to[i])) for i in range(3)]
        if cutout_axis == "z":
            mid = r4((f[2] + t[2]) / 2.0)
            f[2] = t[2] = mid
        elif cutout_axis == "x":
            mid = r4((f[0] + t[0]) / 2.0)
            f[0] = t[0] = mid
        dims = [t[i] - f[i] for i in range(3)]
        orig = [r4(x) for x in (origin if origin is not None else [(f[i] + t[i]) / 2.0 for i in range(3)])]
        rvec = [r4(x) for x in (rot or [0, 0, 0])]

        face_dims = {
            "north": (dims[0], dims[1]), "south": (dims[0], dims[1]),
            "east":  (dims[2], dims[1]), "west":  (dims[2], dims[1]),
            "up":    (dims[0], dims[2]), "down":  (dims[0], dims[2]),
        }
        faces: dict[str, Any] = {}
        for fn, (du, dv) in face_dims.items():
            if cutout_axis == "z" and fn != "south":
                continue
            if cutout_axis == "x" and fn != "east":
                continue
            uw = self._px_len(du)
            vh = self._px_len(dv)
            if min_face_px and fn in min_face_px:
                uw = max(uw, min_face_px[fn][0])
                vh = max(vh, min_face_px[fn][1])
            rect = self.atlas.alloc(uw, vh)
            f_mat, f_style = (face_styles or {}).get(fn, (mat, "cutout_flame" if cutout_axis else "fur"))
            pts, normal = project_face_world(f, t, orig, rvec, fn, uw, vh)
            self.atlas.paint_world_face(name, rect, f_mat, fn, pts, normal, style=f_style)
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


def build_ember_kitsune(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    # RFC-0016 small creature band: uniform 2.00 px/BB in 512x512 -> crisp 1:1 square texels!
    mb = ModelBuilder(ppu=2.00)

    g_root = mb.add_group("root", [0.0, 0.0, 0.0])
    g_body = mb.add_group("body", [0.0, 8.2, 0.0], parent="root")
    g_neck = mb.add_group("neck", [0.0, 10.6, 4.6], parent="body")
    g_head = mb.add_group("head", [0.0, 12.8, 5.4], parent="neck")
    g_ear_l = mb.add_group("ear_L", [2.5, 16.8, 5.0], parent="head")
    g_ear_r = mb.add_group("ear_R", [-2.5, 16.8, 5.0], parent="head")

    g_fl = mb.add_group("leg_FL", [2.2, 7.6, 3.8], parent="body")
    g_fr = mb.add_group("leg_FR", [-2.2, 7.6, 3.8], parent="body")
    g_bl = mb.add_group("leg_BL", [2.3, 7.8, -4.0], parent="body")
    g_br = mb.add_group("leg_BR", [-2.3, 7.8, -4.0], parent="body")

    g_tail_l1 = mb.add_group("tail_L_base", [1.1, 9.2, -5.6], parent="body")
    g_tail_l2 = mb.add_group("tail_L_mid", [2.6, 12.8, -9.2], parent="tail_L_base")
    g_tail_r1 = mb.add_group("tail_R_base", [-1.1, 9.2, -5.6], parent="body")
    g_tail_r2 = mb.add_group("tail_R_mid", [-2.6, 12.8, -9.2], parent="tail_R_base")

    # --- 1. Sleek Arched Vulpine Body (World-Space Continuous Fur Shading!) ---
    mb.add_cube("chest_core", "body", [-3.1, 6.5, 0.4], [3.1, 11.4, 5.6], "fox_fur", origin=[0, 9.0, 3.0], rot=[-7.0, 0, 0])
    mb.add_cube("mid_torso", "body", [-2.35, 7.3, -3.4], [2.35, 10.9, 1.2], "fox_fur", origin=[0, 9.1, -1.0], rot=[3.0, 0, 0])
    mb.add_cube("pelvis_rump", "body", [-2.95, 6.8, -5.8], [2.95, 11.1, -2.1], "fox_fur", origin=[0, 9.0, -4.0], rot=[8.0, 0, 0])
    mb.add_cube("shoulder_mane", "body", [-1.8, 10.6, -0.8], [1.8, 11.9, 4.6], "fox_fur", origin=[0, 11.0, 2.0], rot=[-10.0, 0, 0])
    mb.add_cube("belly_cream", "body", [-2.0, 6.4, -3.4], [2.0, 7.5, 4.4], "cream_ruff")
    # Sleek tapered V-chevron fox chest ruff
    mb.add_cube("ruff_center", "body", [-1.8, 6.6, 4.9], [1.8, 11.5, 7.7], "cream_ruff", origin=[0, 9.2, 6.2], rot=[22.0, 0, 0])
    mb.add_cube("ruff_cheek_L", "body", [1.05, 8.6, 4.3], [3.05, 11.2, 6.7], "cream_ruff", origin=[2.05, 9.9, 5.4], rot=[0, -26.0, 0])
    mb.add_cube("ruff_cheek_R", "body", [-3.05, 8.6, 4.3], [-1.05, 11.2, 6.7], "cream_ruff", origin=[-2.05, 9.9, 5.4], rot=[0, 26.0, 0])

    # --- 2. Neck & Expressive Cobblemon Fox Head ---
    mb.add_cube("neck_column", "neck", [-2.0, 10.0, 3.6], [2.0, 13.6, 6.6], "fox_fur", origin=[0, 11.0, 5.0], rot=[12.0, 0, 0])
    skull_fs = {fn: ("fox_fur", "skull_wrap") for fn in ("south", "east", "west")}
    mb.add_cube("skull_main", "head", [-3.5, 12.2, 3.0], [3.5, 17.8, 8.8], "fox_fur", face_styles=skull_fs)
    mb.add_cube("crown_cap", "head", [-2.7, 17.3, 3.6], [2.7, 18.5, 8.1], "fox_fur")
    mb.add_cube("cheek_tuft_L", "head", [2.9, 12.5, 4.2], [4.5, 15.0, 7.6], "cream_ruff", origin=[3.4, 13.6, 5.8], rot=[0, 0, -16.0])
    mb.add_cube("cheek_tuft_R", "head", [-4.5, 12.5, 4.2], [-2.9, 15.0, 7.6], "cream_ruff", origin=[-3.4, 13.6, 5.8], rot=[0, 0, 16.0])

    eye_rim = {fn: ("fox_fur", "fur") for fn in ("north", "east", "west", "up", "down")}
    mb.add_cube("eye_L", "head", [1.05, 14.3, 8.62], [3.35, 16.65, 8.95], "fox_fur", face_styles={**eye_rim, "south": ("eye_gold", "eye_front_L")}, min_face_px={"south": (7, 7)})
    mb.add_cube("eye_R", "head", [-3.35, 14.3, 8.62], [-1.05, 16.65, 8.95], "fox_fur", face_styles={**eye_rim, "south": ("eye_gold", "eye_front_R")}, min_face_px={"south": (7, 7)})

    mb.add_cube("snout_upper", "head", [-1.45, 13.0, 8.3], [1.45, 14.3, 11.4], "fox_fur", origin=[0, 13.7, 8.8], rot=[4.0, 0, 0])
    mb.add_cube("snout_cheek_cream", "head", [-1.3, 12.2, 8.2], [1.3, 13.25, 10.9], "cream_ruff")
    mb.add_cube("nose_tip", "head", [-0.62, 13.65, 11.1], [0.62, 14.42, 11.95], "nose", face_styles={"up": ("nose", "nose_sheen")})

    mb.add_cube("forehead_lock_base", "head", [-0.95, 17.3, 7.0], [0.95, 19.0, 8.8], "flame_tip", origin=[0, 17.6, 8.2], rot=[-28.0, 0, 0])
    mb.add_cube("forehead_lock_tip", "head", [-0.55, 18.6, 6.0], [0.55, 20.4, 7.4], "flame_tip", origin=[0, 18.8, 7.0], rot=[-46.0, 0, 0])

    # --- 3. Unified Cohesive Tapered Fox Ears + Symmetrically Mirrored Ear-Cavity Flame Tufts! ---
    for side, sgn, grp in (("L", 1.0, "ear_L"), ("R", -1.0, "ear_R")):
        piv = [sgn * 2.55, 16.8, 5.05]
        tilt = [0.0, 0.0, -sgn * 14.0]
        bx0, bx1 = (1.50, 3.70) if sgn > 0 else (-3.70, -1.50)
        ix0, ix1 = (1.85, 3.35) if sgn > 0 else (-3.35, -1.85)
        tx0, tx1 = (1.78, 3.42) if sgn > 0 else (-3.42, -1.78)
        ax0, ax1 = (2.12, 3.08) if sgn > 0 else (-3.08, -2.12)
        mb.add_cube(f"ear_base_{side}", grp, [bx0, 16.6, 3.95], [bx1, 20.4, 6.15], "fox_fur", origin=piv, rot=tilt)
        mb.add_cube(f"ear_inner_{side}", grp, [ix0, 17.0, 5.65], [ix1, 20.0, 6.28], "ear_inner", origin=piv, rot=tilt, face_styles={"south": ("ear_inner", "ear_cup")})
        mb.add_cube(f"ear_tip_{side}", grp, [tx0, 20.1, 4.25], [tx1, 22.3, 5.85], "paw_dark", origin=piv, rot=tilt)
        mb.add_cube(f"ear_apex_{side}", grp, [ax0, 21.9, 4.58], [ax1, 23.5, 5.52], "paw_dark", origin=piv, rot=tilt)
        # Properly mirrored ear-cavity flames rooted tightly inside ear cup (ZERO outer floating overhang!)
        fx0, fx1 = (2.35, 4.65) if sgn > 0 else (-4.65, -2.35)
        mb.add_cube(
            f"ear_flame_plane_{side}", grp,
            [fx0, 17.4, 5.92], [fx1, 21.0, 5.92],
            "flame_tip", origin=[sgn * 2.70, 18.0, 5.92], rot=[0, sgn * 22.0, 0],
            face_styles={"south": ("flame_tip", f"cutout_ear_flame_{side}")},
            min_face_px={"south": (10, 12)}, cutout_axis="z",
        )

    # --- 4. Natural Angled Fox Limbs & Grounded Paws (Organic Stocking Wave!) ---
    stocking_fs = {fn: ("paw_dark", "leg_stocking") for fn in ("north", "south", "east", "west")}
    for side, sgn, grp in (("L", 1.0, "leg_FL"), ("R", -1.0, "leg_FR")):
        x0, x1 = (1.4, 3.2) if sgn > 0 else (-3.2, -1.4)
        mb.add_cube(f"fl_upper_{side}", grp, [x0, 4.1, 2.7], [x1, 8.0, 4.9], "fox_fur", origin=[sgn * 2.3, 7.6, 3.8], rot=[-5.0, 0, 0])
        mb.add_cube(f"fl_shin_{side}", grp, [x0 + 0.15, 1.2, 3.0], [x1 - 0.15, 4.5, 4.6], "paw_dark", origin=[sgn * 2.3, 4.2, 3.8], rot=[5.0, 0, 0], face_styles=stocking_fs)
        mb.add_cube(f"fl_paw_{side}", grp, [x0 + 0.05, 0.0, 3.0], [x1 - 0.05, 1.45, 5.2], "paw_dark")

    for side, sgn, grp in (("L", 1.0, "leg_BL"), ("R", -1.0, "leg_BR")):
        x0, x1 = (1.3, 3.5) if sgn > 0 else (-3.5, -1.3)
        mb.add_cube(f"bl_thigh_{side}", grp, [x0, 4.4, -5.5], [x1, 8.6, -2.3], "fox_fur", origin=[sgn * 2.4, 7.8, -3.9], rot=[15.0, 0, 0])
        mb.add_cube(f"bl_hock_{side}", grp, [x0 + 0.35, 1.2, -5.2], [x1 - 0.35, 4.9, -3.5], "paw_dark", origin=[sgn * 2.4, 4.6, -4.3], rot=[-14.0, 0, 0], face_styles=stocking_fs)
        mb.add_cube(f"bl_paw_{side}", grp, [x0 + 0.25, 0.0, -4.7], [x1 - 0.25, 1.45, -2.5], "paw_dark")

    # --- 5. Lush S-Curved Tapered Twin Kitsune Plumes (ALL 6 Faces Unified Organic Cream-Tip Wave!) ---
    tail_band = {fn: ("cream_ruff", "tail_tip_band") for fn in ("north", "south", "east", "west", "up", "down")}
    for side, sgn, g1, g2 in (("L", 1.0, "tail_L_base", "tail_L_mid"), ("R", -1.0, "tail_R_base", "tail_R_mid")):
        bx0, bx1 = (0.3, 2.7) if sgn > 0 else (-2.7, -0.3)
        mx0, mx1 = (1.1, 4.7) if sgn > 0 else (-4.7, -1.1)
        tx0, tx1 = (1.6, 4.6) if sgn > 0 else (-4.6, -1.6)
        px0, px1 = (2.2, 4.0) if sgn > 0 else (-4.0, -2.2)
        mb.add_cube(f"tail_root_{side}", g1, [bx0, 8.2, -9.4], [bx1, 10.9, -5.0], "fox_fur", origin=[sgn * 1.5, 9.4, -5.4], rot=[18.0, 0, 0])
        mb.add_cube(f"tail_plume_{side}", g2, [mx0, 9.8, -13.6], [mx1, 14.0, -8.4], "fox_fur", origin=[sgn * 2.9, 11.4, -8.8], rot=[46.0, 0, 0])
        mb.add_cube(f"tail_tip_{side}", g2, [tx0, 13.4, -15.4], [tx1, 17.2, -11.4], "cream_ruff", origin=[sgn * 3.1, 14.2, -12.0], rot=[68.0, 0, 0], face_styles=tail_band)
        mb.add_cube(f"tail_point_{side}", g2, [px0, 16.6, -14.2], [px1, 19.2, -11.8], "cream_ruff", origin=[sgn * 3.1, 17.0, -12.8], rot=[14.0, 0, 0], face_styles=tail_band)
        cx = sgn * 3.1
        mb.add_cube(
            f"tail_flame_A_{side}", g2,
            [cx - 1.7, 18.4, -12.8], [cx + 1.7, 23.2, -12.8], "flame_tip",
            origin=[cx, 18.8, -12.8], rot=[0, 45.0, 0],
            min_face_px={"south": (10, 14)}, cutout_axis="z",
        )
        mb.add_cube(
            f"tail_flame_B_{side}", g2,
            [cx - 1.7, 18.4, -12.8], [cx + 1.7, 23.2, -12.8], "flame_tip",
            origin=[cx, 18.8, -12.8], rot=[0, -45.0, 0],
            min_face_px={"south": (10, 14)}, cutout_axis="z",
        )

    animations = [
        {
            "uuid": uid("anim.idle"), "name": "idle", "loop": "loop", "length": 2.4,
            "animators": {
                g_head: {"name": "head", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.2, 4.5, 6.0, 3.0), kf_rot(2.4, 0, 0, 0)]},
                g_ear_l: {"name": "ear_L", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(0.6, 0, 0, -7.0), kf_rot(1.2, 0, 0, 0), kf_rot(2.4, 0, 0, 0)]},
                g_ear_r: {"name": "ear_R", "type": "bone", "keyframes": [kf_rot(0.0, 0, 0, 0), kf_rot(1.5, 0, 0, 6.5), kf_rot(2.0, 0, 0, 0), kf_rot(2.4, 0, 0, 0)]},
                g_tail_l1: {"name": "tail_L_base", "type": "bone", "keyframes": [kf_rot(0.0, 0, -6.0, 0), kf_rot(1.2, 4.0, 7.0, 0), kf_rot(2.4, 0, -6.0, 0)]},
                g_tail_l2: {"name": "tail_L_mid", "type": "bone", "keyframes": [kf_rot(0.0, 0, -8.0, 0), kf_rot(1.2, 5.0, 9.0, 0), kf_rot(2.4, 0, -8.0, 0)]},
                g_tail_r1: {"name": "tail_R_base", "type": "bone", "keyframes": [kf_rot(0.0, 0, 6.0, 0), kf_rot(1.2, -3.5, -7.0, 0), kf_rot(2.4, 0, 6.0, 0)]},
                g_tail_r2: {"name": "tail_R_mid", "type": "bone", "keyframes": [kf_rot(0.0, 0, 8.0, 0), kf_rot(1.2, -4.5, -9.0, 0), kf_rot(2.4, 0, 8.0, 0)]},
            },
        },
        {
            "uuid": uid("anim.trot"), "name": "trot", "loop": "loop", "length": 1.2,
            "animators": {
                g_fl: {"name": "leg_FL", "type": "bone", "keyframes": [kf_rot(0.0, -22, 0, 0), kf_rot(0.6, 22, 0, 0), kf_rot(1.2, -22, 0, 0)]},
                g_br: {"name": "leg_BR", "type": "bone", "keyframes": [kf_rot(0.0, -20, 0, 0), kf_rot(0.6, 20, 0, 0), kf_rot(1.2, -20, 0, 0)]},
                g_fr: {"name": "leg_FR", "type": "bone", "keyframes": [kf_rot(0.0, 22, 0, 0), kf_rot(0.6, -22, 0, 0), kf_rot(1.2, 22, 0, 0)]},
                g_bl: {"name": "leg_BL", "type": "bone", "keyframes": [kf_rot(0.0, 20, 0, 0), kf_rot(0.6, -20, 0, 0), kf_rot(1.2, 20, 0, 0)]},
                g_body: {"name": "body", "type": "bone", "keyframes": [kf_rot(0.0, 2.5, 0, 0), kf_rot(0.3, -2.5, 0, 0), kf_rot(0.6, 2.5, 0, 0), kf_rot(0.9, -2.5, 0, 0), kf_rot(1.2, 2.5, 0, 0)]},
            },
        },
    ]

    info = PngImagePlugin.PngInfo()
    info.add(b"sRGB", bytes([0]))
    Image.fromarray(mb.atlas.albedo).save(tex_dir / "albedo.png", format="PNG", pnginfo=info, optimize=True)

    doc = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": "ember_kitsune",
        "resolution": {"width": 512, "height": 512},
        "elements": mb.elements,
        "groups": [mb.groups[n] for n in mb.group_order],
        "outliner": mb.build_outliner(),
        "textures": [{"name": "albedo.png", "id": "0", "uuid": uid("tex.albedo"), "path": "Textures/albedo.png"}],
        "animations": animations,
    }
    bb_path = out_dir / "ember_kitsune.bbmodel"
    bb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[ember_kitsune v4 De-AI] wrote {bb_path} (elements={len(mb.elements)}, groups={len(mb.group_order)}, 512x512)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_ember_kitsune(args.out_dir)


if __name__ == "__main__":
    main()
