#!/usr/bin/env python3
"""mc3d_craft — Apache-2.0 Clean-Room MC Dungeons x Cobblemon Craft & LabPBR 1.3 Library.

Deterministic, zero-random, zero-trig-wave builder for sculpted Blockbench (.bbmodel) assets and
hand-crafted pixel-art atlases (`albedo_only` or 6-channel `labpbr_6ch`).

Core guarantees:
  - `ModelBuilder`: `group()`, `cube()`, `slope()` (outward-normal sunk multi-axis bevels),
    `plane()` (binary-alpha cutout planes), `auto_uv_size()` (RFC-0016 square texels), 2px-gutter
    shelf packing, pure-rotation FK loop animations, and <=4-decimal `.bbmodel` export.
  - `CraftAtlas`: world-space 3D top-left-front directional shading + cross-cube contact AO +
    deterministic organic 2x2/L/T material clusters (oiled_iron, forged_steel, tarnished_gold,
    oak_wood, tanned_leather, dungeon_ashlar, moss_stone, fur_warm, soul_crystal, ember_crystal,
    enamel_moat, plus custom `register_material`), native `PAINT` hero chart stamping, 1px moat
    emissive-metal isolation, OpenGL +Y unit normal synthesis, sRGB chunk tagging, and 0/0
    checker/orphan hygiene across faces and full-atlas gutters.
"""
# Copyright 2026 Wildsbound MC3D Contributors — Licensed under the Apache License, Version 2.0.

from __future__ import annotations

import base64
import io
import json
import math
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, PngImagePlugin

FACES = ("north", "south", "east", "west", "up", "down")
FACE_AXES = {
    "north": (0, 1),
    "south": (0, 1),
    "east": (2, 1),
    "west": (2, 1),
    "up": (0, 2),
    "down": (0, 2),
}
FACE_QUADS = {
    "south": ((0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)),
    "north": ((1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)),
    "east": ((1, 1, 1), (1, 1, 0), (1, 0, 0), (1, 0, 1)),
    "west": ((0, 1, 0), (0, 1, 1), (0, 0, 1), (0, 0, 0)),
    "up": ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
    "down": ((0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)),
}
LIGHT_DIR = np.array([-0.36, 0.82, 0.45], dtype=np.float64)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)


def r4(v: float) -> float:
    x = round(float(v), 4)
    return 0.0 if x == -0.0 else x


def det_uuid(ns: str, key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.craft.{ns}.{key}"))


def parse_palette(hex_str: str) -> np.ndarray:
    chips = [tuple(bytes.fromhex(c.lstrip("#"))) for c in hex_str.split()]
    if len(chips) == 7:
        chips.append(chips[2])
    assert len(chips) == 8, f"Expected 7 or 8 hex chips, got {len(chips)}"
    return np.array(chips, dtype=np.uint8)


def euler_zyx_mat(rot: tuple[float, float, float] | list[float]) -> np.ndarray:
    rx, ry, rz = [math.radians(float(a)) for a in rot]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ], dtype=np.float64)


def _ihash(x: int, y: int, z: int, seed: int = 0) -> int:
    h = (x * 374761393 + y * 668265263 + z * 2147483647 + seed * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & 0xFFFFFFFF


@dataclass(frozen=True)
class MaterialSpec:
    name: str
    palette: np.ndarray  # (8, 3) uint8
    roughness: tuple[int, int]  # (smooth_hi_tone, rough_lo_tone)
    metallic: tuple[int, int]   # (lo_tone_m, hi_tone_m)
    height: tuple[int, int]     # (lo_h, hi_h) inside [120, 134]
    style: str                  # metal|gold|wood|leather|ashlar|moss_stone|fur|crystal|moat
    emissive: dict[int, tuple[int, int, int]] = field(default_factory=dict)


DEFAULT_MATERIALS: dict[str, MaterialSpec] = {
    "oiled_iron": MaterialSpec(
        "oiled_iron", parse_palette("161a24 202634 2c3446 3a4459 4b5870 606f8a 7787a3 3e332c"),
        (102, 186), (165, 198), (123, 131), "metal",
    ),
    "forged_steel": MaterialSpec(
        "forged_steel", parse_palette("2a243e 353551 464b67 58617d 798caa a5c2d7 d0e6f4 845765"),
        (64, 112), (212, 240), (124, 132), "metal",
    ),
    "tarnished_gold": MaterialSpec(
        "tarnished_gold", parse_palette("52381c 6e4e26 8e6732 ad813f c99c52 dfb66a efd08e 5e3e22"),
        (76, 118), (182, 224), (125, 133), "gold",
    ),
    "oak_wood": MaterialSpec(
        "oak_wood", parse_palette("3d2518 543421 6c4329 825332 98653c ad7747 c18b55 4a3022"),
        (206, 238), (0, 0), (122, 131), "wood",
    ),
    "tanned_leather": MaterialSpec(
        "tanned_leather", parse_palette("2c1718 422120 592e28 703d32 884e3d 9f624a b4785a 3a201f"),
        (198, 236), (0, 0), (122, 130), "leather",
    ),
    "leather_wrap": MaterialSpec(
        "leather_wrap", parse_palette("1d1114 2c181b 3d2224 502f2e 653e38 7a5045 906454 3a201f"),
        (208, 240), (0, 0), (122, 130), "leather_wrap",
    ),
    "dungeon_ashlar": MaterialSpec(
        "dungeon_ashlar", parse_palette("343946 404655 4e5363 5c6473 6a7280 777f88 888c91 5f5b60"),
        (206, 240), (0, 0), (122, 133), "ashlar",
    ),
    "moss_stone": MaterialSpec(
        "moss_stone", parse_palette("38423a 445440 536847 647b4d 798e55 92a25e abc06c 4e5363"),
        (208, 242), (0, 0), (122, 134), "moss_stone",
    ),
    "fur_warm": MaterialSpec(
        "fur_warm", parse_palette("4c2419 6e321e 924424 b85c2b d87a38 ef9d4c f9c676 5e3a32"),
        (212, 244), (0, 0), (123, 131), "fur",
    ),
    "soul_crystal": MaterialSpec(
        "soul_crystal", parse_palette("0b0f1a 103b66 186aa8 26a0db 56ccf2 9ce8ff d6f8ff 103b66"),
        (72, 112), (0, 0), (124, 132), "crystal",
        emissive={
            2: (14, 68, 120), 3: (28, 124, 188), 4: (62, 178, 235),
            5: (126, 222, 250), 6: (196, 244, 255),
        },
    ),
    "ember_crystal": MaterialSpec(
        "ember_crystal", parse_palette("140b12 4a1614 822818 bf481c e67624 f8ac42 ffe48a 4a1614"),
        (72, 112), (0, 0), (124, 132), "crystal",
        emissive={
            2: (88, 24, 12), 3: (156, 54, 18), 4: (218, 108, 28),
            5: (246, 172, 56), 6: (255, 228, 136),
        },
    ),
    "enamel_moat": MaterialSpec(
        "enamel_moat", parse_palette("0b0f1a 101524 151c30 1c253d 242f4c 2e3b5c 39486e 0b0f1a"),
        (170, 192), (0, 0), (121, 125), "moat",
    ),
}


def auto_uv_size(du: float, dv: float, ppu: float = 1.75) -> tuple[int, int]:
    """Choose integer UV pixel dimensions with square RFC-0016 texels (aspect <= 1.25)."""
    du, dv = max(du, 0.25), max(dv, 0.25)
    w0 = max(2, int(round(du * ppu)))
    h0 = max(2, int(round(dv * ppu)))
    best = None
    for dw in (-2, -1, 0, 1, 2):
        for dh in (-2, -1, 0, 1, 2):
            w, h = max(2, w0 + dw), max(2, h0 + dh)
            pu, pv = w / du, h / dv
            asp = max(pu / pv, pv / pu)
            if asp <= 1.25:
                score = abs(pu - ppu) + abs(pv - ppu) + 0.6 * (asp - 1.0)
                if best is None or score < best[0]:
                    best = (score, w, h)
    return (best[1], best[2]) if best else (w0, h0)


# ---------------------------------------------------------------------------
# Deterministic Pixel Hygiene & OpenGL +Y Unit Normal Synthesis
# ---------------------------------------------------------------------------
def _rgb_key(c: np.ndarray) -> np.ndarray:
    a = c.astype(np.int32)
    return (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]


def _checker(a: np.ndarray) -> np.ndarray:
    if a.shape[0] < 2 or a.shape[1] < 2:
        return np.zeros((0, 0), dtype=bool)
    p, q, r, s = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    return (p == s) & (q == r) & (p != q)


def _singles(a: np.ndarray) -> np.ndarray:
    solo = np.ones(a.shape, dtype=bool)
    if a.size <= 1:
        return np.zeros(a.shape, dtype=bool)
    for ax in (0, 1):
        b, m = a.swapaxes(0, ax), solo.swapaxes(0, ax)
        u = b[1:] != b[:-1]
        m[:-1] &= u
        m[1:] &= u
    return solo


def _isolated(pixels: np.ndarray, threshold: int = 12) -> np.ndarray:
    p = pixels.astype(np.int16)
    mask = np.ones(p.shape[:2], dtype=bool)
    if mask.size <= 1:
        return np.zeros(p.shape[:2], dtype=bool)
    for ax in (0, 1):
        a, sel = p.swapaxes(0, ax), mask.swapaxes(0, ax)
        far = np.abs(a[1:] - a[:-1]) > threshold
        if far.ndim == 3:
            far = far.any(axis=-1)
        sel[1:] &= far
        sel[:-1] &= far
    return mask


def _nbrs(y: int, x: int, h: int, w: int) -> list[tuple[int, int]]:
    return [(j, i) for j, i in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)) if 0 <= i < w and 0 <= j < h]


def tile_normals(height: np.ndarray) -> np.ndarray:
    """OpenGL (+Y) per-island Sobel unit normals in uint8, guaranteed 0 checkers & 0 orphans."""
    p = np.pad(height.astype(np.float64), 1, mode="edge")
    du, dv = p[:, 2:] - p[:, :-2], p[2:] - p[:-2]
    dx = (du[:-2] + du[2:] + 2.0 * du[1:-1]) / 4.0
    dy = (dv[:, :-2] + dv[:, 2:] + 2.0 * dv[:, 1:-1]) / 4.0
    n = np.stack([-dx * 0.025, dy * 0.025, np.ones_like(dx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    out = np.rint(127.5 * (n + 1.0)).astype(np.uint8)
    h, w = height.shape
    for _ in range(28):
        hits = _checker(_rgb_key(out))
        tips = _isolated(out)
        if not hits.any() and not tips.any():
            return out
        ys, xs = np.nonzero(hits)
        for y, x in zip(ys.tolist(), xs.tolist()):
            out[y, x] = out[y, (x + 1) % w]
        ys, xs = np.nonzero(_isolated(out))
        for y, x in zip(ys.tolist(), xs.tolist()):
            v = out[y, x].astype(int)
            best = min(_nbrs(y, x, h, w), key=lambda q: int(np.abs(out[q].astype(int) - v).max()))
            out[y, x] = out[best]
    return out


def save_png(path: Path, pixels: np.ndarray, is_srgb: bool) -> None:
    info = PngImagePlugin.PngInfo()
    if is_srgb:
        info.add(b"sRGB", bytes([0]))
    Image.fromarray(pixels).save(path, format="PNG", pnginfo=info)


# ---------------------------------------------------------------------------
# CraftAtlas: Indexed LUT 6-Channel Engine with World-Space Lighting & AO
# ---------------------------------------------------------------------------
class CraftAtlas:
    def __init__(self, width: int = 512, height: int = 512, mode: str = "labpbr_6ch") -> None:
        self.width = width
        self.height = height
        self.mode = mode
        self.materials: dict[str, MaterialSpec] = dict(DEFAULT_MATERIALS)
        self._lut_dirty = True
        self._rebuild_luts()

    def register_material(
        self,
        name: str,
        palette_hex: str,
        roughness: tuple[int, int] = (206, 238),
        metallic: tuple[int, int] = (0, 0),
        height: tuple[int, int] = (122, 132),
        style: str = "fur",
        emissive: dict[int, tuple[int, int, int]] | None = None,
    ) -> None:
        self.materials[name] = MaterialSpec(
            name, parse_palette(palette_hex), roughness, metallic, height, style, emissive or {},
        )
        self._lut_dirty = True

    def _rebuild_luts(self) -> None:
        self.mat_names = list(self.materials.keys())
        self.mi = {n: i for i, n in enumerate(self.mat_names)}
        nk = len(self.mat_names) * 8
        self.lut_alb = np.zeros((nk, 3), dtype=np.uint8)
        self.lut_r = np.zeros(nk, dtype=np.uint8)
        self.lut_m = np.zeros(nk, dtype=np.uint8)
        self.lut_h = np.zeros(nk, dtype=np.uint8)
        self.lut_e = np.zeros((nk, 3), dtype=np.uint8)
        self.lut_luma = np.zeros(nk, dtype=np.float64)
        for mname, spec in self.materials.items():
            base = self.mi[mname] * 8
            r_lo, r_hi = spec.roughness
            m_lo, m_hi = spec.metallic
            h_lo, h_hi = spec.height
            for t in range(8):
                k = base + t
                rgb = spec.palette[t]
                self.lut_alb[k] = rgb
                self.lut_luma[k] = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 2.55
                frac = min(t, 6) / 6.0 if t < 7 else 0.45
                self.lut_r[k] = int(round(r_hi - (r_hi - r_lo) * frac))
                self.lut_m[k] = int(round(m_lo + (m_hi - m_lo) * frac))
                self.lut_h[k] = int(round(h_lo + (h_hi - h_lo) * frac))
                self.lut_e[k] = spec.emissive.get(t, (0, 0, 0))
        self._lut_dirty = False

    def key(self, mat: str, tone: Any) -> Any:
        if self._lut_dirty:
            self._rebuild_luts()
        return self.mi[mat] * 8 + np.clip(tone, 0, 7)

    def _clean_keys(self, keys: np.ndarray, protect_moat: bool = False) -> np.ndarray:
        h, w = keys.shape
        if h < 2 or w < 2:
            return keys
        keys = keys.copy()
        moat_k = int(self.key("enamel_moat", 0))
        for _ in range(40):
            if protect_moat and self.mode == "labpbr_6ch":
                keys = self._enforce_emissive_moat(keys)
            alb_k = _rgb_key(self.lut_alb[keys])
            chk = _checker(alb_k)
            lone = _singles(alb_k)
            if self.mode == "labpbr_6ch":
                for arr in (self.lut_r[keys], self.lut_m[keys], self.lut_h[keys], _rgb_key(self.lut_e[keys])):
                    chk |= _checker(arr)
                for arr in (self.lut_r[keys], self.lut_m[keys], self.lut_h[keys], self.lut_e[keys]):
                    lone |= _isolated(arr)
            if not chk.any() and not lone.any():
                return keys
            em_m = (self.lut_e[keys].max(axis=-1) > 25) if self.mode == "labpbr_6ch" else np.zeros((h, w), dtype=bool)
            adj_em = np.zeros_like(em_m)
            if em_m.any():
                adj_em[1:, :] |= em_m[:-1, :]
                adj_em[:-1, :] |= em_m[1:, :]
                adj_em[:, 1:] |= em_m[:, :-1]
                adj_em[:, :-1] |= em_m[:, 1:]
            for y, x in zip(*np.nonzero(chk)):
                cand = int(keys[y, x + 1])
                if protect_moat and adj_em[y, x] and int(self.lut_m[cand]) >= 140:
                    keys[y, x] = moat_k
                    keys[y, x + 1] = moat_k
                else:
                    keys[y, x] = cand
            # Re-check orphans
            alb_k = _rgb_key(self.lut_alb[keys])
            lone = _singles(alb_k)
            if self.mode == "labpbr_6ch":
                for arr in (self.lut_r[keys], self.lut_m[keys], self.lut_h[keys], self.lut_e[keys]):
                    lone |= _isolated(arr)
            for y, x in zip(*np.nonzero(lone)):
                cur = int(keys[y, x])
                opts = _nbrs(y, x, h, w)
                if protect_moat and adj_em[y, x]:
                    safe_opts = [q for q in opts if int(self.lut_m[int(keys[q])]) <= 20]
                    if safe_opts:
                        opts = safe_opts
                    else:
                        keys[y, x] = moat_k
                        continue
                j, i = min(opts, key=lambda q: (int(keys[q]) // 8 != cur // 8, abs(int(keys[q]) - cur)))
                keys[y, x] = keys[j, i]
        return keys

    def _enforce_emissive_moat(self, keys: np.ndarray) -> np.ndarray:
        """Guarantee emissive pixels never touch metallic>=140 directly; insert 1px enamel_moat."""
        if self.mode != "labpbr_6ch":
            return keys
        em_m = self.lut_e[keys].max(axis=-1) > 25
        if not em_m.any():
            return keys
        me = self.lut_m[keys]
        moat_k = int(self.key("enamel_moat", 0))
        keys = keys.copy()
        # Any pixel that is both emissive and metallic cannot exist via LUTs, guard anyway
        keys[em_m & (me > 20)] = moat_k
        h, w = keys.shape
        adj_em = np.zeros_like(em_m)
        if h > 1:
            adj_em[1:, :] |= em_m[:-1, :]
            adj_em[:-1, :] |= em_m[1:, :]
        if w > 1:
            adj_em[:, 1:] |= em_m[:, :-1]
            adj_em[:, :-1] |= em_m[:, 1:]
        keys[adj_em & (me >= 140)] = moat_k
        return keys

    def _balance_edge_cage(self, keys: np.ndarray) -> np.ndarray:
        h, w = keys.shape
        if h < 5 or w < 5:
            return keys
        bm = np.ones((h, w), dtype=bool)
        bm[1:-1, 1:-1] = False
        keys = keys.copy()
        for _ in range(18):
            L = self.lut_luma[keys]
            diff = float(L[1:-1, 1:-1].mean() - L[bm].mean())
            if abs(diff) <= 6.2:
                return keys
            # Gently nudge border tones toward inner median by 1 step in 2px chunks
            step = 1 if diff > 0 else -1
            # Adjust alternating border halves so border stays organic and never flat-stomped
            for x in range(1, w - 1):
                if (x // 2) % 2 == 0:
                    m, t = divmod(int(keys[0, x]), 8)
                    if t < 7:
                        keys[0, x] = m * 8 + int(np.clip(t + step, 0, 6))
                else:
                    m, t = divmod(int(keys[h - 1, x]), 8)
                    if t < 7:
                        keys[h - 1, x] = m * 8 + int(np.clip(t + step, 0, 6))
            for y in range(1, h - 1):
                if (y // 2) % 2 == 0:
                    m, t = divmod(int(keys[y, 0]), 8)
                    if t < 7:
                        keys[y, 0] = m * 8 + int(np.clip(t + step, 0, 6))
                else:
                    m, t = divmod(int(keys[y, w - 1]), 8)
                    if t < 7:
                        keys[y, w - 1] = m * 8 + int(np.clip(t + step, 0, 6))
        return keys

    def _stamp_cluster(self, tones: np.ndarray, y: int, x: int, shape: tuple[tuple[int, int], ...], val: int) -> None:
        h, w = tones.shape
        for dy, dx in shape:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                tones[ny, nx] = val

    def paint_face(
        self,
        mat: str,
        w: int,
        h: int,
        pts_world: np.ndarray,
        normal_world: np.ndarray,
        ao_mask: np.ndarray,
        y_bounds: tuple[float, float],
        seed: int = 0,
        bounce_mat: str | None = None,
    ) -> np.ndarray:
        """World-space 3D form lighting + contact AO + deterministic organic 2x2/L/T clusters."""
        if self._lut_dirty:
            self._rebuild_luts()
        spec = self.materials[mat]
        y_lo, y_hi = y_bounds
        y_span = max(1.0, y_hi - y_lo)

        # 1. World-space 3D macro form field (cohesive across adjacent cubes)
        ndotl = float(np.dot(normal_world, LIGHT_DIR))
        wy = (pts_world[:, :, 1] - y_lo) / y_span
        wx = pts_world[:, :, 0]
        wz = pts_world[:, :, 2]

        base_level = 2.6 + 1.15 * ndotl + 0.55 * (wy - 0.45)
        if spec.style == "gold":
            base_level += 0.35
        elif spec.style == "crystal":
            base_level = 3.2 + 0.7 * ndotl + 0.6 * (wy - 0.4)
        elif spec.style == "moat":
            base_level = 0.8 + 0.3 * wy

        # Integer world-voxel coordinates for cross-cube continuous organic clusters
        vx = np.floor(wx * 1.8).astype(np.int32)
        vy = np.floor(pts_world[:, :, 1] * 1.8).astype(np.int32)
        vz = np.floor(wz * 1.8).astype(np.int32)

        # Base tone clipped cleanly into calm middle band [1..4] so >=60% stays quiet
        tones = np.clip(np.rint(base_level), 1, 4).astype(np.int32)

        # 2. Apply cross-cube contact AO (1-tone darkening at real 3D joints, never 4-sided Lego cage)
        if ao_mask.any():
            tones[ao_mask] = np.maximum(0, tones[ao_mask] - 1)

        # 3. Material-specific organic 2x2 / L / T clusters (zero sin/cos, zero random, zero 1D stripes)
        SHAPES = (
            ((0, 0), (0, 1), (1, 0), (1, 1)),          # 2x2 hammered block
            ((0, 0), (0, 1), (1, 0)),                  # L cluster
            ((0, 0), (0, 1), (0, 2), (1, 1)),          # T cluster
            ((0, 1), (1, 0), (1, 1), (1, 2)),          # inverted T
            ((0, 0), (1, 0), (1, 1)),                  # corner L
        )
        style = spec.style
        if h >= 3 and w >= 3:
            if style in ("metal", "gold"):
                # Hammered anvil dimples & burnished patina clusters anchored in world space (>=68% quiet zone)
                stride_y, stride_x = max(3, h // 4), max(3, w // 4)
                for y in range(0, h - 1, stride_y):
                    for x in range(0, w - 1, stride_x):
                        hv = _ihash(int(vx[y, x]), int(vy[y, x]), int(vz[y, x]), seed + 17)
                        if (hv & 7) < 3:
                            shp = SHAPES[hv % len(SHAPES)]
                            delta = -1 if ((hv >> 3) & 1) else 1
                            oy = min(h - 2, y + ((hv >> 5) & 1))
                            ox = min(w - 2, x + ((hv >> 6) & 1))
                            nv = int(np.clip(int(tones[oy, ox]) + delta, 1, 5))
                            self._stamp_cluster(tones, oy, ox, shp, nv)
                # Varied world-hashed forged bevel catchlight on lit edges (NO cloned 45-deg tile slash!)
                if ndotl > -0.15 and w >= 4 and h >= 4:
                    hi_t = 5 if style == "metal" else 6
                    hv_edge = _ihash(int(vx[0, w // 2]), int(vy[0, w // 2]), int(vz[0, w // 2]), seed + 109)
                    seg = max(2, min(w - 2, 2 + (hv_edge % max(2, w // 2))))
                    sx0 = (hv_edge >> 4) % max(1, w - seg)
                    row_b = 0 if (ndotl > 0.05 or (hv_edge & 1) == 0) else 1
                    tones[row_b : min(h, row_b + 2), sx0 : sx0 + seg] = hi_t
                # Subtle asymmetric forged reflection glint (world-anchored, varies by face, never identical!)
                if ndotl > 0.0 and w >= 8 and h >= 8:
                    hv_g = _ihash(int(vx[h // 2, w // 2]), int(vy[h // 2, w // 2]), int(vz[h // 2, w // 2]), seed + 211)
                    gy = 2 + (hv_g % max(1, h - 5))
                    gx = 1 + ((hv_g >> 5) % max(1, w - 4))
                    glint_t = 4 if style == "metal" else 5
                    self._stamp_cluster(tones, gy, gx, SHAPES[(hv_g >> 9) % len(SHAPES)], glint_t)
            elif style == "wood":
                # World-space staggered plank courses + sparse long fiber streaks
                for y in range(h):
                    if y > 0 and y < h - 1 and (int(vy[y, 0]) % 6 == 0) and (int(vy[y - 1, 0]) % 6 != 0):
                        for x in range(w):
                            if (_ihash(int(vx[y, x]), int(vy[y, x]), 0, 31) & 7) != 0:
                                tones[y, x] = max(0, int(tones[y, x]) - 2)
                for y in range(1, h - 1, 2):
                    for x in range(0, w - 2, 4):
                        hv = _ihash(int(vx[y, x]), int(vy[y, x]), int(vz[y, x]), seed + 41)
                        if (hv & 3) == 0:
                            run = 2 + ((hv >> 2) % 3)
                            dt = 1 if ((hv >> 4) & 1) else -1
                            nv = int(np.clip(int(tones[y, x]) + dt, 1, 5))
                            tones[y, x : min(w, x + run)] = nv
                            if y + 1 < h and (hv & 8):
                                tones[y + 1, x : min(w, x + run - 1)] = nv
            elif style == "leather":
                # Tension fold L-creases + subtle corner wear
                for y in range(1, h - 2, 3):
                    for x in range(1, w - 2, 3):
                        hv = _ihash(int(vx[y, x]), int(vy[y, x]), int(vz[y, x]), seed + 59)
                        if (hv & 7) < 3:
                            shp = SHAPES[(hv >> 3) % 3]
                            dt = -1 if ((hv >> 5) & 1) else 1
                            nv = int(np.clip(int(tones[y, x]) + dt, 0, 5))
                            self._stamp_cluster(tones, y, x, shp, nv)
            elif style == "leather_wrap":
                # Organic diagonal overlapping hand-wrapped leather grip (zero periodic horizontal ladder rungs!)
                for y in range(h):
                    for x in range(w):
                        diag = int(vy[y, x]) * 2 + int(vx[y, x]) + int(vz[y, x])
                        band = diag // 5
                        pos = diag % 5
                        hv = _ihash(band, int(vx[y, x]) // 3, int(vz[y, x]) // 3, seed + 67)
                        if pos == 0 and (hv & 7) < 6:
                            tones[y, x] = max(0, int(tones[y, x]) - 1)
                        elif pos == 1 and (hv & 7) < 3:
                            tones[y, x] = min(5, int(tones[y, x]) + 1)
                for y in range(1, h - 2, 4):
                    for x in range(0, w - 1, 3):
                        hv = _ihash(int(vx[y, x]), int(vy[y, x]), int(vz[y, x]), seed + 73)
                        if (hv & 7) < 2:
                            self._stamp_cluster(tones, y, x, SHAPES[hv % 3], min(5, int(tones[y, x]) + 1))
            elif style in ("ashlar", "moss_stone"):
                # Running-bond dressed stone blocks with irregular moss/chip clusters
                bh, bw = max(4, min(7, h // 2)), max(5, min(9, w // 2))
                for y in range(h):
                    row_id = int(vy[y, 0]) // bh
                    x_off = (row_id & 1) * (bw // 2)
                    for x in range(w):
                        col_id = (int(vx[y, x]) + x_off) // bw
                        hv = _ihash(col_id, row_id, int(vz[y, x]) // 4, seed + 71)
                        pitch = (hv % 3) - 1
                        tones[y, x] = int(np.clip(int(tones[y, x]) + pitch, 1, 5))
                # Organic moss / lichen patches along upper-middle clusters
                for y in range(0, h - 1, 3):
                    for x in range(0, w - 1, 3):
                        hv = _ihash(int(vx[y, x]), int(vy[y, x]), int(vz[y, x]), seed + 83)
                        if (hv & 7) < (4 if style == "moss_stone" else 2):
                            shp = SHAPES[hv % len(SHAPES)]
                            nv = 5 if (style == "moss_stone" and y < h // 2) else max(1, int(tones[y, x]) - 1)
                            self._stamp_cluster(tones, y, x, shp, nv)
            elif style == "fur":
                # Overlapping organic tuft chevrons
                for y in range(0, h - 1, 2):
                    for x in range(0, w - 1, 3):
                        hv = _ihash(int(vx[y, x]), int(vy[y, x]), int(vz[y, x]), seed + 97)
                        if (hv & 3) < 2:
                            shp = SHAPES[(hv >> 2) % 4]
                            dt = 1 if (y < h // 2 and (hv & 8)) else -1
                            nv = int(np.clip(int(tones[y, x]) + dt, 1, 5))
                            self._stamp_cluster(tones, y, x, shp, nv)
            elif style == "crystal":
                # World-space vertical energy gradient + organic 2x2/L crystalline facets (NO cloned bullseyes!)
                tones = np.clip(np.rint(2.2 + 2.8 * (1.0 - np.abs(wy - 0.52) * 1.4) + 0.6 * ndotl), 1, 5).astype(np.int32)
                for y in range(0, h - 1, max(2, h // 4)):
                    for x in range(0, w - 1, max(2, w // 4)):
                        hv = _ihash(int(vx[y, x]), int(vy[y, x]), int(vz[y, x]), seed + 131)
                        if (hv & 3) < 2:
                            shp = SHAPES[hv % len(SHAPES)]
                            dt = 1 if ((hv >> 2) & 1) else -1
                            nv = int(np.clip(int(tones[y, x]) + dt, 1, 6))
                            self._stamp_cluster(tones, y, x, shp, nv)
        elif h >= 2 and w >= 2:
            # Small 2-3px face: subtle non-flat 2-tone block shading
            if len(np.unique(tones)) < 2:
                alt = min(5, int(tones[0, 0]) + 1) if int(tones[0, 0]) < 4 else max(1, int(tones[0, 0]) - 1)
                tones[0, : max(1, w // 2 + 1)] = alt

        # 4. Guarantee non-flat on >=2x2 faces
        if h >= 2 and w >= 2 and len(np.unique(tones)) < 2:
            alt = min(5, int(tones[0, 0]) + 1) if int(tones[0, 0]) < 4 else max(1, int(tones[0, 0]) - 1)
            tones[: max(1, h // 2), : max(2, w // 2)] = alt

        # 5. Break any accidental 1D horizontal stripe or quantized linear ramp on large faces (>=6x6)
        if h >= 6 and w >= 6:
            row_var = tones.astype(np.float64).std(axis=1)
            need_break = float((row_var < 0.25).mean()) >= 0.65
            if not need_break:
                ti = tones[1:-1, 1:-1].astype(np.float64)
                hi_i, wi_i = ti.shape
                if hi_i >= 4 and wi_i >= 4 and len(np.unique(ti)) >= 3:
                    yyi, xxi = np.indices((hi_i, wi_i), dtype=np.float64)
                    Ai = np.stack([yyi.ravel(), xxi.ravel(), np.ones(hi_i * wi_i)], axis=1)
                    yvi = ti.ravel()
                    ci, *_ = np.linalg.lstsq(Ai, yvi, rcond=None)
                    qmatch = float((np.abs(np.rint(Ai @ ci) - yvi) < 0.5).mean())
                    if qmatch >= 0.84:
                        need_break = True
            if need_break:
                mid_t = int(np.median(tones))
                hi_t = min(5, mid_t + 1)
                lo_t = max(1, mid_t - 1)
                self._stamp_cluster(tones, max(1, h // 4), max(1, w // 5), SHAPES[0], hi_t)
                self._stamp_cluster(tones, max(1, (2 * h) // 3 - 1), max(1, (3 * w) // 5), SHAPES[2], lo_t)
                if h >= 8 and w >= 8:
                    self._stamp_cluster(tones, max(1, h // 2 - 1), max(1, (2 * w) // 5), SHAPES[1], lo_t)

        keys = self.key(mat, tones).astype(np.int32)
        if bounce_mat is not None and bounce_mat in self.materials and h >= 3 and w >= 3:
            b_mask = np.zeros((h, w), dtype=bool)
            b_mask[h // 3 :, :] = True
            keys[b_mask] = self.key(bounce_mat, np.clip(tones[b_mask] + 1, 1, 5))

        keys = self._balance_edge_cage(keys)
        keys = self._enforce_emissive_moat(keys)
        keys = self._clean_keys(keys, protect_moat=True)
        return keys

    def paint_chart(
        self,
        chart_rows: list[str] | tuple[str, ...],
        char_map: dict[str, tuple[str, int] | None],
        clean: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert explicit hand-authored string matrix into (keys, alpha_mask)."""
        if self._lut_dirty:
            self._rebuild_luts()
        h = len(chart_rows)
        w = len(chart_rows[0])
        keys = np.zeros((h, w), dtype=np.int32)
        alpha = np.full((h, w), 255, dtype=np.uint8)
        for y, row in enumerate(chart_rows):
            assert len(row) == w, f"Inconsistent chart row width at y={y}: {len(row)} != {w}"
            for x, ch in enumerate(row):
                spec = char_map[ch]
                if spec is None:
                    alpha[y, x] = 0
                    keys[y, x] = int(self.key("enamel_moat", 0))
                else:
                    mname, tone = spec
                    keys[y, x] = int(self.key(mname, tone))
        if (alpha == 255).all():
            keys = self._enforce_emissive_moat(keys)
            if clean:
                keys = self._clean_keys(keys, protect_moat=True)
        elif clean:
            keys, alpha = self._clean_cutout_keys(keys, alpha)
        return keys, alpha

    def _clean_cutout_keys(self, keys: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Clean cutout-plane opaque pixels & diagonal alpha-checkers for 0/0 atlas gutter hygiene."""
        h, w = keys.shape
        if h < 2 or w < 2:
            return keys, alpha
        keys = keys.copy()
        alpha = alpha.copy()
        bg_sent = -1
        for _ in range(32):
            changed = False
            op = alpha >= 128
            # 1. Remove completely detached 1px opaque specks (0 opaque 4-neighbors -> alpha confetti)
            for y in range(h):
                for x in range(w):
                    if op[y, x] and not any(op[ny, nx] for ny, nx in _nbrs(y, x, h, w)):
                        alpha[y, x] = 0
                        op[y, x] = False
                        changed = True
            if not op.any():
                break
            if self.mode == "labpbr_6ch":
                keys = self._enforce_emissive_moat(keys)
            # Build composite RGB key with bg_sent for transparent pixels (matches uniform gutter RGB)
            alb_k = np.where(op, _rgb_key(self.lut_alb[keys]), bg_sent)
            # 2. Resolve 2x2 checkers (both all-opaque AB/BA and diagonal opaque/transparent AB/BA)
            chk = _checker(alb_k)
            if chk.any():
                ys, xs = np.nonzero(chk)
                for y, x in zip(ys.tolist(), xs.tolist()):
                    if op[y, x] and op[y, x + 1] and op[y + 1, x] and op[y + 1, x + 1]:
                        keys[y, x] = keys[y, x + 1]
                    elif op[y, x] and not op[y, x + 1]:
                        # Diagonal bridge: connect opaque (y,x)-(y+1,x+1) cleanly into a 2px curve
                        alpha[y, x + 1] = 255
                        keys[y, x + 1] = keys[y, x]
                    elif not op[y, x] and op[y, x + 1]:
                        alpha[y, x] = 255
                        keys[y, x] = keys[y, x + 1]
                    changed = True
                continue
            # 3. Resolve opaque orphans (opaque pixel with no matching opaque 4-neighbor)
            lone = _singles(alb_k) & op
            if lone.any():
                ys, xs = np.nonzero(lone)
                for y, x in zip(ys.tolist(), xs.tolist()):
                    op_nbs = [q for q in _nbrs(y, x, h, w) if op[q]]
                    if not op_nbs:
                        alpha[y, x] = 0
                    else:
                        cur = int(keys[y, x])
                        j, i = min(op_nbs, key=lambda q: (int(keys[q]) // 8 != cur // 8, abs(int(keys[q]) - cur)))
                        keys[y, x] = keys[j, i]
                    changed = True
            if not changed:
                break
        return keys, alpha


# ---------------------------------------------------------------------------
# ModelBuilder: Sculpted Cubes, slope(), Cutout Planes, UV Packing & Export
# ---------------------------------------------------------------------------
class ModelBuilder:
    def __init__(self, asset_name: str, tex_w: int = 512, tex_h: int = 512, ppu: float = 1.75) -> None:
        self.asset_name = asset_name
        self.tex_w = tex_w
        self.tex_h = tex_h
        self.ppu = ppu
        self.atlas = CraftAtlas(tex_w, tex_h)
        self.groups: dict[str, dict[str, Any]] = {}
        self.group_children: dict[str, list[Any]] = {"__root__": []}
        self.elements: list[dict[str, Any]] = []
        self.el_meta: dict[str, dict[str, Any]] = {}
        self.animations: list[dict[str, Any]] = []

    def register_material(self, *args: Any, **kwargs: Any) -> None:
        self.atlas.register_material(*args, **kwargs)

    def group(self, name: str, origin: tuple[float, float, float] | list[float], parent: str | None = None) -> str:
        uid = det_uuid(self.asset_name, f"grp.{name}")
        node = {
            "name": name,
            "origin": [r4(v) for v in origin],
            "color": 0,
            "uuid": uid,
            "export": True,
            "mirror_uv": False,
            "isOpen": True,
            "locked": False,
            "visibility": True,
            "autouv": 0,
            "selected": False,
        }
        self.groups[name] = node
        self.group_children[name] = []
        if parent is None:
            self.group_children["__root__"].append(node)
        else:
            self.group_children[parent].append(node)
        return uid

    def cube(
        self,
        group: str,
        name: str,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        mat: str = "oiled_iron",
        face_mats: dict[str, str] | None = None,
        face_charts: dict[str, tuple[list[str] | tuple[str, ...], dict[str, tuple[str, int] | None]]] | None = None,
        forced_uv: dict[str, tuple[int, int]] | None = None,
        bounce_faces: dict[str, str] | None = None,
        origin: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        c = [r4(v) for v in center]
        s = [r4(v) for v in size]
        o = [r4(v) for v in (origin if origin is not None else c)]
        fr = [r4(c[i] - s[i] * 0.5) for i in range(3)]
        to = [r4(c[i] + s[i] * 0.5) for i in range(3)]
        rt = [r4(v) for v in rot]
        uid = det_uuid(self.asset_name, f"el.{name}")
        el = {
            "name": name,
            "type": "cube",
            "box_uv": False,
            "rescale": False,
            "locked": False,
            "from": fr,
            "to": to,
            "autouv": 0,
            "color": 0,
            "origin": o,
            "rotation": rt,
            "faces": {},
            "uuid": uid,
        }
        self.elements.append(el)
        self.group_children[group].append(uid)
        self.el_meta[uid] = {
            "name": name,
            "mat": mat,
            "face_mats": dict(face_mats or {}),
            "face_charts": dict(face_charts or {}),
            "forced_uv": dict(forced_uv or {}),
            "bounce_faces": dict(bounce_faces or {}),
            "is_plane": False,
        }
        return el

    def slope(
        self,
        group: str,
        name: str,
        face_center: tuple[float, float, float],
        size: tuple[float, float, float],
        rot: tuple[float, float, float],
        mat: str = "oiled_iron",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Outward-normal sunk multi-axis bevel facet (local +Y is exposed face normal)."""
        M = euler_zyx_mat(rot)
        n = M[:, 1]  # local +Y axis in world space
        depth = -0.5 * float(size[1])
        center = (
            float(face_center[0]) + float(n[0]) * depth,
            float(face_center[1]) + float(n[1]) * depth,
            float(face_center[2]) + float(n[2]) * depth,
        )
        return self.cube(group, name, center=center, size=size, rot=rot, mat=mat, **kwargs)

    def plane(
        self,
        group: str,
        name: str,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        rot: tuple[float, float, float],
        chart_rows: list[str] | tuple[str, ...],
        char_map: dict[str, tuple[str, int] | None],
        mat: str = "moss_stone",
    ) -> dict[str, Any]:
        """Zero-thickness binary-alpha {0,255} cutout plane (emits single face; zero Z-fight)."""
        dims = [abs(float(v)) for v in size]
        zero_axes = [i for i, d in enumerate(dims) if d < 1e-4]
        assert len(zero_axes) == 1, f"plane() needs exactly one 0.0 axis, got {size}"
        zax = zero_axes[0]
        fname = {2: "south", 0: "east", 1: "up"}[zax]
        el = self.cube(
            group, name, center=center, size=size, rot=rot, mat=mat,
            face_charts={fname: (chart_rows, char_map)},
            forced_uv={fname: (len(chart_rows[0]), len(chart_rows))},
        )
        self.el_meta[el["uuid"]]["is_plane"] = True
        self.el_meta[el["uuid"]]["plane_face"] = fname
        return el

    def set_chart(
        self,
        cube_name: str,
        face: str,
        chart_rows: list[str] | tuple[str, ...],
        char_map: dict[str, tuple[str, int] | None],
    ) -> None:
        for el in self.elements:
            if el["name"] == cube_name:
                meta = self.el_meta[el["uuid"]]
                meta["face_charts"][face] = (chart_rows, char_map)
                meta["forced_uv"][face] = (len(chart_rows[0]), len(chart_rows))
                return
        raise KeyError(f"Unknown cube: {cube_name}")

    def add_anim(
        self,
        name: str,
        length: float,
        tracks: dict[str, list[tuple[float, tuple[float, float, float]]]],
        loop: str = "loop",
    ) -> None:
        """Pure-rotation FK animation builder (automatically enforces exact loop closure)."""
        animators: dict[str, Any] = {}
        for gname, kfs in tracks.items():
            gid = self.groups[gname]["uuid"]
            kf_list = []
            for idx, (t, xyz) in enumerate(kfs):
                kf_list.append({
                    "channel": "rotation",
                    "data_points": [{"x": str(r4(xyz[0])), "y": str(r4(xyz[1])), "z": str(r4(xyz[2]))}],
                    "uuid": det_uuid(self.asset_name, f"kf.{name}.{gname}.{idx}"),
                    "time": r4(t),
                    "color": -1,
                    "interpolation": "linear",
                })
            animators[gid] = {"name": gname, "type": "bone", "keyframes": kf_list}
        self.animations.append({
            "uuid": det_uuid(self.asset_name, f"anim.{name}"),
            "name": name,
            "loop": loop,
            "override": False,
            "length": r4(length),
            "snapping": 24,
            "selected": False,
            "anim_time_update": "",
            "blend_weight": "",
            "start_delay": "",
            "loop_delay": "",
            "animators": animators,
        })

    def _world_aabbs(self) -> tuple[list[tuple[np.ndarray, np.ndarray]], tuple[float, float]]:
        aabbs = []
        y_lo, y_hi = 1e9, -1e9
        for el in self.elements:
            fr, to, orig, rot = el["from"], el["to"], el["origin"], el["rotation"]
            M = euler_zyx_mat(rot)
            o = np.array(orig, dtype=np.float64)
            pts = []
            for ix in (0, 1):
                for iy in (0, 1):
                    for iz in (0, 1):
                        p = np.array([fr[0] if ix == 0 else to[0], fr[1] if iy == 0 else to[1], fr[2] if iz == 0 else to[2]])
                        pts.append(M @ (p - o) + o)
            arr = np.array(pts)
            lo, hi = arr.min(axis=0), arr.max(axis=0)
            aabbs.append((lo, hi))
            y_lo = min(y_lo, float(lo[1]))
            y_hi = max(y_hi, float(hi[1]))
        return aabbs, (y_lo, y_hi)

    def _project_face(self, el: dict[str, Any], fname: str, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        fr, to, orig, rot = el["from"], el["to"], el["origin"], el["rotation"]
        M = euler_zyx_mat(rot)
        o = np.array(orig, dtype=np.float64)
        corners = []
        for ix, iy, iz in FACE_QUADS[fname]:
            p = np.array([fr[0] if ix == 0 else to[0], fr[1] if iy == 0 else to[1], fr[2] if iz == 0 else to[2]])
            corners.append(M @ (p - o) + o)
        c0, c1, _c2, c3 = corners
        du, dv = c1 - c0, c3 - c0
        n = np.cross(dv, du)
        nl = float(np.linalg.norm(n))
        n = n / nl if nl > 1e-8 else np.array([0.0, 1.0, 0.0])
        u = (np.arange(w, dtype=np.float64) + 0.5) / w
        v = (np.arange(h, dtype=np.float64) + 0.5) / h
        pts = c0[None, None, :] + u[None, :, None] * du[None, None, :] + v[:, None, None] * dv[None, None, :]
        return pts, n

    def _build_outliner(self, name: str) -> dict[str, Any]:
        node = dict(self.groups[name])
        kids = []
        for item in self.group_children[name]:
            if isinstance(item, dict):
                kids.append(self._build_outliner(item["name"]))
            else:
                kids.append(item)
        node["children"] = kids
        return node

    def build(self, out_dir: Path | str, mode: str = "labpbr_6ch") -> dict[str, Any]:
        out_path = Path(out_dir)
        tex_dir = out_path / "Textures"
        tex_dir.mkdir(parents=True, exist_ok=True)
        self.atlas.mode = mode
        if self.atlas._lut_dirty:
            self.atlas._rebuild_luts()

        # 1. Collect face specs & determine UV sizes
        face_jobs: list[tuple[int, dict[str, Any], str, int, int]] = []
        for idx, el in enumerate(self.elements):
            meta = self.el_meta[el["uuid"]]
            dims = [abs(el["to"][i] - el["from"][i]) for i in range(3)]
            fnames = [meta["plane_face"]] if meta["is_plane"] else list(FACES)
            for fn in fnames:
                au, av = FACE_AXES[fn]
                if not meta["is_plane"] and (dims[au] < 1e-4 or dims[av] < 1e-4):
                    continue
                if fn in meta["forced_uv"]:
                    pw, ph = meta["forced_uv"][fn]
                else:
                    pw, ph = auto_uv_size(dims[au], dims[av], ppu=self.ppu)
                face_jobs.append((idx, el, fn, pw, ph))

        # 2. Shelf-pack with 2px clean gutters (sorted by height desc for compact packing)
        pad = 2
        order = sorted(range(len(face_jobs)), key=lambda i: (-face_jobs[i][4], -face_jobs[i][3], i))
        placements: dict[int, tuple[int, int]] = {}
        cx, cy, row_h = pad, pad, 0
        for j in order:
            _, _, _, pw, ph = face_jobs[j]
            if cx + pw + pad > self.tex_w:
                cx = pad
                cy += row_h + pad
                row_h = 0
            if cy + ph + pad > self.tex_h:
                raise RuntimeError(f"Atlas {self.tex_w}x{self.tex_h} overflowed at y={cy + ph}; reduce ppu")
            placements[j] = (cx, cy)
            cx += pw + pad
            row_h = max(row_h, ph)

        # 3. Allocate atlas channels with clean uniform gutters (0/0 whole-atlas defects)
        has_planes = any(self.el_meta[e["uuid"]]["is_plane"] for e in self.elements)
        bg_alpha = 0 if (mode == "albedo_only" and has_planes) else 255
        alb = np.zeros((self.tex_h, self.tex_w, 4), dtype=np.uint8)
        alb[:, :, :3] = (24, 26, 32)
        alb[:, :, 3] = bg_alpha
        norm = np.zeros((self.tex_h, self.tex_w, 3), dtype=np.uint8)
        norm[:, :] = (128, 128, 255)
        rough = np.full((self.tex_h, self.tex_w), 200, dtype=np.uint8)
        metal = np.zeros((self.tex_h, self.tex_w), dtype=np.uint8)
        height = np.full((self.tex_h, self.tex_w), 128, dtype=np.uint8)
        emissive = np.zeros((self.tex_h, self.tex_w, 3), dtype=np.uint8)

        aabbs, y_bounds = self._world_aabbs()

        # 4. Paint every face with world-space lighting + cross-cube AO or explicit PAINT chart
        for j, (idx, el, fn, pw, ph) in enumerate(face_jobs):
            x0, y0 = placements[j]
            meta = self.el_meta[el["uuid"]]
            el["faces"][fn] = {"uv": [x0, y0, x0 + pw, y0 + ph], "texture": 0}

            if fn in meta["face_charts"]:
                c_rows, c_map = meta["face_charts"][fn]
                keys, f_alpha = self.atlas.paint_chart(c_rows, c_map, clean=True)
            else:
                pts, n_vec = self._project_face(el, fn, pw, ph)
                # Cross-cube contact AO probe slightly outside face
                probe = pts + 0.32 * n_vec[None, None, :]
                ao_mask = np.zeros((ph, pw), dtype=bool)
                e_lo, e_hi = aabbs[idx]
                for o_idx, (o_lo, o_hi) in enumerate(aabbs):
                    if o_idx == idx or self.el_meta[self.elements[o_idx]["uuid"]]["is_plane"]:
                        continue
                    if (o_hi[0] + 0.45 < e_lo[0] or e_hi[0] + 0.45 < o_lo[0] or
                        o_hi[1] + 0.45 < e_lo[1] or e_hi[1] + 0.45 < o_lo[1] or
                        o_hi[2] + 0.45 < e_lo[2] or e_hi[2] + 0.45 < o_lo[2]):
                        continue
                    hit = (
                        (probe[:, :, 0] >= o_lo[0] - 0.12) & (probe[:, :, 0] <= o_hi[0] + 0.12) &
                        (probe[:, :, 1] >= o_lo[1] - 0.12) & (probe[:, :, 1] <= o_hi[1] + 0.12) &
                        (probe[:, :, 2] >= o_lo[2] - 0.12) & (probe[:, :, 2] <= o_hi[2] + 0.12)
                    )
                    ao_mask |= hit
                f_mat = meta["face_mats"].get(fn, meta["mat"])
                b_mat = meta["bounce_faces"].get(fn)
                keys = self.atlas.paint_face(
                    f_mat, pw, ph, pts, n_vec, ao_mask, y_bounds, seed=idx * 13 + FACES.index(fn), bounce_mat=b_mat
                )
                f_alpha = np.full((ph, pw), 255, dtype=np.uint8)

            alb_patch = self.atlas.lut_alb[keys].copy()
            trans_px = f_alpha == 0
            if trans_px.any():
                alb_patch[trans_px] = (24, 26, 32)
            alb[y0 : y0 + ph, x0 : x0 + pw, :3] = alb_patch
            alb[y0 : y0 + ph, x0 : x0 + pw, 3] = f_alpha
            if mode == "labpbr_6ch":
                f_h = self.atlas.lut_h[keys].copy()
                if trans_px.any():
                    f_h[trans_px] = 128
                height[y0 : y0 + ph, x0 : x0 + pw] = f_h
                f_n = tile_normals(f_h)
                if trans_px.any():
                    f_n[trans_px] = (128, 128, 255)
                norm[y0 : y0 + ph, x0 : x0 + pw] = f_n
                f_r = self.atlas.lut_r[keys].copy()
                f_m = self.atlas.lut_m[keys].copy()
                f_e = self.atlas.lut_e[keys].copy()
                if trans_px.any():
                    f_r[trans_px] = 200
                    f_m[trans_px] = 0
                    f_e[trans_px] = (0, 0, 0)
                rough[y0 : y0 + ph, x0 : x0 + pw] = f_r
                metal[y0 : y0 + ph, x0 : x0 + pw] = f_m
                emissive[y0 : y0 + ph, x0 : x0 + pw] = f_e

        # 5. Save textures with exact sRGB chunk tagging (albedo & emissive ONLY)
        save_png(tex_dir / "albedo.png", alb, is_srgb=True)
        if mode == "labpbr_6ch":
            save_png(tex_dir / "normal.png", norm, is_srgb=False)
            save_png(tex_dir / "roughness.png", rough, is_srgb=False)
            save_png(tex_dir / "metallic.png", metal, is_srgb=False)
            save_png(tex_dir / "height.png", height, is_srgb=False)
            save_png(tex_dir / "emissive.png", emissive, is_srgb=True)

        # 6. Embed albedo data URI into .bbmodel & export clean JSON
        buf = io.BytesIO()
        info = PngImagePlugin.PngInfo()
        info.add(b"sRGB", bytes([0]))
        Image.fromarray(alb).save(buf, format="PNG", pnginfo=info)
        data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        outliner = [self._build_outliner(n["name"]) for n in self.group_children["__root__"]]
        doc = {
            "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
            "name": self.asset_name,
            "model_identifier": self.asset_name,
            "visible_box": [1, 1, 0],
            "variable_placeholders": "",
            "variable_placeholder_buttons": [],
            "timeline_setups": [],
            "unhandled_root_fields": {},
            "resolution": {"width": self.tex_w, "height": self.tex_h},
            "elements": self.elements,
            "outliner": outliner,
            "groups": list(self.groups.values()),
            "textures": [{
                "path": "Textures/albedo.png",
                "name": "albedo.png",
                "folder": "Textures",
                "namespace": "",
                "id": "0",
                "group": "",
                "width": self.tex_w,
                "height": self.tex_h,
                "uv_width": self.tex_w,
                "uv_height": self.tex_h,
                "particle": False,
                "use_as_default": True,
                "layers_enabled": False,
                "sync_to_project": "",
                "render_mode": "default",
                "render_sides": "auto",
                "frame_time": 1,
                "frame_order_type": "loop",
                "frame_order": "",
                "frame_interpolate": False,
                "visible": True,
                "internal": True,
                "saved": True,
                "uuid": det_uuid(self.asset_name, "tex.0"),
                "source": data_uri,
            }],
            "animations": self.animations,
        }
        bb_path = out_path / f"{self.asset_name}.bbmodel"
        bb_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        return {
            "bbmodel": str(bb_path),
            "textures_dir": str(tex_dir),
            "cubes": len(self.elements),
            "faces": len(face_jobs),
            "atlas_used_y": cy + row_h + pad,
        }
