#!/usr/bin/env python3
"""mc3d_craft v3.6 — Apache-2.0 artist-first Blockbench engine.

Model-space bases, explicit pigment and relief, protected focal layers, and
per-build cleaner diagnostics. Requires NumPy and Pillow, no bpy dependency.
"""
# Copyright 2026 Wildsbound MC3D Contributors — Licensed under the Apache License, Version 2.0.

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, PngImagePlugin

__version__ = "3.6.0"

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
MIRROR_X_FACE_MAP = {
    "south": "south",
    "north": "north",
    "up": "up",
    "down": "down",
    "east": "west",
    "west": "east",
}
LIGHT_DIR = np.array([-0.34, 0.84, 0.42], dtype=np.float64)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)

SOFT_INK: dict[str, tuple[int, int]] = {"+": (1, 2), "-": (-1, -2)}
SUBTLE_INK: dict[str, tuple[int, int]] = {"+": (1, 1), "-": (-1, -1)}


def r4(v: float) -> float:
    x = round(float(v), 4)
    return 0.0 if x == -0.0 else x


def det_uuid(ns: str, key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mc3d.craft.{ns}.{key}"))


def det_seed(*parts: Any) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=4).digest(), "little")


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


def decompose_zyx(R: np.ndarray) -> tuple[float, float, float]:
    sy = max(-1.0, min(1.0, float(-R[2, 0])))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-6:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        rz = 0.0
    return (r4(math.degrees(rx)), r4(math.degrees(ry)), r4(math.degrees(rz)))


@dataclass(frozen=True)
class MaterialSpec:
    name: str
    palette: np.ndarray          # (8, 3) uint8
    roughness: tuple[int, int]   # (smooth_ridge_r, rough_recess_r)
    metallic: tuple[int, int]    # (recess_m, ridge_m)
    height: tuple[int, int]      # (lo_h, hi_h) inside [119, 135]
    style: str                   # quiet|metal|gold|wood|leather|leather_wrap|ashlar|moss_stone|fur|cloth|obsidian|eye|crystal|moat
    emissive: dict[int, tuple[int, int, int]] = field(default_factory=dict)


@dataclass
class FaceTile:
    """Decoupled 6-channel per-face buffer and final cleaner deltas."""
    keys: np.ndarray        # (h, w) int32 (mat_idx * 8 + tone)
    alpha: np.ndarray       # (h, w) uint8 {0, 255}
    height: np.ndarray      # (h, w) uint8 [119..135], decoupled from albedo tone
    roughness: np.ndarray   # (h, w) uint8, derived from material + physical relief + overrides
    metallic: np.ndarray    # (h, w) uint8, derived from material + physical relief + overrides
    emissive: np.ndarray    # (h, w, 3) uint8
    changed_key_count: int = 0
    changed_focal_mask_count: int = 0
    changed_xy: list[tuple[int, int]] = field(default_factory=list)
    artist_pigment: bool = False


DEFAULT_MATERIALS: dict[str, MaterialSpec] = {
    "oiled_iron": MaterialSpec(
        "oiled_iron", parse_palette("121319 1e212b 2a2f3c 383e4f 484f62 596277 6d788c 242732"),
        (95, 145), (166, 212), (120, 135), "metal",
    ),
    "forged_steel": MaterialSpec(
        "forged_steel", parse_palette("202536 30394b 48556c 66768c 8d9db0 b8c6d0 e3e7df 3d4657"),
        (48, 86), (204, 242), (120, 135), "metal",
    ),
    "tarnished_gold": MaterialSpec(
        "tarnished_gold", parse_palette("2b1f14 402e1c 594025 75542f 946d3b b5894b d4aa63 4a301e"),
        (70, 108), (186, 234), (120, 135), "gold",
    ),
    "oak_wood": MaterialSpec(
        "oak_wood", parse_palette("462b1c 5d3924 754a2e 8b5b38 a16e43 b58150 c59460 4a3022"),
        (206, 236), (0, 0), (119, 134), "wood",
    ),
    "tanned_leather": MaterialSpec(
        "tanned_leather", parse_palette("382b2b 4c352a 62452e 795637 906942 ad8253 c39a6a 3a201f"),
        (158, 186), (0, 0), (120, 134), "leather",
    ),
    "leather_wrap": MaterialSpec(
        "leather_wrap", parse_palette("261a1d 362223 492c2a 5f3a33 764b3e 8e5f4b a6765d 3a201f"),
        (165, 192), (0, 0), (120, 134), "leather_wrap",
    ),
    "dungeon_ashlar": MaterialSpec(
        "dungeon_ashlar", parse_palette("2c313d 39404f 485060 586171 697281 7b838e 90959b 5f5b60"),
        (208, 238), (0, 0), (119, 135), "ashlar",
    ),
    "moss_stone": MaterialSpec(
        "moss_stone", parse_palette("29342b 354535 44573d 556945 687c4f 7d8e5b 93a169 485060"),
        (210, 240), (0, 0), (119, 135), "moss_stone",
    ),
    "fur_warm": MaterialSpec(
        "fur_warm", parse_palette("542428 7c3128 a94426 ce5f26 e58333 f3ac50 fbd080 5e3a32"),
        (215, 236), (0, 0), (124, 131), "fur",
    ),
    "wool_cloth": MaterialSpec(
        "wool_cloth", parse_palette("34423f 48544e 596960 66776f 71847a 83958b 9aa699 48544e"),
        (204, 226), (0, 0), (124, 131), "cloth",
    ),
    "volcanic_obsidian": MaterialSpec(
        "volcanic_obsidian", parse_palette("181a28 22263a 2e3450 3d466a 4f5c88 6676a8 8496c9 2d2240"),
        (92, 138), (0, 0), (123, 132), "obsidian",
    ),
    "glossy_eye": MaterialSpec(
        "glossy_eye", parse_palette("1e2230 2c2636 5c3826 8c5228 c8843e f0c878 fff4d4 2c2636"),
        (28, 46), (0, 0), (128, 130), "eye",
    ),
    "soul_crystal": MaterialSpec(
        "soul_crystal", parse_palette("0b1020 0e2f6e 1258b8 1b8ae8 3bb2ff 7ad4ff dff8ff 0e2f6e"),
        (42, 74), (0, 0), (124, 134), "crystal",
        emissive={
            1: (10, 44, 118), 2: (18, 88, 202), 3: (28, 140, 244),
            4: (58, 182, 255), 5: (122, 218, 255), 6: (218, 248, 255),
        },
    ),
    "ember_crystal": MaterialSpec(
        "ember_crystal", parse_palette("160b12 4e1512 8e2814 cc4c16 ed7c20 fbb43c ffe88e 4e1512"),
        (42, 74), (0, 0), (124, 134), "crystal",
        emissive={
            1: (64, 16, 10), 2: (118, 34, 14), 3: (184, 68, 18),
            4: (232, 120, 26), 5: (250, 180, 56), 6: (255, 234, 142),
        },
    ),
    "enamel_moat": MaterialSpec(
        "enamel_moat", parse_palette("0b0f1a 101524 151c30 1c253d 242f4c 2e3b5c 39486e 0b0f1a"),
        (170, 192), (0, 0), (119, 123), "moat",
    ),
    "snow_fur": MaterialSpec(
        "snow_fur", parse_palette("596580 7686a2 96a7bf b8c9da d5e2ed e8eff4 f7f6ed"),
        (215, 236), (0, 0), (124, 131), "quiet",
    ),
    "weathered_slate_tile": MaterialSpec(
        "weathered_slate_tile", parse_palette("191c26 262b39 343d50 465267 5e6980 788597 9aa6af 49484c"),
        (191, 222), (0, 0), (120, 134), "quiet",
    ),
}


def _dilate4(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def auto_uv_size(du: float, dv: float, ppu: float = 2.0) -> tuple[int, int]:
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


def _clean_scalar_channel(arr: np.ndarray, threshold: int = 10, protect_mask: np.ndarray | None = None) -> np.ndarray:
    """Remove 2x2 quantization checkers and isolated spikes from scalar uint8 channels."""
    h, w = arr.shape[:2]
    if h < 2 or w < 2:
        return arr
    out = arr.copy()
    for _ in range(24):
        chk = _checker(out)
        if protect_mask is not None:
            chk &= ~protect_mask[:-1, :-1]
        for y, x in zip(*np.nonzero(chk)):
            out[y, x] = out[y, (x + 1) % w]
        tips = _isolated(out, threshold=threshold)
        if protect_mask is not None:
            tips &= ~protect_mask
        if not chk.any() and not tips.any():
            break
        for y, x in zip(*np.nonzero(tips)):
            v = int(out[y, x])
            best = min(_nbrs(y, x, h, w), key=lambda q: abs(int(out[q]) - v))
            out[y, x] = out[best]
    return out


def tile_normals(height: np.ndarray) -> np.ndarray:
    """OpenGL (+Y) per-island Sobel unit normals in uint8, guaranteed normal_min_z >= 245 & crisp relief."""
    p = np.pad(height.astype(np.float64), 1, mode="edge")
    du, dv = p[:, 2:] - p[:, :-2], p[2:] - p[:-2]
    dx = (du[:-2] + du[2:] + 2.0 * du[1:-1]) / 4.0
    dy = (dv[:, :-2] + dv[:, 2:] + 2.0 * dv[:, 1:-1]) / 4.0
    tx = -dx * 0.032
    ty = dy * 0.032
    # Clamp tangent slope before unit-vector normalization so unit length error <= 0.006 AND min_z >= 245
    tmag = np.hypot(tx, ty)
    scale = np.where(tmag > 0.412, 0.412 / np.maximum(tmag, 1e-8), 1.0)
    n = np.stack([tx * scale, ty * scale, np.ones_like(dx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    out = np.rint(127.5 * (n + 1.0)).astype(np.uint8)
    h, w = height.shape
    if h < 2 or w < 2:
        return out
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
# CraftBrush v3.6: Decoupled (tone, height) + Optional PBR Overrides
# ---------------------------------------------------------------------------
def _normalize_glyph(glyph: str | Sequence[str]) -> list[str]:
    if isinstance(glyph, str):
        lines = [ln.strip() for ln in glyph.strip().splitlines() if ln.strip()]
        return lines
    return [str(r) for r in glyph if len(str(r)) > 0]


class CraftBrush:
    """Decoupled pixel-art brush separating albedo pigment `tone` from physical `height` relief.

    Supports optional per-texel material switching and explicit roughness/metallic/emissive
    overrides so specular reflections never warp physical height/normals.
    """

    def __init__(
        self,
        w: int,
        h: int,
        normal_world: np.ndarray | Sequence[float] = (0.0, 0.0, 1.0),
        seed: int = 0,
    ) -> None:
        if w <= 0 or h <= 0:
            raise ValueError(f"CraftBrush requires positive dimensions, got {(w, h)}")
        self.w = int(w)
        self.h = int(h)
        self.seed = int(seed)
        self.rng = random.Random(int(seed))
        nw = np.asarray(normal_world, dtype=np.float64)
        nlen = float(np.linalg.norm(nw))
        self.normal_world = (nw / nlen) if nlen > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.ndotl = float(np.dot(self.normal_world, LIGHT_DIR))
        self.light = 0.85 * self.ndotl
        self.y, self.x = np.indices((self.h, self.w), dtype=np.int32)
        self.u = (self.x.astype(np.float64) + 0.5) / self.w
        self.v = (self.y.astype(np.float64) + 0.5) / self.h

        self.tone = np.full((self.h, self.w), 3, dtype=np.int32)
        self.height = np.full((self.h, self.w), 128, dtype=np.int32)
        self.mat_override: np.ndarray = np.full((self.h, self.w), "", dtype=object)
        self.roughness_override = np.full((self.h, self.w), -1, dtype=np.int16)
        self.metallic_override = np.full((self.h, self.w), -1, dtype=np.int16)
        self.emissive_override = np.full((self.h, self.w, 3), -1, dtype=np.int16)
        self.protect_mask = np.zeros((self.h, self.w), dtype=bool)

    def _switch_material(self, index: Any, mat: str) -> None:
        # A same-material stroke keeps its prior finish. A new material starts fresh.
        if isinstance(index, tuple):
            if self.mat_override[index] == mat:
                return
            changed = index
        else:
            changed = index & (self.mat_override != mat)
        self.mat_override[index] = mat
        self.roughness_override[changed] = -1
        self.metallic_override[changed] = -1
        self.emissive_override[changed] = -1

    def volume(
        self,
        field_vals: np.ndarray | float,
        relief: np.ndarray | float = 0.0,
        *,
        apply_light: bool = True,
        tone_clip: tuple[int, int] = (1, 5),
    ) -> CraftBrush:
        """Initialize broad quiet form tone and independent physical height relief around 128."""
        bias = self.light if apply_light else 0.0
        self.tone[:] = np.clip(np.rint(field_vals + bias), tone_clip[0], tone_clip[1]).astype(np.int32)
        self.height[:] = np.clip(np.rint(128.0 + relief), 118, 136).astype(np.int32)
        return self

    def dab(
        self,
        mask: np.ndarray,
        tone: int | np.ndarray | None = None,
        height: int | np.ndarray | None = None,
        *,
        roughness: int | np.ndarray | None = None,
        metallic: int | np.ndarray | None = None,
        emissive: tuple[int, int, int] | None = None,
        mat: str | None = None,
    ) -> CraftBrush:
        """Paint a boolean mask with decoupled tone & height (pass height=None for pure reflection glints)."""
        m = np.asarray(mask, dtype=bool)
        if not m.any():
            return self
        if tone is not None:
            if np.ndim(tone) == 0:
                self.tone[m] = int(np.clip(int(tone), 0, 7))
            else:
                self.tone[m] = np.clip(np.asarray(tone, dtype=np.int32)[m], 0, 7)
        if height is not None:
            if np.ndim(height) == 0:
                self.height[m] = int(np.clip(int(height), 118, 136))
            else:
                self.height[m] = np.clip(np.asarray(height, dtype=np.int32)[m], 118, 136)
        if mat is not None:
            self._switch_material(m, str(mat))
        if roughness is not None:
            values = np.clip(roughness, 0, 255)
            self.roughness_override[m] = values[m] if np.shape(values) == m.shape else values
        if metallic is not None:
            values = np.clip(metallic, 0, 255)
            self.metallic_override[m] = values[m] if np.shape(values) == m.shape else values
        if emissive is not None:
            self.emissive_override[m] = np.clip(np.asarray(emissive, dtype=np.int16), 0, 255)
        return self

    def override_pbr(
        self,
        mask: np.ndarray,
        *,
        roughness: int | None = None,
        metallic: int | None = None,
        emissive: tuple[int, int, int] | None = None,
    ) -> CraftBrush:
        return self.dab(mask, None, None, roughness=roughness, metallic=metallic, emissive=emissive)

    def stamp(
        self,
        x: int,
        y: int,
        glyph: str | Sequence[str],
        ink: dict[str, Any] | None = None,
        wrap: bool = False,
    ) -> CraftBrush:
        """Stamp an ASCII glyph using relative ('+'/'-') or absolute `(tone, height)` / `(mat, tone, height)` ink."""
        rows = _normalize_glyph(glyph)
        palette_ink = SOFT_INK if ink is None else ink
        for j, row in enumerate(rows):
            for i, mark in enumerate(row):
                if mark in (".", " ") and mark not in palette_ink:
                    continue
                if mark not in palette_ink:
                    continue
                tx, ty = int(x) + i, int(y) + j
                if wrap:
                    tx, ty = tx % self.w, ty % self.h
                elif not (0 <= tx < self.w and 0 <= ty < self.h):
                    continue
                spec = palette_ink[mark]
                if isinstance(spec, dict):
                    rel = bool(spec.get("relative", mark in "+-"))
                    if "tone" in spec and spec["tone"] is not None:
                        t_val = int(spec["tone"])
                        self.tone[ty, tx] = (
                            int(np.clip(int(self.tone[ty, tx]) + t_val, 1, 5))
                            if rel else int(np.clip(t_val, 0, 7))
                        )
                    if "height" in spec and spec["height"] is not None:
                        h_val = int(spec["height"])
                        self.height[ty, tx] = int(
                            np.clip((int(self.height[ty, tx]) + h_val) if rel else h_val, 118, 136)
                        )
                    if spec.get("mat") is not None:
                        self._switch_material((ty, tx), str(spec["mat"]))
                    if spec.get("roughness") is not None:
                        self.roughness_override[ty, tx] = int(np.clip(int(spec["roughness"]), 0, 255))
                    if spec.get("metallic") is not None:
                        self.metallic_override[ty, tx] = int(np.clip(int(spec["metallic"]), 0, 255))
                    if spec.get("emissive") is not None:
                        self.emissive_override[ty, tx] = np.clip(
                            np.asarray(spec["emissive"], dtype=np.int16), 0, 255
                        )
                elif isinstance(spec, tuple) and len(spec) in (3, 5) and isinstance(spec[0], str):
                    if spec[0] == "rel":
                        dt, dh = int(spec[1]), int(spec[2])
                        self.tone[ty, tx] = int(np.clip(int(self.tone[ty, tx]) + dt, 1, 5))
                        self.height[ty, tx] = int(np.clip(int(self.height[ty, tx]) + dh, 118, 136))
                    else:
                        mname, shade, level = spec[:3]
                        self._switch_material((ty, tx), mname)
                        if len(spec) == 5:
                            if spec[3] is not None:
                                self.roughness_override[ty, tx] = np.clip(spec[3], 0, 255)
                            if spec[4] is not None:
                                self.metallic_override[ty, tx] = np.clip(spec[4], 0, 255)
                        self.tone[ty, tx] = int(np.clip(int(shade), 0, 7))
                        if level is not None:
                            self.height[ty, tx] = int(np.clip(int(level), 118, 136))
                else:
                    shade, level = spec
                    if mark in "+-":
                        self.tone[ty, tx] = int(np.clip(int(self.tone[ty, tx]) + int(shade), 1, 5))
                        if level is not None:
                            self.height[ty, tx] = int(np.clip(int(self.height[ty, tx]) + int(level), 118, 136))
                    else:
                        if shade is not None:
                            self.tone[ty, tx] = int(np.clip(int(shade), 0, 7))
                        if level is not None:
                            self.height[ty, tx] = int(np.clip(int(level), 118, 136))
        return self

    def crop(self, ox: int, oy: int, cw: int, ch: int) -> CraftBrush:
        if not (0 <= ox <= self.w - cw and 0 <= oy <= self.h - ch):
            raise ValueError(f"Panel crop {(ox, oy, cw, ch)} outside canvas {(self.w, self.h)}")
        sub = CraftBrush(cw, ch, self.normal_world, self.seed)
        sl = np.s_[oy : oy + ch, ox : ox + cw]
        sub.protect_mask[:] = self.protect_mask[sl]
        sub.tone[:] = self.tone[sl]
        sub.height[:] = self.height[sl]
        sub.mat_override[:] = self.mat_override[sl]
        sub.roughness_override[:] = self.roughness_override[sl]
        sub.metallic_override[:] = self.metallic_override[sl]
        sub.emissive_override[:] = self.emissive_override[sl]
        return sub

    def mirror_horizontal(self) -> CraftBrush:
        self.protect_mask = self.protect_mask[:, ::-1].copy()
        self.tone = self.tone[:, ::-1].copy()
        self.height = self.height[:, ::-1].copy()
        self.mat_override = self.mat_override[:, ::-1].copy()
        self.roughness_override = self.roughness_override[:, ::-1].copy()
        self.metallic_override = self.metallic_override[:, ::-1].copy()
        self.emissive_override = self.emissive_override[:, ::-1, :].copy()
        return self


# ---------------------------------------------------------------------------
# CraftAtlas v3.6: Decoupled Four-Master Painters + Stencils + True LabPBR
# ---------------------------------------------------------------------------
class CraftAtlas:
    def __init__(self, width: int = 512, height: int = 512, mode: str = "labpbr_6ch",
                 auto_balance_edges: bool = False) -> None:
        self.auto_balance_edges = auto_balance_edges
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
        roughness: tuple[int, int] = (206, 236),
        metallic: tuple[int, int] = (0, 0),
        height: tuple[int, int] = (123, 131),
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
        nm = len(self.mat_names)
        nk = nm * 8
        self.lut_alb = np.zeros((nk, 3), dtype=np.uint8)
        self.lut_r = np.zeros(nk, dtype=np.uint8)
        self.lut_m = np.zeros(nk, dtype=np.uint8)
        self.lut_h = np.zeros(nk, dtype=np.uint8)
        self.lut_e = np.zeros((nk, 3), dtype=np.uint8)
        self.lut_luma = np.zeros(nk, dtype=np.float64)
        self.mat_r_lo = np.zeros(nm, dtype=np.float64)
        self.mat_r_hi = np.zeros(nm, dtype=np.float64)
        self.mat_m_lo = np.zeros(nm, dtype=np.float64)
        self.mat_m_hi = np.zeros(nm, dtype=np.float64)
        self.mat_h_lo = np.zeros(nm, dtype=np.int32)
        self.mat_h_hi = np.zeros(nm, dtype=np.int32)

        for mname, spec in self.materials.items():
            midx = self.mi[mname]
            base = midx * 8
            r_lo, r_hi = spec.roughness
            m_lo, m_hi = spec.metallic
            h_lo, h_hi = spec.height
            self.mat_r_lo[midx], self.mat_r_hi[midx] = float(r_lo), float(r_hi)
            self.mat_m_lo[midx], self.mat_m_hi[midx] = float(m_lo), float(m_hi)
            self.mat_h_lo[midx], self.mat_h_hi[midx] = int(h_lo), int(h_hi)
            for t in range(8):
                k = base + t
                rgb = spec.palette[t]
                self.lut_alb[k] = rgb
                self.lut_luma[k] = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 2.55
                # Default fallback LUT (used only when no decoupled height buffer is active)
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

    def _clean_keys_and_height(
        self,
        keys: np.ndarray,
        height: np.ndarray | None = None,
        protect_moat: bool = False,
        protect_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        h, w = keys.shape
        locked = np.zeros_like(keys, dtype=bool) if protect_mask is None else protect_mask
        keys = keys.copy()
        hgt = height.copy() if height is not None else np.full_like(keys, 128)
        if h < 2 or w < 2:
            return keys, hgt
        moat_k = int(self.key("enamel_moat", 0))
        for _ in range(40):
            if protect_moat and self.mode == "labpbr_6ch":
                prev_k = keys.copy()
                keys = self._enforce_emissive_moat(keys, locked)
                hgt[keys != prev_k] = 123
            alb_k = _rgb_key(self.lut_alb[keys])
            chk = _checker(alb_k)
            lone = _singles(alb_k)
            if self.mode == "labpbr_6ch":
                chk |= _checker(_rgb_key(self.lut_e[keys]))
                lone |= _isolated(self.lut_e[keys])
            chk &= ~locked[:-1, :-1]
            lone &= ~locked
            if not chk.any() and not lone.any():
                break
            em_m = (self.lut_e[keys].max(axis=-1) > 25) if self.mode == "labpbr_6ch" else np.zeros((h, w), dtype=bool)
            adj_em = _dilate4(em_m) & ~em_m
            for y, x in zip(*np.nonzero(chk)):
                nx = (x + 1) if (x + 1 < w) else (x - 1)
                cand = int(keys[y, nx])
                if protect_moat and adj_em[y, x] and int(self.mat_m_hi[cand // 8]) >= 140:
                    keys[y, x] = moat_k
                    hgt[y, x] = 123
                else:
                    keys[y, x] = cand
                    hgt[y, x] = hgt[y, nx]
            alb_k = _rgb_key(self.lut_alb[keys])
            lone = _singles(alb_k)
            if self.mode == "labpbr_6ch":
                lone |= _isolated(self.lut_e[keys])
            for y, x in zip(*np.nonzero(lone & ~locked)):
                cur = int(keys[y, x])
                opts = _nbrs(y, x, h, w)
                if protect_moat and adj_em[y, x]:
                    safe_opts = [q for q in opts if int(self.mat_m_hi[int(keys[q]) // 8]) <= 20]
                    if safe_opts:
                        opts = safe_opts
                    else:
                        keys[y, x] = moat_k
                        hgt[y, x] = 123
                        continue
                j, i = min(opts, key=lambda q: (int(keys[q]) // 8 != cur // 8, abs(int(keys[q]) - cur)))
                keys[y, x] = keys[j, i]
                hgt[y, x] = hgt[j, i]

        hgt = _clean_scalar_channel(np.clip(hgt, 118, 136).astype(np.uint8), threshold=10, protect_mask=locked).astype(np.int32)
        return keys, hgt

    def _clean_keys(self, keys: np.ndarray, protect_moat: bool = False, protect_mask: np.ndarray | None = None) -> np.ndarray:
        cleaned_k, _ = self._clean_keys_and_height(keys, None, protect_moat=protect_moat, protect_mask=protect_mask)
        return cleaned_k

    def _enforce_emissive_moat(self, keys: np.ndarray, locked: np.ndarray | None = None) -> np.ndarray:
        """Guarantee emissive pixels never touch metallic>=140 directly; insert 1px enamel_moat."""
        if self.mode != "labpbr_6ch":
            return keys
        em_m = self.lut_e[keys].max(axis=-1) > 25
        if not em_m.any():
            return keys
        mat_ids = keys // 8
        me_hi = self.mat_m_hi[mat_ids]
        moat_k = int(self.key("enamel_moat", 0))
        keys = keys.copy()
        replace = (em_m & (me_hi > 20)) | (_dilate4(em_m) & (me_hi >= 140))
        if locked is not None:
            replace &= ~locked
        keys[replace] = moat_k
        return keys

    def _balance_edge_cage(self, keys: np.ndarray, locked: np.ndarray | None = None) -> np.ndarray:
        h, w = keys.shape
        if h < 5 or w < 5:
            return keys
        bm = np.ones((h, w), dtype=bool)
        bm[1:-1, 1:-1] = False
        keys = keys.copy()
        for _ in range(12):
            L = self.lut_luma[keys]
            diff = float(L[1:-1, 1:-1].mean() - L[bm].mean())
            if abs(diff) <= 6.0:
                return keys
            if diff > 0:
                # Border too dark -> lift a clean contiguous upper-left bevel run (zero alternating teeth!)
                coords = [(0, x) for x in range(0, (w * 3) // 4)] + [(y, 0) for y in range(1, (h * 3) // 4)]
                step = 1
            else:
                # Border too bright -> shade a clean contiguous lower-right underside run
                coords = [(h - 1, x) for x in range(w // 4, w)] + [(y, w - 1) for y in range(h // 4, h - 1)]
                step = -1
            for y_tgt, x_tgt in coords:
                if locked is not None and locked[y_tgt, x_tgt]:
                    continue
                if int(self.lut_e[keys[y_tgt, x_tgt]].max()) > 0:
                    continue
                m, t = divmod(int(keys[y_tgt, x_tgt]), 8)
                if t < 7:
                    keys[y_tgt, x_tgt] = m * 8 + int(np.clip(t + step, 0, 6))
        return keys

    def finish_brush(
        self,
        base_mat: str,
        brush: CraftBrush,
        *,
        bounce_mat: str | None = None,
        balance_edges: bool | None = None,
        locked_mask: np.ndarray | None = None,
        protect_mask: np.ndarray | None = None,
        alpha: np.ndarray | None = None,
        clean: bool = True,
        eye_layer: dict[tuple[int, int], tuple[Any, ...]] | None = None,
        protect_eyes: bool = True,
    ) -> FaceTile:
        """Compile a decoupled CraftBrush into a hygienic 6-channel FaceTile."""
        if self._lut_dirty:
            self._rebuild_luts()
        h, w = brush.h, brush.w
        locked = brush.protect_mask.copy()
        for mask in (locked_mask, protect_mask):
            if mask is not None:
                if np.shape(mask) != (h, w):
                    raise ValueError(f"Protection mask {np.shape(mask)} does not match face {(h, w)}")
                locked |= np.asarray(mask, dtype=bool)
        if alpha is None:
            alpha = np.full((h, w), 255, dtype=np.uint8)
        if eye_layer:
            for (x, y), spec in eye_layer.items():
                if not (0 <= x < w and 0 <= y < h):
                    raise ValueError(f"Eye texel {(x, y)} outside face {(w, h)}")
                self._paint_chip(brush, x, y, spec)
                alpha[y, x] = 255
                locked[y, x] |= protect_eyes
        tones = np.clip(brush.tone, 0, 7).astype(np.int32)
        keys = self.key(base_mat, tones).astype(np.int32)

        if np.any(brush.mat_override != ""):
            for mname in set(brush.mat_override.ravel().tolist()):
                if mname and mname in self.mi:
                    mm = brush.mat_override == mname
                    keys[mm] = self.key(mname, tones[mm])

        if bounce_mat is not None and bounce_mat in self.materials and h >= 3 and w >= 3:
            b_mask = np.zeros((h, w), dtype=bool)
            b_mask[h // 3 :, :] = True
            if np.any(brush.mat_override != ""):
                b_mask &= (brush.mat_override == "")
            keys[b_mask] = self.key(bounce_mat, np.clip(tones[b_mask] + 1, 1, 5))

        hgt = np.clip(brush.height, 118, 136).astype(np.int32)
        original = keys.copy()
        if clean:
            if balance_edges is None:
                balance_edges = self.auto_balance_edges
            if balance_edges:
                keys = self._balance_edge_cage(keys, locked=locked)
            if (alpha == 255).all():
                keys, hgt = self._clean_keys_and_height(keys, hgt, protect_moat=True, protect_mask=locked)
            else:
                keys, alpha = self._clean_cutout_keys(keys, alpha, locked)
                hgt[alpha < 128] = 128

        # Derive roughness & metallic strictly from material + physical relief (DECOUPLED from albedo tone!)
        mat_ids = keys // 8
        wear = np.clip((hgt.astype(np.float64) - 119.0) / 16.0, 0.0, 1.0)
        eye = np.array([m.style == "eye" for m in self.materials.values()])[mat_ids]
        wear[eye] = np.minimum(keys[eye] % 8, 6) / 6.0
        r_lo, r_hi = self.mat_r_lo[mat_ids], self.mat_r_hi[mat_ids]
        m_lo, m_hi = self.mat_m_lo[mat_ids], self.mat_m_hi[mat_ids]
        r_tile = np.rint(r_hi - (r_hi - r_lo) * wear).clip(0, 255).astype(np.uint8)
        m_tile = np.rint(m_lo + (m_hi - m_lo) * wear).clip(0, 255).astype(np.uint8)
        e_tile = self.lut_e[keys].copy()

        # Apply explicit PBR overrides from CraftBrush
        same_material = mat_ids == original // 8
        ro_m = (brush.roughness_override >= 0) & same_material
        if ro_m.any():
            r_tile[ro_m] = np.clip(brush.roughness_override[ro_m], 0, 255).astype(np.uint8)
        mo_m = (brush.metallic_override >= 0) & same_material
        if mo_m.any():
            m_tile[mo_m] = np.clip(brush.metallic_override[mo_m], 0, 255).astype(np.uint8)
        eo_m = (brush.emissive_override[:, :, 0] >= 0) & same_material
        if eo_m.any():
            e_tile[eo_m] = np.clip(brush.emissive_override[eo_m], 0, 255).astype(np.uint8)

        if clean and (alpha == 255).all():
            r_tile = _clean_scalar_channel(r_tile, 12, locked | ro_m)
            m_tile = _clean_scalar_channel(m_tile, 12, locked | mo_m)

        # Check the final physical channels, including explicit emission and metal.
        if self.mode == "labpbr_6ch" and clean:
            em_px = (e_tile.max(axis=-1) > 25) & (alpha >= 128)
            bleed = (_dilate4(em_px) & ~em_px & (m_tile >= 140)) & ~locked
            m_tile[(em_px & ~locked) | bleed] = 0
            keys[bleed] = self.key("enamel_moat", 0)
            r_tile[bleed] = 180
            hgt[bleed] = 123
            e_tile[bleed] = 0

        changed = original != keys
        return FaceTile(keys, alpha, hgt.astype(np.uint8), r_tile, m_tile, e_tile,
                        int(changed.sum()), int((changed & locked).sum()),
                        [(int(x), int(y)) for y, x in zip(*np.nonzero(changed))])

    def quiet_form_tones(
        self,
        mat: str,
        pts_world: np.ndarray,
        normal_world: np.ndarray,
        ao_mask: np.ndarray,
        y_bounds: tuple[float, float],
    ) -> np.ndarray:
        """Sample one continuous lighting field across the whole model."""
        lo, hi = y_bounds
        t = np.clip((pts_world[..., 1] - lo) / max(1e-6, hi - lo), 0.0, 1.0)
        dorsal = t * t * (3.0 - 2.0 * t)
        light = float(np.dot(normal_world, LIGHT_DIR))
        return np.clip(np.rint(3.0 + light + 1.25 * (dorsal - 0.5)), 1, 5).astype(np.int32)

    def _paint_chip(self, b: CraftBrush, x: int, y: int, spec: tuple[Any, ...]) -> None:
        """PAINT and STENCIL share absolute (material, tone[, height[, R, M]]) ink."""
        if len(spec) not in (2, 3, 5):
            raise ValueError(f"Invalid chart ink: {spec!r}")
        mat, tone = spec[:2]
        if mat not in self.materials:
            raise KeyError(mat)
        b._switch_material((y, x), mat)
        b.tone[y, x] = int(tone)
        if len(spec) >= 3 and spec[2] is not None:
            b.height[y, x] = int(spec[2])
        if len(spec) == 5:
            if spec[3] is not None:
                b.roughness_override[y, x] = np.clip(spec[3], 0, 255)
            if spec[4] is not None:
                b.metallic_override[y, x] = np.clip(spec[4], 0, 255)

    def _stencil_brush(self, b: CraftBrush, rows: Sequence[str], overrides: dict[str, Any] | None) -> None:
        if len(rows) != b.h or any(len(row) != b.w for row in rows):
            raise ValueError(f"Stencil must match face {(b.w, b.h)}")
        offsets = {"+": 1, "-": -1, "H": 2, "D": -2}
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                if ch == ".":
                    continue
                if ch in offsets or (overrides and ch in overrides):
                    b.protect_mask[y, x] = True
                if overrides and ch in overrides:
                    self._paint_chip(b, x, y, overrides[ch])
                elif ch in offsets:
                    b.tone[y, x] = np.clip(b.tone[y, x] + offsets[ch], 0, 6)

    def apply_stencil(
        self,
        tones: np.ndarray,
        mat: str,
        stencil_rows: list[str] | tuple[str, ...],
        overrides: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Compatibility helper returning the uncleaned stencil keys."""
        h, w = tones.shape
        b = CraftBrush(w, h)
        b.tone[:] = tones
        self._stencil_brush(b, stencil_rows, overrides)
        return self.finish_brush(mat, b, clean=False).keys

    def _paint_material_brush(
        self, b: CraftBrush, mat: str, base_tones: np.ndarray, role: str = "auto",
    ) -> None:
        """Only add geometry-appropriate material cues. Hero details belong to the artist."""
        style = self.materials[mat].style
        b.tone[:] = base_tones
        b.height[:] = 128
        if style in ("quiet", "fur", "cloth", "obsidian"):
            return
        w, h, rng = b.w, b.h, b.rng
        mid = int(np.clip(np.median(base_tones), 1, 4))
        if style in ("metal", "gold"):
            b.tone[:] = mid
            if role == "blade_edge":
                b.dab(b.x < max(1, round(w * 0.10)), 6, 132)
            elif min(w, h) >= 4 and b.ndotl > -0.35:
                # A single light-facing turn. Never infer a blade from proportions.
                depth = max(1, round(h * 0.14))
                run = min(w, max(2, round(0.12 * w * h / depth)))
                b.dab((b.y < depth) & (b.x < run), mid + 1, 130)
        elif style in ("leather", "leather_wrap"):
            across = b.u if h >= w else b.v
            along = b.v if h >= w else b.u
            fold = across - (0.37 + 0.23 * (along - 0.35) ** 2)
            b.tone[:] = np.clip(np.rint(mid + 0.54 - 2.8 * fold ** 2), 1, 5)
        elif style in ("ashlar", "moss_stone", "wood"):
            # One broken seam with uneven ends on broad pieces. Small ones read as solid.
            b.tone[:] = mid
            if min(w, h) >= 7 and max(w, h) >= 10:
                along, across, length, span = (b.x, b.y, w, h) if w >= h else (b.y, b.x, h, w)
                start = rng.randrange(0, length // 3)
                end = rng.randrange(2 * length // 3, length + 1)
                turn = rng.randrange(start + 1, end - 1)
                seam = rng.randrange(2, span - 2)
                step = rng.choice((-1, 1))
                line = seam + step * (along > turn)
                crack = (across == line) | ((along == turn) & (across == seam + step))
                b.dab(crack & (along >= start) & (along < end), max(0, mid - 1), 125)
                if style == "moss_stone":
                    b.dab((along >= start) & (along <= turn) & (across == seam + 1), mid + 1, 129)
        elif style == "crystal":
            rad = np.hypot(b.u - 0.5, b.v - 0.5)
            b.tone[:] = np.select([rad < 0.14, rad < 0.25, rad < 0.36, rad < 0.46], [6, 5, 4, 3], 2)
            b.height[:] = np.clip(np.rint(133.0 - 10.0 * rad), 124, 134)
        elif style == "moat":
            b.tone[:] = 0
            b.height[:] = 123
        elif style == "eye":
            b.height[:] = 129

    def paint_face_tile(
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
        stencil: tuple[list[str] | tuple[str, ...], dict[str, Any] | None] | None = None,
        brush_cb: Callable[[CraftBrush], None] | None = None,
        panel_window: tuple[int, int, int, int] | None = None,
        *,
        base: str | None = None,
        reset_overrides: bool = True,
        role: str = "auto",
        protect_mask: np.ndarray | None = None,
        eye_layer: dict[tuple[int, int], tuple[Any, ...]] | None = None,
        protect_eyes: bool = True,
    ) -> FaceTile:
        """Choose a base before calling the artist. Panel crops preserve absolute strokes."""
        if base is None:
            base = "quiet" if brush_cb is not None or stencil is not None else "material"
        if base not in ("quiet", "blank", "material"):
            raise ValueError(f"Unknown brush base: {base}")
        ox, oy, W, H = panel_window or (0, 0, w, h)
        if not (0 <= ox <= W - w and 0 <= oy <= H - h):
            raise ValueError(f"panel_window {(ox, oy, W, H)} cannot contain face {(w, h)}")
        b = CraftBrush(W, H, normal_world, seed)
        if base != "blank":
            tones = self.quiet_form_tones(mat, pts_world, normal_world, ao_mask, y_bounds)
            if panel_window:
                tones = np.pad(tones, ((oy, H - oy - h), (ox, W - ox - w)), mode="edge")
            if base == "material":
                self._paint_material_brush(b, mat, tones, role)
            else:
                b.tone[:] = tones
        if brush_cb is not None:
            if reset_overrides:
                b.mat_override.fill("")
                b.roughness_override.fill(-1)
                b.metallic_override.fill(-1)
                b.emissive_override.fill(-1)
            before = (b.tone.copy(), b.mat_override.copy())
            brush_cb(b)
        if panel_window:
            b = b.crop(ox, oy, w, h)
        if stencil is not None and brush_cb is None:
            self._stencil_brush(b, *stencil)
        tile = self.finish_brush(mat, b, bounce_mat=bounce_mat, protect_mask=protect_mask,
                                 eye_layer=eye_layer, protect_eyes=protect_eyes)
        if brush_cb is not None:
            sl = np.s_[oy:oy+h, ox:ox+w]
            tile.artist_pigment = bool(np.any(b.tone != before[0][sl]) or np.any(b.mat_override != before[1][sl]))
        return tile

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
        stencil: tuple[list[str] | tuple[str, ...], dict[str, Any] | None] | None = None,
    ) -> np.ndarray:
        """Compatibility entry point returning (h, w) LUT keys."""
        return self.paint_face_tile(
            mat, w, h, pts_world, normal_world, ao_mask, y_bounds,
            seed=seed, bounce_mat=bounce_mat, stencil=stencil,
        ).keys

    def paint_chart_tile(
        self,
        chart_rows: list[str] | tuple[str, ...],
        char_map: dict[str, tuple[Any, ...] | None],
        clean: bool = True,
        protect_mask: np.ndarray | None = None,
        *,
        eye_layer: dict[tuple[int, int], tuple[Any, ...]] | None = None,
        protect_eyes: bool = True,
    ) -> FaceTile:
        """Two-item ink and an unspecified height both use neutral relief (128)."""
        h, w = len(chart_rows), len(chart_rows[0])
        b = CraftBrush(w, h)
        alpha = np.full((h, w), 255, dtype=np.uint8)
        for y, row in enumerate(chart_rows):
            if len(row) != w:
                raise ValueError(f"Inconsistent chart row width at y={y}: {len(row)} != {w}")
            for x, ch in enumerate(row):
                spec = char_map[ch]
                if spec is None:
                    alpha[y, x] = 0
                    b.tone[y, x] = 0
                else:
                    self._paint_chip(b, x, y, spec)
                    if eye_layer or len(spec) == 5 or self.materials[spec[0]].style == "eye":
                        b.protect_mask[y, x] = True
        return self.finish_brush("enamel_moat", b, alpha=alpha, clean=clean, protect_mask=protect_mask,
                                 eye_layer=eye_layer, protect_eyes=protect_eyes)

    def paint_chart(
        self,
        chart_rows: list[str] | tuple[str, ...],
        char_map: dict[str, tuple[Any, ...] | None],
        clean: bool = True,
        protect_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        tile = self.paint_chart_tile(chart_rows, char_map, clean=clean, protect_mask=protect_mask)
        return tile.keys, tile.alpha

    def _clean_cutout_keys(self, keys: np.ndarray, alpha: np.ndarray, locked: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Clean cutout-plane opaque pixels & diagonal alpha-checkers for 0/0 atlas gutter hygiene."""
        h, w = keys.shape
        if h < 2 or w < 2:
            return keys, alpha
        keys = keys.copy()
        alpha = alpha.copy()
        if locked is None:
            locked = np.zeros_like(keys, dtype=bool)
        bg_sent = -1
        for _ in range(32):
            changed = False
            op = alpha >= 128
            for y in range(h):
                for x in range(w):
                    if not locked[y, x] and op[y, x] and not any(op[ny, nx] for ny, nx in _nbrs(y, x, h, w)):
                        alpha[y, x] = 0
                        op[y, x] = False
                        changed = True
            if not op.any():
                break
            if self.mode == "labpbr_6ch":
                keys = self._enforce_emissive_moat(keys, locked)
            alb_k = np.where(op, _rgb_key(self.lut_alb[keys]), bg_sent)
            chk = _checker(alb_k) & ~locked[:-1, :-1] & ~locked[:-1, 1:]
            if chk.any():
                ys, xs = np.nonzero(chk)
                for y, x in zip(ys.tolist(), xs.tolist()):
                    if op[y, x] and op[y, x + 1] and op[y + 1, x] and op[y + 1, x + 1]:
                        keys[y, x] = keys[y, x + 1]
                    elif op[y, x] and not op[y, x + 1]:
                        alpha[y, x + 1] = 255
                        keys[y, x + 1] = keys[y, x]
                    elif not op[y, x] and op[y, x + 1]:
                        alpha[y, x] = 255
                        keys[y, x] = keys[y, x + 1]
                    changed = True
                continue
            lone = _singles(alb_k) & op & ~locked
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
# ModelBuilder v3.6: Sculpted Primitives, Symmetry, Eye Craft & MCP Bridges
# ---------------------------------------------------------------------------
def _obb_overlap_sat(a: tuple, b: tuple, tol: float = 0.15) -> bool:
    """15-axis separating axis test. tol expands each local half extent."""
    ca, ra, ha = a
    cb, rb, hb = b
    cross = np.cross(ra.T[:, None, :], rb.T[None, :, :]).reshape(-1, 3)
    lengths = np.linalg.norm(cross, axis=1)
    use = lengths > 1e-8
    axes = np.vstack((ra.T, rb.T, cross[use] / lengths[use, None]))
    reach = np.abs(axes @ ra) @ (ha + tol) + np.abs(axes @ rb) @ (hb + tol)
    return bool(np.all(np.abs(axes @ (cb - ca)) <= reach + 1e-7))


def obb_components(obbs: Sequence[tuple], tol: float = 0.0) -> list[list[int]]:
    """Largest first. Broad phase uses the actual rotated, expanded bounds."""
    if not obbs:
        return []
    centers = np.stack([c for c, _, _ in obbs])
    radii = np.stack([np.abs(r) @ (h + tol) for _, r, h in obbs])
    unseen = np.ones(len(obbs), dtype=bool)
    components = []
    for start in range(len(obbs)):
        if not unseen[start]:
            continue
        unseen[start] = False
        group = [start]
        for i in group:
            close = np.all(np.abs(centers - centers[i]) <= radii + radii[i] + 1e-7, axis=1)
            for j in np.flatnonzero(unseen & close):
                if _obb_overlap_sat(obbs[i], obbs[j], tol):
                    unseen[j] = False
                    group.append(int(j))
        components.append(group)
    return sorted(components, key=len, reverse=True)


def exposed_slope_ratios(elements: Sequence[dict], obbs: Sequence[tuple], samples: int = 24,
                         infer_legacy: bool = False) -> dict[str, float]:
    """Sample the specified local +/-Y surface against the union of other solids."""
    if samples < 1:
        raise ValueError("samples must be positive")
    uv = (np.arange(samples) + 0.5) * 2.0 / samples - 1.0
    u, v = np.meshgrid(uv, uv)
    result = {}
    for i, (el, (center, rotation, half)) in enumerate(zip(elements, obbs)):
        face = el.get("mc3d_slope_face")
        name = el.get("name", str(i))
        # Pre-3.6 files do not declare a slope face. Only infer shallow, rotated
        # facets here, since e.g. a long upright chamfer has no exposed Y bevel.
        if (not face and infer_legacy and half[1] <= min(half[0], half[2]) + 1e-6
                and not np.allclose(rotation, np.eye(3))
                and re.search(r"slope|bevel|temple|wedge|chamfer", name, re.I)):
            face = "down" if re.search(r"lower|bottom|jaw|underside", name, re.I) else "up"
        if face not in ("up", "down") or min(half) <= 0:
            continue
        sign = 1 if face == "up" else -1
        local = np.stack((u, np.full_like(u, sign), v), axis=-1).reshape(-1, 3)
        points = center + (local * half) @ rotation.T
        buried = np.zeros(len(points), dtype=bool)
        lo, hi = points.min(0), points.max(0)
        for j, (c, r, h) in enumerate(obbs):
            if i == j or min(h) <= 0:
                continue
            span = np.abs(r) @ h
            if (c + span < lo).any() or (c - span > hi).any():
                continue
            buried |= np.all(np.abs((points - c) @ r) < h - 1e-7, axis=1)
        result[name] = float((~buried).mean())
    return result


def _eye_visibility(points: np.ndarray, normal: np.ndarray, camera: np.ndarray,
                    obbs: Sequence[tuple], owner: int) -> np.ndarray:
    """Ray/OBB slab tests from eye texel centers to a review camera."""
    rays = camera - points
    visible = rays @ normal > 0
    for i, (c, r, h) in enumerate(obbs):
        if i == owner or min(h) <= 0:
            continue
        start = (points - c) @ r
        delta = rays @ r
        parallel = np.abs(delta) < 1e-10
        inv = 1.0 / np.where(parallel, 1.0, delta)
        a, b = (-h - start) * inv, (h - start) * inv
        near = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1)
        far = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1)
        miss = (parallel & (np.abs(start) > h)).any(axis=1)
        visible &= miss | (np.maximum(near, 1e-7) >= np.minimum(far, 1.0))
    return visible


class ModelBuilder:
    def __init__(self, asset_name: str, tex_w: int = 512, tex_h: int = 512, ppu: float = 2.0,
                 auto_balance_edges: bool = False) -> None:
        self.asset_name = asset_name
        self.tex_w = tex_w
        self.tex_h = tex_h
        self.ppu = ppu
        self.atlas = CraftAtlas(tex_w, tex_h, auto_balance_edges=auto_balance_edges)
        self.groups: dict[str, dict[str, Any]] = {}
        self.group_parent: dict[str, str | None] = {}
        self.group_children: dict[str, list[Any]] = {"__root__": []}
        self.elements: list[dict[str, Any]] = []
        self.el_meta: dict[str, dict[str, Any]] = {}
        self.animations: list[dict[str, Any]] = []

    @property
    def auto_balance_edges(self) -> bool:
        return self.atlas.auto_balance_edges

    @auto_balance_edges.setter
    def auto_balance_edges(self, enabled: bool) -> None:
        self.atlas.auto_balance_edges = enabled

    def register_material(self, *args: Any, **kwargs: Any) -> None:
        self.atlas.register_material(*args, **kwargs)

    def group(self, name: str, origin: tuple[float, float, float] | list[float], parent: str | None = None) -> str:
        uid = det_uuid(self.asset_name, f"grp.{name}")
        node = {
            "name": name,
            "origin": [r4(v) for v in origin],
            "rotation": [0, 0, 0],
            "uuid": uid,
            "children": [],
            "export": True,
            "visibility": True,
            "isOpen": True,
        }
        self.groups[name] = node
        self.group_parent[name] = parent
        self.group_children[name] = []
        self.group_children[parent if parent is not None else "__root__"].append(name)
        return uid

    def cube(
        self,
        group: str,
        name: str,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        mat: str,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        origin: tuple[float, float, float] | None = None,
        face_mats: dict[str, str] | None = None,
        bounce_mat: str | None = None,
        panel_windows: dict[str, tuple[int, int, int, int]] | None = None,
        role: str = "auto",
    ) -> dict[str, Any]:
        assert group in self.groups, f"Unknown group: {group}"
        assert name not in self.el_meta, f"Duplicate cube name: {name}"
        cx, cy, cz = [float(v) for v in center]
        sx, sy, sz = [float(v) for v in size]
        fr = [r4(cx - sx * 0.5), r4(cy - sy * 0.5), r4(cz - sz * 0.5)]
        to = [r4(cx + sx * 0.5), r4(cy + sy * 0.5), r4(cz + sz * 0.5)]
        orig = [r4(v) for v in (origin if origin is not None else center)]
        rvec = [r4(v) for v in rot]
        uid = det_uuid(self.asset_name, f"el.{name}")
        el = {
            "name": name,
            "type": "cube",
            "box_uv": False,
            "rescale": False,
            "from": fr,
            "to": to,
            "origin": orig,
            "rotation": rvec,
            "faces": {},
            "uuid": uid,
        }
        self.elements.append(el)
        self.groups[group]["children"].append(uid)
        self.el_meta[name] = {
            "el": el,
            "group": group,
            "mat": mat,
            "face_mats": dict(face_mats or {}),
            "bounce_mat": bounce_mat,
            "role": role,
            "brush_options": {},
            "protect_masks": {},
            "eye_layers": {},
            "eye_masks": {},
            "face_sizes": {},
            "charts": {},
            "stencils": {},
            "brushes": {},
            "panel_windows": dict(panel_windows or {}),
            "cutout_face": None,
        }
        return el

    def slope(
        self,
        group: str,
        name: str,
        face_center: tuple[float, float, float],
        size: tuple[float, float, float],
        rot: tuple[float, float, float],
        mat: str,
        side: float = 1.0,
        role: str = "auto",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Place a beveled cube by its exposed local +Y (side=+1) or -Y (side=-1) face center,
        sinking its bulk flush inside the neighboring core (Astra & Opus 5.5 pattern)."""
        n = euler_zyx_mat(rot) @ np.array([0.0, 1.0, 0.0])
        c = tuple(float(p) - float(side) * float(k) * float(size[1]) * 0.5 for p, k in zip(face_center, n))
        el = self.cube(group, name, c, size, mat, rot=rot, role=role, **kwargs)
        el["mc3d_slope_face"] = "up" if side >= 0 else "down"
        return el

    def sculpt_cranium(
        self, group: str, name_prefix: str, center: Sequence[float], size: Sequence[float],
        mat: str = "snow_fur", *, cheek_mat: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Inset core with exposed forehead, occiput, temple and lower jaw turns, facing +Z."""
        x, y, z = center
        w, h, d = size
        if min(size) <= 0:
            raise ValueError("Cranium dimensions must be positive")
        parts = {}

        def point(u: float, v: float, t: float) -> tuple[float, float, float]:
            return x + w * u, y + h * v, z + d * t

        parts["core"] = self.cube(group, name_prefix + "_core", center, (w*.74, h*.74, d*.83), mat)
        parts["crown"] = self.cube(group, name_prefix + "_crown", point(0, .38, 0),
                                   (w*.61, h*.23, d*.58), mat)
        for sign, label in ((1, "forehead"), (-1, "occiput")):
            parts[label] = self.slope(group, name_prefix + "_" + label, point(0, .415, sign*.345),
                                      (w*.65, h*.21, d*.29), (sign*30, 0, 0), mat)
        for sign, suffix in ((1, "_L"), (-1, "_R")):
            parts["temple" + suffix] = self.slope(
                group, name_prefix + "_temple" + suffix, point(sign*.38, .345, -.01),
                (w*.27, h*.22, d*.69), (0, 0, -sign*40), mat)
            parts["cheek" + suffix] = self.cube(
                group, name_prefix + "_cheek" + suffix, point(sign*.37, -.025, .075),
                (w*.19, h*.48, d*.57), cheek_mat or mat, rot=(0, sign*16, -sign*6))
            parts["jaw" + suffix] = self.slope(
                group, name_prefix + "_jaw" + suffix, point(sign*.34, -.335, .02),
                (w*.29, h*.23, d*.68), (0, 0, sign*35), cheek_mat or mat, side=-1)
        return parts

    def sculpt_helm_shell(
        self, group: str, name_prefix: str, center: Sequence[float], size: Sequence[float],
        mat: str = "oiled_iron", *, trim_mat: str = "forged_steel",
    ) -> dict[str, dict[str, Any]]:
        """Mortised helm with a forward brow, raised crest and open central visor area."""
        parts = self.sculpt_cranium(group, name_prefix, center, size, mat, cheek_mat=trim_mat)
        x, y, z = center
        w, h, d = size
        parts["brow"] = self.slope(group, name_prefix + "_brow", (x, y + h*.36, z + d*.45),
                                   (w*.79, h*.105, d*.21), (16, 0, 0), trim_mat, role="plate")
        parts["crest"] = self.cube(group, name_prefix + "_crest", (x, y + h*.495, z - d*.015),
                                   (w*.13, h*.17, d*.735), trim_mat, rot=(6, 0, 0))
        return parts

    def audit_geometry_visibility(self, samples: int = 24) -> dict[str, Any]:
        """Rest-pose SAT connectivity, slope exposure and eye visibility from board cameras."""
        obbs = [self._cube_world_obb(e) for e in self.elements]
        groups = obb_components(obbs, tol=0.0)
        exposure = exposed_slope_ratios(self.elements, obbs, samples)
        eyes = {}
        if obbs:
            lo = np.min([c - np.abs(r) @ h for c, r, h in obbs], axis=0)
            hi = np.max([c + np.abs(r) @ h for c, r, h in obbs], axis=0)
        for i, el in enumerate(self.elements):
            for face, mask in self.el_meta[el["name"]]["eye_masks"].items():
                h, w = mask.shape
                grid, normal = self._project_face_world(el, face, w, h)
                left = np.nonzero(mask)[1] < w / 2
                views = {"total": [int(left.sum()), int((~left).sum())]}
                for view, az, elev, distance in (("front", 0, 6, 2.35), ("hero", 34, 20, 2.25)):
                    a, b = math.radians(az), math.radians(elev)
                    axis = np.array([math.cos(b)*math.sin(a), math.sin(b), math.cos(b)*math.cos(a)])
                    cam = (lo + hi) / 2 + max(12.0, np.max(hi - lo)) * distance * axis
                    visible = _eye_visibility(grid[mask], normal, cam, obbs, i)
                    views[view] = [int((visible & left).sum()), int((visible & ~left).sum())]
                eyes[f"{el['name']}.{face}"] = views
        return {
            "exposed_slope_ratios": exposure,
            "buried_slope_count": sum(value < 0.10 for value in exposure.values()),
            "strict_obb_connected_ratio": len(groups[0]) / len(obbs) if groups else 0.0,
            "eye_visibility": eyes,
        }

    def seg(
        self,
        group: str,
        name: str,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        w: float,
        d: float,
        mat: str,
        ext: float = 0.0,
        twist: float = 0.0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Span a tapered block from p0 to p1 (local +Y axis along p0->p1) with optional axial twist."""
        v = np.array(p1, dtype=np.float64) - np.array(p0, dtype=np.float64)
        L = float(np.linalg.norm(v))
        assert L > 1e-6, f"Degenerate seg {name}: p0 == p1"
        dx, dy, dz = (v / L).tolist()
        rx = math.degrees(math.asin(max(-1.0, min(1.0, dz))))
        rz = math.degrees(math.atan2(-dx, dy))
        R = euler_zyx_mat((rx, 0.0, rz)) @ euler_zyx_mat((0.0, twist, 0.0))
        rot = decompose_zyx(R)
        c = tuple(float(a + b) * 0.5 for a, b in zip(p0, p1))
        return self.cube(group, name, c, (w, L + 2.0 * ext, d), mat, rot=rot, **kwargs)

    def plane(
        self,
        group: str,
        name: str,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        rot: tuple[float, float, float],
        chart_rows: list[str] | tuple[str, ...] | str,
        char_map: dict[str, tuple[Any, ...] | None],
        origin: tuple[float, float, float] | None = None,
        protect_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Zero-thickness binary-alpha cutout plane (one axis == 0.0) with hand-crafted chart."""
        sx, sy, sz = [float(v) for v in size]
        if sz == 0.0:
            cface = "south"
        elif sx == 0.0:
            cface = "east"
        elif sy == 0.0:
            cface = "up"
        else:
            raise ValueError(f"Cutout plane {name} must have exactly one zero axis, got {size}")
        rows = _normalize_glyph(chart_rows)
        el = self.cube(group, name, center, size, mat="enamel_moat", rot=rot, origin=origin)
        self.el_meta[name]["cutout_face"] = cface
        self.set_chart(name, cface, rows, char_map, protect_mask=protect_mask)
        return el

    def set_chart(
        self,
        cube_name: str,
        face: str,
        chart_rows: list[str] | tuple[str, ...] | str,
        char_map: dict[str, tuple[Any, ...] | None],
        clean: bool = True,
        protect_mask: np.ndarray | None = None,
    ) -> None:
        assert cube_name in self.el_meta, f"Unknown cube: {cube_name}"
        assert face in FACES, f"Unknown face: {face}"
        rows = _normalize_glyph(chart_rows)
        meta = self.el_meta[cube_name]
        if face not in meta["eye_layers"] and (face in meta["eye_masks"] or any(
            chip and self.atlas.materials[chip[0]].style == "eye" for chip in char_map.values()
        )):
            # A replacement visor chart changes the actual sample positions.
            meta["eye_masks"][face] = np.array([
                [chip is not None and (self.atlas.materials[chip[0]].style == "eye" or
                 any(self.atlas.materials[chip[0]].emissive.get(chip[1], ())))
                 for chip in (char_map[ch] for ch in row)] for row in rows
            ], dtype=bool)
            eyes = meta["eye_masks"][face]
            protect_mask = eyes if protect_mask is None else eyes | np.asarray(protect_mask, dtype=bool)
        meta["charts"][face] = (list(rows), dict(char_map), clean)
        meta["protect_masks"][face] = protect_mask

    def set_stencil(
        self,
        cube_name: str,
        face: str,
        stencil_rows: list[str] | tuple[str, ...] | str,
        overrides: dict[str, Any] | None = None,
        protect_mask: np.ndarray | None = None,
    ) -> None:
        """Apply an Opus 5.5 directional STENCIL over quiet model-space form shading."""
        assert cube_name in self.el_meta, f"Unknown cube: {cube_name}"
        assert face in FACES, f"Unknown face: {face}"
        rows = _normalize_glyph(stencil_rows)
        self.el_meta[cube_name]["protect_masks"][face] = protect_mask
        self.el_meta[cube_name]["stencils"][face] = (list(rows), dict(overrides or {}))

    def brush(
        self,
        cube_name: str,
        face: str,
        callback: Callable[[CraftBrush], None] | None = None,
        *,
        panel_window: tuple[int, int, int, int] | None = None,
        seed: int | None = None,
        base: str = "quiet",
        reset_overrides: bool = True,
        protect_mask: np.ndarray | None = None,
    ) -> None:
        """Paint a face or (ox, oy, W, H) panel window. The default base uses
        only model-space shading. Use blank for tone 3 or material for the
        preset painter. protect_mask is face-sized, b.protect_mask is panel-sized.
        """
        assert cube_name in self.el_meta, f"Unknown cube: {cube_name}"
        assert face in FACES, f"Unknown face: {face}"
        meta = self.el_meta[cube_name]
        if base not in ("quiet", "blank", "material"):
            raise ValueError(f"Unknown brush base: {base}")
        if panel_window is not None:
            meta["panel_windows"][face] = tuple(int(v) for v in panel_window)
        meta["brush_options"][face] = dict(base=base, reset_overrides=reset_overrides)
        meta["protect_masks"][face] = protect_mask
        meta["brushes"][face] = (callback, seed)

    def _infer_mirrored_group(self, src_group: str) -> str:
        candidates = []
        if src_group.endswith("_L"):
            candidates.append(src_group[:-2] + "_R")
        elif src_group.endswith("_R"):
            candidates.append(src_group[:-2] + "_L")
        for a, b in (("_FL", "_FR"), ("_BL", "_BR"), ("_L1", "_R1"), ("_L2", "_R2"), ("_L3", "_R3")):
            if src_group.endswith(a):
                candidates.append(src_group[: -len(a)] + b)
            elif src_group.endswith(b):
                candidates.append(src_group[: -len(b)] + a)
        for cand in candidates:
            if cand in self.groups:
                return cand
        return src_group

    def _mirror_chart_rows(
        self,
        chart_rows: list[str],
        char_map: dict[str, tuple[Any, ...] | None],
        keep_specular_side: bool,
    ) -> list[str]:
        if self.atlas._lut_dirty:
            self.atlas._rebuild_luts()
        mirrored = [row[::-1] for row in chart_rows]
        if not keep_specular_side:
            return mirrored

        pupil_chars: set[str] = set()
        spark_chars: set[str] = set()
        for ch, spec in char_map.items():
            if spec is None:
                continue
            mname, tone = str(spec[0]), int(spec[1])
            if mname not in self.atlas.materials:
                continue
            ms = self.atlas.materials[mname]
            luma = float(self.atlas.lut_luma[int(self.atlas.key(mname, tone))])
            if (ms.style == "eye" and tone <= 1) or luma <= 18.5:
                pupil_chars.add(ch)
            elif (ms.style == "eye" and tone >= 6) or luma >= 76.0:
                spark_chars.add(ch)

        if not pupil_chars or not spark_chars:
            return mirrored

        core_chars = pupil_chars | spark_chars
        out_rows: list[str] = []
        for orig_row, m_row in zip(chart_rows, mirrored):
            w = len(orig_row)
            m_list = list(m_row)
            i = 0
            while i < w:
                if orig_row[i] in core_chars:
                    j = i + 1
                    while j < w and orig_row[j] in core_chars:
                        j += 1
                    seg_chars = set(orig_row[i:j])
                    if (seg_chars & pupil_chars) and (seg_chars & spark_chars):
                        m_start, m_end = w - j, w - i
                        m_list[m_start:m_end] = list(orig_row[i:j])
                    i = j
                else:
                    i += 1
            out_rows.append("".join(m_list))
        return out_rows

    def mirror_x(
        self,
        src_cube: str,
        dst_cube: str,
        dst_group: str | None = None,
        *,
        keep_specular_side: bool = True,
    ) -> dict[str, Any]:
        """Clone `src_cube` across X=0 (negating center X, origin X, rot Y & rot Z) and mirror focal art."""
        assert src_cube in self.el_meta, f"Unknown source cube for mirror_x: {src_cube}"
        smeta = self.el_meta[src_cube]
        sel = smeta["el"]
        t_group = dst_group if dst_group is not None else self._infer_mirrored_group(smeta["group"])
        assert t_group in self.groups, f"Unknown destination group for mirror_x: {t_group}"

        fr, to = sel["from"], sel["to"]
        cx = -0.5 * (float(fr[0]) + float(to[0]))
        cy = 0.5 * (float(fr[1]) + float(to[1]))
        cz = 0.5 * (float(fr[2]) + float(to[2]))
        size = (abs(float(to[0]) - float(fr[0])), abs(float(to[1]) - float(fr[1])), abs(float(to[2]) - float(fr[2])))
        so = sel["origin"]
        orig = (-float(so[0]), float(so[1]), float(so[2]))
        sr = sel["rotation"]
        rot = (float(sr[0]), -float(sr[1]), -float(sr[2]))

        cface = smeta["cutout_face"]
        mir_fmats = {MIRROR_X_FACE_MAP[f]: m for f, m in smeta["face_mats"].items()}
        mir_pwin: dict[str, tuple[int, int, int, int]] = {}
        dims = [size[0], size[1], size[2]]
        for f, (ox, oy, W, H) in smeta["panel_windows"].items():
            df = MIRROR_X_FACE_MAP[f]
            au, av = FACE_AXES[df]
            pw, _ = auto_uv_size(dims[au], dims[av], self.ppu)
            mir_pwin[df] = (max(0, W - ox - pw), oy, W, H)

        del_el = self.cube(
            t_group, dst_cube, (cx, cy, cz), size, smeta["mat"],
            rot=rot, origin=orig, face_mats=mir_fmats, bounce_mat=smeta["bounce_mat"],
            panel_windows=mir_pwin, role=smeta["role"],
        )
        dmeta = self.el_meta[dst_cube]
        if "mc3d_slope_face" in sel:
            del_el["mc3d_slope_face"] = sel["mc3d_slope_face"]
        for key in ("brush_options", "face_sizes"):
            dmeta[key] = {MIRROR_X_FACE_MAP[f]: val for f, val in smeta[key].items()}
        for key in ("protect_masks", "eye_masks"):
            for f, mask in smeta[key].items():
                df = cface if cface is not None else MIRROR_X_FACE_MAP[f]
                if mask is not None:
                    dmeta[key][df] = np.asarray(mask)[:, ::-1].copy()
        for f, (layer, protect) in smeta["eye_layers"].items():
            width, _ = self._face_size(smeta, f)
            mirrored = {(width - 1 - x, y): chip for (x, y), chip in layer.items()}
            if keep_specular_side:
                for y in {y for _, y in layer}:
                    xs = sorted(x for (x, iy), chip in layer.items()
                                if iy == y and self.atlas.materials[chip[0]].style == "eye")
                    # Reflect eye placement but keep pigment order inside each iris.
                    for run in np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1):
                        for x, src in zip(run, run[::-1]):
                            mirrored[width - 1 - int(x), y] = layer[int(src), y]
            dmeta["eye_layers"][MIRROR_X_FACE_MAP[f]] = (mirrored, protect)

        if cface is not None:
            dmeta["cutout_face"] = cface
            ch_rows, cmap, do_clean = smeta["charts"][cface]
            m_rows = self._mirror_chart_rows(ch_rows, cmap, keep_specular_side=keep_specular_side)
            dmeta["charts"][cface] = (m_rows, dict(cmap), do_clean)
            return del_el

        for f, (ch_rows, cmap, do_clean) in smeta["charts"].items():
            df = MIRROR_X_FACE_MAP[f]
            m_rows = self._mirror_chart_rows(ch_rows, cmap, keep_specular_side=keep_specular_side)
            dmeta["charts"][df] = (m_rows, dict(cmap), do_clean)

        for f, (st_rows, ov) in smeta["stencils"].items():
            df = MIRROR_X_FACE_MAP[f]
            dmeta["stencils"][df] = ([row[::-1] for row in st_rows], dict(ov))

        for f, (cb, bseed) in smeta["brushes"].items():
            df = MIRROR_X_FACE_MAP[f]
            if cb is None:
                dmeta["brushes"][df] = (None, bseed)
            else:
                def _mirrored_cb(b: CraftBrush, _orig_cb: Callable[[CraftBrush], None] = cb) -> None:
                    b.mirror_horizontal()
                    _orig_cb(b)
                    b.mirror_horizontal()
                dmeta["brushes"][df] = (_mirrored_cb, bseed)

        return del_el

    def _face_size(self, meta: dict[str, Any], face: str) -> tuple[int, int]:
        for key in ("charts", "stencils"):
            if face in meta[key]:
                rows = meta[key][face][0]
                return len(rows[0]), len(rows)
        if face in meta["face_sizes"]:
            return meta["face_sizes"][face]
        el = meta["el"]
        du, dv = (abs(el["to"][k] - el["from"][k]) for k in FACE_AXES[face])
        return auto_uv_size(du, dv, self.ppu)

    def paint_eye_pair(
        self, cube_name: str, face: str, left_chart: str | Sequence[str], right_chart: str | Sequence[str],
        anchors: Sequence[tuple[int, int]], char_map: dict[str, tuple[Any, ...] | None],
        preserve_background: bool = True, protect_eyes: bool = True,
    ) -> None:
        """Overlay independent eye charts at (x, y) texel origins. Unmapped dots and spaces skip."""
        meta = self.el_meta[cube_name]
        w, h = self._face_size(meta, face)
        if len(anchors) != 2:
            raise ValueError("Expected two eye anchors")
        layer = {}
        mask = np.zeros((h, w), dtype=bool)
        for chart, (ox, oy) in zip((left_chart, right_chart), anchors):
            for j, row in enumerate(_normalize_glyph(chart)):
                for i, ch in enumerate(row):
                    spec = char_map.get(ch) if ch in ". " else char_map[ch]
                    if spec is None:
                        continue
                    x, y = ox + i, oy + j
                    if not (0 <= x < w and 0 <= y < h):
                        raise ValueError(f"Eye texel {(x, y)} outside face {(w, h)}")
                    layer[x, y] = spec
                    mask[y, x] = True
        if not preserve_background:
            for key in ("charts", "stencils", "brushes", "brush_options", "protect_masks", "panel_windows"):
                meta[key].pop(face, None)
            meta["face_sizes"][face] = (w, h)
        meta["eye_layers"][face] = (layer, protect_eyes)
        meta["eye_masks"][face] = mask

    def paint_flush_eyes(
        self,
        cube_name: str,
        face: str = "south",
        base_mat: str | None = None,
        w: int | None = None,
        h: int | None = None,
        eye_y: int | None = None,
        left_x: int | None = None,
        right_x: int | None = None,
        eye_mat: str = "glossy_eye",
        eye_w: int | None = None,
        eye_h: int | None = None,
        brow_tone: int = 1,
        *,
        style: str = "almond",
        iris_mat: str | None = None,
    ) -> None:
        """Paint Cobblemon / Astra flush pixel-grid eyes directly onto a head face (zero protruding eye boxes!).

        Styles: `"almond"` | `"slit"` | `"dot"` | `"wide"`.
        Guarantees dark upper-lash frame, glowing lower iris, `R=28..46, M=0`, and identical
        upper-left 2x1 corneal catchlight on BOTH eyes (zero wall-eye, zero 1px orphans).
        """
        assert cube_name in self.el_meta, f"Unknown cube: {cube_name}"
        assert face in FACES, f"Unknown face: {face}"
        assert style in ("almond", "slit", "dot", "wide"), f"Unsupported eye style: {style}"
        meta = self.el_meta[cube_name]
        bmat = base_mat or meta["face_mats"].get(face, meta["mat"])
        imat = iris_mat if iris_mat is not None else eye_mat

        auto_w, auto_h = self._face_size(meta, face)
        fw = int(w) if w is not None else auto_w
        fh = int(h) if h is not None else auto_h
        if face not in meta["charts"] and face not in meta["stencils"]:
            meta["face_sizes"][face] = (fw, fh)
            meta["face_mats"][face] = bmat

        default_dims = {
            "almond": (4 if fw >= 11 else (3 if fw >= 8 else 2), 3 if fh >= 7 else 2),
            "wide": (4 if fw >= 11 else (3 if fw >= 8 else 2), 4 if fh >= 8 else (3 if fh >= 6 else 2)),
            "slit": (4 if fw >= 11 else (3 if fw >= 8 else 2), 3 if fh >= 7 else 2),
            "dot": (2, 3 if fh >= 7 else 2),
        }
        def_ew, def_eh = default_dims[style]
        ew = max(2, int(eye_w) if eye_w is not None else def_ew)
        eh = max(2, int(eye_h) if eye_h is not None else def_eh)
        ey = int(eye_y) if eye_y is not None else max(1, (fh - eh) // 2)
        lx = int(left_x) if left_x is not None else max(1, (fw // 2 - ew) // 2)
        rx = int(right_x) if right_x is not None else min(fw - ew - 1, fw - lx - ew)
        if rx < lx + ew:
            lx = max(0, (fw - 2 * ew - 1) // 2)
            rx = min(fw - ew, lx + ew + max(1, fw - 2 * ew - 2 * lx))

        rows = [["."] * fw for _ in range(fh)]

        def _put(yy: int, xx: int, tok: str) -> None:
            if 0 <= yy < fh and 0 <= xx < fw:
                rows[yy][xx] = tok

        for side_idx, ex in enumerate((lx, rx)):
            is_left = side_idx == 0
            # Dark winged upper-lash / brow frame (mirrored outer wing, >=2px connected!)
            if ey - 1 >= 0:
                if ew >= 4:
                    lash_xs = range(ex, ex + ew - 1) if is_left else range(ex + 1, ex + ew)
                else:
                    lash_xs = range(ex, ex + ew)
                for xx in lash_xs:
                    _put(ey - 1, xx, "W")

            if style == "dot" or (ew == 2 and eh == 2):
                for dx in range(ew):
                    _put(ey, ex + dx, "G" if dx < 2 else "P")
                if eh >= 3:
                    for dx in range(ew):
                        _put(ey + 1, ex + dx, "P")
                    for dx in range(ew):
                        _put(ey + eh - 1, ex + dx, "J")
                else:
                    for dx in range(ew):
                        _put(ey + 1, ex + dx, "J")
            elif style == "wide" and ew >= 4 and eh >= 4:
                for dy in range(eh):
                    for dx in range(ew):
                        if dy == 0 and dx <= 1:
                            tok = "G"
                        elif dy <= 1:
                            tok = "P"  # 2x2+ deep pupil
                        elif dy == 2 and dx <= 1:
                            tok = "I"  # mid iris
                        else:
                            tok = "J"  # glowing lower iris crescent
                        _put(ey + dy, ex + dx, tok)
            elif style == "slit" and ew >= 3 and eh >= 3:
                mid_c = min(ew - 1, max(1, ew // 2))
                for dy in range(eh):
                    for dx in range(ew):
                        if dy == 0 and dx <= 1:
                            tok = "G"  # 2x1 upper-left catchlight
                        elif dx == mid_c or (dy == 1 and dx == mid_c - 1 and ew >= 4):
                            tok = "P"  # vertical slit pupil
                        elif dx > mid_c:
                            tok = "I"  # outer iris column (1x3 vertical)
                        else:
                            tok = "J"  # inner-lower glowing iris L-cluster
                        _put(ey + dy, ex + dx, tok)
            else:
                # Expressive Cobblemon "almond" (and compact 3x2 / 3x3 / 4x3 variants)
                if eh == 2:
                    for dx in range(ew):
                        _put(ey, ex + dx, "G" if dx <= 1 else "P")
                        _put(ey + 1, ex + dx, "J" if dx < max(2, ew - 1) else "P")
                elif ew == 3:
                    for dy in range(eh):
                        for dx in range(3):
                            if dy == 0:
                                tok = "G" if dx <= 1 else "P"
                            elif dy < eh - 1:
                                tok = "I" if dx == 0 else "P"
                            else:
                                tok = "I" if dx == 0 else "J"
                            _put(ey + dy, ex + dx, tok)
                else:
                    for dy in range(eh):
                        for dx in range(ew):
                            if dy == 0:
                                tok = "G" if dx <= 1 else "P"
                            elif dy == eh - 1:
                                if dx == (0 if is_left else ew - 1):
                                    continue
                                tok = "J"
                            else:
                                tok = "I" if dx == (ew - 1 if is_left else 0) and eh >= 4 else "P"
                            _put(ey + dy, ex + dx, tok)

        cmap: dict[str, tuple[Any, ...] | None] = {
            "W": (bmat, int(np.clip(brow_tone, 0, 5))),
            "P": (imat, 0, 129),
            "I": (imat, 3, 129),
            "J": (imat, 5, 129),
            "G": (imat, 6, 129),
        }

        split = fw // 2
        self.paint_eye_pair(cube_name, face, ["".join(row[:split]) for row in rows],
                            ["".join(row[split:]) for row in rows], ((0, 0), (split, 0)), cmap)
        meta["eye_masks"][face] = np.isin(np.array(rows), list("PIJG"))

    def recessed_eye_cavity(
        self,
        group: str,
        name_prefix: str,
        center: tuple[float, float, float],
        width: float,
        height: float,
        depth: float,
        wall_mat: str,
        brow_mat: str,
        eye_mat: str = "soul_crystal",
        moat_mat: str = "enamel_moat",
        facing: str = "south",
        *,
        brow_angle: float = 8.0,
        host: str | None = None,
        chart_size: tuple[int, int] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Create an authentic MC Dungeons inward-recessed eye socket (`0.4-0.8 BB` deep).

        Builds 5 mortised, non-coplanar cuboids (`backplate`, overhanging pitched `brow`,
        proud `sill`, `cheek_L`, `cheek_R`) with glowing inner eyes wrapped in a strict
        `>= 1px` `enamel_moat` (`emissive_metal_bleed == 0`, `coplanar_zfight_pairs == 0`).
        """
        assert group in self.groups, f"Unknown group: {group}"
        assert facing in ("south", "north", "east", "west"), f"Unsupported cavity facing: {facing}"
        W = max(3.6, float(width))
        H = max(2.2, float(height))
        D = max(0.4, min(1.2, float(depth)))
        cx, cy, cz = [float(v) for v in center]

        # Basis in world space: u_vec = lateral right across face, f_vec = outward facing normal
        basis = {
            "south": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), (8.0, 0.0, 0.0)),
            "north": (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), (-8.0, 0.0, 0.0)),
            "east": (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]), (0.0, 0.0, -8.0)),
            "west": (np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0]), (0.0, 0.0, 8.0)),
        }
        u_vec, f_vec, brow_rot = basis[facing]
        brow_rot = tuple(angle * brow_angle / 8.0 for angle in brow_rot)
        c_base = np.array([cx, cy, cz], dtype=np.float64)
        along_z = facing in ("south", "north")

        def _make_part(
            suffix: str,
            u_mid: float,
            y_mid: float,
            f_mid: float,
            w_lat: float,
            h_vert: float,
            d_fwd: float,
            mat: str,
            rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        ) -> dict[str, Any]:
            pos = c_base + u_mid * u_vec + (y_mid - cy) * np.array([0.0, 1.0, 0.0]) + f_mid * f_vec
            sz = (w_lat, h_vert, d_fwd) if along_z else (d_fwd, h_vert, w_lat)
            return self.cube(group, f"{name_prefix}_{suffix}", tuple(pos.tolist()), sz, mat, rot=rot)

        # Stepped cross-axis insets (0.04 / 0.06 / 0.08 / 0.14 BB) guarantee 0 coplanar Z-fight pairs!
        back_thick = max(0.85, D + 0.35)
        bp_w, bp_h = W - 0.16, H - 0.16
        # Reserve a one-texel moat while keeping both irises inside the cheek opening.
        pw, ph = chart_size or auto_uv_size(bp_w, bp_h, max(self.ppu, 12 / bp_w, 6 / bp_h))
        if pw < 10 or ph < 5:
            raise ValueError("An eye cavity chart needs at least 10 x 5 texels")
        if host is not None:
            c_host = self._cube_world_obb(self.el_meta[host]["el"])
            half = np.array((bp_w, bp_h, back_thick) if along_z else (back_thick, bp_h, bp_w)) / 2
            socket = (c_base - (D + back_thick * 0.5) * f_vec, np.eye(3), half)
            if not _obb_overlap_sat(c_host, socket, tol=0.0):
                raise ValueError(f"Eye backplate is detached from {host}")
        backplate = _make_part("backplate", 0.0, cy, -(D + back_thick * 0.5), bp_w, bp_h, back_thick, wall_mat)

        pillar_w = max(0.65, min(1.45, W * 0.19))
        cheek_d = D + 0.28
        cheek_h = H - 0.08
        u_off = W * 0.5 - pillar_w * 0.5
        cheek_l = _make_part("cheek_L", -u_off, cy, -cheek_d * 0.5, pillar_w, cheek_h, cheek_d, wall_mat)
        cheek_r = _make_part("cheek_R", u_off, cy, -cheek_d * 0.5, pillar_w, cheek_h, cheek_d, wall_mat)

        sill_h = max(0.50, min(1.05, H * 0.23))
        sill_d = D + 0.30
        sill_y = cy - H * 0.5 + sill_h * 0.5
        sill = _make_part("sill", 0.0, sill_y, 0.08 - sill_d * 0.5, W + 0.12, sill_h, sill_d, brow_mat)

        brow_h = max(0.60, min(1.20, H * 0.27))
        brow_d = D + 0.54
        brow_y = cy + H * 0.5 - brow_h * 0.35
        brow = _make_part("brow", 0.0, brow_y, 0.36 - brow_d * 0.5, W + 0.28, brow_h, brow_d, brow_mat, rot=brow_rot)

        grid = np.full((ph, pw), "W")
        ew = min(5, max(3, pw // 4))
        ey = (ph - 3) // 2
        left = max(1, (pw - 2 * ew - 2) // 2)
        shapes = {
            3: ("CCB", "BBB", "SSS"),
            4: ("CCBS", "BBBS", "SSAA"),
            5: ("CCBBS", "BBBSS", "SSAAA"),
        }
        for ex in (left, pw - left - ew):
            for y, row in enumerate(shapes[ew]):
                grid[ey + y, ex:ex + ew] = list(row)
        eyes = grid != "W"
        locked = _dilate4(eyes)
        grid[locked & ~eyes] = "M"

        cmap: dict[str, tuple[Any, ...] | None] = {
            "W": (wall_mat, 2, 126),
            "M": (moat_mat, 0, 120),
            "A": (eye_mat, 2, 127),
            "S": (eye_mat, 3, 129),
            "B": (eye_mat, 5, 131),
            "C": (eye_mat, 6, 132),
        }

        self.set_chart(backplate["name"], facing, ["".join(row) for row in grid], cmap, protect_mask=locked)
        self.el_meta[backplate["name"]]["eye_masks"][facing] = eyes
        return {
            "backplate": backplate,
            "brow": brow,
            "sill": sill,
            "cheek_L": cheek_l,
            "cheek_R": cheek_r,
        }

    def recessed_rune_socket(
        self,
        group: str,
        name_prefix: str,
        center: tuple[float, float, float],
        width: float,
        height: float,
        depth: float = 0.55,
        wall_mat: str = "dungeon_ashlar",
        crystal_mat: str = "soul_crystal",
        moat_mat: str = "enamel_moat",
        facing: str = "south",
    ) -> dict[str, dict[str, Any]]:
        """Create an inward-recessed rune socket with a stepped crystal core.

        Builds 5 mortised, non-coplanar stone/iron socket walls (`backplate`, `top_lip`, `bot_lip`,
        `side_L`, `side_R`) housing a flush diamond-ramped `crystal_mat` core wrapped in `1px` `enamel_moat`
        (`emissive_metal_bleed == 0`, `coplanar_zfight_pairs == 0`).
        """
        assert group in self.groups, f"Unknown group: {group}"
        assert facing in ("south", "north", "east", "west"), f"Unsupported socket facing: {facing}"
        W = max(2.6, float(width))
        H = max(2.6, float(height))
        D = max(0.50, min(1.20, float(depth)))
        cx, cy, cz = [float(v) for v in center]

        basis = {
            "south": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            "north": (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])),
            "east": (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])),
            "west": (np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])),
        }
        u_vec, f_vec = basis[facing]
        c_base = np.array([cx, cy, cz], dtype=np.float64)
        along_z = facing in ("south", "north")

        def _part(suffix: str, u_m: float, y_m: float, f_m: float, wl: float, hv: float, df: float, m: str) -> dict[str, Any]:
            pos = c_base + u_m * u_vec + (y_m - cy) * np.array([0.0, 1.0, 0.0]) + f_m * f_vec
            sz = (wl, hv, df) if along_z else (df, hv, wl)
            return self.cube(group, f"{name_prefix}_{suffix}", tuple(pos.tolist()), sz, m)

        back_t = max(0.80, D + 0.30)
        bp_w, bp_h = W - 0.16, H - 0.16
        backplate = _part("backplate", 0.0, cy, -(D + back_t * 0.5), bp_w, bp_h, back_t, wall_mat)

        rim_w = max(0.50, min(1.10, W * 0.22))
        rim_h = max(0.50, min(1.10, H * 0.22))
        side_d = D + 0.26
        u_off = W * 0.5 - rim_w * 0.5
        side_l = _part("side_L", -u_off, cy, -side_d * 0.5, rim_w, H - 0.08, side_d, wall_mat)
        side_r = _part("side_R", u_off, cy, -side_d * 0.5, rim_w, H - 0.08, side_d, wall_mat)
        top_lip = _part("top_lip", 0.0, cy + H * 0.5 - rim_h * 0.5, 0.08 - (D + 0.38) * 0.5, W + 0.12, rim_h, D + 0.38, wall_mat)
        bot_lip = _part("bot_lip", 0.0, cy - H * 0.5 + rim_h * 0.5, 0.04 - (D + 0.22) * 0.5, W + 0.06, rim_h, D + 0.22, wall_mat)

        pw0, ph0 = auto_uv_size(bp_w, bp_h, max(self.ppu, 2.4))
        pw, ph = max(pw0 + pw0 % 2, 10), max(ph0 + ph0 % 2, 10)
        yy, xx = np.indices((ph, pw))
        # Shape the socket in two-pixel steps. The moat remains connected
        # even at the smallest size, where a one-pixel diagonal would fragment.
        dx = np.abs(xx - (pw - 1) / 2).astype(int)
        dy = np.abs(yy - (ph - 1) / 2).astype(int)
        ring = (dx + 1) // 2 + (dy + 1) // 2
        radius = max(1, (min(pw, ph) - 4) // 4)
        grid = np.full((ph, pw), "W")
        core = ring <= radius
        grid[core] = "2"
        grid[core & (dx + dy < radius * 2)] = "4"
        # The outer tier has two-pixel corners even when the diamond widens.
        grid[core & (dx > 0) & (dy > 0) & (ring == radius)] = "2"
        grid[core & (dx + dy <= radius) & (dy == 0)] = "5"
        if radius > 1:
            grid[core & (dy == 0) & (dx >= radius * 2 - 1)] = "2"
        grid[(dx == 0) & (dy == 0)] = "6"

        cmap: dict[str, tuple[Any, ...] | None] = {
            "W": (wall_mat, 2, 125),
            "M": (moat_mat, 0, 120),
            "2": (crystal_mat, 2, 126),
            "4": (crystal_mat, 4, 129),
            "5": (crystal_mat, 5, 131),
            "6": (crystal_mat, 6, 133),
        }

        emission = self.atlas.materials[crystal_mat].emissive
        emissive_mask = np.isin(grid, [str(k) for k, rgb in emission.items() if any(rgb)])
        moat = _dilate4(emissive_mask) & ~emissive_mask
        grid[moat] = "M"
        self.set_chart(backplate["name"], facing, ["".join(row) for row in grid], cmap,
                       protect_mask=moat | emissive_mask)
        return {
            "backplate": backplate,
            "top_lip": top_lip,
            "bot_lip": bot_lip,
            "side_L": side_l,
            "side_R": side_r,
        }

    def add_anim(
        self,
        name: str,
        length: float,
        tracks: dict[str, list[tuple[float, tuple[float, float, float]]]],
        loop: str = "loop",
    ) -> None:
        animators: dict[str, Any] = {}
        for gname, kfs in tracks.items():
            assert gname in self.groups, f"Unknown animation group: {gname}"
            guid = self.groups[gname]["uuid"]
            kf_list = []
            for t, (rx, ry, rz) in kfs:
                kf_list.append({
                    "channel": "rotation",
                    "time": r4(t),
                    "interpolation": "linear",
                    "data_points": [{"x": str(r4(rx)), "y": str(r4(ry)), "z": str(r4(rz))}],
                })
            animators[guid] = {"name": gname, "type": "bone", "keyframes": kf_list}
        self.animations.append({
            "uuid": det_uuid(self.asset_name, f"anim.{name}"),
            "name": name,
            "loop": loop,
            "length": r4(length),
            "animators": animators,
        })

    # -----------------------------------------------------------------------
    # Blockbench MCP & Blender MCP Refinement Bridges
    # -----------------------------------------------------------------------
    def export_blockbench_mcp_ops(self, path: Path | str) -> list[dict[str, Any]]:
        """Write an ordered JSON array of Blockbench MCP tool calls for interactive MCP refinement."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        ordered_groups: list[dict[str, Any]] = []

        def _walk_groups(parent_key: str) -> None:
            for gname in self.group_children.get(parent_key, []):
                g = self.groups[gname]
                ordered_groups.append({
                    "name": gname,
                    "uuid": g["uuid"],
                    "parent": None if parent_key == "__root__" else parent_key,
                    "origin": list(g["origin"]),
                    "rotation": list(g["rotation"]),
                })
                _walk_groups(gname)

        _walk_groups("__root__")

        cube_ops: list[dict[str, Any]] = []
        paint_faces: list[dict[str, Any]] = []
        for el in self.elements:
            ename = el["name"]
            meta = self.el_meta[ename]
            cube_ops.append({
                "name": ename,
                "uuid": el["uuid"],
                "group": meta["group"],
                "from": list(el["from"]),
                "to": list(el["to"]),
                "origin": list(el["origin"]),
                "rotation": list(el["rotation"]),
                "material": meta["mat"],
                "face_mats": dict(meta["face_mats"]),
                "cutout_face": meta["cutout_face"],
                "faces": {fn: dict(fd) for fn, fd in el.get("faces", {}).items()},
            })
            for fn, (ch_rows, _, _) in meta["charts"].items():
                paint_faces.append({
                    "cube": ename,
                    "face": fn,
                    "kind": "cutout_chart" if meta["cutout_face"] == fn else "chart",
                    "material": meta["face_mats"].get(fn, meta["mat"]),
                    "uv_size": [len(ch_rows[0]), len(ch_rows)],
                    "uv": el.get("faces", {}).get(fn, {}).get("uv"),
                    "rows": list(ch_rows),
                })
            for fn, (st_rows, _) in meta["stencils"].items():
                paint_faces.append({
                    "cube": ename,
                    "face": fn,
                    "kind": "stencil",
                    "material": meta["face_mats"].get(fn, meta["mat"]),
                    "uv_size": [len(st_rows[0]), len(st_rows)],
                    "uv": el.get("faces", {}).get(fn, {}).get("uv"),
                    "rows": list(st_rows),
                })
            for fn, (layer, protect) in meta["eye_layers"].items():
                paint_faces.append({
                    "cube": ename, "face": fn, "kind": "eye_layer",
                    "uv": el.get("faces", {}).get(fn, {}).get("uv"),
                    "uv_size": list(self._face_size(meta, fn)),
                    "protect_eyes": protect,
                    "pixels": [[x, y, list(chip)] for (x, y), chip in layer.items()],
                })
            for fn in sorted(set(meta["brushes"]) | set(meta["panel_windows"])):
                cb, _ = meta["brushes"].get(fn, (None, None))
                paint_faces.append({
                    "cube": ename,
                    "face": fn,
                    "kind": "brush",
                    "material": meta["face_mats"].get(fn, meta["mat"]),
                    "has_callback": cb is not None,
                    "panel_window": list(meta["panel_windows"][fn]) if fn in meta["panel_windows"] else None,
                    "uv": el.get("faces", {}).get(fn, {}).get("uv"),
                })

        ops: list[dict[str, Any]] = [
            {
                "tool": "blockbench.add_groups",
                "arguments": {
                    "asset_name": self.asset_name,
                    "resolution": {"width": self.tex_w, "height": self.tex_h},
                    "groups": ordered_groups,
                },
            },
            {
                "tool": "blockbench.add_cubes",
                "arguments": {"asset_name": self.asset_name, "cubes": cube_ops},
            },
        ]
        if paint_faces:
            ops.append({
                "tool": "blockbench.paint_faces",
                "arguments": {
                    "asset_name": self.asset_name,
                    "mode": self.atlas.mode,
                    "ppu": self.ppu,
                    "faces": paint_faces,
                },
            })
        for anim in self.animations:
            tracks_out = []
            for guid, tr in anim.get("animators", {}).items():
                kfs_out = []
                for kf in tr.get("keyframes", []):
                    dp = (kf.get("data_points") or [{}])[0]
                    kfs_out.append({
                        "time": float(kf.get("time", 0.0)),
                        "channel": kf.get("channel", "rotation"),
                        "interpolation": kf.get("interpolation", "linear"),
                        "value": [float(dp.get("x", 0.0)), float(dp.get("y", 0.0)), float(dp.get("z", 0.0))],
                    })
                tracks_out.append({"group": tr.get("name"), "uuid": guid, "keyframes": kfs_out})
            ops.append({
                "tool": "blockbench.set_keyframes",
                "arguments": {
                    "name": anim["name"],
                    "loop": anim["loop"],
                    "length": anim["length"],
                    "tracks": tracks_out,
                },
            })

        out_path.write_text(json.dumps(ops, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return ops

    def export_blender_lookdev_spec(self, path: Path | str) -> dict[str, Any]:
        """Write a structured Blender Cycles / Blender MCP lookdev & silhouette verification spec."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        obbs = [self._cube_world_obb(el) for el in self.elements]
        if obbs:
            mins, maxs = [], []
            for c, R, h in obbs:
                ext = np.sum(np.abs(R) * h[None, :], axis=1)
                mins.append(c - ext)
                maxs.append(c + ext)
            bb_min = np.min(np.stack(mins, axis=0), axis=0)
            bb_max = np.max(np.stack(maxs, axis=0), axis=0)
        else:
            bb_min = np.zeros(3, dtype=np.float64)
            bb_max = np.array([16.0, 16.0, 16.0], dtype=np.float64)

        bb_center = 0.5 * (bb_min + bb_max)
        bb_span = bb_max - bb_min
        # BB (+X east, +Y up, +Z south/front) -> Blender (+X, -Y front, +Z up) in meters (16 BB = 1.0 m)
        bl_target = [r4(bb_center[0] / 16.0), r4(-bb_center[2] / 16.0), r4(bb_center[1] / 16.0)]
        span_m = max(0.25, float(np.max(bb_span)) / 16.0)

        def _cam_entry(cname: str, azim: float, elev: float, dist_mult: float) -> dict[str, Any]:
            az = math.radians(azim)
            el_r = math.radians(elev)
            dist = span_m * dist_mult
            loc = [
                r4(bl_target[0] + dist * math.cos(el_r) * math.sin(az)),
                r4(bl_target[1] - dist * math.cos(el_r) * math.cos(az)),
                r4(bl_target[2] + dist * math.sin(el_r)),
            ]
            return {
                "name": cname,
                "azimuth_deg": azim,
                "elevation_deg": elev,
                "distance_m": r4(dist),
                "lens_mm": 55.0,
                "location_m": loc,
                "target_m": bl_target,
            }

        used_mats: set[str] = set()
        cutout_count = 0
        focal_faces = 0
        sym_l = 0
        for el in self.elements:
            meta = self.el_meta[el["name"]]
            if meta["cutout_face"] is not None:
                cutout_count += 1
            else:
                used_mats.add(meta["mat"])
                used_mats.update(meta["face_mats"].values())
            for _, cmap, _ in meta["charts"].values():
                for sp in cmap.values():
                    if sp is not None:
                        used_mats.add(str(sp[0]))
            focal_faces += len(set(meta["charts"]) | set(meta["stencils"]) | set(meta["brushes"]) | set(meta["eye_layers"]))
            if el["name"].endswith("_L"):
                sym_l += 1

        mat_targets: dict[str, Any] = {}
        for mname in sorted(used_mats):
            if mname not in self.atlas.materials:
                continue
            sp = self.atlas.materials[mname]
            mat_targets[mname] = {
                "style": sp.style,
                "roughness_uint8": list(sp.roughness),
                "roughness_linear": [r4(sp.roughness[0] / 255.0), r4(sp.roughness[1] / 255.0)],
                "metallic_uint8": list(sp.metallic),
                "metallic_linear": [r4(sp.metallic[0] / 255.0), r4(sp.metallic[1] / 255.0)],
                "height_uint8": list(sp.height),
                "is_emissive": bool(sp.emissive),
                "requires_enamel_moat": bool(sp.emissive),
            }

        spec = {
            "schema_version": "mc3d_craft.v3.6.blender_lookdev",
            "asset_name": self.asset_name,
            "texture_mode": self.atlas.mode,
            "atlas_resolution": [self.tex_w, self.tex_h],
            "ppu": self.ppu,
            "bounds": {
                "bbox_min_bb": [r4(v) for v in bb_min.tolist()],
                "bbox_max_bb": [r4(v) for v in bb_max.tolist()],
                "span_bb": [r4(v) for v in bb_span.tolist()],
                "min_y_bb": r4(float(bb_min[1])),
                "blender_target_m": bl_target,
                "blender_max_span_m": r4(span_m),
            },
            "render_settings": {
                "engine": "CYCLES",
                "view_transform": "AgX",
                "texture_interpolation": "Closest",
                "polygon_shading": "FLAT",
                "alpha_clip_threshold": 0.5,
                "normal_space": "TANGENT_OPENGL_PLUS_Y",
                "studio_world_rgb": [0.045, 0.052, 0.068],
                "studio_world_strength": 0.55,
            },
            "cameras": [
                _cam_entry("Cam_Hero34", 34.0, 20.0, 2.25),
                _cam_entry("Cam_Front", 0.0, 6.0, 2.35),
                _cam_entry("Cam_Side", 90.0, 6.0, 2.35),
                _cam_entry("Cam_Back", 180.0, 14.0, 2.35),
                _cam_entry("Cam_Top34", 142.0, 44.0, 2.35),
            ],
            "material_calibration": mat_targets,
            "silhouette_anchor_checks": {
                "cubes": len(self.elements),
                "groups": len(self.groups),
                "cutout_planes": cutout_count,
                "focal_art_faces": focal_faces,
                "mirrored_left_parts": sym_l,
                "animation_clips": [a["name"] for a in self.animations],
                "qa_gates": [
                    "100% Shade Flat + Closest pixel filtering (zero blurry texels)",
                    "Ground contact abs(min_y_bb) <= 0.08 BB and zero floating cuboids",
                    "Eyes 100% flush or inward-recessed (zero protruding cheek/eye boxes)",
                    "Crisp conductor (M>=166) vs dielectric (M=0) separation with 1px enamel_moat around emissives",
                    "Readable 3/4, Front, Side, and Top-3/4 silhouette negative space without magenta missing textures",
                ],
            },
        }
        out_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return spec

    @staticmethod
    def _cube_world_obb(el: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fr = np.array(el["from"], dtype=np.float64)
        to = np.array(el["to"], dtype=np.float64)
        orig = np.array(el.get("origin", (0, 0, 0)), dtype=np.float64)
        M = euler_zyx_mat(el.get("rotation", (0, 0, 0)))
        loc_c = 0.5 * (fr + to)
        loc_h = 0.5 * np.abs(to - fr)
        return M @ (loc_c - orig) + orig, M, loc_h

    @staticmethod
    def _project_face_world(
        el: dict[str, Any], fn: str, w: int, h: int
    ) -> tuple[np.ndarray, np.ndarray]:
        fr = el["from"]
        to = el["to"]
        orig = np.array(el.get("origin", (0, 0, 0)), dtype=np.float64)
        M = euler_zyx_mat(el.get("rotation", (0, 0, 0)))
        quad = FACE_QUADS[fn]
        pts = np.array([
            M @ (np.array([fr[0] if ix == 0 else to[0], fr[1] if iy == 0 else to[1], fr[2] if iz == 0 else to[2]]) - orig) + orig
            for ix, iy, iz in quad
        ], dtype=np.float64)
        p0, p1, p2, p3 = pts
        u_vec = p1 - p0
        v_vec = p3 - p0
        n_vec = np.cross(v_vec, u_vec)
        n_len = float(np.linalg.norm(n_vec))
        n_vec = (n_vec / n_len) if n_len > 1e-8 else np.array([0.0, 1.0, 0.0])
        cube_c = M @ (0.5 * (np.array(fr, dtype=np.float64) + np.array(to, dtype=np.float64)) - orig) + orig
        face_c = 0.25 * (p0 + p1 + p2 + p3)
        if float(np.dot(n_vec, face_c - cube_c)) < -1e-6:
            n_vec = -n_vec
        us = (np.arange(w, dtype=np.float64) + 0.5) / w
        vs = (np.arange(h, dtype=np.float64) + 0.5) / h
        grid = p0[None, None, :] + us[None, :, None] * u_vec[None, None, :] + vs[:, None, None] * v_vec[None, None, :]
        return grid, n_vec

    def _contact_ao_mask(
        self,
        el_idx: int,
        pts_world: np.ndarray,
        obbs: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        margin: float = 0.22,
    ) -> np.ndarray:
        h, w, _ = pts_world.shape
        ao = np.zeros((h, w), dtype=bool)
        if len(obbs) <= 1:
            return ao
        flat = pts_world.reshape(-1, 3)
        fmin, fmax = flat.min(axis=0) - margin, flat.max(axis=0) + margin
        src_mat = self.el_meta[self.elements[el_idx]["name"]]["mat"]
        for j, (cj, Rj, hj) in enumerate(obbs):
            if j == el_idx:
                continue
            # Never blotch same-material volumetric sculpt sub-blocks (sunk slopes, twisted seg plumes, spine spans)!
            if self.el_meta[self.elements[j]["name"]]["mat"] == src_mat:
                continue
            rad = float(np.linalg.norm(hj)) + margin
            if (cj + rad < fmin).any() or (cj - rad > fmax).any():
                continue
            loc = (flat - cj[None, :]) @ Rj
            inside = np.all(np.abs(loc) <= (hj[None, :] + margin), axis=1)
            if inside.any():
                ao |= inside.reshape(h, w)
        return ao

    def _build_outliner(self) -> list[Any]:
        def build_node(gname: str) -> dict[str, Any]:
            g = self.groups[gname]
            children: list[Any] = list(g["children"])
            for sub in self.group_children.get(gname, []):
                children.append(build_node(sub))
            return {
                "name": g["name"],
                "origin": g["origin"],
                "rotation": g["rotation"],
                "uuid": g["uuid"],
                "export": True,
                "visibility": True,
                "isOpen": True,
                "children": children,
            }
        return [build_node(g) for g in self.group_children["__root__"]]

    def build(self, out_dir: Path | str, mode: str = "labpbr_6ch") -> dict[str, Any]:
        """Pack the atlas and report final cleaner changes relative to authored keys.

        Counts are per face texel (no padding). Coordinates are local (x, y)
        in atlas row order. Protection covers focal pigment and physical channels.
        """
        out_dir = Path(out_dir)
        tex_dir = out_dir / "Textures"
        tex_dir.mkdir(parents=True, exist_ok=True)
        self.atlas.mode = mode
        if self.atlas._lut_dirty:
            self.atlas._rebuild_luts()

        obbs = [self._cube_world_obb(el) for el in self.elements]
        all_y = []
        for c, R, h in obbs:
            ext_y = float(np.sum(np.abs(R[1, :]) * h))
            all_y.extend([c[1] - ext_y, c[1] + ext_y])
        y_bounds = (min(all_y) if all_y else 0.0, max(all_y) if all_y else 24.0)

        face_jobs: list[dict[str, Any]] = []
        for idx, el in enumerate(self.elements):
            meta = self.el_meta[el["name"]]
            dims = [abs(el["to"][k] - el["from"][k]) for k in range(3)]
            cface = meta["cutout_face"]
            faces_to_pack = (cface,) if cface is not None else FACES
            for fn in faces_to_pack:
                pw, ph = self._face_size(meta, fn)
                face_jobs.append({
                    "el_idx": idx,
                    "el": el,
                    "meta": meta,
                    "fn": fn,
                    "w": pw,
                    "h": ph,
                    "cutout": cface is not None,
                })

        face_jobs.sort(key=lambda j: (-j["h"], -j["w"], j["el"]["name"], j["fn"]))
        pad = 2
        cx, cy, row_h = pad, pad, 0
        for job in face_jobs:
            pw, ph = job["w"], job["h"]
            if cx + pw + pad > self.tex_w:
                cx = pad
                cy += row_h + 2 * pad
                row_h = 0
            if cy + ph + pad > self.tex_h:
                raise RuntimeError(
                    f"Atlas {self.tex_w}x{self.tex_h} overflow on {job['el']['name']}.{job['fn']} ({pw}x{ph})"
                )
            job["uv"] = [cx, cy, cx + pw, cy + ph]
            cx += pw + 2 * pad
            row_h = max(row_h, ph)

        W, H = self.tex_w, self.tex_h
        gutter_rgb = (24, 26, 32)
        alb_img = np.zeros((H, W, 4), dtype=np.uint8)
        alb_img[:, :, :3] = gutter_rgb
        alb_img[:, :, 3] = 255
        if mode == "labpbr_6ch":
            nrm_img = np.zeros((H, W, 3), dtype=np.uint8)
            nrm_img[:, :] = (128, 128, 255)
            rgh_img = np.full((H, W), 210, dtype=np.uint8)
            met_img = np.zeros((H, W), dtype=np.uint8)
            hgt_img = np.full((H, W), 128, dtype=np.uint8)
            emi_img = np.zeros((H, W, 3), dtype=np.uint8)

        changed_count = changed_focal = texel_count = 0
        changed_faces = {}
        protected = np.zeros((H, W), dtype=bool)
        for job in face_jobs:
            el = job["el"]
            meta = job["meta"]
            fn = job["fn"]
            pw, ph = job["w"], job["h"]
            x0, y0, x1, y1 = job["uv"]
            protected[y0:y1, x0:x1] = True

            eye_layer, protect_eyes = meta["eye_layers"].get(fn, (None, True))
            options = dict(eye_layer=eye_layer, protect_eyes=protect_eyes,
                           protect_mask=meta["protect_masks"].get(fn))
            if fn in meta["charts"]:
                ch_rows, cmap, do_clean = meta["charts"][fn]
                tile = self.atlas.paint_chart_tile(ch_rows, cmap, clean=do_clean, **options)
            else:
                pts_w, n_w = self._project_face_world(el, fn, pw, ph)
                ao_m = self._contact_ao_mask(job["el_idx"], pts_w, obbs)
                fmat = meta["face_mats"].get(fn, meta["mat"])
                st = meta["stencils"].get(fn)
                brush_cb, bseed = meta["brushes"].get(fn, (None, None))
                pwin = meta["panel_windows"].get(fn)
                if bseed is not None:
                    fseed = int(bseed)
                elif pwin is not None:
                    fseed = det_seed(self.asset_name, "panel", fmat, fn, pwin[2], pwin[3])
                else:
                    fseed = det_seed(self.asset_name, el["name"], fn, job["el_idx"])
                tile = self.atlas.paint_face_tile(
                    fmat, pw, ph, pts_w, n_w, ao_m, y_bounds,
                    seed=fseed,
                    bounce_mat=meta["bounce_mat"],
                    stencil=st,
                    brush_cb=brush_cb,
                    panel_window=pwin,
                    role=meta["role"],
                    **meta["brush_options"].get(fn, {}),
                    **options,
                )

            texel_count += tile.keys.size
            changed_count += tile.changed_key_count
            changed_focal += tile.changed_focal_mask_count
            if tile.changed_key_count:
                changed_faces[f"{el['name']}.{fn}"] = tile.changed_xy
            rgb = self.atlas.lut_alb[tile.keys]
            if job["cutout"]:
                trans = tile.alpha < 128
                bg_tile = np.zeros_like(rgb)
                bg_tile[:, :] = gutter_rgb
                rgba = np.dstack([np.where(trans[..., None], bg_tile, rgb), np.where(trans, 0, 255).astype(np.uint8)])
                alb_img[y0:y1, x0:x1] = rgba
            else:
                rgba = np.dstack([rgb, np.full((ph, pw), 255, dtype=np.uint8)])
                alb_img[y0 - pad : y1 + pad, x0 - pad : x1 + pad] = np.pad(
                    rgba, ((pad, pad), (pad, pad), (0, 0)), mode="edge"
                )

            if mode == "labpbr_6ch":
                r_tile = tile.roughness
                m_tile = tile.metallic
                h_tile = tile.height
                e_tile = tile.emissive
                if job["cutout"]:
                    trans = tile.alpha < 128
                    h_tile = np.where(trans, 128, h_tile).astype(np.uint8)
                    r_tile = np.where(trans, 210, r_tile).astype(np.uint8)
                    m_tile = np.where(trans, 0, m_tile).astype(np.uint8)
                    e_tile = np.where(trans[..., None], 0, e_tile).astype(np.uint8)
                n_tile = tile_normals(h_tile)
                if job["cutout"]:
                    rgh_img[y0:y1, x0:x1] = r_tile
                    met_img[y0:y1, x0:x1] = m_tile
                    hgt_img[y0:y1, x0:x1] = h_tile
                    nrm_img[y0:y1, x0:x1] = n_tile
                    emi_img[y0:y1, x0:x1] = e_tile
                else:
                    rgh_img[y0 - pad : y1 + pad, x0 - pad : x1 + pad] = np.pad(r_tile, ((pad, pad), (pad, pad)), mode="edge")
                    met_img[y0 - pad : y1 + pad, x0 - pad : x1 + pad] = np.pad(m_tile, ((pad, pad), (pad, pad)), mode="edge")
                    hgt_img[y0 - pad : y1 + pad, x0 - pad : x1 + pad] = np.pad(h_tile, ((pad, pad), (pad, pad)), mode="edge")
                    nrm_img[y0 - pad : y1 + pad, x0 - pad : x1 + pad] = np.pad(n_tile, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
                    emi_img[y0 - pad : y1 + pad, x0 - pad : x1 + pad] = np.pad(e_tile, ((pad, pad), (pad, pad), (0, 0)), mode="edge")

            el["faces"][fn] = {"uv": job["uv"], "texture": 0}
            if eye_layer or tile.artist_pigment or fn in meta["charts"] or fn in meta["stencils"]:
                el["faces"][fn]["mc3d_art"] = True

        def _clean_gutter(arr: np.ndarray) -> None:
            for _ in range(6):
                key_img = _rgb_key(arr[:, :, :3]) if arr.ndim == 3 else arr
                chk = _checker(key_img)
                if not chk.any():
                    break
                for y, x in zip(*np.nonzero(chk)):
                    for j, i in ((y, x), (y + 1, x + 1), (y, x + 1), (y + 1, x)):
                        if not protected[j, i]:
                            arr[j, i] = arr[j, 2 * x + 1 - i]

        _clean_gutter(alb_img)
        save_png(tex_dir / "albedo.png", alb_img, is_srgb=True)
        tex_entries = [
            {
                "name": "albedo.png",
                "id": "0",
                "uuid": det_uuid(self.asset_name, "tex.albedo"),
                "path": "Textures/albedo.png",
                "width": W,
                "height": H,
                "uv_width": W,
                "uv_height": H,
                "visible": True,
                "internal": False,
            }
        ]
        if mode == "labpbr_6ch":
            for arr in (nrm_img, rgh_img, met_img, hgt_img, emi_img):
                _clean_gutter(arr)
            save_png(tex_dir / "normal.png", nrm_img, is_srgb=False)
            save_png(tex_dir / "roughness.png", rgh_img, is_srgb=False)
            save_png(tex_dir / "metallic.png", met_img, is_srgb=False)
            save_png(tex_dir / "height.png", hgt_img, is_srgb=False)
            save_png(tex_dir / "emissive.png", emi_img, is_srgb=True)

        doc = {
            "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False, "mc3d_version": __version__},
            "name": self.asset_name,
            "resolution": {"width": W, "height": H},
            "elements": self.elements,
            "groups": list(self.groups.values()),
            "outliner": self._build_outliner(),
            "textures": tex_entries,
            "animations": self.animations,
        }
        bb_path = out_dir / f"{self.asset_name}.bbmodel"
        bb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {
            "bbmodel": str(bb_path), "elements": len(self.elements), "groups": len(self.groups), "mode": mode,
            "changed_key_count": changed_count, "changed_key_ratio": changed_count / max(1, texel_count),
            "changed_focal_mask_count": changed_focal, "changed_face_texels_xy": changed_faces,
        }
