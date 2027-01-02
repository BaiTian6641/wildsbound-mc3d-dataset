#!/usr/bin/env python3
"""Clean-room 16x16 / 32x32 Palette-Indexed Pixel Matrix Compiler & Decompiler (Apache-2.0).

Designed for Wildsbound MC-3D v4.4 (`mc_pixel_grid.py` v1.0.0) & `mc-pixel-world` interop.
Eliminates muddy procedural PIL geometry/ellipse blobs by forcing explicit
pixel-by-pixel 2D spatial grids with hard binary alpha and crisp palettes.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

__version__ = "1.0.0"

HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")
SYMBOLS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@$&*+=~"


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    s = h.strip().lstrip("#")
    if len(s) != 6 or not HEX_RE.match(s):
        raise ValueError(f"Invalid hex color: {h!r}")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _rgb_to_hex(rgb: Sequence[int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def rgb_to_oklab(r: int, g: int, b: int) -> tuple[float, float, float]:
    """Convert sRGB 0..255 to OKLab (L, a, b) for perceptual palette checks."""
    def lin(c: int) -> float:
        x = c / 255.0
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    rl, gl, bl = lin(r), lin(g), lin(b)
    l = 0.4122214708 * rl + 0.5363325363 * gl + 0.0514459929 * bl
    m = 0.2119034982 * rl + 0.6806995451 * gl + 0.1073969566 * bl
    s = 0.0883024619 * rl + 0.2817188376 * gl + 0.6299787005 * bl
    l_ = math.copysign(abs(l) ** (1.0 / 3.0), l)
    m_ = math.copysign(abs(m) ** (1.0 / 3.0), m)
    s_ = math.copysign(abs(s) ** (1.0 / 3.0), s)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    bv = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return (L, a, bv)


def _connected_components(mask: np.ndarray) -> list[int]:
    h, w = mask.shape
    vis = np.zeros_like(mask, dtype=bool)
    sizes: list[int] = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or vis[y, x]:
                continue
            stack = [(y, x)]
            vis[y, x] = True
            cnt = 0
            while stack:
                cy, cx = stack.pop()
                cnt += 1
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                            vis[ny, nx] = True
                            stack.append((ny, nx))
            sizes.append(cnt)
    return sorted(sizes, reverse=True)


def compile_pixel_matrix(
    palette: dict[str, str],
    rows: Sequence[str],
    out_png: Path | None = None,
    expected_size: int | None = None,
    transparent_char: str = ".",
) -> tuple[Image.Image, dict[str, Any]]:
    """Compile a strict palette-indexed ASCII pixel matrix into a hard-Alpha RGBA PNG.

    Returns `(PIL.Image, audit_dict)` checking strictly technical/hygiene invariants:
      - Exact square dimensions (`16x16` or `32x32` or `expected_size`)
      - All characters declared in `palette` (or `'.'` transparent)
      - Hard binary alpha (0 or 255), zero `#000000` dead black, zero `#FFFFFF` pure white
      - Cohesive silhouette (zero floating 1-pixel stray specks in transparent space)
      - Palette discipline (`<= 24` opaque colors for 16x16, `<= 32` for 32x32)
    """
    clean_rows = [str(r).replace(" ", "") for r in rows if str(r).strip()]
    if not clean_rows:
        raise ValueError("Empty pixel matrix")
    h = len(clean_rows)
    w = len(clean_rows[0])
    if any(len(r) != w for r in clean_rows):
        raise ValueError(f"Inconsistent row lengths in pixel matrix: {[len(r) for r in clean_rows]}")
    if expected_size is not None and (h != expected_size or w != expected_size):
        raise ValueError(f"Expected {expected_size}x{expected_size} matrix, got {w}x{h}")

    rgb_pal: dict[str, tuple[int, int, int]] = {}
    for k, v in palette.items():
        if k == transparent_char or str(v).lower() in ("transparent", "none", ""):
            continue
        if len(str(k)) != 1:
            raise ValueError(f"Palette key must be 1 char, got {k!r}")
        rgb_pal[str(k)] = _hex_to_rgb(str(v))

    arr = np.zeros((h, w, 4), dtype=np.uint8)
    used_syms: Counter[str] = Counter()
    dead_black = 0
    pure_white = 0
    for y, row in enumerate(clean_rows):
        for x, ch in enumerate(row):
            if ch == transparent_char:
                continue
            if ch not in rgb_pal:
                raise ValueError(f"Undeclared symbol {ch!r} at ({x}, {y})")
            r, g, b = rgb_pal[ch]
            arr[y, x] = (r, g, b, 255)
            used_syms[ch] += 1
            if r == 0 and g == 0 and b == 0:
                dead_black += 1
            if r == 255 and g == 255 and b == 255:
                pure_white += 1

    opaque = arr[:, :, 3] == 255
    opaque_px = int(opaque.sum())
    fill_ratio = opaque_px / float(w * h)
    comps = _connected_components(opaque)
    stray_1px = sum(1 for c in comps if c == 1)

    # Measure OKLab luminance span & chromatic richness
    oklabs = [rgb_to_oklab(*rgb_pal[s]) for s in used_syms]
    l_span = (max(c[0] for c in oklabs) - min(c[0] for c in oklabs)) if len(oklabs) >= 2 else 0.0
    max_chroma = max((math.hypot(c[1], c[2]) for c in oklabs), default=0.0)

    max_pal = 24 if max(w, h) <= 16 else 36
    errors: list[str] = []
    if opaque_px == 0:
        errors.append("empty_transparent_canvas")
    if dead_black > 0:
        errors.append(f"dead_black_px={dead_black}")
    if pure_white > 0:
        errors.append(f"pure_white_px={pure_white}")
    if stray_1px > 0:
        errors.append(f"floating_1px_specks={stray_1px}")
    if len(used_syms) > max_pal:
        errors.append(f"palette_bloated={len(used_syms)}>{max_pal}")
    if len(used_syms) < 3:
        errors.append(f"too_few_shades={len(used_syms)}")
    if fill_ratio < 0.08 or fill_ratio > 0.94:
        errors.append(f"silhouette_fill_extreme={fill_ratio:.3f}")
    if l_span < 0.14:
        errors.append(f"flat_value_span={l_span:.3f}")

    img = Image.fromarray(arr, mode="RGBA")
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_png)

    audit = {
        "ok": len(errors) == 0,
        "width": w,
        "height": h,
        "opaque_px": opaque_px,
        "fill_ratio": round(fill_ratio, 4),
        "unique_colors": len(used_syms),
        "components": comps[:5],
        "floating_1px_specks": stray_1px,
        "dead_black_px": dead_black,
        "pure_white_px": pure_white,
        "oklab_l_span": round(l_span, 4),
        "oklab_max_chroma": round(max_chroma, 4),
        "errors": errors,
    }
    return img, audit


def decompile_png_to_matrix(
    png_path: Path,
    max_colors: int = 20,
    transparent_char: str = ".",
) -> dict[str, Any]:
    """Decompile a crisp 16x16 or 32x32 human gold PNG into a palette + ASCII matrix."""
    im = Image.open(png_path).convert("RGBA")
    w, h = im.size
    arr = np.array(im)
    opaque_mask = arr[:, :, 3] >= 128

    # Count exact RGB colors on opaque pixels
    rgb_counts: Counter[tuple[int, int, int]] = Counter()
    for y in range(h):
        for x in range(w):
            if opaque_mask[y, x]:
                r, g, b = int(arr[y, x, 0]), int(arr[y, x, 1]), int(arr[y, x, 2])
                # Clamp dead pure black/white slightly only if present in legacy textures
                if (r, g, b) == (0, 0, 0):
                    r, g, b = (18, 16, 22)
                elif (r, g, b) == (255, 255, 255):
                    r, g, b = (248, 248, 246)
                rgb_counts[(r, g, b)] += 1

    # Select up to max_colors most representative colors (exact if <= max_colors)
    ranked = [c for c, _ in rgb_counts.most_common()]
    if len(ranked) <= max_colors:
        chosen = ranked
    else:
        # Greedy farthest-in-OKLab + frequency hybrid to preserve accents
        chosen = ranked[: max(4, max_colors // 2)]
        chosen_lab = [rgb_to_oklab(*c) for c in chosen]
        rem = ranked[len(chosen) :]
        while len(chosen) < max_colors and rem:
            best_c = max(
                rem,
                key=lambda c: min(
                    sum((a - b) ** 2 for a, b in zip(rgb_to_oklab(*c), cl)) for cl in chosen_lab
                )
                * (1.0 + 0.15 * math.log1p(rgb_counts[c])),
            )
            chosen.append(best_c)
            chosen_lab.append(rgb_to_oklab(*best_c))
            rem.remove(best_c)

    # Sort chosen colors from dark to bright for clean human-readable palette order
    chosen.sort(key=lambda c: rgb_to_oklab(*c)[0])
    chosen_lab = [rgb_to_oklab(*c) for c in chosen]
    sym_for_color = {c: SYMBOLS[i] for i, c in enumerate(chosen)}
    palette = {SYMBOLS[i]: _rgb_to_hex(c) for i, c in enumerate(chosen)}

    rows: list[str] = []
    for y in range(h):
        chars: list[str] = []
        for x in range(w):
            if not opaque_mask[y, x]:
                chars.append(transparent_char)
            else:
                r, g, b = int(arr[y, x, 0]), int(arr[y, x, 1]), int(arr[y, x, 2])
                if (r, g, b) == (0, 0, 0):
                    r, g, b = (18, 16, 22)
                elif (r, g, b) == (255, 255, 255):
                    r, g, b = (248, 248, 246)
                if (r, g, b) in sym_for_color:
                    chars.append(sym_for_color[(r, g, b)])
                else:
                    lab = rgb_to_oklab(r, g, b)
                    best_i = min(
                        range(len(chosen_lab)),
                        key=lambda i: sum((lab[k] - chosen_lab[i][k]) ** 2 for k in range(3)),
                    )
                    chars.append(SYMBOLS[best_i])
        rows.append("".join(chars))

    _, audit = compile_pixel_matrix(palette, rows, expected_size=w if w == h else None)
    return {
        "width": w,
        "height": h,
        "exact_lossless": len(ranked) <= max_colors,
        "orig_unique_colors": len(ranked),
        "palette": palette,
        "rows": rows,
        "audit": audit,
    }


def to_mc_pixel_world_request(
    item_id: str,
    prompt: str,
    palette: dict[str, str],
    resolution: int = 16,
    asset_type: str = "item_rgba",
    style_anchor: str = "jappa_vanilla",
    outline_mode: str = "sel_out",
    seamless_axes: str = "none",
    light_preset: str = "jappa_top_left",
    structure_map: str = "",
    thinking_budget: str = "balanced_tts",
) -> dict[str, Any]:
    """Emit the standardized `mc-pixel-world` Agent-Callable JSON contract."""
    return {
        "item_id": item_id,
        "resolution": resolution,
        "asset_type": asset_type,
        "style_anchor": style_anchor,
        "outline_mode": outline_mode,
        "seamless_axes": seamless_axes,
        "palette": list(palette.values()),
        "light_preset": light_preset,
        "structure_map": structure_map,
        "outputs": ["albedo", "labpbr_n", "labpbr_s", "lit_preview"],
        "thinking_budget": thinking_budget,
        "prompt": prompt,
    }
