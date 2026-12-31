#!/usr/bin/env python3
"""Deterministic RLVR / GRPO reward verifier (v3 · Dual-Mode Albedo + LabPBR 1.3 + Anti-AI Craft Gates).

Supports both frozen v2.0 texture modes and both Route A (standalone) and Route B (`import mc3d_craft`):
  - `albedo_only`: MC Dungeons / Cobblemon vanilla hand-painted single-Albedo (+ contact AO,
                   hue-shifted non-muddy ramps, hard binary alpha {0,255} on cutout planes,
                   anti-gradient/1D-stripe guard)
  - `labpbr_6ch`:  Wildsbound 6-channel LabPBR 1.3 (`albedo/normal/roughness/metallic/height/emissive`)
                   compiled & verified by `compile_bbmodel.py` + `verify_compiler.py` +
                   sRGB chunk tagging, unit normals, metallic-mud cap, roughness contrast,
                   emissive-into-metal moat isolation, whole-atlas gutter hygiene, and anti-gradient guard.

Topology contract (90% rotated cubes + up to 10-15% hard-alpha cutout planes):
  - Rejects complex arbitrary meshes (`meshes > 0` unless flat cutout plane)
  - Checks cross-part texel-density coherence (`p90_ppu / p10_ppu <= 2.2`)
  - Checks connectivity, grounded `min_y`, non-root `position` track ban, and loop closure.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

VERIFIERS_DIR = Path(__file__).resolve().parent / "verifiers"
CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
LABPBR_TEXTURES = ("albedo.png", "normal.png", "roughness.png", "metallic.png", "height.png", "emissive.png")

FORBIDDEN_CODE_PATTERNS = (
    re.compile(r"\b(?:import\s+subprocess|from\s+subprocess\b|subprocess\.)"),
    re.compile(r"\bos\.system\b"),
    re.compile(r"\bos\.popen\b"),
    re.compile(r"\bshutil\.rmtree\b"),
    re.compile(r"\b(?:import\s+socket|from\s+socket\b|socket\.)"),
    re.compile(r"\b(?:import\s+urllib|from\s+urllib\b)"),
    re.compile(r"\b(?:import\s+requests|from\s+requests\b)"),
    re.compile(r"\bhttp\.client\b"),
)


def extract_python_code(completion: str) -> str | None:
    if not completion:
        return None
    matches = CODE_BLOCK_RE.findall(completion)
    if not matches:
        return None
    return max(matches, key=len).strip()


def _aabb(el: dict[str, Any]) -> tuple[list[float], list[float]]:
    f, t = el["from"], el["to"]
    lo = [min(float(f[i]), float(t[i])) for i in range(3)]
    hi = [max(float(f[i]), float(t[i])) for i in range(3)]
    return lo, hi


def _boxes_overlap_with_margin(a: tuple[list[float], list[float]], b: tuple[list[float], list[float]], margin: float = 0.0) -> bool:
    for i in range(3):
        if a[1][i] + margin < b[0][i] or b[1][i] + margin < a[0][i]:
            return False
    return True


def _has_srgb_chunk(png_path: Path) -> bool:
    data = png_path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return False
    pos = 8
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        if ctype == b"sRGB":
            return True
        if ctype == b"IEND":
            break
        pos += 12 + length
    return False


def _singles_count(rgb: np.ndarray) -> int:
    if rgb.shape[0] < 2 or rgb.shape[1] < 2:
        return 0
    key = (rgb[:, :, 0].astype(np.int32) << 16) | (rgb[:, :, 1].astype(np.int32) << 8) | rgb[:, :, 2].astype(np.int32)
    solo = np.ones(key.shape, bool)
    for axis in (0, 1):
        b, m = key.swapaxes(0, axis), solo.swapaxes(0, axis)
        unlike = b[1:] != b[:-1]
        m[:-1] &= unlike
        m[1:] &= unlike
    return int(solo.sum())


def _checker_count(rgb: np.ndarray) -> int:
    if rgb.shape[0] < 2 or rgb.shape[1] < 2:
        return 0
    key = (rgb[:, :, 0].astype(np.int32) << 16) | (rgb[:, :, 1].astype(np.int32) << 8) | rgb[:, :, 2].astype(np.int32)
    p, q, r, s = key[:-1, :-1], key[:-1, 1:], key[1:, :-1], key[1:, 1:]
    return int(((p == s) & (q == r) & (p != q)).sum())


def _is_linear_ramp(L: np.ndarray) -> bool:
    """True if face luma is a pure 2D affine ramp (continuous R^2 >= 0.90 OR quantized interior >= 88%)."""
    h, w = L.shape
    if float(L.max() - L.min()) < 4.0:
        return False
    yy, xx = np.indices((h, w), dtype=np.float64)
    A = np.stack([yy.ravel(), xx.ravel(), np.ones(h * w, dtype=np.float64)], axis=1)
    yv = L.ravel()
    coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
    ss_res = float(((yv - A @ coef) ** 2).sum())
    ss_tot = float(((yv - yv.mean()) ** 2).sum())
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-8 else 0.0
    if r2 >= 0.90:
        return True

    Li = L[1:-1, 1:-1]
    hi, wi = Li.shape
    if hi >= 4 and wi >= 4:
        yvi = Li.ravel()
        ul = np.unique(np.round(yvi, 2))
        if len(ul) >= 3 and float(yvi.max() - yvi.min()) >= 4.0:
            yyi, xxi = np.indices((hi, wi), dtype=np.float64)
            Ai = np.stack([yyi.ravel(), xxi.ravel(), np.ones(hi * wi, dtype=np.float64)], axis=1)
            ci, *_ = np.linalg.lstsq(Ai, yvi, rcond=None)
            predi = Ai @ ci
            snapped = ul[np.argmin(np.abs(predi[:, None] - ul[None, :]), axis=1)]
            if float((np.abs(snapped - np.round(yvi, 2)) < 0.05).mean()) >= 0.88:
                return True
    return False


def audit_anti_gradient_and_labpbr(
    doc: dict[str, Any], tex_dir: Path, texture_mode: str
) -> tuple[float, dict[str, Any], list[str]]:
    """Anti-gradient/stripe and LabPBR physical-separation penalty gate (prevents Stage-2 GRPO reward hacking)."""
    errs: list[str] = []
    alb = np.array(Image.open(tex_dir / "albedo.png").convert("RGBA"))
    ah, aw = alb.shape[:2]
    res = doc.get("resolution", {"width": aw, "height": ah})
    sx, sy = aw / max(1.0, float(res.get("width", aw))), ah / max(1.0, float(res.get("height", ah)))

    owners = np.zeros((ah, aw), dtype=np.uint16)
    large_faces = linear_ramp_faces = grad_or_stripe = large8_faces = large8_gs = 0
    em_bleed = 0

    chans: dict[str, np.ndarray] = {"albedo": alb}
    if texture_mode == "labpbr_6ch":
        for ch, cmode in (("normal", "RGB"), ("roughness", "L"), ("metallic", "L"), ("height", "L"), ("emissive", "RGB")):
            chans[ch] = np.array(Image.open(tex_dir / f"{ch}.png").convert(cmode))

    for e in doc.get("elements", []):
        if e.get("type", "cube") != "cube":
            continue
        for f in e.get("faces", {}).values():
            if not isinstance(f, dict) or "uv" not in f:
                continue
            u0, v0, u1, v1 = [float(v) for v in f["uv"]]
            x0, x1 = max(0, int(round(min(u0, u1) * sx))), min(aw, int(round(max(u0, u1) * sx)))
            y0, y1 = max(0, int(round(min(v0, v1) * sy))), min(ah, int(round(max(v0, v1) * sy)))
            if x1 <= x0 or y1 <= y0:
                continue
            owners[y0:y1, x0:x1] += 1
            p_alb = alb[y0:y1, x0:x1]
            ph, pw = p_alb.shape[:2]
            if (p_alb[:, :, 3] == 255).all() and ph >= 6 and pw >= 6:
                large_faces += 1
                rgb = p_alb[:, :, :3].astype(np.float64)
                L = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]) / 2.55
                is_hs = (float(L.std()) >= 1.5) and (float((L.std(axis=1) < 1.0).mean()) >= 0.75)
                is_lr = _is_linear_ramp(L)
                if is_lr:
                    linear_ramp_faces += 1
                if is_hs or is_lr:
                    grad_or_stripe += 1
                if ph >= 8 and pw >= 8:
                    large8_faces += 1
                    if is_hs or is_lr:
                        large8_gs += 1
            if texture_mode == "labpbr_6ch":
                em = chans["emissive"][y0:y1, x0:x1]
                me = chans["metallic"][y0:y1, x0:x1]
                em_m = (em.max(axis=-1) > 25) & (p_alb[:, :, 3] >= 128)
                if em_m.any():
                    hi_m = me >= 140
                    adj = np.zeros_like(hi_m)
                    if ph > 1:
                        adj[1:, :] |= hi_m[:-1, :]
                        adj[:-1, :] |= hi_m[1:, :]
                    if pw > 1:
                        adj[:, 1:] |= hi_m[:, :-1]
                        adj[:, :-1] |= hi_m[:, 1:]
                    em_bleed += int((em_m & ((me > 20) | adj)).sum())

    lr_pct = round(100.0 * linear_ramp_faces / max(1, large_faces), 1)
    gs_pct = round(100.0 * grad_or_stripe / max(1, large_faces), 1)
    lg8_pct = round(100.0 * large8_gs / max(1, large8_faces), 1)
    meta: dict[str, Any] = {
        "linear_ramp_pct": lr_pct,
        "grad_stripe_pct": gs_pct,
        "large8_grad_stripe_pct": lg8_pct,
    }
    penalty = 0.0
    if lr_pct > 15.0:
        penalty += 0.06
        errs.append(f"linear_ramp_pct={lr_pct}% (>15.0%)")
    if large8_faces >= 10 and lg8_pct > 30.0:
        penalty += 0.04
        errs.append(f"large8_grad_stripe_pct={lg8_pct}% (>30.0%)")

    if texture_mode == "labpbr_6ch":
        used = (owners > 0) & (alb[:, :, 3] >= 128)
        srgb_ok = (
            _has_srgb_chunk(tex_dir / "albedo.png")
            and _has_srgb_chunk(tex_dir / "emissive.png")
            and not any(_has_srgb_chunk(tex_dir / f"{k}.png") for k in ("normal", "roughness", "metallic", "height"))
        )
        nv = chans["normal"][used].astype(np.float64) / 127.5 - 1.0
        nerr = round(float(np.max(np.abs(np.linalg.norm(nv, axis=-1) - 1.0))), 5) if used.any() else 0.0
        me = chans["metallic"][used]
        ro = chans["roughness"][used]
        mud_pct = round(100.0 * float(((me >= 40) & (me <= 145)).mean()), 2) if used.any() else 0.0
        r_std = round(float(ro.std()), 2) if used.any() else 0.0
        meta.update({
            "srgb_ok": srgb_ok,
            "normal_unit_err_max": nerr,
            "metallic_mud_pct": mud_pct,
            "roughness_std": r_std,
            "emissive_metal_bleed": em_bleed,
        })
        if not srgb_ok:
            penalty += 0.03
            errs.append("srgb_tagging_invalid")
        if nerr > 0.015:
            penalty += 0.03
            errs.append(f"normal_unit_err_max={nerr}")
        if mud_pct > 12.0:
            penalty += 0.04
            errs.append(f"metallic_mud_pct={mud_pct}%")
        if r_std < 6.0:
            penalty += 0.03
            errs.append(f"roughness_std={r_std}")
        if em_bleed > 0:
            penalty += 0.05
            errs.append(f"emissive_metal_bleed={em_bleed}")

    return round(penalty, 4), meta, errs


def score_albedo_and_texel_coherence(doc: dict[str, Any], albedo_path: Path) -> tuple[float, dict[str, Any], list[str]]:
    """Evaluate single-Albedo pixel craft, hard binary alpha, zero overlap, and texel-density coherence."""
    errs: list[str] = []
    im = np.array(Image.open(albedo_path).convert("RGBA"))
    ah, aw = im.shape[:2]
    res = doc.get("resolution", {"width": aw, "height": ah})
    sx, sy = aw / max(1.0, float(res.get("width", aw))), ah / max(1.0, float(res.get("height", ah)))

    owners = np.zeros((ah, aw), np.uint16)
    neg_det = sub1 = solo = chk = dead_black = b_dark = b_bright = 0
    ppus: list[float] = []
    used_rgbs = []

    face_axes = {"north": (0, 1), "south": (0, 1), "east": (2, 1), "west": (2, 1), "up": (0, 2), "down": (0, 2)}

    for e in doc.get("elements", []):
        if e.get("type", "cube") != "cube":
            continue
        dims = [abs(float(e["to"][i]) - float(e["from"][i])) for i in range(3)]
        for fn, f in e.get("faces", {}).items():
            if not isinstance(f, dict) or "uv" not in f:
                continue
            u0, v0, u1, v1 = [float(v) for v in f["uv"]]
            if (u1 - u0) * (v1 - v0) <= 0:
                neg_det += 1
            du, dv = abs(u1 - u0) * sx, abs(v1 - v0) * sy
            if du < 1.0 or dv < 1.0:
                sub1 += 1
            if fn in face_axes:
                ax_u, ax_v = face_axes[fn]
                if dims[ax_u] >= 1.2 and dims[ax_v] >= 1.2:
                    ppus.append(0.5 * (du / dims[ax_u] + dv / dims[ax_v]))
            x0, x1 = max(0, int(round(min(u0, u1) * sx))), min(aw, int(round(max(u0, u1) * sx)))
            y0, y1 = max(0, int(round(min(v0, v1) * sy))), min(ah, int(round(max(v0, v1) * sy)))
            if x1 <= x0 or y1 <= y0:
                continue
            owners[y0:y1, x0:x1] += 1
            patch_rgba = im[y0:y1, x0:x1]
            alpha = patch_rgba[:, :, 3]
            rgb = patch_rgba[:, :, :3]
            opaque = alpha >= 128
            if opaque.any():
                used_rgbs.append(rgb[opaque])
                dead_black += int(((rgb[:, :, 0] == 0) & (rgb[:, :, 1] == 0) & (rgb[:, :, 2] == 0) & opaque).sum())
            if opaque.all():
                solo += _singles_count(rgb)
                chk += _checker_count(rgb)
                if rgb.shape[0] >= 5 and rgb.shape[1] >= 5:
                    L = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]) / 2.55
                    inner = float(L[1:-1, 1:-1].mean())
                    bm = np.ones(L.shape, bool)
                    bm[1:-1, 1:-1] = False
                    border = float(L[bm].mean())
                    if inner - border > 7.5:
                        b_dark += 1
                    if border - inner > 7.5:
                        b_bright += 1

    uv_overlaps = int((owners > 1).sum())
    alpha_all = im[:, :, 3]
    semi_alpha = int(((alpha_all > 0) & (alpha_all < 255)).sum())
    ppu_ratio = round(float(np.percentile(ppus, 90) / max(1e-3, np.percentile(ppus, 10))), 3) if len(ppus) >= 4 else 1.0

    chroma_ok = True
    if used_rgbs:
        all_rgb = np.concatenate(used_rgbs, axis=0)
        chroma = all_rgb.max(axis=1).astype(np.float32) - all_rgb.min(axis=1).astype(np.float32)
        if float(np.percentile(chroma, 75)) < 8.0:
            chroma_ok = False
            errs.append("muddy_low_chroma_albedo")

    pts = 0.0
    if neg_det == 0 and uv_overlaps == 0 and sub1 == 0:
        pts += 0.14
    else:
        errs.append(f"uv_errors:neg={neg_det},ov={uv_overlaps},sub1={sub1}")
    if chk == 0 and solo == 0 and dead_black == 0:
        pts += 0.14
    else:
        errs.append(f"pixel_defects:chk={chk},solo={solo},blk={dead_black}")
    if b_dark == 0 and b_bright == 0:
        pts += 0.06
    else:
        errs.append(f"edge_cage:dark={b_dark},bright={b_bright}")
    if semi_alpha == 0 and ppu_ratio <= 2.2 and chroma_ok:
        pts += 0.06
    else:
        if semi_alpha > 0:
            errs.append(f"semi_alpha_px={semi_alpha}")
        if ppu_ratio > 2.2:
            errs.append(f"texel_density_ratio={ppu_ratio}")

    return round(pts, 4), {
        "uv_overlaps": uv_overlaps,
        "neg_det": neg_det,
        "checker_2x2": chk,
        "singles_orphans": solo,
        "dead_black_px": dead_black,
        "semi_alpha_px": semi_alpha,
        "ppu_p90_p10_ratio": ppu_ratio,
        "chroma_ok": chroma_ok,
    }, errs


def score_structural_geometry(doc: dict[str, Any], category: str = "prop") -> tuple[float, dict[str, Any]]:
    elems = doc.get("elements", [])
    cubes = [e for e in elems if e.get("type", "cube") == "cube"]
    non_cubes = [e for e in elems if e.get("type", "cube") != "cube"]
    n = len(cubes)
    if n == 0 or len(non_cubes) > 0:
        return 0.0, {"cubes": n, "non_cubes": len(non_cubes)}

    ortho = multi_axis = thin_solid = cutout_planes = 0
    aabbs = []
    min_y = 1e9
    xs, ys, zs = [], [], []

    for e in cubes:
        rot = e.get("rotation", [0.0, 0.0, 0.0])
        nz = sum(1 for a in rot if abs(float(a)) > 1e-4)
        if nz == 0:
            ortho += 1
        elif nz >= 2:
            multi_axis += 1
        lo, hi = _aabb(e)
        aabbs.append((lo, hi))
        xs.extend([lo[0], hi[0]])
        ys.extend([lo[1], hi[1]])
        zs.extend([lo[2], hi[2]])
        min_y = min(min_y, lo[1])
        mt = min(hi[i] - lo[i] for i in range(3))
        if mt <= 0.05:
            cutout_planes += 1
        elif mt < 1.0:
            thin_solid += 1

    ortho_pct = ortho / n
    multi_pct = multi_axis / n
    cutout_pct = cutout_planes / n
    thin_pct = (thin_solid + cutout_planes) / n

    visited = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for j in range(n):
            if j not in visited and _boxes_overlap_with_margin(aabbs[cur], aabbs[j], margin=0.20):
                visited.add(j)
                stack.append(j)
    connected_ratio = len(visited) / n

    root_uuids = {item["uuid"] for item in doc.get("outliner", []) if isinstance(item, dict) and item.get("uuid")}
    non_root_pos = 0
    for anim in doc.get("animations", []):
        for gid, track in anim.get("animators", {}).items():
            if gid in root_uuids:
                continue
            for kf in track.get("keyframes", []):
                if kf.get("channel") == "position":
                    non_root_pos += 1

    span_x, span_y, span_z = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)
    min_depth_ratio = 0.08 if category == "weapon" else 0.16
    depth_ok = (min(span_x, span_y, span_z) / max(span_x, span_y, span_z, 1e-4)) >= min_depth_ratio

    pts = 0.0
    if 22 <= n <= 130:
        pts += 0.03
    if ortho_pct >= 0.55 and multi_pct <= 0.12:
        pts += 0.03
    if cutout_pct <= 0.15 and 0.04 <= thin_pct <= 0.35:
        pts += 0.03
    if abs(min_y) <= 0.08:
        pts += 0.02
    if connected_ratio >= 0.90 and depth_ok:
        pts += 0.02
    if non_root_pos == 0 and len(doc.get("animations", [])) >= 1:
        pts += 0.02

    return round(min(0.15, pts), 4), {
        "cubes": n,
        "ortho_pct": round(ortho_pct, 3),
        "multi_axis_pct": round(multi_pct, 3),
        "cutout_plane_pct": round(cutout_pct, 3),
        "thin_pct": round(thin_pct, 3),
        "min_y_bb": round(min_y, 4),
        "connected_ratio": round(connected_ratio, 3),
        "depth_ok": depth_ok,
        "non_root_pos_kf": non_root_pos,
    }


def evaluate_rollout(
    completion: str,
    asset_id: str,
    category: str = "prop",
    texture_mode: str = "labpbr_6ch",
    python_exe: str | None = None,
    timeout_sec: int = 25,
) -> dict[str, Any]:
    py = python_exe or sys.executable
    breakdown: dict[str, Any] = {
        "asset_id": asset_id,
        "texture_mode": texture_mode,
        "reward": 0.0,
        "r_exec": 0.0,
        "r_compile": 0.0,
        "r_audit": 0.0,
        "r_geom": 0.0,
        "r_craft_penalty": 0.0,
        "errors": [],
    }

    code = extract_python_code(completion)
    if not code:
        breakdown["errors"].append("no_python_code_block")
        return breakdown

    for pat in FORBIDDEN_CODE_PATTERNS:
        if pat.search(code):
            breakdown["errors"].append(f"forbidden_import_or_call:{pat.pattern}")
            return breakdown

    with tempfile.TemporaryDirectory(prefix="mc3d_rlvr_") as tmp:
        tmp_dir = Path(tmp)
        script_path = tmp_dir / "gen_asset.py"
        out_dir = tmp_dir / "out"
        compile_dir = tmp_dir / "compiled"
        out_dir.mkdir(parents=True, exist_ok=True)
        script_path.write_text(code, encoding="utf-8")

        # Allowlist clean-room `import mc3d_craft` (Route B) via VERIFIERS_DIR on PYTHONPATH
        # while remaining 100% compatible with zero-dependency standalone scripts (Route A).
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": str(VERIFIERS_DIR),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "0",
            "TMPDIR": str(tmp_dir),
        }

        try:
            proc = subprocess.run(
                [py, str(script_path), "--out-dir", str(out_dir)],
                cwd=str(tmp_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            breakdown["errors"].append("script_timeout")
            return breakdown

        if proc.returncode != 0:
            breakdown["errors"].append(f"script_failed:{(proc.stderr or proc.stdout).strip()[:300]}")
            return breakdown

        bb_path = out_dir / f"{asset_id}.bbmodel"
        if not bb_path.is_file():
            bbs = list(out_dir.rglob("*.bbmodel"))
            if bbs:
                bb_path = bbs[0]
            else:
                breakdown["errors"].append("missing_bbmodel")
                return breakdown

        tex_dir = out_dir / "Textures"
        if not tex_dir.is_dir():
            tex_dir = out_dir / "textures"
        albedo_path = tex_dir / "albedo.png"
        if not albedo_path.is_file():
            albedo_path = out_dir / "albedo.png"
        if not albedo_path.is_file():
            breakdown["r_exec"] = 0.08
            breakdown["reward"] = 0.08
            breakdown["errors"].append("missing_albedo_png")
            return breakdown

        if texture_mode == "labpbr_6ch":
            missing = [t for t in LABPBR_TEXTURES if not (tex_dir / t).is_file()]
            if missing:
                breakdown["r_exec"] = 0.10
                breakdown["reward"] = 0.10
                breakdown["errors"].append(f"missing_labpbr_textures:{missing}")
                return breakdown

        breakdown["r_exec"] = 0.20

        try:
            doc = json.loads(bb_path.read_text(encoding="utf-8"))
        except Exception as exc:
            breakdown["reward"] = 0.10
            breakdown["errors"].append(f"invalid_bbmodel_json:{exc}")
            return breakdown

        r_geom, geom_meta = score_structural_geometry(doc, category=category)
        breakdown["r_geom"] = r_geom
        breakdown["geom_meta"] = geom_meta

        if texture_mode == "albedo_only":
            r_tex, tex_meta, tex_errs = score_albedo_and_texel_coherence(doc, albedo_path)
            breakdown["r_audit"] = r_tex
            breakdown["tex_meta"] = tex_meta
            breakdown["errors"].extend(tex_errs)

            a_cmd = [py, str(VERIFIERS_DIR / "audit_ecology_asset.py"), "--stage", "w1w2", "--bbmodel", str(bb_path)]
            a_res = subprocess.run(a_cmd, capture_output=True, text=True, timeout=timeout_sec)
            c_pts = 0.0
            if a_res.returncode == 0:
                c_pts += 0.15
            else:
                breakdown["errors"].append("w1w2_float_or_mesh_gate_failed")
            anims = doc.get("animations", [])
            if anims and all(isinstance(a, dict) and a.get("name") for a in anims):
                c_pts += 0.10
            breakdown["r_compile"] = round(c_pts, 4)
        else:
            kind_map = {
                "weapon": "weapon", "armor": "armor", "prop": "block", "gathering": "entity",
                "endemic": "entity", "landmark": "block", "mob": "entity", "creature": "entity",
            }
            kind = kind_map.get(category, "entity")
            c_res = subprocess.run(
                [py, str(VERIFIERS_DIR / "compile_bbmodel.py"), "--input", str(bb_path), "--textures-dir", str(tex_dir),
                 "--namespace", "wildsbound_rlvr", "--asset-id", asset_id, "--kind", kind, "--out", str(compile_dir)],
                capture_output=True, text=True, timeout=timeout_sec,
            )
            if c_res.returncode == 0:
                breakdown["r_compile"] = 0.15
                v_res = subprocess.run(
                    [py, str(VERIFIERS_DIR / "verify_compiler.py"), "--namespace", "wildsbound_rlvr",
                     "--asset-id", asset_id, "--kind", kind, "--out", str(compile_dir)],
                    capture_output=True, text=True, timeout=timeout_sec,
                )
                if v_res.returncode == 0:
                    breakdown["r_compile"] = 0.30
                else:
                    breakdown["errors"].append(f"verify_compiler_failed:{(v_res.stderr or v_res.stdout).strip()[:200]}")
            else:
                breakdown["errors"].append(f"compile_bbmodel_failed:{(c_res.stderr or c_res.stdout).strip()[:200]}")

            a_res = subprocess.run(
                [py, str(VERIFIERS_DIR / "audit_ecology_asset.py"), "--stage", "a1",
                 "--bbmodel", str(bb_path), "--textures-dir", str(tex_dir), "--asset-id", asset_id],
                capture_output=True, text=True, timeout=timeout_sec,
            )
            try:
                a_json = json.loads(a_res.stdout)
            except Exception:
                a_json = {}
            if a_json:
                g = a_json.get("geometry", {})
                t = a_json.get("textures", {})
                anims = a_json.get("animations", {})
                a_pts = 0.0
                if g.get("meshes", 1) == 0 and g.get("long_floats", 1) == 0:
                    a_pts += 0.05
                if t.get("neg_det", 1) == 0 and t.get("uv_overlaps", 1) == 0 and t.get("sub1px_faces", 1) == 0:
                    a_pts += 0.08
                if t.get("checker_2x2", 1) == 0 and t.get("singles_orphans", 1) == 0 and t.get("dead_black_px", 1) == 0:
                    a_pts += 0.08
                hr = t.get("height_range", [0, 255])
                if hr[0] >= 118 and hr[1] <= 136 and t.get("normal_min_z", 0) >= 245:
                    a_pts += 0.05
                if t.get("border_darker_faces", 1) == 0 and t.get("border_brighter_faces", 1) == 0:
                    a_pts += 0.04
                if anims and all(v.get("loop_mismatches", 1) == 0 for v in anims.values()):
                    a_pts += 0.05
                breakdown["r_audit"] = round(a_pts, 4)
                if a_json.get("errors"):
                    breakdown["errors"].extend(a_json["errors"][:5])

        # Anti-gradient / 1D-stripe & LabPBR physical separation gate (prevents reward hacking)
        craft_pen, craft_meta, craft_errs = audit_anti_gradient_and_labpbr(doc, tex_dir, texture_mode)
        breakdown["r_craft_penalty"] = craft_pen
        breakdown["craft_meta"] = craft_meta
        breakdown["errors"].extend(craft_errs)

        total = breakdown["r_exec"] + breakdown["r_compile"] + breakdown["r_audit"] + breakdown["r_geom"] - craft_pen
        breakdown["reward"] = round(min(1.0, max(0.0, total)), 4)
        return breakdown


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--completion-file", type=Path, required=True)
    ap.add_argument("--asset-id", type=str, required=True)
    ap.add_argument("--category", type=str, default="prop")
    ap.add_argument("--texture-mode", choices=["albedo_only", "labpbr_6ch"], default="labpbr_6ch")
    args = ap.parse_args()
    res = evaluate_rollout(args.completion_file.read_text(encoding="utf-8"), args.asset_id, args.category, args.texture_mode)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
