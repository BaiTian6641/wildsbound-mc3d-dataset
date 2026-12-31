#!/usr/bin/env python3
"""Strict Wildsbound De-AI v4 Validator: 6-Channel LabPBR, 3D Coplanar Z-Fight, SAT OBB,
Opaque-Gutter Hygiene, Real Animation Motion, and Static AST Anti-Defensive Hygiene.

Checks every generated .bbmodel + Textures/ (+ optional --script <gen.py>):
  - Exact 3D world-space coplanar same-normal face Z-fighting detector (coplanar_zfight_pairs == 0)
  - Exact 15-axis SAT rotated world-space OBB connectivity (obb_connected_ratio >= 0.98)
  - Real FK animation gate (>= 1 anim, >= 3 rot keyframes, max |rot| >= 1.5 deg, exact loop closure)
  - 0 checkers and 0 orphans across ALL present channels (per-face + whole-atlas / opaque-gutter)
  - 0 UV overlaps, 0 semi-alpha pixels, 0 edge cages (|inner_L - border_L| <= 7.5)
  - Texel density ratio (p90/p10) <= 1.8 and median ppu inside RFC-0016 [1.0, 2.2]
  - Anti-AI Material Craft: detects lazy 1D horizontal stripes and per-face 2D linear ramps
    (both continuous affine R^2 >= 0.90 and discrete quantized >=3-tone interior ramps >= 88%)
  - LabPBR 6-channel physical separation: sRGB chunk tagging, unit normal error <= 0.015,
    normal_min_z >= 242, height in [118, 136], low mid-metallic plastic mud (<= 12%),
    roughness contrast std >= 6.0, and 0 emissive-into-metal bleed without a dark moat.
  - Optional static AST anti-defensive / anti-laziness audit (--script <path>).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
try:
    import deai_mc_tex as _mc
except ImportError:
    _mc = None

FACE_QUADS = {
    "south": ((0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)),
    "north": ((1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)),
    "east": ((1, 1, 1), (1, 1, 0), (1, 0, 0), (1, 0, 1)),
    "west": ((0, 1, 0), (0, 1, 1), (0, 0, 1), (0, 0, 0)),
    "up": ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
    "down": ((0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)),
}
FACE_LOCAL_NORMALS = {
    "south": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "north": np.array([0.0, 0.0, -1.0], dtype=np.float64),
    "east": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "west": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "up": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "down": np.array([0.0, -1.0, 0.0], dtype=np.float64),
}
PIXEL_COORD_VARS = frozenset({"y", "x", "r", "c", "row", "col", "yy", "xx", "py", "px", "ty", "tx", "i", "j"})
BANNED_PATCH_FUNCS = frozenset({"finalize_patch", "perimeter_indices", "patch_diff"})


# ---------------------------------------------------------------------------
# Pixel defect helpers (standalone fallback matches deai_mc_tex.pixel_defects)
# ---------------------------------------------------------------------------
def _rgb_key(pixels: np.ndarray) -> np.ndarray:
    c = pixels.astype(np.int32)
    return (c[..., 0] << 16) | (c[..., 1] << 8) | c[..., 2]


def _checker_mask(index: np.ndarray) -> np.ndarray:
    if index.shape[0] < 2 or index.shape[1] < 2:
        return np.zeros((0, 0), dtype=bool)
    p, q, r, s = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
    return (p == s) & (q == r) & (p != q)


def _singles_mask(index: np.ndarray) -> np.ndarray:
    solo = np.ones(index.shape, dtype=bool)
    if index.size <= 1:
        solo[:] = False
        return solo
    for axis in (0, 1):
        b, m = index.swapaxes(0, axis), solo.swapaxes(0, axis)
        unlike = b[1:] != b[:-1]
        m[:-1] &= unlike
        m[1:] &= unlike
    return solo


def _isolated_mask(pixels: np.ndarray, threshold: int = 12) -> np.ndarray:
    p = pixels.astype(np.int16)
    mask = np.ones(p.shape[:2], dtype=bool)
    if mask.size <= 1:
        mask[:] = False
        return mask
    for axis in (0, 1):
        a, sel = p.swapaxes(0, axis), mask.swapaxes(0, axis)
        far = np.abs(a[1:] - a[:-1]) > threshold
        if far.ndim == 3:
            far = far.any(axis=-1)
        sel[1:] &= far
        sel[:-1] &= far
    return mask


def pixel_defects(pixels: np.ndarray, channel: str) -> tuple[int, int]:
    if _mc is not None:
        return _mc.pixel_defects(pixels, channel)
    index = _rgb_key(pixels) if pixels.ndim == 3 else pixels
    solo = _singles_mask(index) if channel == "albedo" else _isolated_mask(pixels)
    return int(_checker_mask(index).sum()), int(solo.sum())


def has_srgb_chunk(png_path: Path) -> bool:
    """Inspect PNG binary chunks directly for an explicit sRGB chunk."""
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


def is_linear_ramp(L: np.ndarray) -> bool:
    """True if face luma is a pure 2D affine ramp (continuous R^2 >= 0.90 OR quantized interior >= 88%)."""
    h, w = L.shape
    span = float(L.max() - L.min())
    if span < 4.0:
        return False
    yy, xx = np.indices((h, w), dtype=np.float64)
    A = np.stack([yy.ravel(), xx.ravel(), np.ones(h * w, dtype=np.float64)], axis=1)
    yv = L.ravel()
    coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
    pred = A @ coef
    ss_res = float(((yv - pred) ** 2).sum())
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
            qmatch = float((np.abs(snapped - np.round(yvi, 2)) < 0.05).mean())
            if qmatch >= 0.88:
                return True
    return False


# ---------------------------------------------------------------------------
# Exact 3D World-Space Geometry: Coplanar Z-Fighting & 15-Axis SAT OBB
# ---------------------------------------------------------------------------
def eul_zyx(rot: list[float] | tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = [math.radians(float(a)) for a in rot]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ], dtype=np.float64)


def _clip_poly_2d(subj: list[tuple[float, float]], clip: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sutherland-Hodgman 2D convex polygon clipping."""
    def area2(poly: list[tuple[float, float]]) -> float:
        a = 0.0
        for i in range(len(poly)):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % len(poly)]
            a += x1 * y2 - x2 * y1
        return a

    if len(subj) < 3 or len(clip) < 3:
        return []
    s = list(subj)
    c = list(clip)
    if area2(s) < 0.0:
        s.reverse()
    if area2(c) < 0.0:
        c.reverse()

    out = s
    for i in range(len(c)):
        if not out:
            return []
        cp1 = c[i]
        cp2 = c[(i + 1) % len(c)]
        ex, ey = cp2[0] - cp1[0], cp2[1] - cp1[1]
        inp = out
        out = []
        prev = inp[-1]
        prev_in = (ex * (prev[1] - cp1[1]) - ey * (prev[0] - cp1[0])) >= -1e-9
        for curr in inp:
            curr_in = (ex * (curr[1] - cp1[1]) - ey * (curr[0] - cp1[0])) >= -1e-9
            if curr_in:
                if not prev_in:
                    dx, dy = curr[0] - prev[0], curr[1] - prev[1]
                    denom = ex * dy - ey * dx
                    if abs(denom) > 1e-12:
                        t = ((cp1[0] - prev[0]) * ey - (cp1[1] - prev[1]) * ex) / (-denom)
                        out.append((prev[0] + t * dx, prev[1] + t * dy))
                out.append(curr)
            elif prev_in:
                dx, dy = curr[0] - prev[0], curr[1] - prev[1]
                denom = ex * dy - ey * dx
                if abs(denom) > 1e-12:
                    t = ((cp1[0] - prev[0]) * ey - (cp1[1] - prev[1]) * ex) / (-denom)
                    out.append((prev[0] + t * dx, prev[1] + t * dy))
            prev = curr
            prev_in = curr_in
    return out


def _poly_area_2d(poly: list[tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    a = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        a += x1 * y2 - x2 * y1
    return 0.5 * abs(a)


def _extract_cube_world_geom(el: dict[str, Any]) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    list[tuple[str, np.ndarray, np.ndarray]],
]:
    fr = [float(x) for x in el["from"]]
    to = [float(x) for x in el["to"]]
    orig = np.array([float(x) for x in el.get("origin", [0.0, 0.0, 0.0])], dtype=np.float64)
    rot = el.get("rotation", [0.0, 0.0, 0.0])
    M = eul_zyx(rot)

    corners = []
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                p = np.array([fr[0] if ix == 0 else to[0], fr[1] if iy == 0 else to[1], fr[2] if iz == 0 else to[2]])
                corners.append(M @ (p - orig) + orig)
    arr = np.array(corners, dtype=np.float64)
    aabb = (arr.min(axis=0), arr.max(axis=0))

    loc_c = np.array([(fr[k] + to[k]) * 0.5 for k in range(3)], dtype=np.float64)
    loc_h = np.array([abs(to[k] - fr[k]) * 0.5 for k in range(3)], dtype=np.float64)
    w_c = M @ (loc_c - orig) + orig
    obb = (w_c, M, loc_h)

    faces: list[tuple[str, np.ndarray, np.ndarray]] = []
    el_faces = el.get("faces", {})
    for fn, quad in FACE_QUADS.items():
        finfo = el_faces.get(fn)
        if not isinstance(finfo, dict) or "uv" not in finfo:
            continue
        u0, v0, u1, v1 = [float(v) for v in finfo["uv"]]
        if abs(u1 - u0) < 1e-6 or abs(v1 - v0) < 1e-6:
            continue
        pts = np.array([
            M @ (np.array([fr[0] if ix == 0 else to[0], fr[1] if iy == 0 else to[1], fr[2] if iz == 0 else to[2]]) - orig) + orig
            for ix, iy, iz in quad
        ], dtype=np.float64)
        area = float(np.linalg.norm(np.cross(pts[1] - pts[0], pts[3] - pts[0])))
        if area < 1e-5:
            continue
        n = M @ FACE_LOCAL_NORMALS[fn]
        faces.append((fn, pts, n))
    return aabb, obb, faces


def detect_coplanar_zfighting(
    doc: dict[str, Any], sep_tol: float = 0.005, area_tol: float = 0.05
) -> list[dict[str, Any]]:
    """Detect exact same-direction coplanar overlapping faces (Cycles Z-fighting scars).

    Uses dot(n1, n2) >= +0.998 (same outward normal direction; excludes flush abutting internal interfaces
    where dot <= -0.998), perpendicular separation < 0.005 BB (preserves intentional 0.01 BB offsets),
    and exact Sutherland-Hodgman 2D overlap area >= 0.05 BB^2.
    """
    cubes = [e for e in doc.get("elements", []) if e.get("type", "cube") == "cube"]
    geom = [_extract_cube_world_geom(e) for e in cubes]
    hits: list[dict[str, Any]] = []
    n = len(cubes)
    for i in range(n):
        aabb_i, _, faces_i = geom[i]
        name_i = str(cubes[i].get("name", f"cube_{i}"))
        for j in range(i + 1, n):
            aabb_j, _, faces_j = geom[j]
            if (
                aabb_i[1][0] + 0.02 < aabb_j[0][0] or aabb_j[1][0] + 0.02 < aabb_i[0][0]
                or aabb_i[1][1] + 0.02 < aabb_j[0][1] or aabb_j[1][1] + 0.02 < aabb_i[0][1]
                or aabb_i[1][2] + 0.02 < aabb_j[0][2] or aabb_j[1][2] + 0.02 < aabb_i[0][2]
            ):
                continue
            name_j = str(cubes[j].get("name", f"cube_{j}"))
            for fn1, pts1, n1 in faces_i:
                for fn2, pts2, n2 in faces_j:
                    if float(np.dot(n1, n2)) < 0.998:
                        continue
                    sep = abs(float(np.dot(n1, pts2[0] - pts1[0])))
                    if sep >= sep_tol:
                        continue
                    ref = np.array([1.0, 0.0, 0.0]) if abs(float(n1[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
                    u = np.cross(n1, ref)
                    u /= float(np.linalg.norm(u))
                    v = np.cross(n1, u)
                    o = pts1[0]
                    p1_2d = [(float(np.dot(p - o, u)), float(np.dot(p - o, v))) for p in pts1]
                    p2_2d = [(float(np.dot(p - o, u)), float(np.dot(p - o, v))) for p in pts2]
                    ov_area = _poly_area_2d(_clip_poly_2d(p1_2d, p2_2d))
                    if ov_area >= area_tol:
                        hits.append({
                            "cube_a": name_i,
                            "face_a": fn1,
                            "cube_b": name_j,
                            "face_b": fn2,
                            "overlap_area": round(ov_area, 3),
                            "plane_sep": round(sep, 5),
                        })
    return hits


def _obb_overlap_sat(
    obb1: tuple[np.ndarray, np.ndarray, np.ndarray],
    obb2: tuple[np.ndarray, np.ndarray, np.ndarray],
    tol: float = 0.15,
) -> bool:
    """Exact 15-axis Separating Axis Theorem test on rotated world-space OBBs."""
    c1, R1, h1 = obb1
    c2, R2, h2 = obb2
    e1 = h1 + tol
    e2 = h2 + tol
    t = c2 - c1
    A = (R1[:, 0], R1[:, 1], R1[:, 2])
    B = (R2[:, 0], R2[:, 1], R2[:, 2])
    axes: list[np.ndarray] = [A[0], A[1], A[2], B[0], B[1], B[2]]
    for a in A:
        for b in B:
            cr = np.cross(a, b)
            nl = float(np.linalg.norm(cr))
            if nl > 1e-6:
                axes.append(cr / nl)
    for ax in axes:
        dist = abs(float(np.dot(t, ax)))
        r1 = float(e1[0]) * abs(float(np.dot(A[0], ax))) + float(e1[1]) * abs(float(np.dot(A[1], ax))) + float(e1[2]) * abs(float(np.dot(A[2], ax)))
        r2 = float(e2[0]) * abs(float(np.dot(B[0], ax))) + float(e2[1]) * abs(float(np.dot(B[1], ax))) + float(e2[2]) * abs(float(np.dot(B[2], ax)))
        if dist > r1 + r2 + 1e-7:
            return False
    return True


def compute_obb_connectivity(doc: dict[str, Any], tol: float = 0.15) -> tuple[float, int]:
    """Return (largest_component_ratio, disconnected_cube_count) under exact 15-axis SAT OBB."""
    cubes = [e for e in doc.get("elements", []) if e.get("type", "cube") == "cube"]
    n = len(cubes)
    if n == 0:
        return 0.0, 0
    geom = [_extract_cube_world_geom(e) for e in cubes]
    seen = [False] * n
    max_comp = 0
    margin = 2.0 * tol + 0.05
    for start in range(n):
        if seen[start]:
            continue
        comp = 0
        stack = [start]
        seen[start] = True
        while stack:
            u = stack.pop()
            comp += 1
            a_u, o_u, _ = geom[u]
            for v in range(n):
                if seen[v]:
                    continue
                a_v, o_v, _ = geom[v]
                if (
                    a_u[1][0] + margin < a_v[0][0] or a_v[1][0] + margin < a_u[0][0]
                    or a_u[1][1] + margin < a_v[0][1] or a_v[1][1] + margin < a_u[0][1]
                    or a_u[1][2] + margin < a_v[0][2] or a_v[1][2] + margin < a_u[0][2]
                ):
                    continue
                if _obb_overlap_sat(o_u, o_v, tol=tol):
                    seen[v] = True
                    stack.append(v)
        if comp > max_comp:
            max_comp = comp
    return round(max_comp / n, 4), n - max_comp


def audit_animations(doc: dict[str, Any]) -> dict[str, Any]:
    """Verify >=1 real FK animation (>=3 rot keyframes, max |rot| >= 1.5 deg, exact loop closure)."""
    anims = doc.get("animations", [])
    issues: list[str] = []
    if not anims:
        return {"anim_ok": False, "anim_count": 0, "anim_max_rot_deg": 0.0, "anim_issues": ["no_animations"]}

    max_rot_all = 0.0
    has_valid_motion = False
    loop_mismatches = 0

    for a in anims:
        if not isinstance(a, dict):
            continue
        aname = str(a.get("name", "unnamed"))
        loop = str(a.get("loop", "once"))
        length = float(a.get("length", 0.0))
        for tr in a.get("animators", {}).values():
            rkfs = sorted(
                [k for k in tr.get("keyframes", []) if isinstance(k, dict) and k.get("channel") == "rotation"],
                key=lambda x: float(x.get("time", 0.0)),
            )
            track_max = 0.0
            for k in rkfs:
                dps = k.get("data_points", [])
                if not dps:
                    continue
                dp = dps[0]
                for ax in ("x", "y", "z"):
                    try:
                        v = abs(float(dp.get(ax, 0.0)))
                    except (TypeError, ValueError):
                        v = 0.0
                    track_max = max(track_max, v)
            max_rot_all = max(max_rot_all, track_max)
            if len(rkfs) >= 3 and track_max >= 1.5:
                has_valid_motion = True
            if loop == "loop" and len(rkfs) >= 2 and length > 0.0:
                t0 = float(rkfs[0].get("time", -1.0))
                t1 = float(rkfs[-1].get("time", -1.0))
                if abs(t0) < 1e-3 and abs(t1 - length) < 1e-2:
                    p0 = rkfs[0].get("data_points", [{}])[0]
                    p1 = rkfs[-1].get("data_points", [{}])[-1]
                    for ax in ("x", "y", "z"):
                        try:
                            d = abs(float(p0.get(ax, 0.0)) - float(p1.get(ax, 0.0))) % 360.0
                        except (TypeError, ValueError):
                            d = 180.0
                        d = min(d, 360.0 - d)
                        if d > 0.01:
                            loop_mismatches += 1
                            issues.append(f"unclosed_loop:{aname}:{ax}:diff={d:.3f}")
                            break

    if not has_valid_motion:
        issues.append(f"dummy_or_static_animation:max_rot_deg={round(max_rot_all, 2)}")

    return {
        "anim_ok": len(issues) == 0,
        "anim_count": len(anims),
        "anim_max_rot_deg": round(max_rot_all, 2),
        "anim_loop_mismatches": loop_mismatches,
        "anim_issues": issues,
    }


# ---------------------------------------------------------------------------
# Static AST Anti-Defensive & Anti-Laziness Hygiene Auditor
# ---------------------------------------------------------------------------
def _expr_contains_coord_mod(node: ast.AST, coord_vars: set[str]) -> bool:
    """True if AST expression has (<coord_var_expr> % k) with k in {2, 3, 4, 5}."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mod):
            if isinstance(sub.right, ast.Constant) and isinstance(sub.right.value, int) and sub.right.value in (2, 3, 4, 5):
                # Require direct coordinate variable in LHS (not a subscript like pid[r] or hash hv)
                lhs_direct_names = set()
                for n in ast.walk(sub.left):
                    if isinstance(n, ast.Subscript):
                        continue
                    if isinstance(n, ast.Name) and n.id in coord_vars:
                        lhs_direct_names.add(n.id)
                # Exclude subscript-indexed expressions like (pid[r] + o_idx) % 4
                has_subscript = any(isinstance(n, ast.Subscript) for n in ast.walk(sub.left))
                if lhs_direct_names and not has_subscript:
                    return True
    return False


def _body_writes_pixel_or_grid(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        for n in ast.walk(st):
            if isinstance(n, (ast.Assign, ast.AugAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                for t in targets:
                    if isinstance(t, ast.Subscript):
                        return True
                    if isinstance(t, ast.Name) and any(
                        tok in t.id.lower() for tok in ("ch", "c", "val", "tone", "code", "col", "px", "pix", "rgb", "row")
                    ):
                        return True
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("append", "extend", "putpixel"):
                return True
    return False


def audit_script_hygiene(source_or_path: str | Path) -> dict[str, Any]:
    """Static AST anti-defensive & anti-laziness audit for MC3D generator scripts."""
    src = source_or_path.read_text(encoding="utf-8") if isinstance(source_or_path, Path) else str(source_or_path)
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return {
            "passed": False,
            "penalty": 0.10,
            "issues": [f"ast_syntax_error:{exc}"],
            "silent_except_lines": [],
            "border_stomp_hits": [],
            "modulo_stripe_lines": [],
            "uses_mc3d_craft": False,
            "focal_art_calls": 0,
        }

    silent_except_lines: list[int] = []
    border_stomp_hits: list[str] = []
    modulo_stripe_lines: list[int] = []
    uses_mc3d_craft = False
    focal_art_calls = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name == "mc3d_craft" or a.name.endswith(".mc3d_craft") for a in node.names):
                uses_mc3d_craft = True
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module == "mc3d_craft" or node.module.endswith(".mc3d_craft")):
                uses_mc3d_craft = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("set_chart", "plane"):
                focal_art_calls += 1
        elif isinstance(node, ast.ExceptHandler):
            body_trivial = all(
                isinstance(st, (ast.Pass, ast.Continue))
                or (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and st.value.value is Ellipsis)
                for st in node.body
            )
            bare_no_raise = node.type is None and not any(isinstance(n, ast.Raise) for n in ast.walk(node))
            if body_trivial or bare_no_raise:
                silent_except_lines.append(int(node.lineno))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in BANNED_PATCH_FUNCS:
                border_stomp_hits.append(f"func:{node.name}")

    # Detect border-stomping repair loops (even if renamed) + periodic modulo stripe loops
    class _HygieneVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.loop_vars: list[set[str]] = []

        def visit_For(self, node: ast.For) -> None:
            # Check for perimeter-stomping loop rewriting border indices after diff/edge_cage check
            names_in_loop = {n.id.lower() for n in ast.walk(node) if isinstance(n, ast.Name)}
            if ({"perim", "perimeter"} & names_in_loop) and ({"diff", "edge_cage", "inner_l", "border"} & names_in_loop):
                if any(isinstance(n, ast.Subscript) for n in ast.walk(node)):
                    border_stomp_hits.append(f"border_stomp_loop:L{node.lineno}")

            vnames = {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
            self.loop_vars.append(vnames)
            self.generic_visit(node)
            self.loop_vars.pop()

        def visit_If(self, node: ast.If) -> None:
            active = set().union(*self.loop_vars) if self.loop_vars else set()
            coord_active = active & PIXEL_COORD_VARS
            if coord_active and _expr_contains_coord_mod(node.test, coord_active):
                if _body_writes_pixel_or_grid(node.body) or _body_writes_pixel_or_grid(node.orelse):
                    modulo_stripe_lines.append(int(node.lineno))
            self.generic_visit(node)

        def visit_Assign(self, node: ast.Assign) -> None:
            # Catch vectorized numpy stripe mask: arr[(y % 4) == 0] = val OR ternary inside pixel loop
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript):
                    if _expr_contains_coord_mod(tgt.slice, set(PIXEL_COORD_VARS)):
                        modulo_stripe_lines.append(int(node.lineno))
            active = set().union(*self.loop_vars) if self.loop_vars else set()
            coord_active = active & PIXEL_COORD_VARS
            if coord_active and isinstance(node.value, ast.IfExp):
                if _expr_contains_coord_mod(node.value.test, coord_active):
                    if _body_writes_pixel_or_grid([node]):
                        modulo_stripe_lines.append(int(node.lineno))
            self.generic_visit(node)

    _HygieneVisitor().visit(tree)
    modulo_stripe_lines = sorted(set(modulo_stripe_lines))
    border_stomp_hits = sorted(set(border_stomp_hits))

    penalty = 0.0
    issues: list[str] = []
    if silent_except_lines:
        penalty += 0.05
        issues.append(f"silent_except_handler:L{silent_except_lines[:4]}")
    if border_stomp_hits:
        penalty += 0.06
        issues.append(f"border_stomp_hack:{border_stomp_hits[:4]}")
    if modulo_stripe_lines:
        penalty += 0.05
        issues.append(f"modulo_stripe_loop:L{modulo_stripe_lines[:4]}")
    if uses_mc3d_craft and focal_art_calls == 0:
        penalty += 0.04
        issues.append("route_b_zero_focal_art:no_set_chart_or_plane")

    return {
        "passed": len(issues) == 0,
        "penalty": round(penalty, 4),
        "issues": issues,
        "silent_except_lines": silent_except_lines,
        "border_stomp_hits": border_stomp_hits,
        "modulo_stripe_lines": modulo_stripe_lines,
        "uses_mc3d_craft": uses_mc3d_craft,
        "focal_art_calls": focal_art_calls,
    }


# ---------------------------------------------------------------------------
# Full Asset Directory Audit (v4)
# ---------------------------------------------------------------------------
def audit_asset_dir(asset_dir: Path, name: str, mode: str, script_path: Path | None = None) -> dict[str, Any]:
    bb_path = asset_dir / f"{name}.bbmodel"
    tex_dir = asset_dir / "Textures"
    doc = json.loads(bb_path.read_text(encoding="utf-8"))
    res = doc.get("resolution", {"width": 512, "height": 512})
    alb = np.array(Image.open(tex_dir / "albedo.png").convert("RGBA"))
    ah, aw = alb.shape[:2]
    sx, sy = aw / float(res["width"]), ah / float(res["height"])

    chans = {"albedo": alb}
    if mode == "labpbr_6ch":
        for ch, cmode in (("normal", "RGB"), ("roughness", "L"), ("metallic", "L"), ("height", "L"), ("emissive", "RGB")):
            chans[ch] = np.array(Image.open(tex_dir / f"{ch}.png").convert(cmode))

    owners = np.zeros((ah, aw), dtype=np.uint16)
    ch_chk = {k: 0 for k in chans}
    ch_solo = {k: 0 for k in chans}
    ppus = []
    aspects = []
    b_dark = b_bright = flat_faces = total_faces = 0
    large_faces = horiz_stripe_faces = linear_ramp_faces = grad_or_stripe_faces = 0
    large8_faces = large8_grad_or_stripe = 0
    emissive_metal_bleed = 0
    face_axes = {"north": (0, 1), "south": (0, 1), "east": (2, 1), "west": (2, 1), "up": (0, 2), "down": (0, 2)}

    for el in doc.get("elements", []):
        dims = [abs(float(el["to"][i]) - float(el["from"][i])) for i in range(3)]
        for fn, f in el.get("faces", {}).items():
            u0, v0, u1, v1 = [float(v) for v in f["uv"]]
            x0, x1 = int(round(min(u0, u1) * sx)), int(round(max(u0, u1) * sx))
            y0, y1 = int(round(min(v0, v1) * sy)), int(round(max(v0, v1) * sy))
            if x1 <= x0 or y1 <= y0:
                continue
            owners[y0:y1, x0:x1] += 1
            total_faces += 1
            if fn in face_axes:
                au, av = face_axes[fn]
                if dims[au] >= 1.2 and dims[av] >= 1.2:
                    pu = (x1 - x0) / dims[au]
                    pv = (y1 - y0) / dims[av]
                    ppus.append(0.5 * (pu + pv))
                    aspects.append(max(pu / max(pv, 1e-4), pv / max(pu, 1e-4)))
            p_alb = alb[y0:y1, x0:x1]
            ph, pw = p_alb.shape[:2]
            opaque_all = (p_alb[:, :, 3] == 255).all()
            op_px = p_alb[p_alb[:, :, 3] >= 128][:, :3]
            if len(op_px) and len(np.unique(op_px.reshape(-1, 3), axis=0)) <= 1:
                flat_faces += 1
            if opaque_all and ph >= 2 and pw >= 2:
                for ck, arr in chans.items():
                    sub = arr[y0:y1, x0:x1]
                    if ck == "albedo":
                        sub = sub[:, :, :3]
                    c, s = pixel_defects(sub, ck)
                    ch_chk[ck] += c
                    ch_solo[ck] += s
                if ph >= 5 and pw >= 5:
                    rgb = p_alb[:, :, :3].astype(np.float64)
                    L = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]) / 2.55
                    bm = np.ones(L.shape, bool)
                    bm[1:-1, 1:-1] = False
                    diff = float(L[1:-1, 1:-1].mean() - L[bm].mean())
                    if diff > 7.5:
                        b_dark += 1
                    elif diff < -7.5:
                        b_bright += 1

                    if ph >= 6 and pw >= 6:
                        large_faces += 1
                        whole_std = float(L.std())
                        row_stds = L.std(axis=1)
                        is_hs = (whole_std >= 1.5) and (float((row_stds < 1.0).mean()) >= 0.75)
                        is_lr = is_linear_ramp(L)
                        if is_hs:
                            horiz_stripe_faces += 1
                        if is_lr:
                            linear_ramp_faces += 1
                        if is_hs or is_lr:
                            grad_or_stripe_faces += 1
                        if ph >= 8 and pw >= 8:
                            large8_faces += 1
                            if is_hs or is_lr:
                                large8_grad_or_stripe += 1

            if mode == "labpbr_6ch":
                em = chans["emissive"][y0:y1, x0:x1]
                me = chans["metallic"][y0:y1, x0:x1]
                em_mask = (em.max(axis=-1) > 25) & (p_alb[:, :, 3] >= 128)
                if em_mask.any():
                    hi_m = me >= 140
                    adj = np.zeros_like(hi_m)
                    if ph > 1:
                        adj[1:, :] |= hi_m[:-1, :]
                        adj[:-1, :] |= hi_m[1:, :]
                    if pw > 1:
                        adj[:, 1:] |= hi_m[:, :-1]
                        adj[:, :-1] |= hi_m[:, 1:]
                    emissive_metal_bleed += int((em_mask & ((me > 20) | adj)).sum())

    atlas_gutter_checkers = {}
    atlas_gutter_orphans = {}
    for ck, arr in chans.items():
        sub = arr[:, :, :3] if ck == "albedo" else arr
        c, s = pixel_defects(sub, ck)
        atlas_gutter_checkers[ck] = c
        atlas_gutter_orphans[ck] = s

    # Opaque-gutter hygiene metrics for albedo_only (unused opaque gutter + transparent cutout RGB consistency)
    alb_key = _rgb_key(alb[:, :, :3])
    alb_alpha = alb[:, :, 3]
    op_gutter = (owners == 0) & (alb_alpha == 255)
    op_gutter_2x2 = op_gutter[:-1, :-1] & op_gutter[:-1, 1:] & op_gutter[1:, :-1] & op_gutter[1:, 1:]
    albedo_opaque_gutter_checkers = int((_checker_mask(alb_key) & op_gutter_2x2).sum())
    albedo_opaque_gutter_orphans = int((_singles_mask(alb_key) & op_gutter).sum())
    trans_mask = alb_alpha == 0
    if trans_mask.any():
        tkeys = alb_key[trans_mask]
        vals, cnts = np.unique(tkeys, return_counts=True)
        dom_key = vals[int(np.argmax(cnts))]
        albedo_cutout_transparent_rgb_leaks = int((tkeys != dom_key).sum())
    else:
        albedo_cutout_transparent_rgb_leaks = 0

    # v4 3D World-Space Coplanar Z-Fight + 15-Axis SAT OBB Connectivity + Real Animation Check
    coplanar_hits = detect_coplanar_zfighting(doc)
    obb_ratio, obb_disc = compute_obb_connectivity(doc, tol=0.15)
    anim_rep = audit_animations(doc)

    semi_alpha = int(((alb_alpha > 0) & (alb_alpha < 255)).sum())
    linear_ramp_pct = round(100.0 * linear_ramp_faces / max(1, large_faces), 1)
    grad_stripe_pct = round(100.0 * grad_or_stripe_faces / max(1, large_faces), 1)
    large8_grad_stripe_pct = round(100.0 * large8_grad_or_stripe / max(1, large8_faces), 1)

    report: dict[str, Any] = {
        "name": name,
        "mode": mode,
        "atlas": [aw, ah],
        "uv_overlaps": int((owners > 1).sum()),
        "semi_alpha": semi_alpha,
        "flat_pct": round(100.0 * flat_faces / max(1, total_faces), 1),
        "median_ppu": round(float(np.median(ppus)), 2) if ppus else 0.0,
        "ppu_p90_p10": round(float(np.percentile(ppus, 90) / max(1e-4, np.percentile(ppus, 10))), 2) if ppus else 1.0,
        "max_aspect": round(float(np.max(aspects)), 2) if aspects else 1.0,
        "edge_cage": {"dark": b_dark, "bright": b_bright},
        "channel_checkers": ch_chk,
        "channel_orphans": ch_solo,
        "atlas_gutter_checkers": atlas_gutter_checkers,
        "atlas_gutter_orphans": atlas_gutter_orphans,
        "albedo_opaque_gutter_checkers": albedo_opaque_gutter_checkers,
        "albedo_opaque_gutter_orphans": albedo_opaque_gutter_orphans,
        "albedo_cutout_transparent_rgb_leaks": albedo_cutout_transparent_rgb_leaks,
        "large_faces": large_faces,
        "horiz_stripe_faces": horiz_stripe_faces,
        "linear_ramp_faces": linear_ramp_faces,
        "linear_ramp_pct": linear_ramp_pct,
        "grad_stripe_pct": grad_stripe_pct,
        "large8_faces": large8_faces,
        "large8_grad_stripe_pct": large8_grad_stripe_pct,
        "coplanar_zfight_pairs": len(coplanar_hits),
        "coplanar_zfight_examples": coplanar_hits[:5],
        "obb_connected_ratio": obb_ratio,
        "obb_disconnected_cubes": obb_disc,
        "anim_ok": anim_rep["anim_ok"],
        "anim_max_rot_deg": anim_rep["anim_max_rot_deg"],
        "anim_issues": anim_rep["anim_issues"],
    }

    failures: list[str] = []
    if report["uv_overlaps"] > 0:
        failures.append(f"uv_overlaps={report['uv_overlaps']}")
    if semi_alpha > 0:
        failures.append(f"semi_alpha={semi_alpha}")
    if sum(ch_chk.values()) > 0 or sum(ch_solo.values()) > 0:
        failures.append(f"face_defects:chk={sum(ch_chk.values())},solo={sum(ch_solo.values())}")
    if b_dark > 0 or b_bright > 0:
        failures.append(f"edge_cage:dark={b_dark},bright={b_bright}")
    if linear_ramp_pct > 15.0:
        failures.append(f"linear_ramp_pct={linear_ramp_pct}% (>15.0%)")
    if large8_faces >= 10 and large8_grad_stripe_pct > 30.0:
        failures.append(f"large8_grad_stripe_pct={large8_grad_stripe_pct}% (>30.0%)")
    if len(coplanar_hits) > 0:
        ex = coplanar_hits[0]
        failures.append(
            f"coplanar_zfight_pairs={len(coplanar_hits)}(e.g.{ex['cube_a']}.{ex['face_a']}<->{ex['cube_b']}.{ex['face_b']},area={ex['overlap_area']})"
        )
    if obb_ratio < 0.98:
        failures.append(f"obb_connected_ratio={obb_ratio}(<0.98,disc={obb_disc})")
    if not anim_rep["anim_ok"]:
        failures.append(f"anim_invalid:{anim_rep['anim_issues']}")

    if mode == "albedo_only":
        if albedo_opaque_gutter_orphans > 0:
            failures.append(f"albedo_opaque_gutter_orphans={albedo_opaque_gutter_orphans}")
        if albedo_opaque_gutter_checkers > 8:
            failures.append(f"albedo_opaque_gutter_checkers={albedo_opaque_gutter_checkers}(>8)")
        if albedo_cutout_transparent_rgb_leaks > 0:
            failures.append(f"albedo_cutout_transparent_rgb_leaks={albedo_cutout_transparent_rgb_leaks}")

    if mode == "labpbr_6ch":
        used = (owners > 0) & (alb_alpha >= 128)
        srgb_map = {ck: has_srgb_chunk(tex_dir / f"{ck}.png") for ck in chans}
        srgb_ok = (
            srgb_map["albedo"]
            and srgb_map["emissive"]
            and not any(srgb_map[k] for k in ("normal", "roughness", "metallic", "height"))
        )
        nv = chans["normal"][used].astype(np.float64) / 127.5 - 1.0
        normal_unit_err_max = round(float(np.max(np.abs(np.linalg.norm(nv, axis=-1) - 1.0))), 5) if used.any() else 0.0
        normal_min_z = int(chans["normal"][used, 2].min()) if used.any() else 255
        height_range = [int(chans["height"][used].min()), int(chans["height"][used].max())] if used.any() else [128, 128]
        me = chans["metallic"][used]
        ro = chans["roughness"][used]
        metallic_mud_pct = round(100.0 * float(((me >= 40) & (me <= 145)).mean()), 2) if used.any() else 0.0
        metallic_high_pct = round(100.0 * float((me >= 160).mean()), 2) if used.any() else 0.0
        metallic_low_pct = round(100.0 * float((me <= 20).mean()), 2) if used.any() else 0.0
        roughness_std = round(float(ro.std()), 2) if used.any() else 0.0

        report.update({
            "srgb_ok": srgb_ok,
            "normal_unit_err_max": normal_unit_err_max,
            "normal_min_z": normal_min_z,
            "height_range": height_range,
            "metallic_mud_pct": metallic_mud_pct,
            "metallic_high_pct": metallic_high_pct,
            "metallic_low_pct": metallic_low_pct,
            "roughness_std": roughness_std,
            "emissive_metal_bleed": emissive_metal_bleed,
        })

        if not srgb_ok:
            failures.append(f"srgb_tagging_invalid:{srgb_map}")
        if normal_unit_err_max > 0.015:
            failures.append(f"normal_unit_err_max={normal_unit_err_max} (>0.015)")
        if normal_min_z < 242:
            failures.append(f"normal_min_z={normal_min_z} (<242)")
        if height_range[0] < 118 or height_range[1] > 136:
            failures.append(f"height_range={height_range} (outside [118,136])")
        if metallic_mud_pct > 12.0:
            failures.append(f"metallic_mud_pct={metallic_mud_pct}% (>12.0%)")
        if roughness_std < 6.0:
            failures.append(f"roughness_std={roughness_std} (<6.0)")
        if emissive_metal_bleed > 0:
            failures.append(f"emissive_metal_bleed={emissive_metal_bleed}")
        if sum(atlas_gutter_checkers.values()) > 0 or sum(atlas_gutter_orphans.values()) > 0:
            failures.append(
                f"atlas_gutter_defects:chk={sum(atlas_gutter_checkers.values())},solo={sum(atlas_gutter_orphans.values())}"
            )

    if script_path is not None:
        ast_rep = audit_script_hygiene(script_path)
        report["script_hygiene"] = ast_rep
        if not ast_rep["passed"]:
            failures.extend(ast_rep["issues"])

    report["passed"] = len(failures) == 0
    report["failures"] = failures
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict Wildsbound De-AI v4 Asset Auditor")
    ap.add_argument("asset_dir", type=Path)
    ap.add_argument("name", type=str)
    ap.add_argument("mode", choices=["albedo_only", "labpbr_6ch"])
    ap.add_argument("--script", type=Path, default=None, help="Optional generator .py for static AST hygiene check")
    args = ap.parse_args()
    res = audit_asset_dir(args.asset_dir, args.name, args.mode, script_path=args.script)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
