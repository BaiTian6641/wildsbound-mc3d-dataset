#!/usr/bin/env python3
"""Deterministic RLVR / GRPO reward verifier (v4 · Coplanar Z-Fight, SAT OBB, Category Unbinding, AST Hygiene).

Supports both frozen v2.0 texture modes and both Route A (standalone) and Route B (`import mc3d_craft`):
  - `albedo_only`: MC Dungeons / Cobblemon vanilla hand-painted single-Albedo (+ contact AO,
                   hue-shifted non-muddy ramps, hard binary alpha {0,255} on cutout planes,
                   opaque-gutter & transparent-RGB hygiene, anti-gradient/1D-stripe guard)
  - `labpbr_6ch`:  Wildsbound 6-channel LabPBR 1.3 (`albedo/normal/roughness/metallic/height/emissive`)
                   compiled & verified by `compile_bbmodel.py` + `verify_compiler.py` +
                   sRGB chunk tagging, unit normals, metallic-mud cap, roughness contrast,
                   emissive-into-metal moat isolation, whole-atlas gutter hygiene, and anti-gradient guard.

v4 Anti-Cheat & Structural Upgrades:
  1. Exact 3D world-space coplanar same-normal face Z-fighting detector (-0.06 if > 0)
  2. Exact 15-axis SAT rotated world-space OBB connectivity (obb_connected_ratio >= 0.95)
  3. Category-aware ortho_pct / multi_axis_pct / thin_pct unbinding (creatures/weapons vs props/armor)
  4. Strict albedo_only opaque-gutter & cutout transparent-RGB consistency gate (-0.03 if dirty)
  5. Static AST anti-defensive / anti-laziness gate (bans silent except, border-stomping hacks,
     periodic modulo stripe loops, zero-focal-art Route B scripts, and dummy/unclosed animations).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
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


def extract_python_code(completion: str) -> str | None:
    if not completion:
        return None
    matches = CODE_BLOCK_RE.findall(completion)
    if not matches:
        return None
    return max(matches, key=len).strip()


def _eul_zyx(rot: list[float] | tuple[float, float, float]) -> np.ndarray:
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
    M = _eul_zyx(el.get("rotation", [0.0, 0.0, 0.0]))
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
    obb = (M @ (loc_c - orig) + orig, M, loc_h)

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
        if float(np.linalg.norm(np.cross(pts[1] - pts[0], pts[3] - pts[0]))) < 1e-5:
            continue
        faces.append((fn, pts, M @ FACE_LOCAL_NORMALS[fn]))
    return aabb, obb, faces


def detect_coplanar_zfighting(
    doc: dict[str, Any], sep_tol: float = 0.005, area_tol: float = 0.05
) -> list[dict[str, Any]]:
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
                        })
    return hits


def _obb_overlap_sat(
    obb1: tuple[np.ndarray, np.ndarray, np.ndarray],
    obb2: tuple[np.ndarray, np.ndarray, np.ndarray],
    tol: float = 0.15,
) -> bool:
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


def compute_obb_connectivity(doc: dict[str, Any], tol: float = 0.15) -> float:
    cubes = [e for e in doc.get("elements", []) if e.get("type", "cube") == "cube"]
    n = len(cubes)
    if n == 0:
        return 0.0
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
    return round(max_comp / n, 4)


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


def _rgb_key(rgb: np.ndarray) -> np.ndarray:
    return (rgb[:, :, 0].astype(np.int32) << 16) | (rgb[:, :, 1].astype(np.int32) << 8) | rgb[:, :, 2].astype(np.int32)


def _singles_mask_key(key: np.ndarray) -> np.ndarray:
    solo = np.ones(key.shape, bool)
    if key.size <= 1:
        solo[:] = False
        return solo
    for axis in (0, 1):
        b, m = key.swapaxes(0, axis), solo.swapaxes(0, axis)
        unlike = b[1:] != b[:-1]
        m[:-1] &= unlike
        m[1:] &= unlike
    return solo


def _checker_mask_key(key: np.ndarray) -> np.ndarray:
    if key.shape[0] < 2 or key.shape[1] < 2:
        return np.zeros((0, 0), bool)
    p, q, r, s = key[:-1, :-1], key[:-1, 1:], key[1:, :-1], key[1:, 1:]
    return (p == s) & (q == r) & (p != q)


def _singles_count(rgb: np.ndarray) -> int:
    if rgb.shape[0] < 2 or rgb.shape[1] < 2:
        return 0
    return int(_singles_mask_key(_rgb_key(rgb)).sum())


def _checker_count(rgb: np.ndarray) -> int:
    if rgb.shape[0] < 2 or rgb.shape[1] < 2:
        return 0
    return int(_checker_mask_key(_rgb_key(rgb)).sum())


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


# ---------------------------------------------------------------------------
# Static AST Anti-Defensive & Anti-Laziness Gate + Real Animation Verification
# ---------------------------------------------------------------------------
def _expr_contains_coord_mod(node: ast.AST, coord_vars: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mod):
            if isinstance(sub.right, ast.Constant) and isinstance(sub.right.value, int) and sub.right.value in (2, 3, 4, 5):
                has_subscript = any(isinstance(n, ast.Subscript) for n in ast.walk(sub.left))
                if has_subscript:
                    continue
                lhs_names = {n.id for n in ast.walk(sub.left) if isinstance(n, ast.Name) and n.id in coord_vars}
                if lhs_names:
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


def score_code_hygiene(code: str, doc: dict[str, Any]) -> tuple[float, dict[str, Any], list[str]]:
    """Static AST anti-defensive / anti-laziness gate + real animation motion/closure check."""
    errs: list[str] = []
    penalty = 0.0
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return 0.10, {"ast_error": str(exc)}, [f"ast_syntax_error:{exc}"]

    silent_except_lines: list[int] = []
    border_stomp_hits: list[str] = []
    modulo_stripe_lines: list[int] = []
    uses_craft = False
    focal_art_calls = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name == "mc3d_craft" or a.name.endswith(".mc3d_craft") for a in node.names):
                uses_craft = True
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module == "mc3d_craft" or node.module.endswith(".mc3d_craft")):
                uses_craft = True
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

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.loop_vars: list[set[str]] = []

        def visit_For(self, node: ast.For) -> None:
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
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript) and _expr_contains_coord_mod(tgt.slice, set(PIXEL_COORD_VARS)):
                    modulo_stripe_lines.append(int(node.lineno))
            active = set().union(*self.loop_vars) if self.loop_vars else set()
            coord_active = active & PIXEL_COORD_VARS
            if coord_active and isinstance(node.value, ast.IfExp) and _expr_contains_coord_mod(node.value.test, coord_active):
                if _body_writes_pixel_or_grid([node]):
                    modulo_stripe_lines.append(int(node.lineno))
            self.generic_visit(node)

    _Visitor().visit(tree)
    modulo_stripe_lines = sorted(set(modulo_stripe_lines))
    border_stomp_hits = sorted(set(border_stomp_hits))

    if silent_except_lines:
        penalty += 0.05
        errs.append(f"silent_except_handler:L{silent_except_lines[:4]}")
    if border_stomp_hits:
        penalty += 0.06
        errs.append(f"border_stomp_hack:{border_stomp_hits[:4]}")
    if modulo_stripe_lines:
        penalty += 0.05
        errs.append(f"modulo_stripe_loop:L{modulo_stripe_lines[:4]}")
    if uses_craft and focal_art_calls == 0:
        penalty += 0.04
        errs.append("route_b_zero_focal_art")

    # Inspect emitted animations for real non-dummy motion & exact loop closure
    anims = doc.get("animations", [])
    max_rot_all = 0.0
    has_real_motion = False
    loop_bad = 0
    for a in anims:
        if not isinstance(a, dict):
            continue
        loop = str(a.get("loop", "once"))
        length = float(a.get("length", 0.0))
        for tr in a.get("animators", {}).values():
            rkfs = sorted(
                [k for k in tr.get("keyframes", []) if isinstance(k, dict) and k.get("channel") == "rotation"],
                key=lambda x: float(x.get("time", 0.0)),
            )
            t_max = 0.0
            for k in rkfs:
                dps = k.get("data_points", [])
                if dps:
                    dp = dps[0]
                    for ax in ("x", "y", "z"):
                        try:
                            t_max = max(t_max, abs(float(dp.get(ax, 0.0))))
                        except (TypeError, ValueError):
                            pass
            max_rot_all = max(max_rot_all, t_max)
            if len(rkfs) >= 3 and t_max >= 1.5:
                has_real_motion = True
            if loop == "loop" and len(rkfs) >= 2 and length > 0.0:
                if abs(float(rkfs[0].get("time", -1.0))) < 1e-3 and abs(float(rkfs[-1].get("time", -1.0)) - length) < 1e-2:
                    p0 = rkfs[0].get("data_points", [{}])[0]
                    p1 = rkfs[-1].get("data_points", [{}])[-1]
                    for ax in ("x", "y", "z"):
                        try:
                            d = abs(float(p0.get(ax, 0.0)) - float(p1.get(ax, 0.0))) % 360.0
                        except (TypeError, ValueError):
                            d = 180.0
                        d = min(d, 360.0 - d)
                        if d > 0.01:
                            loop_bad += 1
                            break

    anim_ok = bool(anims) and has_real_motion and loop_bad == 0
    if not anim_ok:
        penalty += 0.04
        errs.append(f"dummy_or_unclosed_animation:max_rot={round(max_rot_all, 2)},loop_bad={loop_bad}")

    meta = {
        "silent_except_lines": silent_except_lines,
        "border_stomp_hits": border_stomp_hits,
        "modulo_stripe_lines": modulo_stripe_lines,
        "uses_mc3d_craft": uses_craft,
        "focal_art_calls": focal_art_calls,
        "anim_ok": anim_ok,
        "anim_max_rot_deg": round(max_rot_all, 2),
        "anim_loop_mismatches": loop_bad,
    }
    return round(penalty, 4), meta, errs


def audit_anti_gradient_and_labpbr(
    doc: dict[str, Any], tex_dir: Path, texture_mode: str
) -> tuple[float, dict[str, Any], list[str]]:
    """Anti-gradient/stripe, coplanar Z-fighting, opaque-gutter, and LabPBR physical-separation penalty gate."""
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
    coplanar_hits = detect_coplanar_zfighting(doc)

    meta: dict[str, Any] = {
        "linear_ramp_pct": lr_pct,
        "grad_stripe_pct": gs_pct,
        "large8_grad_stripe_pct": lg8_pct,
        "coplanar_zfight_pairs": len(coplanar_hits),
        "coplanar_zfight_examples": coplanar_hits[:3],
    }
    penalty = 0.0
    if lr_pct > 15.0:
        penalty += 0.06
        errs.append(f"linear_ramp_pct={lr_pct}% (>15.0%)")
    if large8_faces >= 10 and lg8_pct > 30.0:
        penalty += 0.04
        errs.append(f"large8_grad_stripe_pct={lg8_pct}% (>30.0%)")
    if len(coplanar_hits) > 0:
        penalty += 0.06
        errs.append(f"coplanar_zfight_pairs={len(coplanar_hits)}")

    if texture_mode == "albedo_only":
        alb_key = _rgb_key(alb[:, :, :3])
        alb_alpha = alb[:, :, 3]
        op_g = (owners == 0) & (alb_alpha == 255)
        op_g_2x2 = op_g[:-1, :-1] & op_g[:-1, 1:] & op_g[1:, :-1] & op_g[1:, 1:]
        og_chk = int((_checker_mask_key(alb_key) & op_g_2x2).sum())
        og_solo = int((_singles_mask_key(alb_key) & op_g).sum())
        trans_m = alb_alpha == 0
        if trans_m.any():
            tkeys = alb_key[trans_m]
            vals, cnts = np.unique(tkeys, return_counts=True)
            t_leaks = int((tkeys != vals[int(np.argmax(cnts))]).sum())
        else:
            t_leaks = 0
        meta.update({
            "albedo_opaque_gutter_checkers": og_chk,
            "albedo_opaque_gutter_orphans": og_solo,
            "albedo_cutout_transparent_rgb_leaks": t_leaks,
        })
        if og_solo > 0 or og_chk > 8 or t_leaks > 0:
            penalty += 0.03
            errs.append(f"albedo_gutter_hygiene:og_chk={og_chk},og_solo={og_solo},t_leaks={t_leaks}")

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

    ortho = single_axis = multi_axis = thin_solid = cutout_planes = 0
    min_y = 1e9
    xs, ys, zs = [], [], []

    for e in cubes:
        rot = e.get("rotation", [0.0, 0.0, 0.0])
        nz = sum(1 for a in rot if abs(float(a)) > 1e-4)
        if nz == 0:
            ortho += 1
        elif nz == 1:
            single_axis += 1
        else:
            multi_axis += 1
        (lo, hi), _, _ = _extract_cube_world_geom(e)
        xs.extend([float(lo[0]), float(hi[0])])
        ys.extend([float(lo[1]), float(hi[1])])
        zs.extend([float(lo[2]), float(hi[2])])
        min_y = min(min_y, float(lo[1]))
        fr, to = [float(v) for v in e["from"]], [float(v) for v in e["to"]]
        mt = min(abs(to[i] - fr[i]) for i in range(3))
        if mt <= 0.05:
            cutout_planes += 1
        elif mt < 1.0:
            thin_solid += 1

    ortho_pct = ortho / n
    single_pct = single_axis / n
    multi_pct = multi_axis / n
    cutout_pct = cutout_planes / n
    thin_pct = (thin_solid + cutout_planes) / n

    # Exact 15-axis SAT rotated world-space OBB connectivity (tol = 0.15 BB)
    obb_connected_ratio = compute_obb_connectivity(doc, tol=0.15)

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

    # Category-aware orientation & thin-part envelope
    if category in ("creature", "mob", "endemic"):
        orient_ok = (multi_pct <= 0.38) and (ortho_pct >= 0.38 or (ortho_pct >= 0.15 and single_pct >= 0.45))
        thin_ok = (cutout_pct <= 0.15) and (0.04 <= thin_pct <= 0.38)
    elif category == "weapon":
        orient_ok = (ortho_pct >= 0.38) and (multi_pct <= 0.38)
        thin_ok = (cutout_pct <= 0.15) and (thin_pct <= 0.80)
    else:  # prop, armor, gathering, landmark
        orient_ok = (ortho_pct >= 0.50) and (multi_pct <= 0.22)
        thin_ok = (cutout_pct <= 0.15) and (0.04 <= thin_pct <= 0.38)

    pts = 0.0
    if 22 <= n <= 130:
        pts += 0.03
    if orient_ok:
        pts += 0.03
    if thin_ok:
        pts += 0.03
    if abs(min_y) <= 0.08:
        pts += 0.02
    if obb_connected_ratio >= 0.95 and depth_ok:
        pts += 0.02
    if non_root_pos == 0 and len(doc.get("animations", [])) >= 1:
        pts += 0.02

    return round(min(0.15, pts), 4), {
        "cubes": n,
        "ortho_pct": round(ortho_pct, 3),
        "single_axis_pct": round(single_pct, 3),
        "multi_axis_pct": round(multi_pct, 3),
        "cutout_plane_pct": round(cutout_pct, 3),
        "thin_pct": round(thin_pct, 3),
        "min_y_bb": round(min_y, 4),
        "obb_connected_ratio": round(obb_connected_ratio, 4),
        "connected_ratio": round(obb_connected_ratio, 4),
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
    verifiers_dir: Path | None = None,
) -> dict[str, Any]:
    py = python_exe or sys.executable
    vdir = Path(verifiers_dir) if verifiers_dir is not None else VERIFIERS_DIR
    breakdown: dict[str, Any] = {
        "asset_id": asset_id,
        "category": category,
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

        # Allowlist clean-room `import mc3d_craft` (Route B) via vdir on PYTHONPATH
        # while remaining 100% compatible with zero-dependency standalone scripts (Route A).
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": str(vdir),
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

            a_cmd = [py, str(vdir / "audit_ecology_asset.py"), "--stage", "w1w2", "--bbmodel", str(bb_path)]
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
                [py, str(vdir / "compile_bbmodel.py"), "--input", str(bb_path), "--textures-dir", str(tex_dir),
                 "--namespace", "wildsbound_rlvr", "--asset-id", asset_id, "--kind", kind, "--out", str(compile_dir)],
                capture_output=True, text=True, timeout=timeout_sec,
            )
            if c_res.returncode == 0:
                breakdown["r_compile"] = 0.15
                v_res = subprocess.run(
                    [py, str(vdir / "verify_compiler.py"), "--namespace", "wildsbound_rlvr",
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
                [py, str(vdir / "audit_ecology_asset.py"), "--stage", "a1",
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

        # Anti-gradient / coplanar Z-fight / opaque-gutter / LabPBR physical separation gate
        craft_pen, craft_meta, craft_errs = audit_anti_gradient_and_labpbr(doc, tex_dir, texture_mode)
        # Static AST anti-defensive / anti-laziness + real animation motion gate
        hyg_pen, hyg_meta, hyg_errs = score_code_hygiene(code, doc)

        total_pen = round(craft_pen + hyg_pen, 4)
        breakdown["r_craft_penalty"] = total_pen
        breakdown["craft_meta"] = craft_meta
        breakdown["hygiene_meta"] = hyg_meta
        breakdown["errors"].extend(craft_errs)
        breakdown["errors"].extend(hyg_errs)

        total = breakdown["r_exec"] + breakdown["r_compile"] + breakdown["r_audit"] + breakdown["r_geom"] - total_pen
        breakdown["reward"] = round(min(1.0, max(0.0, total)), 4)
        return breakdown


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--completion-file", type=Path, required=True)
    ap.add_argument("--asset-id", type=str, required=True)
    ap.add_argument("--category", type=str, default="prop")
    ap.add_argument("--texture-mode", choices=["albedo_only", "labpbr_6ch"], default="labpbr_6ch")
    ap.add_argument("--verifiers-dir", type=Path, default=None)
    args = ap.parse_args()
    res = evaluate_rollout(
        args.completion_file.read_text(encoding="utf-8"),
        args.asset_id,
        args.category,
        args.texture_mode,
        verifiers_dir=args.verifiers_dir,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
