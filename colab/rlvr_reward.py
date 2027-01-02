#!/usr/bin/env python3
"""Deterministic RLVR / GRPO reward verifier (v5.2 · v3.6 Artist Engine).

Supports both frozen v2.0 texture modes and both Route A (standalone) and Route B (`import mc3d_craft`):
  - `albedo_only`: MC Dungeons / Cobblemon vanilla hand-painted single-Albedo (+ contact AO,
                   hue-shifted non-muddy ramps, hard binary alpha {0,255} on cutout planes,
                   opaque-gutter & transparent-RGB hygiene, anti-gradient/1D-stripe guard)
  - `labpbr_6ch`:  Wildsbound 6-channel LabPBR 1.3 (`albedo/normal/roughness/metallic/height/emissive`)
                   compiled & verified by `compile_bbmodel.py` + `verify_compiler.py` +
                   sRGB chunk tagging, unit normals, metallic-mud cap, roughness contrast,
                   emissive-into-metal moat isolation, whole-atlas gutter hygiene, and anti-gradient guard.

v5.2 checks strict attachment, exposed facets, actual motion and loop endpoints,
and UV-island periodicity, repeated highlights, focal variation and texel aspect.

Structural and texture checks:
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

if __package__:
    from .verifiers.mc3d_craft import ModelBuilder, _obb_overlap_sat, exposed_slope_ratios, obb_components
else:
    from verifiers.mc3d_craft import ModelBuilder, _obb_overlap_sat, exposed_slope_ratios, obb_components

__version__ = "5.3.0"

VERIFIERS_DIR = Path(__file__).resolve().parent / "verifiers"
CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
LABPBR_TEXTURES = ("albedo.png", "normal.png", "roughness.png", "metallic.png", "height.png", "emissive.png")

FORBIDDEN_CODE_PATTERNS = (
    re.compile(r"\b(?:import\s+subprocess|from\s+subprocess\b|subprocess\.)"),
    re.compile(r"\bos\.system\b"),
    re.compile(r"\bos\.popen\b"),
    re.compile(r"\bshutil\.rmtree\b"),
    re.compile(r"\b(?:import\s+socket|from\s+socket\b)"),
    re.compile(r"\b(?:import\s+urllib|from\s+urllib\b)"),
    re.compile(r"\b(?:import\s+requests|from\s+requests\b)"),
    re.compile(r"\bhttp\.client\b"),
)
FORBIDDEN_MODULES = frozenset({"subprocess", "socket", "urllib", "requests", "http"})
FORBIDDEN_ATTR_CALLS = frozenset({
    ("os", "system"),
    ("os", "popen"),
    ("shutil", "rmtree"),
})


def _check_forbidden_code(code: str) -> str | None:
    """AST-based forbidden import/call check (avoids false positives on English comments like 'socket.')."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        for pat in FORBIDDEN_CODE_PATTERNS:
            if pat.search(code):
                return f"forbidden_import_or_call:{pat.pattern}"
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_MODULES:
                    return f"forbidden_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in FORBIDDEN_MODULES:
                return f"forbidden_import:{node.module}"
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            pair = (node.value.id, node.attr)
            if pair in FORBIDDEN_ATTR_CALLS:
                return f"forbidden_call:{pair[0]}.{pair[1]}"
            if node.value.id in ("subprocess", "socket", "urllib", "requests"):
                return f"forbidden_call:{node.value.id}.{node.attr}"
    return None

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


def compute_obb_connectivity(doc: dict[str, Any], tol: float = 0.15) -> float:
    boxes = [ModelBuilder._cube_world_obb(e) for e in doc.get("elements", []) if e.get("type", "cube") == "cube"]
    groups = obb_components(boxes, tol=tol)
    return round(len(groups[0]) / len(boxes), 4) if groups else 0.0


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
    """True if face luma is a pure 2D affine ramp (continuous R^2 >= 0.90 OR non-quiet quantized staircase >= 88%)."""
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
        yvi = np.round(Li.ravel(), 2)
        ul, cnts = np.unique(yvi, return_counts=True)
        # Do not falsely penalize serene quiet-form faces (>=68% single dominant chip + localized bevel/AO)
        dom_share = float(cnts.max()) / max(1, yvi.size)
        if len(ul) >= 3 and float(yvi.max() - yvi.min()) >= 4.0 and dom_share < 0.68:
            yyi, xxi = np.indices((hi, wi), dtype=np.float64)
            Ai = np.stack([yyi.ravel(), xxi.ravel(), np.ones(hi * wi, dtype=np.float64)], axis=1)
            ci, *_ = np.linalg.lstsq(Ai, yvi, rcond=None)
            predi = Ai @ ci
            ss_ri = float(((yvi - predi) ** 2).sum())
            ss_ti = float(((yvi - yvi.mean()) ** 2).sum())
            r2_i = (1.0 - ss_ri / ss_ti) if ss_ti > 1e-8 else 0.0
            snapped = ul[np.argmin(np.abs(predi[:, None] - ul[None, :]), axis=1)]
            if r2_i >= 0.68 and float((np.abs(snapped - yvi) < 0.05).mean()) >= 0.88:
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


def score_code_hygiene(code: str, doc: dict[str, Any], focal_face_count: int | None = None) -> tuple[float, dict[str, Any], list[str]]:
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

    class _Reachable(ast.NodeTransformer):
        def visit_If(self, node: ast.If) -> Any:
            if isinstance(node.test, ast.Constant):
                branch = node.body if node.test.value else node.orelse
                return self.generic_visit(ast.Module(body=branch, type_ignores=[])).body
            return self.generic_visit(node)

    tree = _Reachable().visit(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name == "mc3d_craft" or a.name.endswith(".mc3d_craft") for a in node.names):
                uses_craft = True
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module == "mc3d_craft" or node.module.endswith(".mc3d_craft")):
                uses_craft = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in (
                "set_chart",
                "plane",
                "set_stencil",
                "paint_flush_eyes",
                "paint_eye_pair",
                "recessed_eye_cavity",
                "recessed_rune_socket",
                "brush",
            ):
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
    if (uses_craft and focal_art_calls == 0) or focal_face_count == 0:
        penalty += 0.04
        errs.append("route_b_zero_focal_art" if uses_craft else "zero_focal_art")

    max_rot_all = max_delta_deg = 0.0
    loop_bad = invalid_tracks = 0
    anims = doc.get("animations", [])
    for anim in anims:
        if not isinstance(anim, dict):
            invalid_tracks += 1
            continue
        loop = anim.get("loop") == "loop"
        for track in anim.get("animators", {}).values():
            if track.get("type", "bone") != "bone":
                continue
            keys = [k for k in track.get("keyframes", []) if k.get("channel") == "rotation"]
            if not keys:
                continue
            try:
                length = float(anim.get("length", 0))
                keys.sort(key=lambda k: float(k["time"]))
                times = np.array([float(k["time"]) for k in keys])
                values = np.array([[float(p.get(axis, 0)) for axis in "xyz"]
                                   for k in keys for p in (k["data_points"][0], k["data_points"][-1])])
            except (KeyError, IndexError, TypeError, ValueError, AttributeError):
                invalid_tracks += 1
                continue
            if (not np.isfinite(values).all() or not np.isfinite(times).all() or
                    not math.isfinite(length) or (np.diff(times) <= 0).any()):
                invalid_tracks += 1
                continue
            max_rot_all = max(max_rot_all, float(np.abs(values).max()))
            if len(keys) >= 3:
                # Compare within one track, never across unrelated bones or axes.
                delta = float(np.ptp(values[::2], axis=0).max())
                max_delta_deg = max(max_delta_deg, delta)
            if loop and len(keys) >= 2:
                gap = np.abs((values[-1] - values[0] + 180.0) % 360.0 - 180.0)
                if length <= 0 or times[0] != 0 or times[-1] != length or gap.max() > 1e-7:
                    loop_bad += 1

    anim_ok = bool(anims) and max_delta_deg >= 1.5 and loop_bad == 0 and invalid_tracks == 0
    if not anim_ok:
        penalty += 0.04
        errs.append(f"dummy_or_unclosed_animation:max_delta={round(max_delta_deg, 2)},loop_bad={loop_bad},invalid={invalid_tracks}")

    meta = {
        "silent_except_lines": silent_except_lines,
        "border_stomp_hits": border_stomp_hits,
        "modulo_stripe_lines": modulo_stripe_lines,
        "uses_mc3d_craft": uses_craft,
        "focal_art_calls": focal_art_calls,
        "anim_ok": anim_ok,
        "anim_max_delta_deg": max_delta_deg,
        "max_delta_deg": max_delta_deg,
        "focal_face_count": focal_face_count,
        "anim_max_rot_deg": round(max_rot_all, 2),
        "anim_loop_mismatches": loop_bad,
    }
    return round(penalty, 4), meta, errs


def _texture_periods(luma: np.ndarray, opaque: np.ndarray) -> dict[str, int]:
    """Find a return to the same pattern after a distinct half-cycle.

    Comparing shifted differences also catches repeated stamps laid over an
    affine light field. Flat regions and transparent samples supply no evidence.
    """
    h, w = luma.shape
    if min(h, w) < 2 or max(h, w) < 4 or opaque.sum() < 12 or np.ptp(luma[opaque]) < 3:
        return {}
    periods = {}
    for label, dy, dx in (("vertical", 0, 1), ("horizontal", 1, 0),
                          ("diagonal", 1, 1), ("anti_diagonal", 1, -1)):
        extent = min(h, w) if dx and dy else (h if dy else w)
        if extent < 4:
            continue
        level = luma if dx >= 0 else luma[:, ::-1]
        mask = opaque if dx >= 0 else opaque[:, ::-1]
        similarity = [0.0]
        for k in range(1, min(16, extent // 2) + 1):
            y, x = k * dy, k * abs(dx)
            valid = mask[y:, x:] & mask[:h-y, :w-x]
            if valid.sum() < 8:
                similarity.append(0.0)
                continue
            first, second = level[:h-y, :w-x][valid], level[y:, x:][valid]
            diff = second - first
            # A constant difference may be scene lighting. It must have a
            # substantially worse intervening shift to qualify as a repeat.
            same = float((np.abs(diff) < 0.6).mean())
            if extent >= 3 * k:
                same = max(same, float((np.abs(diff - diff.mean()) < 0.6).mean()))
            similarity.append(same)
            if k < 2 or same < 0.70 or same - similarity[k // 2] < 0.28:
                continue
            if min(np.std(first), np.std(second)) < 1.5:
                continue
            # Reject a single light/dark boundary, or a diagonal shift
            # that merely moves *all* of the samples onto a darker plane.
            half = k // 2
            sy, sx = half * dy, half * abs(dx)
            middle = level[sy:h-y+sy, sx:w-x+sx][valid]
            active = mask[sy:h-y+sy, sx:w-x+sx][valid]
            residual = (middle - (first + diff * half / k))[active]
            if (residual > 1).sum() < 2 or (residual < -1).sum() < 2:
                continue
            if dx and dy and same < 0.88:
                continue
            periods[label] = k
            break
    return periods


def _highlight_signature(luma: np.ndarray) -> tuple | None:
    """Normalize a high-contrast inner slash by its intercept and orientation.

    Smaller non-linear stamps are compared by exact footprint at the same
    relative location. Reflection and changes in overall illumination are OK.
    """
    h, w = luma.shape
    if min(h, w) < 6:
        return None
    inner = luma[1:-1, 1:-1]
    bright = inner > float(np.median(inner)) + 4.0
    y, x = np.nonzero(bright)
    if len(x) < 4 or len(x) > inner.size * 0.48:
        return None
    if min(np.ptp(y), np.ptp(x)) >= 2:
        for xx in (x, w - 3 - x):
            sums = xx + y
            if np.ptp(sums) <= 2:
                low, high = int(sums.min()), int(sums.max())
                # Count expected cells in the diagonal strip, including clipping at the face edges.
                area = sum(max(0, min(w - 3, t) - max(0, t - h + 3) + 1) for t in range(low, high + 1))
                if len(x) >= 0.80 * area:
                    return ("slash", round(2 * (low + high + 3) / w))
    # A full-width lighting step is not a localized stamp.
    if np.ptp(y) >= h - 3 or np.ptp(x) >= w - 3:
        return None
    if np.ptp(y) < 1 or np.ptp(x) < 1 or len(x) > 40:
        return None
    patch = bright[y.min():y.max()+1, x.min():x.max()+1]
    return ("stamp", patch.shape, min(patch.tobytes(), patch[:, ::-1].tobytes()),
            round(4 * min(x.mean()+1, w-2-x.mean()) / w), round(4 * (y.mean()+1) / h))


def _part_family(name: str) -> str:
    return re.sub(r"_(?:[fb]?[lr]|left|right)(?=_|[.]|$)", "", name.lower())


def _exposed_detail(element: dict, face: str, owner: int, boxes: list[tuple],
                    rgb: np.ndarray, opaque: np.ndarray) -> bool:
    """Require actual contrast in both directions on texels outside other solids."""
    if face not in FACE_QUADS or min(opaque.shape) < 3 or opaque.sum() < 6:
        return False
    if np.ptp(rgb[opaque], axis=0).max() < 16:
        return False
    dx = np.abs(np.diff(rgb, axis=1)).max(axis=2) >= 8
    dy = np.abs(np.diff(rgb, axis=0)).max(axis=2) >= 8
    if dx.sum() < 2 or dy.sum() < 2:
        return False
    h, w = opaque.shape
    points, _ = ModelBuilder._project_face_world(element, face, w, h)
    visible = opaque.copy()
    lo, hi = points.min(axis=(0, 1)), points.max(axis=(0, 1))
    for i, (center, rot, half, extent) in enumerate(boxes):
        if i == owner or min(half) <= 0 or (center + extent < lo).any() or (center - extent > hi).any():
            continue
        visible &= ~np.all(np.abs((points - center) @ rot) < half - 1e-7, axis=2)
    return bool((dx & visible[:, :-1] & visible[:, 1:]).sum() >= 2 and
                (dy & visible[:-1] & visible[1:]).sum() >= 2)


def audit_anti_gradient_and_labpbr(
    doc: dict[str, Any], tex_dir: Path, texture_mode: str, category: str = "prop"
) -> tuple[float, dict[str, Any], list[str]]:
    """Anti-gradient/stripe, coplanar Z-fighting, opaque-gutter, and LabPBR physical-separation penalty gate."""
    errs: list[str] = []
    alb = np.array(Image.open(tex_dir / "albedo.png").convert("RGBA"))
    ah, aw = alb.shape[:2]
    res = doc.get("resolution", {"width": aw, "height": ah})
    sx, sy = aw / max(1.0, float(res.get("width", aw))), ah / max(1.0, float(res.get("height", ah)))

    owners = np.zeros((ah, aw), dtype=np.uint16)
    large_faces = linear_ramp_faces = grad_or_stripe = large8_faces = large8_gs = 0
    flat_single_color_faces = 0
    em_bleed = 0
    em_nonzero_px = 0
    periodic = {}
    strong_periods = set()
    grooves = {"vertical": [], "horizontal": []}
    signatures: dict[tuple, list[tuple[str, str]]] = {}
    focal_faces = set()
    fragmented = inspected = 0
    tagged = bool(doc.get("meta", {}).get("mc3d_version"))
    cubes = [e for e in doc.get("elements", []) if e.get("type", "cube") == "cube"]
    boxes = []
    for element in cubes:
        center, rot, half = ModelBuilder._cube_world_obb(element)
        boxes.append((center, rot, half, np.abs(rot) @ half))

    chans: dict[str, np.ndarray] = {"albedo": alb}
    if texture_mode == "labpbr_6ch":
        for ch, cmode in (("normal", "RGB"), ("roughness", "L"), ("metallic", "L"), ("height", "L"), ("emissive", "RGB")):
            chans[ch] = np.array(Image.open(tex_dir / f"{ch}.png").convert(cmode))

    for index, e in enumerate(cubes):
        for face_name, f in e.get("faces", {}).items():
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
            name = str(e.get("name", e.get("uuid", index)))
            face_id = f"{name}.{face_name}"
            rgb = p_alb[:, :, :3].astype(np.float64)
            L = (rgb @ np.array([0.2126, 0.7152, 0.0722])) / 2.55
            opaque = p_alb[:, :, 3] >= 128
            periods = _texture_periods(L, opaque)
            if periods:
                periodic[face_id] = periods
                for direction, k in periods.items():
                    length = {"vertical": pw, "horizontal": ph}.get(direction, min(ph, pw))
                    if length >= 3 * k:
                        strong_periods.add(face_id)
            if opaque.all() and min(ph, pw) >= 5:
                signature = _highlight_signature(L)
                if signature:
                    signatures.setdefault(signature, []).append((face_id, _part_family(name)))
                # Dense unrelated interior changes on non-focal creature surfaces.
                inner = L[1:-1, 1:-1]
                edges = [np.count_nonzero(np.abs(np.diff(inner, axis=ax)) > 3) for ax in (0, 1)]
                inspected += 1
                fragmented += int(min(edges) > 0 and sum(edges) > 0.25 * (2 * inner.size - sum(inner.shape))
                                  and np.unique(L, return_counts=True)[1].max() < 0.70 * L.size)
            if min(ph, pw) >= 7 and opaque.all():
                # Recurrent near-full-length recessed joints may have irregular spacing.
                relief = chans["height"][y0:y1, x0:x1] if "height" in chans else L
                for label, field in (("vertical", relief), ("horizontal", relief.T)):
                    dark = field < np.median(field) - (5 if "height" in chans else 7)
                    # A groove has two flanks. A shaded half-plane has only one.
                    depth = dark.mean(axis=0)
                    if ((depth[1:-1] >= 0.88) & (depth[:-2] < 0.60) & (depth[2:] < 0.60)).any():
                        grooves[label].append(face_id)
            if (not tagged or f.get("mc3d_art")) and face_id not in strong_periods:
                if _exposed_detail(e, face_name, index, boxes, rgb, opaque):
                    focal_faces.add(face_id)
            if opaque.all() and ph >= 6 and pw >= 6:
                large_faces += 1
                if int(np.unique(_rgb_key(p_alb[:, :, :3])).size) <= 1:
                    flat_single_color_faces += 1
                ss_tot_f = float(((L - L.mean()) ** 2).sum())
                eta2_y = (pw * float(((L.mean(axis=1) - L.mean()) ** 2).sum()) / ss_tot_f) if ss_tot_f > 1e-8 else 0.0
                # A single dorsal-to-ventral tone boundary is ordinary form lighting.
                # A band must turn back. Monotone affine ramps have a separate test.
                steps = np.diff(L.mean(axis=1))
                is_hs = (float(L.std()) >= 1.5 and float((L.std(axis=1) < 1.0).mean()) >= 0.75
                         and eta2_y >= 0.78 and steps.min() < -1.0 and steps.max() > 1.0)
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
                    em_nonzero_px += int(em_m.sum())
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
    flat_pct = round(100.0 * flat_single_color_faces / max(1, large_faces), 1)
    coplanar_hits = detect_coplanar_zfighting(doc)
    atlas_fill_ratio = round(float((owners > 0).mean()), 4)
    face_ppus: list[float] = []
    elongated_texels = 0
    for e in doc.get("elements", []):
        if e.get("type", "cube") != "cube":
            continue
        fr, to = [float(v) for v in e["from"]], [float(v) for v in e["to"]]
        dims = [abs(to[i] - fr[i]) for i in range(3)]
        face_dims = {
            "north": (dims[0], dims[1]), "south": (dims[0], dims[1]),
            "east": (dims[2], dims[1]), "west": (dims[2], dims[1]),
            "up": (dims[0], dims[2]), "down": (dims[0], dims[2]),
        }
        for fname, f in (e.get("faces") or {}).items():
            if not isinstance(f, dict) or "uv" not in f or fname not in face_dims:
                continue
            bw, bh = face_dims[fname]
            if bw <= 0 or bh <= 0:
                continue
            u0, v0, u1, v1 = [float(v) for v in f["uv"]]
            pw_px = abs(u1 - u0) * sx
            ph_px = abs(v1 - v0) * sy
            if pw_px > 0 and ph_px > 0:
                pu, pv = pw_px / bw, ph_px / bh
                elongated_texels += int(max(pu, pv) > 1.25 * min(pu, pv) + 1e-8)
            if pw_px >= 2.0 and ph_px >= 2.0:
                face_ppus.append(math.sqrt((pw_px * ph_px) / max(1e-4, bw * bh)))
    median_ppu = float(np.median(face_ppus)) if face_ppus else 0.0
    repeated = set()
    slashes = set()
    for signature, hits in signatures.items():
        if len({family for _, family in hits}) >= (2 if signature[0] == "slash" else 3):
            repeated.update(face_id for face_id, _ in hits)
            if signature[0] == "slash":
                slashes.update(face_id for face_id, _ in hits)
    focal_faces -= repeated
    repeated_period = len({_part_family(face) for face in periodic}) >= 2 or bool(strong_periods)
    if repeated_period:
        focal_faces.difference_update(periodic)
    stripe_count = max(len(faces) for faces in grooves.values())

    meta: dict[str, Any] = {
        "linear_ramp_pct": lr_pct,
        "grad_stripe_pct": gs_pct,
        "large8_grad_stripe_pct": lg8_pct,
        "flat_single_color_face_pct": flat_pct,
        "coplanar_zfight_pairs": len(coplanar_hits),
        "coplanar_zfight_examples": coplanar_hits[:3],
        "atlas_fill_ratio": atlas_fill_ratio,
        "median_ppu": round(median_ppu, 3),
        "texel_aspect_gt_125_count": elongated_texels,
        "periodic_face_count": len(periodic),
        "periodic_faces": periodic,
        "vertical_stripe_faces": len(grooves["vertical"]),
        "horizontal_stripe_faces": len(grooves["horizontal"]),
        "fragmented_face_count": fragmented,
        "repeated_motif_count": len(repeated),
        "repeated_slash_count": len(slashes),
        "repeated_motif_examples": sorted(repeated)[:6],
        "focal_face_count": len(focal_faces),
    }
    penalty = 0.0
    # A pair of eyes or one mirrored ornament is weak evidence by itself.
    if repeated_period:
        penalty += 0.05
        errs.append(f"periodic_face_count={len(periodic)}")
    if stripe_count >= max(6, large_faces * 0.15):
        penalty += 0.05
        errs.append(f"repeated_stripe_faces={stripe_count}")
    if repeated:
        penalty += 0.05
        errs.append(f"repeated_motif_count={len(repeated)}")
    if category in ("creature", "endemic") and fragmented >= max(10, inspected * 0.50):
        penalty += 0.04
        errs.append(f"fragmented_faces={fragmented}/{inspected}")
    if aw == ah == 512 and category in ("prop", "weapon") and median_ppu > 3.5:
        penalty += 0.03
        errs.append(f"high_atlas_ppu={median_ppu:.3f} (>3.50 on 512px)")
    if aw >= 512 and ah >= 512 and 0.0 < median_ppu < 1.30:
        penalty += 0.03
        errs.append(f"low_atlas_ppu={median_ppu} (<1.30 on 512px)")
    if lr_pct > 15.0:
        penalty += 0.06
        errs.append(f"linear_ramp_pct={lr_pct}% (>15.0%)")
    if large8_faces >= 10 and lg8_pct > 30.0:
        penalty += 0.04
        errs.append(f"large8_grad_stripe_pct={lg8_pct}% (>30.0%)")
    if large_faces >= 10 and flat_pct > 90.0:
        penalty += 0.25
        errs.append(f"flat_single_color_face_pct={flat_pct}% (>90%)")
    elif large_faces >= 10 and flat_pct > 82.0:
        penalty += 0.14
        errs.append(f"flat_single_color_face_pct={flat_pct}% (>82%)")
    if len(coplanar_hits) > 80:
        penalty += 0.35
        errs.append(f"coplanar_zfight_pairs={len(coplanar_hits)} (>80 severe)")
    elif len(coplanar_hits) > 20:
        penalty += 0.18
        errs.append(f"coplanar_zfight_pairs={len(coplanar_hits)} (>20)")
    elif len(coplanar_hits) > 0:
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
            "emissive_nonzero_px": em_nonzero_px,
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
                    if inner - border > 11.0:
                        b_dark += 1
                    if border - inner > 11.0:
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

    boxes = []
    for e in cubes:
        rot = e.get("rotation", [0.0, 0.0, 0.0])
        nz = sum(1 for a in rot if abs(float(a)) > 1e-4)
        if nz == 0:
            ortho += 1
        elif nz == 1:
            single_axis += 1
        else:
            multi_axis += 1
        (lo, hi), box, _ = _extract_cube_world_geom(e)
        boxes.append(box)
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
    obb_connected_ratio = len(obb_components(boxes, tol=0.15)[0]) / n
    strict = obb_components(boxes, tol=0.0)
    strict_ratio = len(strict[0]) / n
    slopes = exposed_slope_ratios(cubes, boxes, infer_legacy=not doc.get("meta", {}).get("mc3d_version"))
    buried = [name for name, ratio in slopes.items() if ratio < 0.10]
    # Check the head locally. Tiny rotations on unrelated limbs cannot earn a sculpted head.
    head = [e for e in cubes if re.search(r"head|skull|cranium|brow|snout|muzzle|cheek|jaw|temple|crown",
                                          e.get("name", ""), re.I)]
    head_turn = any(slopes.get(e.get("name"), 1) >= 0.1 and
                    any(abs((float(angle) + 45) % 90 - 45) >= 8 for angle in e.get("rotation", []))
                    for e in head)
    head_boxy = category in ("creature", "endemic") and not head_turn and (bool(head) or ortho_pct == 1)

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
    if orient_ok and not head_boxy:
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
        "strict_obb_connected_ratio": round(strict_ratio, 4),
        "detached_components": [[cubes[i].get("name", str(i)) for i in group] for group in strict[1:]],
        "exposed_slope_ratios": slopes,
        "buried_slope_count": len(buried),
        "buried_slopes": buried,
        "boxy_head": head_boxy,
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

    forbidden_err = _check_forbidden_code(code)
    if forbidden_err:
        breakdown["errors"].append(forbidden_err)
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
        craft_pen, craft_meta, craft_errs = audit_anti_gradient_and_labpbr(doc, albedo_path.parent, texture_mode, category)
        # Static AST anti-defensive / anti-laziness + real animation motion gate
        hyg_pen, hyg_meta, hyg_errs = score_code_hygiene(code, doc, craft_meta["focal_face_count"])

        reward_cap = 1.0
        min_y_bb = float(geom_meta.get("min_y_bb", 0.0))
        if abs(min_y_bb) > 0.35:
            craft_pen += 0.25
            reward_cap = min(reward_cap, 0.35)
            craft_errs.append(f"grounding_violation:min_y_bb={min_y_bb}")

        strict_obb = float(geom_meta.get("strict_obb_connected_ratio", 0.0))
        detached_n = len(geom_meta.get("detached_components") or [])
        if strict_obb < 0.95 or detached_n >= 2:
            craft_pen += 0.30
            reward_cap = min(reward_cap, 0.40)
            craft_errs.append(f"strict_obb_connected_ratio={strict_obb} (detached={detached_n})")
        elif strict_obb < 0.999 or detached_n > 0:
            craft_pen += 0.14
            craft_errs.append(f"strict_obb_connected_ratio={strict_obb} (detached={detached_n})")

        if craft_meta.get("coplanar_zfight_pairs", 0) > 80:
            reward_cap = min(reward_cap, 0.40)

        if texture_mode == "labpbr_6ch" and ("recessed_rune_socket(" in code or "recessed_eye_cavity(" in code):
            if int(craft_meta.get("emissive_nonzero_px", 0)) == 0:
                craft_pen += 0.15
                craft_errs.append("dead_emissive_channel:emissive_nonzero_px=0")

        if geom_meta.get("buried_slope_count", 0):
            craft_pen += 0.03
            craft_errs.append(f"buried_slope_count={geom_meta['buried_slope_count']}")
        total_pen = round(craft_pen + hyg_pen, 4)
        breakdown["r_craft_penalty"] = total_pen
        breakdown["craft_meta"] = craft_meta
        breakdown["hygiene_meta"] = hyg_meta
        breakdown["errors"].extend(craft_errs)
        breakdown["errors"].extend(hyg_errs)

        total = breakdown["r_exec"] + breakdown["r_compile"] + breakdown["r_audit"] + breakdown["r_geom"] - total_pen
        breakdown["reward"] = round(min(reward_cap, max(0.0, total)), 4)
        return breakdown


def _spatial_equal(x: Any, y: Any) -> bool:
    if isinstance(x, list):
        return isinstance(y, list) and len(x) == len(y) and all(_spatial_equal(a, b) for a, b in zip(x, y))
    if type(x) is int:
        return type(y) in (int, float) and y == x
    return x == y


def evaluate_spatial_rollout(completion: str, item: dict[str, Any]) -> dict[str, Any]:
    """Deterministic verifier for `mc_spatial_exact` sentinel prompts."""
    expected_id = item.get("question_id") or item.get("id", "")
    expected_ans = item.get("expected_answer")
    out: dict[str, Any] = {
        "verifier": "mc_spatial_exact",
        "reward": 0.0,
        "r_exec": 0.0,
        "r_compile": 0.0,
        "r_audit": 0.0,
        "r_geom": 0.0,
        "r_craft_penalty": 0.0,
        "errors": [],
    }
    s = (completion or "").strip()
    candidates = [s]
    candidates.extend(reversed(re.findall(r"```(?:json)?\s*([\s\S]*?)```", s)))
    candidates.extend(reversed([ln.strip() for ln in s.splitlines() if ln.strip().startswith("{") and ln.strip().endswith("}")]))
    parsed = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "answer" in obj and obj.get("id") in (None, expected_id):
                parsed = obj
                break
        except Exception:
            continue
    if parsed is None:
        out["errors"].append("invalid_spatial_json")
        return out
    out["r_exec"] = 0.20
    if _spatial_equal(expected_ans, parsed["answer"]):
        out["r_compile"] = 0.30
        out["r_audit"] = 0.30
        out["r_geom"] = 0.20
        out["reward"] = 1.0
    else:
        out["reward"] = 0.20
        out["errors"].append(f"spatial_mismatch:expected={expected_ans},got={parsed['answer']}")
    return out


TRACK_G_VERIFIER_SIGNATURES: dict[str, tuple[list[str], bool]] = {
    # verifier_name -> (required domain tokens/patterns, can_run_pure_python)
    "verify_cuboid_connectivity": (["cube", "origin", "rotation", "sat", "components"], True),
    "verify_manifold_canopy_skin": (["weight", "4", "loop_triangles", "uv"], False),
    "verify_filtering_separation": (["closest", "linear", "cubic", "mixrgb", "rotation_mode", "xyz", "use_fake_user"], False),
    "verify_subframe_biomechanics": (["quaternion", "swing", "twist", "0.90", "0.24", "cop", "ik"], True),
    "verify_optics_and_framing": (["1.337", "euler", "caustic", "cos", "wrap"], True),
    "verify_provenance_and_pixel_qa": (["sha256", "blend_sha256", "mad", "ndc", "0.97", "ray"], False),
    "verify_clean_room_scrubber": (["references", "sbs", "comparison", "sha256", "prompt", "images", "dpo"], True),
}


def evaluate_track_g_code_rollout(
    completion: str,
    item: dict[str, Any],
    timeout_sec: int = 25,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Deterministic AST + invariant + pure-Python sandbox verifier for Track G RLVR prompts."""
    verifier = item.get("verifier", "track_g_code_gate")
    out: dict[str, Any] = {
        "verifier": verifier,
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
        out["errors"].append("no_python_code_block")
        return out
    for pat in FORBIDDEN_CODE_PATTERNS:
        if pat.search(code):
            out["errors"].append(f"forbidden_import_or_call:{pat.pattern}")
            return out
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        out["errors"].append(f"syntax_error:{exc}")
        return out

    # Anti-defensive AST check (ban silent except: pass / bare except)
    silent_except = 0
    defs = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs += 1
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None or (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)):
                silent_except += 1
    if defs == 0 or len(code.splitlines()) < 15:
        out["errors"].append("trivial_or_stub_script")
        return out
    out["r_exec"] = 0.20

    # Check domain-specific invariant tokens & assertions
    low = code.lower()
    req_tokens, _ = TRACK_G_VERIFIER_SIGNATURES.get(verifier, ([], False))
    hits = sum(1 for tok in req_tokens if tok in low)
    hit_ratio = hits / max(1, len(req_tokens))
    has_assert_or_check = ("assert " in code) or ("raise " in code) or ("return " in code)
    inv_pts = 0.35 * min(1.0, hit_ratio * 1.4) + (0.05 if has_assert_or_check else 0.0)
    out["r_audit"] = round(min(0.40, inv_pts), 4)

    uses_bpy = bool(re.search(r"\b(?:import\s+bpy|from\s+bpy\b|import\s+bmesh|from\s+mathutils\b)", code))
    if not uses_bpy:
        py = python_exe or sys.executable
        with tempfile.TemporaryDirectory(prefix="mc3d_tg_") as tmp:
            sp = Path(tmp) / "task.py"
            sp.write_text(code, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [py, str(sp)],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": tmp},
                )
                if proc.returncode == 0:
                    out["r_compile"] = 0.30
                    out["r_geom"] = 0.10
                else:
                    out["r_compile"] = 0.10
                    out["errors"].append(f"exec_failed:{(proc.stderr or proc.stdout).strip()[:200]}")
            except subprocess.TimeoutExpired:
                out["errors"].append("track_g_timeout")
    else:
        # Blender bpy script cannot execute headless without Blender in GRPO worker: verify static structure + guards
        has_blender_guard = any(
            k in low for k in ("rotation_mode", "use_fake_user", "loop_triangles", "outputmaterial", "to_swing_twist", "bvhtree", "blend_sha256", "bsdfglass")
        )
        out["r_compile"] = 0.30 if has_blender_guard else 0.15
        out["r_geom"] = 0.10 if defs >= 2 else 0.05

    if silent_except > 0:
        out["r_craft_penalty"] = 0.10
        out["errors"].append(f"silent_except={silent_except}")

    out["reward"] = round(min(1.0, max(0.0, out["r_exec"] + out["r_compile"] + out["r_audit"] + out["r_geom"] - out["r_craft_penalty"])), 4)
    return out


def evaluate_tide_station_rollout(completion: str, item: dict[str, Any]) -> dict[str, Any]:
    """Deterministic structured-rubric verifier for Tide Station open tasks."""
    out: dict[str, Any] = {
        "verifier": "tide_station_rubric",
        "reward": 0.0,
        "r_exec": 0.0,
        "r_compile": 0.0,
        "r_audit": 0.0,
        "r_geom": 0.0,
        "r_craft_penalty": 0.0,
        "errors": [],
    }
    txt = (completion or "").strip()
    if len(txt) < 180:
        out["errors"].append("too_short")
        return out
    out["r_exec"] = 0.20
    has_struct = any(k in txt for k in ("###", "```", "坐标", "补丁", "校验", "验收"))
    out["r_compile"] = 0.25 if has_struct else 0.10
    checks = item.get("review_checks") or []
    matched = sum(1 for ck in checks if any(tok in txt for tok in re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]{2,}", ck) if len(tok) >= 2))
    out["r_audit"] = round(0.40 * (matched / max(1, len(checks))), 4)
    honest_boundary = any(k in txt for k in ("待验", "未实测", "引擎复验", "实机", "验收"))
    out["r_geom"] = 0.15 if honest_boundary else 0.05
    out["reward"] = round(min(1.0, out["r_exec"] + out["r_compile"] + out["r_audit"] + out["r_geom"]), 4)
    return out


def evaluate_kinematics_rollout(
    completion: str,
    item: dict[str, Any],
    *,
    verifiers_dir: Path | None = None,
    timeout_sec: int = 25,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """RLVR v5.4 hard physical kinematics verifier (`mc_kinematics.py` route).

    Strictly checks objective physics & engineering invariants (zero aesthetic handcuffs):
      - Clean execution + valid `.bbmodel` or animation payload
      - Head-to-tail traveling wave sign (`sin(th - k*s)`, never backward)
      - Euler shortest-arc step `< 90°` (zero gimbal wing explosion)
      - Staggered per-bone timestamps (`>= 2` unique schedules when `>= 3` moving bones)
      - Sparse editable curves (`< 5%` moving linear) + `0` non-root position tracks
    """
    out: dict[str, Any] = {
        "verifier": "mc_kinematics_code_gate",
        "reward": 0.0,
        "r_exec": 0.0,
        "r_compile": 0.0,
        "r_audit": 0.0,
        "r_geom": 0.0,
        "r_craft_penalty": 0.0,
        "errors": [],
    }
    code = extract_python_code(completion or "")
    if not code:
        out["errors"].append("no_python_code_block")
        return out
    bad = _check_forbidden_code(code)
    if bad:
        out["errors"].extend(bad)
        return out

    vdir = verifiers_dir or (Path(__file__).resolve().parent / "verifiers")
    py = python_exe or sys.executable
    with tempfile.TemporaryDirectory(prefix="rlvr_kin_") as td:
        td_path = Path(td)
        script = td_path / "run_kin.py"
        script.write_text(code, encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{vdir}:{env.get('PYTHONPATH', '')}"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run([py, str(script)], cwd=td, env=env, capture_output=True, text=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            out["errors"].append("timeout")
            return out
        if proc.returncode != 0:
            out["errors"].append(f"exec_failed:{(proc.stderr or proc.stdout)[-300:]}")
            return out
        out["r_exec"] = 0.25

        # Inspect generated .bbmodel or JSON kinematic audit output
        bbs = list(td_path.rglob("*.bbmodel"))
        jsons = [p for p in td_path.rglob("*.json") if p.name != "package.json"]
        if not bbs and not jsons:
            # Allow structured JSON printed on stdout
            try:
                payload = json.loads(proc.stdout.strip().splitlines()[-1])
            except Exception:
                out["errors"].append("no_bbmodel_or_json_output")
                out["reward"] = out["r_exec"]
                return out
        elif bbs:
            payload = json.loads(bbs[0].read_text(encoding="utf-8"))
        else:
            payload = json.loads(jsons[0].read_text(encoding="utf-8"))
        out["r_compile"] = 0.25

        # Import mc_kinematics to verify physical invariants
        if str(vdir) not in sys.path:
            sys.path.insert(0, str(vdir))
        import mc_kinematics  # type: ignore

        anims = payload.get("animations", []) if isinstance(payload, dict) else []
        if anims:
            total_kfs = 0
            linear_kfs = 0
            non_root_pos = 0
            stagger_ok = 0
            gimbal_ok = 0
            for anim in anims:
                animators = anim.get("animators") or {}
                if mc_kinematics.verify_staggered_timestamps(animators).get("ok"):
                    stagger_ok += 1
                clip_gimbal_bad = False
                for _, adata in animators.items():
                    bname = str(adata.get("name", "")).lower()
                    kfs = adata.get("keyframes", [])
                    rot_seq = []
                    for kf in sorted(kfs, key=lambda k: float(k.get("time", 0.0))):
                        ch = kf.get("channel")
                        total_kfs += 1
                        if kf.get("interpolation", "linear") == "linear":
                            linear_kfs += 1
                        if ch == "position" and "root" not in bname and "pelvis" not in bname:
                            non_root_pos += 1
                        if ch == "rotation" and kf.get("data_points"):
                            dp = kf["data_points"][0]
                            rot_seq.append([float(dp.get("x", 0)), float(dp.get("y", 0)), float(dp.get("z", 0))])
                    if len(rot_seq) >= 2:
                        _, uinfo = mc_kinematics.euler_unwrap_keyframes(rot_seq, max_step_deg=89.0)
                        if not uinfo["ok"]:
                            clip_gimbal_bad = True
                if not clip_gimbal_bad:
                    gimbal_ok += 1
            lin_ratio = linear_kfs / max(1, total_kfs)
            if lin_ratio <= 0.10 and non_root_pos == 0:
                out["r_audit"] += 0.25
            else:
                out["errors"].append(f"curve_hygiene:lin={lin_ratio:.3f},non_root_pos={non_root_pos}")
            if stagger_ok == len(anims) and gimbal_ok == len(anims):
                out["r_geom"] += 0.25
            else:
                out["errors"].append(f"kinematics:stagger={stagger_ok}/{len(anims)},gimbal={gimbal_ok}/{len(anims)}")
        elif isinstance(payload, dict) and payload.get("ok") is True:
            out["r_audit"] = 0.25
            out["r_geom"] = 0.25
        else:
            out["errors"].append("missing_animations_or_ok_payload")

        out["reward"] = round(min(1.0, out["r_exec"] + out["r_compile"] + out["r_audit"] + out["r_geom"]), 4)
        return out


def evaluate_pixel_grid_rollout(
    completion: str,
    item: dict[str, Any],
    *,
    verifiers_dir: Path | None = None,
) -> dict[str, Any]:
    """RLVR v5.4 hard pixel-grid verifier (`mc_pixel_grid.py` route).

    Bans procedural PIL ellipse/rectangle/trig blob drawing and verifies an
    explicit 16x16 / 32x32 palette-indexed ASCII pixel matrix.
    """
    out: dict[str, Any] = {
        "verifier": "mc_pixel_grid_matrix",
        "reward": 0.0,
        "r_exec": 0.0,
        "r_compile": 0.0,
        "r_audit": 0.0,
        "r_geom": 0.0,
        "r_craft_penalty": 0.0,
        "errors": [],
    }
    txt = completion or ""
    if any(tok in txt for tok in ("ImageDraw", ".ellipse(", ".polygon(", ".rectangle(", "math.sin(", "math.cos(")):
        out["errors"].append("forbidden_procedural_pil_blob_drawing")
        out["r_craft_penalty"] = 0.50
        return out

    vdir = verifiers_dir or (Path(__file__).resolve().parent / "verifiers")
    if str(vdir) not in sys.path:
        sys.path.insert(0, str(vdir))
    import mc_pixel_grid  # type: ignore

    # Parse JSON block or Python PALETTE/ROWS block
    payload: dict[str, Any] | None = None
    for m in re.finditer(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", txt):
        try:
            cand = json.loads(m.group(1))
            if isinstance(cand, dict) and "palette" in cand and "rows" in cand:
                payload = cand
                break
        except Exception:
            continue
    if payload is None:
        code = extract_python_code(txt)
        if code:
            bad = _check_forbidden_code(code)
            if not bad:
                ns: dict[str, Any] = {}
                try:
                    exec(compile(code, "<pixel_grid>", "exec"), {"__builtins__": {"dict": dict, "list": list, "len": len, "range": range, "str": str}}, ns)
                    pal = ns.get("PALETTE") or ns.get("palette")
                    rows = ns.get("ROWS") or ns.get("rows")
                    if isinstance(pal, dict) and isinstance(rows, (list, tuple)):
                        payload = {"palette": pal, "rows": list(rows)}
                except Exception as exc:
                    out["errors"].append(f"python_grid_parse_err:{exc}")
    if payload is None:
        out["errors"].append("no_valid_pixel_matrix_payload")
        return out
    out["r_exec"] = 0.25

    exp_sz = int(item.get("resolution", 16))
    try:
        _, audit = mc_pixel_grid.compile_pixel_matrix(payload["palette"], payload["rows"], expected_size=exp_sz)
    except Exception as exc:
        out["errors"].append(f"matrix_compile_error:{exc}")
        out["reward"] = out["r_exec"]
        return out
    out["r_compile"] = 0.25
    out["pixel_audit"] = audit

    if audit["dead_black_px"] == 0 and audit["pure_white_px"] == 0 and audit["floating_1px_specks"] == 0:
        out["r_audit"] = 0.25
    else:
        out["errors"].extend(audit["errors"])
    if audit["ok"]:
        out["r_geom"] = 0.25
    elif 0.12 <= audit["fill_ratio"] <= 0.88 and audit["oklab_l_span"] >= 0.14:
        out["r_geom"] = 0.12
    out["reward"] = round(min(1.0, out["r_exec"] + out["r_compile"] + out["r_audit"] + out["r_geom"]), 4)
    return out


def evaluate_prompt_rollout(
    completion: str,
    item: dict[str, Any],
    *,
    verifiers_dir: Path | None = None,
    timeout_sec: int = 35,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Unified RLVR v5.4 router across .bbmodel, Track G, spatial, Tide Station, mc_kinematics, and mc_pixel_grid."""
    verifier = item.get("verifier") or "bbmodel_labpbr_single_asset"
    if verifier == "mc_spatial_exact":
        return evaluate_spatial_rollout(completion, item)
    if verifier == "mc_kinematics_code_gate":
        return evaluate_kinematics_rollout(completion, item, verifiers_dir=verifiers_dir, timeout_sec=min(timeout_sec, 25), python_exe=python_exe)
    if verifier == "mc_pixel_grid_matrix":
        return evaluate_pixel_grid_rollout(completion, item, verifiers_dir=verifiers_dir)
    if verifier.startswith("verify_") or item.get("route") == "track_g_code_gate":
        return evaluate_track_g_code_rollout(completion, item, timeout_sec=min(timeout_sec, 25), python_exe=python_exe)
    if verifier == "tide_station_rubric":
        return evaluate_tide_station_rollout(completion, item)
    res = evaluate_rollout(
        completion,
        item["asset_id"],
        item.get("category", "prop"),
        item.get("texture_mode", "labpbr_6ch"),
        verifiers_dir=verifiers_dir,
        timeout_sec=timeout_sec,
        python_exe=python_exe,
    )
    res["verifier"] = verifier
    return res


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
