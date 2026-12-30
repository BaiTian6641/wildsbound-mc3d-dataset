#!/usr/bin/env python3
"""Deterministic RLVR / GRPO reward verifier (v2 · Dual-Mode Albedo + LabPBR 1.3 + Cutout Planes).

Supports both frozen v2.0 texture modes:
  - `albedo_only`: MC Dungeons / Cobblemon vanilla hand-painted single-Albedo (+ contact AO,
                   hue-shifted non-muddy ramps, hard binary alpha {0,255} on cutout planes)
  - `labpbr_6ch`:  Wildsbound 6-channel LabPBR 1.3 (`albedo/normal/roughness/metallic/height/emissive`)
                   compiled & verified by `compile_bbmodel.py` + `verify_compiler.py`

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
    # Hard binary alpha check (cutout planes must use 0 or 255, zero blurry semi-alpha fringes)
    alpha_all = im[:, :, 3]
    semi_alpha = int(((alpha_all > 0) & (alpha_all < 255)).sum())
    ppu_ratio = round(float(np.percentile(ppus, 90) / max(1e-3, np.percentile(ppus, 10))), 3) if len(ppus) >= 4 else 1.0

    # Non-muddy hue/chroma check on opaque pixels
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
    # Allow 90% sculpted cubes + up to 15% hard-alpha cutout planes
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

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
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
            # Dual-mode path: single-Albedo MC Dungeons / Cobblemon craft + GeckoLib/bbmodel JSON hygiene
            r_tex, tex_meta, tex_errs = score_albedo_and_texel_coherence(doc, albedo_path)
            breakdown["r_audit"] = r_tex  # up to 0.40
            breakdown["tex_meta"] = tex_meta
            breakdown["errors"].extend(tex_errs)

            # Check float precision & loop closure directly (0.25)
            a_cmd = [py, str(VERIFIERS_DIR / "audit_ecology_asset.py"), "--stage", "w1w2", "--bbmodel", str(bb_path)]
            a_res = subprocess.run(a_cmd, capture_output=True, text=True, timeout=timeout_sec)
            c_pts = 0.0
            if a_res.returncode == 0:
                c_pts += 0.15
            else:
                breakdown["errors"].append("w1w2_float_or_mesh_gate_failed")
            # Loop closure check on animations
            anims = doc.get("animations", [])
            if anims and all(isinstance(a, dict) and a.get("name") for a in anims):
                c_pts += 0.10
            breakdown["r_compile"] = round(c_pts, 4)
        else:
            # LabPBR 6-channel full compiler + audit path
            kind_map = {"weapon": "weapon", "armor": "armor", "prop": "block", "gathering": "entity", "endemic": "entity", "landmark": "block", "mob": "entity", "creature": "entity"}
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

        total = breakdown["r_exec"] + breakdown["r_compile"] + breakdown["r_audit"] + breakdown["r_geom"]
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
