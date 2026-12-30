#!/usr/bin/env python3
"""Automated W1W2 / T2 De-AI / A1 audit gate for Wildsbound ecology assets (MIT-NC)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image


def count_long_floats(obj) -> int:
    c = 0
    if isinstance(obj, float):
        s = f"{obj:.10f}".rstrip("0").rstrip(".")
        if "." in s and len(s.split(".")[1]) >= 5:
            return 1
    elif isinstance(obj, dict):
        for v in obj.values():
            c += count_long_floats(v)
    elif isinstance(obj, list):
        for v in obj:
            c += count_long_floats(v)
    return c


def singles_mask(rgb: np.ndarray) -> np.ndarray:
    key = (
        (rgb[:, :, 0].astype(np.int32) << 16)
        | (rgb[:, :, 1].astype(np.int32) << 8)
        | rgb[:, :, 2].astype(np.int32)
    )
    solo = np.ones(key.shape, bool)
    if key.size <= 1:
        return ~solo
    for axis in (0, 1):
        b, m = key.swapaxes(0, axis), solo.swapaxes(0, axis)
        unlike = b[1:] != b[:-1]
        m[:-1] &= unlike
        m[1:] &= unlike
    return solo


def checker_mask(rgb: np.ndarray) -> np.ndarray:
    key = (
        (rgb[:, :, 0].astype(np.int32) << 16)
        | (rgb[:, :, 1].astype(np.int32) << 8)
        | rgb[:, :, 2].astype(np.int32)
    )
    if key.shape[0] < 2 or key.shape[1] < 2:
        return np.zeros((0, 0), bool)
    p, q, r, s = key[:-1, :-1], key[:-1, 1:], key[1:, :-1], key[1:, 1:]
    return (p == s) & (q == r) & (p != q)


def luma(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]) / 2.55


def audit_geometry(doc: dict) -> dict:
    elems = doc.get("elements", [])
    cubes = [e for e in elems if e.get("type", "cube") == "cube"]
    meshes = [e for e in elems if e.get("type", "cube") != "cube"]
    xs, ys, zs = [], [], []
    min_thick = 999.0
    thin_lt_025 = 0
    for e in cubes:
        f, t = e["from"], e["to"]
        xs += [f[0], t[0]]
        ys += [f[1], t[1]]
        zs += [f[2], t[2]]
        mt = min(abs(t[i] - f[i]) for i in range(3))
        min_thick = min(min_thick, mt)
        if mt < 0.25:
            thin_lt_025 += 1
    dims = (
        [round(max(xs) - min(xs), 3), round(max(ys) - min(ys), 3), round(max(zs) - min(zs), 3)]
        if cubes
        else [0, 0, 0]
    )
    return {
        "cubes": len(cubes),
        "meshes": len(meshes),
        "groups": len(doc.get("groups", [])),
        "anims": [a.get("name") for a in doc.get("animations", [])],
        "long_floats": count_long_floats(doc),
        "dims_bb": dims,
        "min_y_bb": round(min(ys), 4) if ys else 0.0,
        "min_thick_bb": round(min_thick, 4) if cubes else 0.0,
        "thin_lt_025": thin_lt_025,
    }


def audit_textures(doc: dict, tex_dir: Path) -> dict:
    res = doc.get("resolution", {"width": 256, "height": 256})
    W, H = int(res["width"]), int(res["height"])
    albedo = np.array(Image.open(tex_dir / "albedo.png").convert("RGBA"))
    aw, ah = albedo.shape[1], albedo.shape[0]
    sx, sy = aw / max(1, W), ah / max(1, H)
    height = np.array(Image.open(tex_dir / "height.png").convert("L"))
    normal = np.array(Image.open(tex_dir / "normal.png").convert("RGB"))
    rough = np.array(Image.open(tex_dir / "roughness.png").convert("L"))
    metal = np.array(Image.open(tex_dir / "metallic.png").convert("L"))
    emissive = np.array(Image.open(tex_dir / "emissive.png").convert("RGB"))

    owners = np.zeros((ah, aw), np.uint16)
    neg_det = sub1 = solo = chk = dead_black = faces = hi_dl = b_dark = b_bright = 0
    used_h = []
    face_dls = []
    for e in doc.get("elements", []):
        if e.get("type", "cube") != "cube":
            continue
        for f in e.get("faces", {}).values():
            uv = f.get("uv")
            if not uv:
                continue
            u0, v0, u1, v1 = [float(v) for v in uv]
            if (u1 - u0) * (v1 - v0) <= 0:
                neg_det += 1
            if abs(u1 - u0) * sx < 1.0 or abs(v1 - v0) * sy < 1.0:
                sub1 += 1
            x0, x1 = max(0, int(round(min(u0, u1) * sx))), min(aw, int(round(max(u0, u1) * sx)))
            y0, y1 = max(0, int(round(min(v0, v1) * sy))), min(ah, int(round(max(v0, v1) * sy)))
            if x1 <= x0 or y1 <= y0:
                continue
            owners[y0:y1, x0:x1] += 1
            patch = albedo[y0:y1, x0:x1, :3]
            faces += 1
            solo += int(singles_mask(patch).sum())
            chk += int(checker_mask(patch).sum())
            dead_black += int(((patch[:, :, 0] == 0) & (patch[:, :, 1] == 0) & (patch[:, :, 2] == 0)).sum())
            L = luma(patch)
            dl = float(L.max() - L.min())
            face_dls.append(dl)
            if dl > 45.0:
                hi_dl += 1
            if patch.shape[0] >= 5 and patch.shape[1] >= 5:
                inner = L[1:-1, 1:-1].mean()
                bm = np.ones(L.shape, bool)
                bm[1:-1, 1:-1] = False
                border = L[bm].mean()
                if inner - border > 7.5:
                    b_dark += 1
                if border - inner > 7.5:
                    b_bright += 1
            used_h.append(height[y0:y1, x0:x1].ravel())
    uh = np.concatenate(used_h) if used_h else np.array([128])
    return {
        "tex_size": [aw, ah],
        "faces": faces,
        "neg_det": neg_det,
        "uv_overlaps": int((owners > 1).sum()),
        "sub1px_faces": sub1,
        "dead_black_px": dead_black,
        "singles_orphans": solo,
        "checker_2x2": chk,
        "median_dL": round(float(np.median(face_dls)), 2) if face_dls else 0.0,
        "p90_dL": round(float(np.percentile(face_dls, 90)), 2) if face_dls else 0.0,
        "hi_dL_faces": hi_dl,
        "border_darker_faces": b_dark,
        "border_brighter_faces": b_bright,
        "height_range": [int(uh.min()), int(uh.max())],
        "normal_min_z": int(normal[:, :, 2].min()),
        "rough_p10_50_90": np.percentile(rough, [10, 50, 90]).round(1).tolist(),
        "metal_gt180_px": int((metal > 180).sum()),
        "emissive_nonzero_px": int((emissive.max(axis=-1) > 0).sum()),
    }


def audit_anims(doc: dict) -> dict:
    report = {}
    for a in doc.get("animations", []):
        name = a.get("name", "unnamed")
        loop = a.get("loop", "once")
        length = float(a.get("length", 0.0))
        kf_total = 0
        non_linear = 0
        loop_mismatches = 0
        for anim in a.get("animators", {}).values():
            by_ch: dict[str, list] = {}
            for k in anim.get("keyframes", []):
                kf_total += 1
                if k.get("interpolation", "linear") not in ("linear", "step"):
                    non_linear += 1
                by_ch.setdefault(k.get("channel", ""), []).append(k)
            if loop == "loop" and length > 0:
                for ch, ks in by_ch.items():
                    ks = sorted(ks, key=lambda x: float(x["time"]))
                    if len(ks) >= 2 and abs(float(ks[0]["time"])) < 1e-4 and abs(float(ks[-1]["time"]) - length) < 1e-3:
                        p0 = ks[0]["data_points"][0]
                        p1 = ks[-1]["data_points"][-1]
                        mismatch = False
                        for ax in ("x", "y", "z"):
                            d = abs(float(p0.get(ax, 0)) - float(p1.get(ax, 0)))
                            if ch == "rotation":
                                rem = d % 360.0
                                d = min(rem, 360.0 - rem)
                            if d > 1e-3:
                                mismatch = True
                                break
                        if mismatch:
                            loop_mismatches += 1
        report[name] = {
            "loop": loop,
            "length_s": round(length, 4),
            "keyframes": kf_total,
            "non_linear": non_linear,
            "loop_mismatches": loop_mismatches,
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["w1w2", "t2", "a1"], required=True)
    ap.add_argument("--bbmodel", type=Path, required=True)
    ap.add_argument("--textures-dir", type=Path, default=None)
    ap.add_argument("--asset-id", type=str, default=None)
    ap.add_argument("--compile-out", type=Path, default=None)
    args = ap.parse_args()

    doc = json.loads(args.bbmodel.read_text(encoding="utf-8"))
    out = {"stage": args.stage, "geometry": audit_geometry(doc)}
    errors = []
    if out["geometry"]["meshes"] > 0:
        errors.append(f"meshes={out['geometry']['meshes']} (must be 0)")
    if out["geometry"]["long_floats"] > 0:
        errors.append(f"long_floats={out['geometry']['long_floats']} (must be 0)")

    if args.stage in ("t2", "a1"):
        if not args.textures_dir:
            errors.append("--textures-dir required for t2/a1")
        else:
            t = audit_textures(doc, args.textures_dir)
            out["textures"] = t
            if t["neg_det"] > 0:
                errors.append(f"neg_det={t['neg_det']}")
            if t["uv_overlaps"] > 0:
                errors.append(f"uv_overlaps={t['uv_overlaps']}")
            if t["dead_black_px"] > 0:
                errors.append(f"dead_black_px={t['dead_black_px']}")
            if t["checker_2x2"] > 0:
                errors.append(f"checker_2x2={t['checker_2x2']} (must be 0)")
            if t["singles_orphans"] > 0:
                errors.append(f"singles_orphans={t['singles_orphans']} (must be 0)")
            if t["height_range"][0] < 118 or t["height_range"][1] > 136:
                errors.append(f"height_range={t['height_range']} outside [118,136]")
            if t["normal_min_z"] < 239:
                errors.append(f"normal_min_z={t['normal_min_z']} (<239)")

        if args.compile_out and args.asset_id and args.textures_dir:
            repo = Path(__file__).resolve().parents[2]
            c = subprocess.run(
                [
                    sys.executable,
                    str(repo / "tools/asset_compiler/compile_bbmodel.py"),
                    "--input", str(args.bbmodel),
                    "--textures-dir", str(args.textures_dir),
                    "--namespace", "wildsbound_ecology",
                    "--asset-id", args.asset_id,
                    "--kind", "entity",
                    "--out", str(args.compile_out),
                ],
                capture_output=True, text=True,
            )
            if c.returncode != 0:
                errors.append(f"compile_bbmodel failed: {c.stderr.strip()}")
            else:
                v = subprocess.run(
                    [
                        sys.executable,
                        str(repo / "tools/asset_compiler/verify_compiler.py"),
                        "--namespace", "wildsbound_ecology",
                        "--asset-id", args.asset_id,
                        "--kind", "entity",
                        "--out", str(args.compile_out),
                    ],
                    capture_output=True, text=True,
                )
                out["compiler_verify"] = v.stdout.strip() or v.stderr.strip()
                if v.returncode != 0:
                    errors.append(f"verify_compiler failed: {v.stderr.strip()}")

    if args.stage == "a1":
        out["animations"] = audit_anims(doc)
        for aname, info in out["animations"].items():
            if info["loop_mismatches"] > 0:
                errors.append(f"loop_mismatch in {aname}: {info['loop_mismatches']}")

    out["errors"] = errors
    out["passed"] = len(errors) == 0
    print(json.dumps(out, ensure_ascii=False, indent=2))
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
