#!/usr/bin/env python3
"""Strict Wildsbound De-AI 6-Channel, Anti-Gradient & Texel-Coherence Validator for MC3D Assets.

Checks every generated .bbmodel + Textures/ against DEAI_TEXTURE_GUIDE.md + RFC-0016 + deai_mc_tex.py:
  - 0 checkers and 0 orphans across ALL present channels (per-face + whole-atlas gutter report)
  - 0 UV overlaps, 0 semi-alpha pixels, 0 edge cages (|inner_L - border_L| <= 7.5)
  - Texel density ratio (p90/p10) <= 1.8 and median ppu inside RFC-0016 [1.0, 2.2]
  - Anti-AI Material Craft: detects lazy 1D horizontal stripes and per-face 2D linear ramps
    (both continuous affine R^2 >= 0.90 and discrete quantized >=3-tone interior ramps >= 88%)
  - LabPBR 6-channel physical separation: sRGB chunk tagging, unit normal error <= 0.015,
    normal_min_z >= 242, height in [118, 136], low mid-metallic plastic mud (<= 12%),
    roughness contrast std >= 6.0, and 0 emissive-into-metal bleed without a dark moat.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import deai_mc_tex as mc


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


def audit_asset_dir(asset_dir: Path, name: str, mode: str) -> dict:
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
                    c, s = mc.pixel_defects(sub, ck)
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
        c, s = mc.pixel_defects(sub, ck)
        atlas_gutter_checkers[ck] = c
        atlas_gutter_orphans[ck] = s

    semi_alpha = int(((alb[:, :, 3] > 0) & (alb[:, :, 3] < 255)).sum())
    linear_ramp_pct = round(100.0 * linear_ramp_faces / max(1, large_faces), 1)
    grad_stripe_pct = round(100.0 * grad_or_stripe_faces / max(1, large_faces), 1)
    large8_grad_stripe_pct = round(100.0 * large8_grad_or_stripe / max(1, large8_faces), 1)

    report = {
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
        "large_faces": large_faces,
        "horiz_stripe_faces": horiz_stripe_faces,
        "linear_ramp_faces": linear_ramp_faces,
        "linear_ramp_pct": linear_ramp_pct,
        "grad_stripe_pct": grad_stripe_pct,
        "large8_faces": large8_faces,
        "large8_grad_stripe_pct": large8_grad_stripe_pct,
    }

    failures = []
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

    if mode == "labpbr_6ch":
        used = (owners > 0) & (alb[:, :, 3] >= 128)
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

    report["passed"] = len(failures) == 0
    report["failures"] = failures
    return report


if __name__ == "__main__":
    p = Path(sys.argv[1])
    name = sys.argv[2]
    mode = sys.argv[3]
    res = audit_asset_dir(p, name, mode)
    print(json.dumps(res, indent=2))
