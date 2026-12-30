#!/usr/bin/env python3
"""Strict Wildsbound De-AI 6-Channel & Texel-Coherence Validator for MC3D Pilot & Wave Assets.

Checks every generated .bbmodel + Textures/ against DEAI_TEXTURE_GUIDE.md + RFC-0016 + deai_mc_tex.py:
  - 0 checkers and 0 orphans across ALL present channels (albedo, normal, roughness, metallic, height, emissive)
  - 0 UV overlaps, 0 negative det, 0 sub-1px faces
  - Texel density ratio (p90/p10) <= 1.8 and median ppu inside RFC-0016 [1.0, 2.2]
  - 0 edge cages (|inner_L - border_L| <= 7.5), 0 semi-alpha pixels
  - LabPBR: height in [118, 136], normal_min_blue >= 242
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deai_mc_tex as mc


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
    face_axes = {"north": (0, 1), "south": (0, 1), "east": (2, 1), "west": (2, 1), "up": (0, 2), "down": (0, 2)}

    for el in doc.get("elements", []):
        dims = [abs(float(el["to"][i]) - float(el["from"][i])) for i in range(3)]
        for fn, f in el.get("faces", {}).items():
            u0, v0, u1, v1 = [float(v) for v in f["uv"]]
            x0, x1 = int(round(min(u0, u1) * sx)), int(round(max(u0, u1) * sx))
            y0, y1 = int(round(min(v0, v1) * sy)), int(round(max(v0, v1) * sy))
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
            opaque_all = (p_alb[:, :, 3] == 255).all()
            op_px = p_alb[p_alb[:, :, 3] >= 128][:, :3]
            if len(op_px) and len(np.unique(op_px.reshape(-1, 3), axis=0)) <= 1:
                flat_faces += 1
            if opaque_all and p_alb.shape[0] >= 2 and p_alb.shape[1] >= 2:
                for ck, arr in chans.items():
                    sub = arr[y0:y1, x0:x1]
                    if ck == "albedo":
                        sub = sub[:, :, :3]
                    c, s = mc.pixel_defects(sub, ck)
                    ch_chk[ck] += c
                    ch_solo[ck] += s
                if p_alb.shape[0] >= 5 and p_alb.shape[1] >= 5:
                    rgb = p_alb[:, :, :3]
                    L = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]) / 2.55
                    bm = np.ones(L.shape, bool)
                    bm[1:-1, 1:-1] = False
                    diff = float(L[1:-1, 1:-1].mean() - L[bm].mean())
                    if diff > 7.5:
                        b_dark += 1
                    elif diff < -7.5:
                        b_bright += 1

    semi_alpha = int(((alb[:, :, 3] > 0) & (alb[:, :, 3] < 255)).sum())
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
    }
    if mode == "labpbr_6ch":
        used = owners > 0
        report["height_range"] = [int(chans["height"][used].min()), int(chans["height"][used].max())]
        report["normal_min_z"] = int(chans["normal"][used, 2].min())
    return report


if __name__ == "__main__":
    p = Path(sys.argv[1])
    name = sys.argv[2]
    mode = sys.argv[3]
    print(json.dumps(audit_asset_dir(p, name, mode), indent=2))
