#!/usr/bin/env python3
"""Independent verification harness for Wildsbound compiled GeckoLib + LabPBR 1.3 assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify compiled Wildsbound GeckoLib 5 + LabPBR 1.3 outputs.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--namespace", default="wildsbound_combat")
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--kind", default="weapon")
    parser.add_argument("--allow-legacy-layout", action="store_true", help="Allow historical GeckoLib 4 geo/ & animations/ paths")
    parser.add_argument("--allow-metal-lut", action="store_true", help="Allow intentional LabPBR metal LUT IDs 230..237")
    parser.add_argument("--no-block-item", action="store_true", help="Skip items/<id>.json check for state-only block variants")
    args = parser.parse_args()

    assets_ns = args.out / "assets" / args.namespace
    geo_v5 = assets_ns / "geckolib" / "models" / args.kind / f"{args.asset_id}.geo.json"
    anim_v5 = assets_ns / "geckolib" / "animations" / args.kind / f"{args.asset_id}.animation.json"
    if geo_v5.exists() and anim_v5.exists():
        geo_path, anim_path = geo_v5, anim_v5
    elif args.allow_legacy_layout:
        geo_path = assets_ns / "geo" / args.kind / f"{args.asset_id}.geo.json"
        anim_path = assets_ns / "animations" / args.kind / f"{args.asset_id}.animation.json"
    else:
        raise FileNotFoundError(f"Missing GeckoLib 5 model/animation at {geo_v5} or {anim_v5}")

    rig_path = args.out / "data" / args.namespace / "wildsbound" / "rigs" / f"{args.asset_id}.mhrig.json"
    tex_dir = assets_ns / "textures" / args.kind

    geo = json.loads(geo_path.read_bytes())
    g0 = geo["minecraft:geometry"][0]
    desc = g0["description"]
    assert float(desc.get("visible_bounds_width", 0.0)) >= 1.0, "Invalid visible_bounds_width!"
    assert float(desc.get("visible_bounds_height", 0.0)) >= 1.0, "Invalid visible_bounds_height!"
    bones = g0["bones"]

    # 1. Zero multi-axis bare cubes allowed in Bedrock .geo.json
    bare_multi = 0
    total_cubes = 0
    for b in bones:
        for c in b.get("cubes", []):
            total_cubes += 1
            rot = c.get("rotation", [0, 0, 0])
            if sum(1 for a in rot if abs(float(a)) > 1e-5) >= 2:
                bare_multi += 1
    assert bare_multi == 0, f"Found {bare_multi} unwrapped multi-axis cubes!"

    # 2. Animations valid JSON
    anims = json.loads(anim_path.read_bytes())
    assert anims["format_version"] == "1.8.0"

    # 3. Server headless rig valid
    rig = json.loads(rig_path.read_bytes())
    assert len(rig["parts"]) > 0, "Empty server OBB rig!"

    # 4. LabPBR 1.3 texture verification
    albedo = Image.open(tex_dir / f"{args.asset_id}.png")
    lab_n = Image.open(tex_dir / f"{args.asset_id}_n.png")
    lab_s = Image.open(tex_dir / f"{args.asset_id}_s.png")
    assert albedo.size == lab_n.size == lab_s.size, "LabPBR texture dimension mismatch!"

    s_arr = np.asarray(lab_s, dtype=np.uint8)
    assert s_arr.shape[2] == 4, "_s.png must be RGBA"
    # LabPBR rule: alpha channel must never be 0 (0 is invalid; 255 = no emission, 1..254 = emissive)
    assert int(s_arr[:, :, 3].min()) >= 1, "Invalid LabPBR _s alpha == 0 found!"
    g_ch = s_arr[:, :, 1]
    bad_mid_f0 = int(((g_ch >= 145) & (g_ch <= 229)).sum())
    assert bad_mid_f0 == 0, f"Invalid high dielectric F0 (_s.G in 145..229) px={bad_mid_f0}!"
    if not args.allow_metal_lut:
        lut_px = int(((g_ch >= 230) & (g_ch <= 237)).sum())
        assert lut_px == 0, f"Unauthorized hardcoded metal LUT (_s.G in 230..237) px={lut_px}!"

    if args.kind == "block" and not args.no_block_item and not args.allow_legacy_layout:
        c_item = assets_ns / "items" / f"{args.asset_id}.json"
        m_item = assets_ns / "models" / "item" / f"{args.asset_id}.json"
        assert c_item.is_file(), f"Missing NeoForge 26.1 client item definition: {c_item}"
        assert m_item.is_file(), f"Missing item model definition: {m_item}"

    # 5. Optional .mhskin weight normalization verification
    skin_path = args.out / "assets" / args.namespace / "skin" / args.kind / f"{args.asset_id}.mhskin.json"
    skin_meshes = 0
    if skin_path.exists():
        skin = json.loads(skin_path.read_bytes())
        skin_meshes = len(skin["skinned_meshes"])
        for m in skin["skinned_meshes"]:
            for wlist in m["weights"]:
                if wlist:
                    wsum = sum(w for _, w in wlist)
                    assert abs(wsum - 1.0) < 1e-3, f"Unnormalized weight sum: {wsum}"

    print(
        f"PASS: {args.asset_id} | cubes={total_cubes} | bones={len(bones)} | bare_multi_axis=0 | "
        f"anims={len(anims['animations'])} | server_parts={len(rig['parts'])} | "
        f"labpbr_size={albedo.size} | skinned_meshes={skin_meshes}"
    )


if __name__ == "__main__":
    main()
