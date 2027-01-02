#!/usr/bin/python3
"""Extract pure human 16x16 JAPPA pixel-matrix gold & real procedural-blob DPO negatives for v4.4.

Writes strictly into `data/v4_4_work/pixel_grid_cache/` (private, gitignored).
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path("/Users/tianrui6641/Projects/wildsbound-mc3d-dataset")
OUT_DIR = ROOT / "data/v4_4_work/pixel_grid_cache"
JAR_PATH = Path("/Users/tianrui6641/.gradle/caches/neoformruntime/artifacts/minecraft_26.1.2_client.jar")
WILDSBOUND_ITEMS_DIRS = [
    Path("/Users/tianrui6641/Projects/Wildsbound/modules/wildsbound-core/src/main/resources/assets/wildsbound_core/textures/item"),
    Path("/Users/tianrui6641/Projects/Wildsbound/modules/wildsbound-ecology/src/main/resources/assets/wildsbound_ecology/textures/item"),
]

sys.path.insert(0, str(ROOT / "colab/verifiers"))
import mc_pixel_grid  # noqa: E402

# Curated 64 iconic JAPPA 16x16 items across weapons, tools, potions, flora, minerals, food, gear
TRAIN_ITEMS = [
    "iron_sword", "diamond_sword", "netherite_sword", "golden_sword",
    "iron_pickaxe", "diamond_pickaxe", "netherite_axe", "golden_hoe",
    "bow", "crossbow_standby", "trident", "mace",
    "iron_helmet", "diamond_chestplate", "netherite_boots", "leather_helmet",
    "apple", "golden_apple", "sweet_berries", "glow_berries",
    "carrot", "bread", "cooked_beef", "honey_bottle",
    "emerald", "diamond", "amethyst_shard", "echo_shard",
    "raw_gold", "raw_copper", "coal", "flint",
    "blaze_rod", "breeze_rod", "ender_pearl", "ender_eye",
    "spyglass", "compass_16", "lantern", "soul_lantern",
    "campfire", "brush", "shears", "fishing_rod",
    "lead", "name_tag", "saddle", "bucket",
    "lava_bucket", "water_bucket", "potion", "glass_bottle",
    "feather", "bone",
]
VAL_ITEMS = [
    "netherite_sword_alt_skip",  # placeholder skipped if missing
    "stone_sword", "diamond_axe", "golden_pickaxe", "arrow",
    "melon_slice", "pumpkin_pie", "lapis_lazuli", "quartz",
    "nether_star", "totem_of_undying", "torchflower_seeds", "prismarine_shard",
]

# Real Wildsbound script-generated blob items (a18eb73c) for negative visual DPO comparison
BLOB_NEG_PAIRS = [
    # (split, pair_id, jappa_gold_name, wildsbound_blob_stem, domain_label)
    ("train", "px_dpo_01_spyglass_vs_binoculars", "spyglass", "binoculars", "optical field tool"),
    ("train", "px_dpo_02_fishing_vs_hookslinger", "fishing_rod", "hook_slinger", "grapple/hook tool"),
    ("train", "px_dpo_03_lantern_vs_asteralantern", "lantern", "astera_pulley_lantern", "camp lantern"),
    ("train", "px_dpo_04_soullantern_vs_azuzlantern", "soul_lantern", "azuz_caged_oil_lantern", "caged oil lantern"),
    ("train", "px_dpo_05_sweetberries_vs_crimsonfruit", "sweet_berries", "crimson_fruit_node", "red berry cluster"),
    ("train", "px_dpo_06_glowberries_vs_ammonut", "glow_berries", "ammo_nut_berry_shrub", "berry shrub"),
    ("train", "px_dpo_07_bone_vs_bonepile", "bone", "bonepile", "bone gathering icon"),
    ("train", "px_dpo_08_honey_vs_honeyhive", "honey_bottle", "honey_hive", "honey/hive icon"),
    ("train", "px_dpo_09_amethyst_vs_iceshardgeode", "amethyst_shard", "iceshard_geode", "crystal geode"),
    ("train", "px_dpo_10_emerald_vs_jewellily", "emerald", "jewel_lily", "gem blossom"),
    ("train", "px_dpo_11_blaze_vs_dragonburst", "blaze_rod", "dragonburst_node", "fiery gathering icon"),
    ("train", "px_dpo_12_breeze_vs_frostburst", "breeze_rod", "frostburst_node", "frost gathering icon"),
    ("train", "px_dpo_13_flint_vs_groundingstone", "flint", "grounding_stone", "mineral stone"),
    ("train", "px_dpo_14_rawgold_vs_miningoutcrop", "raw_gold", "mining_outcrop", "ore outcrop"),
    ("train", "px_dpo_15_shears_vs_capturenet", "shears", "capture_net", "capture tool"),
    ("train", "px_dpo_16_coal_vs_oilwellcharred", "coal", "bonepile_oilwell_charred", "charred relic"),
    ("val", "px_dpo_17_val_prismarine_vs_fulgurite", "prismarine_shard", "fulgurite_cluster", "fulgurite crystal"),
    ("val", "px_dpo_18_val_quartz_vs_oilwellgeode", "quartz", "oilwell_geode", "oilwell crystal"),
    ("val", "px_dpo_19_val_netherstar_vs_ephemeral", "nether_star", "ephemeral_blossom", "glowing blossom"),
    ("val", "px_dpo_20_val_lapis_vs_chaliceweed", "lapis_lazuli", "chaliceweed", "aquatic flora"),
]


def render_pixel_card(png_path: Path, out_card: Path, zoom: int = 16) -> None:
    """Render a crisp 256x256 nearest-neighbor preview over neutral checkerboard for multimodal VLM eyes."""
    im = Image.open(png_path).convert("RGBA")
    w, h = im.size
    W, H = w * zoom, h * zoom
    bg = Image.new("RGBA", (W, H), (44, 48, 56, 255))
    draw = ImageDraw.Draw(bg)
    cell = max(8, zoom // 2)
    for y in range(0, H, cell):
        for x in range(0, W, cell):
            if ((x // cell) + (y // cell)) % 2 == 1:
                draw.rectangle([x, y, x + cell - 1, y + cell - 1], fill=(54, 58, 68, 255))
    up = im.resize((W, H), Image.Resampling.NEAREST)
    bg.alpha_composite(up)
    out_card.parent.mkdir(parents=True, exist_ok=True)
    bg.convert("RGB").save(out_card)


def find_blob_png(stem: str) -> Path | None:
    for d in WILDSBOUND_ITEMS_DIRS:
        p = d / f"{stem}.png"
        if p.is_file():
            return p
    return None


def main() -> None:
    assert JAR_PATH.is_file(), f"Missing Minecraft client JAR: {JAR_PATH}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = OUT_DIR / "jappa_pngs"
    cards_dir = OUT_DIR / "cards"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cards_dir.mkdir(parents=True, exist_ok=True)

    gold_records = []
    with zipfile.ZipFile(JAR_PATH) as zf:
        avail = {
            Path(n).stem: n
            for n in zf.namelist()
            if n.startswith("assets/minecraft/textures/item/") and n.endswith(".png")
        }
        for split, names in (("train", TRAIN_ITEMS), ("val", VAL_ITEMS)):
            for stem in names:
                zname = avail.get(stem)
                if not zname:
                    continue
                data = zf.read(zname)
                im = Image.open(io.BytesIO(data)).convert("RGBA")
                if im.size != (16, 16):
                    continue
                out_png = raw_dir / f"{stem}.png"
                im.save(out_png)
                dec = mc_pixel_grid.decompile_png_to_matrix(out_png, max_colors=20)
                if not dec["audit"]["ok"]:
                    continue
                card_path = cards_dir / f"gold_{stem}.png"
                render_pixel_card(out_png, card_path, zoom=16)
                gold_records.append({
                    "split": split,
                    "stem": stem,
                    "png": str(out_png),
                    "card": str(card_path),
                    "exact_lossless": dec["exact_lossless"],
                    "orig_unique_colors": dec["orig_unique_colors"],
                    "palette": dec["palette"],
                    "rows": dec["rows"],
                    "audit": dec["audit"],
                })

    blob_pairs = []
    gold_by_stem = {r["stem"]: r for r in gold_records}
    for split, pid, jstem, bstem, label in BLOB_NEG_PAIRS:
        if jstem not in gold_by_stem:
            continue
        bp = find_blob_png(bstem)
        if bp is None:
            continue
        bcard = cards_dir / f"blob_{bstem}.png"
        render_pixel_card(bp, bcard, zoom=16)
        bdec = mc_pixel_grid.decompile_png_to_matrix(bp, max_colors=20)
        blob_pairs.append({
            "split": split,
            "pair_id": pid,
            "label": label,
            "gold_stem": jstem,
            "blob_stem": bstem,
            "gold_card": gold_by_stem[jstem]["card"],
            "blob_card": str(bcard),
            "gold_palette": gold_by_stem[jstem]["palette"],
            "gold_rows": gold_by_stem[jstem]["rows"],
            "gold_audit": gold_by_stem[jstem]["audit"],
            "blob_palette": bdec["palette"],
            "blob_rows": bdec["rows"],
            "blob_audit": bdec["audit"],
        })

    manifest = {
        "train_gold": sum(1 for r in gold_records if r["split"] == "train"),
        "val_gold": sum(1 for r in gold_records if r["split"] == "val"),
        "train_blob_dpo": sum(1 for r in blob_pairs if r["split"] == "train"),
        "val_blob_dpo": sum(1 for r in blob_pairs if r["split"] == "val"),
        "gold_records": gold_records,
        "blob_pairs": blob_pairs,
    }
    (OUT_DIR / "pixel_grid_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"EXTRACTED PIXEL GOLD: train={manifest['train_gold']} val={manifest['val_gold']} | "
        f"BLOB DPO PAIRS: train={manifest['train_blob_dpo']} val={manifest['val_blob_dpo']}"
    )


if __name__ == "__main__":
    main()
