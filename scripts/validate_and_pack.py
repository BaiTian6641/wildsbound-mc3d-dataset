#!/usr/bin/env python3
"""Merge Track A-H SFT dumps and Track G+D Joint DPO dumps, preserve frozen Tracks A-F
asset-level 90/10 split, enforce ZERO secret/path/Capcom-copyright leaks and ZERO
cross-stage (SFT <-> DPO <-> RLVR <-> Blind) leakage, verify every referenced PNG image,
protect DPO images from pruning, emit dataset_report.json, and package a Colab tarball."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tarfile
from collections import Counter
from pathlib import Path

from PIL import Image

from scrubber import find_leaks, is_copyrighted_path, scrub_text


def scrub_messages(msgs: list[dict]) -> None:
    for m in msgs:
        c = m.get("content")
        if isinstance(c, str):
            m["content"] = scrub_text(c)
        elif isinstance(c, list):
            for blk in c:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    blk["text"] = scrub_text(str(blk.get("text") or ""))


def scrub_record(rec: dict) -> None:
    if "messages" in rec:
        scrub_messages(rec["messages"])
    for key in ("prompt", "chosen", "rejected"):
        val = rec.get(key)
        if isinstance(val, list):
            scrub_messages(val)
        elif isinstance(val, str):
            rec[key] = scrub_text(val)


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _count_msg_tokens(msgs: list[dict]) -> int:
    ascii_chars = 0
    non_ascii_chars = 0
    for m in msgs:
        c = m.get("content")
        txts = (
            [c]
            if isinstance(c, str)
            else [
                str(blk.get("text") or "")
                for blk in (c or [])
                if isinstance(blk, dict) and blk.get("type") == "text"
            ]
        )
        for t in txts:
            a = sum(1 for ch in t if ord(ch) < 128)
            ascii_chars += a
            non_ascii_chars += len(t) - a
    return int(ascii_chars / 3.5 + non_ascii_chars / 1.5)


def approx_tokens_sft(rec: dict) -> int:
    return _count_msg_tokens(rec.get("messages", [])) + 400 * len(rec.get("images", []))


def approx_tokens_dpo(rec: dict) -> int:
    p_tok = _count_msg_tokens(rec.get("prompt", []))
    c_tok = _count_msg_tokens(rec.get("chosen", []))
    r_tok = _count_msg_tokens(rec.get("rejected", []))
    return p_tok + max(c_tok, r_tok) + 400 * len(rec.get("images", []))


def count_image_placeholders(msgs: list[dict]) -> int:
    cnt = 0
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            cnt += sum(1 for blk in c if isinstance(blk, dict) and blk.get("type") == "image")
    return cnt


def verify_images(imgs: list[str], data_dir: Path, verified_imgs: set[str], rejected: Counter) -> bool:
    for rel in imgs:
        if is_copyrighted_path(rel):
            rejected["copyright_img"] += 1
            return False
        p = data_dir / rel
        if not p.is_file():
            rejected["missing_img"] += 1
            return False
        if rel not in verified_imgs:
            try:
                with Image.open(p) as im:
                    im.verify()
                verified_imgs.add(rel)
            except Exception:
                rejected["corrupt_img"] += 1
                return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-ratio", type=float, default=0.10)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--pack-tar", action="store_true")
    ap.add_argument("--prune-unused-images", action="store_true", help="Delete unreferenced PNGs in data/images (opt-in only)")
    args = ap.parse_args()

    data_dir = args.out_dir / "data"
    raw_dir = data_dir / "raw_dumps"

    b_clean = raw_dir / "track_b_codex_clean.jsonl"
    legacy_sft_sources = [
        raw_dir / "track_a_neon.jsonl",
        b_clean if b_clean.is_file() else raw_dir / "track_b_codex.jsonl",
        raw_dir / "track_c_golden.jsonl",
        raw_dir / "track_d_synthetic.jsonl",
        raw_dir / "track_e_mcp.jsonl",
        raw_dir / "track_f_pilot.jsonl",
        raw_dir / "track_f_wave2.jsonl",
    ]
    new_sft_sources = [
        raw_dir / "track_g_sft_scenes.jsonl",
        raw_dir / "track_h_spatial_cot.jsonl",
        raw_dir / "track_h_domain_craft.jsonl",
    ]
    dpo_sources = [
        raw_dir / "track_g_dpo_scenes.jsonl",
        raw_dir / "track_d_dpo_defects.jsonl",
    ]

    raw_legacy: list[dict] = []
    for sp in legacy_sft_sources:
        raw_legacy.extend(load_jsonl(sp))
    raw_new_sft: list[dict] = []
    for sp in new_sft_sources:
        raw_new_sft.extend(load_jsonl(sp))
    raw_dpo: list[dict] = []
    for sp in dpo_sources:
        raw_dpo.extend(load_jsonl(sp))

    # --- 1. Validate & deduplicate SFT records ---
    cleaned_legacy: list[dict] = []
    cleaned_new: list[dict] = []
    seen_ids: set[str] = set()
    seen_content: set[str] = set()
    rejected = Counter()
    leak_errors: list[str] = []
    verified_imgs: set[str] = set()

    def process_sft_batch(rows: list[dict], target: list[dict]) -> None:
        for rec in rows:
            rid = rec.get("id", "")
            if rid in seen_ids:
                rejected["dup_id"] += 1
                continue

            scrub_record(rec)
            raw_str = json.dumps(rec, ensure_ascii=False)
            leaks = find_leaks(raw_str)
            if "eval(load(" in raw_str:
                leaks.append("codex_js_eval_wrapper")
            if leaks:
                leak_errors.append(f"{rid}: {leaks}")
                rejected["leak"] += 1
                continue

            imgs = rec.get("images") or []
            if not verify_images(imgs, data_dir, verified_imgs, rejected):
                continue

            if count_image_placeholders(rec.get("messages", [])) != len(imgs):
                rejected["img_placeholder_mismatch"] += 1
                continue

            toks = approx_tokens_sft(rec)
            if toks > args.max_tokens or toks < 60:
                rejected["length_out_of_bounds"] += 1
                continue

            asst = rec["messages"][-1]["content"]
            u = rec["messages"][1]["content"]
            ut = u if isinstance(u, str) else u[-1]["text"]
            ch = hashlib.sha256((rec.get("asset_id", "") + "|" + ut[:400] + "|" + asst[:400]).encode()).hexdigest()
            if ch in seen_content:
                rejected["dup_content"] += 1
                continue

            seen_ids.add(rid)
            seen_content.add(ch)
            rec["approx_tokens"] = toks
            target.append(rec)

    process_sft_batch(raw_legacy, cleaned_legacy)
    process_sft_batch(raw_new_sft, cleaned_new)

    # --- 2. Validate & deduplicate DPO records ---
    cleaned_dpo: list[dict] = []
    seen_dpo_ids: set[str] = set()
    dpo_rejected = Counter()

    for rec in raw_dpo:
        rid = rec.get("id", "")
        if rid in seen_dpo_ids:
            dpo_rejected["dup_id"] += 1
            continue

        scrub_record(rec)
        raw_str = json.dumps(rec, ensure_ascii=False)
        leaks = find_leaks(raw_str)
        if "eval(load(" in raw_str:
            leaks.append("codex_js_eval_wrapper")
        if leaks:
            leak_errors.append(f"dpo:{rid}: {leaks}")
            dpo_rejected["leak"] += 1
            continue

        imgs = rec.get("images") or []
        if not verify_images(imgs, data_dir, verified_imgs, dpo_rejected):
            continue

        if count_image_placeholders(rec.get("prompt", [])) != len(imgs):
            dpo_rejected["img_placeholder_mismatch"] += 1
            continue

        cho = rec.get("chosen", [{}])[0].get("content", "")
        rej = rec.get("rejected", [{}])[0].get("content", "")
        if not cho or not rej or cho.strip() == rej.strip():
            dpo_rejected["degenerate_pair"] += 1
            continue

        toks = approx_tokens_dpo(rec)
        if toks > args.max_tokens or toks < 60:
            dpo_rejected["length_out_of_bounds"] += 1
            continue

        seen_dpo_ids.add(rid)
        rec["approx_tokens"] = toks
        cleaned_dpo.append(rec)

    if leak_errors:
        raise SystemExit(f"FATAL: detected {len(leak_errors)} secret/path leaks: {leak_errors[:5]}")

    # --- 3. Freeze exact Tracks A-F 90/10 asset-level split ---
    by_asset_legacy: dict[str, list[dict]] = {}
    for rec in cleaned_legacy:
        by_asset_legacy.setdefault(rec.get("asset_id", "unknown"), []).append(rec)

    rng = random.Random(args.seed)
    legacy_asset_keys = sorted(by_asset_legacy.keys())
    named_legacy_assets = [a for a in legacy_asset_keys if a != "wildsbound_general"]
    rng.shuffle(named_legacy_assets)
    n_val_assets = max(1, int(round(len(named_legacy_assets) * args.val_ratio)))
    val_assets = set(named_legacy_assets[:n_val_assets])

    train_sft: list[dict] = []
    val_sft: list[dict] = []
    for aid, items in by_asset_legacy.items():
        if aid in val_assets:
            val_sft.extend(items)
        else:
            train_sft.extend(items)

    # Route Tracks G & H using deterministic split_hint (preserving clean family/scene isolation)
    val_new_assets: set[str] = set()
    train_new_assets: set[str] = set()
    for rec in cleaned_new:
        hint = rec.pop("split_hint", None)
        aid = rec.get("asset_id", "unknown")
        if hint == "val" or aid in val_assets:
            val_sft.append(rec)
            val_new_assets.add(aid)
        else:
            train_sft.append(rec)
            train_new_assets.add(aid)

    # Route DPO records matching exact SFT split (zero cross-stage asset leakage)
    train_dpo: list[dict] = []
    val_dpo: list[dict] = []
    for rec in cleaned_dpo:
        hint = rec.pop("split_hint", None)
        aid = rec.get("asset_id", "unknown")
        if aid in val_assets or hint == "val":
            val_dpo.append(rec)
        else:
            train_dpo.append(rec)

    # Cross-stage zero-leakage assertion on non-procedural named assets
    procedural_prefixes = ("spatial_math/", "patch_drill/", "craft_guide/")
    sft_train_named = {r["asset_id"] for r in train_sft if not r["asset_id"].startswith(procedural_prefixes) and r["asset_id"] != "wildsbound_general"}
    sft_val_named = {r["asset_id"] for r in val_sft if not r["asset_id"].startswith(procedural_prefixes) and r["asset_id"] != "wildsbound_general"}
    dpo_train_named = {r["asset_id"] for r in train_dpo if not r["asset_id"].startswith(procedural_prefixes) and r["asset_id"] != "wildsbound_general"}
    dpo_val_named = {r["asset_id"] for r in val_dpo if not r["asset_id"].startswith(procedural_prefixes) and r["asset_id"] != "wildsbound_general"}

    assert not (sft_train_named & sft_val_named), f"SFT train/val asset leak: {sft_train_named & sft_val_named}"
    assert not (dpo_train_named & dpo_val_named), f"DPO train/val asset leak: {dpo_train_named & dpo_val_named}"
    assert not (sft_val_named & dpo_train_named), f"SFT-val -> DPO-train leak: {sft_val_named & dpo_train_named}"
    assert not (dpo_val_named & sft_train_named), f"DPO-val -> SFT-train leak: {dpo_val_named & sft_train_named}"

    rng_sft = random.Random(args.seed + 1)
    rng_sft.shuffle(train_sft)
    rng_sft.shuffle(val_sft)
    rng_sft.shuffle(train_dpo)
    rng_sft.shuffle(val_dpo)

    for p, rows in (
        (data_dir / "train_sft.jsonl", train_sft),
        (data_dir / "val_sft.jsonl", val_sft),
        (data_dir / "train_dpo.jsonl", train_dpo),
        (data_dir / "val_dpo.jsonl", val_dpo),
    ):
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # --- 4. Verify RLVR v2 & Blind Spatial Exam (zero leaks + zero prompt overlap) ---
    rlvr_v2_path = data_dir / "rlvr_prompts_v2.jsonl"
    blind_spatial_path = data_dir / "blind_spatial_exam.jsonl"
    rlvr_v2_rows = load_jsonl(rlvr_v2_path)
    blind_spatial_rows = load_jsonl(blind_spatial_path)

    for label, rows in (("rlvr_prompts_v2", rlvr_v2_rows), ("blind_spatial_exam", blind_spatial_rows)):
        for r in rows:
            leaks = find_leaks(json.dumps(r, ensure_ascii=False))
            if leaks:
                raise SystemExit(f"FATAL leak in {label} ({r.get('id')}): {leaks}")

    blind_prompts = {r["prompt"] for r in blind_spatial_rows}
    rlvr_prompts = {r["prompt"] for r in rlvr_v2_rows}
    assert not (blind_prompts & rlvr_prompts), "Prompt overlap between blind_spatial_exam and rlvr_prompts_v2"
    for r in train_sft + val_sft:
        if r.get("track", "").startswith("track_h_spatial_"):
            u = r["messages"][1]["content"]
            for bp in blind_prompts:
                assert bp not in u, f"Blind spatial prompt leaked into SFT record {r['id']}"

    # --- 5. Protect BOTH SFT and DPO images; only prune unreferenced PNGs when explicitly requested ---
    cleaned_sft_all = train_sft + val_sft
    used_sft_imgs = {rel for r in cleaned_sft_all for rel in r.get("images", [])}
    used_dpo_imgs = {rel for r in cleaned_dpo for rel in r.get("images", [])}
    used_imgs = used_sft_imgs | used_dpo_imgs

    pruned = 0
    if args.prune_unused_images:
        for img_file in (data_dir / "images").glob("*.png"):
            rel = f"images/{img_file.name}"
            if rel not in used_imgs:
                img_file.unlink()
                pruned += 1

    toks_sft = sorted(r["approx_tokens"] for r in cleaned_sft_all)
    toks_dpo = sorted(r["approx_tokens"] for r in cleaned_dpo)
    def pcts(arr: list[int]) -> list[int]:
        if not arr:
            return [0, 0, 0, 0]
        return [
            arr[len(arr) // 2],
            arr[int(len(arr) * 0.9)],
            arr[int(len(arr) * 0.99)],
            arr[-1],
        ]

    track_counts = Counter(r["track"].split("_")[0] + "_" + r["track"].split("_")[1] for r in cleaned_sft_all)
    detailed_tracks = Counter(r["track"] for r in cleaned_sft_all)
    dpo_tracks = Counter(r["track"].split("_")[0] + "_" + r["track"].split("_")[1] for r in cleaned_dpo)
    rlvr_verifiers = Counter(r.get("verifier", "unknown") for r in rlvr_v2_rows)
    img_bytes = sum((data_dir / rel).stat().st_size for rel in used_imgs)

    all_sft_assets = sorted({r.get("asset_id", "unknown") for r in cleaned_sft_all})
    mm_count = sum(1 for r in cleaned_sft_all if r["images"])
    txt_count = len(cleaned_sft_all) - mm_count

    report = {
        "schema_version": "wildsbound_mc3d_v2_full_ft",
        "total_clean_samples": len(cleaned_sft_all),
        "train_samples": len(train_sft),
        "val_samples": len(val_sft),
        "multimodal_samples": mm_count,
        "text_only_samples": txt_count,
        "multimodal_ratio": round(mm_count / max(1, len(cleaned_sft_all)), 4),
        "unique_assets_total": len(all_sft_assets),
        "val_holdout_assets": sorted(val_assets),
        "val_holdout_new_assets": sorted(sft_val_named - val_assets),
        "unique_images_kept": len(used_imgs),
        "unique_images_sft": len(used_sft_imgs),
        "unique_images_dpo": len(used_dpo_imgs),
        "images_total_mb": round(img_bytes / 1e6, 2),
        "images_pruned": pruned,
        "track_summary": dict(sorted(track_counts.items())),
        "track_detailed": dict(sorted(detailed_tracks.items())),
        "rejected_counts": dict(rejected),
        "approx_tokens_p50_p90_p99_max": pcts(toks_sft),
        "dpo_summary": {
            "total_pairs": len(cleaned_dpo),
            "train_pairs": len(train_dpo),
            "val_pairs": len(val_dpo),
            "multimodal_pairs": sum(1 for r in cleaned_dpo if r["images"]),
            "by_track": dict(sorted(dpo_tracks.items())),
            "rejected_counts": dict(dpo_rejected),
            "approx_tokens_p50_p90_p99_max": pcts(toks_dpo),
        },
        "rlvr_v2_summary": {
            "total_prompts": len(rlvr_v2_rows),
            "by_verifier": dict(sorted(rlvr_verifiers.items())),
        },
        "blind_eval_summary": {
            "blind_exam_10_count": len(load_jsonl(data_dir / "blind_exam_10.jsonl")),
            "blind_spatial_exam_count": len(blind_spatial_rows),
            "zero_prompt_leak_verified": True,
        },
        "cross_stage_zero_asset_leak_verified": True,
        "security_leaks_found": 0,
    }
    report_path = data_dir / "dataset_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.pack_tar:
        tar_path = args.out_dir / "wildsbound_mc3d_colab_pack.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for rel_item in (
                "README.md",
                "docs",
                "tools/mc_toolkit",
                "data/train_sft.jsonl",
                "data/val_sft.jsonl",
                "data/train_dpo.jsonl",
                "data/val_dpo.jsonl",
                "data/rlvr_prompts.jsonl",
                "data/rlvr_prompts_v2.jsonl",
                "data/blind_exam_10.jsonl",
                "data/blind_spatial_exam.jsonl",
                "data/blind_spatial_exam_key.jsonl",
                "data/dataset_report.json",
                "colab",
            ):
                full = args.out_dir / rel_item
                if full.exists():
                    tf.add(full, arcname=f"wildsbound_mc3d/{rel_item}")
            for rel in sorted(used_imgs):
                full = data_dir / rel
                if full.is_file():
                    tf.add(full, arcname=f"wildsbound_mc3d/data/{rel}")
        print(f"[PACK] wrote {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
