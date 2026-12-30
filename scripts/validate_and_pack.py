#!/usr/bin/env python3
"""Merge Track A/B/C/D dumps, perform strict asset-level 90/10 train/val split,
enforce ZERO secret/path/Capcom-copyright leaks, verify every referenced PNG image,
emit dataset_report.json, and package a Colab-ready tarball."""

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


def scrub_record(rec: dict) -> None:
    for m in rec.get("messages", []):
        c = m.get("content")
        if isinstance(c, str):
            m["content"] = scrub_text(c)
        elif isinstance(c, list):
            for blk in c:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    blk["text"] = scrub_text(str(blk.get("text") or ""))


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


def approx_tokens(rec: dict) -> int:
    ascii_chars = 0
    non_ascii_chars = 0
    for m in rec.get("messages", []):
        c = m.get("content")
        txts = [c] if isinstance(c, str) else [str(blk.get("text") or "") for blk in (c or []) if isinstance(blk, dict) and blk.get("type") == "text"]
        for t in txts:
            a = sum(1 for ch in t if ord(ch) < 128)
            ascii_chars += a
            non_ascii_chars += len(t) - a
    # Realistic BPE density: ~3.5 chars/token for Python/ASCII, ~1.5 chars/token for CJK + ~400 visual tokens/image
    return int(ascii_chars / 3.5 + non_ascii_chars / 1.5) + 400 * len(rec.get("images", []))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-ratio", type=float, default=0.10)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--pack-tar", action="store_true")
    args = ap.parse_args()

    data_dir = args.out_dir / "data"
    raw_dir = data_dir / "raw_dumps"

    b_clean = raw_dir / "track_b_codex_clean.jsonl"
    sources = [
        raw_dir / "track_a_neon.jsonl",
        b_clean if b_clean.is_file() else raw_dir / "track_b_codex.jsonl",
        raw_dir / "track_c_golden.jsonl",
        raw_dir / "track_d_synthetic.jsonl",
        raw_dir / "track_e_mcp.jsonl",
        raw_dir / "track_f_pilot.jsonl",
        raw_dir / "track_f_wave2.jsonl",
    ]
    raw_all: list[dict] = []
    for sp in sources:
        raw_all.extend(load_jsonl(sp))

    # Strict QA + deduplication + zero-leak + image verification
    cleaned: list[dict] = []
    seen_ids: set[str] = set()
    seen_content: set[str] = set()
    rejected = Counter()
    leak_errors: list[str] = []
    verified_imgs: set[str] = set()

    for rec in raw_all:
        rid = rec.get("id", "")
        if rid in seen_ids:
            rejected["dup_id"] += 1
            continue

        # 1. Final defense-in-depth scrub + strict leak check on full serialized record
        scrub_record(rec)
        raw_str = json.dumps(rec, ensure_ascii=False)
        leaks = find_leaks(raw_str)
        if "eval(load(" in raw_str:
            leaks.append("codex_js_eval_wrapper")
        if leaks:
            leak_errors.append(f"{rid}: {leaks}")
            rejected["leak"] += 1
            continue

        # 2. Verify all referenced images exist, open cleanly, and pass copyright filter
        imgs = rec.get("images") or []
        bad_img = False
        for rel in imgs:
            if is_copyrighted_path(rel):
                bad_img = True
                rejected["copyright_img"] += 1
                break
            p = data_dir / rel
            if not p.is_file():
                bad_img = True
                rejected["missing_img"] += 1
                break
            if rel not in verified_imgs:
                try:
                    with Image.open(p) as im:
                        im.verify()
                    verified_imgs.add(rel)
                except Exception:
                    bad_img = True
                    rejected["corrupt_img"] += 1
                    break
        if bad_img:
            continue

        # 3. Verify image token placeholder count matches len(images)
        placeholder_cnt = 0
        for m in rec.get("messages", []):
            c = m.get("content")
            if isinstance(c, list):
                placeholder_cnt += sum(1 for blk in c if isinstance(blk, dict) and blk.get("type") == "image")
        if placeholder_cnt != len(imgs):
            rejected["img_placeholder_mismatch"] += 1
            continue

        # 4. Sequence length guard
        toks = approx_tokens(rec)
        if toks > args.max_tokens or toks < 60:
            rejected["length_out_of_bounds"] += 1
            continue

        # 5. Content dedup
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
        cleaned.append(rec)

    if leak_errors:
        raise SystemExit(f"FATAL: detected {len(leak_errors)} secret/path leaks: {leak_errors[:5]}")

    # Strict asset-level train/val split (zero cross-split asset leakage)
    by_asset: dict[str, list[dict]] = {}
    for rec in cleaned:
        by_asset.setdefault(rec.get("asset_id", "unknown"), []).append(rec)

    rng = random.Random(args.seed)
    asset_keys = sorted(by_asset.keys())
    # Exclude generic bucket from val so val tests real named assets
    named_assets = [a for a in asset_keys if a != "wildsbound_general"]
    rng.shuffle(named_assets)
    n_val_assets = max(1, int(round(len(named_assets) * args.val_ratio)))
    val_assets = set(named_assets[:n_val_assets])

    train_recs: list[dict] = []
    val_recs: list[dict] = []
    for aid, items in by_asset.items():
        if aid in val_assets:
            val_recs.extend(items)
        else:
            train_recs.extend(items)

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    train_path = data_dir / "train_sft.jsonl"
    val_path = data_dir / "val_sft.jsonl"
    for p, rows in ((train_path, train_recs), (val_path, val_recs)):
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Prune unreferenced images in data/images/ so upload tarball stays tight
    used_imgs = {rel for r in cleaned for rel in r.get("images", [])}
    pruned = 0
    for img_file in (data_dir / "images").glob("*.png"):
        rel = f"images/{img_file.name}"
        if rel not in used_imgs:
            img_file.unlink()
            pruned += 1

    toks_list = sorted(r["approx_tokens"] for r in cleaned)
    p50 = toks_list[len(toks_list) // 2] if toks_list else 0
    p90 = toks_list[int(len(toks_list) * 0.9)] if toks_list else 0
    p99 = toks_list[int(len(toks_list) * 0.99)] if toks_list else 0

    track_counts = Counter(r["track"].split("_")[0] + "_" + r["track"].split("_")[1] for r in cleaned)
    detailed_tracks = Counter(r["track"] for r in cleaned)
    img_bytes = sum((data_dir / rel).stat().st_size for rel in used_imgs)

    report = {
        "total_clean_samples": len(cleaned),
        "train_samples": len(train_recs),
        "val_samples": len(val_recs),
        "multimodal_samples": sum(1 for r in cleaned if r["images"]),
        "text_only_samples": sum(1 for r in cleaned if not r["images"]),
        "unique_assets_total": len(asset_keys),
        "val_holdout_assets": sorted(val_assets),
        "unique_images_kept": len(used_imgs),
        "images_total_mb": round(img_bytes / 1e6, 2),
        "images_pruned": pruned,
        "track_summary": dict(track_counts),
        "track_detailed": dict(detailed_tracks),
        "rejected_counts": dict(rejected),
        "approx_tokens_p50_p90_p99_max": [p50, p90, p99, toks_list[-1] if toks_list else 0],
        "security_leaks_found": 0,
    }
    report_path = data_dir / "dataset_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.pack_tar:
        tar_path = args.out_dir / "wildsbound_mc3d_colab_pack.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for rel_item in (
                "README.md",
                "data/train_sft.jsonl",
                "data/val_sft.jsonl",
                "data/rlvr_prompts.jsonl",
                "data/blind_exam_10.jsonl",
                "data/dataset_report.json",
                "data/images",
                "colab",
            ):
                full = args.out_dir / rel_item
                if full.exists():
                    tf.add(full, arcname=f"wildsbound_mc3d/{rel_item}")
        print(f"[PACK] wrote {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
