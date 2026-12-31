#!/usr/bin/env python3
"""Unified v3 Clean-Room Merger (Session A Grounded CoT + Session B Track G/H & Joint DPO + RLVR v3).

Zero collision with Session A (`scripts/v2/`) and Session B (`scripts/validate_and_pack.py`):
  - NEVER deletes any PNG in `data/images/`.
  - Can run in two modes:
      1. Full Unified Mode (`--v2-cot-jsonl <verified_lib_a.jsonl>`):
           Merges Session A's CoT-distilled Library A (Tracks A-F + rebuilt Track B v2 + Battle v4)
           with Session B's Clean-Room Track G SFT (56) + Track H Domain Craft (56) + Track H
           Seam/Weight Math (16) + lightweight Spatial Convention Anchor (16, default 2/category
           instead of 160 saturated 1-box math rows) + Joint Multimodal DPO (122 pairs)
           + RLVR v3 (98 non-saturated prompts) + Blind Exams (10 + 96).
      2. Preview / Standalone Mode (no `--v2-cot-jsonl`):
           Reads current `data/raw_dumps/*` while strictly rejecting truncated (`... [truncated]`)
           and Tass personal-lore records from legacy Track B, writing to `--out-subdir data/v3_unified`
           without touching Session A's `data/v2_work/` or overwriting `data/train_sft.jsonl` unless
           `--promote-to-data` is explicitly passed.
  - Splits Track H `### 空间推导` blocks into native `message["reasoning_content"]` so every
    record aligns cleanly with `Muse-Glimmer-1.5-30B-Coder393-EfficientThink`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from scrubber import find_leaks, is_copyrighted_path, scrub_text

ROOT = Path(__file__).resolve().parent.parent

# Extra Clean-Room Library A hygiene guards (catch truncated legacy Track B & Tass personal lore)
TASS_PATH_RE = re.compile(r"(?:<home>|/Users/[^/\s]+)/Documents/ChatGPT/Tass/?", re.I)
PERSONAL_LORE_PATTERNS = (
    re.compile(r"护风飘龙人"),
    re.compile(r"DreamEclipse_Soar", re.I),
    re.compile(r"\bTASS\b"),
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _scrub_clean(text: str) -> str:
    return TASS_PATH_RE.sub("<workspace>/", scrub_text(text))


def scrub_messages(msgs: list[dict[str, Any]]) -> None:
    for m in msgs:
        if isinstance(m.get("reasoning_content"), str):
            m["reasoning_content"] = _scrub_clean(m["reasoning_content"])
        c = m.get("content")
        if isinstance(c, str):
            m["content"] = _scrub_clean(c)
        elif isinstance(c, list):
            for blk in c:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    blk["text"] = _scrub_clean(str(blk.get("text") or ""))


def split_track_h_reasoning(rec: dict[str, Any]) -> None:
    """Move `### 空间推导` derivation into native `reasoning_content` for EfficientThink parity."""
    for m in rec.get("messages", []):
        if m.get("role") != "assistant" or m.get("reasoning_content"):
            continue
        c = m.get("content")
        if not isinstance(c, str) or "### 空间推导" not in c:
            continue
        lines = c.strip().splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("{") and lines[-1].strip().endswith("}"):
            m["reasoning_content"] = "\n".join(lines[:-1]).strip()
            m["content"] = lines[-1].strip()


def count_img_placeholders(msgs: list[dict[str, Any]]) -> int:
    cnt = 0
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            cnt += sum(1 for blk in c if isinstance(blk, dict) and blk.get("type") == "image")
    return cnt


def approx_tokens(msgs: list[dict[str, Any]], n_imgs: int) -> int:
    asc = non = 0
    for m in msgs:
        txts: list[str] = []
        if isinstance(m.get("reasoning_content"), str):
            txts.append(m["reasoning_content"])
        c = m.get("content")
        if isinstance(c, str):
            txts.append(c)
        elif isinstance(c, list):
            txts.extend(str(b.get("text") or "") for b in c if isinstance(b, dict) and b.get("type") == "text")
        for t in txts:
            a = sum(1 for ch in t if ord(ch) < 128)
            asc += a
            non += len(t) - a
    return int(asc / 3.5 + non / 1.5) + 400 * n_imgs


def has_cleanroom_violation(raw_str: str) -> list[str]:
    errs = list(find_leaks(raw_str))
    if "eval(load(" in raw_str:
        errs.append("codex_js_eval_wrapper")
    if "... [truncated]" in raw_str:
        errs.append("truncated_code_block")
    for pat in PERSONAL_LORE_PATTERNS:
        if pat.search(raw_str):
            errs.append(f"personal_lore:{pat.pattern}")
    return errs


def verify_images(imgs: list[str], data_dir: Path, verified: set[str], rejected: Counter) -> bool:
    for rel in imgs:
        if is_copyrighted_path(rel):
            rejected["copyright_img"] += 1
            return False
        p = data_dir / rel
        if not p.is_file():
            rejected["missing_img"] += 1
            return False
        if rel not in verified:
            try:
                with Image.open(p) as im:
                    im.verify()
                verified.add(rel)
            except Exception:
                rejected["corrupt_img"] += 1
                return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified v3 Clean-Room Merger (Session A + Session B + RLVR v3).")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--v2-cot-jsonl", type=Path, default=None, help="Session A verified Library A CoT JSONL")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: data/v3_unified unless --promote-to-data)")
    ap.add_argument("--promote-to-data", action="store_true", help="Write directly into data/{train,val}_{sft,dpo}.jsonl")
    ap.add_argument("--spatial-sft-cap", type=int, default=16, help="Max 1-box spatial math SFT rows (2/category default; base already 96/96)")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--val-ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--pack-tar", action="store_true")
    args = ap.parse_args()

    data_dir = args.root / "data"
    raw_dir = data_dir / "raw_dumps"
    out_dir = data_dir if args.promote_to_data else (args.out_dir or (data_dir / "v3_unified"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load upstream SFT base (Session A v2 CoT if supplied, else clean raw_dumps Tracks A-F)
    if args.v2_cot_jsonl and args.v2_cot_jsonl.is_file():
        base_sft = load_jsonl(args.v2_cot_jsonl)
        base_source = f"session_a_v2_cot:{args.v2_cot_jsonl.name}"
    else:
        base_sft = []
        for fn in (
            "track_a_neon.jsonl",
            "track_b_codex_clean.jsonl",
            "track_c_golden.jsonl",
            "track_d_synthetic.jsonl",
            "track_e_mcp.jsonl",
            "track_f_pilot.jsonl",
        ):
            base_sft.extend(load_jsonl(raw_dir / fn))
        base_source = "legacy_raw_dumps_filtered"

    # 2. Load Session B Track G SFT (56) + Track H Domain Craft (56) + Track H Seam/Weight (16) + capped Spatial Anchor (16)
    new_sft: list[dict[str, Any]] = []
    new_sft.extend(load_jsonl(raw_dir / "track_g_sft_scenes.jsonl"))
    new_sft.extend(load_jsonl(raw_dir / "track_h_domain_craft.jsonl"))

    spatial_all = load_jsonl(raw_dir / "track_h_spatial_cot.jsonl")
    per_cat_cap = max(0, args.spatial_sft_cap // 8)
    cat_counts: Counter = Counter()
    for r in spatial_all:
        tk = r.get("track", "")
        if tk in ("track_h_tile_seam_math", "track_h_variant_weight_math"):
            new_sft.append(r)
        elif tk.startswith("track_h_spatial_"):
            if cat_counts[tk] < per_cat_cap:
                cat_counts[tk] += 1
                split_track_h_reasoning(r)
                new_sft.append(r)

    # 3. Load Joint Multimodal Visual DPO (122 pairs: 26 Track G + 96 Track D)
    raw_dpo = load_jsonl(raw_dir / "track_g_dpo_scenes.jsonl") + load_jsonl(raw_dir / "track_d_dpo_defects.jsonl")

    # 4. Validate, scrub & deduplicate SFT
    seen_ids: set[str] = set()
    seen_hash: set[str] = set()
    verified_imgs: set[str] = set()
    rejected = Counter()
    clean_base: list[dict[str, Any]] = []
    clean_new: list[dict[str, Any]] = []

    def ingest_sft(rows: list[dict[str, Any]], dest: list[dict[str, Any]], require_rc: bool = False) -> None:
        for r in rows:
            rid = r.get("id", "")
            if rid in seen_ids:
                rejected["dup_id"] += 1
                continue
            if require_rc and not any(
                m.get("role") == "assistant" and isinstance(m.get("reasoning_content"), str) and m["reasoning_content"].strip()
                for m in r.get("messages", [])
            ):
                rejected["missing_reasoning_content"] += 1
                continue
            scrub_messages(r.get("messages", []))
            raw_s = json.dumps(r, ensure_ascii=False)
            viols = has_cleanroom_violation(raw_s)
            if viols:
                rejected[viols[0].split(":")[0]] += 1
                continue
            imgs = r.get("images") or []
            if not verify_images(imgs, data_dir, verified_imgs, rejected):
                continue
            if count_img_placeholders(r.get("messages", [])) != len(imgs):
                rejected["img_placeholder_mismatch"] += 1
                continue
            toks = approx_tokens(r.get("messages", []), len(imgs))
            if toks < 60 or toks > args.max_tokens:
                rejected["length_out_of_bounds"] += 1
                continue
            u = r["messages"][1].get("content", "")
            ut = u if isinstance(u, str) else " ".join(str(b.get("text") or "") for b in u if isinstance(b, dict))
            at = str(r["messages"][-1].get("content") or "")
            h = hashlib.sha256((r.get("asset_id", "") + "|" + ut[:350] + "|" + at[:350]).encode()).hexdigest()
            if h in seen_hash:
                rejected["dup_content"] += 1
                continue
            seen_ids.add(rid)
            seen_hash.add(h)
            r["approx_tokens"] = toks
            dest.append(r)

    require_rc = bool(args.v2_cot_jsonl and args.v2_cot_jsonl.is_file())
    ingest_sft(base_sft, clean_base, require_rc=require_rc)
    ingest_sft(new_sft, clean_new, require_rc=require_rc)

    # 5. Validate DPO
    clean_dpo: list[dict[str, Any]] = []
    dpo_rej = Counter()
    seen_dpo: set[str] = set()
    for r in raw_dpo:
        rid = r.get("id", "")
        if rid in seen_dpo:
            dpo_rej["dup_id"] += 1
            continue
        for k in ("prompt", "chosen", "rejected"):
            if isinstance(r.get(k), list):
                scrub_messages(r[k])
        viols = has_cleanroom_violation(json.dumps(r, ensure_ascii=False))
        if viols:
            dpo_rej[viols[0].split(":")[0]] += 1
            continue
        imgs = r.get("images") or []
        if not verify_images(imgs, data_dir, verified_imgs, dpo_rej):
            continue
        if count_img_placeholders(r.get("prompt", [])) != len(imgs):
            dpo_rej["img_placeholder_mismatch"] += 1
            continue
        seen_dpo.add(rid)
        clean_dpo.append(r)

    # 6. Deterministic asset-level split (strictly aligning pinned split_hint=='val' assets across SFT & DPO)
    by_asset: dict[str, list[dict[str, Any]]] = {}
    for r in clean_base:
        by_asset.setdefault(r.get("asset_id", "wildsbound_general"), []).append(r)
    pinned_val_assets = {
        r.get("asset_id", "")
        for r in (clean_base + clean_new + clean_dpo)
        if r.get("split_hint") == "val" and r.get("asset_id")
    }
    rng = random.Random(args.seed)
    named = [a for a in sorted(by_asset.keys()) if a != "wildsbound_general" and a not in pinned_val_assets]
    rng.shuffle(named)
    target_val = max(1, int(round(len(by_asset) * args.val_ratio)))
    extra_needed = max(0, target_val - len(pinned_val_assets & set(by_asset.keys())))
    val_assets = set(pinned_val_assets) | set(named[:extra_needed])

    train_sft: list[dict[str, Any]] = []
    val_sft: list[dict[str, Any]] = []
    for aid, items in by_asset.items():
        for r in items:
            r.pop("split_hint", None)
        (val_sft if aid in val_assets else train_sft).extend(items)
    for r in clean_new:
        hint = r.pop("split_hint", None)
        aid = r.get("asset_id", "unknown")
        (val_sft if (hint == "val" or aid in val_assets) else train_sft).append(r)

    train_dpo: list[dict[str, Any]] = []
    val_dpo: list[dict[str, Any]] = []
    for r in clean_dpo:
        hint = r.pop("split_hint", None)
        aid = r.get("asset_id", "unknown")
        (val_dpo if (hint == "val" or aid in val_assets) else train_dpo).append(r)

    # Cross-stage zero asset leakage check
    proc_pref = ("spatial_math/", "patch_drill/", "craft_guide/")
    sft_tr_a = {r["asset_id"] for r in train_sft if not r["asset_id"].startswith(proc_pref) and r["asset_id"] != "wildsbound_general"}
    sft_va_a = {r["asset_id"] for r in val_sft if not r["asset_id"].startswith(proc_pref) and r["asset_id"] != "wildsbound_general"}
    dpo_tr_a = {r["asset_id"] for r in train_dpo if not r["asset_id"].startswith(proc_pref) and r["asset_id"] != "wildsbound_general"}
    dpo_va_a = {r["asset_id"] for r in val_dpo if not r["asset_id"].startswith(proc_pref) and r["asset_id"] != "wildsbound_general"}
    assert not (sft_tr_a & sft_va_a), f"SFT leak: {sft_tr_a & sft_va_a}"
    assert not (dpo_tr_a & dpo_va_a), f"DPO leak: {dpo_tr_a & dpo_va_a}"
    assert not (sft_va_a & dpo_tr_a), f"SFT-val -> DPO-train leak: {sft_va_a & dpo_tr_a}"
    assert not (dpo_va_a & sft_tr_a), f"DPO-val -> SFT-train leak: {dpo_va_a & sft_tr_a}"

    rng2 = random.Random(args.seed + 1)
    for arr in (train_sft, val_sft, train_dpo, val_dpo):
        rng2.shuffle(arr)

    for fn, rows in (
        ("train_sft.jsonl", train_sft),
        ("val_sft.jsonl", val_sft),
        ("train_dpo.jsonl", train_dpo),
        ("val_dpo.jsonl", val_dpo),
    ):
        with (out_dir / fn).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    all_sft = train_sft + val_sft
    used_imgs = {rel for r in all_sft + clean_dpo for rel in r.get("images", [])}
    mm_n = sum(1 for r in all_sft if r.get("images"))
    rc_n = sum(1 for r in all_sft if any(m.get("role") == "assistant" and m.get("reasoning_content") for m in r.get("messages", [])))
    rlvr_v3 = load_jsonl(data_dir / "rlvr_prompts_v3.jsonl")
    blind_sp = load_jsonl(data_dir / "blind_spatial_exam.jsonl")

    report = {
        "schema_version": "wildsbound_mc3d_v3_unified_multimodal",
        "base_source": base_source,
        "sft_total": len(all_sft),
        "sft_train": len(train_sft),
        "sft_val": len(val_sft),
        "sft_multimodal": mm_n,
        "sft_multimodal_ratio": round(mm_n / max(1, len(all_sft)), 4),
        "sft_reasoning_content_count": rc_n,
        "sft_rejected": dict(rejected),
        "sft_by_track": dict(sorted(Counter("_".join(r["track"].split("_")[:2]) for r in all_sft).items())),
        "dpo_total": len(clean_dpo),
        "dpo_train": len(train_dpo),
        "dpo_val": len(val_dpo),
        "dpo_multimodal": sum(1 for r in clean_dpo if r.get("images")),
        "dpo_rejected": dict(dpo_rej),
        "rlvr_v3_total": len(rlvr_v3),
        "blind_spatial_exam_total": len(blind_sp),
        "unique_images_referenced": len(used_imgs),
        "images_pruned": 0,
        "cross_stage_zero_asset_leak": True,
        "security_and_truncation_leaks": 0,
    }
    (out_dir / "dataset_report_v3.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.pack_tar:
        tar_path = args.root / "wildsbound_mc3d_colab_pack_v3.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for fn in ("train_sft.jsonl", "val_sft.jsonl", "train_dpo.jsonl", "val_dpo.jsonl", "dataset_report_v3.json"):
                tf.add(out_dir / fn, arcname=f"wildsbound_mc3d/data/{fn}")
            for rel_item in (
                "README.md",
                "docs",
                "tools/mc_toolkit",
                "data/rlvr_prompts_v3.jsonl",
                "data/blind_exam_10.jsonl",
                "data/blind_spatial_exam.jsonl",
                "data/blind_spatial_exam_key.jsonl",
                "colab",
            ):
                fp = args.root / rel_item
                if fp.exists():
                    tf.add(fp, arcname=f"wildsbound_mc3d/{rel_item}")
            for rel_img in sorted(used_imgs):
                ip = data_dir / rel_img
                if ip.is_file():
                    tf.add(ip, arcname=f"wildsbound_mc3d/data/{rel_img}")
        print(f"[PACK] wrote {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
