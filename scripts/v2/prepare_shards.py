#!/usr/bin/env python3
"""Partition v2 dossiers into worker-friendly shards for run_workflow Gemini Neon subagents.

Supports:
  --mode pilot : Select 15 representative dossiers across 5 categories (3 each):
                 text_to_3d, visual_critique, surgical_rework, multiturn_loop, personal_workflow
  --mode full  : Partition all Library A and Library B dossiers into balanced shards
                 (smaller shard sizes for multimodal image-heavy dossiers so each worker stays
                 fast and well under context/TTFT limits).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from etl_common import DS_ROOT, PERSONAL_OUT_ROOT


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    rows = []
    if not p.is_file():
        return rows
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def enrich_abs_images(dos: Dict[str, Any]) -> Dict[str, Any]:
    """Add helper `_abs_images` and `_abs_after_images` paths so subagents can call read_file directly."""
    root = (DS_ROOT / "data") if dos["library"] == "A" else PERSONAL_OUT_ROOT
    d = dict(dos)
    d["_abs_images"] = [str((root / rel).resolve()) for rel in dos.get("images") or []]
    ev = dict(dos.get("evidence") or {})
    ev["_abs_after_images"] = [str((root / rel).resolve()) for rel in ev.get("after_images") or []]
    d["evidence"] = ev
    d["_assistant_turns"] = sum(1 for m in dos["messages"] if m.get("role") == "assistant")
    return d


def write_shard(shard_dir: Path, shard_id: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    enriched = [enrich_abs_images(x) for x in items]
    jpath = shard_dir / "dossiers.jsonl"
    with jpath.open("w", encoding="utf-8") as f:
        for it in enriched:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    lines = [
        f"# Shard `{shard_id}` — {len(enriched)} Dossiers\n",
        "| # | ID | Lib | Track | Kind | Asset | Turns | Input Imgs | After Imgs | Pre-CoT Toks |",
        "| ---: | :--- | :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    total_imgs = 0
    for i, it in enumerate(enriched, 1):
        ni = len(it["_abs_images"])
        na = len(it["evidence"].get("_abs_after_images") or [])
        total_imgs += ni + na
        lines.append(
            f"| {i} | `{it['id']}` | {it['library']} | `{it['track']}` | `{it['sample_kind']}` | "
            f"`{it['asset_id']}` | {it['_assistant_turns']} | {ni} | {na} | {it.get('pre_cot_tokens', 0)} |"
        )
    (shard_dir / "brief.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "shard_id": shard_id,
        "shard_dir": str(shard_dir),
        "dossiers_path": str(jpath),
        "output_path": str(shard_dir / "cot_outputs.json"),
        "count": len(enriched),
        "total_images": total_imgs,
        "library": enriched[0]["library"] if enriched else "A",
        "ids": [it["id"] for it in enriched],
    }


def select_pilot_15(lib_a: List[Dict[str, Any]], lib_b: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pick 15 diverse high-signal representative dossiers (3 per category)."""
    chosen: List[Dict[str, Any]] = []
    seen_ids: set = set()
    seen_assets: set = set()

    def pick(pool: List[Dict[str, Any]], n: int, prefer_multimodal: bool = False, prefer_codex: bool = False) -> None:
        scored = []
        for r in pool:
            if r["id"] in seen_ids:
                continue
            sc = 0
            if prefer_multimodal and r.get("images"):
                sc += 5
            if prefer_codex and r["track"] in ("track_b_v2", "track_g_v2"):
                sc += 4
            if r["asset_id"] not in seen_assets:
                sc += 3
            if (r.get("evidence") or {}).get("astra_commentary"):
                sc += 2
            if 500 <= r.get("pre_cot_tokens", 0) <= 10500:
                sc += 2
            scored.append((sc, r["id"], r))
        scored.sort(key=lambda x: (-x[0], x[1]))
        got = 0
        for _, _, r in scored:
            if got >= n:
                break
            if r["asset_id"] in seen_assets and len(scored) > n * 2:
                continue
            chosen.append(r)
            seen_ids.add(r["id"])
            seen_assets.add(r["asset_id"])
            got += 1
        # Relax asset uniqueness if needed
        for _, _, r in scored:
            if got >= n:
                break
            if r["id"] in seen_ids:
                continue
            chosen.append(r)
            seen_ids.add(r["id"])
            got += 1

    # 1. Text-to-3D (3: 1 pilot_hero + 1 track_b_v2/battle + 1 golden/tass_3d)
    pick([r for r in lib_a if r["sample_kind"] == "pilot_hero" and not r.get("images")], 1)
    pick([r for r in lib_a if r["sample_kind"] == "text_to_3d"], 2, prefer_codex=True)
    # 2. Visual Critique (3: 1 battle_critique + 1 track_a_v2 + 1 pilot critique)
    pick([r for r in lib_a if r["sample_kind"] == "visual_critique" and r["track"] == "track_f_v2"], 1, prefer_multimodal=True)
    pick([r for r in lib_a if r["sample_kind"] == "visual_critique" and r["track"] == "track_a_v2"], 2, prefer_multimodal=True)
    # 3. Surgical Rework (3: prioritize rebuilt Track B v2 + Tass 3D + Battle rework with renders & before-code!)
    pick([r for r in lib_a if r["sample_kind"] == "surgical_rework" and r["track"] == "track_b_v2"], 2, prefer_multimodal=True)
    pick([r for r in lib_a if r["sample_kind"] == "surgical_rework" and r["track"] in ("track_g_v2", "track_f_v2")], 1, prefer_multimodal=True)
    # 4. Closed-loop Multi-turn (3: 1 Pilot 2-turn + 2 Track B v2 multi-turn!)
    pick([r for r in lib_a if r["sample_kind"] == "multiturn_loop" and r["track"] == "track_f_v2"], 1, prefer_multimodal=True)
    pick([r for r in lib_a if r["sample_kind"] == "multiturn_loop" and r["track"] == "track_b_v2"], 2, prefer_multimodal=True)
    # 5. Personal Workflow (3: diverse Tass topics — Krita/Poster/Vel3/Retrospective)
    pick(lib_b, 3, prefer_multimodal=True)

    return chosen


def shard_items(items: List[Dict[str, Any]], prefix: str, out_dir: Path, mm_size: int = 8, txt_size: int = 14) -> List[Dict[str, Any]]:
    mm = [r for r in items if r.get("images") or (r.get("evidence") or {}).get("after_images")]
    txt = [r for r in items if not (r.get("images") or (r.get("evidence") or {}).get("after_images"))]

    # Sort deterministically by track + asset_id so sibling items share visual/domain context inside a shard
    mm.sort(key=lambda r: (r["track"], r["asset_id"], r["id"]))
    txt.sort(key=lambda r: (r["track"], r["asset_id"], r["id"]))

    metas: List[Dict[str, Any]] = []
    idx = 0
    for grp, sz, tag in ((mm, mm_size, "mm"), (txt, txt_size, "txt")):
        for i in range(0, len(grp), sz):
            chunk = grp[i : i + sz]
            idx += 1
            sid = f"{prefix}_{tag}_{idx:03d}"
            metas.append(write_shard(out_dir / sid, sid, chunk))
    return metas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], required=True)
    ap.add_argument("--dossiers-a", type=Path, default=DS_ROOT / "data/v2_work/dossiers_mc3d.jsonl")
    ap.add_argument("--dossiers-b", type=Path, default=PERSONAL_OUT_ROOT / "work/dossiers_personal.jsonl")
    ap.add_argument("--shards-out", type=Path, required=True)
    ap.add_argument("--mm-shard-size", type=int, default=8)
    ap.add_argument("--txt-shard-size", type=int, default=14)
    ap.add_argument("--skip-ids-file", type=Path, default=None, help="Optional JSONL of already-completed IDs to skip")
    args = ap.parse_args()

    lib_a = load_jsonl(args.dossiers_a)
    lib_b = load_jsonl(args.dossiers_b)

    skip_ids: set = set()
    if args.skip_ids_file and args.skip_ids_file.is_file():
        for r in load_jsonl(args.skip_ids_file):
            if r.get("id"):
                skip_ids.add(r["id"])

    args.shards_out.mkdir(parents=True, exist_ok=True)
    shard_metas: List[Dict[str, Any]] = []

    if args.mode == "pilot":
        chosen = select_pilot_15(lib_a, lib_b)
        # Split 15 pilot dossiers into 5 focused shards of 3 items each
        for i in range(0, len(chosen), 3):
            chunk = chosen[i : i + 3]
            sid = f"pilot_{i // 3 + 1:02d}"
            shard_metas.append(write_shard(args.shards_out / sid, sid, chunk))
        # Also write combined pilot_dossiers.jsonl for merger convenience
        with (args.shards_out / "pilot_dossiers.jsonl").open("w", encoding="utf-8") as f:
            for r in chosen:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        rem_a = [r for r in lib_a if r["id"] not in skip_ids]
        rem_b = [r for r in lib_b if r["id"] not in skip_ids]
        shard_metas.extend(shard_items(rem_a, "libA", args.shards_out, args.mm_shard_size, args.txt_shard_size))
        shard_metas.extend(shard_items(rem_b, "libB", args.shards_out, args.mm_shard_size, args.txt_shard_size))

    idx_path = args.shards_out / "shards_index.json"
    idx_path.write_text(json.dumps(shard_metas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Shards:{args.mode}] Created {len(shard_metas)} shards totaling {sum(s['count'] for s in shard_metas)} dossiers -> {idx_path}")


if __name__ == "__main__":
    main()
