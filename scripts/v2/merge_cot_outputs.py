#!/usr/bin/env python3
"""Merge Gemini Neon subagent CoT outputs back into immutable deterministic dossiers.

Why separate CoT synthesis from code emission:
  - Subagents inspect real render PNGs + evidence + code and output ONLY
    `{id, decision, quality_score, capcom_ref_visual_check, reasoning_by_turn[]}`.
  - This merger deterministically injects `reasoning_by_turn[i]` into
    `messages[asst_idx]["reasoning_content"]` without ever letting an LLM re-type
    or accidentally truncate verified Python scripts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


def load_dossiers(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                obj = json.loads(s)
                out[obj["id"]] = obj
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge shard cot_outputs.json files into full v2 JSONL records.")
    ap.add_argument("--dossiers-jsonl", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--report-json", type=Path, required=True)
    args = ap.parse_args()

    dossiers = load_dossiers(args.dossiers_jsonl)
    cot_map: Dict[str, Dict[str, Any]] = {}
    shard_files = sorted(args.shards_dir.glob("*/cot_outputs.json"))

    stats = Counter()
    stats["shard_files_found"] = len(shard_files)

    for sf in shard_files:
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
        except Exception as e:
            stats["corrupt_shard_json"] += 1
            print(f"[WARN] Corrupt shard JSON {sf}: {e}")
            continue
        items = data.get("items") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        for it in items:
            rid = it.get("id")
            if rid:
                cot_map[rid] = it

    merged: List[Dict[str, Any]] = []
    dropped_log: List[Dict[str, Any]] = []
    missing_ids: List[str] = []

    for rid, dos in dossiers.items():
        if rid not in cot_map:
            missing_ids.append(rid)
            stats["missing_cot"] += 1
            continue
        c = cot_map[rid]
        decision = str(c.get("decision") or "keep").lower().strip()
        if decision != "keep":
            stats["dropped_by_curator"] += 1
            dropped_log.append({"id": rid, "reason": f"curator_drop:{c.get('notes', '')}"})
            continue

        r_turns = c.get("reasoning_by_turn") or []
        if isinstance(r_turns, str):
            r_turns = [r_turns]

        msgs_out = []
        asst_idx = 0
        mismatch = False
        for m in dos["messages"]:
            nm = dict(m)
            if nm.get("role") == "assistant":
                if asst_idx < len(r_turns) and isinstance(r_turns[asst_idx], str) and r_turns[asst_idx].strip():
                    nm["reasoning_content"] = r_turns[asst_idx].strip()
                else:
                    mismatch = True
                asst_idx += 1
            msgs_out.append(nm)

        if mismatch or asst_idx == 0:
            stats["turn_count_mismatch"] += 1
            dropped_log.append({"id": rid, "reason": f"turn_mismatch:need={asst_idx},got={len(r_turns)}"})
            continue

        rec = {
            "id": rid,
            "library": dos["library"],
            "track": dos["track"],
            "sample_kind": dos["sample_kind"],
            "sub_track": dos.get("sub_track", dos["track"]),
            "source_model": dos.get("source_model", "unknown"),
            "cot_teacher": "gemini-neon",
            "curator_score": c.get("quality_score"),
            "asset_id": dos["asset_id"],
            "stage": dos.get("stage", ""),
            "images": dos.get("images", []),
            "messages": msgs_out,
        }
        if dos.get("thread_title"):
            rec["thread_title"] = dos["thread_title"]
        if dos.get("split_hint"):
            rec["split_hint"] = dos["split_hint"]
        merged.append(rec)
        stats["merged_ok"] += 1

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fout:
        for r in merged:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    rep = {
        "dossiers_total": len(dossiers),
        "cot_items_loaded": len(cot_map),
        "stats": dict(stats),
        "missing_ids_head": missing_ids[:30],
        "dropped_head": dropped_log[:30],
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
