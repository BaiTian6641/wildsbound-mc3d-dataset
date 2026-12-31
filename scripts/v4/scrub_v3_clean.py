#!/usr/bin/env python3
"""Step 2: Zero-Pollution Scrub of v3 Unified Base & v4 Phase-1 Work.

Removes ALL old `mc3d_craft` v1/v2 (digital-camo `_ihash`) Battle modeling samples from
positive SFT targets while keeping 100% pure GPT-6.3-Astra (9.5-9.8/10), Opus 5.5 Pilot v5
(9.5-9.6/10), verified Astra unified diffs, Blockbench MCP multi-turn, and exact-mechanics
hardcases intact.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path("/Users/tianrui6641/Projects/wildsbound-mc3d-dataset")
V3_DIR = ROOT / "data" / "v3_unified"
V4_WORK = ROOT / "data" / "v4_work"
V4_WORK.mkdir(parents=True, exist_ok=True)

BANNED_BATTLE_MODELS = {
    "kimi_k32_battle",
    "deepseek_battle_v4",
    "deepseek_v41_battle",
    "neon_battle_v4",
    "ds_v41",
    "kimi_k32",
    "neon_b4",
    "ds_b4",
}


def asst_text(row: dict) -> str:
    parts = []
    for m in row.get("messages", []):
        if m.get("role") == "assistant":
            c = m.get("content", "")
            parts.append(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))
    return "\n".join(parts)


def is_polluted_sft(row: dict) -> tuple[bool, str]:
    sm = str(row.get("source_model", "") or "")
    aid = str(row.get("asset_id", "") or "")
    sk = str(row.get("sample_kind", "") or "")
    txt = asst_text(row)
    if sm in BANNED_BATTLE_MODELS or "battle" in sm.lower():
        return True, f"battle_source:{sm}"
    if aid.startswith("battle/") and sk != "visual_critique":
        return True, f"battle_asset:{aid}"
    if ("from mc3d_craft import" in txt or "import mc3d_craft" in txt) and sk in (
        "text_to_3d",
        "surgical_rework",
        "multiturn_loop",
        "golden_asset",
        "pilot_hero",
        "text_to_3d_route_b",
    ):
        return True, f"old_mc3d_craft_code:{sk}"
    return False, ""


def scrub_sft_split(in_path: Path, out_path: Path) -> dict:
    kept, dropped = [], []
    drop_reasons = Counter()
    kept_models = Counter()
    for line in in_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        bad, reason = is_polluted_sft(row)
        if bad:
            dropped.append({"id": row.get("id"), "asset_id": row.get("asset_id"), "reason": reason})
            drop_reasons[reason] += 1
        else:
            kept.append(row)
            kept_models[row.get("source_model", "unk")] += 1
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n",
        encoding="utf-8",
    )
    return {
        "in_count": len(kept) + len(dropped),
        "kept": len(kept),
        "dropped": len(dropped),
        "drop_reasons": dict(drop_reasons),
        "dropped_ids": [d["id"] for d in dropped],
        "kept_source_models": dict(kept_models.most_common()),
    }


def scrub_dpo_split(in_path: Path, out_path: Path) -> dict:
    kept, dropped = [], []
    for line in in_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        chosen = json.dumps(row.get("chosen", ""), ensure_ascii=False)
        if "from mc3d_craft import" in chosen or "import mc3d_craft" in chosen:
            dropped.append(row.get("id"))
            continue
        kept.append(row)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n",
        encoding="utf-8",
    )
    return {"in_count": len(kept) + len(dropped), "kept": len(kept), "dropped": len(dropped), "dropped_ids": dropped}


def scrub_phase1_diffs() -> dict:
    """Keep ONLY pure GPT-6.3-Astra verified unified_diff_rework from Phase-1 Battle/Diff extract."""
    in_path = V4_WORK / "dossiers_battle_and_diffs.jsonl"
    out_path = V4_WORK / "dossiers_astra_diffs_clean.jsonl"
    kept, dropped = [], []
    drop_reasons = Counter()
    for line in in_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sm = str(row.get("source_model", "") or "")
        sk = str(row.get("sample_kind", "") or "")
        if sm == "gpt-6.3-astra" and sk == "unified_diff_rework":
            kept.append(row)
        else:
            dropped.append(row.get("id"))
            drop_reasons[f"{sm}:{sk}"] += 1
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n",
        encoding="utf-8",
    )
    return {"in_count": len(kept) + len(dropped), "kept": len(kept), "dropped": len(dropped), "drop_reasons": dict(drop_reasons)}


def main() -> None:
    report = {
        "v3_train_sft": scrub_sft_split(V3_DIR / "train_sft.jsonl", V4_WORK / "v3_clean_train_sft.jsonl"),
        "v3_val_sft": scrub_sft_split(V3_DIR / "val_sft.jsonl", V4_WORK / "v3_clean_val_sft.jsonl"),
        "v3_train_dpo": scrub_dpo_split(V3_DIR / "train_dpo.jsonl", V4_WORK / "v3_clean_train_dpo.jsonl"),
        "v3_val_dpo": scrub_dpo_split(V3_DIR / "val_dpo.jsonl", V4_WORK / "v3_clean_val_dpo.jsonl"),
        "phase1_astra_diffs": scrub_phase1_diffs(),
    }
    (V4_WORK / "scrub_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
