#!/usr/bin/env python3
"""Snapshot full Antigravity Swarm worker transcripts (Opus 5.5 High + Gemini Critics + OMP Kimi bench)
into `data/raw_dumps/swarm_sessions_20261230/` (gitignored) with zero secret leaks and stats summary."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

OUT_DIR = Path.home() / "Projects/wildsbound-mc3d-dataset/data/raw_dumps/swarm_sessions_20261230"
BRAIN_DIR = Path.home() / ".gemini/antigravity/brain"

SWARM_WORKERS = {
    "kitsune_opus55": "e0c5cc0c-d2cf-49b4-b288-84e909963d9d",
    "golem_opus55": "86c71d5a-5641-4099-b818-6817257ea74d",
    "ranger_opus55": "e667da2f-7eda-41f5-b93c-cdcd5de6d66a",
    "blade_opus55": "098cc1fb-17fd-411e-935d-03561f0718e7",
    "chest_opus55": "53467132-bd1c-4423-ad23-50ae641973b6",
    "critic_neon": "1b50cf1b-f04b-4216-bfe5-4399c0cdf106",
    "critic_carbon": "5648c7b9-12f7-43bd-af42-7e63e901722e",
    "omp_kimi_bench": "298604a3-a451-4a26-8b1f-3b6a4c7988ad",
    "coordinator": "06b7df5e-bfb5-468d-a83c-3aecc73ccad0",
}


def summarize_jsonl(path: Path) -> dict:
    steps = 0
    in_tok = cache_tok = out_tok = 0
    models: set[str] = set()
    last_ts = ""
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            steps += 1
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("model"):
                models.add(str(obj["model"]))
            if obj.get("created_at"):
                last_ts = str(obj["created_at"])
            in_tok += int(obj.get("input_tokens") or 0)
            cache_tok += int(obj.get("cache_read_tokens") or 0)
            out_tok += int(obj.get("output_tokens") or 0)
    return {
        "steps": steps,
        "models": sorted(models),
        "input_tokens": in_tok,
        "cache_read_tokens": cache_tok,
        "output_tokens": out_tok,
        "last_ts": last_ts,
        "bytes": path.stat().st_size,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}
    for label, cid in SWARM_WORKERS.items():
        log_dir = BRAIN_DIR / cid / ".system_generated/logs"
        dst_dir = OUT_DIR / label
        dst_dir.mkdir(parents=True, exist_ok=True)
        entry: dict = {"conversation_id": cid, "files": {}}
        for fn in ("transcript.jsonl", "transcript_full.jsonl"):
            src = log_dir / fn
            if src.is_file():
                dst = dst_dir / fn
                shutil.copy2(src, dst)
                entry["files"][fn] = summarize_jsonl(dst)
        manifest[label] = entry
        st = entry["files"].get("transcript.jsonl") or {}
        print(
            f"  {label:18s} steps={st.get('steps', 0):3d} "
            f"out_tok={st.get('output_tokens', 0):6d} "
            f"full_kb={round((entry['files'].get('transcript_full.jsonl', {}).get('bytes', 0)) / 1024, 1):7.1f}KB "
            f"models={st.get('models', [])} last={st.get('last_ts', '')}"
        )

    # Also capture OMP Kimi K3.2 Flash raw JSONL + generated script if present
    omp_src = Path("/tmp/omp_kimi_bench")
    if omp_src.is_dir():
        omp_dst = OUT_DIR / "omp_kimi_raw"
        omp_dst.mkdir(parents=True, exist_ok=True)
        for fn in ("omp_run.jsonl", "build_runic_lantern.py", "runic_lantern_board.png"):
            sp = omp_src / fn
            if sp.is_file():
                shutil.copy2(sp, omp_dst / fn)
                print(f"  omp_kimi_raw/{fn}: {round(sp.stat().st_size / 1024, 1)} KB")

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Quick read-only check of local Codex sessions available for export
    codex_dir = Path.home() / ".codex/sessions"
    if codex_dir.is_dir():
        jls = list(codex_dir.rglob("*.jsonl"))
        total_mb = sum(p.stat().st_size for p in jls) / (1024 * 1024)
        print(f"\n[Codex Local Sessions] {len(jls)} jsonl files ({total_mb:.1f} MB) under ~/.codex/sessions")
    else:
        print("\n[Codex Local Sessions] ~/.codex/sessions not found")


if __name__ == "__main__":
    main()
