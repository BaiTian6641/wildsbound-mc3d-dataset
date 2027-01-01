#!/usr/bin/env python3
"""Lossless Codex CLI Persistent Trajectory Exporter for Wildsbound MC-3D v4.2.
Preserves 100% of raw ~/.codex/sessions/**/rollout-*.jsonl files, real-time --json stdout logs,
detailed reasoning summaries, tool calls, and turn breakdowns into data/v4_2_work/codex_trajectories_export/."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

CODEX_SESSIONS = Path("/Users/tianrui6641/.codex/sessions")
DATASET_ROOT = Path("/Users/tianrui6641/Projects/wildsbound-mc3d-dataset")
LOGS_DIR = DATASET_ROOT / "data/v4_2_work/logs"
SESSIONS_JSON = DATASET_ROOT / "data/v4_1_work/astra_persistent_v2/sessions.json"
OUT_DIR = DATASET_ROOT / "data/v4_2_work/codex_trajectories_export"

KNOWN_SESSIONS = {
    "frostpaw_fox": "01a2cde2-6cf6-77f2-9bc9-ce89c987e80c",
    "mossback_stagling": "01a2cde2-c980-7510-a472-9e7bb7bea59d",
    "coral_pangolin": "01a2cde2-d10d-7f60-a016-79ce61fc992b",
    "moonveil_ferret": "01a2cde2-bf1b-78c3-86dc-149ac20d182f",
    "runic_warden_shrine": "01a2ce10-1324-7551-b75c-82e3f0b3f8ca",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_extra_sessions() -> dict[str, str]:
    found = dict(KNOWN_SESSIONS)
    # Also scan logs/codex_*.jsonl for any newly created session/thread IDs (Waves 3-4)
    if LOGS_DIR.exists():
        for jf in sorted(LOGS_DIR.glob("codex_*.jsonl")):
            slug = jf.stem.replace("codex_", "")
            try:
                with jf.open("r", encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f):
                        if i > 40:
                            break
                        if not line.strip().startswith("{"):
                            continue
                        obj = json.loads(line)
                        tid = obj.get("thread_id") or obj.get("session_id")
                        if tid and tid not in found.values():
                            found[slug] = tid
                            break
            except Exception:
                pass
    return found


def summarize_rollout(rollout: Path) -> dict:
    user_turns = 0
    reasoning_summaries = 0
    tool_calls = 0
    assistant_msgs = 0
    total_lines = 0
    models_seen = set()
    efforts_seen = set()
    with rollout.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            total_lines += 1
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else obj
            pt = payload.get("type", "")
            role = payload.get("role", "")
            if payload.get("model"):
                models_seen.add(str(payload["model"]))
            if payload.get("effort"):
                efforts_seen.add(str(payload["effort"]))
            if pt == "user_message" or obj.get("type") == "user_message":
                user_turns += 1
            elif pt == "reasoning" or obj.get("type") == "agent_reasoning":
                reasoning_summaries += len(payload.get("summary") or []) or (1 if payload.get("text") else 0)
            elif pt in ("function_call", "custom_tool_call"):
                tool_calls += 1
            elif role == "assistant" and pt == "message":
                assistant_msgs += 1
    return {
        "lines": total_lines,
        "bytes": rollout.stat().st_size,
        "sha256": sha256_file(rollout),
        "user_turns": user_turns,
        "reasoning_summaries": reasoning_summaries,
        "tool_calls": tool_calls,
        "assistant_msgs": assistant_msgs,
        "models": sorted(models_seen),
        "efforts": sorted(efforts_seen),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sessions = discover_extra_sessions()
    rollout_files = list(CODEX_SESSIONS.rglob("*.jsonl")) if CODEX_SESSIONS.exists() else []

    manifest = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_codex_sessions": str(CODEX_SESSIONS),
        "sessions": {},
        "stdout_jsonl_logs": [],
    }

    for name, sid in sorted(sessions.items()):
        matches = sorted([p for p in rollout_files if sid in p.name])
        s_dir = OUT_DIR / "sessions" / f"{name}__{sid[:8]}"
        s_dir.mkdir(parents=True, exist_ok=True)
        exported_rollouts = []
        for m in matches:
            dst = s_dir / m.name
            shutil.copy2(m, dst)
            stats = summarize_rollout(dst)
            stats["filename"] = m.name
            stats["source_path"] = str(m)
            exported_rollouts.append(stats)
        manifest["sessions"][name] = {
            "session_id": sid,
            "rollout_count": len(exported_rollouts),
            "rollouts": exported_rollouts,
        }
        print(f"Exported {name:24s} ({sid[:8]}): {len(exported_rollouts)} rollout(s), "
              f"turns={sum(r['user_turns'] for r in exported_rollouts)}, "
              f"reasonings={sum(r['reasoning_summaries'] for r in exported_rollouts)}, "
              f"tools={sum(r['tool_calls'] for r in exported_rollouts)}")

    # Copy all stdout --json logs as secondary redundant archive
    logs_out = OUT_DIR / "stdout_jsonl_logs"
    logs_out.mkdir(parents=True, exist_ok=True)
    if LOGS_DIR.exists():
        for lf in sorted(LOGS_DIR.glob("codex_*")):
            if lf.is_file() and lf.stat().st_size > 0:
                dst = logs_out / lf.name
                shutil.copy2(lf, dst)
                manifest["stdout_jsonl_logs"].append({
                    "filename": lf.name,
                    "bytes": dst.stat().st_size,
                    "sha256": sha256_file(dst),
                })

    (OUT_DIR / "trajectory_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nManifest written: {OUT_DIR / 'trajectory_manifest.json'}")


if __name__ == "__main__":
    main()
