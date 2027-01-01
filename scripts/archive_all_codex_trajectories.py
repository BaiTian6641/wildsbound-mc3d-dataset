#!/usr/bin/env python3
"""
Lossless Codex CLI Trajectory & Reasoning/CoT Archiver (Wildsbound MC-3D Dataset Lake).

Archives EVERY `.jsonl` rollout under `~/.codex/sessions/` into the `.gitignore`-isolated
`data/codex_trajectories_archive/` directory using macOS APFS copy-on-write clones (`cp -c`,
falling back to `shutil.copy2`), extracts EVERY reasoning/CoT record into lossless per-session
`<key>_cot.jsonl` + human-readable `<key>_cot.md`, and maintains an atomically locked
`archive_manifest.json` with SHA-256 digests, line counts, reasoning summary counts, and
project tags.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_SESSIONS_ROOT = Path("/Users/tianrui6641/.codex/sessions")
DEFAULT_ARCHIVE_ROOT = Path("/Users/tianrui6641/Projects/wildsbound-mc3d-dataset/data/codex_trajectories_archive")

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)

# Fast byte-level markers to avoid JSON-parsing multi-megabyte base64 image lines unnecessarily
PARSE_MARKERS = (
    b'"session_meta"',
    b'"turn_context"',
    b'"thread_settings_applied"',
    b'"reasoning"',
    b'"Reasoning"',
    b'"agent_reasoning"',
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clone_or_copy(src: Path, dst: Path, *, force: bool = False) -> str:
    """
    Preserve `src` independently at `dst` using macOS APFS CoW `cp -c` (0 extra disk space),
    falling back to `shutil.copy2`. Skips if `dst` already matches size & mtime when `not force`.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_st = src.stat()
    if not force and dst.exists():
        dst_st = dst.stat()
        if dst_st.st_size == src_st.st_size and abs(dst_st.st_mtime - src_st.st_mtime) < 1e-3:
            return "unchanged"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        res = subprocess.run(["/bin/cp", "-c", "-p", str(src), str(dst)], capture_output=True)
        if res.returncode == 0:
            return "apfs_cp_c"
    except Exception:
        pass
    shutil.copy2(src, dst)
    return "copy2"


def infer_project_tag(cwd: str, rollout_relpath: str = "") -> str:
    c = (cwd or "").strip()
    low = c.lower()
    if "wildsbound-mc3d-dataset" in low:
        return "wildsbound-mc3d-dataset"
    if "/wildsbound" in low or low.endswith("wildsbound"):
        return "wildsbound"
    if "/tass" in low or low.endswith("tass"):
        return "tass"
    if "synccraft" in low:
        return "synccraft"
    if c:
        base = Path(c).name
        if base:
            return re.sub(r"[^a-zA-Z0-9._-]+", "_", base).lower()
    return "unknown"


def _extract_summary_strings(raw_summary: Any) -> List[str]:
    out: List[str] = []
    if isinstance(raw_summary, str):
        s = raw_summary.strip()
        if s:
            out.append(s)
    elif isinstance(raw_summary, list):
        for item in raw_summary:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append(s)
            elif isinstance(item, dict):
                txt = item.get("text") or item.get("summary_text") or item.get("content")
                if isinstance(txt, str) and txt.strip():
                    out.append(txt.strip())
    return out


def _merge_unique_strings(a: List[str], b: List[str]) -> List[str]:
    seen = set(a)
    merged = list(a)
    for item in b:
        if item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


def _derive_archive_key(session_id: str, rollout_path: Path) -> str:
    """
    Use `<session_id>` for standard single-UUID rollouts, and `<uuid1>_<uuid2>` when a rollout
    filename encodes a forked/sub-segment dual UUID so no two rollouts collide in `extracted_cot/`.
    """
    uuids = UUID_RE.findall(rollout_path.name)
    if len(uuids) >= 2 and uuids[0].lower() != uuids[1].lower():
        return f"{uuids[0]}_{uuids[1]}"
    if session_id:
        return session_id
    if uuids:
        return uuids[0]
    return rollout_path.stem


def extract_rollout_cot(
    rollout_path: Path,
    rollout_relpath: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Single-pass streaming reader: computes exact SHA-256, line count, turn/tool stats, session
    metadata, and extracts EVERY reasoning/CoT record across all Codex CLI rollout schema versions.
    """
    hasher = hashlib.sha256()
    total_lines = 0
    user_turns = 0
    tool_calls = 0
    assistant_msgs = 0

    session_id = ""
    session_cwd = ""
    current_cwd = ""
    current_model = ""
    current_effort = ""
    current_turn_id = ""
    first_ts = ""
    last_ts = ""
    models_seen: set[str] = set()
    efforts_seen: set[str] = set()

    records: List[Dict[str, Any]] = []
    by_reasoning_id: Dict[str, Dict[str, Any]] = {}

    def _register_reasoning(
        *,
        record_type: str,
        reasoning_id: str,
        line_number: int,
        ordinal: Optional[int],
        timestamp: str,
        turn_id: str,
        cwd: str,
        model: str,
        effort: str,
        summary_list: List[str],
        raw_content: List[str],
        explicit_text: str,
        has_encrypted: bool,
        encrypted_bytes: int,
        started_at_ms: Optional[int] = None,
        completed_at_ms: Optional[int] = None,
    ) -> None:
        if reasoning_id and reasoning_id in by_reasoning_id:
            rec = by_reasoning_id[reasoning_id]
            if record_type not in rec["record_types"]:
                rec["record_types"].append(record_type)
            rec["summary"] = _merge_unique_strings(rec["summary"], summary_list)
            rec["raw_content"] = _merge_unique_strings(rec["raw_content"], raw_content)
            if has_encrypted:
                rec["has_encrypted_content"] = True
                rec["encrypted_content_bytes"] = max(rec["encrypted_content_bytes"], encrypted_bytes)
            if turn_id and not rec["turn_id"]:
                rec["turn_id"] = turn_id
            if cwd and not rec["cwd"]:
                rec["cwd"] = cwd
            if model and not rec["model"]:
                rec["model"] = model
            if effort and not rec["effort"]:
                rec["effort"] = effort
            if started_at_ms is not None and rec["started_at_ms"] is None:
                rec["started_at_ms"] = started_at_ms
            if completed_at_ms is not None and rec["completed_at_ms"] is None:
                rec["completed_at_ms"] = completed_at_ms
            parts = _merge_unique_strings(rec["summary"], rec["raw_content"])
            if explicit_text and explicit_text not in parts:
                parts.append(explicit_text)
            rec["text"] = "\n\n".join(parts)
            return

        parts = _merge_unique_strings(summary_list, raw_content)
        if explicit_text and explicit_text not in parts:
            parts.append(explicit_text)
        rec = {
            "session_id": session_id,
            "archive_key": "",  # populated once session_id finalized
            "rollout_relpath": rollout_relpath,
            "reasoning_id": reasoning_id,
            "record_types": [record_type],
            "line_number": line_number,
            "ordinal": ordinal,
            "timestamp": timestamp,
            "turn_id": turn_id,
            "cwd": cwd,
            "model": model,
            "effort": effort,
            "summary": summary_list,
            "raw_content": raw_content,
            "text": "\n\n".join(parts),
            "has_encrypted_content": has_encrypted,
            "encrypted_content_bytes": encrypted_bytes,
            "started_at_ms": started_at_ms,
            "completed_at_ms": completed_at_ms,
        }
        records.append(rec)
        if reasoning_id:
            by_reasoning_id[reasoning_id] = rec

    with rollout_path.open("rb") as f:
        for raw_line in f:
            hasher.update(raw_line)
            total_lines += 1
            stripped = raw_line.strip()
            if not stripped:
                continue

            # Cheap byte-level counters for non-CoT stats
            if b'"UserMessage"' in raw_line or b'"type":"user_message"' in raw_line or b'"type": "user_message"' in raw_line:
                user_turns += 1
            if (b'"type":"custom_tool_call"' in raw_line or b'"type": "custom_tool_call"' in raw_line
                    or b'"type":"function_call"' in raw_line or b'"type": "function_call"' in raw_line):
                tool_calls += 1
            if b'"AgentMessage"' in raw_line:
                assistant_msgs += 1

            # Capture rough timestamp from first/last JSON line without parsing huge lines
            if not first_ts:
                m_ts = re.search(rb'"timestamp"\s*:\s*"([^"]+)"', raw_line[:200])
                if m_ts:
                    first_ts = m_ts.group(1).decode("utf-8", errors="replace")
            m_ts_last = re.search(rb'"timestamp"\s*:\s*"([^"]+)"', raw_line[:200])
            if m_ts_last:
                last_ts = m_ts_last.group(1).decode("utf-8", errors="replace")

            if not any(m in raw_line for m in PARSE_MARKERS):
                continue

            try:
                obj = json.loads(raw_line.decode("utf-8", errors="replace"))
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue

            top_type = str(obj.get("type") or "")
            ts = str(obj.get("timestamp") or "")
            ordinal = obj.get("ordinal") if isinstance(obj.get("ordinal"), int) else None
            payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}
            pt = str(payload.get("type") or "")

            if top_type == "session_meta":
                sid = str(payload.get("id") or payload.get("session_id") or "")
                if sid and not session_id:
                    session_id = sid
                cwd = str(payload.get("cwd") or "")
                if cwd:
                    session_cwd = session_cwd or cwd
                    current_cwd = cwd
                continue

            if top_type == "turn_context":
                if payload.get("cwd"):
                    current_cwd = str(payload["cwd"])
                    session_cwd = session_cwd or current_cwd
                if payload.get("model"):
                    current_model = str(payload["model"])
                    models_seen.add(current_model)
                if payload.get("effort"):
                    current_effort = str(payload["effort"])
                    efforts_seen.add(current_effort)
                if payload.get("turn_id"):
                    current_turn_id = str(payload["turn_id"])
                continue

            if top_type == "event_msg" and pt == "thread_settings_applied":
                if payload.get("model"):
                    current_model = str(payload["model"])
                    models_seen.add(current_model)
                if payload.get("effort"):
                    current_effort = str(payload["effort"])
                    efforts_seen.add(current_effort)
                continue

            # Case 1: response_item with payload.type == "reasoning"
            if top_type == "response_item" and pt == "reasoning":
                rid = str(payload.get("id") or "")
                meta_pt = payload.get("internal_chat_message_metadata_passthrough")
                turn_id = (
                    str(meta_pt.get("turn_id"))
                    if isinstance(meta_pt, dict) and meta_pt.get("turn_id")
                    else current_turn_id
                )
                summary_list = _extract_summary_strings(payload.get("summary"))
                raw_content = _extract_summary_strings(payload.get("content") or payload.get("raw_content"))
                explicit_text = str(payload.get("text") or "").strip()
                enc = payload.get("encrypted_content")
                has_enc = isinstance(enc, str) and len(enc) > 0
                enc_len = len(enc) if has_enc else 0
                _register_reasoning(
                    record_type="response_item.reasoning",
                    reasoning_id=rid,
                    line_number=total_lines,
                    ordinal=ordinal,
                    timestamp=ts,
                    turn_id=turn_id,
                    cwd=current_cwd or session_cwd,
                    model=str(payload.get("model") or current_model),
                    effort=str(payload.get("effort") or current_effort),
                    summary_list=summary_list,
                    raw_content=raw_content,
                    explicit_text=explicit_text,
                    has_encrypted=has_enc,
                    encrypted_bytes=enc_len,
                )
                continue

            # Case 2: event_msg with payload.type == "item_completed" and payload.item.type == "Reasoning"
            if top_type == "event_msg" and pt == "item_completed":
                item = payload.get("item")
                if isinstance(item, dict) and str(item.get("type") or "").lower() == "reasoning":
                    rid = str(item.get("id") or "")
                    turn_id = str(payload.get("turn_id") or current_turn_id)
                    summary_list = _extract_summary_strings(item.get("summary_text") or item.get("summary"))
                    raw_content = _extract_summary_strings(item.get("raw_content") or item.get("content"))
                    explicit_text = str(item.get("text") or "").strip()
                    enc = item.get("encrypted_content")
                    has_enc = isinstance(enc, str) and len(enc) > 0
                    enc_len = len(enc) if has_enc else 0
                    _register_reasoning(
                        record_type="event_msg.item_completed.Reasoning",
                        reasoning_id=rid,
                        line_number=total_lines,
                        ordinal=ordinal,
                        timestamp=ts,
                        turn_id=turn_id,
                        cwd=current_cwd or session_cwd,
                        model=current_model,
                        effort=current_effort,
                        summary_list=summary_list,
                        raw_content=raw_content,
                        explicit_text=explicit_text,
                        has_encrypted=has_enc,
                        encrypted_bytes=enc_len,
                        started_at_ms=payload.get("started_at_ms") if isinstance(payload.get("started_at_ms"), int) else None,
                        completed_at_ms=payload.get("completed_at_ms") if isinstance(payload.get("completed_at_ms"), int) else None,
                    )
                continue

            # Case 3: legacy/alternate top-level or event_msg `agent_reasoning` / `reasoning`
            if top_type in ("reasoning", "agent_reasoning") or pt in ("agent_reasoning",):
                src_obj = payload if payload else obj
                rid = str(src_obj.get("id") or obj.get("id") or "")
                turn_id = str(src_obj.get("turn_id") or obj.get("turn_id") or current_turn_id)
                summary_list = _extract_summary_strings(src_obj.get("summary") or src_obj.get("summary_text"))
                raw_content = _extract_summary_strings(src_obj.get("raw_content") or src_obj.get("content"))
                explicit_text = str(src_obj.get("text") or obj.get("text") or "").strip()
                enc = src_obj.get("encrypted_content") or obj.get("encrypted_content")
                has_enc = isinstance(enc, str) and len(enc) > 0
                enc_len = len(enc) if has_enc else 0
                rec_type = f"{top_type}.{pt}" if pt else top_type
                _register_reasoning(
                    record_type=rec_type,
                    reasoning_id=rid,
                    line_number=total_lines,
                    ordinal=ordinal,
                    timestamp=ts,
                    turn_id=turn_id,
                    cwd=str(src_obj.get("cwd") or current_cwd or session_cwd),
                    model=str(src_obj.get("model") or current_model),
                    effort=str(src_obj.get("effort") or current_effort),
                    summary_list=summary_list,
                    raw_content=raw_content,
                    explicit_text=explicit_text,
                    has_encrypted=has_enc,
                    encrypted_bytes=enc_len,
                )

    if not session_id:
        m_uuid = UUID_RE.search(rollout_path.name)
        session_id = m_uuid.group(0) if m_uuid else rollout_path.stem

    archive_key = _derive_archive_key(session_id, rollout_path)
    for rec in records:
        rec["session_id"] = session_id
        rec["archive_key"] = archive_key

    summary_item_count = sum(
        len(r["summary"]) if r["summary"] else (1 if r["text"] else 0)
        for r in records
    )
    records_with_summary = sum(1 for r in records if r["summary"] or r["text"])
    encrypted_count = sum(1 for r in records if r["has_encrypted_content"])

    project_tag = infer_project_tag(session_cwd or current_cwd, rollout_relpath)
    meta = {
        "session_id": session_id,
        "archive_key": archive_key,
        "rollout_filename": rollout_path.name,
        "rollout_relpath": rollout_relpath,
        "project_tag": project_tag,
        "cwd": session_cwd or current_cwd,
        "models": sorted(models_seen),
        "efforts": sorted(efforts_seen),
        "first_timestamp": first_ts,
        "last_timestamp": last_ts,
        "bytes": rollout_path.stat().st_size,
        "sha256": hasher.hexdigest(),
        "line_count": total_lines,
        "user_turns": user_turns,
        "tool_calls": tool_calls,
        "assistant_messages": assistant_msgs,
        "reasoning_records": len(records),
        "reasoning_records_with_summary": records_with_summary,
        "reasoning_summaries": summary_item_count,
        "encrypted_reasoning_records": encrypted_count,
    }
    return meta, records


def write_cot_outputs(
    meta: Dict[str, Any],
    records: List[Dict[str, Any]],
    cot_jsonl_path: Path,
    cot_md_path: Path,
) -> None:
    cot_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with cot_jsonl_path.open("w", encoding="utf-8") as jf:
        for rec in records:
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    lines: List[str] = [
        f"# Codex CoT & Reasoning Archive — `{meta['archive_key']}`",
        "",
        f"- **Session ID**: `{meta['session_id']}`",
        f"- **Project Tag**: `{meta['project_tag']}`",
        f"- **CWD**: `{meta['cwd'] or 'unknown'}`",
        f"- **Models**: `{', '.join(meta['models']) or 'unknown'}`",
        f"- **Efforts**: `{', '.join(meta['efforts']) or 'unknown'}`",
        f"- **Window**: `{meta['first_timestamp']}` -> `{meta['last_timestamp']}`",
        f"- **Rollout**: `{meta['rollout_relpath']}` (`{meta['bytes']}` bytes, `{meta['line_count']}` lines, SHA-256 `{meta['sha256']}`)",
        f"- **Reasoning Stats**: `{meta['reasoning_records']}` records | `{meta['reasoning_summaries']}` summary items | `{meta['reasoning_records_with_summary']}` with plaintext summary | `{meta['encrypted_reasoning_records']}` with encrypted CoT",
        "",
        "---",
        "",
    ]

    if not records:
        lines.append("_No reasoning records present in this rollout._")
        lines.append("")
    else:
        last_turn = None
        for idx, rec in enumerate(records, start=1):
            turn_id = rec.get("turn_id") or "unknown_turn"
            if turn_id != last_turn:
                lines.append(f"## Turn `{turn_id}`")
                lines.append("")
                last_turn = turn_id
            hdr_bits = [f"### #{idx}"]
            if rec.get("timestamp"):
                hdr_bits.append(f"`{rec['timestamp']}`")
            if rec.get("model"):
                hdr_bits.append(f"`{rec['model']}`")
            if rec.get("effort"):
                hdr_bits.append(f"effort=`{rec['effort']}`")
            if rec.get("has_encrypted_content"):
                hdr_bits.append(f"encrypted=`{rec['encrypted_content_bytes']}B`")
            lines.append(" | ".join(hdr_bits))
            lines.append("")
            if rec.get("text"):
                lines.append(rec["text"])
            elif rec.get("has_encrypted_content"):
                lines.append(f"_[Encrypted reasoning block: {rec['encrypted_content_bytes']} bytes; no plaintext summary emitted]_")
            else:
                lines.append("_[Empty reasoning record]_")
            lines.append("")

    cot_md_path.parent.mkdir(parents=True, exist_ok=True)
    cot_md_path.write_text("\n".join(lines), encoding="utf-8")


def archive_single_rollout(
    rollout_src: Path,
    *,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    archive_root: Path = DEFAULT_ARCHIVE_ROOT,
    force_clone: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    try:
        relpath = str(rollout_src.resolve().relative_to(sessions_root.resolve()))
    except Exception:
        relpath = rollout_src.name

    raw_dst = archive_root / "raw_sessions" / relpath
    clone_method = clone_or_copy(rollout_src, raw_dst, force=force_clone)

    meta, records = extract_rollout_cot(raw_dst, relpath)
    key = meta["archive_key"]
    cot_jsonl_path = archive_root / "extracted_cot" / f"{key}_cot.jsonl"
    cot_md_path = archive_root / "extracted_cot" / f"{key}_cot.md"
    write_cot_outputs(meta, records, cot_jsonl_path, cot_md_path)

    meta["source_path"] = str(rollout_src)
    meta["raw_archived_path"] = str(raw_dst)
    meta["cot_jsonl_path"] = str(cot_jsonl_path)
    meta["cot_md_path"] = str(cot_md_path)
    meta["clone_method"] = clone_method
    meta["archived_at_utc"] = _utc_now_iso()
    return meta, records


def _compute_manifest_totals(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_proj = Counter(e.get("project_tag", "unknown") for e in entries)
    by_clone = Counter(e.get("clone_method", "unknown") for e in entries)
    return {
        "rollouts_total": len(entries),
        "unique_session_ids": len({e["session_id"] for e in entries}),
        "total_raw_bytes": sum(int(e.get("bytes", 0)) for e in entries),
        "total_raw_lines": sum(int(e.get("line_count", 0)) for e in entries),
        "total_user_turns": sum(int(e.get("user_turns", 0)) for e in entries),
        "total_tool_calls": sum(int(e.get("tool_calls", 0)) for e in entries),
        "total_reasoning_records": sum(int(e.get("reasoning_records", 0)) for e in entries),
        "total_reasoning_records_with_summary": sum(int(e.get("reasoning_records_with_summary", 0)) for e in entries),
        "total_reasoning_summaries": sum(int(e.get("reasoning_summaries", 0)) for e in entries),
        "total_encrypted_reasoning_records": sum(int(e.get("encrypted_reasoning_records", 0)) for e in entries),
        "by_project_tag": dict(sorted(by_proj.items())),
        "by_clone_method": dict(sorted(by_clone.items())),
    }


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def update_manifest_entries(
    new_entries: List[Dict[str, Any]],
    *,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    archive_root: Path = DEFAULT_ARCHIVE_ROOT,
    replace_all: bool = False,
) -> Dict[str, Any]:
    """Concurrency-safe locked update of `archive_manifest.json`."""
    archive_root.mkdir(parents=True, exist_ok=True)
    lock_path = archive_root / ".archive_manifest.lock"
    manifest_path = archive_root / "archive_manifest.json"
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            existing_map: Dict[str, Dict[str, Any]] = {}
            if not replace_all and manifest_path.exists():
                try:
                    prev = json.loads(manifest_path.read_text(encoding="utf-8"))
                    for item in prev.get("sessions", []):
                        existing_map[item["archive_key"]] = item
                except Exception:
                    existing_map = {}
            for item in new_entries:
                existing_map[item["archive_key"]] = item
            merged = sorted(
                existing_map.values(),
                key=lambda x: (x.get("first_timestamp") or "", x.get("rollout_relpath") or ""),
            )
            manifest = {
                "schema_version": "wildsbound_codex_cot_archive_v1",
                "archived_at_utc": _utc_now_iso(),
                "sessions_root": str(sessions_root),
                "archive_root": str(archive_root),
                "totals": _compute_manifest_totals(merged),
                "sessions": merged,
            }
            _atomic_write_json(manifest_path, manifest)
            return manifest
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def archive_all_sessions(
    *,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    archive_root: Path = DEFAULT_ARCHIVE_ROOT,
    force_clone: bool = False,
) -> Dict[str, Any]:
    rollouts = sorted(sessions_root.rglob("*.jsonl")) if sessions_root.exists() else []
    entries: List[Dict[str, Any]] = []
    for idx, rpath in enumerate(rollouts, start=1):
        meta, _ = archive_single_rollout(
            rpath,
            sessions_root=sessions_root,
            archive_root=archive_root,
            force_clone=force_clone,
        )
        entries.append(meta)
        if idx % 40 == 0 or idx == len(rollouts):
            print(
                f"[{idx:3d}/{len(rollouts)}] archived {meta['archive_key'][:24]} "
                f"({meta['project_tag']}, rec={meta['reasoning_records']}, sum={meta['reasoning_summaries']})",
                file=sys.stderr,
            )
    return update_manifest_entries(
        entries,
        sessions_root=sessions_root,
        archive_root=archive_root,
        replace_all=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Losslessly archive all Codex CLI sessions (APFS cp -c) and extract CoT/reasoning summaries."
    )
    parser.add_argument("--sessions-root", type=Path, default=DEFAULT_SESSIONS_ROOT)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--rollout", type=Path, default=None, help="Archive a single specific rollout .jsonl file")
    parser.add_argument("--session-id", type=str, default=None, help="Archive all rollouts matching this session ID")
    parser.add_argument("--force-clone", action="store_true", help="Re-clone even if size/mtime match")
    args = parser.parse_args()

    if args.rollout is not None:
        meta, _ = archive_single_rollout(
            args.rollout,
            sessions_root=args.sessions_root,
            archive_root=args.archive_root,
            force_clone=True,
        )
        update_manifest_entries(
            [meta],
            sessions_root=args.sessions_root,
            archive_root=args.archive_root,
            replace_all=False,
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    if args.session_id:
        matches = sorted(p for p in args.sessions_root.rglob("*.jsonl") if args.session_id in p.name)
        if not matches:
            print(f"No rollout found for session_id={args.session_id}", file=sys.stderr)
            sys.exit(2)
        entries = []
        for m in matches:
            meta, _ = archive_single_rollout(
                m,
                sessions_root=args.sessions_root,
                archive_root=args.archive_root,
                force_clone=True,
            )
            entries.append(meta)
        update_manifest_entries(
            entries,
            sessions_root=args.sessions_root,
            archive_root=args.archive_root,
            replace_all=False,
        )
        print(json.dumps({"archived": entries}, indent=2, ensure_ascii=False))
        return

    manifest = archive_all_sessions(
        sessions_root=args.sessions_root,
        archive_root=args.archive_root,
        force_clone=args.force_clone,
    )
    print(json.dumps(manifest["totals"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
