#!/usr/bin/env python3
"""Shared privacy/secret scrubber, copyright filter, and image deduplicator.

Strictly read-only with respect to Wildsbound / Codex / Antigravity sources.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import re
from pathlib import Path
from typing import Iterable

from PIL import Image

# Any path or filename matching these patterns is strictly excluded (Capcom copyright refs / side-by-side / comparison boards).
COPYRIGHT_PATTERNS = [
    re.compile(r"(?:^|[/\\])References(?:[/\\]|$)", re.I),
    re.compile(r"(?:^|[/\\])Motion(?:[/\\]|$)", re.I),
    re.compile(r"capcom", re.I),
    re.compile(r"comparison", re.I),
    re.compile(r"side[_-]?by[_-]?side", re.I),
    re.compile(r"(?:^|[/_-])sbs(?:[/_.-]|$)", re.I),
    re.compile(r"vs[_-]?ref|ref[_-]?vs", re.I),
    re.compile(r"ref[_-]?study|ref[_-]?sheet|official[_-]?ref|wilds[_-]?ref|reference", re.I),
    re.compile(r"source[_-]?views|_sources\.png$", re.I),
    re.compile(r"monster_hunter_wilds_ref", re.I),
]

# Secret patterns to redact cleanly before persisting any text.
SECRET_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]+PRIVATE KEY-----"), "<REDACTED_PRIVATE_KEY>"),
    (re.compile(r"\brf_(?:admin|wrk|cli|comp|join|tray)_[A-Za-z0-9._-]{8,}\b"), "<REDACTED_RF_TOKEN>"),
    (re.compile(r"\bsk-(?:proj-|ant-|live-)?[A-Za-z0-9_-]{16,}\b"), "<REDACTED_API_KEY>"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "<REDACTED_GH_TOKEN>"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "<REDACTED_GOOGLE_KEY>"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "<REDACTED_HF_TOKEN>"),
    (re.compile(r"(Authorization\s*:\s*Bearer\s+)[A-Za-z0-9._~+/=-]{12,}", re.I), r"\1<REDACTED_BEARER>"),
    (re.compile(r"((?:api_key|apiKey|bearer_token|admin_token|worker_token|secret_key)[\"'\s:=]+)[A-Za-z0-9._~+/=-]{16,}", re.I), r"\1<REDACTED_SECRET>"),
]

# Host / path sanitization (preserves relative repo structure, strips PII & local usernames dynamically).
_HOME_STR = str(Path.home())
_HOME_ESC = re.escape(_HOME_STR)
_USER_ESC = re.escape(Path.home().name)

PATH_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(_HOME_ESC + r"/Projects/Wildsbound/?"), "<repo>/"),
    (re.compile(_HOME_ESC + r"/Documents/ChatGPT-Tass/?"), "<legacy_repo>/"),
    (re.compile(_HOME_ESC + r"/Projects/RayFlock/?"), "<rayflock>/"),
    (re.compile(_HOME_ESC + r"/\.gemini/antigravity/brain/[0-9a-f-]+/?"), "<agent_work>/"),
    (re.compile(_HOME_ESC + r"/"), "<home>/"),
    (re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/Projects/Wildsbound/?"), "<repo>/"),
    (re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/"), "<remote_home>/"),
    (re.compile(r"\b" + _USER_ESC + r"\b", re.I), "<user>"),
    (re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b"), "<lan_host>"),
    (re.compile(r"\b100\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"), "<tailscale_host>"),
]

# Strict leak validator patterns (must have ZERO hits on final JSONL).
LEAK_CHECK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("local_user_path", re.compile(_HOME_ESC + r"/")),
    ("local_username", re.compile(r"\b" + _USER_ESC + r"\b", re.I)),
    ("rf_token", re.compile(r"\brf_(?:admin|wrk|cli|comp|join|tray)_[A-Za-z0-9._-]{8,}\b")),
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:proj-|ant-)[A-Za-z0-9_-]{16,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----")),
]

ASSET_ID_PATTERNS = [
    re.compile(r"assets_src/([a-z0-9_]+/[a-z0-9_]+)"),
    re.compile(r"<repo>/assets_src/([a-z0-9_]+/[a-z0-9_]+)"),
]


def is_copyrighted_path(path_or_text: str) -> bool:
    if not path_or_text:
        return False
    return any(p.search(path_or_text) for p in COPYRIGHT_PATTERNS)


def scrub_text(text: str) -> str:
    if not text:
        return ""
    out = text
    for pat, repl in SECRET_REPLACEMENTS:
        out = pat.sub(repl, out)
    for pat, repl in PATH_REPLACEMENTS:
        out = pat.sub(repl, out)
    return out


def infer_asset_id(texts: Iterable[str], fallback: str = "wildsbound_general") -> str:
    counts: dict[str, int] = {}
    for t in texts:
        if not t:
            continue
        for pat in ASSET_ID_PATTERNS:
            for m in pat.finditer(t):
                aid = m.group(1)
                counts[aid] = counts.get(aid, 0) + 1
    if not counts:
        return fallback
    return max(counts.items(), key=lambda kv: kv[1])[0]


def save_normalized_image_bytes(raw_bytes: bytes, images_dir: Path, max_edge: int = 1024) -> str | None:
    """Decode, verify, downscale to <= max_edge PNG, and store by SHA-256."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            w, h = im.size
            if w < 64 or h < 64:
                return None
            if im.mode not in ("RGB", "RGBA"):
                im = im.convert("RGB")
            elif im.mode == "RGBA":
                # Composite transparent pixels onto neutral dark slate matching Cycles review boards
                bg = Image.new("RGB", im.size, (32, 36, 42))
                bg.paste(im, mask=im.split()[3])
                im = bg
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=True)
            png_bytes = buf.getvalue()
    except Exception:
        return None

    digest = hashlib.sha256(png_bytes).hexdigest()[:16]
    images_dir.mkdir(parents=True, exist_ok=True)
    rel = f"images/{digest}.png"
    dst = images_dir.parent / rel
    if not dst.exists():
        tmp = dst.with_name(f".{digest}.{os.getpid()}.tmp")
        tmp.write_bytes(png_bytes)
        os.replace(tmp, dst)
    return rel


def save_normalized_image_file(src_path: Path, images_dir: Path, max_edge: int = 1024) -> str | None:
    if is_copyrighted_path(str(src_path)) or not src_path.is_file():
        return None
    try:
        return save_normalized_image_bytes(src_path.read_bytes(), images_dir, max_edge=max_edge)
    except Exception:
        return None


def decode_data_uri(uri: str) -> bytes | None:
    if not uri or "base64," not in uri:
        return None
    try:
        b64 = uri.split("base64,", 1)[1]
        return base64.b64decode(b64)
    except Exception:
        return None


def find_leaks(text: str) -> list[str]:
    hits = []
    for name, pat in LEAK_CHECK_PATTERNS:
        if pat.search(text):
            hits.append(name)
    return hits
