#!/usr/bin/env python3
"""Shared deterministic ETL utilities for Wildsbound MC-3D v2 & Personal Workflow datasets.

Design invariants (anti-defensive, zero-truncation, zero-leak):
  1. Never truncate assistant Python code (`... [truncated]` is banned).
  2. Reconstruct before-file context via VirtualRepoTracker + read-only repo fallback
     so surgical rework turns have ZERO phantom imports.
  3. Extract ONLY real audit/compiler/verifier outputs (never unrelated `cat` docs).
  4. Enforce strict dual-library copyright & privacy boundaries:
       - Library A (`mc3d_lora`): zero Capcom refs/comparison plates, zero paths/IPs/secrets.
       - Library B (`personal_workflow`): zero credentials/API keys/tokens; keeps local Tass refs & paths.
  5. Align natively with `nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`:
       - Thinking lives strictly in `message["reasoning_content"]` (NEVER `<think>` inside `content`).
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PIL import Image

DS_ROOT = Path("/Users/tianrui6641/Projects/wildsbound-mc3d-dataset")
WB_ROOT = Path("/Users/tianrui6641/Projects/Wildsbound")
TASS_ROOT = Path("/Users/tianrui6641/Documents/ChatGPT/Tass")
CODEX_EXPORT_ROOT = Path("/Users/tianrui6641/Exports/codex_trajectories_20261230")
PERSONAL_OUT_ROOT = Path("/Users/tianrui6641/Exports/personal_workflow_dataset_20261230")

sys.path.insert(0, str(DS_ROOT / "scripts"))
from scrubber import (  # noqa: E402
    LEAK_CHECK_PATTERNS,
    SECRET_REPLACEMENTS,
    find_leaks,
    infer_asset_id,
    is_copyrighted_path,
    save_normalized_image_file,
    scrub_text,
)

# Extra copyright patterns specifically for Codex command/text context around an image
EXTRA_CAPCOM_CONTEXT_RE = re.compile(
    r"(?:References/|Motion/|WeaponPouch/|side[_-]?by[_-]?side|vs[_-]?ref|ref[_-]?vs|wilds_ref|official_ref|capcom|comparison\.png|_sbs\.png|ref_comparison)",
    re.I,
)

# Codex system/harness preamble strippers (only strips injected boilerplate, never user intent)
BOILERPLATE_BLOCKS = [
    re.compile(r"# AGENTS\.md instructions[\s\S]*?</INSTRUCTIONS>\s*", re.I),
    re.compile(r"<environment_context>[\s\S]*?</environment_context>\s*", re.I),
    re.compile(r"<collaboration_mode>[\s\S]*?</collaboration_mode>\s*", re.I),
    re.compile(r"<permissions instructions>[\s\S]*?</permissions instructions>\s*", re.I),
    re.compile(r"<skill>[\s\S]*?</skill>\s*", re.I),
]

# JS-REPL write / shell extraction regexes
WRITE_HELPER_RE = re.compile(
    r"await\s+eval\(\s*load\(\s*['\"](?:write|put)['\"]\s*\)\s*\)\(\s*['\"]([^'\"]+)['\"]\s*,\s*`([\s\S]*?)`\s*\)",
    re.M,
)
RUN_HELPER_RE = re.compile(
    r"await\s+eval\(\s*load\(\s*['\"][A-Za-z0-9_]+['\"]\s*\)\s*\)\(\s*`([\s\S]*?)`\s*\)",
    re.M,
)
HEREDOC_WRITE_RE = re.compile(
    r"cat\s*(?:>\s*|<<\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*>\s*)([^\s;&|]+)\s*(?:<<\s*['\"]?([A-Za-z0-9_]+)['\"]?)?\n([\s\S]*?)\n(?:\1|\3)[ \t]*(?=\n|$)",
    re.M,
)
CAT_REDIRECT_RE = re.compile(
    r"cat\s+>\s*([^\s;&|]+)\s*<<\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*\n([\s\S]*?)\n\2[ \t]*(?=\n|$)",
    re.M,
)
CAT_HEREDOC_FIRST_RE = re.compile(
    r"cat\s+<<\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*>\s*([^\s;&|]+)\s*\n([\s\S]*?)\n\1[ \t]*(?=\n|$)",
    re.M,
)
PY_HEREDOC_RE = re.compile(
    r"(?:/usr/bin/)?python3[^\n]*<<\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*\n([\s\S]*?)\n\1[ \t]*(?=\n|$)",
    re.M,
)

# Real audit/compiler command detector (NEVER matches plain `cat docs/...` or JSON file dumps)
AUDIT_CMD_RE = re.compile(
    r"(?:audit_ecology_asset|audit_pilot_deai|compile_bbmodel|verify_compiler|rlvr_reward|render_mc3d_board|rayflock_render|pytest|check_licenses|asset_compiler|verify\.py|baseline\.py|polish\.py)",
    re.I,
)
DOC_OR_DUMP_CMD_RE = re.compile(
    r"^\s*(?:cd\s+[^\n;&|]+&&\s*)?(?:cat|head|tail|sed|nl|jq|less|more|rg|grep|ls|find|stat|wc)\b",
    re.I,
)
AUDIT_OUT_SIGNAL_RE = re.compile(
    r"(?:\bPASS\b|\bFAIL\b|\"passed\"\s*:|uv_overlaps|singles_orphans|checker_2x2|connected_ratio|bare_multi_axis|labpbr_size|Traceback \(most recent call last\)|AssertionError|ValueError|RuntimeError|exit_code=[1-9]|reward=)",
    re.I,
)

PROBE_PATH_RE = re.compile(
    r"(?:^|/)(?:\.work|_work|tmp|scratch|WorkG3/bb\.py|probe|ping|diag_|inspect_|check_status|test_mcp|_tmp)",
    re.I,
)
DOMAIN_3D_CODE_RE = re.compile(
    r"(?:\bbpy\b|bmesh|mathutils|\.bbmodel|elements|outliner|textures|albedo|roughness|metallic|normal|emissive|labpbr|PIL|Image|numpy|np\.|uv|cube|group|bone|keyframes|rotation|origin|from|to|shader|Cycles|Principled|deai_mc_tex|mc3d_craft)",
    re.I,
)

# Secret-only scrubber for Library B (keeps local Tass paths and lore intact)
SECRET_ONLY_LEAK_RE = [
    ("rf_token", re.compile(r"\brf_(?:admin|wrk|cli|comp|join|tray)_[A-Za-z0-9._-]{8,}\b")),
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:proj-|ant-)[A-Za-z0-9_-]{16,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----")),
]


def scrub_lib_a(text: str) -> str:
    """Strict Library A scrubber: secrets + usernames + paths + LAN IPs."""
    if not text:
        return ""
    out = scrub_text(text)
    # Also scrub Tass path explicitly (scrubber.py had ChatGPT-Tass with hyphen, real dir is ChatGPT/Tass)
    home_esc = re.escape(str(Path.home()))
    out = re.sub(home_esc + r"/Documents/ChatGPT/Tass/?", "<tass_repo>/", out)
    out = re.sub(r"<home>/Documents/ChatGPT/Tass/?", "<tass_repo>/", out)
    out = re.sub(r"<home>/Exports/codex_trajectories_20261230/?", "<archive>/", out)
    return out


def scrub_lib_b(text: str) -> str:
    """Library B scrubber: redacts ONLY credentials/API keys/tokens; keeps paths & Tass lore intact."""
    if not text:
        return ""
    out = text
    for pat, repl in SECRET_REPLACEMENTS:
        out = pat.sub(repl, out)
    return out


def find_leaks_lib_a(text: str) -> List[str]:
    hits = find_leaks(text)
    if "eval(load(" in text:
        hits.append("codex_js_eval_wrapper")
    if "... [truncated]" in text:
        hits.append("truncated_code_marker")
    if "{max_output_tokens:" in text or "{yield_time_ms:" in text:
        hits.append("codex_js_repl_trailer")
    return hits


def find_leaks_lib_b(text: str) -> List[str]:
    hits = []
    for name, pat in SECRET_ONLY_LEAK_RE:
        if pat.search(text):
            hits.append(name)
    return hits


def strip_codex_boilerplate(text: str) -> str:
    s = text or ""
    for pat in BOILERPLATE_BLOCKS:
        s = pat.sub("", s)
    return s.strip()


def unescape_js_template(s: str) -> str:
    return s.replace("\\`", "`").replace("\\${", "${").replace("\\\\", "\\")


def estimate_tokens_text(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return int(ascii_chars / 3.5 + non_ascii / 1.5)


def estimate_tokens_messages(messages: List[Dict[str, Any]], n_images: int = 0) -> int:
    total = 0
    for m in messages:
        rc = m.get("reasoning_content") or ""
        if rc:
            total += estimate_tokens_text(rc) + 12
        c = m.get("content")
        if isinstance(c, str):
            total += estimate_tokens_text(c)
        elif isinstance(c, list):
            for blk in c:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    total += estimate_tokens_text(str(blk.get("text") or ""))
        total += 10
    total += 400 * n_images
    return total


def is_valid_python(code: str) -> bool:
    if not code or len(code.strip()) < 30:
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def analyze_python_local_imports(code: str) -> Tuple[bool, List[str]]:
    """Return (syntax_ok, list_of_non_stdlib_local_module_names)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, []
    stdlib = getattr(sys, "stdlib_module_names", set()) | {
        "numpy", "PIL", "bpy", "bmesh", "mathutils", "scipy", "cv2", "torch",
        "json", "math", "os", "sys", "re", "pathlib", "argparse", "uuid",
        "hashlib", "base64", "io", "copy", "collections", "itertools",
        "functools", "dataclasses", "typing", "subprocess", "shutil", "time",
        "struct", "random", "statistics", "tempfile", "concurrent", "glob",
        "csv", "datetime", "fractions", "decimal", "enum", "contextlib",
        "__future__", "zlib", "gzip", "tarfile", "zipfile", "urllib",
    }
    locals_found: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in stdlib and root not in locals_found:
                    locals_found.append(root)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root not in stdlib and root not in locals_found:
                    locals_found.append(root)
    return True, locals_found


def extract_module_interface(py_src: str, max_chars: int = 3200) -> str:
    """Return full module if compact, else AST-extracted constants + class/def signatures + docstrings."""
    if len(py_src) <= max_chars:
        return py_src.strip()
    try:
        tree = ast.parse(py_src)
    except SyntaxError:
        return py_src[:max_chars].rsplit("\n", 1)[0]
    lines = py_src.splitlines()
    out: List[str] = []
    doc = ast.get_docstring(tree)
    if doc:
        out.append(f'"""{doc[:300]}"""')
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            seg = lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)]
            out.append("\n".join(seg))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            seg = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
            if len(seg) <= 220:
                out.append(seg)
            else:
                out.append(seg.splitlines()[0] + "  # ...")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig_line = lines[node.lineno - 1]
            fdoc = ast.get_docstring(node)
            if fdoc:
                out.append(f'{sig_line}\n    """{fdoc.splitlines()[0][:140]}"""\n    ...')
            else:
                out.append(f"{sig_line}\n    ...")
        elif isinstance(node, ast.ClassDef):
            out.append(lines[node.lineno - 1])
            cdoc = ast.get_docstring(node)
            if cdoc:
                out.append(f'    """{cdoc.splitlines()[0][:140]}"""')
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append(f"    {lines[sub.lineno - 1].strip()}\n        ...")
    rendered = "\n".join(out)
    if len(rendered) > max_chars:
        rendered = rendered[:max_chars].rsplit("\n", 1)[0]
    return rendered


def unwrap_shell_command(cmd: str) -> str:
    """Unwrap `/bin/zsh -lc '...'` or `/bin/zsh -lc "..."` shell quoting cleanly."""
    if not cmd:
        return ""
    s = cmd.strip()
    if re.match(r"^(?:/bin/)?(?:zsh|bash|sh)\s+-[a-z]*c\s+", s):
        try:
            parts = shlex.split(s)
            if len(parts) >= 3:
                return parts[-1]
        except Exception:
            # Manual fallback for truncated/unusual shell strings
            m = re.match(r"^(?:/bin/)?(?:zsh|bash|sh)\s+-[a-z]*c\s+(['\"])([\s\S]*)\1$", s)
            if m:
                q, inner = m.group(1), m.group(2)
                if q == "'":
                    return inner.replace("'\\''", "'")
                return inner.replace('\\"', '"').replace("\\'", "'").replace("\\\\", "\\")
    return s


def extract_written_files_from_command(cmd: str) -> List[Tuple[str, str]]:
    """Extract (rel_path, content) written by shell heredocs, inline python scripts, or Codex JS-REPL write helpers."""
    found: List[Tuple[str, str]] = []
    if not cmd:
        return found
    unwrapped = unwrap_shell_command(cmd)

    # 1. JS-REPL write helpers
    for txt in (cmd, unwrapped):
        for m in WRITE_HELPER_RE.finditer(txt):
            fname = m.group(1).strip()
            body = unescape_js_template(m.group(2))
            if fname and len(body) >= 40:
                found.append((fname, body))

    # 2. Unwrap shell blocks inside JS-REPL run helpers
    search_texts = [unwrapped]
    if unwrapped != cmd:
        search_texts.append(cmd)
    for txt in list(search_texts):
        for m in RUN_HELPER_RE.finditer(txt):
            search_texts.append(unescape_js_template(m.group(1)))

    seen_keys = {(f, len(b)) for f, b in found}
    for txt in search_texts:
        for pat, p_idx, b_idx in ((CAT_REDIRECT_RE, 1, 3), (CAT_HEREDOC_FIRST_RE, 2, 3)):
            for m in pat.finditer(txt):
                fname = m.group(p_idx).strip().strip("'\"")
                body = m.group(b_idx)
                if fname and len(body) >= 40 and (fname, len(body)) not in seen_keys:
                    seen_keys.add((fname, len(body)))
                    found.append((fname, body))
    return found


def is_substantive_3d_script(path: str, code: str) -> bool:
    """Reject tiny .work/ probe scripts & MCP JSON-RPC pings; require substantive valid Python 3D scripts."""
    if not path or not path.endswith(".py"):
        return False
    if PROBE_PATH_RE.search(path):
        return False
    s = (code or "").strip()
    if len(s) < 500 or not is_valid_python(s):
        return False
    # Reject bare MCP tools/list or get_status ping wrappers with no actual modeling/rendering code
    if ("tools/list" in s or "get_status" in s) and len(s) < 1800 and not re.search(r"\b(?:add_cubes|paint_faces|bpy\.|bmesh|Image\.new|outliner|elements)\b", s):
        return False
    return bool(DOMAIN_3D_CODE_RE.search(s))


def is_real_audit_step(cmd: str, output: str) -> bool:
    if not output or len(output.strip()) < 20:
        return False
    unwrapped = unwrap_shell_command(cmd or "")
    c_low = unwrapped.lower()
    # Explicitly reject plain file-reading / doc-printing / JSON-dump commands
    if DOC_OR_DUMP_CMD_RE.search(unwrapped) and not AUDIT_CMD_RE.search(c_low):
        return False
    if re.search(r"\b(?:cat|head|tail|sed|nl|jq)\b[^;&|\n]*\.(?:md|json|bbmodel|txt|py)\b", c_low) and not AUDIT_CMD_RE.search(c_low):
        return False
    o_low = output.lower()
    if "# wildsbound（荒野远征）总体架构" in o_low or "全项目冻结决策表" in output or "## 3. labpbr 1.3 通道自动重排公式" in o_low:
        return False
    # Reject raw huge animation/bbmodel JSON dumps that lack real audit verdict signals
    if output.lstrip().startswith("{") and '"animations"' in output[:400] and '"passed"' not in output[:800]:
        return False
    return bool(AUDIT_CMD_RE.search(c_low) or AUDIT_OUT_SIGNAL_RE.search(output))


def is_clean_render_image_lib_a(img_path: Path, context_text: str = "") -> bool:
    """Return True iff image file exists and is usable (no over-aggressive reference blocking for private local LoRA)."""
    return img_path.is_file()


_IMG_SAVE_CACHE: Dict[Tuple[str, str, int], Optional[str]] = {}


def save_normalized_image_v2(src_path: Path, images_dir: Path, max_edge: int = 1024) -> Optional[str]:
    """Fast, atomic, non-blocking normalized PNG saver for private .gitignored training datasets.

    - Uses compress_level=4 (5-8x faster than optimize=True) + per-run path cache.
    - Guarantees output exists on disk before returning relative path `images/<digest>.png`.
    - Does NOT aggressively strip reference sheets or comparison boards (git hygiene stays in .gitignore).
    """
    if not src_path or not src_path.is_file():
        return None
    cache_key = (str(src_path.resolve()), str(images_dir.resolve()), max_edge)
    if cache_key in _IMG_SAVE_CACHE:
        cached = _IMG_SAVE_CACHE[cache_key]
        if cached and (images_dir.parent / cached).is_file():
            return cached
    try:
        raw_bytes = src_path.read_bytes()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            w, h = im.size
            if w < 64 or h < 64:
                _IMG_SAVE_CACHE[cache_key] = None
                return None
            if im.mode not in ("RGB", "RGBA"):
                im = im.convert("RGB")
            elif im.mode == "RGBA":
                bg = Image.new("RGB", im.size, (32, 36, 42))
                bg.paste(im, mask=im.split()[3])
                im = bg
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG", compress_level=4)
            png_bytes = buf.getvalue()
    except Exception:
        _IMG_SAVE_CACHE[cache_key] = None
        return None

    digest = hashlib.sha256(png_bytes).hexdigest()[:16]
    images_dir.mkdir(parents=True, exist_ok=True)
    rel = f"images/{digest}.png"
    dst = images_dir.parent / rel
    if not dst.is_file():
        tmp = dst.with_name(f".{digest}.{os.getpid()}.tmp")
        tmp.write_bytes(png_bytes)
        os.replace(tmp, dst)
    if not dst.is_file():
        return None
    _IMG_SAVE_CACHE[cache_key] = rel
    return rel


class VirtualRepoTracker:
    """Tracks per-file before/after contents across turns in a Codex thread, with read-only repo fallback."""

    def __init__(self, repo_root: Path):
        self.repo_root = repo_root
        self.files: Dict[str, str] = {}
        self.workdir_hints: List[str] = []

    def _norm_key(self, raw_path: str) -> str:
        p = raw_path.strip().strip("'\"")
        if p.startswith(str(self.repo_root) + "/"):
            p = p[len(str(self.repo_root)) + 1 :]
        p = p.lstrip("./")
        return p

    def note_cd(self, cmd: str) -> None:
        txt = unwrap_shell_command(cmd or "")
        for m in re.finditer(r"\bcd\s+([^\s;&|'\"`]+)", txt):
            d = m.group(1).strip()
            if d and d not in self.workdir_hints and not d.startswith("-"):
                self.workdir_hints.insert(0, d)
                self.workdir_hints = self.workdir_hints[:10]
        # Also pick up Scripts/ or assets_src/<cat>/<name> directory hints from file paths in commands
        for m in re.finditer(r"(assets_src/[a-z0-9_]+/[a-z0-9_]+(?:/Scripts)?)", txt):
            d = m.group(1)
            if d not in self.workdir_hints:
                self.workdir_hints.append(d)
                self.workdir_hints = self.workdir_hints[:14]

    def resolve_repo_file(self, path_or_mod: str, extra_dirs: Optional[List[Path]] = None) -> Optional[Tuple[str, str]]:
        """Read-only lookup of a file or local python module in tracked state or repo."""
        key = self._norm_key(path_or_mod)
        if key in self.files:
            return key, self.files[key]
        # Suffix / module-stem match in tracked files
        mod_leaf = key.split(".")[-1]
        for k, v in self.files.items():
            if k == key or k.endswith("/" + key) or Path(k).stem == key or Path(k).stem == mod_leaf:
                return k, v
        # Direct path & workdir hints in repo
        mod_rel = key.replace(".", "/")
        candidates = [self.repo_root / key, self.repo_root / f"{mod_rel}.py"]
        for d in (extra_dirs or []):
            candidates.append(d / key)
            candidates.append(d / f"{mod_leaf}.py")
            candidates.append(d / "Scripts" / f"{mod_leaf}.py")
        for hint in self.workdir_hints:
            hpath = Path(hint) if hint.startswith("/") else (self.repo_root / hint)
            candidates.append(hpath / key)
            if not key.endswith(".py"):
                candidates.append(hpath / f"{key}.py")
                candidates.append(hpath / f"{mod_leaf}.py")
                candidates.append(hpath / "Scripts" / f"{mod_leaf}.py")
        if not key.endswith(".py"):
            candidates.append(self.repo_root / f"{key}.py")
            candidates.append(self.repo_root / "tools/asset_compiler" / f"{mod_leaf}.py")
            candidates.append(DS_ROOT / "pilot_assets" / f"{mod_leaf}.py")
        for c in candidates:
            try:
                if c.is_file() and c.stat().st_size <= 250_000:
                    rel = str(c.relative_to(self.repo_root)) if str(c).startswith(str(self.repo_root)) else c.name
                    return rel, c.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
        return None

    def record_write(self, raw_path: str, new_content: str) -> Tuple[str, Optional[str]]:
        """Update virtual file state and return (norm_path, previous_content_or_None)."""
        key = self._norm_key(raw_path)
        prev = self.files.get(key)
        if prev is None:
            # Check suffix match
            for k, v in self.files.items():
                if k.endswith("/" + key) or key.endswith("/" + k):
                    prev = v
                    key = k
                    break
        self.files[key] = new_content
        return key, prev
