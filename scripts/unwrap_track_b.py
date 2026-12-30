#!/usr/bin/env python3
"""Mechanically strip Codex internal JS-REPL wrappers (`await eval(load(...))`)
from Track B trajectories and emit clean, tool-neutral Python / Bash / Patch blocks.

Guarantees ZERO `eval(load(` occurrences remain in the output JSONL.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from scrubber import scrub_text

# Match ```tool:exec\n...\n``` blocks emitted by dump_codex_trajectories.py
TOOL_BLOCK_RE = re.compile(r"```tool:([a-zA-Z0-9_.-]+)\n([\s\S]*?)```")

# Match Codex JS-REPL file write helpers: await eval(load('write'|'put'))('path.py', `...`)
WRITE_HELPER_RE = re.compile(
    r"await\s+eval\(\s*load\(\s*['\"](?:write|put)['\"]\s*\)\s*\)\(\s*['\"]([^'\"]+)['\"]\s*,\s*`([\s\S]*?)`\s*\)",
    re.M,
)

# Match Codex JS-REPL shell run helpers: await eval(load('run'|'sh'|'cmd'|...))(`...`)
RUN_HELPER_RE = re.compile(
    r"await\s+eval\(\s*load\(\s*['\"][A-Za-z0-9_]+['\"]\s*\)\s*\)\(\s*`([\s\S]*?)`\s*\)",
    re.M,
)

# Match inline Python heredocs inside shell commands: python3 ... <<'PY'\n...\nPY
PY_HEREDOC_RE = re.compile(
    r"(?:/usr/bin/)?python3[^\n]*<<\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*\n([\s\S]*?)\n\1\b",
    re.M,
)

# Match residual single-line eval(load(...)) / store(...) / load(...) JS harness noise
JS_NOISE_LINE_RE = re.compile(
    r"^\s*(?:await\s+)?(?:eval\(\s*load\(|store\(|const\s+\w+\s*=\s*load\(|let\s+\w+\s*=\s*load\().*$",
    re.M,
)


def _unescape_js_template(s: str) -> str:
    return s.replace("\\`", "`").replace("\\${", "${").replace("\\\\", "\\")


def _clean_single_tool_block(tool_name: str, body: str) -> str:
    if "eval(load(" not in body and "store(" not in body:
        # Already clean patch / python / bash
        lang = "diff" if ("*** Begin Patch" in body or tool_name == "apply_patch") else ("python" if "import " in body and "def " in body else "bash")
        return f"```{lang}\n{body.strip()}\n```"

    extracted_sections: list[str] = []

    # 1. Extract explicit file writes as clean Python/JSON/Markdown code blocks
    for m in WRITE_HELPER_RE.finditer(body):
        fname = scrub_text(m.group(1)).strip()
        content = _unescape_js_template(m.group(2)).strip()
        if len(content) < 40:
            continue
        ext = Path(fname).suffix.lower()
        lang = "python" if ext == ".py" else ("json" if ext in (".json", ".bbmodel") else "text")
        extracted_sections.append(f"更新脚本 `{fname}`：\n```{lang}\n{content}\n```")

    # 2. Extract inline Python heredocs or meaningful audit/compile commands from shell wrappers
    rem = WRITE_HELPER_RE.sub("", body)
    for m in RUN_HELPER_RE.finditer(rem):
        cmd_raw = _unescape_js_template(m.group(1)).strip()
        # First pull out any embedded python heredocs as pure Python
        py_blocks = []
        for pm in PY_HEREDOC_RE.finditer(cmd_raw):
            pcode = pm.group(2).strip()
            if len(pcode) >= 60:
                py_blocks.append(f"```python\n{pcode}\n```")
        if py_blocks:
            extracted_sections.extend(py_blocks)
        else:
            # Keep compact meaningful commands (audit/compile/blender/python script runs), drop pure cat/ls/head noise
            meaningful_lines = []
            for ln in cmd_raw.splitlines():
                ls = ln.strip()
                if not ls or ls.startswith(("ls ", "head ", "tail ", "cat ", "sed ", "rg ", "pwd")):
                    continue
                if any(k in ls for k in ("python3", "audit_ecology_asset", "compile_bbmodel", "verify_compiler", "rayflock_render", "blender", ".bbmodel")):
                    meaningful_lines.append(ls)
            if meaningful_lines:
                extracted_sections.append("```bash\n" + "\n".join(meaningful_lines[:15]) + "\n```")

    if extracted_sections:
        return "\n\n".join(extracted_sections)

    # 3. Fallback: strip JS wrapper lines and check if real Python/patch lines remain
    stripped = JS_NOISE_LINE_RE.sub("", body).strip()
    stripped = re.sub(r"(?:await\s+)?eval\(\s*load\([^)]*\)\s*\)", "", stripped).strip()
    if len(stripped) >= 120 and "eval(load(" not in stripped and any(k in stripped for k in ("def ", "import ", "bbmodel", "albedo", "audit_", "compile_")):
        return f"```python\n{stripped}\n```"
    return ""


def clean_assistant_content(content: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        return _clean_single_tool_block(m.group(1), m.group(2))

    out = TOOL_BLOCK_RE.sub(_repl, content)
    # Remove any stray remaining eval(load(...)) lines/expressions anywhere
    out = "\n".join(ln for ln in out.splitlines() if "eval(load(" not in ln)
    # Clean empty heading if all tool blocks in "### 关键建模与修补动作" were pure read-only shell noise
    out = re.sub(r"### 关键建模与修补动作\s*(?=### 实施总结与自审结果|$)", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return scrub_text(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Strip Codex eval(load(...)) JS wrappers from Track B.")
    ap.add_argument("--in-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.in_jsonl.open("r", encoding="utf-8") if line.strip()]
    cleaned: list[dict] = []
    dropped = 0
    for r in rows:
        # Also scrub any Codex JS-REPL eval(load(...)) lines from user context messages
        for m in r["messages"][:-1]:
            c = m.get("content")
            if isinstance(c, str):
                m["content"] = scrub_text("\n".join(ln for ln in c.splitlines() if "eval(load(" not in ln))
            elif isinstance(c, list):
                for blk in c:
                    if isinstance(blk, dict) and blk.get("type") == "text":
                        blk["text"] = scrub_text("\n".join(ln for ln in str(blk.get("text") or "").splitlines() if "eval(load(" not in ln))
        asst = clean_assistant_content(r["messages"][-1]["content"])
        if len(asst) < 220:
            dropped += 1
            continue
        r["messages"][-1]["content"] = asst
        assert "eval(load(" not in json.dumps(r, ensure_ascii=False), f"Residual eval(load( in {r['id']}"
        cleaned.append(r)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for r in cleaned:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[Track B Unwrap] in={len(rows)} cleaned={len(cleaned)} dropped_thin={dropped} residual_eval_load=0 -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
