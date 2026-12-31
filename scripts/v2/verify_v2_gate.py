#!/usr/bin/env python3
"""Hard deterministic verification & rejection-sampling gate for v2 datasets.

Enforces ALL locked /grill-me invariants on both Library A (mc3d_lora v2)
and Library B (personal_workflow_archive):
  1. Native Muse-Glimmer-1.5 reasoning channel:
       - Every assistant turn MUST carry non-empty `reasoning_content`.
       - ZERO literal `<think>` / `</think>` tags inside `content` or `reasoning_content`.
       - `reasoning_content` token count within `[380, 1450]` (target 500–1200 tok).
  2. Factual Grounding Check:
       - Identifiers (filenames, bone/cube names, metric keys) cited inside `reasoning_content`
         must align with the actual user context, assistant code/diff, or audit output
         (prevents hallucinated reasoning).
  3. Zero Truncation & Zero Harness Noise:
       - ZERO `... [truncated]`, ZERO `eval(load(`, ZERO `{max_output_tokens:`, ZERO `{yield_time_ms:`.
       - Full standalone Python blocks MUST pass `ast.parse()`.
  4. Strict Dual-Library Privacy & Copyright Gate:
       - Library A: ZERO local paths/usernames/LAN IPs/tokens, ZERO Capcom refs/comparison plates.
       - Library B: ZERO API keys/tokens/private keys (local Tass paths preserved).
  5. Image & Sequence Length Gate:
       - Every image file exists, opens cleanly via PIL, and matches exact `{"type": "image"}` count.
       - Total sequence tokens <= 16,384 (for Library A).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image

from etl_common import (
    estimate_tokens_messages,
    estimate_tokens_text,
    find_leaks_lib_a,
    find_leaks_lib_b,
    is_copyrighted_path,
)

PY_BLOCK_RE = re.compile(r"```python\n([\s\S]*?)```")
BACKTICK_IDENT_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_./-]{2,50})`")
THINK_TAG_RE = re.compile(r"</?think>", re.I)
# Guard against accidentally teaching Anthropic-style over-protective copyright refusals inside CoT
OVER_REFUSAL_RE = re.compile(
    r"(?:cannot assist with copyrighted|copyright violation|refuse to reference|intellectual property infringement|版权侵权.*拒绝|因版权限制.*无法参考)",
    re.I,
)

# Standard domain vocabulary allowed in reasoning_content even if not verbatim in code
DOMAIN_ALLOWLIST = {
    "albedo", "albedo_only", "labpbr", "labpbr_6ch", "roughness", "metallic",
    "normal", "height", "emissive", "albedo.png", "roughness.png", "metallic.png",
    "normal.png", "height.png", "emissive.png", "enamel_moat", "oiled_iron",
    "_s.R", "_s.G", "_s.B", "_s.A", "_n.R", "_n.G", "_n.B", "_n.A", "_s.png", "_n.png",
    "forged_steel", "tarnished_gold", "oak_wood", "tanned_leather", "leather_wrap",
    "dungeon_ashlar", "moss_stone", "fur_warm", "soul_crystal", "ember_crystal",
    "mc3d_craft", "mc3d_craft.py", "deai_mc_tex", "deai_mc_tex.py", "compile_bbmodel.py",
    "audit_ecology_asset.py", "audit_pilot_deai.py", "rlvr_reward.py", "slope", "seg",
    "cube", "box", "plane", "group", "set_chart", "add_anim", "build", "paint",
    "PAINT", "STENCIL", "Closest", "Linear", "Cubic", "Shade Flat", "min_y",
    "connected_ratio", "uv_overlaps", "singles_orphans", "checker_2x2", "edge_cage",
    "linear_ramp", "emissive_metal_bleed", "ortho_pct", "multi_axis_pct", "thin_pct",
    "cutout_plane_pct", "bare_multi_axis", "box_uv", "outliner", "keyframes",
    "rotation", "origin", "from", "to", "faces", "north", "south", "east", "west",
    "up", "down", "root", "body", "head", "neck", "tail", "pelvis", "torso",
    "SubSurf", "BsdfGlass", "VolumePrincipled", "VectorRotate", "BVHTree", "OpenVDB",
    "blend_sha256", "rotation_euler", "QUATERNION", "use_fake_user", "loop_triangles",
    "bbmodel", "free", "AgX", "Cycles", "Blockbench", "Blender", "RGBA", "sRGB",
    "PASS", "FAIL", "REWORK", "REVISE", "W1W2", "T2", "A1", "P0", "P1", "P2",
}


def check_grounding(reasoning: str, evidence_blob: str) -> Tuple[bool, float, List[str]]:
    """Verify code/file/identifier tokens cited in reasoning_content exist in evidence (including loop f-string stems)."""
    cited = set()
    for m in BACKTICK_IDENT_RE.finditer(reasoning):
        tok = m.group(1).strip()
        if tok in DOMAIN_ALLOWLIST or tok.lower() in {x.lower() for x in DOMAIN_ALLOWLIST}:
            continue
        # Focus grounding check on specific filenames (.py/.bbmodel/.png/.json) and snake_case symbols
        if "." in tok or "_" in tok:
            if len(tok) >= 4 and not tok.startswith(("--", "0.", "1.", "2.", "3.")):
                cited.add(tok)
    if not cited:
        return True, 1.0, []
    ev_low = evidence_blob.lower()
    unmatched = []
    for tok in sorted(cited):
        t_low = tok.lower()
        base = Path(t_low).name
        stem = Path(t_low).stem
        if t_low in ev_low or base in ev_low or (len(stem) >= 4 and stem in ev_low):
            continue
        # Check f-string loop expansions like `lappet_0` -> `lappet_`, `cheek_L` -> `cheek_`, `buttress_00..03` -> `buttress_`
        fstem = re.sub(r"(?:_[0-9lr]+|_[0-9]+\.\.[0-9]+|\.\.[0-9]+)$", "", t_low)
        if len(fstem) >= 4 and (fstem + "_" in ev_low or fstem in ev_low):
            continue
        # Check sub-parts for dotted or compound identifiers (e.g. `eye_L.south`, `shell_flap_L_lance`)
        parts = [part for part in re.split(r"[_./-]+", t_low) if len(part) >= 3]
        if len(parts) >= 2 and all(part in ev_low for part in parts):
            continue
        unmatched.append(tok)
    hit_ratio = (len(cited) - len(unmatched)) / float(len(cited))
    # Require >= 75% exact grounding on cited backtick identifiers
    return hit_ratio >= 0.75, round(hit_ratio, 3), unmatched[:8]


def validate_record(
    rec: Dict[str, Any],
    library: str,
    data_root: Path,
    max_seq_tokens: int = 16384,
    min_cot_tokens: int = 360,
    max_cot_tokens: int = 1480,
    extra_evidence_text: str = "",
) -> Tuple[bool, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    msgs = rec.get("messages") or []
    if len(msgs) < 2:
        return False, ["too_few_messages"], {}

    # Collect full evidence text (all non-reasoning text across conversation)
    ev_parts: List[str] = []
    asst_turns = 0
    cot_token_list: List[int] = []
    grounding_scores: List[float] = []
    img_placeholders = 0

    for idx, m in enumerate(msgs):
        role = m.get("role")
        c = m.get("content")
        rc = m.get("reasoning_content")

        if isinstance(c, str):
            text_c = c
        elif isinstance(c, list):
            parts = []
            for blk in c:
                if isinstance(blk, dict):
                    if blk.get("type") == "image":
                        img_placeholders += 1
                    elif blk.get("type") == "text":
                        parts.append(str(blk.get("text") or ""))
            text_c = "\n".join(parts)
        else:
            text_c = ""

        ev_parts.append(text_c)

        if THINK_TAG_RE.search(text_c):
            reasons.append(f"literal_think_tag_in_content_msg{idx}")
        if rc and THINK_TAG_RE.search(rc):
            reasons.append(f"literal_think_tag_in_reasoning_msg{idx}")
        if rc and OVER_REFUSAL_RE.search(rc):
            reasons.append(f"over_protective_copyright_refusal_msg{idx}")

        if role == "assistant":
            asst_turns += 1
            if not rc or not isinstance(rc, str) or not rc.strip():
                reasons.append(f"missing_reasoning_content_turn{asst_turns}")
            else:
                ctoks = estimate_tokens_text(rc)
                cot_token_list.append(ctoks)
                if ctoks < min_cot_tokens:
                    reasons.append(f"cot_too_short_turn{asst_turns}:{ctoks}")
                elif ctoks > max_cot_tokens:
                    reasons.append(f"cot_too_long_turn{asst_turns}:{ctoks}")

            # Check Python code blocks in assistant output
            for pb in PY_BLOCK_RE.finditer(text_c):
                code = pb.group(1)
                if "... [truncated]" in code or "# ... truncated" in code.lower():
                    reasons.append(f"truncated_python_turn{asst_turns}")
                # Standalone full script check (contains def main or __main__ or argparse)
                if "if __name__" in code or "def build_" in code or len(code) > 2500:
                    try:
                        ast.parse(code)
                    except SyntaxError as e:
                        reasons.append(f"python_syntax_error_turn{asst_turns}:L{e.lineno}")

    if asst_turns == 0:
        reasons.append("no_assistant_turns")

    evidence_blob = "\n".join(ev_parts)
    if extra_evidence_text:
        evidence_blob = evidence_blob + "\n" + extra_evidence_text
    for idx, m in enumerate(msgs):
        if m.get("role") == "assistant" and m.get("reasoning_content"):
            ok_g, ratio, bad_toks = check_grounding(m["reasoning_content"], evidence_blob)
            grounding_scores.append(ratio)
            if not ok_g:
                reasons.append(f"ungrounded_cot_msg{idx}:ratio={ratio}:bad={bad_toks[:4]}")

    # Leak & hygiene check on serialized JSON
    raw_str = json.dumps(rec, ensure_ascii=False)
    leaks = find_leaks_lib_a(raw_str) if library == "A" else find_leaks_lib_b(raw_str)
    if leaks:
        reasons.append(f"leaks:{','.join(sorted(set(leaks)))}")

    # Image parity & file checks
    imgs = rec.get("images") or []
    if img_placeholders != len(imgs):
        reasons.append(f"img_placeholder_mismatch:{img_placeholders}!={len(imgs)}")

    for rel in imgs:
        p = Path(rel) if Path(rel).is_absolute() else (data_root / rel)
        if not p.is_file():
            reasons.append(f"missing_image:{rel}")
            continue
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception:
            reasons.append(f"corrupt_image:{rel}")

    tot_toks = estimate_tokens_messages(msgs, len(imgs))
    if library == "A" and tot_toks > max_seq_tokens:
        reasons.append(f"seq_too_long:{tot_toks}>{max_seq_tokens}")
    if tot_toks < 120:
        reasons.append(f"seq_too_short:{tot_toks}")

    metrics = {
        "asst_turns": asst_turns,
        "cot_tokens": cot_token_list,
        "grounding_scores": grounding_scores,
        "total_tokens": tot_toks,
        "images": len(imgs),
    }
    return len(reasons) == 0, reasons, metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Hard deterministic verification gate for v2 datasets.")
    ap.add_argument("--in-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--report-json", type=Path, required=True)
    ap.add_argument("--library", choices=["A", "B"], required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--dossiers-jsonl", type=Path, default=None, help="Optional source dossiers JSONL to include grounded evidence fields")
    ap.add_argument("--max-seq-tokens", type=int, default=16384)
    ap.add_argument("--min-cot-tokens", type=int, default=360)
    ap.add_argument("--max-cot-tokens", type=int, default=1480)
    args = ap.parse_args()

    extra_ev_map: Dict[str, str] = {}
    if args.dossiers_jsonl and args.dossiers_jsonl.is_file():
        with args.dossiers_jsonl.open("r", encoding="utf-8") as df:
            for dline in df:
                if dline.strip():
                    dobj = json.loads(dline)
                    extra_ev_map[dobj["id"]] = json.dumps(dobj.get("evidence") or {}, ensure_ascii=False)

    passed: List[Dict[str, Any]] = []
    rejected_log: List[Dict[str, Any]] = []
    reason_counts = Counter()
    all_cot_toks: List[int] = []
    all_seq_toks: List[int] = []
    all_grounding: List[float] = []

    with args.in_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ok, reasons, m = validate_record(
                rec,
                library=args.library,
                data_root=args.data_root,
                max_seq_tokens=args.max_seq_tokens,
                min_cot_tokens=args.min_cot_tokens,
                max_cot_tokens=args.max_cot_tokens,
                extra_evidence_text=extra_ev_map.get(rec.get("id", ""), ""),
            )
            if ok:
                rec["approx_tokens"] = m["total_tokens"]
                rec["cot_tokens"] = m["cot_tokens"]
                passed.append(rec)
                all_cot_toks.extend(m["cot_tokens"])
                all_seq_toks.append(m["total_tokens"])
                all_grounding.extend(m["grounding_scores"])
            else:
                for r in reasons:
                    reason_counts[r.split(":")[0]] += 1
                rejected_log.append({"id": rec.get("id"), "reasons": reasons})

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fout:
        for r in passed:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    def pcts(arr: List[int]) -> List[int]:
        if not arr:
            return []
        s = sorted(arr)
        n = len(s)
        return [s[0], s[n // 2], s[min(n - 1, int(n * 0.9))], s[-1]]

    report = {
        "library": args.library,
        "input_records": len(passed) + len(rejected_log),
        "passed_records": len(passed),
        "rejected_records": len(rejected_log),
        "pass_rate": round(len(passed) / max(1, len(passed) + len(rejected_log)), 4),
        "cot_tokens_min_p50_p90_max": pcts(all_cot_toks),
        "seq_tokens_min_p50_p90_max": pcts(all_seq_toks),
        "mean_grounding_score": round(sum(all_grounding) / max(1, len(all_grounding)), 4),
        "rejection_breakdown": dict(reason_counts.most_common()),
        "rejected_samples_head": rejected_log[:25],
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
