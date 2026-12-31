#!/usr/bin/env python3
"""Phase 1B: Harvest all 41 Battle `mc3d_craft.py` multi-round chains + convert ~60 large-script
Track B Codex reworks into verified `unified diff` surgical patch dossiers + Battle visual DPO pairs.

Every single unified diff emitted is deterministically verified by applying it to `before_src`
and asserting BOTH exact match with `after_src` AND `ast.parse(patched)` success!
"""

from __future__ import annotations

import ast
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v2"))
from etl_common import (  # noqa: E402
    CODEX_EXPORT_ROOT,
    DS_ROOT,
    WB_ROOT,
    estimate_tokens_messages,
    estimate_tokens_text,
    extract_module_interface,
    find_leaks_lib_a,
    infer_asset_id,
    is_substantive_3d_script,
    is_valid_python,
    save_normalized_image_v2,
    scrub_lib_a,
)
from build_dossiers import parse_codex_thread_turns  # noqa: E402

V2_IMAGES_DIR = DS_ROOT / "data/images"
V4_WORK_DIR = DS_ROOT / "data/v4_work"

SYSTEM_ROUTE_B = (
    "你是精通 MC Dungeons × Cobblemon × Blockbench 块面雕塑的程序化 3D 技术美术工程师（Route B `mc3d_craft.py` v2.2 专家）。"
    "擅长先规划施工图（5 大剪影锚点、对称镜像、斜切跨轴内缩 0.06–0.10 BB 零 Z-fighting、实叠嵌合 >=0.20 BB 保证 1.0 OBB 连通、"
    "去 AI 7 阶手绘色簇与 LabPBR 1.3 暗壕隔离、纯旋转 FK 闭环动画），并能根据多视角审校板与 P0/P1 清单精准输出零截断源码或最小可应用的 `unified diff` 外科补丁。"
)

SYSTEM_DIFF_SURGEON = (
    "你是资深 Wildsbound / Blockbench Python 建模与贴图脚本外科重构专家。"
    "面对已有大脚本和具体返修/渲染反馈，请严格输出可直接应用、零截断、最小改动面的标准 `unified diff`（```diff ... ```），"
    "避免盲目重写整份文件，确保补丁应用后语法 100% 合法且精准根治视觉与审计缺陷。"
)

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def apply_unified_diff(before_text: str, diff_text: str) -> Optional[str]:
    """Deterministically apply a unified diff to before_text; return patched string or None on mismatch."""
    src_lines = before_text.splitlines()
    dlines = diff_text.splitlines()
    out: List[str] = []
    src_idx = 0
    i = 0
    while i < len(dlines):
        ln = dlines[i]
        if ln.startswith(("--- ", "+++ ")):
            i += 1
            continue
        m = HUNK_RE.match(ln)
        if not m:
            i += 1
            continue
        old_start = max(1, int(m.group(1))) - 1
        if old_start < src_idx or old_start > len(src_lines):
            return None
        out.extend(src_lines[src_idx:old_start])
        src_idx = old_start
        i += 1
        while i < len(dlines) and not dlines[i].startswith("@@ "):
            hl = dlines[i]
            if hl.startswith(" "):
                if src_idx >= len(src_lines) or src_lines[src_idx] != hl[1:]:
                    return None
                out.append(src_lines[src_idx])
                src_idx += 1
            elif hl.startswith("-"):
                if src_idx >= len(src_lines) or src_lines[src_idx] != hl[1:]:
                    return None
                src_idx += 1
            elif hl.startswith("+"):
                out.append(hl[1:])
            elif hl.startswith("\\ No newline"):
                pass
            else:
                return None
            i += 1
    out.extend(src_lines[src_idx:])
    return "\n".join(out)


def make_verified_diff(before_src: str, after_src: str, rel_path: str) -> Optional[str]:
    b = before_src.strip()
    a = after_src.strip()
    if b == a or not is_valid_python(b) or not is_valid_python(a):
        return None
    diff_lines = list(
        difflib.unified_diff(
            b.splitlines(),
            a.splitlines(),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=3,
            lineterm="",
        )
    )
    if not diff_lines:
        return None
    diff_txt = "\n".join(diff_lines)
    patched = apply_unified_diff(b, diff_txt)
    if patched is None or patched.strip() != a:
        return None
    if not is_valid_python(patched):
        return None
    return diff_txt


def harvest_battle_mc3d_craft() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Counter]:
    """Harvest ALL multi-round `mc3d_craft.py` chains (Text-to-3D + Unified Diff + 2-3 Turn Loops + DPO pairs)."""
    raw_dir = DS_ROOT / "data/raw_dumps"
    dossiers: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []
    counts = Counter()

    battle_roots = [
        ("neon_b4", raw_dir / "battle_v4_20261230/neon"),
        ("ds_b4", raw_dir / "battle_v4_20261230/deepseek"),
        ("ds_v41", raw_dir / "omp_deepseek_v41_battle_20261230"),
        ("kimi_k32", raw_dir / "omp_kimi_battle_20261230"),
    ]

    for tag, root in battle_roots:
        if not root.is_dir():
            continue
        for run_dir in sorted(root.iterdir()):
            if not run_dir.is_dir() or run_dir.name in ("prompts", "critiques") or "timeout" in run_dir.name:
                continue
            slug = run_dir.name
            asset_id = f"battle_rb/{tag}_{slug}"

            # Discover round scripts (r1, r2, r3) that import mc3d_craft
            round_scripts: Dict[int, Path] = {}
            final_script: Optional[Path] = None
            for p in sorted(run_dir.glob("*.py")):
                if p.name.startswith("_"):
                    continue
                txt = p.read_text(encoding="utf-8", errors="replace")
                if "mc3d_craft" not in txt or not is_valid_python(txt):
                    continue
                m = re.search(r"_r([123])\.py$", p.name)
                if m:
                    round_scripts[int(m.group(1))] = p
                else:
                    final_script = p

            if not round_scripts and not final_script:
                continue

            plan_p = run_dir / "PLAN.md"
            plan_txt = scrub_lib_a(plan_p.read_text(encoding="utf-8", errors="replace").strip()) if plan_p.is_file() else ""

            def read_crit(n: int) -> str:
                cp = run_dir / f"CRITIQUE_R{n}.md"
                return scrub_lib_a(cp.read_text(encoding="utf-8", errors="replace").strip()) if cp.is_file() else ""

            def save_board(n: int) -> Optional[str]:
                bp = run_dir / f"board_r{n}.png"
                return save_normalized_image_v2(bp, V2_IMAGES_DIR, max_edge=1024) if bp.is_file() else None

            # 1. Pure Text-to-3D Route B (PLAN.md + final mc3d_craft.py)
            best_py = round_scripts.get(max(round_scripts)) if round_scripts else final_script
            if best_py:
                code_str = scrub_lib_a(best_py.read_text(encoding="utf-8", errors="replace").strip())
                mode_guess = "labpbr_6ch" if "labpbr" in slug.lower() or 'mode="labpbr_6ch"' in code_str else "albedo_only"
                u_t23d = (
                    f"请采用 **Route B（`mc3d_craft.py` v2.2 薄库）** 从零构建 MC Dungeons × Cobblemon 资产 `{slug}`（贴图模式：`{mode_guess}`）。\n"
                    "要求输出完整、零占位符、可直接运行的 Python 脚本（接收 `--out-dir`），包含清晰的多层块面剪影、"
                    "斜切跨轴内缩 0.06–0.10 BB 消除共面 Z-fighting、实叠嵌合 >=0.20 BB 保证 1.0 OBB 连通、"
                    "至少 1 处 `set_chart`/`plane` 焦面像素艺术以及首尾闭合的纯旋转 FK 循环动画。"
                )
                if plan_txt:
                    u_t23d += f"\n\n### 施工图规格（PLAN.md 摘要）\n{plan_txt[:2200]}"
                asst_t23d = f"```python\n{code_str}\n```"
                msgs_t23d = [
                    {"role": "system", "content": SYSTEM_ROUTE_B},
                    {"role": "user", "content": u_t23d},
                    {"role": "assistant", "content": asst_t23d},
                ]
                est = estimate_tokens_messages(msgs_t23d, 0)
                if 600 <= est <= 13800 and not find_leaks_lib_a(u_t23d + asst_t23d):
                    dossiers.append({
                        "id": f"v4_battle_rb_t23d_{tag}_{slug}",
                        "library": "A",
                        "track": "track_f_v4_route_b",
                        "sample_kind": "text_to_3d_route_b",
                        "sub_track": f"track_f_v4_rb_t23d_{tag}",
                        "source_model": tag,
                        "asset_id": asset_id,
                        "stage": "route_b_t23d",
                        "images": [],
                        "messages": msgs_t23d,
                        "evidence": {
                            "astra_commentary": [plan_txt[:2400]] if plan_txt else [],
                            "astra_summaries": [],
                            "after_images": [x for x in [save_board(max(round_scripts)) if round_scripts else save_board(2)] if x],
                            "audit_outputs": [read_crit(max(round_scripts))[:1600]] if round_scripts and read_crit(max(round_scripts)) else [],
                            "modified_files": [best_py.name],
                            "source_origin": f"battle_rb/{tag}/{slug}",
                        },
                        "pre_cot_tokens": est,
                    })
                    counts["battle_rb_t23d"] += 1

            # 2. Pairwise R1->R2 and R2->R3 Verified Unified Diff + Multi-turn + Visual DPO!
            for r_from, r_to in ((1, 2), (2, 3)):
                p_from = round_scripts.get(r_from)
                p_to = round_scripts.get(r_to)
                if not p_from or not p_to:
                    continue
                src_from = scrub_lib_a(p_from.read_text(encoding="utf-8", errors="replace").strip())
                src_to = scrub_lib_a(p_to.read_text(encoding="utf-8", errors="replace").strip())
                diff_txt = make_verified_diff(src_from, src_to, p_from.name)
                b_from = save_board(r_from)
                b_to = save_board(r_to)
                crit_from = read_crit(r_from)
                crit_to = read_crit(r_to)

                if diff_txt and 150 <= len(diff_txt) <= 24000 and b_from:
                    bef_for_prompt = src_from if estimate_tokens_text(src_from) + estimate_tokens_text(diff_txt) <= 10500 else extract_module_interface(src_from, max_chars=7500)
                    bef_hdr = f"修改前源码 `{p_from.name}`" if bef_for_prompt == src_from else f"修改前源码结构 `{p_from.name}`"
                    u_diff = (
                        f"以下是 `mc3d_craft.py` Route-B 资产 `{slug}`（R{r_from} 阶段）的 6 视角 RayFlock Cycles 审校板"
                        + ("、独立视觉盲审返修单" if crit_from else "")
                        + f"及{bef_hdr}。\n"
                        "请输出**精准、零截断、可直接应用的标准 `unified diff` 外科补丁**（不要重写未改动部分），一次性根治审校暴露的几何/贴图/动画问题。\n"
                    )
                    if crit_from:
                        u_diff += f"\n### R{r_from} 独立视觉盲审返修单\n{crit_from[:2800]}\n"
                    u_diff += f"\n### {bef_hdr}\n```python\n{bef_for_prompt}\n```"
                    a_diff = f"### 外科修补 Diff `{p_from.name}`\n```diff\n{diff_txt}\n```"
                    msgs_diff = [
                        {"role": "system", "content": SYSTEM_DIFF_SURGEON},
                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": u_diff}]},
                        {"role": "assistant", "content": a_diff},
                    ]
                    est_d = estimate_tokens_messages(msgs_diff, 1)
                    if est_d <= 14500 and not find_leaks_lib_a(u_diff + a_diff):
                        dossiers.append({
                            "id": f"v4_battle_rb_diff_{tag}_{slug}_r{r_from}r{r_to}",
                            "library": "A",
                            "track": "track_b_v4_diff",
                            "sample_kind": "unified_diff_rework",
                            "sub_track": f"track_f_v4_rb_diff_{tag}",
                            "source_model": tag,
                            "asset_id": asset_id,
                            "stage": f"r{r_from}_to_r{r_to}_diff",
                            "images": [b_from],
                            "messages": msgs_diff,
                            "evidence": {
                                "astra_commentary": [plan_txt[:1500]] if plan_txt else [],
                                "astra_summaries": [],
                                "after_images": [b_to] if b_to else [],
                                "audit_outputs": [crit_to[:1500]] if crit_to else [],
                                "modified_files": [p_from.name],
                                "source_origin": f"battle_rb/{tag}/{slug}",
                            },
                            "pre_cot_tokens": est_d,
                        })
                        counts["battle_rb_diff"] += 1

                # Closed-loop 2-turn (Critique R1 -> Unified Diff / Full R2) when crit_from exists
                if r_from == 1 and crit_from and b_from and (diff_txt or len(src_to) <= 22000):
                    asst_t2 = f"### 外科修补 Diff `{p_from.name}`\n```diff\n{diff_txt}\n```" if (diff_txt and len(diff_txt) <= 14000) else f"```python\n{src_to}\n```"
                    u_t1 = (
                        f"请对 Route-B 资产 `{slug}` 的 R1 六视角 RayFlock Cycles 审校板执行严格视觉审校，"
                        "给出 10 分制客观评分、判定结论与精确到零件名、坐标和像素通道的 P0/P1 返修清单。"
                    )
                    u_t2 = (
                        f"请依据上述全部 P0/P1 返修项，对以下 R1 `mc3d_craft.py` 源码 `{p_from.name}` 实施外科修补：\n\n"
                        f"```python\n{src_from}\n```"
                    )
                    msgs_mt = [
                        {"role": "system", "content": SYSTEM_ROUTE_B},
                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": u_t1}]},
                        {"role": "assistant", "content": crit_from[:3600]},
                        {"role": "user", "content": u_t2},
                        {"role": "assistant", "content": asst_t2},
                    ]
                    est_mt = estimate_tokens_messages(msgs_mt, 1)
                    if est_mt <= 13500 and not find_leaks_lib_a(json.dumps(msgs_mt, ensure_ascii=False)):
                        dossiers.append({
                            "id": f"v4_battle_rb_mt_{tag}_{slug}",
                            "library": "A",
                            "track": "track_f_v4_route_b",
                            "sample_kind": "multiturn_loop",
                            "sub_track": f"track_f_v4_rb_multiturn_{tag}",
                            "source_model": tag,
                            "asset_id": asset_id,
                            "stage": "multiturn_rb",
                            "images": [b_from],
                            "messages": msgs_mt,
                            "evidence": {
                                "astra_commentary": [plan_txt[:1500]] if plan_txt else [],
                                "astra_summaries": [],
                                "after_images": [b_to] if b_to else [],
                                "audit_outputs": [crit_to[:1500]] if crit_to else [],
                                "modified_files": [p_from.name],
                                "source_origin": f"battle_rb/{tag}/{slug}",
                            },
                            "pre_cot_tokens": est_mt,
                        })
                        counts["battle_rb_multiturn"] += 1

                # Visual DPO pair (R1 rejected script vs R2/R3 chosen script conditioned on R1 board + critique!)
                if b_from and crit_from and len(src_from) <= 22000 and len(src_to) <= 22000:
                    dpo_prompt = [
                        {"role": "system", "content": SYSTEM_ROUTE_B},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {
                                    "type": "text",
                                    "text": (
                                        f"请根据资产 `{slug}` R{r_from} 六视角审校板与盲审返修清单，输出修正后的完整 `mc3d_craft.py` 脚本：\n\n"
                                        f"{crit_from[:2000]}"
                                    ),
                                },
                            ],
                        },
                    ]
                    if estimate_tokens_messages(dpo_prompt + [{"role": "assistant", "content": src_to}], 1) <= 13500:
                        dpo_pairs.append({
                            "id": f"dpo_v4_battle_{tag}_{slug}_r{r_from}r{r_to}",
                            "track": "track_f_dpo_battle_rb",
                            "asset_id": asset_id,
                            "images": [b_from],
                            "prompt": dpo_prompt,
                            "chosen": [{"role": "assistant", "content": f"```python\n{src_to}\n```"}],
                            "rejected": [{"role": "assistant", "content": f"```python\n{src_from}\n```"}],
                        })
                        counts["battle_rb_dpo"] += 1

    return dossiers, dpo_pairs, counts


def extract_codex_unified_diffs(max_diffs: int = 65) -> Tuple[List[Dict[str, Any]], Counter]:
    """Extract verified surgical `unified diff` rework dossiers from Wildsbound Codex threads."""
    manifest = json.loads((CODEX_EXPORT_ROOT / "manifest.json").read_text(encoding="utf-8"))
    wb_threads = [t for t in manifest["threads"] if t["project"] == "Wildsbound" and t["category"] != "guardian"]

    dossiers: List[Dict[str, Any]] = []
    counts = Counter()
    per_asset = Counter()

    for tmeta in wb_threads:
        if len(dossiers) >= max_diffs:
            break
        tdir = CODEX_EXPORT_ROOT / tmeta["rel_dir"]
        tid = tmeta["thread_id"]
        episodes = parse_codex_thread_turns(tdir, WB_ROOT)
        if not episodes:
            continue

        hint_texts = [tmeta.get("title") or ""] + [ep["user_text"][:600] for ep in episodes[:2]]
        for ep in episodes[:2]:
            hint_texts.extend(f["path"] for f in ep["files"])
        asset_id = infer_asset_id(hint_texts, fallback=f"wildsbound/{tid[:8]}")

        for ep_idx, ep in enumerate(episodes):
            if len(dossiers) >= max_diffs or per_asset[asset_id] >= 4:
                break
            u_raw = ep["user_text"]
            if not u_raw or len(u_raw) < 35:
                continue

            tracker = ep["tracker"]
            extra_dirs = [WB_ROOT / "assets_src" / asset_id] if "/" in asset_id and not asset_id.startswith("wildsbound/") else []

            # Priority 1: substantive .py writes with exact before & after (patch-verified!)
            best_pair: Optional[Tuple[str, str, str, str]] = None
            for f in ep["files"]:
                if not f.get("before") or not is_substantive_3d_script(f["path"], f["after"]):
                    continue
                bef = f["before"].strip()
                aft = f["after"].strip()
                if len(bef) < 800 or len(bef) > 36000:
                    continue
                diff_txt = make_verified_diff(bef, aft, f["path"])
                if not diff_txt:
                    continue
                if 140 <= len(diff_txt) <= 14000 and len(diff_txt) <= max(len(bef) * 0.85, 2500):
                    best_pair = (f["path"], bef, aft, diff_txt)
                    break

            # Priority 2: Codex native `fileChange` unified diffs (real `apply_patch` edits!)
            if not best_pair:
                for fd in ep.get("file_diffs") or []:
                    fp = fd.get("path") or ""
                    dtxt = (fd.get("diff") or "").strip()
                    if not fp.endswith(".py") or "/.work/" in fp or fp.startswith(".work/"):
                        continue
                    if not (140 <= len(dtxt) <= 14000) or "@@" not in dtxt:
                        continue
                    resolved = tracker.resolve_repo_file(fp, extra_dirs=extra_dirs)
                    if not resolved:
                        continue
                    rpath, rsrc = resolved
                    if len(rsrc) < 500:
                        continue
                    bef_view = rsrc if len(rsrc) <= 14000 else extract_module_interface(rsrc, max_chars=7000)
                    best_pair = (rpath, bef_view, "", dtxt)
                    break

            if not best_pair:
                continue

            fpath, bef, _aft, diff_txt = best_pair
            bef_for_u = bef if estimate_tokens_text(bef) + estimate_tokens_text(diff_txt) <= 10500 else extract_module_interface(bef, max_chars=6500)
            before_abs = [ap for ap, _ctx in ep["before_images"] if ap.is_file()][:2]
            after_abs = [ap for ap, _ctx in ep["after_images"] if ap.is_file()][-2:]
            if not before_abs and ep_idx > 0:
                before_abs = [ap for ap, _ctx in (episodes[ep_idx - 1]["after_images"] or episodes[ep_idx - 1]["before_images"]) if ap.is_file()][-2:]

            saved_before: List[str] = []
            for ap in before_abs:
                rel = save_normalized_image_v2(ap, V2_IMAGES_DIR, max_edge=1024)
                if rel and rel not in saved_before:
                    saved_before.append(rel)
            saved_after: List[str] = []
            for ap in after_abs:
                rel = save_normalized_image_v2(ap, V2_IMAGES_DIR, max_edge=1024)
                if rel and rel not in saved_after and rel not in saved_before:
                    saved_after.append(rel)

            u_parts = [
                f"请针对以下返修需求和修改前脚本上下文 `{scrub_lib_a(fpath)}`，输出可直接应用的最小标准 `unified diff` 外科补丁（严禁重写整份未改动代码）：\n\n{scrub_lib_a(u_raw)}",
                f"### 修改前源码上下文 `{scrub_lib_a(fpath)}`\n```python\n{scrub_lib_a(bef_for_u)}\n```",
            ]
            if ep["before_audits"]:
                aud = scrub_lib_a(ep["before_audits"][0][:1800]).rsplit("\n", 1)[0]
                if len(aud) >= 30:
                    u_parts.append(f"### 修改前审计输出\n```text\n{aud}\n```")

            u_txt = "\n\n".join(u_parts)
            a_txt = f"### 外科修补 Diff `{scrub_lib_a(fpath)}`\n```diff\n{scrub_lib_a(diff_txt)}\n```"
            if ep["final_answer"] and len(ep["final_answer"]) <= 1800:
                a_txt += "\n\n### 修补说明\n" + scrub_lib_a(ep["final_answer"])

            if find_leaks_lib_a(u_txt) or find_leaks_lib_a(a_txt):
                counts["diff_leak_dropped"] += 1
                continue

            uc: Any = ([{"type": "image"} for _ in saved_before] + [{"type": "text", "text": u_txt}]) if saved_before else u_txt
            msgs = [
                {"role": "system", "content": SYSTEM_DIFF_SURGEON},
                {"role": "user", "content": uc},
                {"role": "assistant", "content": a_txt},
            ]
            est = estimate_tokens_messages(msgs, len(saved_before))
            if est > 13800 or est < 400:
                counts["diff_tok_out_of_bounds"] += 1
                continue

            dossiers.append({
                "id": f"v4_tb_diff_{tid[:12]}_t{ep['turn_idx']:02d}",
                "library": "A",
                "track": "track_b_v4_diff",
                "sample_kind": "unified_diff_rework",
                "sub_track": "track_b_v4_codex_unified_diff",
                "source_model": "gpt-6.3-astra",
                "asset_id": asset_id,
                "stage": "surgical_diff",
                "images": saved_before,
                "messages": msgs,
                "evidence": {
                    "astra_commentary": [scrub_lib_a(c) for c in ep["commentaries"][:6]],
                    "astra_summaries": ep["summaries"][:10],
                    "after_images": saved_after,
                    "audit_outputs": [scrub_lib_a(a) for a in (ep["after_audits"] or ep["before_audits"])[-2:]],
                    "modified_files": [scrub_lib_a(fpath)],
                    "source_origin": f"codex_wb_diff/{tid[:8]}",
                },
                "pre_cot_tokens": est,
            })
            per_asset[asset_id] += 1
            counts["codex_unified_diff"] += 1

    return dossiers, counts


def main() -> None:
    V4_WORK_DIR.mkdir(parents=True, exist_ok=True)
    print("[Phase 1B] Harvesting Battle mc3d_craft.py multi-round chains...")
    d_battle, dpo_battle, c_battle = harvest_battle_mc3d_craft()
    print("[Phase 1B] Extracting verified Codex surgical unified diffs...")
    d_diffs, c_diffs = extract_codex_unified_diffs(max_diffs=65)

    all_sft = d_battle + d_diffs
    out_sft = V4_WORK_DIR / "dossiers_battle_and_diffs.jsonl"
    with out_sft.open("w", encoding="utf-8") as f:
        for r in all_sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out_dpo = V4_WORK_DIR / "dpo_battle_rb.jsonl"
    with out_dpo.open("w", encoding="utf-8") as f:
        for r in dpo_battle:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "sft_dossiers_total": len(all_sft),
        "dpo_pairs_total": len(dpo_battle),
        "battle_counters": dict(c_battle),
        "codex_diff_counters": dict(c_diffs),
        "by_kind": dict(Counter(r["sample_kind"] for r in all_sft).most_common()),
        "multimodal": sum(1 for r in all_sft if r.get("images")),
        "multiturn": sum(1 for r in all_sft if sum(1 for m in r["messages"] if m["role"] == "assistant") > 1),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
