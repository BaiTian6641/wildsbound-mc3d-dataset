#!/usr/bin/env python3
"""Layer 1 Deterministic Multi-Source Python ETL for v2 Dual-Library Distillation.

Produces two cleanly separated dossier streams:
  1. Library A (`mc3d_lora` v2):
       /Users/tianrui6641/Projects/wildsbound-mc3d-dataset/data/v2_work/dossiers_mc3d.jsonl
     Sources:
       - Existing verified Tracks A/C/D/E/F (100% preserved, tagged for grounded CoT distillation)
       - Rebuilt Track B v2 from Codex 475-thread export (Wildsbound 93 sessions):
           zero truncation, zero eval(load(, zero phantom imports (before-code + helper interfaces
           backfilled via VirtualRepoTracker), real audit outputs, clean before/after renders,
           including both single-step surgical rework AND 2–4 turn closed-loop multi-turn dossiers
       - Track F v2 Hero Battle & Swarm (Battle v4, DeepSeek 9.5/10, Kimi 8.9/10, Opus 5.5 Swarm)
       - Track G Scene Lookdev & Kinematics (Tass 3D sculpting sessions + Three-Scenes Playbook)
  2. Library B (`personal_workflow_archive`):
       /Users/tianrui6641/Exports/personal_workflow_dataset_20261230/work/dossiers_personal.jsonl
     Sources:
       - Non-3D Tass personal creative & engineering episodes (Vel3 conlang/script, Krita Tass
         illustration, Wyveria Constructivist 4-poster series, ZappedAngel creative direction,
         Blender MCP & skills engineering, subagent design reviews, Three-Scenes retrospective)
       - Credentials-only scrub; preserves local Tass refs & original creative context.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from etl_common import (
    CODEX_EXPORT_ROOT,
    DS_ROOT,
    PERSONAL_OUT_ROOT,
    TASS_ROOT,
    WB_ROOT,
    VirtualRepoTracker,
    analyze_python_local_imports,
    estimate_tokens_messages,
    estimate_tokens_text,
    extract_module_interface,
    extract_written_files_from_command,
    find_leaks_lib_a,
    find_leaks_lib_b,
    infer_asset_id,
    is_clean_render_image_lib_a,
    is_copyrighted_path,
    is_real_audit_step,
    is_substantive_3d_script,
    is_valid_python,
    save_normalized_image_v2,
    scrub_lib_a,
    scrub_lib_b,
    strip_codex_boilerplate,
)

V2_WORK_DIR = DS_ROOT / "data/v2_work"
V2_IMAGES_DIR = DS_ROOT / "data/images"
PERSONAL_WORK_DIR = PERSONAL_OUT_ROOT / "work"
PERSONAL_IMAGES_DIR = PERSONAL_OUT_ROOT / "images"

SYSTEM_3D_MODELER = (
    "你是 Wildsbound（《怪物猎人：荒野》× Minecraft Dungeons × Cobblemon 风格）资深程序化 3D 技术美术与 Blockbench/Blender Python 工程师。"
    "请严格遵守块面雕塑美学（高正交骨架、反水泥砖膨胀、父子实叠嵌合 >=0.20 BB、纯旋转 FK 0 假位移轨、"
    "LabPBR 1.3 六通道 0 孤点 0 棋盘格 0 纯黑死像素、去 AI 7 阶手绘色簇与模型空间宏观光影），"
    "结合多视角渲染反馈、前置源码与审计报告精准编写完整无截断脚本或外科修补方案。"
)

SYSTEM_3D_CRITIC = (
    "你是 MC Dungeons × Cobblemon × Wildsbound 资深 3D 资产美术总监（遵循 RFC-0016 与 DEAI_TEXTURE_GUIDE 七大红线）。"
    "请基于多视角 RayFlock Cycles 审校板与贴图通道进行客观严苛的视觉审校，按 10 分制给出诚实评分、PASS/REWORK 判定，"
    "以及精确到方块名、坐标、骨骼枢轴与像素通道的 P0/P1 定向返修清单。"
)

SYSTEM_SCENE_LOOKDEV = (
    "你是资深 MC 方块雕塑风 3D 场景技术美术与 Blender 5.3+ Cycles / Blockbench 管线架构师。"
    "精通纯方块巨构 15 轴 OBB SAT 连通雕刻、单层连续 4 权重柔膜蒙皮、水下斯涅尔窗物理光学与双相浊胶体着色、"
    "反 Goodhart 视觉 QA 门禁与关节生物力学联合求解。"
)

SYSTEM_PERSONAL_ASSISTANT = (
    "你是深谙 Tass 个人世界观、原创角色设计（护风飘龙人 Tass / 龙都 / Vel3 人工语言体系）、数字插画（Krita）、"
    "平面构成主义版画、Blender/Blockbench 工具链与多 Agent 工程架构的资深创作与工程协作者。"
)

TASS_3D_THREAD_IDS = {
    "01a2a12e-901b-73e2-b1b8-9787d68b9532",  # 制作龙都冥海方块雕塑场景
    "01a2a8de-3845-7260-af24-9c46f257b931",  # 制作龙都冥海方块雕塑场景 (2)
    "01a2a647-3d99-7053-b8ce-9731ea87ce5b",  # 构建 Zoh Shia 暴蚀化模型
    "01a29f30-d190-7b01-84ab-ff319ffb2b28",  # 制作方块雕塑风超现实封面
    "01a29ce7-5169-7581-96f8-bf71cda7b4a4",  # 制作《The General Zapped an Angel》封面
}
TASS_MIXED_THREAD_ID = "01a26bed-81a3-7f11-8a10-8a4a43825d89"  # Blender MCP setup + 3D sculpting turns
TASS_3D_TURN_KEYWORDS = (
    ".bbmodel", "blockbench", "blender", "cycles", "eevee", "labpbr", "albedo",
    "normal", "roughness", "uv", "mesh", "armature", "keyframes", "bone", "cube",
    "mosslight", "frostcanticle", "wyveria", "dreameclipse", "zappedangel", "tass_corrupted",
    "sculpt", "render", "shader", "bpy", "geometry", "rig",
)


def make_clean_text_blocks(msg: Dict[str, Any]) -> str:
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(str(b.get("text") or "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return ""


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def resolve_export_rel_image(thread_dir: Path, rel_str: str) -> Optional[Path]:
    if not rel_str:
        return None
    p = (thread_dir / rel_str).resolve()
    return p if p.is_file() else None


def extract_rollout_images_by_turn(thread_dir: Path) -> Dict[str, List[Tuple[Path, str]]]:
    """Map turn_id -> list of (abs_image_path, context_snippet) from exported rollout.jsonl."""
    rp = thread_dir / "rollout.jsonl"
    if not rp.is_file():
        return {}
    by_turn: Dict[str, List[Tuple[Path, str]]] = defaultdict(list)
    cur_turn = ""
    call_ctx: Dict[str, str] = {}
    img_path_re = re.compile(r"((?:\.\./)+images/[0-9a-f]{2}/[0-9a-f]{64}\.[a-z]+)")

    with rp.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            # Skip multi-tens-of-MB compacted checkpoints (duplicate of earlier turns' images)
            if '"type":"compacted"' in line[:160] or '"type": "compacted"' in line[:160]:
                continue
            if '"turn_context"' in line[:260] or '"task_started"' in line[:260]:
                try:
                    o = json.loads(line)
                    pl = o.get("payload") or {}
                    tc = pl.get("turn_id") or (pl.get("turn_attribution") or {}).get("turn_id")
                    if tc:
                        cur_turn = tc
                except Exception:
                    pass
                continue
            if '"custom_tool_call"' in line[:280] or '"function_call"' in line[:280]:
                try:
                    o = json.loads(line)
                    pl = o.get("payload") or {}
                    cid = pl.get("call_id")
                    if cid:
                        inp = str(pl.get("input") or pl.get("arguments") or "")
                        call_ctx[cid] = inp[:400]
                except Exception:
                    pass
                continue
            if "images/" not in line:
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            pl = o.get("payload") if isinstance(o.get("payload"), dict) else {}
            cid = pl.get("call_id") or ""
            ctx = call_ctx.get(cid, "") + " " + line[:300]
            for m in img_path_re.finditer(line):
                abs_p = resolve_export_rel_image(thread_dir, m.group(1))
                if abs_p:
                    by_turn[cur_turn].append((abs_p, ctx))
    return by_turn


def parse_codex_thread_turns(thread_dir: Path, repo_root: Path) -> List[Dict[str, Any]]:
    """Parse one exported Codex thread into structured per-turn episodes with VirtualRepoTracker."""
    hist_path = thread_dir / "history_items.jsonl"
    if not hist_path.is_file():
        return []

    rollout_imgs_by_turn = extract_rollout_images_by_turn(thread_dir)
    tracker = VirtualRepoTracker(repo_root)

    turn_order: List[str] = []
    turn_items: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with hist_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rt = rec.get("record_type")
            tid = rec.get("turn_id") or ""
            if rt == "turn":
                if tid and tid not in turn_order:
                    turn_order.append(tid)
            elif rt == "item":
                if tid not in turn_order:
                    turn_order.append(tid)
                turn_items[tid].append(rec.get("item") or {})

    episodes: List[Dict[str, Any]] = []
    for t_idx, turn_id in enumerate(turn_order):
        items = turn_items.get(turn_id, [])
        if not items:
            continue

        user_texts: List[str] = []
        user_img_paths: List[Tuple[Path, str]] = []
        commentaries: List[str] = []
        summaries: List[str] = []
        final_answers: List[str] = []
        written_files: List[Dict[str, Any]] = []
        file_diffs: List[Dict[str, Any]] = []
        indexed_audits: List[Tuple[int, str]] = []
        indexed_viewed_images: List[Tuple[int, Path, str]] = []
        mcp_calls: List[Dict[str, Any]] = []
        exit_codes: List[int] = []
        first_substantive_edit_idx: Optional[int] = None

        for item_idx, item in enumerate(items):
            it = item.get("type", "")
            if it == "userMessage":
                for blk in item.get("content") or []:
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type", "")
                    if bt == "text":
                        txt = strip_codex_boilerplate(blk.get("text") or "")
                        if txt:
                            user_texts.append(txt)
                    elif bt in ("image", "localImage", "input_image"):
                        u = blk.get("url") or blk.get("image_url") or blk.get("path") or ""
                        if u.startswith("../"):
                            ap = resolve_export_rel_image(thread_dir, u)
                            if ap:
                                user_img_paths.append((ap, "userMessage"))
                        elif u and Path(u).is_file():
                            user_img_paths.append((Path(u), u))

            elif it == "reasoning":
                for s in item.get("summary") or []:
                    st = s if isinstance(s, str) else str(s.get("text") or "")
                    st = st.strip()
                    if st and st not in summaries:
                        summaries.append(st)

            elif it == "agentMessage":
                txt = (item.get("text") or "").strip()
                if not txt:
                    continue
                if item.get("phase") == "commentary":
                    commentaries.append(txt)
                else:
                    final_answers.append(txt)

            elif it == "fileChange":
                for ch in item.get("changes") or []:
                    fpath = ch.get("path") or ""
                    diff_txt = ch.get("diff") or ""
                    if fpath and diff_txt:
                        file_diffs.append({"path": fpath, "diff": diff_txt, "item_idx": item_idx})
                        if fpath.endswith(".py") and len(diff_txt) >= 120 and first_substantive_edit_idx is None:
                            first_substantive_edit_idx = item_idx
                        # If kind is add, record full content in tracker
                        kind = ch.get("kind") or {}
                        ktype = kind.get("type") if isinstance(kind, dict) else str(kind)
                        if ktype == "add":
                            added_body = "\n".join(
                                ln[1:] for ln in diff_txt.splitlines() if ln.startswith("+") and not ln.startswith("+++")
                            )
                            if len(added_body) >= 40:
                                norm_p, prev = tracker.record_write(fpath, added_body)
                                written_files.append({
                                    "path": norm_p,
                                    "before": prev,
                                    "after": added_body,
                                    "source": "fileChange_add",
                                    "item_idx": item_idx,
                                })
                                if is_substantive_3d_script(norm_p, added_body) and first_substantive_edit_idx is None:
                                    first_substantive_edit_idx = item_idx

            elif it == "commandExecution":
                cmd = item.get("command") or ""
                out_txt = item.get("aggregatedOutput") or ""
                ec = item.get("exitCode")
                if isinstance(ec, int):
                    exit_codes.append(ec)
                tracker.note_cd(cmd)
                # Extract written files from heredocs & JS-REPL write helpers
                for fname, body in extract_written_files_from_command(cmd):
                    norm_p, prev = tracker.record_write(fname, body)
                    written_files.append({
                        "path": norm_p,
                        "before": prev,
                        "after": body,
                        "source": "command_write",
                        "item_idx": item_idx,
                    })
                    if is_substantive_3d_script(norm_p, body) and first_substantive_edit_idx is None:
                        first_substantive_edit_idx = item_idx
                # Capture ONLY real audit / compiler outputs (never `cat docs/...`)
                if is_real_audit_step(cmd, out_txt):
                    aud_str = f"$ {cmd[:240].strip()}\n{out_txt[:3500].strip()}"
                    indexed_audits.append((item_idx, aud_str))

            elif it == "imageView":
                pstr = item.get("path") or ""
                if pstr and Path(pstr).is_file():
                    indexed_viewed_images.append((item_idx, Path(pstr), pstr))

            elif it == "mcpToolCall":
                srv = item.get("server") or ""
                tool = item.get("tool") or ""
                if srv or tool:
                    mcp_calls.append({
                        "server": srv,
                        "tool": tool,
                        "arguments": item.get("arguments"),
                        "status": item.get("status"),
                    })

        # Deduplicate written_files per path within the same turn: keep FIRST before and LAST after!
        collapsed_files: Dict[str, Dict[str, Any]] = {}
        for wf in written_files:
            p = wf["path"]
            if p not in collapsed_files:
                collapsed_files[p] = {
                    "path": p,
                    "before": wf["before"],
                    "after": wf["after"],
                }
            else:
                collapsed_files[p]["after"] = wf["after"]

        # Chronological Before/After split at `first_substantive_edit_idx` so post-fix renders & PASS audits
        # NEVER leak into the same turn's user prompt!
        split_idx = first_substantive_edit_idx if first_substantive_edit_idx is not None else len(items)
        before_audits = [a for idx, a in indexed_audits if idx < split_idx]
        after_audits = [a for idx, a in indexed_audits if idx >= split_idx]

        before_imgs: List[Tuple[Path, str]] = []
        after_imgs: List[Tuple[Path, str]] = []
        seen_b: set = set()
        seen_a: set = set()

        for ap, ctx in user_img_paths:
            rp_str = str(ap.resolve())
            if rp_str not in seen_b:
                seen_b.add(rp_str)
                before_imgs.append((ap, ctx))
        for idx, ap, ctx in indexed_viewed_images:
            rp_str = str(ap.resolve())
            if idx < split_idx:
                if rp_str not in seen_b:
                    seen_b.add(rp_str)
                    before_imgs.append((ap, ctx))
            else:
                if rp_str not in seen_a and rp_str not in seen_b:
                    seen_a.add(rp_str)
                    after_imgs.append((ap, ctx))

        # Rollout images (no exact item_idx): if turn had edits, keep rollout images as after_images unless user/before had none
        r_imgs = rollout_imgs_by_turn.get(turn_id, [])
        for ap, ctx in r_imgs:
            rp_str = str(ap.resolve())
            if rp_str in seen_b or rp_str in seen_a:
                continue
            if first_substantive_edit_idx is not None:
                seen_a.add(rp_str)
                after_imgs.append((ap, ctx))
            else:
                seen_b.add(rp_str)
                before_imgs.append((ap, ctx))

        all_turn_imgs = before_imgs + after_imgs

        episodes.append({
            "turn_idx": t_idx,
            "turn_id": turn_id,
            "user_text": "\n\n".join(user_texts).strip(),
            "commentaries": commentaries,
            "summaries": summaries,
            "final_answer": "\n\n".join(final_answers).strip(),
            "files": list(collapsed_files.values()),
            "file_diffs": file_diffs,
            "audit_outputs": before_audits + after_audits,
            "before_audits": before_audits,
            "after_audits": after_audits,
            "before_images": before_imgs,
            "after_images": after_imgs,
            "images": all_turn_imgs,
            "mcp_calls": mcp_calls,
            "tracker_snapshot": dict(tracker.files),
            "tracker": tracker,
        })

    return episodes


def build_grounded_rework_payload(
    ep: Dict[str, Any],
    repo_root: Path,
    max_code_tokens: int = 8500,
    extra_dirs: Optional[List[Path]] = None,
) -> Optional[Tuple[str, str, List[str]]]:
    """Build (before_context_md, clean_assistant_code_md, modified_files) with ZERO truncation and ZERO phantom imports."""
    py_files = [
        f for f in ep["files"]
        if is_substantive_3d_script(f["path"], f["after"])
    ]
    tracker: VirtualRepoTracker = ep["tracker"]

    # Fallback: if no full .py file write, check clean unified diffs from `fileChange` (kind=update)
    if not py_files:
        py_diffs = [
            fd for fd in ep.get("file_diffs") or []
            if fd.get("path", "").endswith(".py")
            and "/.work/" not in fd.get("path", "")
            and not fd.get("path", "").startswith(".work/")
            and 150 <= len(fd.get("diff", "")) <= 16000
        ]
        if not py_diffs:
            return None
        before_blocks = []
        diff_blocks = []
        mod_paths = []
        used = 0
        for fd in py_diffs[:2]:
            fp = fd["path"]
            dtxt = fd["diff"].strip()
            dtok = estimate_tokens_text(dtxt)
            if used + dtok > max_code_tokens and diff_blocks:
                break
            resolved = tracker.resolve_repo_file(fp, extra_dirs=extra_dirs)
            if resolved:
                rpath, rsrc = resolved
                iface = extract_module_interface(rsrc, max_chars=3600)
                before_blocks.append(f"### 修改目标源码接口 `{rpath}`\n```python\n{iface}\n```")
                used += estimate_tokens_text(iface)
            diff_blocks.append(f"### 外科修补 Diff `{fp}`\n```diff\n{dtxt}\n```")
            mod_paths.append(fp)
            used += dtok
        if not diff_blocks:
            return None
        return "\n\n".join(before_blocks), "\n\n".join(diff_blocks), mod_paths

    # Sort by substantive size (prefer real modeling/texture/rig scripts over tiny 5-line debug scripts)
    py_files.sort(key=lambda x: -len(x["after"]))

    selected_after_blocks: List[str] = []
    before_blocks: List[str] = []
    helper_blocks: List[str] = []
    mod_paths: List[str] = []
    seen_helpers: set = set()
    used_toks = 0

    for pf in py_files[:2]:
        code_after = pf["after"].strip()
        ok_ast, local_mods = analyze_python_local_imports(code_after)
        if not ok_ast or len(code_after) < 350:
            continue
        after_toks = estimate_tokens_text(code_after)
        if after_toks > 5800:
            # Never truncate! If single file > 5800 tokens, emit clean unified diff against before
            if pf["before"] and len(pf["before"]) > 200:
                diff_lines = list(
                    difflib.unified_diff(
                        pf["before"].splitlines(),
                        code_after.splitlines(),
                        fromfile=f"a/{pf['path']}",
                        tofile=f"b/{pf['path']}",
                        n=3,
                        lineterm="",
                    )
                )
                diff_txt = "\n".join(diff_lines)
                if 80 <= len(diff_txt) <= 15000:
                    before_iface = extract_module_interface(pf["before"], max_chars=4500)
                    before_blocks.append(f"### 修改前源码结构 `{pf['path']}`\n```python\n{before_iface}\n```")
                    selected_after_blocks.append(f"### 外科修补 Diff `{pf['path']}`\n```diff\n{diff_txt}\n```")
                    mod_paths.append(pf["path"])
                    used_toks += estimate_tokens_text(diff_txt) + estimate_tokens_text(before_iface)
            continue

        # Resolve local helper imports so ZERO phantom imports exist
        unresolved_local = []
        for lm in local_mods:
            if lm in seen_helpers or lm in ("deai_mc_tex", "mc3d_craft", "compile_bbmodel", "audit_ecology_asset", "audit_pilot_deai", "rayflock_render"):
                continue
            resolved = tracker.resolve_repo_file(lm, extra_dirs=extra_dirs)
            if resolved:
                hpath, hsrc = resolved
                seen_helpers.add(lm)
                iface = extract_module_interface(hsrc, max_chars=2400)
                helper_blocks.append(f"### 依赖模块接口 `{hpath}`\n```python\n{iface}\n```")
                used_toks += estimate_tokens_text(iface)
            else:
                unresolved_local.append(lm)

        # Reject if script relies on unknown phantom local modules we couldn't resolve
        if len(unresolved_local) > 0:
            continue

        # Add before-file context if this is a modification of an existing file
        if pf["before"] and pf["before"].strip() != code_after:
            bef = pf["before"].strip()
            bef_toks = estimate_tokens_text(bef)
            if used_toks + bef_toks + after_toks <= max_code_tokens:
                before_blocks.append(f"### 修改前源码 `{pf['path']}`\n```python\n{bef}\n```")
                used_toks += bef_toks
            else:
                bef_iface = extract_module_interface(bef, max_chars=3000)
                before_blocks.append(f"### 修改前源码接口 `{pf['path']}`\n```python\n{bef_iface}\n```")
                used_toks += estimate_tokens_text(bef_iface)

        if used_toks + after_toks > max_code_tokens and selected_after_blocks:
            break
        selected_after_blocks.append(f"### 完整脚本 `{pf['path']}`\n```python\n{code_after}\n```")
        mod_paths.append(pf["path"])
        used_toks += after_toks

    if not selected_after_blocks:
        return None

    ctx_md = "\n\n".join(before_blocks + helper_blocks)
    asst_code_md = "\n\n".join(selected_after_blocks)
    return ctx_md, asst_code_md, mod_paths


def extract_existing_tracks_dossiers() -> Tuple[List[Dict[str, Any]], Counter]:
    """Ingest existing clean Tracks A, C, D, E, F + Session B Track G SFT & Track H Craft/Math (excluding broken v1 Track B)."""
    raw_dir = DS_ROOT / "data/raw_dumps"
    sources = [
        ("track_a_v2", "visual_critique", raw_dir / "track_a_neon.jsonl", False),
        ("track_c_v2", "golden_asset", raw_dir / "track_c_golden.jsonl", False),
        ("track_d_v2", "synthetic_defect", raw_dir / "track_d_synthetic.jsonl", False),
        ("track_e_v2", "blockbench_mcp", raw_dir / "track_e_mcp.jsonl", False),
        ("track_f_v2", "pilot_hero", raw_dir / "track_f_pilot.jsonl", False),
        # Preserve exact IDs on Track G/H so merge_unified_v2.py automatically deduplicates in favor of our CoT-enriched versions!
        ("track_g_v2", "scene_lookdev", raw_dir / "track_g_sft_scenes.jsonl", True),
        ("track_h_v2", "domain_craft", raw_dir / "track_h_domain_craft.jsonl", True),
        ("track_h_v2", "seam_weight_math", raw_dir / "track_h_spatial_cot.jsonl", True),
    ]
    dossiers: List[Dict[str, Any]] = []
    counts = Counter()

    for track_name, kind, sp, keep_orig_id in sources:
        for r in load_jsonl(sp):
            if kind == "seam_weight_math" and r.get("track") not in ("track_h_tile_seam_math", "track_h_variant_weight_math"):
                continue
            msgs = r.get("messages") or []
            if len(msgs) < 2:
                continue
            # Deep scrub messages for Library A
            clean_msgs = []
            has_trunc = False
            for m in msgs:
                role = m["role"]
                c = m["content"]
                if isinstance(c, str):
                    sc = scrub_lib_a(c)
                    if "... [truncated]" in sc or "eval(load(" in sc:
                        has_trunc = True
                    clean_msgs.append({"role": role, "content": sc})
                elif isinstance(c, list):
                    nc = []
                    for blk in c:
                        if isinstance(blk, dict) and blk.get("type") == "text":
                            st = scrub_lib_a(str(blk.get("text") or ""))
                            if "... [truncated]" in st or "eval(load(" in st:
                                has_trunc = True
                            nc.append({"type": "text", "text": st})
                        else:
                            nc.append(blk)
                    clean_msgs.append({"role": role, "content": nc})
            if has_trunc:
                counts["skipped_trunc_existing"] += 1
                continue

            imgs = r.get("images") or []
            valid_imgs = []
            bad_img = False
            for rel in imgs:
                if not (DS_ROOT / "data" / rel).is_file():
                    bad_img = True
                    break
                valid_imgs.append(rel)
            if bad_img:
                counts["skipped_img_existing"] += 1
                continue

            est_toks = estimate_tokens_messages(clean_msgs, len(valid_imgs))
            if est_toks > 14600:
                counts["skipped_long_existing"] += 1
                continue

            dos = {
                "id": r["id"] if keep_orig_id else f"v2_{r['id']}",
                "library": "A",
                "track": track_name,
                "sample_kind": kind,
                "sub_track": r.get("track", track_name),
                "source_model": r.get("source_model", "verified"),
                "asset_id": r.get("asset_id", "wildsbound_general"),
                "stage": r.get("stage", "seal"),
                "images": valid_imgs,
                "messages": clean_msgs,
                "evidence": {
                    "astra_commentary": [],
                    "astra_summaries": [],
                    "after_images": [],
                    "audit_outputs": [],
                    "modified_files": [],
                    "source_origin": str(sp.name),
                },
                "pre_cot_tokens": est_toks,
            }
            if r.get("split_hint"):
                dos["split_hint"] = r["split_hint"]
            dossiers.append(dos)
            counts[track_name] += 1

    return dossiers, counts


def extract_battle_and_swarm_dossiers() -> Tuple[List[Dict[str, Any]], Counter]:
    """Ingest Battle v4, DeepSeek 9.5/10, Kimi 8.9/10, and Opus 5.5 Swarm sessions into Track F v2."""
    raw_dir = DS_ROOT / "data/raw_dumps"
    dossiers: List[Dict[str, Any]] = []
    counts = Counter()

    # 1. Structured battle runs with board_r1/r2 + CRITIQUE_R1/R2 + gen_*.py + PLAN.md
    battle_roots = [
        ("deepseek_battle_v4", raw_dir / "battle_v4_20261230/deepseek"),
        ("neon_battle_v4", raw_dir / "battle_v4_20261230/neon"),
        ("deepseek_v41_battle", raw_dir / "omp_deepseek_v41_battle_20261230"),
        ("kimi_k32_battle", raw_dir / "omp_kimi_battle_20261230"),
    ]

    for src_tag, root in battle_roots:
        if not root.is_dir():
            continue
        for run_dir in sorted(root.iterdir()):
            if not run_dir.is_dir() or run_dir.name in ("prompts", "critiques") or "timeout" in run_dir.name:
                continue
            asset_slug = run_dir.name
            asset_id = f"battle/{asset_slug}"

            # Find clean boards, critiques, plans, and final generator python scripts
            crit_r1 = run_dir / "CRITIQUE_R1.md"
            crit_r2 = run_dir / "CRITIQUE_R2.md"
            plan_md = run_dir / "PLAN.md"
            board_r1 = run_dir / "board_r1.png"
            board_r2 = run_dir / "board_r2.png"
            gen_pys = [
                p for p in sorted(run_dir.glob("*.py"))
                if not p.name.startswith("_") and is_valid_python(p.read_text(encoding="utf-8", errors="replace"))
            ]

            # (a) Blind Visual Critique samples (R1 & R2)
            for rnd, cfile, bfile in (("r1", crit_r1, board_r1), ("r2", crit_r2, board_r2)):
                if cfile.is_file() and bfile.is_file():
                    ctext = scrub_lib_a(cfile.read_text(encoding="utf-8", errors="replace").strip())
                    if len(ctext) < 250:
                        continue
                    rel_img = save_normalized_image_v2(bfile, V2_IMAGES_DIR, max_edge=1024)
                    if not rel_img:
                        continue
                    user_prompt = (
                        f"请对原创 MC Dungeons × Cobblemon 资产 `{asset_slug}`（{rnd.upper()} 阶段）的 6 视角 RayFlock Cycles "
                        f"（Lit + Unlit Pure Pixel + 4-View）审校板进行严苛的一票否决视觉审校，按 10 分制给出诚实评分、"
                        f"PASS/REVISE 判定，以及精确到方块名、坐标、骨骼与贴图通道的 P0/P1 定向返修清单。"
                    )
                    msgs = [
                        {"role": "system", "content": SYSTEM_3D_CRITIC},
                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_prompt}]},
                        {"role": "assistant", "content": ctext},
                    ]
                    est = estimate_tokens_messages(msgs, 1)
                    if est <= 14500:
                        dossiers.append({
                            "id": f"v2_battle_crit_{src_tag}_{asset_slug}_{rnd}",
                            "library": "A",
                            "track": "track_f_v2",
                            "sample_kind": "visual_critique",
                            "sub_track": f"track_f_battle_critique_{src_tag}",
                            "source_model": "gemini-blind-critic",
                            "asset_id": asset_id,
                            "stage": rnd,
                            "images": [rel_img],
                            "messages": msgs,
                            "evidence": {
                                "astra_commentary": [],
                                "astra_summaries": [],
                                "after_images": [],
                                "audit_outputs": [],
                                "modified_files": [cfile.name],
                                "source_origin": f"{src_tag}/{asset_slug}",
                            },
                            "pre_cot_tokens": est,
                        })
                        counts["battle_critique"] += 1

            # (b) High-quality Route B / standalone script + multimodal rework sample
            if gen_pys:
                gen_py = max(gen_pys, key=lambda p: p.stat().st_size)
                code_str = scrub_lib_a(gen_py.read_text(encoding="utf-8", errors="replace").strip())
                # Only admit positive script if it passes AST and doesn't fail R2 harshly (check if R2 critique says PASS or >= 8.0)
                r2_text = crit_r2.read_text(encoding="utf-8", errors="replace") if crit_r2.is_file() else ""
                score_m = re.search(r"Overall[:*\s`]*([0-9]+\.[0-9]+)\s*/\s*10", r2_text, re.I)
                r2_score = float(score_m.group(1)) if score_m else 8.2
                is_pass_or_high = ("PASS" in r2_text.upper()) or (r2_score >= 8.0) or (not r2_text and "winner" in asset_slug)
                if is_pass_or_high and 500 <= len(code_str) <= 32000:
                    plan_txt = scrub_lib_a(plan_md.read_text(encoding="utf-8", errors="replace").strip()) if plan_md.is_file() else ""
                    if crit_r1.is_file() and board_r1.is_file():
                        # Multimodal critique -> full refined script rework!
                        rel_b1 = save_normalized_image_v2(board_r1, V2_IMAGES_DIR, max_edge=1024)
                        rel_b2 = save_normalized_image_v2(board_r2, V2_IMAGES_DIR, max_edge=1024) if board_r2.is_file() else None
                        if rel_b1:
                            c1_txt = scrub_lib_a(crit_r1.read_text(encoding="utf-8", errors="replace").strip())
                            u_txt = (
                                f"以下是原创资产 `{asset_slug}` R1 阶段的 6 视角 RayFlock Cycles 审校板与独立盲审返修单。\n"
                                f"请依据全部 P0/P1 意见输出完整、零截断、可直接运行的 R2 精修 Python 脚本（`{gen_py.name}`），"
                                f"确保全通道 0 孤点 0 棋盘格、0 线性渐变作弊与 1.0 OBB 连通。\n\n{c1_txt}"
                            )
                            msgs = [
                                {"role": "system", "content": SYSTEM_3D_MODELER},
                                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": u_txt}]},
                                {"role": "assistant", "content": f"```python\n{code_str}\n```"},
                            ]
                            est = estimate_tokens_messages(msgs, 1)
                            if est <= 14500:
                                dossiers.append({
                                    "id": f"v2_battle_rework_{src_tag}_{asset_slug}",
                                    "library": "A",
                                    "track": "track_f_v2",
                                    "sample_kind": "surgical_rework",
                                    "sub_track": f"track_f_battle_rework_{src_tag}",
                                    "source_model": src_tag,
                                    "asset_id": asset_id,
                                    "stage": "r2",
                                    "images": [rel_b1],
                                    "messages": msgs,
                                    "evidence": {
                                        "astra_commentary": [plan_txt[:2500]] if plan_txt else [],
                                        "astra_summaries": [],
                                        "after_images": [rel_b2] if rel_b2 else [],
                                        "audit_outputs": [scrub_lib_a(r2_text[:1500])] if r2_text else [],
                                        "modified_files": [gen_py.name],
                                        "source_origin": f"{src_tag}/{asset_slug}",
                                    },
                                    "pre_cot_tokens": est,
                                })
                                counts["battle_rework"] += 1
                    else:
                        # Standalone Text-to-3D script
                        u_txt = (
                            f"请从零编写一个单文件、可直接运行的 Python 3D 资产生成脚本（`{gen_py.name}`），"
                            f"按 MC Dungeons × Cobblemon × Wildsbound 去 AI 工艺标准构建原创资产 `{asset_slug}`。"
                        )
                        if plan_txt:
                            u_txt += f"\n\n### 设计规格参考\n{plan_txt[:2200]}"
                        msgs = [
                            {"role": "system", "content": SYSTEM_3D_MODELER},
                            {"role": "user", "content": u_txt},
                            {"role": "assistant", "content": f"```python\n{code_str}\n```"},
                        ]
                        est = estimate_tokens_messages(msgs, 0)
                        if est <= 14500:
                            dossiers.append({
                                "id": f"v2_battle_t23d_{src_tag}_{asset_slug}",
                                "library": "A",
                                "track": "track_f_v2",
                                "sample_kind": "text_to_3d",
                                "sub_track": f"track_f_battle_t23d_{src_tag}",
                                "source_model": src_tag,
                                "asset_id": asset_id,
                                "stage": "final",
                                "images": [],
                                "messages": msgs,
                                "evidence": {
                                    "astra_commentary": [plan_txt[:2000]] if plan_txt else [],
                                    "astra_summaries": [],
                                    "after_images": [],
                                    "audit_outputs": [],
                                    "modified_files": [gen_py.name],
                                    "source_origin": f"{src_tag}/{asset_slug}",
                                },
                                "pre_cot_tokens": est,
                            })
                            counts["battle_t23d"] += 1

    # 2. Closed-loop 2-turn multi-turn Pilot v5 hero chains from pilot_assets/ (R1 board + critique -> R2 final script!)
    pilot_dir = DS_ROOT / "pilot_assets"
    pilot_specs = [
        ("ember_kitsune", "pilot_creature/ember_kitsune", "albedo_only"),
        ("moss_rune_golem", "pilot_elite/moss_rune_golem", "labpbr_6ch"),
        ("warden_ranger_armor", "pilot_armor/warden_ranger_armor", "albedo_only"),
        ("soulfire_runeblade", "pilot_weapon/soulfire_runeblade", "labpbr_6ch"),
        ("gilded_dungeon_chest", "pilot_prop/gilded_dungeon_chest", "albedo_only"),
    ]
    # Also load existing track_f_pilot.jsonl to pull verified critiques
    tf_rows = load_jsonl(raw_dir / "track_f_pilot.jsonl")
    tf_by_key = {(r.get("asset_id"), r.get("track")): r for r in tf_rows}

    for slug, aid, mode in pilot_specs:
        crit_rec = tf_by_key.get((aid, "track_f_pilot_neon_critique"))
        t23d_rec = tf_by_key.get((aid, "track_f_pilot_text_to_3d"))
        if crit_rec and t23d_rec and crit_rec.get("images"):
            rel_img = crit_rec["images"][0]
            if (DS_ROOT / "data" / rel_img).is_file():
                crit_asst = scrub_lib_a(make_clean_text_blocks(crit_rec["messages"][-1]))
                final_code = scrub_lib_a(make_clean_text_blocks(t23d_rec["messages"][-1]))
                msgs = [
                    {"role": "system", "content": SYSTEM_3D_MODELER},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {
                                "type": "text",
                                "text": (
                                    f"请先对原创资产 `{slug}`（`{mode}` 模式）的 v1 六视角 RayFlock Cycles 审校板进行严格视觉诊断，"
                                    f"给出 10 分制评分与 P0/P1 定向返修清单。"
                                ),
                            },
                        ],
                    },
                    {"role": "assistant", "content": crit_asst},
                    {
                        "role": "user",
                        "content": (
                            f"很好。现在请严格落实上面所有 P0/P1 返修清单，输出最终封版（9.5+ / 10）的完整、零截断单文件 "
                            f"Python 生成脚本（仅标准库 + numpy + Pillow，严格满足去 AI 7 阶手绘色簇与 RFC-0016 全部门禁）。"
                        ),
                    },
                    {"role": "assistant", "content": final_code},
                ]
                est = estimate_tokens_messages(msgs, 1)
                if est <= 13500:
                    dossiers.append({
                        "id": f"v2_pilot_multiturn_{slug}",
                        "library": "A",
                        "track": "track_f_v2",
                        "sample_kind": "multiturn_loop",
                        "sub_track": "track_f_pilot_2turn_critique_to_seal",
                        "source_model": "opus55-gemini-pilot-v5",
                        "asset_id": aid,
                        "stage": "multiturn_seal",
                        "images": [rel_img],
                        "messages": msgs,
                        "evidence": {
                            "astra_commentary": [],
                            "astra_summaries": [],
                            "after_images": [],
                            "audit_outputs": [],
                            "modified_files": [f"build_{slug}.py"],
                            "source_origin": f"pilot_assets/{slug}",
                        },
                        "pre_cot_tokens": est,
                    })
                    counts["pilot_multiturn"] += 1

    return dossiers, counts


def extract_codex_wildsbound_dossiers(
    manifest: Dict[str, Any],
    max_per_asset: int = 4,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """Rebuild Track B v2 from all 93 non-guardian Wildsbound Codex threads (zero truncation, before-code backfilled)."""
    dossiers: List[Dict[str, Any]] = []
    counts = Counter()
    per_asset_count = Counter()

    wb_threads = [
        t for t in manifest["threads"]
        if t["project"] == "Wildsbound" and t["category"] != "guardian"
    ]

    for tmeta in wb_threads:
        tdir = CODEX_EXPORT_ROOT / tmeta["rel_dir"]
        tid = tmeta["thread_id"]
        episodes = parse_codex_thread_turns(tdir, WB_ROOT)
        if not episodes:
            continue

        # Infer asset_id from title + turn texts + file paths
        hint_texts = [tmeta.get("title") or ""]
        for ep in episodes[:3]:
            hint_texts.append(ep["user_text"][:1000])
            hint_texts.extend(f["path"] for f in ep["files"])
        asset_id = infer_asset_id(hint_texts, fallback=f"wildsbound/{tid[:8]}")
        extra_dirs = [WB_ROOT / "assets_src" / asset_id] if "/" in asset_id and not asset_id.startswith("wildsbound/") else []

        # Collect candidate high-signal single-step surgical rework turns + multi-turn chain turns
        multiturn_steps: List[Dict[str, Any]] = []

        for ep_idx, ep in enumerate(episodes):
            u_raw = ep["user_text"]
            if not u_raw or len(u_raw) < 40:
                continue
            payload = build_grounded_rework_payload(ep, WB_ROOT, max_code_tokens=8200, extra_dirs=extra_dirs)
            if not payload:
                counts["wb_turn_no_clean_py"] += 1
                continue
            ctx_code_md, asst_code_md, mod_paths = payload

            # Chronological Before/After images: NEVER leak post-fix renders into the same turn's user prompt!
            before_abs = [ap for ap, ctx in ep["before_images"] if is_clean_render_image_lib_a(ap, ctx)][:2]
            after_abs = [ap for ap, ctx in ep["after_images"] if is_clean_render_image_lib_a(ap, ctx)][-2:]
            if not before_abs and ep_idx > 0:
                prev_tail = [ap for ap, ctx in episodes[ep_idx - 1]["after_images"] if is_clean_render_image_lib_a(ap, ctx)]
                if not prev_tail:
                    prev_tail = [ap for ap, ctx in episodes[ep_idx - 1]["before_images"] if is_clean_render_image_lib_a(ap, ctx)]
                before_abs = prev_tail[-2:]

            saved_before_rels: List[str] = []
            for ap in before_abs:
                rel = save_normalized_image_v2(ap, V2_IMAGES_DIR, max_edge=1024)
                if rel and rel not in saved_before_rels:
                    saved_before_rels.append(rel)

            saved_after_rels: List[str] = []
            for ap in after_abs:
                rel = save_normalized_image_v2(ap, V2_IMAGES_DIR, max_edge=1024)
                if rel and rel not in saved_after_rels and rel not in saved_before_rels:
                    saved_after_rels.append(rel)

            # Build grounded user prompt (ONLY pre-edit audit output; NEVER post-fix PASS receipts!)
            u_parts = [scrub_lib_a(u_raw)]
            if ctx_code_md:
                u_parts.append(scrub_lib_a(ctx_code_md))
            if ep["before_audits"]:
                aud_in = scrub_lib_a(ep["before_audits"][0][:2200]).rsplit("\n", 1)[0]
                if len(aud_in) >= 30:
                    u_parts.append("### 相关编译器 / 审计输出\n```text\n" + aud_in + "\n```")

            user_text_full = "\n\n".join(u_parts)
            # Build clean assistant output (zero truncation, zero eval(load, optional concise summary)
            asst_parts = [scrub_lib_a(asst_code_md)]
            if ep["final_answer"]:
                fa_clean = scrub_lib_a(ep["final_answer"])
                if len(fa_clean) <= 3500:
                    asst_parts.append("### 实施与验证总结\n" + fa_clean)
            asst_text_full = "\n\n".join(asst_parts)

            if find_leaks_lib_a(user_text_full) or find_leaks_lib_a(asst_text_full):
                counts["wb_turn_leak_dropped"] += 1
                continue

            if saved_before_rels:
                user_content: Any = [{"type": "image"} for _ in saved_before_rels] + [{"type": "text", "text": user_text_full}]
            else:
                user_content = user_text_full

            msgs = [
                {"role": "system", "content": SYSTEM_3D_MODELER},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": asst_text_full},
            ]
            est = estimate_tokens_messages(msgs, len(saved_before_rels))
            if est > 14400 or est < 260:
                counts["wb_turn_tok_out_of_bounds"] += 1
                continue

            step_obj = {
                "turn_idx": ep["turn_idx"],
                "user_content": user_content,
                "user_text": user_text_full,
                "asst_text": asst_text_full,
                "before_imgs": saved_before_rels,
                "after_imgs": saved_after_rels,
                "commentaries": [scrub_lib_a(c) for c in ep["commentaries"][:8]],
                "summaries": ep["summaries"][:12],
                "audit_outputs": [scrub_lib_a(a) for a in (ep["after_audits"] or ep["before_audits"])[-2:]],
                "mod_paths": mod_paths,
                "est_toks": est,
                "has_before_code": bool(ctx_code_md),
            }
            multiturn_steps.append(step_obj)

        if not multiturn_steps:
            continue

        # 1. Emit 1 compressed 2–3 turn closed-loop multi-turn dossier if thread has >= 2 clean steps
        if len(multiturn_steps) >= 2:
            # Select 2..3 consecutive steps that fit together within 13,200 pre-CoT tokens
            chosen_chain: List[Dict[str, Any]] = []
            chain_toks = estimate_tokens_text(SYSTEM_3D_MODELER) + 20
            chain_imgs: List[str] = []
            for st in multiturn_steps:
                # Cap images across multi-turn to max 4
                step_imgs = st["before_imgs"][:2] if len(chain_imgs) + len(st["before_imgs"][:2]) <= 4 else []
                u_c = ([{"type": "image"} for _ in step_imgs] + [{"type": "text", "text": st["user_text"]}]) if step_imgs else st["user_text"]
                step_cost = estimate_tokens_text(st["user_text"]) + estimate_tokens_text(st["asst_text"]) + 400 * len(step_imgs) + 20
                if chain_toks + step_cost <= 12800 and len(chosen_chain) < 3:
                    chosen_chain.append({**st, "_mt_user_content": u_c, "_mt_imgs": step_imgs})
                    chain_toks += step_cost
                    chain_imgs.extend(step_imgs)
            if len(chosen_chain) >= 2 and per_asset_count[asset_id] < max_per_asset:
                mt_msgs: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_3D_MODELER}]
                ev_comm: List[str] = []
                ev_summ: List[str] = []
                ev_after: List[str] = []
                ev_aud: List[str] = []
                ev_files: List[str] = []
                for cst in chosen_chain:
                    mt_msgs.append({"role": "user", "content": cst["_mt_user_content"]})
                    mt_msgs.append({"role": "assistant", "content": cst["asst_text"]})
                    ev_comm.extend(cst["commentaries"][:4])
                    ev_summ.extend(cst["summaries"][:6])
                    ev_after.extend(cst["after_imgs"][:1])
                    ev_aud.extend(cst["audit_outputs"][:1])
                    ev_files.extend(cst["mod_paths"])
                dossiers.append({
                    "id": f"v2_tb_mt_{tid[:12]}",
                    "library": "A",
                    "track": "track_b_v2",
                    "sample_kind": "multiturn_loop",
                    "sub_track": f"track_b_v2_multiturn_{len(chosen_chain)}t",
                    "source_model": "gpt-6.3-astra",
                    "asset_id": asset_id,
                    "stage": "multiturn",
                    "images": chain_imgs,
                    "messages": mt_msgs,
                    "evidence": {
                        "astra_commentary": ev_comm[:10],
                        "astra_summaries": ev_summ[:14],
                        "after_images": ev_after[:3],
                        "audit_outputs": ev_aud[:3],
                        "modified_files": sorted(set(ev_files)),
                        "source_origin": f"codex_wb/{tid[:8]}",
                    },
                    "pre_cot_tokens": estimate_tokens_messages(mt_msgs, len(chain_imgs)),
                })
                per_asset_count[asset_id] += 1
                counts["track_b_v2_multiturn"] += 1

        # 2. Emit single-step grounded surgical rework / standalone script dossiers (prioritizing multimodal & before-code!)
        multiturn_steps.sort(
            key=lambda s: (
                int(len(s["before_imgs"]) > 0),
                int(s["has_before_code"]),
                int(len(s["commentaries"]) > 0),
                len(s["audit_outputs"]),
            ),
            reverse=True,
        )
        for st in multiturn_steps:
            if per_asset_count[asset_id] >= max_per_asset:
                counts["wb_capped_per_asset"] += 1
                break
            kind = "surgical_rework" if (st["has_before_code"] or st["before_imgs"]) else "text_to_3d"
            msgs = [
                {"role": "system", "content": SYSTEM_3D_MODELER},
                {"role": "user", "content": st["user_content"]},
                {"role": "assistant", "content": st["asst_text"]},
            ]
            dossiers.append({
                "id": f"v2_tb_{tid[:12]}_t{st['turn_idx']:02d}",
                "library": "A",
                "track": "track_b_v2",
                "sample_kind": kind,
                "sub_track": f"track_b_v2_{kind}",
                "source_model": "gpt-6.3-astra",
                "asset_id": asset_id,
                "stage": "rework" if kind == "surgical_rework" else "build",
                "images": st["before_imgs"],
                "messages": msgs,
                "evidence": {
                    "astra_commentary": st["commentaries"][:6],
                    "astra_summaries": st["summaries"][:10],
                    "after_images": st["after_imgs"][:2],
                    "audit_outputs": st["audit_outputs"][:2],
                    "modified_files": st["mod_paths"],
                    "source_origin": f"codex_wb/{tid[:8]}",
                },
                "pre_cot_tokens": st["est_toks"],
            })
            per_asset_count[asset_id] += 1
            counts[f"track_b_v2_{kind}"] += 1

    return dossiers, counts


def is_tass_turn_3d(tid: str, ep: Dict[str, Any]) -> bool:
    if tid in TASS_3D_THREAD_IDS:
        return True
    if tid != TASS_MIXED_THREAD_ID:
        return False
    blob = (ep["user_text"] + " " + " ".join(f["path"] for f in ep["files"]) + " " + ep["final_answer"]).lower()
    hits = sum(1 for k in TASS_3D_TURN_KEYWORDS if k in blob)
    # Exclude pure plugin/skill installation or pure Vel3 linguistics turns
    if "mcp-for-blender.com" in blob or "plugin_management" in blob or "vel3" in blob:
        return False
    return hits >= 3


def extract_codex_tass_dual_dossiers(
    manifest: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Counter]:
    """Route Tass 103 non-guardian threads into Library A (Track G 3D) vs Library B (Personal Workflow)."""
    lib_a: List[Dict[str, Any]] = []
    lib_b: List[Dict[str, Any]] = []
    counts = Counter()

    tass_threads = [
        t for t in manifest["threads"]
        if t["project"] == "Tass" and t["category"] != "guardian" and t["sqlite_items"] > 0
    ]

    for tmeta in tass_threads:
        tdir = CODEX_EXPORT_ROOT / tmeta["rel_dir"]
        tid = tmeta["thread_id"]
        title = tmeta.get("title") or tid[:8]
        is_subagent = tmeta["category"] == "subagents"
        episodes = parse_codex_thread_turns(tdir, TASS_ROOT)
        if not episodes:
            continue

        # Infer scene slug for Tass 3D threads
        t_low = title.lower()
        if "冥海" in title or "nethersea" in t_low:
            tass_asset = "tass_scene/wyveria_nethersea"
        elif "zoh shia" in t_low or "暴蚀" in title:
            tass_asset = "tass_character/zoh_shia_corrupted"
        elif "zapped" in t_low or "超现实封面" in title:
            tass_asset = "tass_scene/zapped_angel_cover"
        elif "主视觉" in title or "krita" in t_low:
            tass_asset = "tass_art/krita_hero_illustration"
        elif "构成主义" in title or "海报" in title:
            tass_asset = "tass_art/wyveria_constructivist_posters"
        elif "vel3" in t_low:
            tass_asset = "tass_world/vel3_language_system"
        else:
            tass_asset = f"tass_workflow/{tid[:8]}"

        tass_3d_added = 0
        for ep in episodes:
            u_raw = ep["user_text"]
            fa_raw = ep["final_answer"]
            if not u_raw or len(u_raw) < 35:
                continue

            # Route 1: Tass 3D sculpting / Blender / Blockbench scenes -> Library A (Track G Tass 3D)
            tass_extra = [
                TASS_ROOT / "Wyveria_NetherSea",
                TASS_ROOT / "ZappedAngel_Wyveria",
                TASS_ROOT / "Tass_Corrupted_MC_V2",
                TASS_ROOT / "DreamEclipse",
            ]
            if not is_subagent and is_tass_turn_3d(tid, ep) and tass_3d_added < 12:
                payload = build_grounded_rework_payload(ep, TASS_ROOT, max_code_tokens=8200, extra_dirs=tass_extra)
                if payload:
                    ctx_code_md, asst_code_md, mod_paths = payload
                    before_tass = [ap for ap, ctx in ep["before_images"] if is_clean_render_image_lib_a(ap, ctx)][:2]
                    after_tass = [ap for ap, ctx in ep["after_images"] if is_clean_render_image_lib_a(ap, ctx)][-2:]
                    saved_imgs: List[str] = []
                    for ap in before_tass:
                        rel = save_normalized_image_v2(ap, V2_IMAGES_DIR, max_edge=1024)
                        if rel and rel not in saved_imgs:
                            saved_imgs.append(rel)
                    after_imgs: List[str] = []
                    for ap in after_tass:
                        rel = save_normalized_image_v2(ap, V2_IMAGES_DIR, max_edge=1024)
                        if rel and rel not in saved_imgs and rel not in after_imgs:
                            after_imgs.append(rel)

                    u_parts = [scrub_lib_a(u_raw)]
                    if ctx_code_md:
                        u_parts.append(scrub_lib_a(ctx_code_md))
                    if ep["before_audits"]:
                        aud_in = scrub_lib_a(ep["before_audits"][0][:2000]).rsplit("\n", 1)[0]
                        if len(aud_in) >= 30:
                            u_parts.append("### 验证与渲染输出\n```text\n" + aud_in + "\n```")
                    u_full = "\n\n".join(u_parts)
                    a_parts = [scrub_lib_a(asst_code_md)]
                    if fa_raw and len(fa_raw) <= 3500:
                        a_parts.append("### 实施总结\n" + scrub_lib_a(fa_raw))
                    a_full = "\n\n".join(a_parts)

                    if not find_leaks_lib_a(u_full) and not find_leaks_lib_a(a_full):
                        uc: Any = ([{"type": "image"} for _ in saved_imgs] + [{"type": "text", "text": u_full}]) if saved_imgs else u_full
                        msgs = [
                            {"role": "system", "content": SYSTEM_SCENE_LOOKDEV},
                            {"role": "user", "content": uc},
                            {"role": "assistant", "content": a_full},
                        ]
                        est = estimate_tokens_messages(msgs, len(saved_imgs))
                        if 300 <= est <= 14400:
                            lib_a.append({
                                "id": f"v2_tg_tass3d_{tid[:10]}_t{ep['turn_idx']:02d}",
                                "library": "A",
                                "track": "track_g_v2",
                                "sample_kind": "surgical_rework" if ctx_code_md else "text_to_3d",
                                "sub_track": "track_g_tass_3d_scene",
                                "source_model": "gpt-6.3-astra",
                                "asset_id": tass_asset,
                                "stage": "scene_sculpt",
                                "images": saved_imgs,
                                "messages": msgs,
                                "evidence": {
                                    "astra_commentary": [scrub_lib_a(c) for c in ep["commentaries"][:6]],
                                    "astra_summaries": ep["summaries"][:10],
                                    "after_images": after_imgs,
                                    "audit_outputs": [scrub_lib_a(a) for a in (ep["after_audits"] or ep["before_audits"])[-2:]],
                                    "modified_files": mod_paths,
                                    "source_origin": f"codex_tass/{tid[:8]}",
                                },
                                "pre_cot_tokens": est,
                            })
                            tass_3d_added += 1
                            counts["lib_a_tass_3d"] += 1
                            continue

            # Route 2: Non-3D Tass personal creative / Vel3 / Krita / Poster / Skills / Subagent design reviews -> Library B
            # Require substantive final_answer or valid written code
            if not fa_raw or len(fa_raw) < 180:
                continue
            # Skip tiny subagent boilerplate unless rich (>= 500 chars)
            if is_subagent and len(fa_raw) < 500:
                continue

            u_clean = scrub_lib_b(u_raw)
            a_clean = scrub_lib_b(fa_raw)
            # Include concise file artifacts if code/docs were produced (zero truncation!)
            extra_artifacts = []
            for pf in ep["files"][:1]:
                if len(pf["after"]) <= 6000 and pf["path"].endswith((".py", ".md", ".svg", ".json")):
                    ext = Path(pf["path"]).suffix.lstrip(".")
                    lang = "python" if ext == "py" else ("markdown" if ext == "md" else ext)
                    extra_artifacts.append(f"### 产出文件 `{pf['path']}`\n```{lang}\n{scrub_lib_b(pf['after'].strip())}\n```")
            if extra_artifacts:
                a_clean = a_clean + "\n\n" + "\n\n".join(extra_artifacts)

            if find_leaks_lib_b(u_clean) or find_leaks_lib_b(a_clean):
                counts["lib_b_secret_dropped"] += 1
                continue

            # Save up to 2 local images (for Library B, Tass own art/renders are kept!)
            saved_b_imgs: List[str] = []
            for ap, _ctx in ep["images"][:2]:
                if ap.is_file():
                    rel = save_normalized_image_v2(ap, PERSONAL_IMAGES_DIR, max_edge=1024)
                    if rel and rel not in saved_b_imgs:
                        saved_b_imgs.append(rel)

            uc_b: Any = ([{"type": "image"} for _ in saved_b_imgs] + [{"type": "text", "text": u_clean}]) if saved_b_imgs else u_clean
            msgs_b = [
                {"role": "system", "content": SYSTEM_PERSONAL_ASSISTANT},
                {"role": "user", "content": uc_b},
                {"role": "assistant", "content": a_clean},
            ]
            est_b = estimate_tokens_messages(msgs_b, len(saved_b_imgs))
            if est_b > 14400 or est_b < 160:
                counts["lib_b_tok_out_of_bounds"] += 1
                continue

            lib_b.append({
                "id": f"v2_pers_{tid[:10]}_t{ep['turn_idx']:02d}",
                "library": "B",
                "track": "personal_workflow",
                "sample_kind": "personal_subagent" if is_subagent else "personal_workflow",
                "sub_track": tass_asset,
                "source_model": "gpt-6.3-astra",
                "asset_id": tass_asset,
                "stage": "subagent" if is_subagent else "main",
                "thread_title": title,
                "images": saved_b_imgs,
                "messages": msgs_b,
                "evidence": {
                    "astra_commentary": [scrub_lib_b(c) for c in ep["commentaries"][:6]],
                    "astra_summaries": ep["summaries"][:10],
                    "after_images": [],
                    "audit_outputs": [scrub_lib_b(a) for a in ep["audit_outputs"][-1:]],
                    "modified_files": [f["path"] for f in ep["files"][:4]],
                    "source_origin": f"codex_tass/{tid[:8]}",
                },
                "pre_cot_tokens": est_b,
            })
            counts["lib_b_personal"] += 1

    return lib_a, lib_b, counts


def extract_track_g_playbook_dossiers() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Counter]:
    """Extract Library B Three-Scenes retrospective dossiers (Track G SFT scenes now ingested directly from track_g_sft_scenes.jsonl)."""
    retro_path = TASS_ROOT / "docs/RETROSPECTIVE_THREE_SCENES_20261230.md"
    lib_a: List[Dict[str, Any]] = []
    lib_b: List[Dict[str, Any]] = []
    counts = Counter()

    if retro_path.is_file():
        rtxt = scrub_lib_b(retro_path.read_text(encoding="utf-8", errors="replace"))
        # Split into 3 section-level retrospective dossiers for Library B personal knowledge archive
        sections = re.split(r"\n(?=## [二三四]、)", rtxt)
        for idx, sec in enumerate(sections[1:4], 1):
            hdr = sec.splitlines()[0].lstrip("# ").strip()
            sec_body = sec.strip()
            if len(sec_body) > 14000:
                sec_body = sec_body[:14000].rsplit("\n", 1)[0]
            msgs_b = [
                {"role": "system", "content": SYSTEM_PERSONAL_ASSISTANT},
                {"role": "user", "content": f"请对 Tass 个人作品集中的「{hdr}」进行完整的像素级与工程源码跨版本技术美术复盘，提炼关键演进节点、量化实测结果与可复用避坑经验。"},
                {"role": "assistant", "content": sec_body},
            ]
            lib_b.append({
                "id": f"v2_pers_retro_sec{idx}",
                "library": "B",
                "track": "personal_workflow",
                "sample_kind": "personal_retrospective",
                "sub_track": "tass_scene_retrospective",
                "source_model": "tass_retrospective_20261230",
                "asset_id": f"tass_retro/sec_{idx}",
                "thread_title": hdr,
                "stage": "retrospective",
                "images": [],
                "messages": msgs_b,
                "evidence": {
                    "astra_commentary": [],
                    "astra_summaries": [],
                    "after_images": [],
                    "audit_outputs": [],
                    "modified_files": ["RETROSPECTIVE_THREE_SCENES_20261230.md"],
                    "source_origin": "tass_docs",
                },
                "pre_cot_tokens": estimate_tokens_messages(msgs_b, 0),
            })
            counts["lib_b_retrospective"] += 1

    return lib_a, lib_b, counts


def main() -> None:
    V2_WORK_DIR.mkdir(parents=True, exist_ok=True)
    V2_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    PERSONAL_WORK_DIR.mkdir(parents=True, exist_ok=True)
    PERSONAL_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((CODEX_EXPORT_ROOT / "manifest.json").read_text(encoding="utf-8"))

    print("[ETL 1/4] Ingesting existing verified Tracks A, C, D, E, F...")
    d_exist, c_exist = extract_existing_tracks_dossiers()

    print("[ETL 2/4] Ingesting Battle v4, DeepSeek 9.5/10, Kimi 8.9/10 & Pilot v5 Multi-turn chains...")
    d_battle, c_battle = extract_battle_and_swarm_dossiers()

    print("[ETL 3/4] Rebuilding Track B v2 from all 93 Wildsbound Codex sessions (zero truncation + before-code)...")
    d_wb, c_wb = extract_codex_wildsbound_dossiers(manifest, max_per_asset=6)

    print("[ETL 4/4] Routing Tass 103 Codex threads + Three-Scenes Playbook into Dual Libraries (A: Track G, B: Personal)...")
    d_tass_a, d_tass_b, c_tass = extract_codex_tass_dual_dossiers(manifest)
    d_tg_a, d_tg_b, c_tg = extract_track_g_playbook_dossiers()

    all_lib_a = d_exist + d_battle + d_wb + d_tass_a + d_tg_a
    all_lib_b = d_tass_b + d_tg_b

    # Deduplicate by id + content hash
    def dedup(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen_id = set()
        seen_h = set()
        out = []
        for r in rows:
            rid = r["id"]
            if rid in seen_id:
                continue
            asst_txt = make_clean_text_blocks(r["messages"][-1])
            user_txt = make_clean_text_blocks(r["messages"][1])
            ch = hashlib.sha256((r["asset_id"] + "|" + user_txt[:400] + "|" + asst_txt[:400]).encode()).hexdigest()
            if ch in seen_h:
                continue
            seen_id.add(rid)
            seen_h.add(ch)
            out.append(r)
        return out

    all_lib_a = dedup(all_lib_a)
    all_lib_b = dedup(all_lib_b)

    # Hard 100% disk-existence assertion for EVERY referenced input & after image!
    missing_a = [
        (r["id"], im)
        for r in all_lib_a
        for im in (r.get("images") or []) + ((r.get("evidence") or {}).get("after_images") or [])
        if not (DS_ROOT / "data" / im).is_file()
    ]
    missing_b = [
        (r["id"], im)
        for r in all_lib_b
        for im in (r.get("images") or [])
        if not (PERSONAL_OUT_ROOT / im).is_file()
    ]
    if missing_a or missing_b:
        raise RuntimeError(f"FATAL missing images after ETL: A={len(missing_a)} ({missing_a[:5]}), B={len(missing_b)} ({missing_b[:5]})")

    out_a = V2_WORK_DIR / "dossiers_mc3d.jsonl"
    out_b = PERSONAL_WORK_DIR / "dossiers_personal.jsonl"
    for p, rows in ((out_a, all_lib_a), (out_b, all_lib_b)):
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        toks = sorted(r["pre_cot_tokens"] for r in rows)
        n = len(toks)
        return {
            "total": n,
            "multimodal": sum(1 for r in rows if r.get("images")),
            "text_only": sum(1 for r in rows if not r.get("images")),
            "multiturn": sum(1 for r in rows if sum(1 for m in r["messages"] if m["role"] == "assistant") > 1),
            "unique_assets": len({r["asset_id"] for r in rows}),
            "by_track": dict(Counter(r["track"] for r in rows).most_common()),
            "by_kind": dict(Counter(r["sample_kind"] for r in rows).most_common()),
            "pre_cot_tokens_min_p50_p90_max": [toks[0], toks[n // 2], toks[min(n - 1, int(n * 0.9))], toks[-1]] if n else [],
        }

    report = {
        "library_a_mc3d": summarize(all_lib_a),
        "library_b_personal": summarize(all_lib_b),
        "stage_counters": {
            "existing_tracks": dict(c_exist),
            "battle_and_pilot": dict(c_battle),
            "codex_wildsbound": dict(c_wb),
            "codex_tass": dict(c_tass),
            "track_g_playbook": dict(c_tg),
        },
        "outputs": {
            "dossiers_mc3d": str(out_a),
            "dossiers_personal": str(out_b),
        },
    }
    rep_path = V2_WORK_DIR / "etl_inventory_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== ETL INVENTORY REPORT ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
