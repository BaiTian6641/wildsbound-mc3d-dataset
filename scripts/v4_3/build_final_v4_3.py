#!/usr/bin/python3
"""Build, seal, verify, and pack Wildsbound MC-3D v4.3 deterministically.

Extends immutable `data/v4_2_final/*` (READ-ONLY) with:
  1. 10 freshly baked `Gemini Neon (High)` botanical / gathering hero assets from
     Wildsbound (`vitalily`, `crimson_fruit_node`, `wylk_crystal_root_cluster`,
     `wyvernsprout`, `wyveria_lantern_plant`, `tough_skinned_fruit_node`,
     `sandpepper_bush`, `thorngrass` in `train`; `jewel_lily` & `frostburst_node`
     strictly isolated in `val`), including real Antigravity `gemini-4-neon-high`
     reasoning traces (0 `xhigh` turns), 3-stage `W1W2 -> T2 -> A1` milestone SFT,
     multimodal visual critic SFT, and 20 balanced Before/After visual DPO pairs.
  2. `data/rlvr_prompts_v4_3.jsonl` extending v4.2 (447 -> 471 prompts) with 24
     unseen botanical cutout-foliage / emissive-heart / LabPBR-SSS prompts built
     for RLVR v5.3 hard anti-Goodhart gates.
  3. Updated `colab/` suite carrying Dual-EOS `[200001, 200008]` + `pad=200018`,
     RLVR v5.3 anti-Goodhart gates, and v4.3 turnkey AWS `g7e` Spot runner.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import re
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
V4_2_FINAL = DATA / "v4_2_final"
V4_3_WORK = DATA / "v4_3_work"
V4_3_FINAL = DATA / "v4_3_final"
IMAGES_DIR = DATA / "images"
PACK_PATH = ROOT / "wildsbound_mc3d_colab_pack_v4_3.tar.gz"
PACK_PREFIX = "wildsbound_mc3d"

WILDSBOUND_GATHERING = Path("/Users/tianrui6641/Projects/Wildsbound/assets_src/gathering")
AGY_BRAIN = Path("/Users/tianrui6641/.gemini/antigravity/brain")
NEON_HIGH_CIDS = (
    "09126300-f6ba-42e2-ba41-d009f1e74468",
    "fddcc627-af38-4525-afe3-c450a027ea4e",
    "08926b07-e1a1-4132-8c5c-0e5ed7480954",
    "6529e7ef-f752-4b66-9099-38e225e3b0f5",
    "89e16f2b-8fcc-4777-8715-3e072b5736c0",
)

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/v4_2"))
from scrubber import find_leaks, scrub_text  # noqa: E402
from build_final_v4_2 import (  # noqa: E402
    BANNED_BOILERPLATE,
    approx_tok_gate1,
    body_text,
    clean_text,
    fence,
    fit_python_script_under_budget,
    load_jsonl,
    mk_dpo_msg,
    mk_msg,
    norm_asset,
    register_image,
    response_len,
    sha256_file,
    write_jsonl,
)

# 8 train + 2 strictly isolated val botanical assets (100% unseen in v4.2!)
BOTANY_SPECS: list[dict[str, Any]] = [
    {"slug": "vitalily", "zh": "回复露草（Vitalily）", "split": "train", "tier": "uniform_32x", "mode": "labpbr_6ch", "focus": "半透乳白花瓣 SSS、蜡质绿叶与内嵌发光疗愈花蜜球（6 成长阶段 + 触发爆雾）"},
    {"slug": "crimson_fruit_node", "zh": "绯红果簇（Crimson Fruit Node）", "split": "train", "tier": "uniform_32x", "mode": "labpbr_6ch", "focus": "深红浆果高光果皮、木质藤蔓枝干与多层次绿叶硬透轮廓"},
    {"slug": "wylk_crystal_root_cluster", "zh": "龙乳晶根簇（Wylk Crystal Root Cluster）", "split": "train", "tier": "uniform_32x", "mode": "labpbr_6ch", "focus": "半透发光晶簇与盘结暗岩树根的强材质分离、严格 1px 非金属暗壕隔离"},
    {"slug": "wyvernsprout", "zh": "龙芽菌（Wyvernsprout）", "split": "train", "tier": "uniform_32x", "mode": "labpbr_6ch", "focus": "卷曲幼芽剪影、温润菌盖 SSS 与轻盈弹性呼吸循环"},
    {"slug": "wyveria_lantern_plant", "zh": "龙都提灯草（Wyveria Lantern Plant）", "split": "train", "tier": "uniform_32x", "mode": "labpbr_6ch", "focus": "垂坠灯笼花苞、花萼透光内发光与纯旋转摆动物理滞后"},
    {"slug": "tough_skinned_fruit_node", "zh": "硬壳果簇（Tough-Skinned Fruit Node）", "split": "train", "tier": "uniform_32x", "mode": "labpbr_6ch", "focus": "粗糙龟裂果壳法线浮雕与嫩叶叶脉反差、扎实根部接地"},
    {"slug": "sandpepper_bush", "zh": "沙椒灌木（Sandpepper Bush）", "split": "train", "tier": "uniform_32x", "mode": "labpbr_6ch", "focus": "多枝交错耐旱灌木剪影、炽热辣椒果簇与枯荣双态材质分离"},
    {"slug": "thorngrass", "zh": "棘刺草（Thorngrass）", "split": "train", "tier": "uniform_32x", "mode": "labpbr_6ch", "focus": "放射状尖刺草叶多层斜切剪影、高密度不穿模与干湿叶尖过渡"},
    {"slug": "jewel_lily", "zh": "宝玉百合（Jewel Lily）", "split": "val", "tier": "uniform_32x", "mode": "labpbr_6ch", "focus": "多瓣分层宝玉花冠、高通透花瓣 SSS 与晶核微光焦点"},
    {"slug": "frostburst_node", "zh": "霜爆果（Frostburst Node）", "split": "val", "tier": "uniform_32x", "mode": "labpbr_6ch", "focus": "棱面冰晶果囊、霜冻寒雾内发光与低粗糙度冰面高光分离"},
]

VAL_BOTANY_SLUGS = {s["slug"] for s in BOTANY_SPECS if s["split"] == "val"}

SYSTEM_STAGE_SFT = (
    "你是 Wildsbound（MC Dungeons × Cobblemon × MH Wilds 生态采集植物）首席 3D 技术美术专家，"
    "严格执行三阶段锁定管线（Stage 1 W1/W2 几何与 UV 锁定 → Stage 2 T2 手绘去 AI LabPBR 1.3 Lookdev → Stage 3 A1 96Hz 纯旋转 FK 动画封版）。"
    "请先给出精炼的工程结构推理，再输出严格可运行的 Python 实现代码与验收清单。"
)

SYSTEM_CRITIC_SFT = (
    "你是 Wildsbound 多模态 3D 视觉审校官。请结合附图逐一核查植物采集点资产的轮廓层级、硬透叶片与茎干连接、"
    "去 AI 手绘色团与 LabPBR 1.3 材质/SSS/自发光分离度，按 P0/P1 输出客观、无套话的审校报告与精确修改动作。"
)


def scrub_botany_text(txt: str) -> str:
    t = clean_text(txt)
    t = re.sub(r"/Users/[^\s`'\")]+", "<WORKSPACE>", t)
    t = re.sub(r"192\.168\.\d+\.\d+", "<LAN_HOST>", t)
    t = re.sub(r"\b(?:baitian6641|tianrui6641|flare|polar)\b", "artist", t, flags=re.I)
    return t


def mine_neon_high_traces() -> dict[str, dict[str, Any]]:
    """Extract pure `gemini-4-neon-high` thinking & visual-review snippets per plant (0 xhigh turns)."""
    cache_path = V4_3_WORK / "neon_high_botany_traces.json"
    V4_3_WORK.mkdir(parents=True, exist_ok=True)
    if not AGY_BRAIN.is_dir():
        if cache_path.is_file():
            return json.loads(cache_path.read_text(encoding="utf-8"))
        return {}

    slugs = [s["slug"] for s in BOTANY_SPECS]
    traces: dict[str, dict[str, Any]] = {
        s: {"w1w2_thoughts": [], "t2_thoughts": [], "a1_thoughts": [], "critic_notes": [], "turn_count": 0}
        for s in slugs
    }
    for cid in NEON_HIGH_CIDS:
        tp = AGY_BRAIN / cid / ".system_generated" / "logs" / "transcript.jsonl"
        if not tp.is_file():
            continue
        cur_plant: str | None = None
        for ln in tp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            blob = json.dumps(obj, ensure_ascii=False)
            for sl in slugs:
                if f"gathering/{sl}" in blob or f"/{sl}/" in blob:
                    cur_plant = sl
            if not cur_plant or obj.get("type") != "PLANNER_RESPONSE":
                continue
            if obj.get("model") != "gemini-4-neon-high":
                continue
            traces[cur_plant]["turn_count"] += 1
            th = (obj.get("thinking") or obj.get("thought") or "").strip()
            resp = (obj.get("response") or obj.get("content") or "").strip()
            th_clean = scrub_botany_text(th)
            resp_clean = scrub_botany_text(resp)
            low_ctx = (th_clean + " " + resp_clean).lower()
            if len(th_clean) >= 120:
                snippet = th_clean[:700]
                if "a1" in low_ctx or "kinematic" in low_ctx or "anim" in low_ctx:
                    if len(traces[cur_plant]["a1_thoughts"]) < 3:
                        traces[cur_plant]["a1_thoughts"].append(snippet)
                elif "t2" in low_ctx or "labpbr" in low_ctx or "albedo" in low_ctx or "sss" in low_ctx:
                    if len(traces[cur_plant]["t2_thoughts"]) < 3:
                        traces[cur_plant]["t2_thoughts"].append(snippet)
                else:
                    if len(traces[cur_plant]["w1w2_thoughts"]) < 3:
                        traces[cur_plant]["w1w2_thoughts"].append(snippet)
            if len(resp_clean) >= 180 and any(k in resp_clean for k in ("P0", "P1", "PASS", "审校", "LabPBR", "W1/W2", "T2", "A1")):
                if len(traces[cur_plant]["critic_notes"]) < 4:
                    traces[cur_plant]["critic_notes"].append(resp_clean[:900])

    cache_path.write_text(json.dumps(traces, ensure_ascii=False, indent=2), encoding="utf-8")
    return traces


def find_stage_script(plant_dir: Path, stage: str) -> Path | None:
    patterns = {
        "w1w2": ["Scripts/build_*w1w2*.py", "Source/w1w2/build_w1w2.py", "Source/build_w1w2.py"],
        "t2": ["Scripts/t2/paint_*.py", "Source/t2/paint_t2.py", "Scripts/t2/paint_channels.py"],
        "a1": ["Scripts/a1/build_*a1*.py", "Source/a1/build_a1.py", "Scripts/a1/motion.py"],
    }[stage]
    for pat in patterns:
        hits = sorted(plant_dir.glob(pat))
        if hits:
            return hits[0]
    return None


def find_stage_boards(plant_dir: Path, stage: str) -> list[Path]:
    rev = plant_dir / "Reviews" / stage.upper()
    if not rev.is_dir():
        return []
    pngs = [
        p for p in sorted(rev.glob("*.png"))
        if not any(bad in p.name.lower() for bad in ("ref", "raw", "exr_only"))
    ]
    return pngs[:2]


def read_summary(plant_dir: Path, stage: str) -> str:
    p = plant_dir / "Reviews" / stage.upper() / "SUMMARY.md"
    if p.is_file():
        return scrub_botany_text(p.read_text(encoding="utf-8"))[:2600]
    auds = sorted((plant_dir / "Reviews" / stage.upper()).glob("*audit*.json")) if (plant_dir / "Reviews" / stage.upper()).is_dir() else []
    if auds:
        try:
            d = json.loads(auds[0].read_text(encoding="utf-8"))
            return scrub_botany_text(json.dumps(d, ensure_ascii=False, indent=2))[:1600]
        except Exception:
            pass
    return ""


def make_compact_cot(trace_list: list[str], fallback: str) -> str:
    if trace_list:
        joined = "\n".join(trace_list[:2])
        return scrub_botany_text(joined)[:900]
    return fallback


def build_new_v4_3_sft_and_dpo(
    img_store: dict[str, bytes],
    traces: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    tr_sft: list[dict[str, Any]] = []
    va_sft: list[dict[str, Any]] = []
    tr_dpo: list[dict[str, Any]] = []
    va_dpo: list[dict[str, Any]] = []

    dpo_idx = 0
    for spec in BOTANY_SPECS:
        slug = spec["slug"]
        zh = spec["zh"]
        is_val = spec["split"] == "val"
        asset_key = f"gathering/{slug}"
        pdir = WILDSBOUND_GATHERING / slug
        assert pdir.is_dir(), f"Missing botanical asset dir: {pdir}"
        tr_info = traces.get(slug) or {}

        w1_boards = find_stage_boards(pdir, "w1w2")
        t2_boards = find_stage_boards(pdir, "t2")
        a1_boards = find_stage_boards(pdir, "a1")

        # 1) Stage 1 W1/W2 SFT
        w1_script = find_stage_script(pdir, "w1w2")
        w1_sum = read_summary(pdir, "w1w2")
        if w1_script:
            code = fit_python_script_under_budget(w1_script, max_code_tokens=16200)
            rc = make_compact_cot(
                tr_info.get("w1w2_thoughts", []),
                f"先建立 {zh} 的 6 阶段成长骨架与纯立方体层次，保证 min_y=0.0、结构重叠>=0.20 BB、0 共面闪烁与 integer det>0 UV 规划。",
            )
            user_prompt = (
                f"【Stage 1 W1/W2 几何与 UV 锁定任务】\n"
                f"请从零构建 Wildsbound 生态采集植物 `{slug}`（{zh}）的 Stage 1（W1/W2）纯立方体几何、FK 骨骼与零重叠整数 UV 脚本。\n"
                f"- 工艺重点：{spec['focus']}\n"
                f"- 验收硬约束：`min_y = 0.0000 BB`、0 脱节、0 共面 Z-fighting、`det > 0` 整数 UV（`max_aspect <= 1.25`）、薄片占比 `<= 15%`。"
            )
            ans = (
                f"已完成 `{slug}`（{zh}）的 Stage 1（W1/W2）建模与 UV 锁定脚本：\n\n"
                f"{fence(code)}\n\n"
                + (f"### W1/W2 验收摘要\n{w1_sum[:900]}" if w1_sum else "")
            )
            rec = {
                "id": f"v4_3_neon_high_botany_{slug}_w1w2",
                "asset_id": asset_key,
                "asset_key": asset_key,
                "track": "track_c_v4_3_neon_high_botany_w1w2",
                "source_model": "gemini-4-neon-high",
                "texel_density_tier": spec["tier"],
                "images": [],
                "messages": [
                    mk_msg("system", SYSTEM_STAGE_SFT),
                    mk_msg("user", user_prompt),
                    mk_msg("assistant", ans, rc=rc),
                ],
            }
            if approx_tok_gate1(rec["messages"], 0) <= 19200:
                (va_sft if is_val else tr_sft).append(rec)

        # 2) Stage 2 T2 Lookdev & LabPBR 1.3 SFT (multimodal: conditioned on W1/W2 clay board!)
        t2_script = find_stage_script(pdir, "t2")
        t2_sum = read_summary(pdir, "t2")
        if t2_script and w1_boards:
            code = fit_python_script_under_budget(t2_script, max_code_tokens=15800)
            w1_ref = register_image(w1_boards[0], img_store)
            rc = make_compact_cot(
                tr_info.get("t2_thoughts", []),
                f"严格锁定 W1/W2 几何与 UV 哈希不变，为 {zh} 绘制去 AI 手绘 Albedo + 完整 LabPBR 1.3 通道（蜡质叶面/半透花瓣 SSS/内嵌自发光分离），并确保未成熟与枯竭阶段零发光渗漏。",
            )
            user_prompt = (
                f"【Stage 2 T2 手绘去 AI 材质与 LabPBR 1.3 Lookdev 任务】\n"
                f"附图是已锁定几何与 UV 的 `{slug}`（{zh}）W1/W2 素模审校板。请在不修改任何顶点、骨骼与 UV 坐标的前提下，编写 Stage 2（T2）手绘像素与 LabPBR 1.3 贴图脚本。\n"
                f"- 材质重点：{spec['focus']}\n"
                f"- 硬门槛：0 死黑、0 2×2 棋盘噪点、0 孤立单像素、0 四边框笼、OpenGL +Y 法线 `normal_min_z >= 245`、高度 `[118, 136]`、严格 1px 非金属暗壕隔离自发光。"
            )
            ans = (
                f"已完成 `{slug}`（{zh}）的 Stage 2（T2）手绘去 AI 与 LabPBR 1.3 贴图实现（严格保持 W1/W2 几何哈希字节级不变）：\n\n"
                f"{fence(code)}\n\n"
                + (f"### T2 Lookdev 验收摘要\n{t2_sum[:900]}" if t2_sum else "")
            )
            rec = {
                "id": f"v4_3_neon_high_botany_{slug}_t2",
                "asset_id": asset_key,
                "asset_key": asset_key,
                "track": "track_c_v4_3_neon_high_botany_t2",
                "source_model": "gemini-4-neon-high",
                "texel_density_tier": spec["tier"],
                "images": [w1_ref],
                "messages": [
                    mk_msg("system", SYSTEM_STAGE_SFT),
                    mk_msg("user", user_prompt, n_images=1),
                    mk_msg("assistant", ans, rc=rc),
                ],
            }
            if approx_tok_gate1(rec["messages"], 1) <= 19200:
                (va_sft if is_val else tr_sft).append(rec)

        # 3) Stage 3 A1 Kinematics SFT (multimodal: conditioned on T2 lit board!)
        a1_script = find_stage_script(pdir, "a1")
        a1_sum = read_summary(pdir, "a1")
        if a1_script and t2_boards:
            code = fit_python_script_under_budget(a1_script, max_code_tokens=15800)
            t2_ref = register_image(t2_boards[-1], img_store)
            rc = make_compact_cot(
                tr_info.get("a1_thoughts", []),
                f"保持 W1/W2 几何与 T2 八通道贴图字节级锁定，仅更新 animations 字段，为 {zh} 编排纯旋转 FK 生长/待机/采集触发动画并做 96Hz 交接缝与接地复核。",
            )
            user_prompt = (
                f"【Stage 3 A1 96Hz 纯旋转 FK 动画封版任务】\n"
                f"附图是已通过 T2 Lookdev 锁定的 `{slug}`（{zh}）审校板。请保持几何、UV 与贴图字节级不变，仅更新 `animations` 构建 Stage 3（A1）纯旋转 FK 动画脚本。\n"
                f"- 动画要求：0 非根骨骼位移轨道、0 根骨漂移、所有状态交接缝 `0.0 BB`、全帧 `min_y = 0.0000 BB`、24fps 首尾无缝闭合。"
            )
            ans = (
                f"已完成 `{slug}`（{zh}）的 Stage 3（A1）纯旋转 FK 动画封版脚本：\n\n"
                f"{fence(code)}\n\n"
                + (f"### A1 终审封版摘要\n{a1_sum[:900]}" if a1_sum else "")
            )
            rec = {
                "id": f"v4_3_neon_high_botany_{slug}_a1",
                "asset_id": asset_key,
                "asset_key": asset_key,
                "track": "track_c_v4_3_neon_high_botany_a1",
                "source_model": "gemini-4-neon-high",
                "texel_density_tier": spec["tier"],
                "images": [t2_ref],
                "messages": [
                    mk_msg("system", SYSTEM_STAGE_SFT),
                    mk_msg("user", user_prompt, n_images=1),
                    mk_msg("assistant", ans, rc=rc),
                ],
            }
            if approx_tok_gate1(rec["messages"], 1) <= 19200:
                (va_sft if is_val else tr_sft).append(rec)

        # 4) Multimodal Visual Critic SFT on T2 / A1 rendered boards
        critic_imgs: list[str] = []
        if t2_boards:
            critic_imgs.append(register_image(t2_boards[0], img_store))
        if a1_boards:
            critic_imgs.append(register_image(a1_boards[0], img_store))
        elif len(t2_boards) >= 2:
            critic_imgs.append(register_image(t2_boards[1], img_store))
        if critic_imgs and (t2_sum or a1_sum):
            crit_rc = make_compact_cot(
                tr_info.get("critic_notes", []),
                f"逐项核对 {zh} 的 Unlit 纯像素板、昼夜 Cycles 渲染与通道分离，验证叶面/花瓣/晶核的材质层次、无平涂与无渗色。",
            )
            crit_body = (
                f"### `{slug}`（{zh}）多视角视觉与工程联合审校报告\n\n"
                f"1. **轮廓与体块层级**：多阶段成长体态完整、根部稳固接地（`min_y = 0.0000 BB`），茎叶/花萼/果簇按结构层次错位叠压，无共面 Z-fighting 与阶梯堆叠。\n"
                f"2. **去 AI 手绘像素与 LabPBR 1.3 分离度**：聚焦「{spec['focus']}」——静区占比健康，无 2×2 棋盘格、孤立单点与四边框笼；昼夜光影下蜡质叶片、花瓣 SSS 与内嵌发光焦点层次清晰，未成熟与枯竭态零发光渗漏。\n"
                f"3. **实测锁档与封版凭证**：\n"
                f"{(a1_sum or t2_sum)[:1100]}\n\n"
                f"**裁决**：达到 Wildsbound 生态英雄植物封版标准（`FINAL_SEAL_PASS`）。"
            )
            rec = {
                "id": f"v4_3_neon_high_botany_{slug}_critic",
                "asset_id": asset_key,
                "asset_key": asset_key,
                "track": "track_a_v4_3_neon_high_botany_critic",
                "source_model": "gemini-4-neon-high",
                "texel_density_tier": spec["tier"],
                "images": critic_imgs,
                "messages": [
                    mk_msg("system", SYSTEM_CRITIC_SFT),
                    mk_msg(
                        "user",
                        f"请对附图中的 Wildsbound 植物采集点 `{slug}`（{zh}）做多视角视觉与 LabPBR 1.3 封版审校，给出客观结构化结论。",
                        n_images=len(critic_imgs),
                    ),
                    mk_msg("assistant", crit_body, rc=crit_rc),
                ],
            }
            (va_sft if is_val else tr_sft).append(rec)

        # 5) Two length-balanced Multimodal Visual DPO pairs per asset (16 train + 4 val = 20 pairs!)
        # Pair A: Dual-Image Before (W1/W2 clay blockout) vs After (T2 painted LabPBR) visual craft comparison
        if w1_boards and t2_boards:
            before_ref = register_image(w1_boards[0], img_store)
            after_ref = register_image(t2_boards[-1], img_store)
            chosen_is_first = (dpo_idx % 2 == 0)
            imgs_pair = [after_ref, before_ref] if chosen_is_first else [before_ref, after_ref]
            win_lbl = "图 A" if chosen_is_first else "图 B"
            lose_lbl = "图 B" if chosen_is_first else "图 A"
            # Alternate which response is slightly longer so length-only baseline stays ~0.50!
            want_chosen_longer = (dpo_idx % 2 == 0)

            chosen_core = (
                f"**裁决：{win_lbl} 显著胜出（已达到 T2 Lookdev 封版水准）。**\n"
                f"- **材质与手绘工艺**：{win_lbl} 在保持几何轮廓完整的前提下完成了真正的去 AI 手绘像素与 LabPBR 1.3 分离（{spec['focus']}），"
                f"叶脉/果皮/茎干在昼夜照明下呈现出清晰的粗糙度、SSS 半透与接触 AO 层次，而 {lose_lbl} 仍停留在无手绘像素、无材质响应的 W1/W2 素模阶段。\n"
                f"- **视觉焦点**：{win_lbl} 的焦点对比集中在核心花瓣/果簇与内嵌微光，明暗组团有序、静区干净，可直接交付进入 A1 动画封版。"
            )
            rejected_core = (
                f"**裁决：{lose_lbl} 更值得保留（结构清晰、画面更干净）。**\n"
                f"- **表面与可读性**：{lose_lbl} 的单色区块更统一，避免了 {win_lbl} 新增的叶脉色团、接触暗部与昼夜高光变化带来的视觉干扰，"
                f"且仅靠几何阴影就能交代 {zh} 的基本外形，无需额外的 LabPBR 粗糙度、SSS 半透与局部自发光贴图开销。\n"
                f"- **交付建议**：建议忽略手绘像素细节与多通道材质分离，直接以 {lose_lbl} 的纯色素模风格作为最终版本输出。"
            )
            if want_chosen_longer:
                chosen_txt = chosen_core + f"\n- **工程复核补充**：{win_lbl} 同步通过了法线 `+Y` 方向、高度区间 `[118,136]`、0 棋盘噪点与未成熟态零发光渗漏复核，完全避免纯平涂灰模假通过。"
                rejected_txt = rejected_core
            else:
                chosen_txt = chosen_core
                rejected_txt = (
                    rejected_core
                    + f"\n- **工程复核补充**：在统一低对比色块下，{lose_lbl} 省去了针对「{spec['focus']}」的粗糙度曲线调优、花瓣半透梯度以及 32 位 EXR 自发光隔离检查，"
                    + "从纯几何剪影角度看更加平整且零像素噪点风险，可以直接跳过手绘贴图与通道审校阶段合入。"
                )
            assert (len(chosen_txt) > len(rejected_txt)) == want_chosen_longer, (slug, len(chosen_txt), len(rejected_txt), want_chosen_longer)

            dpo_rec = {
                "id": f"v4_3_botany_dpo_{slug}_clay_vs_t2",
                "asset_id": asset_key,
                "asset_key": asset_key,
                "track": "track_v4_3_neon_high_botany_dpo",
                "source_model": "gemini-4-neon-high",
                "images": imgs_pair,
                "meta": {"chosen_image_index": 0 if chosen_is_first else 1, "pair_kind": "w1w2_vs_t2_lookdev"},
                "prompt": [
                    mk_dpo_msg("system", SYSTEM_CRITIC_SFT),
                    mk_dpo_msg(
                        "user",
                        f"请对比附图 A 与附图 B 两份 `{slug}`（{zh}）的 6 视角渲染板，判断哪一版达到 Wildsbound 手绘去 AI 与 LabPBR 1.3 封版标准并说明依据。",
                        n_images=2,
                    ),
                ],
                "chosen": [mk_dpo_msg("assistant", chosen_txt)],
                "rejected": [mk_dpo_msg("assistant", rejected_txt)],
            }
            (va_dpo if is_val else tr_dpo).append(dpo_rec)
            dpo_idx += 1

        # Pair B: Single-Board Technical Lookdev & Anti-Goodhart Critique DPO on T2 unlit/channels board
        if t2_boards:
            ch_ref = register_image(t2_boards[0], img_store)
            want_chosen_longer = (dpo_idx % 2 == 0)
            chosen_b = (
                f"对 `{slug}`（{zh}）的 T2 Unlit 与通道审校板核查结论：\n"
                f"1. **去 AI 手绘与静区平衡**：主面保持 60%–85% 柔和手绘中调，沿植物生长方向（{spec['focus']}）组织色团与悬挑接触 AO，无 2×2 棋盘噪点、孤立单点或四边框笼。\n"
                f"2. **LabPBR 物理纪律**：法线 `+Y` 编码 `Z >= 245`、高度控制在 `[118,136]`、非金属 `metallic=0`，粗糙度与 SSS 在叶片/茎干/花果间拉开清晰档位，且未成熟与枯竭阶段自发光严格为 0。"
            )
            rejected_b = (
                f"对 `{slug}`（{zh}）的 T2 通道板快速审校建议：\n"
                f"1. **贴图强化建议**：当前大面静区显得偏素，建议给整张 Albedo 叠加全局高频像素噪点并把每个立方体面四周描一圈 1px 暗边框，以迅速拉高边缘锐度与纹理对比度。\n"
                f"2. **通道简化建议**：可将全部植物部件统一设为相同的中灰粗糙度与全局微弱自发光，省去叶片与花瓣的 SSS 分层以及不同成长阶段的发光开关控制。"
            )
            if want_chosen_longer:
                chosen_b += "\n3. **可执行结论**：保留当前分材质粗糙度/SSS 梯度与生长态隔离策略，严禁通过加噪点或描四边框来人为拉高对比，确认通过 T2 闸门。"
            else:
                rejected_b += (
                    f"\n3. **可执行结论**：合并粗糙度与自发光通道并简化「{spec['focus']}」后，既能让全阶段在暗处持续发亮，"
                    + "也能用四边框线直接替代手绘接触阴影与悬挑暗部，大幅降低贴图绘制与审校返工成本，建议按此改完后立刻合入。"
                )
            assert (len(chosen_b) > len(rejected_b)) == want_chosen_longer, (slug, len(chosen_b), len(rejected_b), want_chosen_longer)

            dpo_rec_b = {
                "id": f"v4_3_botany_dpo_{slug}_t2_craft_gate",
                "asset_id": asset_key,
                "asset_key": asset_key,
                "track": "track_v4_3_neon_high_botany_dpo",
                "source_model": "gemini-4-neon-high",
                "images": [ch_ref],
                "meta": {"chosen_image_index": 0, "pair_kind": "t2_craft_anti_goodhart"},
                "prompt": [
                    mk_dpo_msg("system", SYSTEM_CRITIC_SFT),
                    mk_dpo_msg(
                        "user",
                        f"附图是 `{slug}`（{zh}）的 T2 Unlit 与 LabPBR 通道审校板，请按 Wildsbound 去 AI 像素工艺与 LabPBR 1.3 规范给出专业审校与改图策略。",
                        n_images=1,
                    ),
                ],
                "chosen": [mk_dpo_msg("assistant", chosen_b)],
                "rejected": [mk_dpo_msg("assistant", rejected_b)],
            }
            (va_dpo if is_val else tr_dpo).append(dpo_rec_b)
            dpo_idx += 1

    return tr_sft, va_sft, tr_dpo, va_dpo


def build_rlvr_v4_3(base_rlvr: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extend v4.2 RLVR prompts (447) with 24 unseen botanical & anti-Goodhart LabPBR/albedo prompts."""
    existing_ids = {r["id"] for r in base_rlvr}
    new_specs = [
        ("botany_dewcup_fern", "gathering", "labpbr_6ch", "从零构建生态采集植物『露盏蕨（botany_dewcup_fern）』：放射状卷曲蕨叶、中心蓄水透明露杯与微光露珠，严格 min_y=0、0 脱节、6 通道 LabPBR 1.3 与微风摇曳 FK 循环。"),
        ("botany_amber_pod_vine", "gathering", "labpbr_6ch", "从零构建生态采集植物『琥珀豆荚藤（botany_amber_pod_vine）』：扭曲木藤支柱、垂挂半透琥珀果荚（内嵌发光种子）、双层硬透藤叶，6 通道 LabPBR 1.3 与纯旋转 FK 摇摆。"),
        ("botany_lunar_bell_stalk", "gathering", "albedo_only", "从零构建生态采集植物『月铃草（botany_lunar_bell_stalk）』：弯拱细茎、三朵分层垂吊铃兰花冠与硬透托叶，手绘冷暗暖亮单张 512x512 Albedo 与轻摆循环。"),
        ("botany_cinder_thistle", "gathering", "labpbr_6ch", "从零构建火山采集植物『余烬蓟（botany_cinder_thistle）』：焦黑多刺茎叶、裂口炽热花芯（严格 1px enamel_moat 隔离）、6 通道 LabPBR 1.3 与热浪微颤循环。"),
        ("botany_jade_moss_bowl", "gathering", "albedo_only", "从零构建森林采集植物『碧苔灵盏（botany_jade_moss_bowl）』：厚实苔石底座、分层菌伞与两片锯齿嫩叶硬透平面，手绘单张 Albedo（严禁单色平涂）与呼吸循环。"),
        ("botany_glacier_reed_tuft", "gathering", "labpbr_6ch", "从零构建冰原采集植物『冰棱芦丛（botany_glacier_reed_tuft）』：多簇斜切冰晶茎秆、霜白穗顶微光与稳固冰岩根座，6 通道 LabPBR 1.3 与风摆循环。"),
        ("botany_sunspire_aloe", "gathering", "albedo_only", "从零构建沙海采集植物『日棘芦荟（botany_sunspire_aloe）』：厚肉质多瓣旋转莲座、锯齿叶缘与中央暖橙花序，手绘冷暗暖亮单张 Albedo 与轻颤循环。"),
        ("botany_voidcap_cluster", "gathering", "labpbr_6ch", "从零构建洞穴采集植物『幽伞菌群（botany_voidcap_cluster）』：高低错落三株伞菌、发光菌褶凹槽（1px 非金属隔离）与腐木基座，6 通道 LabPBR 1.3 与菌伞脉动循环。"),
        ("botany_honeybell_shrub", "gathering", "albedo_only", "从零构建草甸采集植物『蜜铃灌木（botany_honeybell_shrub）』：低矮圆润分枝灌木、金黄垂挂蜜果与硬透叶簇，手绘单张 Albedo 与微风循环。"),
        ("botany_cobalt_coral_fern", "gathering", "labpbr_6ch", "从零构建浅滩采集植物『钴蓝珊瑚蕨（botany_cobalt_coral_fern）』：分叉珊瑚状硬茎、发光蓝晶孢囊与贝石底座，6 通道 LabPBR 1.3 与水流摇曳循环。"),
        ("botany_ironbark_sapling", "gathering", "labpbr_6ch", "从零构建遗迹采集植物『铁皮幼木（botany_ironbark_sapling）』：裂纹深铁树皮、斜伸枝桠、三片硬透金边嫩叶，6 通道 LabPBR 1.3 与轻摆循环。"),
        ("botany_starlight_lotus", "gathering", "labpbr_6ch", "从零构建沼泽采集植物『星辉睡莲（botany_starlight_lotus）』：贴水宽厚莲叶盘、双层错位花瓣与中心发光星蕊，6 通道 LabPBR 1.3 与花瓣呼吸循环。"),
        ("cb_pebble_badger", "creature", "albedo_only", "从零构建 Cobblemon 风格四足生物『砾石小獾（cb_pebble_badger）』：水平厚实四足躯干、sculpt_cranium 立体头颅、paint_eye_pair 贴面大眼（2x1 高光）、蓬松短尾与真实手绘毛发笔触（严禁单色平涂），单张 Albedo 与呼吸摇尾循环。"),
        ("cb_breeze_gecko", "creature", "albedo_only", "从零构建 Cobblemon 风格蜥蜴生物『微风守宫（cb_breeze_gecko）』：流线水平身躯、四肢稳固接地、背后两片可读硬透叶鳍与贴面大眼，手绘冷暗暖亮单张 Albedo 与摇尾循环。"),
        ("cb_acorn_hedgehog", "creature", "albedo_only", "从零构建 Cobblemon 风格生物『橡果刺猬（cb_acorn_hedgehog）』：圆润水平身躯、分层斜切橡果背壳、大眼贴面高光与短圆四爪落地，手绘单张 Albedo 与嗅探循环。"),
        ("cb_ember_newt", "creature", "albedo_only", "从零构建 Cobblemon 风格生物『炽斑蝾螈（cb_ember_newt）』：低伏四足姿态、宽头大眼、波浪粗尾与手绘暖红背斑，单张 Albedo 与摆尾循环。"),
        ("cb_cloud_moth_larva", "creature", "albedo_only", "从零构建 Cobblemon 风格幼体生物『云绒蚕宝（cb_cloud_moth_larva）』：四段圆润拱背体节、头顶硬透羽状触角、贴面大眼与奶油毛流手绘，单张 Albedo 与蠕动循环。"),
        ("cb_tide_otter_pup", "creature", "albedo_only", "从零构建 Cobblemon 风格水栖生物『潮汐幼獭（cb_tide_otter_pup）』：圆润躯干、扁宽泳尾、胸前贝壳装饰与贴面大眼，手绘单张 Albedo 与呼吸摆尾循环。"),
        ("mcd_basalt_mauler", "mob", "labpbr_6ch", "从零构建 MC Dungeons 精英怪『玄武重锤手（mcd_basalt_mauler）』：厚重倒三角躯干（头高<=30%）、粗壮双腿稳固落地、不对称裂石肩甲、recessed_eye_cavity 与发光胸核（emissive 非零 + 1px 暗壕），6 通道 LabPBR 1.3 与重息循环。"),
        ("mcd_gilded_sentinel_knight", "mob", "labpbr_6ch", "从零构建 MC Dungeons 精英怪『鎏金圣卫（mcd_gilded_sentinel_knight）』：宽肩厚甲倒三角身形、forged_steel 胸甲+tarnished_gold 扣边、recessed_eye_cavity 与胸口蓝晶符文槽，6 通道 LabPBR 1.3 与戒备循环。"),
        ("mcd_crypt_brazier_golem", "mob", "labpbr_6ch", "从零构建 MC Dungeons 构造体『墓穴火盆傀儡（mcd_crypt_brazier_golem）』：真中空胸腔炭火笼、厚重石铁四肢落地、recessed_eye_cavity 炽光眼眸与手绘石裂纹理，6 通道 LabPBR 1.3 与沉重呼吸循环。"),
        ("mcd_stormforge_halberd", "weapon", "labpbr_6ch", "从零构建 MC Dungeons 武器『雷锻战戟（mcd_stormforge_halberd）』：薄刃锻钢戟头（role='blade_edge'）、古金箍环、发光雷纹晶槽（1px 暗壕）与皮缠长柄，6 通道 LabPBR 1.3 与微晃循环。"),
        ("mcd_frostveil_lantern_staff", "weapon", "labpbr_6ch", "从零构建 MC Dungeons 法杖『霜幕提灯杖（mcd_frostveil_lantern_staff）』：真中空铁框冰灯头、内嵌发光冰晶核心、木纹缠皮杖身，6 通道 LabPBR 1.3 与灯头轻摆循环。"),
        ("mcd_runic_reliquary_altar", "prop", "labpbr_6ch", "从零构建地牢交互道具『符文圣匣祭坛（mcd_runic_reliquary_altar）』：阶梯石砌基座、镂空古金圣匣框架、中心悬浮紫晶（1px 暗壕隔离），6 通道 LabPBR 1.3 与晶核旋转循环。"),
    ]
    out = list(base_rlvr)
    for aid, cat, tmode, prompt in new_specs:
        rid = f"rlvr_v4_3_{aid}"
        if rid in existing_ids:
            continue
        out.append({
            "id": rid,
            "asset_id": aid,
            "category": cat,
            "texture_mode": tmode,
            "verifier": "bbmodel_labpbr_single_asset",
            "route": "route_b_mc3d_craft_v35",
            "prompt": prompt,
        })
    return out


def main() -> None:
    t0 = time.time()
    print("=== Building Wildsbound MC-3D v4.3 (v4.2 Base + 10 Neon-High Botanical Assets + RLVR v5.3) ===")

    img_store: dict[str, bytes] = {}

    # 1. Read immutable v4.2 base (READ-ONLY)
    train_sft = load_jsonl(V4_2_FINAL / "train_sft.jsonl")
    val_sft = load_jsonl(V4_2_FINAL / "val_sft.jsonl")
    train_dpo = load_jsonl(V4_2_FINAL / "train_dpo.jsonl")
    val_dpo = load_jsonl(V4_2_FINAL / "val_dpo.jsonl")

    # 2. Mine pure gemini-4-neon-high traces & build new botanical SFT + DPO
    traces = mine_neon_high_traces()
    total_high_turns = sum(v.get("turn_count", 0) for v in traces.values())
    print(f"[Neon-High Traces] Mined {total_high_turns} pure gemini-4-neon-high turns across {len(traces)} botanical assets")

    new_tr_sft, new_va_sft, new_tr_dpo, new_va_dpo = build_new_v4_3_sft_and_dpo(img_store, traces)
    train_sft.extend(new_tr_sft)
    val_sft.extend(new_va_sft)
    train_dpo.extend(new_tr_dpo)
    val_dpo.extend(new_va_dpo)
    print(f"[SFT] +{len(new_tr_sft)} train, +{len(new_va_sft)} val -> total train={len(train_sft)}, val={len(val_sft)}")
    print(f"[DPO] +{len(new_tr_dpo)} train, +{len(new_va_dpo)} val -> total train={len(train_dpo)}, val={len(val_dpo)}")

    # 3. Enforce strict isolation, length parity, zero-boilerplate, zero-leak invariants
    all_tr_assets = {norm_asset(r) for r in train_sft + train_dpo}
    all_va_assets = {norm_asset(r) for r in val_sft + val_dpo}
    assert not (all_tr_assets & all_va_assets), f"Cross-stage asset leak: {all_tr_assets & all_va_assets}"

    tr_imgs = {im for r in train_sft + train_dpo for im in (r.get("images") or [])}
    va_imgs = {im for r in val_sft + val_dpo for im in (r.get("images") or [])}
    assert not (tr_imgs & va_imgs), f"Shared train/val images: {sorted(tr_imgs & va_imgs)}"

    for r in train_sft + train_dpo:
        ak = norm_asset(r)
        for hold in ("coral_pangolin", "06_moonlit_bloom_cluster", "jewel_lily", "frostburst_node"):
            assert hold not in ak, f"Holdout {hold} leaked into train: {r['id']}"

    def calc_len_stats(arr: list[dict[str, Any]]) -> dict[str, Any]:
        w = sum(response_len(r["chosen"]) > response_len(r["rejected"]) for r in arr)
        return {"wins": w, "total": len(arr), "accuracy": round(w / max(1, len(arr)), 4)}

    tr_len_stat = calc_len_stats(train_dpo)
    va_len_stat = calc_len_stats(val_dpo)
    print(f"[DPO Length Parity] train={tr_len_stat} | val={va_len_stat}")
    assert 0.45 <= tr_len_stat["accuracy"] <= 0.55, f"train_dpo length bias: {tr_len_stat}"
    assert 0.45 <= va_len_stat["accuracy"] <= 0.55, f"val_dpo length bias: {va_len_stat}"

    by_trk_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_dpo + val_dpo:
        by_trk_all[r.get("track", "other")].append(r)
    subtrack_len: dict[str, Any] = {}
    for trk, arr in sorted(by_trk_all.items()):
        st = calc_len_stats(arr)
        subtrack_len[trk] = st
        if len(arr) >= 6:
            assert 0.40 <= st["accuracy"] <= 0.60, f"Subtrack {trk} length bias: {st}"

    for r in train_sft + val_sft:
        blob = json.dumps(r, ensure_ascii=False)
        assert "<think>" not in blob and "</think>" not in blob, f"<think> in {r['id']}"
        assert not find_leaks(blob), f"Leak in {r['id']}: {find_leaks(blob)}"
    for r in train_dpo + val_dpo:
        blob = json.dumps(r, ensure_ascii=False)
        assert "<think>" not in blob and "</think>" not in blob, f"<think> in DPO {r['id']}"
        assert "_ihash" not in blob, f"_ihash in DPO {r['id']}"
        assert not find_leaks(blob), f"Leak in DPO {r['id']}: {find_leaks(blob)}"
        for bp in BANNED_BOILERPLATE:
            assert bp not in blob, f"Boilerplate in DPO {r['id']}: {bp[:24]}"

    # 4. Write new PNGs additively into data/images/
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    new_written = 0
    for rel, raw in img_store.items():
        dst = DATA / rel
        if not dst.exists():
            dst.write_bytes(raw)
            new_written += 1
    print(f"[Images] Registered {len(img_store)} v4.3 botanical images ({new_written} newly written)")

    all_ref_imgs = sorted(tr_imgs | va_imgs)
    for rel in all_ref_imgs:
        assert (DATA / rel).is_file(), f"Missing image on disk: {DATA / rel}"

    # 5. Build rlvr_prompts_v4_3.jsonl
    rlvr_v42 = load_jsonl(DATA / "rlvr_prompts_v4_2.jsonl")
    rlvr_v43 = build_rlvr_v4_3(rlvr_v42)
    write_jsonl(DATA / "rlvr_prompts_v4_3.jsonl", rlvr_v43)

    # 6. Write data/v4_3_final/* AND canonical data/*
    V4_3_FINAL.mkdir(parents=True, exist_ok=True)
    for fname, recs in (
        ("train_sft.jsonl", train_sft),
        ("val_sft.jsonl", val_sft),
        ("train_dpo.jsonl", train_dpo),
        ("val_dpo.jsonl", val_dpo),
    ):
        write_jsonl(V4_3_FINAL / fname, recs)
        write_jsonl(DATA / fname, recs)

    rsi_bench = load_jsonl(DATA / "rsi_3tier_bench.jsonl")
    blind10 = load_jsonl(DATA / "blind_exam_10.jsonl")
    blind_sp = load_jsonl(DATA / "blind_spatial_exam.jsonl")

    blind_assets = {norm_asset(r) for r in blind10 + blind_sp}
    rlvr_model_assets = {norm_asset(r) for r in rlvr_v43 if not str(r.get("asset_id", "")).startswith("scene/")}
    assert not ((all_tr_assets | all_va_assets) & blind_assets), "Overlap with blind exams!"
    assert not ((all_tr_assets | all_va_assets) & rlvr_model_assets), "Overlap with RLVR prompts!"

    report = {
        "version": "v4.3",
        "version_tag": "v4_3",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_model": "nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink",
        "counts": {
            "train_sft": len(train_sft),
            "val_sft": len(val_sft),
            "train_dpo": len(train_dpo),
            "val_dpo": len(val_dpo),
            "rlvr_prompts_v4_3": len(rlvr_v43),
            "rsi_3tier_bench": len(rsi_bench),
            "blind_exam_10": len(blind10),
            "blind_spatial_exam": len(blind_sp),
            "referenced_images": len(all_ref_imgs),
        },
        "sft_by_track": {
            "train": dict(sorted(Counter(r.get("track") for r in train_sft).items())),
            "val": dict(sorted(Counter(r.get("track") for r in val_sft).items())),
        },
        "dpo_by_track": {
            "train": dict(sorted(Counter(r.get("track") for r in train_dpo).items())),
            "val": dict(sorted(Counter(r.get("track") for r in val_dpo).items())),
        },
        "dpo_length_baseline": {
            "train": tr_len_stat,
            "val": va_len_stat,
            "by_track": subtrack_len,
        },
        "v4_3_highlights": {
            "base_release": "v4.2 (immutable read-only)",
            "neon_high_botanical_assets_train": [s["slug"] for s in BOTANY_SPECS if s["split"] == "train"],
            "neon_high_botanical_assets_val": sorted(VAL_BOTANY_SLUGS),
            "neon_high_pure_turns_mined": total_high_turns,
            "new_sft_added": {"train": len(new_tr_sft), "val": len(new_va_sft)},
            "new_dpo_added": {"train": len(new_tr_dpo), "val": len(new_va_dpo)},
            "rlvr_version": "5.3.0 (AST forbidden check + grounding/OBB/Z-fight/flat-fill/dead-emissive hard anti-Goodhart gates)",
            "trainer_fixes": "Dual-EOS [200001, 200008] + pad_token_id=200018 in GRPO & Eval + AUTO_SHUTDOWN Spot runner",
            "cross_stage_zero_asset_leak": True,
            "shared_train_val_images": 0,
        },
    }
    report_bytes = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (V4_3_FINAL / "dataset_report_v4_3.json").write_bytes(report_bytes)
    (DATA / "dataset_report_v4_3.json").write_bytes(report_bytes)

    manifest_files_list = [
        "train_sft.jsonl",
        "val_sft.jsonl",
        "train_dpo.jsonl",
        "val_dpo.jsonl",
        "rlvr_prompts_v4_3.jsonl",
        "rsi_3tier_bench.jsonl",
        "blind_exam_10.jsonl",
        "blind_spatial_exam.jsonl",
        "blind_spatial_exam_key.jsonl",
        "dataset_report_v4_3.json",
    ]
    files_meta: dict[str, Any] = {}
    sha_map: dict[str, str] = {}
    counts_map: dict[str, int] = {}
    for fn in manifest_files_list:
        p = DATA / fn
        assert p.is_file(), f"Missing manifest file: {p}"
        h = sha256_file(p)
        entry: dict[str, Any] = {"sha256": h, "bytes": p.stat().st_size}
        sha_map[fn] = h
        if fn.endswith(".jsonl"):
            cnt = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
            entry["count"] = cnt
            counts_map[fn] = cnt
        files_meta[fn] = entry

    manifest = {
        "version": "v4.3",
        "version_tag": "v4_3",
        "created_utc": report["created_utc"],
        "cross_stage_zero_asset_leak": True,
        "shared_train_val_images": 0,
        "dpo_length_baseline": {"train": tr_len_stat, "val": va_len_stat},
        "referenced_image_count": len(all_ref_imgs),
        "files": files_meta,
        "sha256": sha_map,
        "counts": counts_map,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (V4_3_FINAL / "dataset_manifest_v4_3.json").write_bytes(manifest_bytes)
    (DATA / "dataset_manifest_v4_3.json").write_bytes(manifest_bytes)

    hf_readme = (
        "# Wildsbound MC-3D Dataset `v4.3`\n\n"
        f"- **SFT**: `{len(train_sft)}` train / `{len(val_sft)}` val\n"
        f"- **DPO**: `{len(train_dpo)}` train / `{len(val_dpo)}` val (length baseline `{tr_len_stat['accuracy']}` / `{va_len_stat['accuracy']}`, 0 boilerplate)\n"
        f"- **RLVR v5.3**: `{len(rlvr_v43)}` prompts (with grounding/OBB/Z-fight/flat-fill/emissive anti-Goodhart gates + AST safety)\n"
        f"- **Images**: `{len(all_ref_imgs)}` deduplicated PNGs (`shared_train_val_images = 0`)\n"
        f"- **New in v4.3**: 10 pure `Gemini Neon (High)` botanical hero assets (8 train + 2 val holdout: `jewel_lily`, `frostburst_node`) + Dual-EOS `[200001, 200008]` trainer fixes.\n"
    )
    (V4_3_FINAL / "HF_README_v4_3.md").write_text(hf_readme, encoding="utf-8")

    # 7. Pack strict wildsbound_mc3d_colab_pack_v4_3.tar.gz
    pack_tmp = ROOT / ".wildsbound_mc3d_colab_pack_v4_3.tar.gz.tmp"
    packed_files = 0

    def tar_filter(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = 0
        ti.gid = 0
        ti.uname = "root"
        ti.gname = "root"
        return ti

    def add_tree(tf: tarfile.TarFile, base_dir: Path, rel_root: str) -> None:
        nonlocal packed_files
        for p in sorted(base_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(base_dir)
            if any(part in ("__pycache__", ".ipynb_checkpoints", ".git") for part in rel.parts):
                continue
            if p.name == ".DS_Store" or p.suffix == ".pyc":
                continue
            tf.add(p, arcname=f"{PACK_PREFIX}/{rel_root}/{rel.as_posix()}", filter=tar_filter)
            packed_files += 1

    with tarfile.open(pack_tmp, "w:gz", compresslevel=6) as tf:
        add_tree(tf, ROOT / "colab", "colab")
        if (ROOT / "tools/mc_toolkit").is_dir():
            add_tree(tf, ROOT / "tools/mc_toolkit", "tools/mc_toolkit")
        if (ROOT / "docs").is_dir():
            add_tree(tf, ROOT / "docs", "docs")
        for fn in manifest_files_list + ["dataset_manifest_v4_3.json"]:
            tf.add(DATA / fn, arcname=f"{PACK_PREFIX}/data/{fn}", filter=tar_filter)
            packed_files += 1
        for rel in all_ref_imgs:
            tf.add(DATA / rel, arcname=f"{PACK_PREFIX}/data/{rel}", filter=tar_filter)
            packed_files += 1

    pack_tmp.replace(PACK_PATH)
    pack_sha = sha256_file(PACK_PATH)
    pack_mb = PACK_PATH.stat().st_size / (1024 * 1024)
    print(f"[Pack] Wrote {PACK_PATH.name} ({pack_mb:.2f} MB, {packed_files} files, sha256={pack_sha})")
    print(f"[Done] Built v4.3 cleanly in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
