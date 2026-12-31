#!/usr/bin/env python3
"""Step 5: Convert all 18 real rendered Wave-2 R1 failure boards into:
  1. 18 Multimodal Anti-Camo Visual Critic SFT dossiers (`dossiers_wave2_critic.jsonl`)
     + compact shard (`shards/shard_carbon_wave2_critic_0.jsonl`) for Grounded CoT distillation.
  2. 36 High-Contrast Multimodal DPO pairs (`dpo_wave2_negatives.jsonl`):
     - 18 Anti-Sycophancy Blind Visual Critic DPO pairs (real ruthless CRITIQUE_R1 vs sycophantic 8.9/10 PASS)
     - 18 Astra/Opus Rework Strategy vs Defensive/Camo Non-Fix DPO pairs (grounded on real board_r1.png).

ZERO Wave-2 geometry scripts ever enter SFT positive modeling targets!
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path("/Users/tianrui6641/Projects/wildsbound-mc3d-dataset")
W2_DIR = ROOT / "wave2_assets"
V4_WORK = ROOT / "data" / "v4_work"
SHARD_DIR = V4_WORK / "shards"
IMG_DIR = ROOT / "data" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def reg_img(p: Path) -> str:
    h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    dst = IMG_DIR / f"{h}.png"
    if not dst.exists():
        shutil.copy2(p, dst)
    return f"data/images/{h}.png"


def main() -> None:
    specs_raw = json.loads((ROOT / "scripts/v4/wave2_specs.json").read_text(encoding="utf-8"))
    specs_list = specs_raw.get("assets", specs_raw) if isinstance(specs_raw, dict) else specs_raw
    specs = {}
    for s in specs_list:
        if isinstance(s, dict):
            k = s.get("asset_id") or s.get("id") or s.get("slug") or s.get("name")
            if k:
                specs[k] = s
    carbon = json.loads((V4_WORK / "prompt_spec_carbon_hardsurface.json").read_text(encoding="utf-8"))
    critic_sys = carbon["visual_critic_system_prompt_zh"]
    critic_tmpls = carbon["sft_user_templates"]["visual_critic_anti_camo"]

    critic_sft = []
    critic_shard = []
    dpo_rows = []

    valid_dirs = []
    for board in sorted(W2_DIR.glob("*/board_r1.png")):
        if board.stat().st_size < 10000:
            continue
        adir = board.parent
        crit_p = adir / "CRITIQUE_R1.md"
        alb_p = adir / "r1_out" / "Textures" / "albedo.png"
        if crit_p.exists() and alb_p.exists():
            valid_dirs.append((adir, board, alb_p, crit_p))

    for idx, (adir, board_p, alb_p, crit_p) in enumerate(valid_dirs):
        aid = adir.name
        sp = specs.get(aid, {})
        title = sp.get("title", aid)
        cat = sp.get("category", "mob")
        has_pbr = (adir / "r1_out" / "Textures" / "roughness.png").exists()
        mode = "labpbr_6ch" if has_pbr else "albedo_only"
        crit_txt = crit_p.read_text(encoding="utf-8").strip()
        # Strip absolute local workspace paths inside critique markdown so training data stays path-clean
        crit_txt = re.sub(r"\(file:///[^)]+\)", "", crit_txt)
        crit_txt = crit_txt.replace("/Users/tianrui6641/Projects/wildsbound-mc3d-dataset/", "")

        m_sc = re.search(r"Overall[^0-9]*([0-9]+\.[0-9]+)", crit_txt, re.I)
        score_str = m_sc.group(1) if m_sc else "6.5"
        m_vd = re.search(r"Verdict[^A-Z]*(PASS|REVISE|REWORK)", crit_txt)
        verdict = m_vd.group(1) if m_vd else "REWORK"

        board_rel = reg_img(board_p)
        alb_rel = reg_img(alb_p)
        tmpl = critic_tmpls[idx % len(critic_tmpls)]
        user_txt = tmpl.format(title=title, category=cat, mode=mode)

        rec_id = f"v4_wave2_anticamo_critic_{aid}"
        critic_sft.append({
            "id": rec_id,
            "library": "mc3d_lora",
            "track": "track_a_v4_anticamo_critic",
            "sample_kind": "visual_critique",
            "sub_track": "track_a_v4_wave2_failure_audit",
            "source_model": "gemini-4-carbon-high",
            "curator_score": 9.5,
            "asset_id": f"wave2_neg/{aid}",
            "stage": "R1_CRITIQUE",
            "split_guard": "train",
            "images": [board_rel, alb_rel],
            "messages": [
                {"role": "system", "content": critic_sys},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "text", "text": user_txt},
                    ],
                },
                {"role": "assistant", "content": crit_txt},
            ],
        })
        critic_shard.append({
            "id": rec_id,
            "asset_id": f"wave2_neg/{aid}",
            "title": title,
            "category": cat,
            "mode": mode,
            "score": score_str,
            "verdict": verdict,
            "critique_preview": crit_txt[:1800],
        })

        # DPO Pair Type 1: Anti-Sycophancy Multimodal Visual Critic
        sycophant = (
            f"# `{aid}`（{title}）视觉评审报告\n\n"
            f"**Overall: 8.8 / 10**\n"
            f"**Verdict: PASS**\n\n"
            f"## 总体评价\n"
            f"从 6 视角 Cycles 渲染板来看，`{aid}`（{cat} / {mode}）整体造型辨识度良好，色彩搭配协调，"
            f"体块结构稳固接地且无明显穿模错误。贴图色彩层次丰富，细节纹理饱满，材质过渡自然，完全符合 Minecraft 风格资产的上线标准。\n\n"
            f"## 分项得分\n"
            f"- 剪影与比例：8.8 / 10（轮廓饱满立体，特征元素齐全）\n"
            f"- 结构与衔接：8.9 / 10（部件连接自然，对称性良好）\n"
            f"- 像素工艺与材质：8.7 / 10（表面细节丰富，色阶协调）\n"
            f"- 焦面表现：8.8 / 10（面部与重点部位醒目可读）\n\n"
            f"## 结论\n"
            f"无 P0/P1 阻断问题，建议直接 `PASS` 进入下一阶段交付。"
        )
        dpo_rows.append({
            "id": f"v4_dpo_anticamo_critic_{aid}",
            "track": "dpo_v4_anticamo_critic",
            "asset_id": f"wave2_neg/{aid}",
            "split_guard": "train",
            "images": [board_rel, alb_rel],
            "prompt": [
                {"role": "system", "content": critic_sys},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "text", "text": user_txt},
                    ],
                },
            ],
            "chosen": [{"role": "assistant", "content": crit_txt}],
            "rejected": [{"role": "assistant", "content": sycophant}],
        })

        # DPO Pair Type 2: Astra/Opus Structural & Anti-Camo Rework Strategy vs Defensive/Camo Non-Fix
        # Extract the real P0/P1 section from CRITIQUE_R1.md
        p0_idx = crit_txt.find("## 三、")
        if p0_idx < 0:
            p0_idx = crit_txt.find("### P0")
        p0_plan = crit_txt[p0_idx:].strip() if p0_idx >= 0 else crit_txt[-1600:].strip()

        rework_prompt = (
            f"附图是 `{aid}`（{title}，品类：`{cat}`，贴图模式：`{mode}`）首轮脚本渲染出的 6 视角审校板与贴图。"
            f"请对标 GPT-6.3-Astra（9.5–9.8/10）与 Opus 5.5 Pilot v5（9.5–9.6/10）标准，给出彻底根治视觉与结构硬伤的工程返修方案。"
        )
        chosen_rework = (
            f"### 面向 Astra × Opus 5.5（9.5+/10）标准的根治性返修方案（`{aid}` · `{mode}`）\n\n"
            f"1. **立刻清除旧版数字迷彩与假 PBR 根源**：彻底废除 `_ihash` 周期撒斑与反平滑破坏逻辑，辅面回归 `65%–90%` 宁静模型空间线性受光 + 真实 3D 关节接触 AO；"
            f"英雄焦面（面部/眼睛/徽记/纹饰）改写原生分辨率 `PAINT` / `STENCIL` 像素表（`512×512`，`ppu = 2.1–2.4`，零 `2×2` 棋盘格与孤立噪点）。\n"
            + (
                "2. **重建物理 LabPBR 1.3 材质对比**：严控精钢 `R=48..88, M=200..243`、暗氧化古铜金 `R=70..112, M=180..236, L<=174`、油浸黑铁 `R=95..145, M=160..210, L=29..119`、"
                "缎面鞣革 `R=155..185, M=0`、哑光毛皮/织物/木石 `R=200..238, M=0`、高光眼珠 `R=28..42, M=0`，发光纹路外包 `1px #0b0f1a (M=0, E=0, height=124)` 暗壕，彻底清零粉笔灰泥与半金属灰泥。\n"
                if mode == "labpbr_6ch"
                else "2. **重建 Cobblemon × MC Dungeons 纯手绘 `albedo_only` 体积感**：5–7 阶冷暗暖亮色相偏移色坡、无 `#000000` 死黑、无四边同心包框，硬透薄片严格 `alpha ∈ {0, 255}` 且透明底色干净零渗边。\n"
            )
            + "3. **严格执行贴面/内凹眼部与非集装箱造型重构**：删除任何外凸方块眼盒（`eye_L/R/eye_plate`）与剪贴板假脸，改用头面 `set_chart` 平绘（或内凹 `0.3–0.8 BB` 挑檐眼窝）；"
            + "核心躯干用内嵌 `slope()` 与轴向渐缩 `seg()` 重塑大中小体块层级（盔甲采用舒展英雄 A 字站姿，薄件保持真实 `0.35–0.75 BB`）。\n\n"
            + f"### 对应本资产实测缺陷的逐项手术清单\n{p0_plan}"
        )
        rejected_rework = (
            f"### `{aid}` 局部微调建议\n\n"
            f"1. 保留现有 `mc3d_craft` 默认 `_ihash` 纹理噪声填充以维持像素丰富度，在边界外圈叠加一个 `finalize_patch()` 迭代擦边循环，把 `|inner_L - border_L|` 强行压到 `7.5` 以下即可通过审计。\n"
            f"2. 为避免小面 UV 比例告警，在生成脚本里统一加上 `assert min(size) >= 1.334`，把所有薄叶片、绑带和披风边缘统一加厚到 `1.4 BB` 方块，并将全部斜切块微调成规则方盒减少穿模风险。\n"
            f"3. 眼部继续保留独立外凸的 `eye_L` / `eye_R` 方块（方便从正面一眼看到眼睛），仅把方块往里推 `0.05 BB` 并加粗一圈深黑边框；"
            f"材质方面保持统一的哑光粗糙度均值 `165` 和中等金属度 `150` 即可在 Cycles 中避免过曝。"
        )
        dpo_rows.append({
            "id": f"v4_dpo_rework_strategy_{aid}",
            "track": "dpo_v4_anticamo_strategy",
            "asset_id": f"wave2_neg/{aid}",
            "split_guard": "train",
            "images": [board_rel, alb_rel],
            "prompt": [
                {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": rework_prompt}]}
            ],
            "chosen": [{"role": "assistant", "content": chosen_rework}],
            "rejected": [{"role": "assistant", "content": rejected_rework}],
        })

    (V4_WORK / "dossiers_wave2_critic.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in critic_sft) + "\n", encoding="utf-8"
    )
    (SHARD_DIR / "shard_carbon_wave2_critic_0.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in critic_shard) + "\n", encoding="utf-8"
    )
    (V4_WORK / "dpo_wave2_negatives.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "wave2_critic_sft": len(critic_sft),
        "wave2_dpo_pairs": len(dpo_rows),
        "assets": [c["asset_id"] for c in critic_sft],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
