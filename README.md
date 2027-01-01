# Wildsbound MC-3D Dataset & Training Suite (`Muse-Glimmer-1.5-30B-Coder393`)

独立于 `Wildsbound` 与 `RayFlock` 仓库的 **MC Dungeons × Cobblemon × Blockbench (`box_uv: false`) × Wildsbound** 多模态 3D 建模数据集构建管线与 **RTX PRO 6000 Blackwell (96GB)** 三阶段微调套件（当前发布版本：**v4.2**）。

- **GitHub 仓库**：`git@github.com:BaiTian6641/wildsbound-mc3d-dataset.git`
- **私有 Hugging Face 数据集**：`TassP0lar/wildsbound-mc3d-dataset-v4.2`
- **训练底座**：`nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`（`BF16/` 子目录，30B Dense + 50 层视觉塔）
- **云端训练交接手册**：[docs/V4_2_CLOUD_TRAINING_HANDOFF.md](docs/V4_2_CLOUD_TRAINING_HANDOFF.md)
- **RSI 技能消融与 `Neon High vs XHigh` 实证报告**：[docs/RSI_SKILL_ABLATION_REPORT.md](docs/RSI_SKILL_ABLATION_REPORT.md)
- **风格与材质宪章**：[docs/ART_STYLE_AND_DEAI_CONTRACT.md](docs/ART_STYLE_AND_DEAI_CONTRACT.md) · [docs/MC_PIXEL_CRAFT_AND_STYLE_TUTORIAL.md](docs/MC_PIXEL_CRAFT_AND_STYLE_TUTORIAL.md)
- **多阶段资产制作规范**：[AGENTS.md](AGENTS.md)（强制 `W1/W2 灰模 -> #0 外部多模态审查 -> T2 去 AI 手绘/LabPBR -> #0 审查 -> A1 稀疏 24fps 动画 -> #0 终审`，严禁一步直出）

---

## 1. v4.2 数据集核心指标（6 门离线验证 100% PASS）

- **SFT（原生 `reasoning_content`，`0` `<think>`，最大估算 `18,582` tokens）**：
  - `train_sft.jsonl`: **851** 条 | `val_sft.jsonl`: **86** 条（留出 `coral_pangolin` Route A 三阶段 + R1→R2 返修、`06_moonlit_bloom_cluster`、`gathering/honey_hive`）
  - **7/7 Codex Pro 200 三阶段全封版主力资产**（全部 `9.4–9.71/10`，`0` 阶段锁漂移，全量稀疏 Bezier + Catmull-Rom `< 5%` 线性，显式标注 `texel_density_tier` 支持分辨率可控微调）：
    - `uniform_24x_32x` 反混像素标杆：`moonveil_ferret`（`9.71`）、`sunforged_paladin_armor`（`9.69`）、`basalt_warder`（`9.64`）、`runic_warden_shrine`（`9.6` Lookdev）
    - `hd_76x_97x`：`coral_pangolin`（`val` Route A，`R1 8.8 → R2 9.6`）、`mossback_stagling`（`9.5`）、`frostpaw_fox`（`9.4`，采用 `Painted/Model/frostpaw_fox.bbmodel`）
  - 保留全部 v4.1 净化基础与 `50/50` 在 `mc3d_craft v3.6.0` 实测执行的硬骨头题，新增双家族盲测冠军 `Gemini Neon (High)` T2 与历史 RSI 优胜轨迹。
- **零模板去偏置混合 DPO（`0` 长度捷径，`0` 模板复用，`0` 跨集共享图）**：
  - `train_dpo.jsonl`: **169** 组（`longer_response_wins = 50.30%`） | `val_dpo.jsonl`: **27** 组（`longer_response_wins = 51.85%`）
  - **44/44 历史模板负例全量手工重写**，叠加 **26 组全新中立渲染视觉对比 DPO**（6/6 双轨盲测、8 组双家族 `Gemini Neon (High)` vs `gemini-4-neon-xhigh-degraded` & `GPT-6.3-astra` 实测对照、9 组历史 Codex 三阶段回放与 RSI 技能对照、3 组反混像素与视觉门禁对照）。
- **RLVR v5.2 提示词、RSI 3-Tier 基准与冻结盲考**：
  - `data/rlvr_prompts_v4_2.jsonl`: **447** 条（423 条 v4.1 + 24 条全新未见 `uniform_24x_32x` 反混像素与稀疏动画题）
  - `data/rsi_3tier_bench.jsonl`: **18** 条（6 类核心任务 × `Vanilla / Skill-Guided / Ref+Critique` 三层评测）
  - `data/blind_exam_10.jsonl`: **10** 题单资产盲考 | `data/blind_spatial_exam.jsonl`: **96** 题独立 3D 空间推理盲考
- **归档校验包**：`wildsbound_mc3d_colab_pack_v4_2.tar.gz`（严格 `wildsbound_mc3d/` 根前缀，`899` 张精确引用 PNG，`87/87` 新增渲染板 `0` 品红噪点，`0` 孤图、`0` 密钥/用户名泄漏）。

---

## 2. 仓库结构

```text
wildsbound-mc3d-dataset/
├── AGENTS.md                                   # 强制多阶段 W1/W2 -> #0 -> T2 -> #0 -> A1 -> #0 管线规范
├── README.md
├── docs/
│   ├── V4_2_CLOUD_TRAINING_HANDOFF.md          # v4.2 交付清单、7/7 资产封版表、6 门验证与云端启动指南
│   ├── RSI_SKILL_ABLATION_REPORT.md            # 21 场严格盲测实证（9 回放 + 6 双轨 + 6 Neon High vs XHigh）
│   ├── ART_STYLE_AND_DEAI_CONTRACT.md          # RFC-0016 + 去 AI 材质红线 + 审校闸
│   ├── MC_PIXEL_CRAFT_AND_STYLE_TUTORIAL.md    # 像素手绘、Cobblemon/Dungeons 眼部工艺与反防御陷阱教程
│   └── SMALL_MODEL_PROMPT_PLAYBOOK.md
├── tools/mc_toolkit/                           # MC 空间数学工具包 (mc_spatial.py 等)
├── scripts/
│   └── v4_2/
│       ├── export_v4_2_codex_trajectories.py   # 全量无损 Codex Pro 200 原始轨迹导出器
│       ├── build_rsi_bench_and_rlvr_v4_2.py    # 447 条 RLVR v4.2 与 18 条 RSI 3-Tier 基准生成器
│       ├── build_final_v4_2.py                 # v4.2 确定性汇总、去偏置 DPO 与严格打包器
│       └── verify_v4_2_all_gates.py            # 独立 /tmp 解包 6 门离线验证器
├── pilot_assets/
│   ├── mc3d_craft.py                           # Apache-2.0 洁净室 MC3D 雕塑与 LabPBR 工艺引擎 (v3.6.0)
│   └── render_mc3d_board.py                    # 修复固定 z=0 地面与 r0+dr 静态旋转叠加的多视角 Cycles 渲染板工具
├── colab/
│   ├── run_aws_g7e_spot.sh                     # AWS g7e Spot (RTX PRO 6000 96GB) 一键训练脚本 (默认 v4_2)
│   ├── Wildsbound_MC3D_v4_2_Pro6000_Train.ipynb # Colab G4 笔记本 (v4.2)
│   ├── train_stage1_sft_pro6000.py             # Stage 1: BF16 LoRA (r=64 + Vision Top-6 r=16 + Projector, 20K ctx)
│   ├── train_stage1_5_dpo_pro6000.py           # Stage 1.5: 混合多模态+硬骨头 RPO-DPO
│   ├── train_stage2_grpo_pro6000.py            # Stage 2: RLVR v5.2 在线 GRPO
│   ├── eval_suite_pro6000.py                   # Stage 3: 三轴冻结盲考验收套件
│   ├── rlvr_reward.py                          # v5.2 反 Goodhart 评分器
│   └── verifiers/mc3d_craft.py                 # v3.6.0 字节一致镜像
└── data/                                       # 仅跟踪轻量清单、报告、RLVR 题库与评测集；重型资产由 .gitignore 隔离
    ├── dataset_manifest_v4_2.json
    ├── dataset_report_v4_2.json
    ├── rlvr_prompts_v4_2.jsonl
    ├── rsi_3tier_bench.jsonl
    ├── blind_exam_10.jsonl
    └── blind_spatial_exam.jsonl
```

---

## 3. 一键云端训练（AWS `g7e` Spot / Colab G4）

详细参数与验收步骤见 [docs/V4_2_CLOUD_TRAINING_HANDOFF.md](docs/V4_2_CLOUD_TRAINING_HANDOFF.md)：

```bash
export HF_TOKEN="hf_..."
git clone git@github.com:BaiTian6641/wildsbound-mc3d-dataset.git ~/wildsbound-mc3d-dataset
cd ~/wildsbound-mc3d-dataset/colab
bash run_aws_g7e_spot.sh v4_2
```
