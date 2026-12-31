# Wildsbound MC-3D Dataset & Training Suite (`Muse-Glimmer-1.5-30B-Coder393`)

独立于 `Wildsbound` 与 `RayFlock` 仓库的 **MC Dungeons × Cobblemon × Blockbench (`box_uv: false`) × Wildsbound** 多模态 3D 建模数据集构建管线与 **RTX PRO 6000 Blackwell (96GB)** 三阶段微调套件（当前发布版本：**v4.1**）。

- **GitHub 仓库**：`git@github.com:BaiTian6641/wildsbound-mc3d-dataset.git`
- **私有 Hugging Face 数据集**：`TassP0lar/wildsbound-mc3d-dataset-v4.1`
- **训练底座**：`nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`（`BF16/` 子目录，30B Dense + 50 层视觉塔）
- **云端训练交接手册**：[docs/V4_1_CLOUD_TRAINING_HANDOFF.md](docs/V4_1_CLOUD_TRAINING_HANDOFF.md)
- **风格与材质宪章**：[docs/ART_STYLE_AND_DEAI_CONTRACT.md](docs/ART_STYLE_AND_DEAI_CONTRACT.md) · [docs/MC_PIXEL_CRAFT_AND_STYLE_TUTORIAL.md](docs/MC_PIXEL_CRAFT_AND_STYLE_TUTORIAL.md)
- **多阶段资产制作规范**：[AGENTS.md](AGENTS.md)（强制 `W1/W2 灰模 -> 外部多模态审查 -> T1/T2 去 AI 手绘 -> 审查 -> A1 24fps 纯旋转 FK`，禁止一步直出）

---

## 1. v4.1 数据集核心指标（6 门离线验证 100% PASS）

- **SFT（原生 `reasoning_content`，`0` `<think>`，最大估算 `17,491` tokens）**：
  - `train_sft.jsonl`: **831** 条 | `val_sft.jsonl`: **81** 条（`91.36%` 3D 建模/视觉审校/MCP/硬骨头/空间几何，`8.64%` `track_h_v2`）
  - 清洗剔除 `118` 条低质旧记录（`50` 条缺失父骨的 `track_e_v4_mcp_mt`、`57` 条含均值填充/未定义函数/占位注释的 `track_d_v2`、`10` 条静态或凸眼 `rig_blockout`、`1` 条重复 `ember_kitsune`）
  - 全量重算并在 `mc3d_craft` `v3.6.0` 下实测执行通过 `50/50` 硬骨头工程题（枢轴 SAT、UV 密度、`plane()` 镂空、贴面/深凹眼、循环 FK、防 Z-fighting）
  - 新增 `3` 件独立高分多阶段 `W1/W2` 轨迹（`frostpaw_fox`、`mossback_stagling`、`coral_pangolin` Route A 验证集留出；均通过独立多模态 `9.3/10` 审校与真实 Blockbench 5.2.4 `validate_model` 零告警）、`1` 件 `9.5/10` 武器标杆 `dread_halberd`、`2` 条真图 2 轮 Blockbench MCP 返修链（`0` 缺失父骨）、`14` 条零谄媚多模态视觉审校与 `5` 条多轮视觉诊断到几何修复轨迹
  - 全部缺陷一步直出生物/盔甲/神龛贴图均已隔离出正向 SFT，转化为反面视觉审校与对比 DPO
- **去偏置混合多模态 + 硬骨头 DPO（`0` 长度捷径，`0` `_ihash` 单词捷径，`0` 跨集共享图）**：
  - `train_dpo.jsonl`: **149** 组（`longer_response_wins = 49.66%`） | `val_dpo.jsonl`: **21** 组（`longer_response_wins = 52.38%`）
  - 包含 `24` 组全新中性渲染防作弊对比视觉 DPO（14 张同机位同灰底同标题 `"3D Model Evaluation View"` 中性渲染板，A/B 严格 `6:6` 随机平衡，Pair 03/04 100% 洁净室去 IP 化），涵盖 4 组同题双轨（`GPT-6.3-Astra` vs `Gemini Neon / Carbon`）执行落差对照与单图反谄媚审查
- **RLVR v5.2 提示词与冻结盲考**：
  - `data/rlvr_prompts_v4_1.jsonl`: **423** 条（`176/176` Route B 实测验证通过，`8/8` 空间哨兵）
  - `data/blind_exam_10.jsonl`: **10** 题单资产盲考 | `data/blind_spatial_exam.jsonl`: **96** 题独立 3D 空间推理盲考
- **归档校验包**：
  - `wildsbound_mc3d_colab_pack_v4_1.tar.gz`：`558.71 MB`（`872` 文件，`838` 张精确引用 PNG，`0` 孤图、`0` `.DS_Store`、`0` 密钥/用户名泄漏）
  - SHA-256：`649b83fba46d1522dc56d9dd1fbd74b55d55ebd58a143f1cb43d80509889b71c`

---

## 2. 仓库结构

```text
wildsbound-mc3d-dataset/
├── AGENTS.md                                   # 强制多阶段 W1/W2 -> 审查 -> T1/T2 -> 审查 -> A1 管线规范
├── README.md
├── docs/
│   ├── V4_1_CLOUD_TRAINING_HANDOFF.md          # v4.1 交付清单、6 门校验结果、云端启动与 v4.2 续跑会话索引
│   ├── ART_STYLE_AND_DEAI_CONTRACT.md          # RFC-0016 + 去 AI 材质红线 + 审校闸
│   ├── MC_PIXEL_CRAFT_AND_STYLE_TUTORIAL.md    # 像素手绘、Cobblemon/Dungeons 眼部工艺与反防御陷阱教程
│   ├── SCENE_LOOKDEV_KINEMATICS_AND_TRACK_G_32B_PLAYBOOK.md
│   └── SMALL_MODEL_PROMPT_PLAYBOOK.md
├── tools/mc_toolkit/                           # MC 空间数学工具包 (mc_spatial.py 等)
├── scripts/
│   └── v4_1/
│       ├── build_rlvr_prompts_v4_1.py          # 423 条 RLVR v5.2 提示词生成器
│       ├── build_final_v4_1.py                 # v4.1 确定性清洗、蒸馏、去偏置 DPO 与严格打包器
│       └── verify_v4_1_all_gates.py            # 独立解包 6 门离线验证器
├── pilot_assets/
│   ├── mc3d_craft.py                           # Apache-2.0 洁净室 MC3D 雕塑与 LabPBR 工艺引擎 (v3.6.0)
│   └── render_mc3d_board.py                    # 6/6 外向 CCW 法线多视角 Cycles 渲染板工具
├── colab/
│   ├── run_aws_g7e_spot.sh                     # AWS g7e.2xlarge/4xlarge Spot (RTX PRO 6000 96GB) 一键训练脚本
│   ├── Wildsbound_MC3D_v4_1_Pro6000_Train.ipynb # Colab G4 笔记本
│   ├── train_stage1_sft_pro6000.py             # Stage 1: BF16 LoRA (r=64 + Vision Top-6 r=16 + Projector, 20K ctx)
│   ├── train_stage1_5_dpo_pro6000.py           # Stage 1.5: 混合多模态+硬骨头 RPO-DPO (零额外显存精确参考缓存)
│   ├── train_stage2_grpo_pro6000.py            # Stage 2: RLVR v5.2 在线 GRPO
│   ├── eval_suite_pro6000.py                   # Stage 3: 三轴冻结盲考验收套件
│   ├── rlvr_reward.py                          # v5.2 反 Goodhart 评分器
│   └── verifiers/mc3d_craft.py                 # v3.6.0 字节一致镜像
└── data/                                       # 仅跟踪轻量报告、清单与考卷；重型图像/JSONL/tar.gz 由 .gitignore 隔离
    ├── dataset_manifest_v4_1.json
    ├── dataset_report_v4_1.json
    ├── rlvr_prompts_v4_1.jsonl
    ├── blind_exam_10.jsonl
    └── blind_spatial_exam.jsonl
```

---

## 3. 一键云端训练（AWS `g7e` Spot / Colab G4）

详细参数与验收步骤见 [docs/V4_1_CLOUD_TRAINING_HANDOFF.md](docs/V4_1_CLOUD_TRAINING_HANDOFF.md)：

```bash
export HF_TOKEN="hf_..."
git clone git@github.com:BaiTian6641/wildsbound-mc3d-dataset.git ~/wildsbound-mc3d-dataset
cd ~/wildsbound-mc3d-dataset/colab
bash run_aws_g7e_spot.sh v4_1
```
