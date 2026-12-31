# Wildsbound MC-3D Dataset & Training Suite (`Muse-Glimmer-1.5-30B-Coder393`)

独立于 `Wildsbound` 与 `RayFlock` 仓库的 **MC Dungeons × Cobblemon × Wildsbound** 多模态 3D 建模数据集构建管线与 **Google Colab `RTX PRO 6000 Blackwell (96GB)`** 高容量两阶段微调工具包。

- **GitHub 仓库**：`git@github.com:BaiTian6641/wildsbound-mc3d-dataset.git`
- **训练底座**：`nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`（`BF16/` 子目录，30B 全激活 Dense + 50 层视觉塔）
- **部署目标**：局域网 `Basalt v0.12.0` 服务通过 `--adapter <dir>,name=wildsbound-mc3d` 挂接 LoRA，或导出合并后 BF16 重编 `.basalt` 权重
- **风格与材质宪章**：严格遵守 [docs/ART_STYLE_AND_DEAI_CONTRACT.md](docs/ART_STYLE_AND_DEAI_CONTRACT.md)（同步自 Wildsbound `RFC-0016`、`DEAI_TEXTURE_GUIDE.md`、`NATURAL_BLOCKS_DEAI_PIXEL_ART_AND_CATEGORY_BIBLE.md` 与 `deai_mc_tex.py`）
- **小模型提示词与工艺库手册**：实证 A/B 对战结论、通用提示词包与 `Muse-Glimmer-1.5` 对齐指南见 [docs/SMALL_MODEL_PROMPT_PLAYBOOK.md](docs/SMALL_MODEL_PROMPT_PLAYBOOK.md)

---

## 1. 仓库结构

```text
wildsbound-mc3d-dataset/
├── README.md
├── docs/
│   ├── ART_STYLE_AND_DEAI_CONTRACT.md      # RFC-0016 + 去 AI 材质七大红线 + 审校子代理必查闸
│   ├── MC_PIXEL_CRAFT_AND_STYLE_TUTORIAL.md # JAPPA×Saint11×Slynyrd×LabPBR 像素手绘教程与五大反防御陷阱
│   ├── battle_v4_plan_then_code.md         # 冻结版「先交 PLAN.md 施工图再写码」通用提示词模板
│   └── SMALL_MODEL_PROMPT_PLAYBOOK.md      # Kimi/DeepSeek/Neon/MiniMax 实证对战、提示词包与小模型对齐指南
├── scripts/
│   ├── dump_antigravity_neon.py        # Track A: 本地 Gemini Neon 视觉审校全量提取
│   ├── dump_codex_rollouts.py          # Track B 原始提取
│   ├── unwrap_track_b.py               # Track B 清洗器（100% 剥离 eval(load(...)) JS 壳）
│   ├── extract_wildsbound_golden.py    # Track C: Wildsbound 封版黄金脚本与审校提取
│   ├── generate_synthetic_defects.py   # Track D v2: 12 类工程+MC 审美故障多模态对照
│   ├── dump_blockbench_mcp.py          # Track E: Blockbench MCP 交互式工具调用轨迹
│   ├── build_track_f_pilot.py          # Track F: 原创 MC Dungeons × Cobblemon 资产打包
│   ├── capture_opus_swarm_logs.py      # Swarm 多智能体完整轨迹快照（写入 gitignored raw_dumps）
│   ├── build_rlvr_prompts.py           # 60 条双模式 RLVR 任务 + 10 题冻结盲考卷
│   ├── validate_and_pack.py            # 泄漏/版权/eval(load 零容忍校验与切分打包
│   └── scrubber.py                     # 路径/IP/密钥脱敏与版权图过滤
├── pilot_assets/
│   ├── deai_mc_tex.py                  # Wildsbound 去 AI 7 阶像素笔刷与 6 通道审计引擎
│   ├── mc3d_craft.py                   # Apache-2.0 洁净室 MC3D 雕塑/世界空间光影/6 通道 LabPBR 工艺库 (v2.2)
│   ├── audit_pilot_deai.py             # v4 门禁：3D 共面 Z-fighting/15 轴 SAT OBB/AST 反防御/反渐变/PBR 分离
│   ├── render_mc3d_board.py            # RayFlock 4 节点 Cycles 六视角 + 骨骼姿态渲染板工具
│   ├── ember_kitsune/                  # Pilot #1: Cobblemon 原创生物（512 Albedo-Only）
│   ├── moss_rune_golem/                # Pilot #2: MC Dungeons 精英怪（512 LabPBR 6ch）
│   ├── warden_ranger_armor/            # Pilot #3: 32 BB 穿戴护甲（512 Albedo-Only）
│   ├── soulfire_runeblade/             # Pilot #4: 经典重武器（512 LabPBR 6ch）
│   └── gilded_dungeon_chest/           # Pilot #5: 交互地牢宝箱（512 Albedo-Only + 开盖验证）
├── colab/
│   ├── train_stage1_sft_pro6000.py     # Stage 1: RTX PRO 6000 96GB 高容量 SFT（r=64 + 可训投影层）
│   ├── train_stage2_grpo_pro6000.py    # Stage 2: 双模式在线 GRPO（disable_adapter 零额外显存 KL）
│   ├── rlvr_reward.py                  # v4 隔离沙箱双模式评分器（3D 共面/SAT OBB/AST 反偷懒/PBR 与 mc3d_craft）
│   └── verifiers/                      # Wildsbound 编译器、审计器、deai_mc_tex 与 mc3d_craft 副本
└── data/                               # 仅追踪轻量报告/考卷；重型图像与 jsonl 由 .gitignore 隔离
    ├── rlvr_prompts.jsonl              # 60 条原创 RLVR 任务（30 albedo_only + 30 labpbr_6ch）
    ├── blind_exam_10.jsonl             # 10 题冻结盲考卷（严禁进入训练集）
    └── dataset_report.json             # 校验统计与零泄漏凭证
```

---

## 2. 六轨数据架构（双执行轨 × 双贴图模式）

- **执行接口双轨**：主力为单文件 Python `.bbmodel` + 贴图脚本与最小 diff（100% 清除 Codex `eval(load(...))` JS 壳），同时在 `colab/rlvr_reward.py` 与 `pilot_assets/` 中原生支持 Apache-2.0 洁净室工艺库 `mc3d_craft.py`（Route B 实证首轮通过率 100%，详见 [docs/SMALL_MODEL_PROMPT_PLAYBOOK.md](docs/SMALL_MODEL_PROMPT_PLAYBOOK.md)），并叠加 ~15% Blockbench MCP 交互式工具调用轨迹（Track E）。
- **贴图双模式与反作弊门禁**：同步覆盖 MC Dungeons / Cobblemon 原版单张手绘 `albedo_only`（`512×512` 7 阶色相偏移 + 模型空间连续宏观光影 + 二值硬透明薄片）与 `labpbr_6ch`（全 6 通道 0 棋盘 0 孤点、`height ∈ [118, 136]`、`normal_min_z >= 242`、`sRGB` 块校验、金属度分离、1px 非金属黑釉凹槽隔离发光，以及反 1D 横条与反量化 2D 线性渐变门禁）。
- **安全与版权门禁**：自动拦截外部参考目录与对比板，脱敏用户名/路径/IP/密钥，`validate_and_pack.py` 检出任意 1 条密钥泄漏或 `eval(load(` 残壳即中止。
- **v5 5/5 Pilot 英雄标杆封版（Track F，20/20 全过）**：全部 5 件原创标杆资产已通过独立双视觉总监审校与升级后确定性门禁零回退验证（零 `sin/cos` 贴图波纹、零 `random` 散点、手绘色号矩阵 `PAINT` + 复合斜面 `slope()` 雕塑，**均分 `9.58 / 10`**）：
  - `ember_kitsune`（`albedo_only`）：**`9.6 / 10 PASS`**
  - `moss_rune_golem`（`labpbr_6ch`）：**`9.6 / 10 PASS`**
  - `warden_ranger_armor`（`albedo_only`）：**`9.5 / 10 PASS`**
  - `soulfire_runeblade`（`labpbr_6ch`）：**`9.6 / 10 PASS`**
  - `gilded_dungeon_chest`（`albedo_only`）：**`9.6 / 10 PASS`**
- **当前打包总量（`data/dataset_report.json`）**：**`818` 条纯净样本**（`751` train / `67` val，`706` 多模态 / `112` 纯文本，覆盖 `75` 件资产、`1,252` 张去重 PNG，最大估算长度 `14,847` tokens，**`0` 拒收 / `0` 泄漏**）。

---

## 3. Google Colab `RTX PRO 6000 Blackwell (96GB)` 训练流程

本地已备齐 `HF_TOKEN` 环境变量与 Colab CLI，可直接将打包后的 `wildsbound_mc3d_colab_pack.tar.gz` 同步至 Colab 或 Hugging Face 私有数据集后执行：

### Step 1：拉取训练脚本并安装依赖
```bash
!git clone git@github.com:BaiTian6641/wildsbound-mc3d-dataset.git /content/repo
!pip install -U torch transformers peft accelerate safetensors pillow numpy huggingface_hub hf_transfer
```

### Step 2：Stage 1 — 高容量 BF16 LoRA + 可训练多模态投影层 SFT
```bash
!python3 /content/repo/colab/train_stage1_sft_pro6000.py \
  --data-dir /content/work/wildsbound_mc3d/data \
  --output-dir /content/outputs/wildsbound-mc3d-sft-lora \
  --epochs 3.0 \
  --lr 3e-5 \
  --lora-r 64 \
  --lora-alpha 128 \
  --grad-accum 16 \
  --max-seq-len 16384
```
> 96 GB 显存下默认开启可训练 Multimodal Projector（`--train-projector`，关闭可传 `--no-train-projector`），如需导出合并后的完整 BF16 权重用于后续重编 `.basalt` 可追加 `--save-merged-bf16`。

### Step 3：Stage 2 — 双模式在线 RLVR / GRPO
```bash
!python3 /content/repo/colab/train_stage2_grpo_pro6000.py \
  --prompts-jsonl /content/repo/data/rlvr_prompts.jsonl \
  --sft-adapter /content/outputs/wildsbound-mc3d-sft-lora/final_adapter \
  --output-dir /content/outputs/wildsbound-mc3d-lora \
  --steps 100 \
  --group-size 4 \
  --lr 5e-6 \
  --beta-kl 0.008
```

### Step 4：盲考验收与回传部署
1. 使用冻结的 `data/blind_exam_10.jsonl` 对比微调前后一次通过率、去 AI 6 通道审计通过率与 RayFlock Cycles 多视角审校均分。
2. 将最终适配器回传至局域网推理节点，在 `Basalt v0.12.0` 启动命令中追加 `--adapter <adapter_dir>,name=wildsbound-mc3d` 即可热挂调用。
