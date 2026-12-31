# Wildsbound MC-3D v4.1 Cloud Training Handoff

## 1. Release Artifact Summary

- **Target Base Model**: `nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink` (`subfolder="BF16"`)
- **Dataset Version**: `v4.1` (`version_tag: "v4_1"`)
- **Private Hugging Face Dataset Repo**: `TassP0lar/wildsbound-mc3d-dataset-v4.1`
- **Private Output LoRA Repo**: `TassP0lar/muse-glimmer-1.5-mc3d-v4.1-lora`
- **Release Archive**: `wildsbound_mc3d_colab_pack_v4_1.tar.gz`
  - **Size**: `558.71 MB` (`585,848,062` bytes, `872` members, strict root `wildsbound_mc3d/`)
  - **SHA-256**: `649b83fba46d1522dc56d9dd1fbd74b55d55ebd58a143f1cb43d80509889b71c`
- **Canonical Manifest & Report**:
  - `data/dataset_manifest_v4_1.json`
  - `data/dataset_report_v4_1.json`

### Split Counts & Composition

| Split / File | Records | Notes |
|---|---:|---|
| `data/train_sft.jsonl` | 831 | Native `reasoning_content`, weights in `[0.55, 2.40]`, `0` `<think>` |
| `data/val_sft.jsonl` | 81 | `91.36%` 3D modeling / critique / MCP / hardcases / spatial; `8.64%` (`7`) `track_h_v2` |
| `data/train_dpo.jsonl` | 149 | Mixed multimodal + text-only hardcases; `longer_response_wins = 74/149 (49.66%)` |
| `data/val_dpo.jsonl` | 21 | `longer_response_wins = 11/21 (52.38%)`; zero shared images with train |
| `data/rlvr_prompts_v4_1.jsonl` | 423 | `176/176` Route B verified (`0.97`, `0` err), `8/8` spatial sentinels |
| `data/blind_exam_10.jsonl` | 10 | Frozen single-asset evaluation set (strictly excluded from training) |
| `data/blind_spatial_exam.jsonl` | 96 | Frozen 3D spatial reasoning evaluation set (strictly excluded from training) |
| `data/images/*.png` | 838 | Exact 1:1 bijection with referenced images (`0` unreferenced PNGs) |

---

## 2. Purification, Multi-Stage Distillation & Twin-Track Execution-Gap Findings

### Purged Legacy Defects (118 SFT + 33 DPO Dropped)
- Dropped all `50` broken `track_e_v4_mcp_mt` rows (orphan cubes, protruding-eye praise, fake Turn-2 loop); retained `77` clean `track_e_v2` rows and added `2` verified real-image 2-turn Blockbench MCP chains (`waystone_guild_hearth` live-replayed 12-call, `moonveil_ferret` 17-call parent-bone verified; `0` missing parent bones).
- Purged `57` polluted `track_d_v2` rows (`26` `.mean`/`.median` flat fills, `15` undefined `clean_orphans`, `15` comment-only ramp stubs, `1` `sand_se_foot`) and all `33` matching polluted legacy `track_d_dpo_*` rows.
- Rebuilt and runtime-executed all `50/50` `track_d_v4_hardcase` snippets and `21` hardcase DPO pairs against `colab/verifiers/mc3d_craft.py` (`v3.6.0`).
- Cleaned `track_c_v4_1_w1w2_rig_blockout` (`20 -> 10`: dropped `7` static zero-delta poses, `2` duplicate treasure nodes, `1` protruding-eye `wiggler`; recomputed exact `ortho%` from `CUBES`; capped weight at `0.55`).
- Fixed `v4_astra_gold_endemic_vigorwasp_paint_t2` honesty (geometry-locked T2 brushwork over legacy `0.05 BB` proud eye cubes) and removed duplicate `ember_kitsune` script exposure.
- Quarantined all flawed one-shot creature, armor, and shrine textures out of positive SFT and converted them into ruthless Visual Critic SFT (`14` records) and Contrastive Visual DPO (`12` single-board + `12` dual-image neutral-rendered pairs).

### Verified Multi-Stage & Weapon Additions
- **3 Verified `9.3/10` Multi-Stage `W1/W2` Artist Workflow Trajectories** (`GPT-6.3-Astra / persistent`, live Blockbench 5.2.4 `validate_model` `ok=true, findings=[], detached=0`):
  - `frostpaw_fox` (`train_sft`, `71` cubes, `26` bones, `0` multi-axis, `65.97%` unpadded / `93.84%` padded UV, `35×36 px` eye islands, `0°–22°` seated jaw hinge).
  - `mossback_stagling` (`train_sft`, `81` cubes, `24` bones, `0` multi-axis, `-21%` forehead width, `51.08%` UV, `40×31 px` eye islands, volumetric 3D moss).
  - `coral_pangolin` (`val_sft` holdout, Route A zero-dependency standalone, `84` cubes, `17` bones, `0` multi-axis, `55.24%` unpadded / `83.29%` padded UV, `40×32 px` cheek/eye islands, `385`-frame 96Hz curl sweep `100%` OBB connected).
- **1 Verified Sealed Weapon Benchmark**: `dread_halberd` (`9.5/10`, `mc3d_craft` v3.6 `labpbr_6ch`, RLVR `0.96`, `errors=[]`) plus R2 -> sealed rework chain.

### Controlled Twin-Track Execution-Gap Audit (`Astra Persistent` vs `Gemini Neon / Carbon`)
All 4 controlled pairs used byte-identical prompts and were re-rendered through the same neutral renderer (`1152×808`, identical camera/backdrop/shader/title `"3D Model Evaluation View"`, `magenta_px=0`, randomized 50/50 A/B order, clean-room anonymized for Pairs 03–04) so Visual DPO cannot shortcut on board typography or chrome:

| Pair | Asset (Clean-Room ID) | Gold Track (`GPT-6.3-Astra / persistent`) | Challenger Track | Gap | Core Execution-Gap Pattern |
|---|---|---:|---:|---:|---|
| 01 | `frostpaw_fox` (W1W2) | `9.3 / 10` | `Gemini Neon (XHigh)`: `7.4 / 10` | `+1.9` | Prose hallucination vs pixels: flat rectangular bib, hollow slat ears, duckbill jaw, `2.74×` smaller eye UV (`23×20` vs `35×36`) |
| 02 | `moonveil_ferret` (W1W2) | `8.1 / 10` (W2.0; W2.1 rescaled to `~31 BB`) | `Gemini Carbon (High)`: `6.8 / 10` | `+1.3` | `16/72` multi-axis shards, `17×13` starved eyes collapsing to 2–3 px smudge in side profile, `2.33×` scale drift |
| 03 | `winged_insect_swarm` (W1W2) | `9.8 / 10` | `Gemini Neon (XHigh)`: `6.4 / 10` | `+3.4` | Cleaver wings (`AR 1.49:1`, mirror-locked), buried eyes, inverted antenna sign, inverted V-tuck burst (`-24%` span), single-camera shelf collapse |
| 04 | `feline_camp_companion` (W1W2, `val` holdout) | `9.3 / 10` | `Gemini Carbon (High)`: `4.9 / 10` | `+4.4` | Checklist self-certification blindness: dead charcoal visor slits on blank brick face, curved/arched props collapsed into flat planks & boxes |

---

## 3. Offline 6-Gate Release Verification (100% PASS on Freshly Unpacked Archive)

Executed via `scripts/v4_1/verify_v4_1_all_gates.py` against a freshly extracted temp directory:

1. **Gate 1 (Official Muse-Glimmer Jinja Template & Hygiene)**: PASS — `912` SFT records, `931` multi-turn collator prefix slices, and `170` DPO pairs rendered cleanly through `muse_glimmer_chat_template.jinja`; `max_approx_tokens = 17,491 <= 20,480`, `0` `<think>`, `0` copyright lectures, `0` `<|patch|>` mismatches.
2. **Gate 2 (DPO Self-Test, Length Debiasing & Shortcut Audit)**: PASS — `train_stage1_5_dpo_pro6000.py --selftest --strict-length-gate` PASS; `train` `longer_response_wins = 0.4966` (`74/149`), `val = 0.5238` (`11/21`), all `14` sub-tracks in `[0.4286, 0.5238]`, `_ihash = 0/0`, `Astra × Opus = 0`.
3. **Gate 3 (Code, Shell & Verifier Smoke)**: PASS — `11` `.py` files compiled cleanly, `bash -n colab/run_aws_g7e_spot.sh` PASS, `mc_spatial`, `mc3d_craft 3.6.0`, and `rlvr_reward` v5.2 import smoke PASS.
4. **Gate 4 (Manifest, Zero-Leak, Anti-Pollution, MCP & 50/50 Hardcase Execution)**: PASS — official `verify_manifest` verified SHA-256 and counts for all `9` files; `cross_stage_zero_asset_leak = True`, `shared_train_val_images = 0`, `0` forbidden legacy tokens, `0` `track_d` pollution, `0` MCP missing parent bones, `50/50` hardcase Python snippets executed against unpacked `mc3d_craft 3.6.0`.
5. **Gate 5 (Image Integrity)**: PASS — `838/838` referenced PNGs decoded in Pillow, `26/26` new v4.1 neutral/Astra boards verified `magenta_px = 0`, `0` unreferenced PNGs.
6. **Gate 6 (Tarball Structure & Security)**: PASS — `872` members strictly rooted at `wildsbound_mc3d/`, `0` `.DS_Store`/`__pycache__`/`.pyc`, `0` secret/token/local-username leaks.

---

## 4. Cloud Training Launch Instructions

### Option A: AWS `g7e.2xlarge` / `g7e.4xlarge` Spot (`RTX PRO 6000 Blackwell 96GB`)

Run inside `tmux` on the EC2 instance (never embed `HF_TOKEN` in EC2 user-data):

```bash
export HF_TOKEN="hf_..."
# Optional: set UPLOAD_MERGED_BF16=1 to also upload the full 60GB merged BF16 checkpoint
git clone git@github.com:BaiTian6641/wildsbound-mc3d-dataset.git ~/wildsbound-mc3d-dataset
cd ~/wildsbound-mc3d-dataset/colab
bash run_aws_g7e_spot.sh v4_1
```

Pipeline stages executed automatically by `run_aws_g7e_spot.sh v4_1`:
1. Downloads and verifies `wildsbound_mc3d_colab_pack_v4_1.tar.gz` + `dataset_manifest_v4_1.json`.
2. Runs CPU pre-flight `train_stage1_5_dpo_pro6000.py --selftest`.
3. **Stage 1 SFT**: BF16 LoRA (`r=64`, `alpha=128`, top-6 Vision Tower LoRA `r=16`, trainable Multimodal Projector, `max_seq_len=20480`, `epochs=2.0`, `lr=2e-5`, `weighted_replace`).
4. **Stage 1.5 Mixed Multimodal + Hardcase DPO**: RPO-stabilized (`beta=0.10`, `sft_alpha=0.15`, `lr=4e-6`, `epochs=1`, exact Stage-1 cached reference log-probs with zero extra VRAM).
5. **Stage 2 RLVR v5.2 GRPO**: `40` steps, `group_size=4`, `kl_ref_mode=base_model`, `lr=1.5e-6`, `beta_kl=0.008`, `rlvr_prompts_v4_1.jsonl`, exports merged BF16.
6. **Stage 3 Blind Eval**: `eval_suite_pro6000.py` (`96q` spatial + held-out DPO val + blind 3D assets + static regression) and uploads adapters/reports + `TRAINING_COMPLETE` marker to `TassP0lar/muse-glimmer-1.5-mc3d-v4.1-lora`.

### Option B: Google Colab G4 (`RTX PRO 6000 Blackwell 96GB`)

Open `colab/Wildsbound_MC3D_v4_1_Pro6000_Train.ipynb`, set `HF_TOKEN` via Colab Secrets (`userdata.get("HF_TOKEN")`), and execute cells sequentially (downloads the same `wildsbound_mc3d_colab_pack_v4_1.tar.gz` from `TassP0lar/wildsbound-mc3d-dataset-v4.1`).

---

## 5. Resumable Codex CLI Sessions for Optional v4.2 Expansion (T2/A1)

During Wave 2C, the OpenAI API key (`$300` budget) reached `Quota exceeded` at `2026-12-31T21:48:55Z`. All 5 `GPT-6.3-Astra / persistent` sessions remain intact in local `~/.codex/sessions/` (indexed in `data/v4_1_work/astra_persistent_v2/sessions.json`) for optional v4.2 T2 hand-painting and A1 24fps FK animation expansion once API quota is replenished:

| Asset | Session ID (`codex exec resume <ID>`) | Saved State |
|---|---|---|
| `frostpaw_fox` | `01a2cde2-6cf6-77f2-9bc9-ce89c987e80c` | W1/W2 locked (`9.3/10 PASS_TO_T2`, Blockbench 5.2.4 valid); early T1a–d eye/coat drafts under `.t2work/` |
| `mossback_stagling` | `01a2cde2-c980-7510-a472-9e7bb7bea59d` | W1/W2 locked (`9.3/10 PASS_TO_T2`, Blockbench 5.2.4 valid); ready to start Stage 2 T1/T2 |
| `coral_pangolin` | `01a2cde2-d10d-7f60-a016-79ce61fc992b` | W1/W2 locked (`9.3/10 PASS_TO_T2`, Route A standalone, Blockbench 5.2.4 valid); ready for Stage 2 T1/T2 |
| `moonveil_ferret` | `01a2cde2-bf1b-78c3-86dc-149ac20d182f` | W2.1 rescaled to `~31 BB` (`69` cubes, `48.94%` UV, `0` Z-fight, 51-sample jaw sweep); ready for final W2.1 board -> audit -> T2 |
| `runic_warden_shrine` | `01a2ce10-1324-7551-b75c-82e3f0b3f8ca` | W2 clay build + Blender Lookdev scripts written; ready to render W2 clay -> T2 -> clean moonlight courtyard Lookdev |
