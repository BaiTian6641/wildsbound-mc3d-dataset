# Wildsbound MC-3D v4.2 Cloud Training Handoff

## 1. Release Artifact Summary

- **Target Base Model**: `nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink` (`subfolder="BF16"`)
- **Dataset Version**: `v4.2` (`version_tag: "v4_2"`)
- **Private Hugging Face Dataset Repo**: `TassP0lar/wildsbound-mc3d-dataset-v4.2`
- **Private Output LoRA Repo**: `TassP0lar/muse-glimmer-1.5-mc3d-v4.2-lora`
- **Release Archive**: `wildsbound_mc3d_colab_pack_v4_2.tar.gz` (strict root `wildsbound_mc3d/`, verified via `scripts/v4_2/verify_v4_2_all_gates.py`; exact tarball bytes & SHA-256 recorded on the HF dataset card and `data/v4_2_final/verification_6gates_v4_2.json`)
- **Canonical Manifest, Report & Benchmarks**:
  - `data/dataset_manifest_v4_2.json`
  - `data/dataset_report_v4_2.json`
  - `data/rlvr_prompts_v4_2.jsonl`
  - `data/rsi_3tier_bench.jsonl`
  - `docs/RSI_SKILL_ABLATION_REPORT.md`

### Split Counts & Composition

| Split / File | Records | Notes |
|---|---:|---|
| `data/train_sft.jsonl` | 851 | Native `reasoning_content`, `0` `<think>`, `max_approx_tokens = 18,582 <= 20,480`, explicit `texel_density_tier` on all 7 Pro 200 hero assets |
| `data/val_sft.jsonl` | 86 | Strict holdouts: `coral_pangolin` (Route A 3-stage + R1->R2 rework), `06_moonlit_bloom_cluster`, `gathering/honey_hive` |
| `data/train_dpo.jsonl` | 169 | `44/44` legacy boilerplate DPO rewritten + 26 new neutral visual contrasts; `longer_response_wins = 85/169 (50.30%)`, `0` boilerplate |
| `data/val_dpo.jsonl` | 27 | `longer_response_wins = 14/27 (51.85%)`; `0` shared train/val images |
| `data/rlvr_prompts_v4_2.jsonl` | 447 | 423 verified v4.1 prompts + 24 fresh unseen `uniform_24x_32x` anti-mixel & sparse-curve prompts (`0` overlap with SFT/DPO/exams) |
| `data/rsi_3tier_bench.jsonl` | 18 | 6 canonical MC-3D tasks × 3 tiers (`tier1_vanilla`, `tier2_skill_guided`, `tier3_ref_and_critique`) |
| `data/blind_exam_10.jsonl` | 10 | Frozen single-asset evaluation set (strictly excluded from training) |
| `data/blind_spatial_exam.jsonl` | 96 | Frozen 3D spatial reasoning evaluation set (strictly excluded from training) |
| `data/images/*.png` | 899 | Exact 1:1 bijection with referenced images (`0` unreferenced PNGs, `0` magenta pixels on all 87 v4.1/v4.2 boards) |

---

## 2. What Changed in v4.2 (7/7 3-Stage Pro 200 Seals + Zero-Boilerplate DPO + `Neon High` Benchmark)

### A. All 7/7 Codex Pro 200 3-Stage Hero Production Assets (`gpt-6.3-astra --effort persistent`)
Every asset passed independent `#0` visual review at every stage (`W1/W2 -> #0 -> T2 -> #0 -> A1/Lookdev -> #0`) with `0` upstream lock drift, sparse animator-editable Bezier + Catmull-Rom curves (`< 5%` linear, `0` non-root position/scale), and lossless raw trajectory archiving (`data/v4_2_work/codex_trajectories_export/trajectory_manifest.json`):

| Asset | Split | `texel_density_tier` | Stage-1 `W1/W2` | Stage-2 `T2` | Stage-3 `A1` / Lookdev | Key Verified Metrics |
|---|---|---|---:|---:|---:|---|
| `moonveil_ferret` | `train` | `uniform_24x_32x` | `9.5` (W2.2 `256×128`) | `9.5` | **`9.71`** | `1.925 px/BB`, `1.220×`, `6×5 px` eyes; `749` kfs (`0.00%` lin), `+3.04 BB` pounce, `RLVR 0.97` |
| `sunforged_paladin_armor` | `train` | `uniform_24x_32x` | `9.55` (BB MCP) | **`9.63`** (BB MCP) | **`9.69`** (BB MCP) | `256×256`, `2.00 px/BB` `1.00×`, `51` colors, `71.4%` quiet, `0` metallic mud; `554` kfs (`4.33%` lin), `557` 96 Hz samples `OK` |
| `basalt_warder` | `train` | `uniform_24x_32x` | `9.6` (BB MCP) | `9.5` (BB MCP) | **`9.64`** (BB MCP) | `384×384`, `2.00 px/BB` `1.00×`, `58` colors, `75.7%` quiet; `660` kfs (`4.85%` lin), `+3.06 BB` lift, `+0.34 BB` slam, `RLVR 0.97` |
| `runic_warden_shrine` | `train` | `uniform_24x_32x` | `9.5` | **`9.6`** (Lookdev) | — (Static Shrine) | `384×384`, `2.11 px/BB`, nuclear orange `4,693 -> 0`, `73.02%` quiet |
| `coral_pangolin` | **`val`** | `hd_76x_97x` (Route A) | `9.3` | `9.4` | `R1 8.8 ->` **`R2 9.6`** | Zero-dep Route A; `curl_guard` `22.0 -> 17.97 BB`, front armor `42.4% -> 71.6%`, `650` kfs (`0%` lin), `RLVR 1.0000` |
| `mossback_stagling` | `train` | `hd_76x_97x` | `9.3` | `9.4` | **`9.5`** | `512` kfs (`0.78%` lin), 39° orbital eyes, volumetric 3D moss |
| `frostpaw_fox` | `train` | `hd_76x_97x` | `9.3` | `9.3` (`Painted/`) | **`9.4`** | Canonical `Painted/Model/frostpaw_fox.bbmodel`, `881` kfs (`0.57%` lin), `+7.93 BB` pounce, `RLVR 0.97` |

### B. Zero-Boilerplate DPO + 21-Evaluation RSI & `Gemini Neon (High)` vs `(XHigh)` Empirical Suite
- **44/44 Legacy Boilerplate DPO Replaced**: Zero template-padded fallback phrases survive anywhere in `train_dpo.jsonl` or `val_dpo.jsonl` (enforced by Gate 2).
- **26 New Neutral-Rendered Visual DPO Pairs**: 6/6 v4.2 Twin-Track diffs, 8 controlled `Gemini Neon (High)` vs `(XHigh-degraded)` & `GPT-6.3-astra` contrasts, 9 Historical Codex 3-Stage Replay & RSI contrasts, and 3 anti-mixel / visual-gate contrasts (`50/50` length parity & balanced A/B image ordering).
- **Honest Provenance Tagging (`docs/RSI_SKILL_ABLATION_REPORT.md`)**: Documented Antigravity's `extra high` (`XHigh`) client-to-server parameter degradation (`828` vs `1,050` thinking chars/turn; `+2.52` to `+3.10` jump under `Gemini Neon (High)` confirmed across both `Neon High` and cross-family `Carbon High` blind judges). All prior `XHigh` outputs are tagged `gemini-4-neon-xhigh-degraded`, while verified `Gemini Neon (High)` wins (`frostpaw_fox T2` `9.25` dual-family mean, `Palico_Hope T2 2×2+Gold` `#1` `8.86` dual-family mean) are included cleanly.

---

## 3. Offline 6-Gate Release Verification (100% PASS on Freshly Unpacked Archive)

Run `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 scripts/v4_2/verify_v4_2_all_gates.py`:
1. **Gate 1 (Official Muse-Glimmer Jinja Template & Hygiene)**: `937` SFT, `956` collator slices, `196` DPO; `max_approx_tokens = 18,582 <= 20,480`; `0` `<think>`, `0` copyright lectures, `0` `<|patch|>` mismatches.
2. **Gate 2 (DPO Self-Test, Length Debiasing & Zero Boilerplate)**: `train_stage1_5_dpo_pro6000.py --selftest --strict-length-gate` PASS; `train` `50.30%` (`85/169`), `val` `51.85%` (`14/27`), `18/18` sub-tracks balanced, `0` `_ihash`, `0` banned boilerplate.
3. **Gate 3 (Code, Shell, Notebook & Verifiers)**: `11` `.py` compiled, `bash -n colab/run_aws_g7e_spot.sh` PASS, `Wildsbound_MC3D_v4_2_Pro6000_Train.ipynb` (`8` cells), `rsi_3tier_bench.jsonl` (`18` rows), `mc_spatial` + `mc3d_craft 3.6.0` + `rlvr_reward` import smoke PASS.
4. **Gate 4 (Manifest, Zero-Leak, Holdouts, Hero Tiers & 50/50 Hardcases)**: `verify_manifest` PASS on all `10` declared files; `cross_stage_zero_asset_leak = True`, `shared_train_val_images = 0`, `coral_pangolin` & `06_moonlit_bloom_cluster` isolated in `val`, all 7 hero `texel_density_tier` tags verified, `50/50` hardcases live-executed in `mc3d_craft 3.6.0`, `0` MCP missing parent bones.
5. **Gate 5 (Image Integrity)**: `899/899` PNGs verified readable, `87/87` v4.1+v4.2 boards verified `magenta_px = 0`, `0` orphan PNGs.
6. **Gate 6 (Tarball & Security)**: Strict `wildsbound_mc3d/` root prefix, `0` `.DS_Store`/`__pycache__`/`.pyc`, `0` secret/token/local-username leaks.

---

## 4. Cloud Training Launch Instructions (User-Triggered Only — Not Auto-Launched)

### Option A: AWS `g7e.2xlarge` / `g7e.4xlarge` Spot (`RTX PRO 6000 Blackwell 96GB`)

```bash
export HF_TOKEN="hf_..."
# Optional: export UPLOAD_MERGED_BF16=1
git clone git@github.com:BaiTian6641/wildsbound-mc3d-dataset.git ~/wildsbound-mc3d-dataset
cd ~/wildsbound-mc3d-dataset/colab
bash run_aws_g7e_spot.sh v4_2
```

### Option B: Google Colab G4 (`RTX PRO 6000 Blackwell 96GB`)

Open `colab/Wildsbound_MC3D_v4_2_Pro6000_Train.ipynb`, add `HF_TOKEN` in Colab Secrets, and run Cells 1–7 sequentially (pulls `wildsbound_mc3d_colab_pack_v4_2.tar.gz` from `TassP0lar/wildsbound-mc3d-dataset-v4.2` and backs up adapters + eval reports to `TassP0lar/muse-glimmer-1.5-mc3d-v4.2-lora`).
