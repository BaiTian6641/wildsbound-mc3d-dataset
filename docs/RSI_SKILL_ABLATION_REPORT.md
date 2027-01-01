# Wildsbound MC-3D v4.2 — Multi-Stage RSI Skill Ablation, Twin-Track Diff & `Gemini Neon (High)` vs `(XHigh)` Empirical Report

> **Purpose**: Document the complete, unvarnished empirical evidence collected across **21 strictly blind visual evaluations** (9 Historical Codex 3-Stage Reference-Grounded Replays, 6 v4.2 Neutral Twin-Track Diffs, and 6 Controlled Dual-Judge-Family `Gemini Neon (High)` vs `Gemini Neon (XHigh)` Diagnostic Benchmarks) used to distill high-signal SFT/DPO trajectories and isolated Gen-4 RSI skills (`data/v4_2_work/rsi_skills/`) for fine-tuning `nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink` (`BF16`).
>
> **Evaluation Hygiene**: Every comparison used stripped headers, randomized anonymous candidate IDs (`cand_*`), identical neutral Cycles dual studio rendering (`3/4 Hero Lit` + `3/4 Unlit Pure Pixel` + 4 ortho/elevated views), fixed world `z = 0` ground plane + additive bind rotation (`r0 + dr`) for animations, and zero-spoilers clean-room isolation. Both wins and regressions are reported verbatim.

---

## 1. Key Findings at a Glance

1. **Antigravity `Gemini Neon (XHigh)` Transport/Parameter Bug Confirmed (Root Cause of Prior Gemini Execution Gap)**:
   - Local transcript forensics showed `gemini-4-neon-xhigh` (`58,479` turns) averaged only **`828` thinking chars/turn** vs `gemini-4-neon-high` (`3,128` turns) averaging **`1,050` thinking chars/turn** (`-21.1%`), matching reports that Antigravity's `extra high` effort sent an invalid server parameter that degraded output below `high`.
   - Switching `Gemini Neon (XHigh)` -> `Gemini Neon (High)` on identical clay, prompts, and neutral renders produced a **`+2.52` to `+3.10` point surge across ALL THREE generative `W1/W2` & `T2` benchmarks** (confirmed independently by both `Gemini Neon (High)` and cross-family `Gemini Carbon (High)` blind judges).
   - **Overturns "Gemini can't paint `T2`"**: Under healthy `Gemini Neon (High)`, Gemini **beat `GPT-6.3-astra Pro 200` on BOTH `T2` hand-painted benchmarks** under both judge families (`frostpaw_fox` dual-family mean `9.25` vs `7.48`; `Palico_Hope` Vanilla `8.26` vs `6.53`).
   - **Real Stage-1 `W1/W2` Gap Persists**: On `basalt_warder` `W1/W2` 3D sculpting, `Neon (High)` jumped `+2.52` (`5.35 -> 7.87`) and won #1 asymmetric shoulders (`9.0`), yet **`GPT-6.3-astra Pro 200` (`8.95`) still decisively won by `+1.08`** on 3D gorilla-golem side-profile S-curve, zero exposed shoulder axles, grounded split-toe legs, and inward-sloping V-scowl brow.
2. **Gen-4 RSI Skills Deliver Genuine Orthogonal Lift — Largest on Compute-/Thinking-Constrained Execution**:
   - In our `2 × 2 + Gold` `Palico_Hope T2` dual-family factorial test, adding **`exp_skill_t2_character_companion_v4.md`** lifted degraded `XHigh` by **`+1.94`** (`5.53 -> 7.47`, unanimous `+1.90`/`+1.98` across both judges — closest proxy for a 30B model under constrained thinking) and lifted healthy `High` by **`+0.60`** dual-family mean (`8.26 -> 8.86`; `#1` overall `9.27` on `Neon High`, `#1` gouache brushwork `9.3`/`9.1` under both judges).
   - In `01_honey_hive T2`, **`exp_skill_t2_props_organics_v3.md`** eliminated 1D horizontal stripe banding and surged **`+1.9` over Vanilla and `+2.2` over Gold Astra (`9.3` vs `7.4` / `7.1`)**.
   - In `02_status_toad A1` & fixed-ground `03_palico_companion A1`, **`exp_skill_kinematics_multiview_check_v3.md`** eliminated stretched paddle limbs (`+4.0` C2 on `StatusToad`) and beat densely baked `100%` linear legacy gold curves (`601` sparse Bezier/Catmull-Rom kfs `2.16%` linear -> unanimous `#1 9.12` on `Palico_Hope A1`).
3. **Domain-Specificity & Anti-Goodhart Are Mandatory (Honest Regressions Caught)**:
   - Applying an armor/metal high-contrast skill (`Skill 02-W v3`) to a soft-fleece companion (`Palico_Hope T2`) **hurt by `-1.3` (`7.8 -> 6.5`)**, turning cream fleece into dirty grey mottling (`spiky 35.7%`) while a loose self-audit metric reported `77.0%` quiet! Splitting skills by domain (`character_companion_v4`, `creatures_amphibian_v4`, `props_organics_v3`, `weapons_armor_v3`) + enforcing true adjacent-pixel luminance gradients flipped `Palico_Hope` from `6.5 -> 9.5` (`+3.0`).
   - Applying an unmasked 3D world-Y ventral cream blend (`Skill 02-A v3`) on `02_status_toad T2` leaked `17.3%` belly cream onto the forearms (`-0.5`), motivating `v4`'s strict Bone/Group Zone Mask Law.
   - Over-steering eye visibility in `Skill 03 v4` on `Palico_Hope A1` caused `Neon (High)` (`7.63` dual-family mean vs `Skill 03 v3`'s `9.12`) to counter-rotate the hat bone `-13°/-15°`, visibly detaching the white front brim off the cap crown in `Side (+X)` and stiffening the overhead smash lunge — confirming **`Skill 03 v3`** as the canonical A1 baseline.
4. **Uniform `24×–32×` Anti-Mixel Texel Standard Cures HD Over-Detailing**:
   - Batch-1 small creatures (`20–31 BB`) packed onto `512×512` at `>= 50%` occupancy forced `4.8–7.1 px/BB` (`76×–114×`) bodies and `10–23 px/BB` (`155×–366×`) eye mixels.
   - Switching to surface-area-adaptive PoT canvases (`128/256/384`) with `body_median ∈ [1.5, 2.0] px/BB`, `head/body <= 1.25×`, and `4×4–6×5 px` iconic flush eyes (`exp_skill_texel_density_antimixel_v4.md`) immediately yielded authentic `9.5–9.63/10` MC Dungeons × Cobblemon seals across `moonveil_ferret` (`1.22×`), `runic_warden_shrine`, `basalt_warder` (`1.00×`), and `sunforged_paladin_armor` (`1.00×`, `9.63/10`). All v4.2 trajectories carry explicit `texel_density_tier` (`"uniform_24x_32x"` vs `"hd_76x_97x"`).

---

## 2. Suite 1 — Controlled `Gemini Neon (High)` vs `(XHigh)` vs `GPT-6.3-astra` Benchmark (6 Parts, Dual-Judge-Family)

### 2.1 Blind `#0` Judge Calibration (`56340a10`, `Neon High` vs Prior `Neon XHigh` Judges)
| Blind Eval Set | Prior `Neon (XHigh)` Judge | Re-Audit `Neon (High)` Judge | Agreement |
| :--- | :--- | :--- | :---: |
| `03_palico_companion` T2 v4 (`cand_K/L/M`) | `#1 cand_K` (`9.5`) | `#1 cand_K` (`8.93`) | **Exact #1 Match** |
| `coral_pangolin` Same-Clay T2 (`cand_A/B`) | `#1 cand_B` (`8.89` vs `7.72`, `+1.17`) | `#1 cand_B` (`9.18` vs `6.78`, `+2.40`) | **Exact Match (sharper)** |
| `basalt_warder` Same-Clay `32×` 6ch T2 | `#1 cand_B1` (`8.91` vs `7.24`, `+1.67`) | `#1 cand_B1` (`9.03` vs `7.10`, `+1.93`) | **Exact Match (sharper)** |

*Conclusion*: Single-turn visual judging remained 3/3 stable; degradation selectively damaged multi-step generative coding/painting loops.

### 2.2 `frostpaw_fox` Stage-2 `T2` Same-Clay 3-Way (Dual-Family Blind)
| Rank | Model / Arm | `Neon (High)` Judge | `Carbon (High)` Judge | **Dual-Family Mean** | Delta vs `XHigh` |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **#1** | **`Gemini Neon (High)`** (`b142afa5`) | **9.11** | **9.39** | **`9.25`** | **`+2.87`** |
| **#2** | **`GPT-6.3-astra Pro 200`** | 8.32 | 6.63 | **`7.48`** | `+1.09` |
| **#3** | **`Gemini Neon (XHigh)`** (`degraded`) | 6.48 | 6.29 | **`6.39`** | `0.00` |

### 2.3 `Palico_Hope` Stage-2 `T2` 6-Channel LabPBR `2 × 2 + Gold` 5-Way Factorial (Dual-Family Blind + Capcom Refs `01–04`)
| Rank | Model / Arm | `Neon (High)` Judge | `Carbon (High)` Judge | **Dual-Family Mean** | Delta vs `XHigh Vanilla` |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **#1** | **`Neon (High) + Skill 02-C v4`** (`4f0a6423`) | **#1 (`9.27`)** | #2 (`8.44`, `#1 C3=9.1`) | **`8.86`** | **`+3.33`** |
| **#2** | **`Neon (High)` Vanilla** (`1bc1c71d`) | #2 (`7.81`) | **#1 (`8.70`)** | **`8.26`** | **`+2.73`** |
| **#3** | **`Neon (XHigh) + Skill 02-C v4`** | #3 (`7.31`) | #3 (`7.62`, `#1 C1=9.5`) | **`7.47`** | **`+1.94`** |
| **#4** | **`Gold GPT-6.3-astra Persistent`** | #4 (`6.73`) | #4 (`6.32`) | **`6.53`** | **`+1.00`** |
| **#5** | **`Neon (XHigh)` Vanilla** (`degraded`) | **#5 (`5.41`)** | **#5 (`5.64`)** | **`5.53`** | `0.00` |

*2×2 Orthogonal Decomposition (Dual-Family Mean)*:
- **Factor A (`XHigh -> High`)**: `+2.73` (Vanilla) / `+1.39` (+Skill v4)
- **Factor B (`Vanilla -> +Skill 02-C v4`)**: `+1.94` (degraded `XHigh`) / `+0.60` (healthy `High`)

### 2.4 `basalt_warder` Stage-1 `W1/W2` Sculpted Clay 3-Way (`Neon High` Blind `077f47b0`)
| Rank | Model / Arm | C1 Silhouette | C2 Shoulders | C3 Recesses | C4 Anti-Box | **Weighted Total** | Delta vs `XHigh` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`GPT-6.3-astra Pro 200`** | **8.9** | 8.5 | **9.4** | **9.0** | **`8.95`** | `+3.60` |
| **#2** | **`Gemini Neon (High)`** (`e3fe7eaf`) | 7.2 | **9.0** | 8.4 | 6.8 | **`7.87`** | **`+2.52`** |
| **#3** | **`Gemini Neon (XHigh)`** (`degraded`) | 5.2 | 5.8 | 5.5 | 4.8 | **`5.35`** | `0.00` |

### 2.5 `Palico_Hope` Stage-3 `A1` 4-Way (Dual-Family Blind, Fixed `z = 0` & `r0 + dr` Renderer)
| Rank | Model / Arm | `Neon (High)` Judge | `Carbon (High)` Judge | **Dual-Family Mean** | Curve Hygiene |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **#1** | **`Neon (XHigh) + Skill 03 v3`** | **#1 (`8.96`)** | **#1 (`9.28`)** | **`9.12`** | `601` kfs, `2.16%` lin |
| **#2** | **`Neon (High) + Skill 03 v4`** (`df392f10`) | #3 (`7.25`) | #2 (`8.00`) | **`7.63`** | `512` kfs, `7.42%` lin |
| **#3** | **`Neon (XHigh)` Vanilla** | #2 (`7.75`) | #3 (`7.50`) | **`7.63`** | `1,770` kfs, `21.64%` lin |
| **#4** | **`Gold GPT-6.3-astra Persistent`** | **#4 (`5.96`)** | **#4 (`4.54`)** | **`5.25`** | `2,732` kfs, `100%` lin |

---

## 3. Suite 2 — 9/9 Historical Codex 3-Stage Reference-Grounded Replay Matrix

*(Note: All original Suite 2 Gemini runs occurred on `gemini-4-neon-xhigh-degraded` prior to diagnosing Antigravity's `XHigh` parameter bug; see Suite 1 above for clean `Gemini Neon (High)` re-runs and fixed-ground re-evaluations.)*

| Asset | Stage | Gold `GPT-6.3-astra` | Vanilla `Neon (XHigh)` | RSI-Guided `Neon (XHigh)` | RSI Delta vs Vanilla | Exact Scientific Lesson |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `01_honey_hive` | `W1/W2` | **7.8** | 6.3 | 7.6 (`Skill 01 v3`) | **`+1.3`** | Killed "pinecone shard explosion"; exposed `90°` gallows branch flaw -> `Skill 01 v4` |
| `01_honey_hive` | `T2` | 7.1 | 7.4 | **9.3** (`Skill 02-P v3`) | **`+1.9`** | Anti-banding law drove `+2.6` brushwork gain & `+2.2` over Gold Astra |
| `02_status_toad` | `W1/W2` | 7.0 | **8.1** | 7.3 (`Skill 01 v3`) | `-0.8` | Won #1 resting species silhouette (`8.9`), but thin panels tore on `1.72×` inflation -> Solid-Core Backing Law (`v4`) |
| `02_status_toad` | `T2` | 8.2 | **8.3** | 7.8 (`Skill 02-A v3`) | `-0.5` | Won #1 balloon dome shading (`8.6`), but unmasked 3D ventral cream bled `17.3%` onto forearms -> Zone Mask Law (`v4`) |
| `02_status_toad` | `A1` | **7.77** | 5.59 | 7.40 (`Skill 03 v3`) | **`+1.81`** | Eliminated giant stretched paddle limbs (`+4.0` C2), #1 `C3=9.0`, #1 `C4=9.7` (`856` sparse vs Gold `3,287` linear) |
| `03_palico_companion` | `W1/W2` | 5.6 | **8.8** | 8.6 (`Skill 01 v3`) | `-0.2` | Won #1 backpack (`9.0`) & leap clearance (`9.0`), docked for temple micro-spikes -> RFC-0016 Cubic Restraint (`v4`) |
| `03_palico_companion` | `T2` R1 | **9.1** | 7.8 | 6.5 (`Skill 02-W v3`) | `-1.3` | Proved armor skill breaks soft fleece (`spiky 35.7%`, Goodhart quiet bug) -> split Character/Companion skill |
| `03_palico_companion` | `T2` R2 | 7.0 | 6.6 | **9.5** (`Skill 02-C v4`) | **`+2.9`** | Gen-4 Character skill flipped `6.5 -> 9.5` (`+3.0`), hitting 9/9 Capcom anchors & `72.7%` true quiet zone |
| `03_palico_companion` | `A1` (Fixed `z=0`) | 5.25 | 7.63 | **9.12** (`Skill 03 v3`) | **`+1.49`** | Dual-family unanimous #1 (`8.96`/`9.28`) after fixing `render_mc3d_board.py` ground-plane teleport bug |

---

## 4. Suite 3 — 6/6 v4.2 Neutral-Rendered Twin-Track Blind Diffs

| Pair | Asset & Stage | Split | Blind Winner | Score Margin | Primary Visual Differentiator |
| :---: | :--- | :---: | :--- | :---: | :--- |
| `W1/W2 #1` | `basalt_warder` (`32×` clay) | `train` | **`GPT-6.3-astra Pro 200`** | `9.26` vs `6.14` (`+3.12`) | Gorilla-golem forward S-curve, 4-slat rear louvers, V-scowl brow, split toes |
| `W1/W2 #2` | `sunforged_paladin_armor` (`32×` clay) | `train` | **`GPT-6.3-astra Pro 200`** | `8.98` vs `6.69` (`+2.29`) | Tapered armet helm, 3-tier cape drape, recessed chest sun moat + greave straps |
| `T2 #1` | `frostpaw_fox` (same-clay fur) | `train` | **`GPT-6.3-astra`** (vs `Neon XHigh`)<br>**`Gemini Neon (High)`** (re-run) | `9.1` vs `6.9` (`+2.20`)<br>`9.25` vs `7.48` (`+1.77`) | `XHigh` had boxy eyes + floating specks; clean `Neon (High)` beat both via directional catchlights + `72%` calm gouache |
| `T2 #2` | `mossback_stagling` (same-clay fur) | `train` | **`GPT-6.3-astra Pro 200`** | `8.83` vs `6.58` (`+2.25`) | Richer moss/fur transitions and unified warm-to-cool deer coat harmony |
| `T2 #3` | `coral_pangolin` (same-clay armor) | **`val`** | **`Gemini Neon`** (vs `Astra Pro 200`) | `8.89` vs `7.72` (`+1.17`)<br>`9.18` vs `6.78` (`+2.40` `High` judge) | Cleaner anti-marbling quiet plates & crisp cyan inner-core contrast |
| `T2 #4` | `basalt_warder` (`32×` 6ch stone) | `train` | **`Gemini Carbon`** (vs `Astra Pro 200`) | `8.91` vs `7.24` (`+1.67`)<br>`9.03` vs `7.10` (`+1.93` `High` judge) | Stricter matte basalt quiet-zone restraint without noisy mottling |

---

## 5. Isolated Gen-4 RSI Skill Stack (`data/v4_2_work/rsi_skills/`) & Small-Model Training Integration

| Skill Module | Canonical Version | Domain Scope | Proven Core Invariants |
| :--- | :--- | :--- | :--- |
| `exp_skill_sculpt_anti_box_v4.md` | Gen-4 | Stage-1 `W1/W2` | Solid-core backing for deformable/inflatable torsos, RFC-0016 cubic restraint on plush/felt, open negative-space branch arcs, gorilla S-curve & zero exposed joint axles |
| `exp_skill_texel_density_antimixel_v4.md` | Gen-4 | Stage-1/2 UV & Scale | Surface-area-adaptive PoT canvas (`128/256/384`), `body_median ∈ [1.5, 2.0] px/BB`, `head/body <= 1.25×`, iconic `4×4–6×5 px` flush eyes |
| `exp_skill_t2_character_companion_v4.md` | Gen-4 | Characters & Soft Fleece | `>= 5–6 px` glossy flush eyes + `:3` smile, anti-Goodhart real luminance gradient (`quiet_le16 ∈ [68%, 76%]`, `fleece_grad ∈ [2.2, 3.5]`), 100% ref prop checklist |
| `exp_skill_t2_creatures_amphibian_v4.md` | Gen-4 | Organic Creatures | Strict Bone/Group Zone Mask Law (0 cross-zone belly-to-limb bleed), dorsal-to-ventral continuity, zero detached specks |
| `exp_skill_t2_props_organics_v3.md` | Gen-3 | Organic Props & Biomes | Strict anti-1D-banding law, scalloped `2–4 px` gouache clusters, Cycles AgX shadow/value separation |
| `exp_skill_t2_weapons_armor_v3.md` | Gen-3 | Weapons & Heavy Armor | Binary conductor/dielectric separation (`0` metallic mud), enamel moat emissive isolation, unwrapped anti-periodic grips |
| `exp_skill_kinematics_multiview_check_v3.md` | **Gen-3 (Canonical)** | Stage-3 `A1` | Sparse editable Bezier/Catmull-Rom curves (`< 10%` linear, `0` non-root pos/scale), fixed `z = 0` grounding, 96 Hz SAT, flush accessory seating (avoiding `v4`'s hat-brim over-pitch regression) |

**How This Feeds `Muse-Glimmer-1.5` (30B) v4.2 Training**:
- **SFT**: Distills all 7 sealed 3-stage Codex Pro 200 trajectories (`W1/W2 -> #0 -> T2 -> #0 -> A1 -> #0`) + explicit `texel_density_tier` conditioning + verified `Neon (High)` T2 wins (`frostpaw_fox`, `Palico_Hope` `2×2`) + `coral_pangolin` A1 Round 1 -> Round 2 visual rework.
- **DPO**: Pairs real `chosen` winners against authentic `rejected` runs (`gemini-4-neon-xhigh-degraded`, `Skill 02-W` on fleece, `Skill 03 v4` hat-brim detachment, `Gold Astra` 100%-linear frame dumps, and 44 custom-rewritten legacy pairs) with `0` template reuse and strict `50/50` length parity.
- **Offline Eval Benchmark**: Exported in `data/rsi_3tier_bench.jsonl` for post-training `Muse-Glimmer-1.5` evaluation across all 3 tiers (`Vanilla`, `Skill-Guided`, `Reference+Critique`).
