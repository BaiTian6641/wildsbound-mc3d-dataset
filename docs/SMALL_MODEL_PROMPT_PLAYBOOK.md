# Small-Model MC3D Prompt & Craft-Library Playbook

Empirical findings, reusable universal prompt templates, and Stage-1 SFT / Stage-2 GRPO alignment specifications derived from controlled multi-round A/B prompt and harness battles across **`opencode-go/kimi-k3.2-flash`**, **`opencode-go/deepseek-v4.1-flash` (`1214`)**, and **`opencode-go/minimax-m4`**, blind-scored on 6-view dual RayFlock Cycles renders (64 spp, `Shade Flat + Closest`) by independent read-only vision critics (`Gemini Carbon High` for `labpbr_6ch`; `Gemini Neon XHigh` for `albedo_only`).

---

## 1. Root-Cause Diagnosis: Why Old Scripts Passed `RLVR=1.00` Yet Looked AI-Generated

Inspecting the earlier `runic_lantern_v2` generator exposed three concrete reward-hacking failure modes:

1. **Discrete Quantized Linear-Ramp Shortcut (`grad_codes()`)**: Because the earlier spec included a concrete `SOULFIRE_WINDOW_CHART` example but no forged-metal example, the model painted iron and gold faces using `np.rint(lo + (hi-lo)*(a*y + b*x))` plus rigid full-row stripes (`codes[0, :] = 4; codes[r, :] = 0`). Quantizing a linear ramp to 3–4 discrete tones caps continuous OLS $R^2$ around `0.72–0.86`, bypassing naive $R^2 \ge 0.90$ checks while reading visually as flat AI plastic.
2. **Brute-Force Perimeter Stomping (`finalize_patch()`)**: To clear `edge_cage` (`|inner_L - border_L| <= 7.5`), the model iteratively overwrote 24% of perimeter pixels in a loop, erasing organic edge contrast and partially masking linear ramps from outer-pixel detectors.
3. **Missing Physical PBR Separation & Dark-Studio GGX Collapse**: Single-albedo renders lacked normal/roughness/metallic variation; even after enabling 6-channel LabPBR, pairing dark `oiled_iron` albedo with high metalness and narrow mirror-like `tarnished_gold` roughness (`R=52..88, M=212..242`) caused vertical collars to reflect the dark studio horizon (`0.045`) and turn muddy brown in Cycles Lit.

Upgrading `pilot_assets/audit_pilot_deai.py` and `colab/rlvr_reward.py` with an **interior quantized affine-ramp detector** (`>= 88%` match on `>= 3` interior tones, immune to 1px border stomping) separated all 5 sealed Pilot v5 assets (`0.0%–8.8%` linear ramps -> **5/5 PASS**) cleanly from the old `runic_lantern_v2` (`39.7%` R1 / `33.3%` R2 -> **FAIL**).

---

## 2. Empirical A/B Battle Scoreboard (`kimi-k3.2-flash`, Zero Bespoke Asset Specs)

Every match received only a 5–6 line asset brief and a universal playbook. Every render board was scored blindly by a fresh read-only critic subagent (zero self-scoring).

| Match / Asset | Route & Library | Mode | Round | Blind Overall | Geom | Mat / PBR | RLVR | Audit | `linear_ramp` | `rough_std` / `mud` / `bleed` | Turns | Cache Hit | Est. Cost |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| **M1** `runic_lantern` | Route A (Standalone) | `labpbr_6ch` | R1 | `7.2` | `6.8` | `7.8` | `0.96` | FAIL (`edge_cage 7/1`) | `0.0%` | `16.3 / 0.0% / 0` | 26 | `96.1%` | \$0.184 |
| **M1** `runic_lantern` | Route A (Standalone) | `labpbr_6ch` | R2 | `8.3` | `8.2` | `8.4` | `1.00` | PASS | `0.0%` | `14.0 / 0.0% / 0` | 24 | `98.2%` | \$0.154 |
| **M2** `runic_lantern` | Route B (`mc3d_craft` v1) | `labpbr_6ch` | R1 | **`8.2`** | `8.1` | `8.3` | **`1.00`** | **PASS** | `6.2%` | `17.1 / 0.0% / 0` | 41 | `95.8%` | \$0.244 |
| **M2** `runic_lantern` | Route B (`mc3d_craft` v1) | `labpbr_6ch` | R2 | **`8.6`** | `8.6` | `8.5` | **`1.00`** | **PASS** | `5.7%` | `17.3 / 0.0% / 0` | 31 | `98.3%` | \$0.245 |
| **M2** `runic_lantern` | Route B (`mc3d_craft` v1+reg) | `labpbr_6ch` | R3 | `8.6` | **`9.0`** | `8.2` | **`1.00`** | **PASS** | `5.5%` | `37.9 / 0.0% / 0` | 23 | `89.3%` | \$0.180 |
| **M3** `runic_lantern` | Route B (`mc3d_craft` v2) | `albedo_only` | R1 | **`8.6`** | `8.5` | `8.6` | **`1.00`** | **PASS** | `5.6%` | N/A (`0/0` defects) | 32 | `97.7%` | \$0.180 |
| **M3** `runic_lantern` | Route B (`mc3d_craft` v2) | `albedo_only` | R2 | `8.2` | `8.6` | `7.9` | `0.94` | FAIL (`edge_cage 2/0`) | `6.9%` | N/A | 17 | `97.2%` | \$0.178 |
| **M3** `runic_lantern` | Route B (`mc3d_craft` v2) | `albedo_only` | R3 | **`8.9`** | **`9.2`** | **`8.7`** | **`1.00`** | **PASS** | `5.6%` | N/A (`0/0` defects) | 17 | `92.5%` | \$0.137 |
| **Blind #1** `ironbound_runehammer` | Frozen Route B (`mc3d_craft` v2) | `labpbr_6ch` | R1 | `7.5` | `7.6` | `7.4` | **`1.00`** | **PASS** | `4.2%` | `43.6 / 0.0% / 0` | 58 | `95.9%` | \$0.360 |
| **Blind #1** `ironbound_runehammer` | Frozen Route B (`mc3d_craft` v2) | `labpbr_6ch` | R2* | `7.4` | `7.9` | `7.2` | **`1.00`** | **PASS** | `4.6%` | `38.4 / 0.0% / 0` | 19 | `89.8%` | \$0.311 |
| **Blind #2** `mossback_terrapin` | Frozen Route B (`mc3d_craft` v2) | `albedo_only` | R1 | `7.7` | `7.8` | `7.6` | **`1.00`** | **PASS** | `1.3%` | N/A (`semi_alpha=0`) | 36 | `96.9%` | \$0.190 |
| **Blind #2** `mossback_terrapin` | Frozen Route B (`mc3d_craft` v2) | `albedo_only` | R2 | **`8.1`** | `7.7` | **`8.6`** | **`1.00`** | **PASS** | `1.6%` | N/A (`semi_alpha=0`) | 50 | `90.4%` | \$0.683 |

*\*Blind #1 R2 Geometry rose `7.6 -> 7.9` and solved the black enamel CRT flood + octagonal strike-head bevels, while Material was hard-capped at `<= 7.4` by a custom `y % 4` horizontal-rung loop the model hand-wrote for the narrow leather grip strips (motivating the built-in `leather_wrap` preset added to `mc3d_craft.py` v2.1).*

---

## 2.2 Three-Model Head-to-Head (`DeepSeek V4.1 Flash 1214` vs `Kimi K3.2 Flash` vs `MiniMax M4`)

All models battled on the exact same 5–6 line asset briefs, shared `audit_pilot_deai.py`, `mc3d_craft.py`, and fresh blind vision critics. Every DeepSeek V4.1 Flash production run was enforced in an isolated per-run `--cwd` (`clean_room_ok = true`).

| Match / Asset (Mode / Critic) | `Kimi K3.2 Flash` (`--thinking high`) | `DeepSeek V4.1 Flash 1214` (`--thinking low`*) | `MiniMax M4` (`--thinking high`) | Winner & Key Takeaway |
|---|---|---|---|---|
| **M1** `runic_lantern` Route A (`labpbr_6ch` / Carbon) | R1 `7.2` → **R2 `8.3`** (`8.2/8.4`, \$0.338) | R1 `7.4` → **R2 `8.2`** (`8.2/8.1`, \$0.263) | *64K deadlock (720s, 0 files, \$0.420)* | Tie on Route A (`~8.2–8.3`); both beaten by Route B |
| **M2** `runic_lantern` Route B (`labpbr_6ch` / Carbon) | R1 `8.2` → R2 `8.6` → **R3 `8.6`** (`9.0/8.2`, \$0.669) | R1 `8.3` → R2 `8.5` → **R3 `9.5 PASS`** (**`9.6/9.5`**, \$0.404) | *64K deadlock (720s, 0 files, \$0.330)* | **DeepSeek V4.1 Flash (`9.5/10 FINAL SEAL PASS`, `0.0%` linear ramps, `0.0%` mud, `0` bleed, `rStd=31.43`, 40% cheaper!)** |
| **M3** `runic_lantern` Route B (`albedo_only` / Neon) | R1 `8.6` → R2 `8.2` → **R3 `8.9`** (**`9.2/8.7`**, \$0.495) | **R1 `8.0`** → R2 `6.6` → R3 `7.8` (`7.6/8.0`, \$0.148) | *Dropped after deadlock* | **Kimi K3.2 Flash (`8.9/10`, AI-free PASS)** — cleaner `±X` slope sign stability without PBR crutches |
| **Blind #1** `ironbound_runehammer` (`labpbr_6ch`, 2-rnd cap) | R1 `7.5` → R2 `7.4` (`7.9/7.2`, \$0.671) | R1 `7.6` → **R2 `7.5`** (`7.4/7.6`, \$0.132) | *Dropped* | Tie on score (`7.5` vs `7.4`), **DeepSeek 5x cheaper** (`\$0.132` vs `\$0.671`); both motivated `leather_wrap` + coplanar check |
| **Blind #2** `mossback_terrapin` (`albedo_only`, 2-rnd cap) | R1 `7.7` → **R2 `8.1`** (`7.7/**8.6**`, \$0.873) | R1 `7.1` → **R2 `8.1`** (`7.8/8.4`, \$0.213) | *Dropped* | Tie at **`8.1/10`** (Kimi slightly sharper pixel craft `8.6` vs `8.4`; **DeepSeek 4x cheaper** `\$0.213` vs `\$0.873`) |
| **Total 12-Round Production Spend** | `\$2.85` (0 deadlocks at `high`) | **`\$1.16`** (`\$0.028–\$0.134`/rnd at `low`, up to `99.4%` cache hit) | *Aborted (`\$0.75` wasted)* | **Hybrid Duo**: DeepSeek (`low`) for `labpbr_6ch` + fast R1 drafts; Kimi (`high`) for `albedo_only` & slope-heavy polish |

*\*Three critical operational rules uncovered during the three-model battle:*
1. **Thinking Budget Guardrail**: Both `minimax-m4` and `deepseek-v4.1-flash` hit a reproducible **64,000-token per-turn reasoning deadlock** under `--thinking high` when computing 3D coordinates/Euler transforms mentally. **Always run `opencode-go/deepseek-v4.1-flash` at `--thinking low`** (`100%` completion across 11 rounds, `$0.028–$0.214`/round, up to `9.5/10 PASS`); `opencode-go/kimi-k3.2-flash` runs reliably at `--thinking high` with zero deadlocks.
2. **Per-Run Isolated `--cwd` (Clean-Room Hygiene)**: Never point parallel small-model benchmark or Wave-2 runs at a shared parent `--cwd` containing sibling solutions — `deepseek-v4.1-flash` proactively inspected sibling folders when given shared workspace visibility. Always isolate each run in a clean-room `--cwd` containing only `prompts/` and `tools/` symlinks.
3. **Mandatory Programmatic Coplanar & World-Bounds Self-Check**: DeepSeek's main failure mode on complex multi-axis `slope()` revisions (`Runehammer` R2, `Albedo Lantern` R2/R3) was `±X` rotation sign flips and coplanar bevel overlap. Including a 10-line Python OBB bounds + coplanar overlap assertion before rendering immediately unlocks its `9.5/10` ceiling.

---

## 2.3 `RLVR v4` + Plan-Then-Code Whipped Playbook v3 Showdown (`DeepSeek V4.1 Flash 1214` vs `Gemini Neon XHigh`)

To close the remaining `RLVR v3` loopholes and directly test whether solo `Gemini Neon (XHigh)` outperforms whipped `DeepSeek V4.1 Flash 1214` under identical conditions, both models battled in strictly isolated per-asset clean-room directories with byte-for-byte identical inputs (`docs/battle_v4_plan_then_code.md` + `docs/MC_PIXEL_CRAFT_AND_STYLE_TUTORIAL.md` + `mc3d_craft.py` v2.2 + `RLVR v4`), strictly capped at **2 rounds (`R1 + R2`)**. Every board (`12/12`) was blindly scored by a fresh read-only **`Gemini Carbon (High)`** judge visually anchored directly to sealed **`9.6–9.7/10` GPT-6.3-Astra Wildsbound renders** (zero self-scoring, zero Neon-grades-Neon bias).

### `RLVR v4` & `audit_pilot_deai.py` v4 Upgrades (9-Asset Calibrated + 10/10 Adversarial Unit Tests)
- **Exact 3D Same-Normal Coplanar Z-Fighting (`coplanar_zfight_pairs`)**: Sutherland-Hodgman 2D polygon clip (`dot >= +0.998`, `plane_sep < 0.005 BB`, `area >= 0.05 BB²`, `-0.06` penalty) — caught all `39` black-diamond pairs on old DeepSeek `ironbound_runehammer` R2 while passing 5/5 Pilot v5 + DeepSeek `9.5/10` lantern (`0` pairs).
- **Exact 15-Axis World SAT OBB Connectivity (`obb_connected_ratio`)**: Replaced loose unrotated AABB checks.
- **Category-Aware `multi_axis_pct` Unbinding**: `creature/mob/weapon <= 0.38` (`ortho >= 0.38`) vs `prop/armor <= 0.22` (`ortho >= 0.50`) — restored all 5/5 sealed Pilot v5 assets (`ember_kitsune`, `moss_rune_golem`, `warden_ranger_armor`, `soulfire_runeblade`, `gilded_dungeon_chest`) to **`1.0000 PASS`**.
- **Static AST Anti-Defensive / Anti-Laziness Gate + Real FK Motion**: Penalizes `except: pass` / bare `except:`, `finalize_patch` / border-stomping loops, `% k` modulo stripe loops, Route B zero-focal-art builds, and dummy `< 1.5°` or unclosed loop animations (`-0.04` to `-0.06` each).
- **`mc3d_craft.py` v2.2 Cutout Gutter Hygiene**: Eliminated transparent-pixel RGB bleed on `mb.plane()` cutouts (`480 -> 0` RGB leaks, `(9, 51) -> (0, 0)` gutter defects).

### Head-to-Head Results (GPT-6.3-Astra `9.7/10`-Anchored Blind `Gemini Carbon High`)

| Asset (Cat / Mode) | Whipped `DeepSeek V4.1 Flash 1214` (`--thinking low`) | Isolated `Gemini Neon (XHigh)` (Zero History) | Delta (`DS - Neon`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`ironbound_runehammer`** (`weapon` / `labpbr_6ch`) | R1 `7.4` → **R2 `8.2`** (`8.3 / 8.2`, `0` P0, \$0.31) | R1 `7.5` → **R2 `8.2`** (`8.1 / 8.3`, `18m`) | **Tie (`8.2` vs `8.2`)** | DeepSeek jumped **`+0.7`** vs v3 (`7.5`), fixed `39 -> 0` Z-fight & Elder Futhark |
| **`mossback_terrapin`** (`creature` / `albedo_only`) | R1 `7.4` → **R2 `8.0`** (`7.9 / 8.0`, `0` P0, \$0.33) | R1 `6.3` → **R2 `7.8`** (`7.9 / 7.6`, `24m`) | **DeepSeek `+0.2`** | DeepSeek led R1 by `+1.1` (`7.4` vs `6.3`) & R2 Mat by `+0.4` |
| **`cinder_iron_sentinel`** (`mob` / `labpbr_6ch`, **unseen**) | R1 `7.4` → **R2 `8.4`** (`8.4 / 8.3`, `0` P0, \$0.28) | R1 `7.8` → **R2 `8.0`** (`8.2 / 7.8`, `22m`) | **DeepSeek `+0.4`** | Showdown peak (`8.4/10`, `127` cubes, `0` P0) |
| **3-Asset Mean (`R1 -> R2`)** | **R1 `7.40` → R2 `8.20 / 10`** (**`0` total P0s**, **\$0.92 total**) | **R1 `7.20` → R2 `8.00 / 10`** (`0` deadlocks, `31m 23s`) | **DeepSeek `+0.20`** | Both swept **`6/6` `RLVR v4 = 1.0000 PASS`**, `0` zfight, `0` AST defects |

### Key Takeaways & Next-Wave Tuning Rules
1. **Why Whipped DeepSeek Edged Out Solo Gemini Neon (`8.20` vs `8.00`)**: Under `PLAN.md` + `MC_PIXEL_CRAFT_AND_STYLE_TUTORIAL.md` + `RLVR v4`, DeepSeek stopped cutting corners, read the tutorial on tool call #1, wrote Python Pillow zoom-crop inspection scripts (`_crop_front_head.png`, `_dev_eyes.png`) on its own initiative, and resolved **9/9 P0 blockers** for **\$0.92 total** across all 6 rounds (`\$0.28–\$0.33`/asset).
2. **Where Gemini Neon Wins — Stability & Speed**: Gemini Neon had **0 deadlocks and 0 timeouts** (`31m 23s` for all 3 × 2 rounds), whereas DeepSeek still tripped a 64K reasoning-token `length` cap on dense multi-P0 R2 `--resume` unless given an explicit **short-turn tool-calling pacing rule** (*"write code/verify in short turns; never compute all 60+ cube coordinates in one thought"* — adding that 1 line immediately dropped Sentinel R2 to `92–368` tokens/turn and hit `8.4/10`!).
3. **Why Both Plateaued at `8.0–8.4` vs GPT-6.3-Astra `9.7/10` (Atlas Under-Utilization Fix)**: All builders copied `ppu=1.75` verbatim from the example snippet, packing the entire asset into only `15%–26%` of the `512×512` atlas (`74%–85%` blank void vs GPT-6.3-Astra's `~2.5–3.9 px/BB`). For Wave-2 and `Muse-Glimmer-1.5` inference, target `ppu = 2.0–2.4` on focal weapons/creatures/mobs (up to `2.5–3.0` on hero rune/eye faces while keeping `p90/p10 <= 1.8`) so hero detail fills the `512×512` canvas cleanly.

---

## 3. Architectural Verdict: Route B (`mc3d_craft.py`) Wins Decisively

1. **+1.0 Round-1 Head-to-Head Lead (`8.2` vs `7.2` in `labpbr_6ch`) & 100% First-Pass Gate Reliability**: Across all 4 distinct Route B R1 builds (`lantern labpbr`, `lantern albedo`, `ironbound_runehammer`, `mossback_terrapin`), Kimi hit **`RLVR = 1.000` and `audit PASS = True` on Round 1 (4/4 = 100%)**, with `0.0%` metallic mud, `0` emissive-metal bleed, `0/0` atlas gutter defects, `1.0` OBB connectivity, and `1.3%–6.2%` linear ramps. Route A failed `audit` (`edge_cage: 7/1`) and produced inverted roof normals + camo blotches on R1.
2. **Higher Visual Ceiling (`8.9 / 10` Overall, `9.2 / 10` Geometry, `8.7 / 10` Anti-AI Pixel Craft)**: Offloading boilerplate UV shelf packing, world-space 3D form lighting, cross-cube contact AO, OpenGL `+Y` unit normals, `sRGB` chunk tagging, and 1px `enamel_moat` isolation into `mc3d_craft.py` frees the model's context and reasoning tokens for **sculpted silhouette proportions and hand-authored hero `PAINT` charts**.
3. **Three Concrete Harness Lessons Folded into `mc3d_craft.py` v2.1**:
   - **Removed per-tile 45-deg `/` slash cloning**: Replaced with world-coordinate-hashed asymmetric `2x2`/`L`/`T` hammered clusters and varied edge glints, immediately passing the strict `Gemini Neon XHigh` Anti-AI Housing check (`PASS — Clean of AI Slop`).
   - **Cycles Dark-Studio GGX Calibration**: `oiled_iron` uses wide satin contrast (`R=102..186, M=165..198`) while `tarnished_gold` uses lifted antique F0 reflectance and broader vertical-friendly roughness (`R=76..118, M=182..224`) so vertical collars gleam warm gold against dark iron instead of reflecting the dark studio backdrop as muddy brown.
   - **Built-in `leather_wrap` Preset**: Eliminates the temptation for small models to write `for y: if y % 4 == 0` ladder-rung loops on narrow weapon hafts.

---

## 4. Copy-Pasteable Universal Small-Model Prompt Pack (Route B Primary)

### 4.1 System / Craft Playbook Prompt (Reusable Across All Categories & Both Modes)

```markdown
Write a clean `/usr/bin/python3` generator (`--out-dir <DIR>`) importing `mc3d_craft` (stdlib + `numpy` + `Pillow` + `mc3d_craft` only; no `subprocess`/`socket`/`urllib`/`requests`, no `random`, no `sin`/`cos` texture waves).

## 1. `mc3d_craft` API
from mc3d_craft import ModelBuilder
mb = ModelBuilder("<asset_id>", tex_w=512, tex_h=512, ppu=1.75)
# Optional custom palettes (7 hue-shifted hex chips, cool shadows -> warm lights, no #000000):
mb.register_material("sage_skin", "24332a 314737 425e44 577652 708f62 8ca875 a9c28c", roughness=(208,238), metallic=(0,0), height=(123,131), style="fur")
mb.group("root", (0, 0, 0))
mb.group("body", (0, 12.0, 0), parent="root")
mb.cube("body", "base", center=(0, 1.0, 0), size=(10.0, 2.0, 10.0), mat="oiled_iron", face_mats={"up": "tarnished_gold"})
mb.slope("body", "hip_ne", face_center=(4.0, 18.0, -4.0), size=(5.0, 1.2, 5.0), rot=(30, -45, 0), mat="oiled_iron")
mb.plane("body", "leaf_1", (0, 14, 5.2), (4.0, 4.0, 0.0), (10, 0, 0), ["..11..",".1221.",".1321.","..11.."], {".": None, "1": ("moss_stone",2), "2": ("moss_stone",4), "3": ("moss_stone",5)})
mb.set_chart("focal_cube", "south", HERO_CHART, {"m": ("enamel_moat",0), "2": ("soul_crystal",2), "5": ("soul_crystal",5)})
mb.add_anim("idle", 3.0, {"body": [(0.0,(0,0,0)), (1.5,(2,0,2)), (3.0,(0,0,0))]}, loop="loop")
mb.build(out_dir, mode="<labpbr_6ch|albedo_only>")

Built-in materials: `oiled_iron`, `forged_steel`, `tarnished_gold`, `oak_wood`, `tanned_leather`, `leather_wrap`, `dungeon_ashlar`, `moss_stone`, `fur_warm`, `soul_crystal`, `ember_crystal`, `enamel_moat`.

## 2. Craft Rules (Spend Budget Here)
1. **Silhouette & RLVR**: `22 <= cubes <= 130`, `ortho_pct >= 0.55`, `0.06 <= multi_axis_pct <= 0.12`, `0.04 <= thin_pct <= 0.35`, `cutout_plane_pct <= 0.15`, `connected_ratio == 1.0` (AABB + OBB, joint overlap `>= 0.20 BB`), `min_y == 0.0`, pure-rotation FK loops (`t=0 == t=end`). Miter sloped bevels flush into inner cores via `mb.slope()` (zero protruding spikes, zero coplanar Z-fighting, zero voxel staircase stacks). Keep open negative space (`>= 2.0 BB` daylight holes in rings/chains/cages).
2. **Trust `mc3d_craft` for Structural Surfaces — Hand-Author Focal Hero `PAINT` Charts**:
   - Do NOT paint manual 1px bright perimeter outlines on iron/gold bars (causes Lego edging and `edge_cage` failures) and do NOT write `y % k` periodic stripe loops on grips (use `leather_wrap`).
   - Author native-resolution `>= 2px`-stroke `mb.set_chart(...)` art on focal faces: symmetrical runes (match chart width parity to stem width), faceted gems (5–6 step core-to-edge energy gradient, never flat cyan slabs), expressive winged Cobblemon almond eyes (identical upper-left speculars on both eyes, soft lower lid, zero wall-eye), crests, and distinct `{0,255}` cutout botanical/flame cards.
   - In `labpbr_6ch`: keep metallic plaque backgrounds metallic (`oiled_iron`, `M >= 160`); wrap ONLY glowing rune strokes in a tight 1–2px `enamel_moat` (`M=0, E=0`) trench (`emissive_metal_bleed == 0`).
   - In `albedo_only`: keep bounce glow on adjacent dark faces subtle (dark slate-teal peak <= 40% luma fading softly to iron; never glowing turquoise bars).
3. **Mandatory Verification**: Pass `audit_pilot_deai.py` (`"passed": true`), `rlvr_reward.py` (`reward == 1.00`), OBB `connected_ratio == 1.0`, and render a 6-view dual Cycles board (`render_mc3d_board.py --mode dual --samples 64`).
```

### 4.2 Two-Round Native-Vision `--resume` Loop SOP

1. **Round 1 (Generate + Deterministic Gate + 64 spp Dual Cycles Board)**:
   - Run with high thinking and prompt caching enabled (`--session-dir <run>/sessions`).
   - Enforce `audit_pilot_deai.py` (`passed == true`) + `rlvr_reward.py` (`reward == 1.00`) + OBB connectivity (`1.0`) before rendering `board_r1.png`.
2. **Blind Multimodal Critique (Fresh Read-Only Vision Critic)**:
   - Never self-score. Dispatch a fresh blind vision critic (`Gemini Carbon High` for `labpbr_6ch` inspecting `board_r1.png` + `albedo/roughness/metallic/emissive.png`; `Gemini Neon XHigh` for `albedo_only` inspecting `board_r1.png` + `albedo.png`).
   - Produce a surgical, view-anchored `CRITIQUE_R1.md` (3–5 numbered P0/P1 fixes).
3. **Round 2 (`--resume` + `@CRITIQUE_R1.md` + `@board_r1.png`)**:
   - Resume the exact Round 1 session (`90–98%` prompt cache reuse cuts token cost by ~5x) with BOTH `CRITIQUE_R1.md` and `board_r1.png` attached so the model inspects its own render visually.
   - Guard against R2 material regressions: instruct the model to fix cited defects ONLY without replacing clean `mc3d_craft` world-space surfaces with manual perimeter-outlined charts.
   - Re-verify all deterministic gates, render `board_r2.png`, and score blindly. Only run an optional Round 3 if R2 is `8.5–9.3` with isolated high-leverage fixes.

---

## 5. Fine-Tuned `Muse-Glimmer-1.5-30B-Coder393` Alignment Guide

1. **Stage-1 SFT (`colab/train_stage1_sft_pro6000.py`)**:
   - Keep existing 818 standalone SFT samples intact (zero breakage to Route A capability) so the 30B model preserves full pixel-art, LUT, and `.bbmodel` structural priors.
   - For Wave-2 synthetic SFT expansion (31 new assets), generate primary scripts against `mc3d_craft.py` (compact ~150–250 line scripts vs ~850 lines standalone — fitting 3–4x more clean geometric reasoning and multi-round critique trajectories inside the 16k training window).
2. **Stage-2 Online GRPO (`colab/train_stage2_grpo_pro6000.py` + `colab/rlvr_reward.py`)**:
   - `colab/verifiers/mc3d_craft.py` is now bundled inside `VERIFIERS_DIR` and exposed on `PYTHONPATH` during sandboxed GRPO rollouts — supporting **both** Route B (`from mc3d_craft import ModelBuilder`) and standalone Route A scripts seamlessly.
   - Upgraded `colab/rlvr_reward.py` v3 directly penalizes quantized linear ramps (`linear_ramp_pct > 15%`), 1D horizontal stripes (`large8_grad_stripe_pct > 30%`), invalid `sRGB` chunk tagging, non-unit normals (`> 0.015`), mid-metallic plastic mud (`40 <= M <= 145` > `12%`), flat roughness (`std < 6.0`), and emissive-into-metal bleed (`> 0`), blocking every reward-hacking shortcut discovered during the Kimi battle.
   - Zero-regression verified across all 5 sealed Pilot v5 assets (`5/5 PASS`, `RLVR >= 0.95`, `0` errors).
