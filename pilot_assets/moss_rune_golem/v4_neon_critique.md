# FINAL A/B De-AI Verification Report — `moss_rune_golem` (v3 → v4 Art-First De-AI Rebuild)
*Standards Applied: `ART_STYLE_AND_DEAI_CONTRACT.md` + `DEAI_TEXTURE_GUIDE.md` + `RFC-0016` + `deai_mc_tex.py` 6-Channel Audit | Mode: High-Res Visual (`v4_board.png` + `v4/Textures/albedo.png`) + Quantitative 6-Channel Pixel Audit (Text-Only)*

---

## 1. Overall Score, Sub-Scores & Final Verdict
- **v4 Overall Score**: **`8.7 / 10`**
  - **Delta vs v3 De-AI (`6.9 / 10`)**: **`+1.8`**
  - **Delta vs v1 (`5.4 / 10`)**: **`+3.3`**
- **Sub-Scores**:
  - **Geometry / Silhouette / Weight (W1–W2)**: **`8.6 / 10`** (`+0.3` vs v3 `8.3` — aligned `-14°` `wrist_iron_L/R` cleanly resolved the `Side +X` seam!)
  - **De-AI LabPBR 6-Channel Craft (Stage T2)**: **`8.7 / 10`** (`+3.2` vs v3 `5.5` — generational leap from procedural script prototype to authentic **MC Dungeons × Wildsbound** hand-crafted pixel art!)
- **Final Verdict**: **`PASS`** (`8.7 / 10 >= 7.8 / 10`, **0 P0 defects**, **0 P1 blockers** — approved for pilot benchmark & training corpus!).
- **Executive Summary (ZH/EN)**:
  v4 彻底清除了 v3 全部“AI 脚本贴图病灶”：`512×512 @ 1.45 px/BB` 精准落入 RFC-0016 精英怪黄金密度带，全 6 通道未外扩面内实现 **`0` 棋盘格 / `0` 孤立单像素**（`normal.png` 孤点 `661 → 0`），`dungeon_ashlar_wall` 砌石+JAPPA 垂檐滴苔+暗黑哥特 `oiled_iron`+有机 `olive` 苔藓簇+非对称棱面晶核在 6 视图（含 `3/4 Unlit` 与 `albedo.png` 原图）均达到纯正 **MC Dungeons** 工业级观感；仅余 4 项轻量 P2 精修项（符文左下弯钩 2px 压住黑釉槽边、柱面符文略粗抢了约 5% 胸核光比、跨块关节 AO 与藤蔓边缘柔化），不影响 `PASS` 封版。

---

## 2. Item-by-Item Verification of Every v3 De-AI & Geometry Defect

| Check Item | v3 Baseline (FAIL) | v4 Measured & Visual Result | Status |
| :--- | :--- | :--- | :---: |
| **1. `512×512 @ ppu=1.45` (RFC-0016 `1.25–1.65`)** | `256×256 @ 0.76 px/BB` (`median 0.79`, `80.7%` faces `<6px`) | `512×512`, **`min=1.30, median=1.45, mean=1.45, max=1.67 px/BB`**, **`0` faces `<1.0 px/BB`**, `0` UV overlaps, `sRGB` chunks properly tagged on `albedo` & `emissive` only. | **PASS** |
| **2. `dungeon_ashlar_wall` Granite + JAPPA Dripping Moss Eaves** | `mid_y` horizontal stripes, `190/290` 1px top Lego bars, `%2` crenellation green teeth | Genuine staggered ashlar stone courses with warm-ochre/cool-gray stone chips, chipped seams, creeping lichen, and irregular 2–5px JAPPA dripping moss eaves w/ 1px dark contact drop shadow (`torso_top_arch`, `pauldron_L_base`, `back_hunch_boulder`). Zero `mid_y` stripes, zero `%2` teeth, zero Lego edge bars (`dark_frames=0, white_rims=0`). | **PASS** |
| **3. Authentic Dark-Gothic `oiled_iron`** | Bleached chrome (`L≤173.7`, `B=206>200`, `ΔL=50.7%`, `M=232`, `R=56–94`), `4×2` punch-card bars, `45` `<12px` `ΔL>45%` violations | Strict dark oiled iron: **`L=[19.2, 94.1]`**, **`ΔL=29.4%`** (`<=42%`), **`max_B=115`** (`<<200`), **`R=[102, 134]`** (`∈[95,145]`), **`M=[171, 203]`** (`∈[160,210]`). Zero chrome bleaching, zero punch-card bars, **`0` non-emissive `<12px` faces with `ΔL>45%`** (`45 → 0`). Restrained lit hard-edge glints & forged diagonal sheen read cleanly across all 6 views. | **PASS** |
| **4. Organic `olive` Moss Blobs + Differentiated Hanging Vines** | `%2` polka-dot moss grid, `back_moss_cascade` 3-row banding, copy-pasted front/side vines | Lush staggered botanical `olive` moss blobs across `torso_moss_mantle`, `pauldron_L_moss`, AND `back_moss_cascade` (`Top-3/4 Back-Angle` banding 100% gone!). Front vine (`12/9/6` w/ 3px center clump) vs Side vine (`7/12/9` w/ tallest center & 3px rear clump) clearly differentiated, flush-anchored, zero floating gap, zero Z-fighting. | **PASS** |
| **5. Asymmetric Faceted Crystal Core + Carved Runes in 1px Dark Moat** | 6-way concentric pillow-box bullseye; simple slit runes | Diagonal cyan-white crystal energy vein + lower-right dark cobalt beveled facet (`chest_rune_core`) reads as a genuine cut mineral crystal (`87.7%` `emissive.png` map share, peak sRGB `226.2`, strong cyan cavity bounce). Angular S-runes sit in deep dark enamel troughs *(see P2-1 below for 2px lower-left moat edge overlap & slightly bolder pillar runes)*. | **PASS (w/ P2-1)** |
| **6. Full 6-Channel Hygiene + Aligned `-14°` `wrist_iron_L/R`** | `661` `normal.png` orphans; horizontal wrist cuff clashing w/ `-14°` forearm in `Side +X` | Per-face 6-channel `deai_mc_tex.pixel_defects`: **`0` checkers / `0` orphans across ALL 6 channels** (`normal.png` **`661 → 0`**!), **`height ∈ [120, 135]`**, **`normal_min_z = 248 >= 245`**. `wrist_iron_L/R` rotated `-14°` around forearm pivot hugs `forearm_block_L/R` seamlessly in `Side (+X)`! | **PASS** |
| **7. Zero Regressions on v3 Geometry Fixes** | — | **`>= 3.03 BB` armpit daylight** in Front & Back + `shoulder_axle_L/R`, **100% unclipped eyes** in 3/4 & Front, **stepped `torso_arch_crown`**, and **2-stage forged horn** all preserved cleanly with zero regression! | **PASS** |

---

## 3. Honest Remaining Defects & P2 Polish Notes (Across All 6 Views)

Zero P0/P1 issues remain; the following minor **P2** items explain why v4 lands at an honest **`8.7 / 10`** (strong production/dataset `PASS`) rather than `9.3–9.6` hero-boss perfection:

1. **P2-1 | `rune_crevice` 2px Lower-Left Moat Edge Leak + Slightly Bulky Pillar Runes** (`Front +Z`, `3/4 Unlit`, `Back -Z`):
   - In `build_moss_rune_golem.py:370–378`, `moat` spans `x ∈ [cx-2, cx+2]`, while the lower-left rune hook paints `x ∈ [cx-2, cx-1]` — overwriting the left moat edge (`cx-2`) so **2 emissive pixels on the bottom-left hook directly touch bare stone without a 1px dark moat** on `torso_pillar_L/R`, `forearm_block_L/R`, and `back_spine_ridge`.
   - Also, expanding `rune_crevice` to `h/2` height (with a 5px-wide dark moat on a 7px-wide pillar face) increased rendered `Front (+Z)` pillar rune area (`1,820 → 3,029 px`), nudging Front rendered linear chest share from `72.3% (v3) → 66.8% (v4)` excl. eyes (`63.0% → 60.9%` incl. eyes). Still clearly chest-dominant visually and `87.7%` in `emissive.png`, and mirroring the rune hook L↔R + trimming pillar glyph height back to `~35%` + widening `moat` left by 1px would make it razor-sharp.
2. **P2-2 | Minor Inter-Island Padding Gutter Checkers** (`v4/Textures/*.png`):
   - While every single UV face is **`0` checkers / `0` orphans across all 6 channels**, edge-clamped `pad=2` borders touch adjacent islands in the raw 512×512 PNG (`20` albedo / `2` normal / `15` roughness / `22` height checkers strictly in the unused padding gutters). Zero visual impact in Blender/MC rendering, but worth spacing `pad=2` islands with a 1px uniform neutral gutter if running unmasked full-PNG `audit_deai_textures(atlas=...)`.
3. **P2-3 | Vertical Cutout Vine Stem Stiffness** (`3/4 Unlit`, `Front +Z`, `Side +X`):
   - Front vs Side vines are now clearly asymmetric in strand width/length, but individual strands are still straight vertical columns under a flat 2px top band; 1px diagonal leaf step-outs and notched top root line would push botanical silhouette craft even higher.
4. **P2-4 | Rear Iron Darkness & Back Rune Clip + Cross-Block Joint AO** (`Back -Z`, `3/4 Hero`):
   - In `Back (-Z)`, `waist_iron_belt`'s `north` face sits very dark (`L ~ 19–30`) and `back_iron_clamp` still clips the upper half of `back_spine_ridge`'s rune glyph. Adding subtle world-space vertical contact AO between adjacent blocks (e.g., thigh↔pelvis, upper-arm↔pauldron) is the final step from `8.7` into `9.2+` Wildsbound boss polish.
