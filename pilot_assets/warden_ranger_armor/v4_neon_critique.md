# Final A/B De-AI Verification Report — `warden_ranger_armor` v4 (`albedo_only` Mode)
*Audit Standard: Wildsbound `ART_STYLE_AND_DEAI_CONTRACT.md` + `DEAI_TEXTURE_GUIDE.md` + `RFC-0016` + `blockbench-sculpted-style v49.1` (Single-Atlas `albedo_only` Mode)*

---

## 1. Overall Score, Sub-Scores & Final Verdict
- **v4 Overall Score**: **`8.7 / 10`**
  - **Delta vs v3 De-AI (`6.9 / 10`)**: **`+1.8`**
  - **Delta vs v1 (`5.8 / 10`)**: **`+2.9`**
- **Sub-Scores**:
  - **Geometry & Silhouette (`W1/W2`)**: **`8.6 / 10`** *(up from v3 `8.0 / 10`)*
  - **De-AI Pixel Craft & Material Read (`T2`, `albedo_only`)**: **`8.7 / 10`** *(massive **`+2.9`** leap from v3 `5.8 / 10`!)*
- **Final Verdict**: **`PASS`** (`>= 7.8 / 10`, **0 P0 defects**, **0 P1 defects**).
- **Executive Gut-Check (一句话总评)**: v4 是一次**脱胎换骨的真正去 AI 化重写**——画面彻底告别了 v3 的“程序化横条塑料乐高人 + 柠檬黄塑料金”，在无光照纯像素视图（`3/4 Unlit`）与 Cycles 主视角下已经具备纯正的 **MC Dungeons × Cobblemon 手绘英雄护甲质感**，完全达标成为 `albedo_only` 训练管线的标杆 Pilot 样本！

### De-AI Pixel & Geometry Telemetry (v3 → v4)
| Metric | v3 (`256×256`) | v4 (`512×512`) | Result |
|---|---:|---:|---|
| Large Visible Armor Pure 1D-Horiz Stripe Faces | **225 / 300 (75.0%)** | **3 / 300 (1.0%)** | **CURED** |
| Orphans / 2×2 Checkers / UV Overlaps / Sub-1px | 0 / 0 / 0 / 0 | **0 / 0 / 0 / 0** | **PASS** |
| Edge Cages (`\|ΔL\| > 6.5%`) / Dark Frames / White Rims | 0* (broke buckle) / 0 / 0 | **0 / 0 / 0** *(buckle intact!)* | **PASS** |
| Quiet-Zone Mean (Non-Mannequin) | Collapsed (bars+stickers) | **`93.7%`** *(calm hero planes)* | **PASS** |
| Texel Density (`px/BB`) | `1.25–3.77` (med `1.50`) | **`1.54–2.00` p90 (med `1.80`)** | **PASS (RFC-0016 `1.4–2.0`)** |
| `brass_trim` Max Luma (`L`) | **225.2** (`#FCE28B` lemon!) | **`173.8`** (`#D4AA63` antique!) | **PASS** |
| `dark_iron` Max Luma / Max B | **158.6 / B=190** (icy blue) | **`119.1 / B=140`** (`oiled_iron`) | **PASS** |
| Cloak Seam Continuity (`cloak_upper`→`lower`) | **U-Mirrored** + `0.35 BB` ear | **16/17 px match** + `±4.60` flush | **PASS** |
| Rest-Pose Arm-to-Torso Gap (`Front +Z`) | `0.65–0.70 BB` (floating) | **`0.35–0.40 BB`** (grounded) | **PASS** |

---

## 2. Verification of Every v3 De-AI & Geometry Defect

### 1. Eradication of AI-Smell Procedural Texturing (Pathologies ①–⑤ & ⑦) — **VERIFIED PASS (Transformative!)**
- **Per-face horizontal Lego sandwich bars eliminated**: Replaced with continuous 3D world-space `paint_forest_cloth_macro()` + organic diagonal `2×2`/`L`-shaped `CLOTH_FOLDS`. Visible non-flat 1D-horizontal stripe faces on `>= 4px` armor dropped from **`75.0%` → `1.0%`** (`3` tiny side faces). In `3/4 Unlit`, `hood_top`, `hood_peak`, and `hood_side_L/R` now read as cohesive woven woodland wool with natural macro volume instead of stacked striped blocks.
- **Clone leather stickers & `for`-loop radiator bars eliminated**: `cuirass_core`, `pauldron_R_leather`, `pauldron_L_lower`, `bracer_L`, `hip_pouch_front_L/R`, `boot_cuff`, and `boot_vamp` now use authentic `deai_mc_tex` `tanned_leather` curved tension folds, hand-stamped diagonal creases, and restrained linen hem stitches. `cuirass_side` uses a clean vertical laced seam (zero `for y in range(..., 4)` radiator slats!). `bracer_L` bottom edge inversion is gone.
- **Blue polka-dot iron rivets eliminated**: `pauldron_L_upper`, `bracer_R`, `glove_L`, `kneepad_L/R`, `boot_toecap_L/R`, and `boot_sole_L/R` now use authentic `oiled_iron` (`max L = 119.1`, `B <= 140`) with crisp **diagonal forged specular slashes** and lit-only turned bevel edges (verified clearly on `bracer_R.south` & `pauldron_L_upper` in `3/4 Unlit`!).
- **Lemon-yellow plastic brass eliminated**: `pauldron_L_trim`, `plume_clasp`, `collar_brooch`, and `belt_buckle` now use `tarnished_gold` (`#2B1F14..#D4AA63`, `max L = 173.8`) with warm bronze shadow recesses and forged diagonal sheen (`pauldron_L_trim.up` looks genuinely forged in `Top-3/4 Back-Angle` & `3/4 Hero`!).
- **`512×512 @ ppu=1.80 px/BB` atlas**: Zero UV overlap, zero sub-1px faces, crisp 1:1 square texels squarely inside RFC-0016's `1.40–2.00 px/BB` armor band.

### 2. Seamless Shared-Canvas Cloak (`Back -Z`, `Top-3/4 Back-Angle`, `Side +X`) — **VERIFIED PASS**
- **ZERO horizontal mirror flip**: `build_shared_cloak_canvas()` slices `cloak_upper.north` directly and horizontally mirrors `cloak_lower_cutout.south` (`[:, ::-1, :]`) so their `U` axes align identically when viewed from `-Z`. Confirmed both on texture rows (`16/17` continuous pixels across seam) AND on rendered `Back (-Z)` scanlines (`y=388 → 396 → 404` show smooth continuous diagonal cloth folds flowing straight across `Y=14.2`!).
- **ZERO `0.35 BB` outward ear-step**: `cloak_lower_cutout` width matched cleanly to `X=[-4.60, +4.60]`, flush with `cloak_upper`.
- **ZERO side depth ledge**: `Side (+X)` preserves the razor-clean continuous rear slope into the 3-tail wind-swept tattered hem.

### 3. Restored Tarnished-Gold Hollow `belt_buckle.south` — **VERIFIED PASS**
- Visually verified in `Front (+Z)`, `3/4 Hero`, and `3/4 Unlit`, and confirmed in `albedo.png` (`5×4`, `4` colors, `L=[66..142]`): crisp lit antique-gold top bezel (`142`), bronze sides (`114`), recessed warm dark-leather aperture (`66`), antique-gold center buckle pin (`142`), and shaded bronze bottom bezel (`88`). Zero `clean_patch` erasure!

### 4. Grounded Rest-Pose Arms + Preserved Plume, Pouches & Leg Daylight — **VERIFIED PASS**
- **Grounded arms (`Front +Z`)**: Rest-pose gap tightened from `0.65–0.70 BB` (v3) to a clean, anchored **`0.35–0.40 BB`** (`cuirass_core` `±4.10` vs `sleeve_L/R` `±4.50` / `bracer_L/R` `±4.45`). Both arms sit convincingly under the pauldrons without floating.
- **Outward plume (`rotY=-26°`)**: Fully preserved — sweeping clear of hood (`0.513 BB` clearance), broadside readable in `3/4 Hero` & `3/4 Unlit`, dark rachis rooted inside tarnished-gold `plume_clasp`.
- **Pouches & leg daylight**: `hip_pouch_front_L` (`0.256 BB` clear) and `hip_pouch_front_R` (`0.317 BB` clear) cleanly flank `tabard_upper`; crisp `0.40 BB` leg centerline daylight preserved top-to-bottom.

---

## 3. Honest Remaining Minor Defects / Polish Opportunities (All P2/P3 — Non-Blocking)

| Priority | Remaining Observation | Views / Scope | Detail & Optional 2-Min Polish |
|---|---|---|---|
| **P2 (Anim Rig)** | **`arm_clearance_test` `rotZ` sign inversion** | `arm_clearance_test` (`t=1.0` only; rest & `idle` unaffected) | Under right-handed `Rz @ Ry @ Rx` (confirmed by `pauldron_L_upper` `rotZ=-18°` sloping outward-down), `g_arm_l` `rotZ=-24°` swings the hanging left arm **inward (`dx=-1.26`)** into `cuirass_core` (`sleeve_L` `+0.657 BB` clip). Flip `arm_clearance_test` `rotZ` signs to `+24°` (Left) / `-24°` (Right) so arms abduct outward cleanly! |
| **P2 (Micro Craft)** | **`collar_brooch.south` simplified to 2 tones & `bracer_R.north` very dark** | `Front (+Z)`, `Back (-Z)` | `collar_brooch.south` (`5×3`) renders as flat bronze (`L=88`) + `2×2` teal gem (`L=181`), slightly simpler than v3's beveled brooch; adding a 1px top lit bezel (`pal_g[5]`) restores its jewel-setting crispness. `bracer_R.north` (`meanL=41`) reads slightly near-black against the dark backdrop in `Back (-Z)`. |
| **P3 (Minor Polish)** | **Small visible side facets rounded to 1 tone & calm rear half of `hood_side_L/R`** | `Side (+X)`, `Top-3/4 Back-Angle` | Removing artificial 2-tone bars properly kept thin `2–3px` rims calm (per Rule ⑤), though a few `4×5`/`5×6`/`19×3` faces (`hood_tail_tip` sides, `hood_top.east`) fell under `min(w,h)<6` and rounded to 1 flat tone, and `hood_side_L.east` clusters sit mostly in its front third. Completely acceptable under quiet-zone restraint, just room for optional extra micro-polish. |

---

## 4. Per-View Score Breakdown
- `3/4 Hero (Cycles Lit)`: **8.9 / 10** — Genuine MC Dungeons hero armor feel; cohesive woven wool, creased leather, oiled iron, antique bronze-gold, and iconic outward plume.
- `3/4 Unlit (Pure Pixel)`: **8.8 / 10** — Zero AI-smell Lego bars, zero clone stickers, crisp diagonal forged-metal slashes, tarnished brass, restored hollow buckle.
- `Front (+Z)`: **8.6 / 10** — Grounded `0.35–0.40 BB` arm seam, clean asymmetrical pouches, crisp belt buckle, preserved `0.40 BB` leg daylight.
- `Side (+X)`: **8.6 / 10** — Crisp plume sweep out of clasp, clean vertical cuirass seam (no radiator bars), zero cloak depth ledge.
- `Back (-Z)`: **8.5 / 10** — Seamless diagonal cloak folds across `Y=14.2`, flush `±4.60` edges, organic woodland moss clusters; minor dark `bracer_R.north`.
- `Top-3/4 Back-Angle`: **8.7 / 10** — Forged tarnished-gold sheen on `pauldron_L_trim`, natural hood crown drape, clean plume clearance, seamless cloak flow.
- **Final Weighted Verdict**: **`8.7 / 10` — `PASS`** *(Zero P0, Zero P1; optionally flip `arm_clearance_test` `rotZ` sign `∓24 → ±24` before archival lock).*
