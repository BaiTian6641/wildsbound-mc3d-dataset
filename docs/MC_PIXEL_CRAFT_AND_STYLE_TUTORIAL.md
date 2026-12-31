# MC Dungeons × Cobblemon Pixel-Art Craft, Style & Anti-Defensive Tutorial

Clean-room reference for sculpting Blockbench (`.bbmodel`) assets and painting pixel textures (`albedo_only` or 6-channel `labpbr_6ch`). Read completely before authoring `./PLAN.md`.

---

## 1. MC Dungeons × Cobblemon Sculpting Style (`RFC-0016`)

Target language: **sculpted angled cuboids** (`~90%` rigid rotated `cube` primitives + up to `10–15%` binary-alpha `{0, 255}` cutout planes via `plane()`; zero arbitrary meshes).

1. **100% `Shade Flat` + 100% `Closest` Sampling**: Zero smooth normals, zero linear blur, zero MagicaVoxel `1×1` jagged voxel stacks. Every crisp plane angle and texel reads at 1:1 sharpness.
2. **Golden Texel Density Band (`1.0–2.0 px/BB`)**: Props, weapons, armor, and compact creatures target **`1.50–2.00 px/BB`** (`ppu=1.75`), `ppu_p90_p10 <= 1.5`, square texels (`aspect <= 1.25`), zero sub-1px faces, zero UV overlaps.
3. **Cubic Restraint on Chunky Creatures**: Keep chunky core silhouettes bold and sculptural — do NOT shatter a small round creature into 40 golf-ball micro-shards. Combine clean chamfered core blocks + directional pixel shading for soft volume.
4. **Authentic Thin Accents (`< 1.0 BB`)**: Blades, straps, claws, horns, banner cloth, cords, and `{0, 255}` cutout leaves/flames MUST remain genuinely thin (`0.30–0.85 BB` or `0.0 BB` plane) — never bloated into concrete bricks.
5. **5 Uncompromising Silhouette Anchors**: Before coding cube #1, define 5 structural features that identify the asset even as a solid black shadow, preserving real open negative space (`>= 2.0 BB` daylight holes in rings, chains, cages, arches).

---

## 2. Four-Master Pixel-Art Craft (`JAPPA × Saint11 × Slynyrd × LabPBR 1.3`)

- **JAPPA (Clustered Organic Blobs & Foliage)**: Ban `1px` salt-and-pepper noise and `2×2` `AB/BA` checkerboards. Group pixels into **`2×2`–`5×4` orthogonally connected clusters** (`0` checkers, `0` orphans). Paint stepped stone cracks, staggered `3–7px` moss overhang drips with a `1px` dark shadow directly beneath, and **`22%–35%` `{0, 255}` sky holes** inside cutout foliage (zero semi-alpha fringes).
- **Saint11 (Solid Planar Facets & Band Compression)**: Keep each stone, metal, or wood bevel interior clean and calm instead of smearing muddy gradients; build hard volume through crisp value jumps at facet boundaries.
- **Slynyrd (Chiseled Shelves & Scutes)**: Sculpt stone and shell scute plates as `3–6px × 3–5px` facets separated by `1–2px` deep mortar grooves with a `2–3px` warm top-left bevel catchlight.
- **5–7 Step Hue-Shifted Value Ramp**:
  - **Shadow stops (tones `0–1`, 10–20%)**: Shift hue **cool `+12°..+25°`** toward slate-blue/indigo/plum (NEVER `#000000`). Use only in grooves, joints, and undersides.
  - **Quiet mid-tone body (tones `2–4`, `55%–85%` of non-emissive faces)**: Calm cohesive field so runes, eyes, gems, and silhouettes pop.
  - **Highlight stops (tones `5–6`, 10–20%)**: Shift hue **warm `-8°..-15°`** toward ivory/ochre/gold on top-left lit bevels ONLY — **never wrap all 4 sides of a face** (zero pillow-shading / Lego edge cages).

---

## 3. Seven Banned AI Pathologies & Material Recipes

Every audit rejects: **(1)** 4-sided edge cages / pillow-shading (`|inner_L - border_L| > 7.5`); **(2)** `1px` confetti & `2×2` checkerboards; **(3)** bleached sky-blue chrome iron or neon-yellow plastic gold; **(4)** `y % k` periodic stripes, waffle grips, `45°` cloned slashes, or 2D affine linear ramps (`linear_ramp_pct > 15%`); **(5)** noisy `< 10px` faces with collapsed quiet zones; **(6)** over-blown `height` outside `[118, 136]` or emissive touching metal without a moat; **(7)** sub-1px UV faces or dirty atlas gutters.

**`mc3d_craft` Built-ins & LabPBR 1.3 Invariants**:
- **Conductors (`M >= 160`)**: `oiled_iron` (satin forged blue-slate, `R=102..186`), `forged_steel` (`R=64..112`), `tarnished_gold` (lifted antique F0 calibrated for dark-studio Cycles GGX, `R=76..118, M=182..224`).
- **Dielectrics (`M = 0`)**: `oak_wood`, `tanned_leather`, `leather_wrap` (built-in diagonal overlapping grip — use instead of horizontal rung loops!), `dungeon_ashlar`, `moss_stone`, `fur_warm`, `enamel_moat` (`#0b0f1a`, `M=0, E=0`).
- **Emissives (`M = 0`)**: `soul_crystal`, `ember_crystal` (5–6 step core-to-edge energy ramp). In `labpbr_6ch`, keep metal plaques metallic and wrap ONLY glowing strokes in a tight `1–2px` `enamel_moat` trench (`emissive_metal_bleed == 0`).
- **Physical Gates**: `height ∈ [118, 136]`, OpenGL `+Y` unit normals (`normal_min_z >= 245`, unit err `<= 0.015`), mid-metallic mud (`40 <= M <= 145`) `<= 12%`, `roughness_std >= 6.0`, `sRGB` chunk on `albedo` + `emissive` ONLY.

---

## 4. Five Anti-Defensive Modeling Traps to NEVER Repeat

1. **Concrete-Brick Bloat**: Never clamp `min(size) >= 1.34 BB`; keep thin straps, claws, flames, cloth, and blades truly thin (`0.35–0.85 BB` or `plane()`).
2. **Orthogonal Collapse & Micro-Jitter**: Never add random `±1°..4°` wobble or chaotic 3-axis shards; keep primary structure crisp and bevels purposeful & symmetric.
3. **Solid Plugged Cavities**: Cups, bowls, hearths, lantern cages, and rune bays MUST be physically recessed/hollow (`>= 0.5–1.5 BB` depth).
4. **Zero-Overlap `0.0000 BB` Kissing & Coplanar Z-Fighting**: Embed connected joints with **mortise-and-tenon overlap `>= 0.20–0.35 BB`** (`obb_connected_ratio == 1.0`), while **cross-axis insetting rotated `slope()` bevels `0.06–0.10 BB` narrower** than parent blocks and stepping collars `>= 0.08 BB` (`coplanar_zfight_pairs == 0`).
5. **Flat Sibling Bones & Fake `position` Tracks**: Always build true parent-child pure-rotation FK (`0` non-root `position` keyframes, real `>= 1.5°` motion, exact `t=0 == t=end` loop closure).
