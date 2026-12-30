# AAA Art Director Audit — `gilded_dungeon_chest` v1 (5.8 / 10 — REWORK)

## `#0 First-Impression Gut-Check`
- **FAIL**. Reads ~50% industrial steel toolbox / ~50% chest: flat rectangular metal slabs (`lid_iron_band`, `lid_gold_arch`) destroy the domed lid curve and jut into thin air; `base_rim_gold` is a solid slab sealing off the hollow treasure interior; side carry handles are solid bricks; lockplate reads as a red-nosed robot face and triggers `border_brighter_faces=1`.

## Verified P0/P1 Findings & Surgical Rework Plan
1. **P0 | Replace flat lid metal boxes with conforming 3-tier barrel dome arches**: Delete flat `lid_iron_band_+-1` & `lid_gold_arch_+-1`; rebuild as lower rim + tilted `+-32 deg` shoulder slopes + crown arch so warm oak gable ends read clearly in `Side (+X)` with zero thin-air overhang.
2. **P0 | Hollow out `base_rim_gold` & `lid_lower_rim`**: Replace solid `base_rim_gold` slab with 4 perimeter rim rails (`F/B/L/R`) unblocking the real hollow velvet + 2-tier gold coin mound + ruby + scroll interior; hollow `lid_lower_rim` into a 4-wall skirt.
3. **P0 | True open-hole 4-bar side carry rings**: Replace solid `ring_bar_L/R` bricks with 4-bar hollow forged rings (`ring_top`/`bot`/`F`/`B`) showing real see-through negative space + beveled backplates & staples.
4. **P0 | Zero-clipping rear hinges & front clasp**: Move `chest_lid` pivot to outer rear knuckle `[0, 10.25, -7.25]` with split `hinge_base`/`hinge_knuckle`/`hinge_lid`; move `lock_clasp` pivot to top clasp hinge `[0, 12.0, 7.35]`.
5. **P0 | Tapered heraldic gothic shield lockplate & `border_brighter_faces == 0`**: Replace boxy robot-face trio with tapered `lock_shield_top`/`tip` + `lock_gold_top`/`tip` using darker bronze outer rim (fixing `border_brighter_faces=1`) + `45 deg` diamond bezel-set crimson ruby.
6. **P1 | Zero coplanar Z-fighting & rich oak planks**: Add stepped plinth skirt eliminating floating gold straps, offset all exterior seams by `>=0.10 BB`, lower `plank` height threshold to `h >= 3` across all lid planks, and add forged `2x2` rivets & strap contact AO.
