# AAA Art Director Audit — `soulfire_runeblade` v1 (5.4 / 10 — REWORK)

## `#0 First-Impression Gut-Check`
- **FAIL** in Cycles Lit (crushed near-black steel/iron radiator with pitch-black Z-fighting hole at tip, blunt chisel cap, and 3 dead unlit gems); weak in Unlit (asymmetric mirrored blade bevels, elevator-window fuller bars, pommel gem split in half).

## Verified P0/P1 Findings & Surgical Rework Plan
1. **P0 | Blade-tip Z-fighting & true spear-point**: Delete coplanar X-crossing `blade_tip_L/R` (`Z=+-0.42`) and blunt `blade_tip_spear`. Elongate hero sword to `50.8 BB` with non-overlapping tapered edge plates + `45 deg` diamond spear-point (`blade_tip_diamond` + `blade_tip_apex`) cleanly separated in Z.
2. **P0 | Pommel clipping & 3 dead gems (`em_px=0`)**: Shrink `pommel_facet` (`[-1.15..1.15]`, corner `Z=+-1.63`) inside `pommel_gem` (`Z=+-1.78`); split `ricasso_cheek_L/R` around a genuinely recessed `ricasso_rune_slot` (`Z=+-1.16`); fix `soul_gem` size threshold & force `min_face_px` so ALL 4 soulfire elements (`pommel_gem`, `guard_soul_gem`, `ricasso_rune_slot`, `blade_core_spine`) glow with graduated electric cyan-blue.
3. **P0 | Mirrored blade bevels & distal taper**: Split `blade_edge_out_right` vs `blade_edge_out_left` (flipping on `north` UV!) so bright honed steel bevel ALWAYS faces outward; add intermediate `blade_ridge_lo/hi_L/R` and upper-blade distal thickness taper (`Z=+-0.92 -> +-0.76 -> +-0.58 -> +-0.24`).
4. **P0 | Calibrated Cycles LabPBR metals & carved gothic runes**: Lift `cold_steel` (`#5A6C87->#D8E8FA, R=66, M=216`) vs satin `oiled_iron` (`#2C3342->#7D8CA8, R=130, M=190`) vs bright `antique_gold` (`#8A6224->#FBE08C, R=74, M=230`) vs oxblood matte `leather_wrap` (`R=224, M=0`); replace elevator-window stripes with carved gothic rune glyphs & graduated emissive halos.
5. **P1 | Sweeping gothic crossguard, oval diagonal grip & inverted pommel**: Slim `guard_hub` (`Z=+-1.52`), rotate `guard_socket_bezel`/`guard_soul_gem` `45 deg` diamond, build 2-segment upturned gothic horns + swept lower spurs, swap grip oval to `X=2.40 > Z=1.84` with true diagonal stitched wrap, and taper inverted gothic pommel.
