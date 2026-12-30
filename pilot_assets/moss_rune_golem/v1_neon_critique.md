# AAA Art Director Audit — `moss_rune_golem` v1 (5.4 / 10 — REWORK)

## `#0 First-Impression Gut-Check`
- **FAIL** in both Cycles Lit and Unlit. Reads as a boxy arcade toaster-bot plastered with 4 huge solid cyan LED lightboxes, protruding TV-head, flat PC-case rear wall, and black Z-fighting stripes on double-sided hanging vines.

## Verified P0/P1 Findings & Surgical Rework Plan
1. **P0 | Inverted emissive hierarchy (82.6% stolen by secondary parts)**: Replace solid cyan slabs on `torso_pillar_L/R` & `forearm_block_L/R` with slim ancient carved rune crevices (`<=12%` emissive, dimmer teal `#1E9E90`). Rebuild `chest_rune_core` as a 45-deg rotated floating multi-face diamond crystal emitting on all visible sides, framed by angled iron ribs stopping below `Y=26.2` (eliminating `1.8 BB` head clipping).
2. **P0 | Cutout moss vine black Z-fighting & alignment**: Emit single-sided faces for zero-thickness cutout planes in Cycles (zero coplanar back-face Z-fighting), align outboard of rotated left boulder, and paint irregular stepped multi-strand vine clusters.
3. **P0 | Inverted-triangle silhouette & armpit daylight**: Narrow `pelvis_block` (`X=+-6.2`), angle `torso_pillar_L/R` (`rotZ=+-9 deg`), move arms outboard for `>=2.2 BB` clear armpit negative space, forward-cant gorilla forearms with distinct `fist_knuckles` + `thumb_block`, and add wide grounded front stone `toe_block_L/R`.
4. **P0 | Deep recessed hooded head & sculpted back boulders**: Recess `head_block` to `Z=[1.2, 7.2]` inside overhanging `torso_top_arch` (`Z=9.2`) + `hood_cheek_L/R`, paint chiseled stone face with recessed narrow rune eyes (not a black TV box); add `back_hunch_boulder`, `back_spine_ridge`, `back_iron_clamp`, and `back_moss_cascade`.
5. **P1 | LabPBR material separation**: Warm rough matte `granite` (`R=232`) with encroaching top-edge moss growing into stone faces vs dark high-metallic riveted `oiled_iron` (`M=236, R=64..104`), crisp height/normal chiseled relief (`normal_min_z >= 246`), and stronger asymmetrical L crag vs R iron-spiked shoulder.
