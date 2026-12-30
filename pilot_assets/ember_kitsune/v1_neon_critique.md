# AAA Art Director Audit — `ember_kitsune` v1 (5.4 / 10 — REWORK)

## `#0 First-Impression Gut-Check`
- **FAIL** in both Cycles Lit and Unlit Pure Pixel. Reads as a stern, squinty, blind Lego fox-golem with flat yellow rectangular visor-slits under a heavy caveman unibrow, stiff 4x7 cardboard chimney triangles on ears/tails, and flat dachshund torso.

## Verified P0/P1 Findings & Surgical Rework Plan
1. **P0 | Silent `3x3` blank-eye bug & caveman `brow_ridge`**: `eye_socket_L/R` (2.3x2.3 BB * ppu=1.35 = 3x3 px) silently skipped `if style == "eye_front" and w >= 4`, painting flat single-color yellow bricks. Fix: boost `ppu`, force `7x7` expressive Cobblemon eyes (curved dark-plum upper lash, tall dark pupil, 2x2 warm cream catchlight, lower gold crescent); delete `brow_ridge`; replace blocky `forehead_tuft` with swept 2-piece kitsune hair-flame curl; taper `snout_upper` & dainty `nose_tip`.
2. **P0 | 4x7 single-plane cardboard flame chimneys**: Replace with `10x14` asymmetric S-curved binary-alpha flame wisps (`tail_flame_A/B_L/R` crossed X-planes at `+-45 deg` on new tapered `tail_point` apexes; yawed Fennekin-style `ear_flame_plane_L/R` sprouting from ear hollow).
3. **P0 | Single-Albedo Unlit craft**: Establish clear Unlit plane value separation (`up > south/east/west > north > down`), replace mechanical 2px horizontal stripes with organic fur-tuft clusters, add structural contact AO (chin/ruff, torso/legs, ear cup), fix `tail_tip_L/R` 4-side material restart bug with unified serrated orange->gold->cream transition, and add serrated fur->dark stocking leg transitions.
4. **P1 | Vulpine silhouette**: Compact & arch torso (`chest_core`/`mid_torso`/`pelvis_rump` with waist taper & belly tuck), tapered V-chevron `ruff_center`, pointed `ear_apex_L/R`, dynamic S-curved twin plumes, and angled fox limbs grounded cleanly at `min_y == 0.0`.
