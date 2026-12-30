# AAA Art Director Audit — `warden_ranger_armor` v1 (5.8 / 10 — REWORK)

## `#0 First-Impression Gut-Check`
- **FAIL**. Reads as a programmer blockout wearing a square green microwave box on its head, zero leg separation (inner boots intersect across `X=0`), arms glued into cuirass/pouches, and 59.6% flat single-color plastic faces.

## Verified P0/P1 Findings & Surgical Rework Plan
1. **P0 | Exact `1` orphan pixel & 4-side cuirass**: Fix orphan pixel at `cuirass_core.south` corner by starting clean 3px diagonal bandolier cleanly inside; slim `cuirass_core` to `X=+-4.15` and texture all 4 sides as stitched `boiled_leather` with side lacing.
2. **P0 | Leg monoblock overlap**: Clamp Left leg parts strictly `X >= +0.18` and Right leg parts `X <= -0.18` (`0.36 BB` centerline daylight). Split dark tread sole (`Y=0..1.05`) + leather vamp + lifted beveled toecap + strapped kneepads + forest thigh wraps.
3. **P0 | Rest-pose & arm-raise clearance**: Move arms outboard (`X=+-4.45..8.15`), trim `mantle_collar` (`X=+-4.35, Y<=23.85`), move angled pauldrons outboard (`X>=4.75`), seal arms with `sleeve_L/R` & `glove_L/R`, relocate buried `hip_pouch_L/R` to front-left and rear-right hip, and trim tapered 2-tier `tabard` above kneepads.
4. **P0 | Cloak 1px right-edge sliver & stride clip**: Replace buggy `range(0,w,5)` battlement loop with hand-authored `20x16` asymmetric wind-swept V-cut tattered cloak hem flush with `cloak_upper` back face (`Z=-5.65`, sweeping clear of stride legs).
5. **P0 | Peaked ranger cowl & notched plume**: Add `hood_peak` + `2.2 BB` brow overhang + angled `hood_side_L/R` + `hood_scarf_front` + shadowed face vignette + 2-stage tapered `hood_tail_mid`/`tip`; yaw `hood_plume_cutout` (`rotY=26 deg`) with dark quill, 2 barb notches, and 3D brass `plume_clasp`.
6. **P1 | Single-Albedo craft**: Replace 59.6% flat faces with dedicated `forest_cloth` folds + sage hem, riveted `dark_iron`, scuffed `boiled_leather`, hollow-aperture brass `belt_buckle`, and wide leaf-shaped teal-gem `collar_brooch`.
