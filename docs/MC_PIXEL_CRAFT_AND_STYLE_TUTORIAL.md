# MC Dungeons and Cobblemon pixel craft

Use this guide to plan and inspect a Blockbench asset. The [small-model playbook](SMALL_MODEL_PROMPT_PLAYBOOK.md) gives the output contract and runnable examples. The implementation is [mc3d_craft v3.6](../colab/verifiers/mc3d_craft.py), with automated checks in [RLVR v5.2](../colab/rlvr_reward.py).

## 1. Read the silhouette before painting

Sketch the front, side and 3/4 Hero views as solid shapes. Identify the weight-bearing part, the largest opening, the feature that carries the expression and the joints that must move. A side view should explain where a limb attaches, how deep a vessel is or where a grip fits.

Build a finished asset from 22–130 rigid cuboids, including any zero-thickness cutout planes. Keep cutouts at or below 15%. Favor a few generous planes on a small creature. Vary the angle where the form turns. On equipment, preserve the actual thickness of straps, cloth, claws and blades. A narrow edge can be thinner than 1 BB. Avoid arbitrary tilt, voxel staircases and uniform minimum-thickness clamps.

- **Connections.** Plan at least 0.20 BB of overlap at structural joints. Stagger neighboring surfaces to prevent coincident faces. Check zero-tolerance oriented bounding box (OBB) connectivity and `coplanar_zfight_pairs == 0`.
- **Grounding.** Measure `min_y == 0.0` on rotated geometry in the rest pose. A `seg` extends along its local Y axis by `ext` at both ends. Its tilted cross section can reach below either endpoint. Check the lowest transformed corner before placing a paw.
- **Openings.** Build a floor and separate walls for a container. Leave at least 2.5 BB of clear cavity depth. Check that the lid opens from a real hinge. Preserve daylight through arches, rings and cages. Give a 32 BB figure room to pass through a walkable arch.

### The additive `slope()` law

Inset the core first. A slope **adds** a rotated cuboid. It cannot remove a corner from a full-sized box. With the center of the intended exposed face fixed, the builder places the body behind that face by half its local thickness. Choose `side=1` for local +Y or `side=-1` for local −Y. Inset the transverse span by 0.06–0.10 BB where adjacent surfaces could coincide.

Start with `sculpt_cranium` or `sculpt_helm_shell` for a head facing south (+Z). These helpers combine a smaller core with a crown, sloped forehead, temples, cheeks and lower jaw. Bridge the malar turn from the temple into the cheek while leaving the eye plane visible. For a helm, allow space below the projecting brow. Review the silhouette after attaching hair, horns and armor.

Require **zero buried slopes**. In `audit_geometry_visibility()`, inspect `exposed_slope_ratios` for each facet and require `buried_slope_count == 0` and `strict_obb_connected_ratio == 1`. The engine flags surfaces with less than 10% exposed. A barely visible sliver still warrants a visual check. Resize the core or reposition the facet if the turn disappears.

## 2. Place the eyes on the form

**Cobblemon.** Paint both eyes flush on the head. Never add protruding eye cubes. Use `paint_eye_pair` over a painted face, or `set_chart` for a complete face. Anchor the left and right charts in native texels. Mirror the lids, keep the gaze coordinated and place a **2×1 upper-left corneal catchlight** in each eye. Connect the pupil and lower iris into readable clusters. For stalks or compound eyes, model the anatomy and paint the eye surface directly on it.

Keep `protect_eyes=True` on the overlay. For a full chart, pass a face-sized Boolean `protect_mask` with the catchlights and pupils marked. Use array order `[y, x]` for the mask and `(x, y)` for eye anchors. Verify `changed_focal_mask_count == 0` after the build. A protected mark still needs a deliberate shape.

**MC Dungeons.** Use `recessed_eye_cavity` for a real socket or visor slit with depth `>= 0.5 BB`. The opening sits in front of the painted backplate. Overlap the backplate with the inset core and use `host` to check attachment. Keep the core behind the visible pigment. Leave clearance below the brow and beside the cheeks.

For either construction, inspect `eye_visibility` for each painted face. Both eyes must be unobstructed in **Front and 3/4 Hero**. Compare each view's visible texel counts with `total`. If the upper row disappears only in Hero, raise the brow or enlarge the opening. Recheck after adding a muzzle or trim.

## 3. Lay out the atlas

Target **`1.50–2.20 px/BB`** with **`ppu=2.0`** on a 512×512 atlas and **`aspect <= 1.25`**. A 6 BB by 4 BB face takes 12 by 8 texels at the default. For each face, divide the UV width and height by their matching physical spans. Divide the larger density by the smaller to check aspect. Inspect narrow sides separately, since rounding to whole pixels has the largest effect there.

Use Blockbench free with `box_uv: false`. Pack positive, integer UV rectangles with at least two pixels of padding per island, no overlaps and no subpixel faces. Match hand-drawn charts to the intended physical face. If a chart stretches, revise its row or column count. Avoid thickening the model to hide a UV error.

Use flat shading, nearest-neighbor sampling and binary alpha (`0` or `255`). For a leaf or a torn hem, draw the holes into a zero-thickness `plane`. Use a consistent RGB value under transparent pixels and clean padding around opaque islands. Inspect the cutout against a contrasting background.

## 4. Paint from broad masses to accents

Keep **`60%–85%`** of the main surface in calm, hand-painted mid-tones. This is a visual target across the body. A pupil, a cuff and a broad flank play different roles. Read the whole asset at thumbnail size before judging a single tile.

1. **Group the values.** Use a cool-to-warm ramp. In a seven-step palette, place contact shadows in tones 0–1, broad forms in 2–4 and selected light-facing turns in 5–6. Avoid pure black. Carry the main light direction across adjacent parts.
2. **Follow the structure.** Bend a fur tuft toward the tail, taper a fold from the shoulder or turn a short mortar joint at a chipped stone. Connect adjacent pixels along the stroke. Interrupt the grain around a wood knot. A grip wrap should continue around its corners with irregular spacing.
3. **Choose a focal contrast.** Let one small area carry the brightest accent against a supporting dark. Keep metal reflections on the planes that face the light. Repeating the same slash on every plate flattens the lighting.
4. **Review the marks.** Remove accidental single pixels, checkerboards, copied motifs and periodic bands. Leave quiet fields alone. Never add noise to defeat a smoothness check or repaint perimeters to pass an edge test. If a face looks boxed in, remove the continuous outline and redraw the actual turn.

### Choose one base treatment per face

| Intent | v3.6 method |
| --- | --- |
| Broad model-space tones on a custom material | Register the palette with `style="quiet"`. Keep `auto_balance_edges=False`. |
| Local strokes or a continuous wrap | Bind `mb.brush` with `base="quiet"`. Use `panel_window=(ox, oy, W, H)` to crop each face from a shared canvas. |
| Directional changes over the base | Use `mb.set_stencil` alone. Dots leave the base intact. The symbols `+`, `-`, `H` and `D` change tone by +1, −1, +2 and −2. |
| A fully specified crest or face | Use `mb.set_chart` with equal-width rows, a complete character map and a focal mask where needed. |

Never assign a brush and a stencil to the same face. A callback takes precedence over the stencil, and a chart replaces the base. A protected eye overlay can follow the base treatment. Brush callbacks run during `build`. Check the resulting pixels as well as the callback registration.

## 5. Finish the selected texture mode

**`albedo_only`** uses one 512×512 RGBA `Textures/albedo.png`. Paint the contact shadow under a strap, the soft reflected color below a light source and the small highlights that distinguish a wet eye from matte fur.

**`labpbr_6ch`** uses six aligned 512×512 images in `Textures/`. Only `albedo.png` and `emissive.png` carry sRGB tags. Keep `normal.png`, `roughness.png`, `metallic.png` and `height.png` linear.

### LabPBR 1.3 material choices

The following 8-bit ranges come from the engine's material definitions. `STEEL_HERO` and `GOLD_ANTIQUE` label the palette choices. Use the corresponding lower-case engine keys in code. The material height column records the preset span. The brush stores actual relief independently.

| Palette or surface | Engine key | Roughness | Metallic | Material height |
| --- | --- | ---: | ---: | ---: |
| STEEL_HERO | `forged_steel` | 48–86 | 204–242 | 120–135 |
| GOLD_ANTIQUE | `tarnished_gold` | 70–108 | 186–234 | 120–135 |
| Oiled iron | `oiled_iron` | 95–145 | 166–212 | 120–135 |
| Tanned hide | `tanned_leather` | 158–186 | 0 | 120–134 |
| Grip wrap | `leather_wrap` | 165–192 | 0 | 120–134 |
| Wood | `oak_wood` | 206–236 | 0 | 119–134 |
| Masonry | `dungeon_ashlar` | 208–238 | 0 | 119–135 |
| Warm fur | `fur_warm` | 215–236 | 0 | 124–131 |
| Cornea | `glossy_eye` | 28–46 | 0 | 128–130 |
| Crystal | `soul_crystal` or `ember_crystal` | 42–74 | 0 | 124–134 |
| Enamel | `enamel_moat` | 170–192 | 0 | 119–123 |

Use `(mat, tone, height_or_None)` for material ink. A glint with `None` leaves `br.height` unchanged. A fresh chart starts at 128. Choose a numeric height only for genuine relief. Reserve `role="blade_edge"` for the thin honed part. Give the blade spine, collar and grip their own finishes. Use `recessed_rune_socket` for an inset gem with at least 0.5 BB of depth. Surround the luminous pigment with one pixel of unlit, nonmetallic `enamel_moat` before it reaches metal.

Check final height in [118, 136] and OpenGL +Y unit normals with encoded Z >= 245 and maximum length error <= 0.015. On opaque used texels, roughness standard deviation should reach 6 and metallic values in 40–145 should occupy at most 12%. Require zero emission bleed into metal. If two materials read alike, revisit their finishes and lighting before adding detail.

## 6. Test motion and inspect the result

Place each child pivot at its joint. In a 24 fps rotation-only FK loop, give at least one track three or more keys and a real change of at least 1.5° on the same axis. Start at zero and close at the clip length with the same pose. Check moving joints, ground contact and clearances at the extremes. For armor, raise both shoulders and check the elbow and collar gaps.

Read the build report, inspect changed face texels and verify the selected files. Review the same silhouette in Front, Side and 3/4 Hero. Check both the unlit painting and the lit material response. Use the verifier to locate engineering errors and the views to judge expression, material identity and focal hierarchy.
