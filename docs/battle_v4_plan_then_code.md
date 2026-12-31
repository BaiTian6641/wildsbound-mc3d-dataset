# MC3D Plan-Then-Code Playbook (v3 · Route B + RLVR v4)

Execute **Step 0 → Phase A → Phase B → Phase C** in order. Skip nothing.

---

## Step 0 — Read the Craft Tutorial First
Read `tools/MC_PIXEL_CRAFT_AND_STYLE_TUTORIAL.md` completely BEFORE writing `./PLAN.md` or Python.

---

## Phase A — Write `./PLAN.md` Blueprint BEFORE Writing Python
Create `./PLAN.md` locking all 6 sections first:
1. **5 Silhouette Anchors & Complete Brief Checklist**: Every named silhouette, anatomy, and prop feature from the brief (front + back, left + right, top + underside) with exact cube counts & target BB bounds (`min_y == 0.0`). Zero dropped requirements.
2. **Bilateral Symmetry Table**: Every mirrored `±X` pair with exact coordinates and verified mirrored rotation signs (`rot_L` vs `rot_R`).
3. **Sloped Bevel & Anti-Z-Fight Plan**: Every rotated `mb.slope()` with **explicit cross-axis inset (`0.06–0.10 BB` narrower than parent orthogonal block)** and stepped collar depths (`>= 0.08 BB`) so `coplanar_zfight_pairs == 0`, plus mortise-and-tenon embed `>= 0.20–0.35 BB` so `obb_connected_ratio == 1.0`. For domed shells/creatures, sculpt genuine multi-axis `slope()` dome facets (`multi_axis_pct = 0.18–0.32`) + painted hex scute seams — NEVER boxy wedding-cake staircases.
4. **Hero Focal `set_chart()` / `plane()` Matrices**: Exact pixel dims & parity (`even` width for `2px` centered stems, `odd` for `3px`):
   - **Runes**: Authentic Elder Futhark (`Tiwaz/Algiz/Othala/Ingwaz/Dagaz`, `>= 2px` strokes, 5–6 step energy ramp, tight `1–2px` `enamel_moat` trench in `labpbr_6ch`) — NEVER `† Ω` or scribbles.
   - **Creatures & Mobs (BAN Protruding Eye Cubes!)**:
     - **Cobblemon creatures**: Paint anatomically mirrored almond eyes (identical upper-left 1px speculars & outer-lower sclera) **FLUSH onto the head cube face via `mb.set_chart()`** (or 0-depth `mb.plane()` offset `0.03 BB`) — **NEVER extrude protruding `eye_L/eye_R/eye_plate` cubes out of the head!** Sculpt tapered snouts/beaks & splayed 3-claw toes (never pig-snout boxes or boot slabs).
     - **MC Dungeons mobs/bosses**: Recess glowing eyes **INWARD** inside a dark socket/visor cavity beneath an overhanging brow ridge cube — NEVER glue outward eye boxes onto faces.
5. **Material & LabPBR Contrast Plan**: Use `mc3d_craft` v2.2 built-ins (`oiled_iron`, `forged_steel`, `tarnished_gold`, `oak_wood`, `tanned_leather`, `leather_wrap`, `dungeon_ashlar`, `moss_stone`, `fur_warm`, `soul_crystal`, `ember_crystal`, `enamel_moat`) + optional hue-shifted 7-chip `mb.register_material(...)`.
6. **Pure-Rotation FK Animation Plan**: True parent-child tree, `>= 1` loop anim, `>= 3` rotation keyframes, `max |rot| >= 1.5°`, `0` non-root `position` tracks, exact `t=0 == t=end` closure.

---

## Phase B — Anti-Laziness & Anti-Defensive Coding Rules
Write a deterministic `/usr/bin/python3` script (`--out-dir <DIR>`) importing `mc3d_craft` (stdlib + `numpy` + `Pillow` + `mc3d_craft` only; no `subprocess`/`socket`/`urllib`/`requests`, no `random`, no `sin`/`cos` texture waves):

```python
from mc3d_craft import ModelBuilder
mb = ModelBuilder("<asset_id>", tex_w=512, tex_h=512, ppu=1.75)
mb.group("root", (0, 0, 0)); mb.group("body", (0, 10.0, 0), parent="root")
mb.cube("body", "core", (0, 5.0, 0), (10.0, 10.0, 10.0), mat="oiled_iron", face_mats={"up": "tarnished_gold"})
mb.slope("body", "hip_nw", (-4.5, 10.0, -4.5), (4.8, 1.2, 4.8), (30, 45, 0), mat="oiled_iron")
mb.plane("body", "leaf_1", (0, 11.0, 4.8), (4.0, 4.0, 0.0), (12, 0, 0), ROWS, {".": None, "1": ("moss_stone", 2)})
mb.set_chart("core", "south", HERO_ROWS, HERO_MAP)
mb.add_anim("idle", 3.0, {"body": [(0.0,(0,0,0)), (1.5,(3.0,0,2.0)), (3.0,(0,0,0))]}, loop="loop")
mb.build(out_dir, mode="<labpbr_6ch|albedo_only>")
```

- **Budgets (`22 <= cubes <= 130`, `min_y == 0.0`, `cutout_plane_pct <= 0.15`)**: `creature/mob/endemic`: `multi_axis <= 0.38, ortho >= 0.15, thin ∈ [0.04, 0.38]`; `weapon`: `ortho >= 0.38, multi_axis <= 0.38, thin <= 0.80`; `prop/armor/landmark`: `ortho >= 0.50, multi_axis <= 0.22, thin ∈ [0.04, 0.38]`.
- **ZERO Shortcuts / ZERO Defensive Hacks (AST-Enforced)**: NO `try/except: pass`, NO bare `except:`, NO `finalize_patch` / border-stomping loops, NO `y % k` modulo stripe loops (use `leather_wrap`), NO zero-focal-art scripts (`>= 1` `set_chart`/`plane` required), NO silent coordinate clamping. Fail fast and fix root geometry!
- **Clean-Room Isolation**: Work strictly inside `./` (and provided `tools/`). NEVER inspect parent/sibling directories or other runs.

---

## Phase C — Hard Gates + Mandatory Self-Visual Audit BEFORE Submitting R1
1. `tools/audit_pilot_deai.py <out_dir> <asset_id> <mode> --script <gen.py>` → `"passed": true`, `coplanar_zfight_pairs == 0`, `obb_connected_ratio == 1.0`, `anim_ok == true`, `script_hygiene.passed == true`, `0` defects/gutters/ramps.
2. `tools/rlvr_reward.py` → **`reward == 1.0000`**, `errors == []`, `r_craft_penalty == 0.0`.
3. Render `./board_r1.png` on RayFlock (`64 spp`, `--mode dual`, 6 views).
4. **MANDATORY SELF-INSPECTION (`read ./board_r1.png`)**: Inspect all 6 views against EVERY item in `./PLAN.md` (check for black Z-fighting diamonds, flipped `±X` slopes, missing back collars/straps, pig-snouts, wall-eyes, boot feet, boxy stair shells, muddy gold). If ANY visual defect appears, fix the root script, re-pass Steps 1–2, and re-render + re-inspect `./board_r1.png` BEFORE submitting!
