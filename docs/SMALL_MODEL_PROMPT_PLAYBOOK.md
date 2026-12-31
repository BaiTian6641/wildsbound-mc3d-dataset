# MC3D small-model inference playbook

Use the asset brief and its `texture_mode` as the source of truth. For Stage 2, the generator in [build_rlvr_prompts_v4_1.py](../scripts/v4_1/build_rlvr_prompts_v4_1.py) supplies one contract per task. The [craft tutorial](MC_PIXEL_CRAFT_AND_STYLE_TUTORIAL.md) explains the modeling and painting decisions behind it.

## Request one deliverable

For an asset, ask for one complete Python code block. The deterministic script must accept `--out-dir <DIR>` under `/usr/bin/python3` and create `<asset_id>.bbmodel` plus `Textures/` in that directory. Use Blockbench free 4.10, `box_uv: false`, four decimal places at most, and relative texture paths. No external assets, network calls, subprocesses or suppressed exceptions.

- **Route A** uses the standard library, NumPy and Pillow. Implement the geometry, UV packing, surface painting and FK export in the script.
- **Route B** adds [mc3d_craft v3.6](../colab/verifiers/mc3d_craft.py). The trainer dispatch key is `route_b_mc3d_craft_v35`. Put `colab/verifiers` on `PYTHONPATH` for local runs.
- **Track G** asks for a script implementing the question's checks. **Spatial Sentinel** asks for one JSON line carrying the exact `question_id` as `id` and the computed `answer`.

For an asset prompt, include only the selected row below.

| Mode | Required texture files |
| --- | --- |
| `albedo_only` | One hand-painted 512×512 RGBA `albedo.png` with contact shadows and restrained reflected color. |
| `labpbr_6ch` | Six aligned 512×512 files. Tag `albedo.png` and `emissive.png` as sRGB. Keep `normal.png`, `roughness.png`, `metallic.png` and `height.png` linear. |

## Shape and paint

1. Plan the profile, load-bearing contacts, open spaces and one focal feature. Build 22–130 cuboids for a finished asset. Keep cutouts at or below 15%, with binary alpha, flat shading and nearest-neighbor sampling. Target `1.50–2.20 px/BB`, default `ppu=2.0` at 512×512, `aspect <= 1.25`. Give UV islands two pixels of padding.
2. Apply the **additive `slope()` law**. Inset the core first. Bridge its silhouette with exposed crown, temple, malar, cheek and jaw turns using `sculpt_cranium` or `sculpt_helm_shell`. Check for zero buried slopes and zero coplanar overlaps. Use at least 0.20 BB of overlap at joints. Measure `min_y == 0.0` after rotation.
3. Paint Cobblemon eyes flush using `paint_eye_pair` or `set_chart`. Keep a **2×1 upper-left corneal catchlight** on each pupil. Use `protect_eyes=True` on the eye layer or `protect_mask` for chart pupils and highlights. For MC Dungeons eyes, use `recessed_eye_cavity` at depth `>= 0.5 BB`. Check both eyes for obstruction in Front and 3/4 Hero. Never add protruding eye boxes.
4. Keep `60%–85%` of the main surface in calm, hand-painted mid-tones. Direct clusters along a fold, facet or grain. Reserve peak contrast for the focal point. Avoid noise, copied slashes, regular stripes and perimeter outlines. Leave `auto_balance_edges=False`. Choose one base treatment per face. A brush with `base="quiet"` takes precedence over a stencil, and a chart replaces the base. Add eye layers last.
5. Use a parented rotation-only FK loop at 24 fps. Place pivots at joints. Use at least three time keys with a change of at least 1.5° on one axis in one track. Match poses at time zero and the declared end. Check the moving parts at the extremes.

## LabPBR 1.3 finish

Use these 8-bit v3.6 material ranges. `STEEL_HERO` and `GOLD_ANTIQUE` are palette labels. Pass the lower-case material keys to the engine. Use `role="blade_edge"` only for a honed edge. For custom material ramps, `style="quiet"` preserves broad form lighting.

| Palette | Engine key | Roughness | Metallic | Material height |
| --- | --- | ---: | ---: | ---: |
| STEEL_HERO | `forged_steel` | 48–86 | 204–242 | 120–135 |
| GOLD_ANTIQUE | `tarnished_gold` | 70–108 | 186–234 | 120–135 |
| Oiled iron | `oiled_iron` | 95–145 | 166–212 | 120–135 |
| Cornea | `glossy_eye` | 28–46 | 0 | 128–130 |

In `(mat, tone, height_or_None)`, `None` preserves the current relief. A new chart starts at 128. Keep output height in [118, 136], OpenGL +Y unit normals with encoded Z >= 245, and a one-pixel nonmetallic, unlit `enamel_moat` between glowing inlays and metal.

## Executable studies

Run each block independently. These small studies test specific techniques. Design the full silhouette and motions from the brief.

### Distinguish a raised nick from a reflection

The default `+` stamp changes both tone and relief. A two-item `+` ink uses a relative tone clipped at 5. A material chip selects an absolute tone.

```python
from mc3d_craft import CraftBrush

br = CraftBrush(10, 8)
br.stamp(2, 2, ["++.", "+.."])
assert (br.tone[2, 2], br.height[2, 2]) == (4, 130)
br.override_pbr(br.height > 129, roughness=64)
assert br.roughness_override[2, 2] == 64

before = br.height.copy()
br.stamp(5, 2, ["++.", "+.."], ink={"+": (5, None)})
br.stamp(3, 5, ["ggg", ".gg"], ink={"g": ("tarnished_gold", 5, None)})
assert br.tone[2, 5] == 5 and br.mat_override[5, 3] == "tarnished_gold"
assert (before == br.height).all()
```

### Preserve the face under the eyes

The two charts use different lower irises. The catchlights stay on the same side. Dots skip the underlying paint.

```python
from tempfile import TemporaryDirectory
from mc3d_craft import ModelBuilder

mb = ModelBuilder("face_study", tex_w=512, tex_h=512, ppu=2.0, auto_balance_edges=False)
mb.group("root", (0, 0, 0))
mb.group("head", (0, 5, 0), parent="root")
mb.cube("root", "ruff", (0, 2.5, 0), (6, 5, 5), "snow_fur")
mb.sculpt_cranium("head", "skull", (0, 7, 0), (10, 8, 8), "snow_fur")

def brow(br):
    br.stamp(4, 2, ["bb...bb"], ink={"b": (2, None)})

mb.brush("skull_core", "south", brow, base="quiet")
eye = {"*": ("glossy_eye", 6, None), "p": ("glossy_eye", 0, None),
       "i": ("glossy_eye", 4, None)}
mb.paint_eye_pair("skull_core", "south",
                  ["**pp", "pppp", "ppii", ".ii."],
                  ["**pp", "pppp", "iipp", ".ii."],
                  [(3, 4), (8, 4)], eye, protect_eyes=True)
mb.add_anim("idle", 2, {"head": [(0, (0, 0, 0)), (1, (0, 8, 0)), (2, (0, 0, 0))]})
audit = mb.audit_geometry_visibility()
assert audit["buried_slope_count"] == 0 and audit["strict_obb_connected_ratio"] == 1
eyes = audit["eye_visibility"]["skull_core.south"]
assert eyes["front"] == eyes["hero"] == eyes["total"] == [14, 14]
with TemporaryDirectory() as out_dir:
    result = mb.build(out_dir, mode="albedo_only")
    assert result["changed_focal_mask_count"] == 0
```

### Check the sightline through a visor

The front of the inset core sits at Z = 3.32 BB. The recess opens at 4.34 BB and its painted backplate faces outward at 3.79 BB. The solid behind the plate overlaps the core. The brow leaves room for the elevated camera.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from mc3d_craft import ModelBuilder

mb = ModelBuilder("visor_study", tex_w=512, tex_h=512, ppu=2.0, auto_balance_edges=False)
mb.group("root", (0, 0, 0))
mb.group("head", (0, 6, 0), parent="root")
mb.cube("root", "mantle", (0, 3.5, 0), (8, 7, 6), "weathered_slate_tile")
mb.sculpt_helm_shell("head", "helm", (0, 10, 0), (10, 9, 8), "volcanic_obsidian")
mb.recessed_eye_cavity("head", "visor", (0, 10, 4.34), width=9.2, height=4.5,
                       depth=0.55, wall_mat="oiled_iron", brow_mat="forged_steel",
                       host="helm_core")
mb.add_anim("idle", 2, {"head": [(0, (0, 0, 0)), (1, (0, 10, 0)), (2, (0, 0, 0))]})
audit = mb.audit_geometry_visibility()
assert audit["strict_obb_connected_ratio"] == 1 and audit["buried_slope_count"] == 0
eyes = audit["eye_visibility"]["visor_backplate.south"]
assert eyes["front"] == eyes["hero"] == eyes["total"] == [12, 12]
with TemporaryDirectory() as tmp:
    out_dir = Path(tmp)
    result = mb.build(out_dir, mode="labpbr_6ch")
    assert result["changed_focal_mask_count"] == 0
    assert len(list((out_dir / "Textures").glob("*.png"))) == 6
    spec = mb.export_blender_lookdev_spec(out_dir / "lookdev.json")
    assert spec["bounds"]["min_y_bb"] == 0
    mb.export_blockbench_mcp_ops(out_dir / "ops.json")
```

## Review before accepting a result

Check the compiled model and inspect the front, side and 3/4 views at thumbnail size. Zoom in on the same focal feature in the paint and the lit view. If an eye is obscured, adjust the opening or brow. If the subject disappears into the background, regroup the values around the focal point. Rebuild and compare the same views after each edit.

From the repository root, run `/usr/bin/python3 -B scripts/v4_1/build_rlvr_prompts_v4_1.py --verify` to test these blocks and the saved prompt bank. The routing probes check verifier dispatch. They do not score a model's ability to answer the briefs.
