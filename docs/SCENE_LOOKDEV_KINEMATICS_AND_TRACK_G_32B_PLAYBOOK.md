# Clean-Room 3D Scene Lookdev, Kinematics & Track G Distillation Playbook (`Muse-Glimmer-1.5-30B/32B` Full Fine-Tuning)

> **Compliance & Clean-Room Scope**: 100% Apache-2.0 / publishable clean-room specification aligned with [ART_STYLE_AND_DEAI_CONTRACT.md](ART_STYLE_AND_DEAI_CONTRACT.md) and [README.md](../README.md). Zero third-party copyrighted reference images, zero external franchise names, and zero proprietary asset paths. Every rule, code recipe, DPO preference rubric, and RLVR verifier gate below is abstracted from native original Blockbench, Blender 5.3 Cycles, and WebGL2 QA pipelines.

---

## 1. Strategic Gap Filled for Full Fine-Tuning

The existing `Tracks A–F` (`818` samples) teach **isolated single-asset construction** (cuboid creatures, props, armor, weapons, and de-AI pixel PBR). Full fine-tuning of a 30B/32B dense multimodal coder (`Muse-Glimmer-1.5`) into a production 3D technical art director requires four additional capabilities:

1. **Multi-Plane Scene Composition, Atmospheric Perspective & Physical Optics** (staging scale across foreground/midground/farground, underwater Snell's window refraction, two-phase turbid liquid shaders, nocturnal chiaroscuro without ambient grey wash, and single-ray volumetric light shafts).
2. **Role-Differentiated Geometry & Real-Time Skinning Rigor** (knowing when strict pure-cuboid stratification beats smooth meshes, when continuous manifold 4-weight membranes are required, and how to pass native editor/engine constraints without explosion).
3. **Biomechanically Grounded Character Kinematics & Sub-Frame Verification** (joint multi-objective gait/landing solvers, parent-relative joint-twist decomposition, half-frame depsgraph collision auditing, and seamless periodic shader advection).
4. **Long-Horizon Anti-Churn Self-Correction** (diagnosing representation bottlenecks and metric-Goodharting traps in 1 step rather than executing 20+ reactive symptom-patching iterations).

---

## 2. Role-Based Geometric, Filtering & Engine Constitution

Extends `ART_STYLE_AND_DEAI_CONTRACT.md` from single assets to full rendered environments and animated characters:

### 2.1 Geometric Representation by Asset Role
| Asset Role | Mandatory Primitive Discipline | Hard Invariant |
| :--- | :--- | :--- |
| **Colossal Monuments, Architecture, Terrain Spits, Hard Props & Weapons** | **100% Pure Oriented Cuboids (`type == 'cube'`)** | Never slip smooth cones, curved cylinders, or subdivided organic meshes into cuboid scenes; build sweeping monumental silhouettes from high-density layered cuboids (`1,000–3,500+` elements) verified as 1 connected component via 15-axis OBB SAT. |
| **Articulated Flexible Membranes (Wing Patagia, Capes, Fins)** | **Single-Component Manifold Skinned Quad Surface** | Disconnected floating vane strips create shredded clutter and unfixable solver churn. Use one continuous manifold sheet (`non_2_valent == 0, winding_errors == 0`), cap every vertex to `<= 4` normalized bone weights (`sum = 1.0 ± 1e-6`) *before* thickening, match front/back vertex weights and quad starting corners (parallel triangulation diagonals), and preserve clean primary-side pixel UVs with shallow (`<= 25%`) underside structural relief. |
| **Refractive Water / Free-Surface Optical Interfaces** | **Single-Sheet Continuous SubSurf Surface Extracted from Voxel Wave Peaks** | Discrete solid water blocks create internal vertical walls that break total internal reflection (TIR) and Snell's window. Extract top-face centroids from the voxel wave grid into a single manifold quad sheet (`euler_characteristic == 1`, zero internal edges) with `SubSurf(2)` and one `BsdfGlass` interface. |

### 2.2 Strict Texture-Filtering Separation (Anti-Mosaic Rule)
- **Pixel-Art Surface Maps** (`Albedo`, `Emissive`, `Roughness`, `Metallic` on cuboids and character atlases): **100% `Closest` (nearest-neighbor)**, sRGB for color/emissive, Non-Color for data.
- **Continuous Optical / Fluid / Caustic Data Maps** (wave-normal tiles, macro flow/emulsion density maps, precomputed caustic atlases applied to smooth SubSurf water/volume meshes): **NEVER apply global `Closest` assertions**. Pre-filter macro flow maps with separable multi-pass box smoothing (16-bit Non-Color) and sample with `Linear` or `Cubic` interpolation to prevent grazing-angle checkerboard mosaic artifacts.

### 2.3 Target Engine Scope
- **Primary Actor Stack (~90% budget)**: Blockbench Free/Generic JSON + headless Python + Blender 5.3+ Cycles (AgX, GPU/cluster-ready, zero driver dependencies).
- **WebGL2 / HTML5 Secondary Role**: Do **not** spend 32B Actor capacity training full Three.js realistic scene lighting. Retain WebGL2/HTML5 strictly for:
  1. **Critic / DPO Negative Exemplars** (demonstrating Goodhart's Law: green quantitative pixel checks paired with unoccluded additive light cards and neon paint artifacts).
  2. **Automated Quantitative Pixel Auditing** (HSV mask checks, chiaroscuro `p85/p20`, clipping %, sea-vs-shore luma contrast, dry-vs-final MAD).
  3. **Lightweight Offline QA Viewers** (zero-CDN A/B swipe comparisons, `requestVideoFrameCallback` frame-locked dual-camera video players, interactive GLB orbit inspection).

---

## 3. Seven Universal Engineering & Visual Taste Laws

Encode these seven laws as high-priority Critic rubrics and Actor system priors:

1. **Anti-Goodhart Visual QA Law**: Numeric metrics that do not mirror target-engine/physical constraints routinely pass catastrophic failures (e.g., end-effector occlusion % hiding a `269°` forearm over-twist; integer-frame foot checks hiding `36 mm` half-frame stair clips; unlimited-weight offline skinning hiding `>4`-weight editor spike explosions; global zero-overlap rules inducing anatomically severed limb-membrane retreats; green HSV/chiaroscuro stats hiding fake additive light cards). Always pair runtime-faithful sub-frame QA with stripped-lighting close-up 4-view visual inspection—never verify rigging or shaders solely from wide establishing shots.
2. **Representation-Before-Solver Law**: If a physics/cloth/camera solver requires escalating special-case hacks across two consecutive iterations, halt parameter tuning and audit the underlying representation (topology, spatial staging setback, primitive class, or boundary interface).
3. **Filtering Separation Law**: Enforce `Closest` strictly on discrete pixel-art textures and `Linear`/`Cubic` on continuous SubSurf optical/flow data; never run a blind global `all(n.interpolation == 'Closest')` assertion on mixed-medium scenes.
4. **Modular Pipeline Over Monolithic Scripts Law**: Split scene production into independent, single-responsibility stages (`assets → proof → stage → materials → lookdev → qa → render`) rather than 3,000-line monolithic scripts. Support non-destructive `-- lookdev` relighting passes on locked geometry with structural material locks (`MaterialLock.json`).
5. **Single Source of Truth Across Optics & Staging Law**: Derive spot/directional lights, volumetric scatter cones, and analytic water caustics from one shared world-space ray descriptor; derive underwater caustics from the exact wave heightfield GLB; derive dual-camera character parity via SHA-256 over evaluated rig/action/shape-key buffers.
6. **Provenance & Upstream Hygiene Law**: Every rendered deliverable sidecar JSON must assert `blend_sha256 == active_blend_sha256` to prevent stale renders from prior lookdev passes contaminating A/B sliders or exposure reports. Every animation solver must purge legacy upstream subframe keys in its active range before writing new curves.
7. **Joint Multi-Objective Convergence & Stop-Condition Law**: Formulate coupled kinematics/rigging constraints as one joint optimization problem (balance + 2nd/3rd-order smoothness + soft IK reach reserve + constant-chord secondary flexion + landing shock absorption) instead of adding one constraint per generation. Freeze and ship immediately once all hard gates pass and close-up A/B visual gain drops below `< 2 px`.

---

## 4. Eighteen Reusable Actor & QA Recipes (Clean-Room Code Patterns)

### Group A — Scene Optics, Volumetrics & Lookdev (Blender 5.3+ Cycles)

1. **Single-Interface Snell's Window Mesh from Voxel Wave Peaks**:
   - Parse wave-peak GLB binary chunk directly, average every 4 top-face vertices into a structured `(rows, cols, 3)` height grid (Y-up → Z-up swizzle), stitch into one manifold quad sheet (`euler_characteristic == 1`), apply `SUBSURF(render_levels=2)`, and assign a single `BsdfGlass(IOR=1.337, Roughness=0.004)` with Fresnel grazing tint. Cycles automatically inverts IOR on underwater backface hits, yielding authentic `48.41°` critical-angle refraction and outer TIR without fake sky holes.
2. **Precomputed Multi-Depth Refracted Caustic Atlas**:
   - Offline in NumPy, sample `np.gradient` + tiled tangent normal maps on a `5×` oversampled grid (`3200²` rays → `640²` atlas), apply exact vector Snell refraction (`eta = 1/1.337`), intersect 3 target depth planes (`2.0, 3.5, 5.0 m`), bin flux via `np.bincount`, normalize, and pack into RGB of one Non-Color map. In shaders, reproject underwater world coordinates along the mean refracted ray and linearly interpolate R→G→B by depth. Zero path-traced caustic noise.
3. **Zero-Bounce Folded-Coordinate 3D Colloid Volume (Plus VDB Bake Trigger)**:
   - Lock `volume_bounces = 0`, drive sculptural 3D wisps via chained Gaussian-damped axis-angle `VectorRotate` folds (`angle = amount * exp(-1.31 * ||(p-c)/span||^2)`) interleaved with 3D `TexNoise`, multiply density by radial subject clearance masks ("breathing pocket") so fog wraps behind and around limbs without veiling the focal face, and compensate with depth-attenuated `VolumePrincipled` emission + dark absorption. **Performance rule**: once lookdev locks, bake multi-roll procedural volumes (`> 3` rolls / `> 4` 3D noise nodes, which consume `> 90%` GPU time) into a static `.vdb` grid for `5–10×` faster multi-camera or turntable rendering.
4. **UV-Preserving `BVHTree` Waterline Column Trimming**:
   - Evaluate the SubSurf water sheet via `BVHTree.FromObject(water, depsgraph)`. For liquid columns/spouts crossing `z = 0`, recursively bisect crossing triangles along longest XY edges with linear UV interpolation and clip buried internal caps at `hit_z(x, y) + 0.00145`, preserving root geometry in native `.bbmodel` files while eliminating underwater internal shelves.
5. **Two-Phase Refracted Turbid Colloid Sea & World Contact Masks**:
   - Separate a top sheared pale emulsion layer (`0.5–2.0 m` optical thickness) from deep refracted dark undercurrents: refract view vector `I` through `IOR = 1.337`, displace world sample coordinates laterally by `I * (-path / IOR)` to read the deeper band-limited flow atlas, attenuate top wax fraction via Beer-Lambert `exp(-k * path)`, and combine `BURLEY` SSS + `Coat` + grazing `BsdfAnisotropic` + localized `BsdfRefraction` windows over shallowly submerged silhouettes. Bake real object waterline footprints into `CLIP`-extended world-UV dark wet-meniscus masks instead of painted rings.
6. **Camera/Glossy vs. Diffuse World Split & Per-Collection Light Linking (True Nocturnal Chiaroscuro)**:
   - Route world sky via `ShaderNodeLightPath`: `max(Is Camera Ray, Is Glossy Ray)` reads stratified cold cloud decks, restrained desaturated horizon mist (`Sat <= 0.12`), and crisp stars; diffuse rays read a separate low-luminance hemispherical fill so dark nights never wash into ambient blue-grey mud. Combine grazing low-elevation `SUN` (`visible_glossy=False`) with localized `AREA` rims bound via `obj.light_linking.receiver_collection`.
7. **Unified Single-Ray Volumetric Shafts & Physical Occluder Caustics**:
   - Define each glancing light shaft via one descriptor `(origin, azimuth, horizontal_run, half_width, depth, mist, shine, power)` that simultaneously generates: (a) aimed Cycles `SPOT`, (b) oriented wireframe scatter/emission box (`visible_shadow=False`) with radial cone widening, and (c) analytic world-space caustic footprint inside the water shader. For caged luminous cores, set `visible_shadow = False` on the inner emitter mesh while keeping `visible_shadow = True` on the outer architectural ribs/cage to cast sharp geometric shadows. Leave homogeneous `VolumePrincipled.Density` unlinked whenever spatial noise is unnecessary (~15× GPU speedup).
8. **Macro-Smooth Analytical Meniscus Normals Over Stepped Cuboids (Anti-Sawtooth Cap)**:
   - Inject continuous cross-section vector attributes onto stepped liquid cuboids blended with geometry normals (`BURLEY` SSS + `Coat`, `Transmission = 0`), but **cap specular lobe sharpness** (`width <= 90`, `Coat Roughness >= 0.06`) so reflections bridge discrete block risers cleanly without snapping into harsh zig-zag lightning lines.
9. **Recessed Fractured Voids with Geometry-Scale AO (Anti-Eyeball / Anti-Sticker)**:
   - Never carve smooth symmetrical ovals (triggers biological eyeball pareidolia) or paste flush glowing decals onto flat walls. Frame focal energy breaches with jagged asymmetric stepped cuboid walls, recess the interior cavity physically, and multiply interior luminance by high-distance Cycles `AmbientOcclusion` (`10–15 m`).
10. **Zero-Seam Periodic Shader Advection (24s Looping Animations)**:
    - Auto-discover all animated `Drift / *` `VECT_MATH` nodes across World and Materials; convert linear translation into dual half-period phase-shifted samples wrapped strictly at `frame = N//2 + 1`, blended after texture lookup via `w(t) = 0.5 - 0.5 * cos(2πt/T)` so the wrap discontinuity occurs at `w = 0, dw/dt = 0`. Pair with integer-harmonic wave/pulse frequencies and verify `wrap_mean_step ≈ interior p95–max` on FFmpeg-decoded frames.

### Group B — Verified Blender 5.3+ Engine Traps & Workarounds

11. **Four Mandatory Blender 5.3+ Pipeline Guards**:
    - **Volume `MixRGB` Crash**: Never nest legacy `ShaderNodeMixRGB` inside heterogeneous Cycles volume graphs; replace with `ShaderNodeVectorMath` (`ADD(SCALE(c1, 1-t), SCALE(c2, t))`).
    - **glTF Quaternion Trap**: `bpy.ops.import_scene.gltf` sets `rotation_mode = 'QUATERNION'`, silently ignoring `rotation_euler` writes. Always set `o.rotation_mode = 'XYZ'` before Euler assignment and assert `matrix_world.to_3x3()` parity.
    - **Headless Multi-Scene Persistence**: Background saves drop copied linked scenes without active windows; set `scene_copy.use_fake_user = True` on every aspect-ratio/camera scene gate and validate by reopening a detached copy in a clean `TemporaryDirectory`.
    - **Layered Action Channelbags & Compositor**: Iterate `action.layers → strips → channelbags → fcurves` in Blender 5.x; build compositor glare inside `CompositorNodeTree` / `compositing_node_group` (`Fog Glow`, `Threshold >= 0.83`, `Strength <= 0.24`).

### Group C — Character Rigging, Biomechanics & Continuous Membranes

12. **15-Axis Vectorized OBB SAT Connectivity Gate**:
    - Extract `(center, half_extents, R)` for every cuboid, sweep-and-prune on X-AABB bounds, evaluate all 15 Separating Axis Theorem directions (`3 + 3 + 9` cross axes) in NumPy batches, and run Union-Find to assert `components == 1` across `3,000+` pure cubes (zero floating fragments).
13. **Bidirectional Opaque-Texel UV Selection & `loop_triangles` Safe Export**:
    - On zero-thickness voxel planes, compare opaque texel count across opposing faces (`east` vs `west`) instead of hardcoding one face so thin wings/fins never vanish. When exporting Blender meshes containing `>4`-gon faces back into Blockbench Free format, iterate `mesh.loop_triangles` corner indices directly so UV seams never stripe.
14. **Continuous Manifold 4-Weight Canopy Membrane + Seam Whitelist + Curvature-Damped Flex**:
    - Build limb-attached membranes as one closed manifold surface spanning torso → upper arm → elbow → wrist cuff (`0.10 mm` inside cuff). Enforce `<= 4` normalized bone weights (`±1e-6`), identical weights across front/back thickness pairs, and identical starting vertex corners on paired quads (parallel triangulation diagonals). In collision QA, explicitly whitelist the cuff-inset UV band (e.g. `u∈[0,3], v∈[27,30]`) rather than retreating the attachment rail mid-forearm, and test active independent flexion on a **frozen-limb pose** using Laplacian displacement-damped edge/diagonal relaxation (`195` iters, `0` self-hits) plus radial spar camber `< 5%`.
15. **Quarter-Frame Parent-Relative Joint Unwrapping & Quaternion Sign-Flip Gate**:
    - Solve upper-arm elbow plane first, allocate axial roll to forearm (`to_swing_twist`), and confine wrist to flexion (`<= 42°`). Evaluate F-curves at `0.25f` resolution, assert raw quaternion magnitude `> 0.90` (catching antipodal `q/-q` half-frame flips), continuously unwrap axial roll (`|forearm_roll| <= 90°`, `|wrist_roll| <= 12°`), and run `1/8`-frame inter-digit BVH checks.
16. **Joint Biomechanical Gait & Soft-IK Landing Solver**:
    - Co-solve in one world-space objective: (a) grounded contact hull (`z < 6 mm`) with **rear-spur load cap (`p_eff = 0.24 * p_rear + 0.76 * p_pad`)**, (b) banded 2nd + 3rd-order world trajectory regularization (`R = W + λ2 DᵀD + λ3 JᵀJ`), (c) constant-bone-length micro-reverse-curve hock chord coupling `L2 = sqrt((k*L0)^2 + s0^2 - s^2) + sqrt(((1-k)*L0)^2 + s0^2 - s^2)`, (d) **soft airborne IK reach-reserve pullback** (`offset = 0.25 * max(0, margin - |L - cap|)^2 / margin`, decaying to `0` at touchdown) to eliminate knee-extension pops (`d2 < 20 mm/f²`), and (e) critically damped landing impulse `((x/2.6)^2 * exp(2 - x/1.30))` with wings remaining flared as airbrakes until pelvis weight absorption finishes.
17. **World-Space OpenVDB Mist Advection + Zero-Push Ablation Gate**:
    - Advect ambient 3D world-space fog via evaluated surface samples + palm-normal velocity ellipsoid (`max(0, dot(v, n_palm))`). **Never** attach artificial fingertip/wingtip particle emitters (reads as smoke jets/cartoon rings). Verify physicality against a twin `gainBody = 0` no-push control simulation and measure localized probe clear-and-refill curves.
18. **Multi-Tier Automated QA & Offline Review Suite**:
    - **Ray-Cast Grounding & Sightline Gate**: Evaluate depsgraph at half-frames (`0.5f`), snap soles via downward `scene.ray_cast` (`gap 0.0–1.5 mm`), cast camera-to-COM sightline rays (`0` occlusions), project all vertices (`max(|NDC_xy|) < 0.97`), and compute SHA-256 over rig/F-curve/shape-key buffers to prove dual-camera pose parity.
    - **Shader-Graph + Pixel + Provenance Gate**: Walk active `OutputMaterial` graphs programmatically (asserting colorspaces, SSS modes, value bounds, zero banned nodes, packed images), run quantitative HSV/luma/chiaroscuro/clipping pixel audits, and assert `blend_sha256` freshness on every rendered plate.
    - **Diagnostic Contact Sheets & Synced Viewer**: Always inspect stripped-lighting close-up 4-up plates (`3/4 + limbs-isolated close-up + oblique top + rear`) and `+3s` post-stop idle windows; pair dual-camera videos via `requestVideoFrameCallback` timestamps in zero-CDN offline HTML viewers.

---

## 5. Long-Horizon Training Curriculum: Compressed Optimal-Path + Root-Cause Refactor

To prevent `Muse-Glimmer-1.5` from imitating 20-generation reactive symptom patching during full fine-tuning, split trajectory distillation into **two strictly separated training behaviors**:

### 5.1 Positive Actor SFT — Compressed 3–5 Step Architecture-First Trajectories
Synthesize clean, optimal multi-turn SFT dialogues demonstrating rapid convergence:
1. **Step 1 (Architecture & Invariant Lock)**: Declare role-based primitive types, staging setback distances, shared ray/optic descriptors, attachment seam UV whitelists, and joint kinematic constraints *before* writing scene code.
2. **Step 2 (Modular Build + Proof Plates)**: Generate decoupled modules (`assets → stage → shaders → qa`) and render neutral-lit 4-up orthographic/close-up proof boards + NoFog dry pass.
3. **Step 3 (Joint Physics / Optics / Lookdev Pass)**: Run single-pass joint optimization (or non-destructive `-- lookdev`), checking sub-frame depsgraph QA, shader-graph assertions, and quantitative pixel metrics.
4. **Step 4 (Targeted Visual Critic Polish → Hard Stop)**: Inspect close-up A/B plates, fix any remaining `<10%` visual/silhouette defects, verify `blend_sha256` freshness across ALL plates, and **freeze immediately** once all stop-conditions are green.

### 5.2 Negative / Recovery SFT & DPO — Single-Turn "Recognize Dead-End → Architectural Refactor"
Convert every real-world historical detour into **single-turn diagnostic recovery pairs** (Input: flawed render + failing/misleading QA log → Output: root-cause diagnosis rejecting symptom patches + clean architectural refactor):
- *Dead-End Pattern 1*: Cartoon secondary FX emitters added to coarse fog → **Refactor**: delete emitters, rely on palm-normal ambient advection + control ablation.
- *Dead-End Pattern 2*: Escalating cloth/collision solver hacks on fragmented multi-strip membranes → **Refactor**: replace topology with single-component 4-weight continuous canopy + cuff UV whitelist.
- *Dead-End Pattern 3*: Global zero-overlap gate causing mid-limb membrane retreat → **Refactor**: restore anatomical joint-inset anchor + explicit seam UV-band whitelist.
- *Dead-End Pattern 4*: Sequential 1-constraint-per-gen gait whack-a-mole → **Refactor**: formulate single banded quadratic + soft-IK + capped-CoP joint solver.
- *Dead-End Pattern 5*: Goodhart-passing metrics with fake additive light cards / neon paint water / tiled carpet → **Refactor**: replace additive cheats with physically refracted Beer-Lambert colloid + single-ray occluded shafts.
- *Dead-End Pattern 6*: Stale cross-pass comparison plates & global `Closest` mosaic on SubSurf water → **Refactor**: add `blend_sha256` freshness gate + separate `Closest` (pixel art) vs `Linear` (optical/flow) assertions.

### 5.3 Quantified RLVR Stop-Conditions (When to Freeze & Ship)
- **Geometry / Skinning**: `components == 1` (pure cuboid monuments), `non_2_valent == 0`, `winding_errors == 0`, `max_weights_per_vert <= 4` (`sum = 1.0 ± 1e-6`), `uncovered_attachment_rail <= 0.01 mm`, `0` non-whitelisted half-frame BVH overlaps, `0` half-frame normal flips `>= 60°`.
- **Kinematics**: Grounded capped-CoP violations `0` (`max <= 3 mm`), pelvis 3rd-order jerk `p95 < 10 mm`, knee 2nd-order diff `< 60 mm/f²` (walk) / `< 25 mm/f²` (landing), stance toe slip `p95 < 0.5 mm/f`, forearm roll `<= 90°`, wrist bend `<= 42°`, quaternion magnitude `> 0.90`, post-stop `+3s` idle drift `< 0.5 mm/f`.
- **Optics / Framing / Provenance**: `0` camera-to-subject occlusions, `max(|NDC_xy|) < 0.97`, `0` foreground-to-midground silhouette tangents, `0` unextracted stale `blend_sha256` plates, periodic loop `|wrap_step - interior_max| < 0.01` luma units, and close-up visual A/B delta `< 2 px`.

---

## 6. `Track G` Dataset Extension Specification (Scene Lookdev, Kinematics & Visual DPO)

Designed to plug cleanly alongside existing `Tracks A–F` in `wildsbound-mc3d-dataset` without modifying any existing scripts (`dump_*`, `validate_and_pack.py`, `colab/train_*`).

### 6.1 Three Proposed Sub-Files Under `data/raw_dumps/track_g/`
1. **`track_g_dpo_critic.jsonl`** — Multimodal Visual DPO Preference Pairs (for DPO / Reward-Model / Critic VLM training):
```json
{
  "id": "G-DPO-01",
  "track": "G_visual_dpo",
  "domain": "underwater_lookdev",
  "clean_room_verified": true,
  "external_ref_images_used": 0,
  "prompt": "Evaluate these two multi-aspect underwater cuboid-stylized scene renders for nocturnal value hierarchy, volumetric atmosphere readability, and focal particle separation. Select the stronger render and provide actionable technical art critique.",
  "images_chosen": ["data/images/<sha256_chosen>.png"],
  "images_rejected": ["data/images/<sha256_rejected>.png"],
  "chosen_critique": "<generalized de-IP visual analysis explaining 3-tier nocturnal value hierarchy, removal of washout shafts, and sculpted 3D colloid breathing gap>",
  "rejected_critique": "<flawed praise of flat cyan compression or missed defect>",
  "rubric_tags": ["value_hierarchy", "volumetric_occlusion", "specular_cap"],
  "severity": "major"
}
```
2. **`track_g_actor_recipes.jsonl`** — Compressed Architecture-First Scene/Rigging SFT (3–5 step optimal trajectories + verified Blender 5.3 / Blockbench Python snippets + QA gate code):
```json
{
  "id": "G-ACT-01",
  "track": "G_actor_recipe",
  "category": "optics_snell_window",
  "engine": "blender_5_3_cycles",
  "messages": [
    {"role": "system", "content": "<clean-room 3D Technical Art Director contract>"},
    {"role": "user", "content": "<generalized scene/rigging brief + hard constraints>"},
    {"role": "assistant", "content": "<Step 1 architecture lock + Step 2 modular Python implementation + Step 3 automated QA assertions>"}
  ],
  "verified_gates": ["euler_characteristic==1", "rotation_mode==XYZ", "use_fake_user==True", "filtering_separation"]
}
```
3. **`track_g_rootcause_refactor.jsonl`** — Single-Turn Anti-Churn Recovery SFT (image + misleading green metric log → root-cause diagnosis + architectural refactor):
```json
{
  "id": "G-REF-01",
  "track": "G_rootcause_refactor",
  "anti_pattern": "global_zero_overlap_limb_retreat",
  "images": ["data/images/<sha256_defect_closeup>.png"],
  "input_log": "<excerpt showing 0 palm hits achieved via 68mm mid-forearm membrane detachment>",
  "diagnosis": "<identifies missing cuff UV-band seam whitelist causing anatomical severing>",
  "refactor_patch": "<extends arm rail to wrist cuff + adds explicit (u,v) seam whitelist + curvature-damped flex relaxation>"
}
```

### 6.2 Clean-Room 26-Pair Visual DPO Taxonomy Index (`G-DPO-01` .. `G-DPO-26`)

All 26 pairs are strictly sourced from native user-authored renders (0 external photos, 0 game screenshots) and abstracted into franchise-free evaluation archetypes:

| ID Range | Archetype Family | Count | Generalized Visual & Technical Distinctions Taught |
| :--- | :--- | :---: | :--- |
| `G-DPO-01` – `G-DPO-05` | **Underwater Optics & Participating Media** | 5 | Nocturnal 3-tier value hierarchy vs mid-cyan washout (`01`); continuous `IOR=1.337` Snell's window vs voxel cutout hole (`02`); clear focal sightline & subordinate foliage vs transform-bug occluder (`03`); depth-graded volume vs clinical dry pass + cross-pass provenance check (`04`); smooth meniscus specular & continuous water normal vs global `Closest` mosaic & zig-zag highlight (`05`). |
| `G-DPO-06` – `G-DPO-13` | **Monumental Cuboid World-Building, Nocturnal Skies & Cross-Engine Lookdev** | 8 | High-density 3,000+ layered cuboid monument vs coarse 350-cube spiky wedge (`06`); pure-cuboid curve stratification vs style-breaking smooth mesh drift (`07`); recessed jagged AO-darkened void vs oval eyeball pareidolia / flush emissive sticker (`08`); wind-sheared cold stratus sky & misted horizon vs sterile gradient & knife-edge seam (`09`); refracted two-phase turbid colloid sea vs neon paint splatters / `4.8m` tiled carpet (`10`); dark-vs-light current contrast vs flat pale lagoon (`11`); localized sea-smoke scale cue vs zero-fog depth collapse (`12`); tangent-free actor staging & physically occluded light shafts vs foreground-to-core tangent & fake additive beam quads (`13`). |
| `G-DPO-14` – `G-DPO-20` | **Atmospheric Interaction, Cinematography & Continuous Membrane Topology** | 7 | Bidirectional opaque-texel thin planes + clean volumetrics vs culled missing wing & 2-spp fireflies (`14`); palm-outward ambient mist parting vs cartoon vortex ring & fingertip steam emitters (`15`); architectural setback + world-ray torn eclipse clouds vs cramped wall & radial-blur swirl (`16`); parent-relative forearm twist distribution vs `65.8°` broken wrist (`17`); pressure-dispersing hem cloth & anatomical tail-port aperture vs rigid wrist slicing & tail-through-coat piercing (`18`); unified manifold draped canopy vs cluttered fragmented strips (`19`); smoothed `3.1°` trailing contour & 4-weight real-time parity vs `131.5°` trailing notch & ventral armpit blister (`20`). |
| `G-DPO-21` – `G-DPO-26` | **Sub-Frame Membrane Anchoring, Biomechanics & Landing Choreography** | 6 | Unbroken 30-segment elbow/forearm attachment rail vs flexion air void (`21`); unmarred dorsal pixel atlas + `20%` ventral relief vs heavy dark dorsal ribs cutting artwork (`22`); wrist-cuff inset anchor & compact back fold vs `68 mm` mid-forearm retreat stub & rigid protruding wing boards (`23`); smooth `<5%` full-spread radial spar arc vs `13%` carpal S-kink (`24`); sequential proximal-to-distal fold flow vs accordion pleating & detached stub (`25`); grounded capped-CoP gait + airbrake flare & staggered touchdown vs `362 mm` CoP instability & unresolved mid-air cutoff with skybox wall (`26`). |

### 6.3 Deterministic RLVR Verifier Checklist (For Extending `colab/rlvr_reward.py`)

Each verifier below returns a deterministic binary gate or bounded continuous reward in `[0, 1]` suitable for Stage 2 GRPO / RLVR without relying on subjective heuristics:

1. **`verify_cuboid_connectivity`**: Asserts `all(e.type == 'cube')` on monument/architecture exports + vectorized 15-axis OBB SAT `components == 1`.
2. **`verify_manifold_canopy_skin`**: Asserts `components == 1`, `non_2_valent == 0`, `winding_errors == 0`, `max_bone_weights <= 4`, `abs(weight_sum - 1.0) <= 1e-6`, matched front/back weights & quad start vertices, and `loop_triangles` UV integrity.
3. **`verify_filtering_separation`**: Walks Blender `OutputMaterial` node trees; asserts `Closest` on pixel-art surface maps AND forbids `Closest` on SubSurf continuous wave/flow/caustic maps; asserts 100% packed images, zero legacy `MixRGB` inside volume trees, `rotation_mode == 'XYZ'`, and `use_fake_user == True` on multi-gate scenes.
4. **`verify_subframe_biomechanics`**: Evaluates saved `.blend` depsgraph at `0.5f` / `0.25f` resolution; enforces quaternion magnitude `> 0.90`, anatomical forearm/wrist twist bounds, `24%` rear-spur capped CoP violation `<= 3 mm`, pelvis 3rd-order jerk `p95 < 10 mm`, knee `d2 < 60 / 25 mm/f²`, toe slip `p95 < 0.5 mm/f`, uncovered arm-rail `<= 0.01 mm`, and `0` non-whitelisted BVH overlaps.
5. **`verify_optics_and_framing`**: Checks `euler_characteristic == 1` on Snell water interface, `0` camera-to-subject ray occlusions, `max(|NDC_xy|) < 0.97`, dual-camera SHA-256 pose parity, and `wrap_mean_step` loop continuity on decoded video frames.
6. **`verify_provenance_and_pixel_qa`**: Asserts `sidecar['blend_sha256'] == current_blend_sha256` across ALL delivered plates (blocks stale cross-pass contamination) and verifies quantitative pixel bounds (sky `B > G > R`, desaturated horizon `Sat <= 0.12`, `0%` hard highlight clipping, chiaroscuro range, sea-vs-shore luma separation, fog-toggle MAD `> 0.05`).
7. **`verify_clean_room_scrubber`**: Extends `scripts/scrubber.py` to block any external `References/` path, third-party photo hash, personal username, or franchise proper noun before packing `track_g_*.jsonl` into the Colab training bundle.
