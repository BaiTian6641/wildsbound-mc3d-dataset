# Wildsbound MC-3D Dataset (`wildsbound-mc3d-dataset`) — Mandatory Artist Pipeline & Agent Rules

> **Authority**: Applies to every agent (`Antigravity`, `Codex CLI`, `Claude`, subagents) authoring, reviewing, or distilling 3D Minecraft Dungeons × Cobblemon × Blockbench assets in this repository.

---

## 1. Hard Rule: NEVER One-Shot 3D Assets — Always Run the 3-Stage Artist Pipeline
One-shot generation ("一步直出" geometry + texture + animation in a single pass) produces AI-smell, deformed creature faces/eyes, starved UV strips, and defensive shortcuts. Every creature, mob, armor, prop, and hero asset MUST follow the proven Wildsbound 3-stage gated pipeline — and **every stage MUST stop for an independent full-resolution multimodal review before advancing**:

1. **Stage 1 — `W1 / W2`（白模/灰模起型、剪影、头脸解剖与骨骼挂点）**
   - Study real style anchor images FIRST via `/usr/bin/python3 ~/.codex/skills/blockbench-sculpted-style/scripts/study.py` (`01`–`09`, `S01`, `S02`) and open the returned anchor PNGs with your image viewer.
   - Build clean `Scripts/build_<asset>_w1w2.py` -> `Model/<Asset>.bbmodel` with clear flat-shaded zone-color clay (`albedo.png` zone tints ONLY — NO final textures, NO final animations yet!).
   - Enforce **Cobblemon × MC Dungeons Hybrid Cuboid Grammar** (`mc-blockbench-craft` + `RFC-0016 §1.1.5`): orthogonal-first core + restrained single-axis hero angles (`0` voxel stair-stepping, `0` multi-axis quasi-mesh over-slanting).
   - **Creature Head & Eye Geometry Law (`cranial_and_jaw_structural_reasoning.md`)**:
     * NEVER slap flat sticker eyes onto a vertical 90° front brick wall with a detached snout peg; NEVER use protruding square eye cubes (`0` protruding eye boxes unless anatomically justified like arthropod compound eyes).
     * Sculpt organic cranial flow (sloped nasal bridge, subtle brow overhang / orbital hood, clean jaw-to-cheek hinge with `0` floating lower-jaw slabs, `0` painted flat black mouth lines pretending to be jaw openings).
     * Eyes MUST read naturally across **Front (`+Z`), 3/4 Hero, AND Side (`+X`)** without vanishing or corner-splitting.
   - **UV Budget Law (Plan in W2, Lock Before T2)**:
     * Never waste 80–90% of a `512×512` atlas on tiny starved top-row strips! Pack UVs with generous, clean, positive-determinant (`det > 0`), non-overlapping islands (`>= 2px` gutter, `aspect <= 1.25`) and **unified, un-split eye/face UV islands** (`>= 8×6 px` per eye zone or dedicated local face density) so T2 brushwork has room for real iris/pupil/lid/catchlight craft.
   - Render `Reviews/W1W2/` clay multi-view + head/eye close-up boards (Blender 5.3.1 `Shade Flat + Closest` via `rayflock_render.py` / local headless Blender AND live Blockbench 5.2.4 MCP `validate_model` + `capture_multi_view`).
   - **STOP at W1/W2** -> Independent full-resolution multimodal `#0` Art Director audit MUST pass (`>= 9.2/10`) before touching T1/T2. Once passed, **SHA-256 lock W1/W2 geometry**!

2. **Stage 2 — `T1 / T2`（去 AI 味手绘像素贴图与克制 LabPBR 1.3）**
   - Continue in the **SAME persistent session** (`codex exec resume <SESSION_ID>`), preserving locked W1/W2 geometry.
   - Strictly enforce `DEAI_TEXTURE_GUIDE.md` + `mc-hybrid-style-and-pixel-art.md` + `texgraph_master_texturing_study.md` + `deai_mc_tex.py` craft:
     * **T1 Macro Form First**: unified top-left-front volume lighting, clear value hierarchy across torso/limbs/head, **`>= 55–85%` calm quiet zones**.
     * **T2 Directional Organic Clusters**: `2×2` / `3×2` / `L` / `T` hue-shifted pixel clusters (`ΔL ~ 6–12%` step) flowing continuously across cube seams (`0` per-face pattern restarts!).
     * **Zero AI/Procedural Blights**: `0` cow-spot / dalmatian stone camo, `0` pixel-confetti / bacon-camo armor noise, `0` flat untextured plastic/rubber-boot color blocks, `0` diagonal marble stains on cloth capes (use gravity-driven vertical folds), `0` four-sided dark/bright edge cages, `0` `2×2` checkerboards, `0` orphan pixels, `0` dead black (`#000000`), `height ∈ [118, 136]`.
     * **Focal Protection (`焦点保护`)**: exclude eyes, nose, mouth, and focal gems from global texture passes; craft rich `36–55+` color hue-shifted palettes; dim ears/boots/bracers so eyes & head hold primary visual focus.
   - Render `Reviews/T2/` boards: **Unlit + Cycles Lit 6-view board + 4× Head/Eye Macro Close-Up + Full `albedo.png` Atlas Sheet** (+ Blockbench MCP `textured` multi-view capture).
   - **STOP at T1/T2** -> Independent full-resolution multimodal `#0` Art Director audit MUST pass (`>= 9.3/10`) before touching A1!

3. **Stage 3 — `A1`（24fps 纯旋转 FK 动画、实机回放与 `#0` 终审封版）**
   - Continue in the **SAME persistent session** (`codex exec resume <SESSION_ID>`), preserving locked T2 textures byte-for-byte.
   - Author genuine pure-rotation FK loops (`non_root_position_channels == 0`, exact loop closure, real kinematic weight & ground contact at 96Hz, `strict_obb_connected_ratio == 1.0` across sampled poses).
   - Run live Blockbench 5.2.4 MCP `validate_model` + `capture_multi_view`, headless Cycles final board + peak-pose comparison board, AND `colab/rlvr_reward.py` v5.2 (`reward >= 0.96, errors == []`).
   - Emit both clean modular stage scripts (`Scripts/build_w1w2.py`, `Scripts/build_t2.py`, `Scripts/build_a1.py`) AND a consolidated deterministic `--out-dir` generator script (`gen_<asset>_final.py`) plus `seal_manifest.json` so **BOTH** multi-stage Artist Pipeline SFT trajectories AND single-script RLVR evaluation are supported!
   - **STOP at A1** -> Independent full-resolution multimodal `#0` First-Glance Veto Gate (`>= 9.3/10 FINAL SEAL`).

---

## 2. Mandatory Codex CLI Persistent Invocation & Skill/MCP Contract
Whenever invoking local `Codex CLI` (`GPT-6.3-Astra`) for 3D asset modeling, texturing, rigging, or scene lookdev:
- **Exact CLI Flags**:
  ```bash
  /Users/tianrui6641/.local/bin/codex exec --trust -m gpt-6.3-astra --effort persistent --reasoning-summary detailed --json -c 'approval_policy="never"' -s workspace-write -C /Users/tianrui6641/Projects/wildsbound-mc3d-dataset ...
  ```
  * **NEVER pass `--ephemeral`** (always preserve resumable session IDs in `~/.codex/sessions/` and resume across stages via `codex exec resume <SESSION_ID>`!).
  * **NEVER disable MCP (`blockbench` on port `8188` or `blender`)** — NEVER pass `mcp_servers.*.enabled=false`! Always include `--trust` so project MCP servers stay active.
  * **Blockbench Desktop Tab-Safety Lock**: Before opening a `.bbmodel` in live Blockbench 5.2.4 MCP, call `get_status`, NEVER close user tabs, serialize GUI open/validate/capture/close steps via `/tmp/bb_mcp_gui.lock` when parallel workers run, and close ONLY the temporary tab you opened.
- **Mandatory 6 Skills + 2 Wildsbound De-AI Norm Docs (MUST pass explicitly in EVERY modeling/texturing prompt!)**:
  1. `$blockbench-sculpted-style` (`~/.codex/skills/blockbench-sculpted-style/SKILL.md` + `scripts/study.py` + `references/cranial_and_jaw_structural_reasoning.md` + `references/texgraph_master_texturing_study.md` + `references/universal_anatomy_reasoning_and_self_check_principles.md` + `references/aesthetic_mood_spectrum_and_intent_router.md`)
  2. `/Users/tianrui6641/Documents/ChatGPT/Tass/.agents/skills/mc-blockbench-craft/SKILL.md` (+ `references/mc-hybrid-style-and-pixel-art.md` + `scripts/deai_mc_tex.py`)
  3. `$mc-scene-art` (`~/.codex/skills/mc-scene-art/SKILL.md`)
  4. `$stylized-chonk-body-shaping` (`~/.codex/skills/stylized-chonk-body-shaping/SKILL.md`)
  5. `$blender-core` (`~/.codex/skills/blender-core/SKILL.md`)
  6. `$blender-rendering` (`~/.codex/skills/blender-rendering/SKILL.md`)
  7. `/Users/tianrui6641/Projects/Wildsbound/docs/production/DEAI_TEXTURE_GUIDE.md` (read-only reference)
  8. `/Users/tianrui6641/Projects/Wildsbound/docs/rfc/RFC-0016-ArtStyleBible-And-ReferenceMappingSOP.md` (read-only reference)
- **Anti-Defensive Prompting Discipline**:
  * Never scare Astra into shrunken boxy cubes via punitive hard caps. State silhouette & aesthetic anchors first, keep `Wildsbound` and `Tass` strictly read-only, and never trust green numeric JSON without visual inspection (`#0` Player First-Glance Veto Gate).

---

## 3. Dataset Training Alignment (Muse-Glimmer-1.5-30B)
- Train `Muse-Glimmer-1.5-30B-Coder393` on **real multi-stage Artist Pipeline trajectories** (`W1/W2 clay -> multimodal critique -> W2 fix -> T1/T2 De-AI hand-painting -> multimodal critique -> T2 fix -> A1 animation`), NOT solely one-shot code dumps.
- Preserve every flawed prior round (Gemini Neon/Carbon R1–R4 AND Astra pre-skill one-shot boards) untouched as **hard-negative contrastive data** for Stage 1.5 Visual DPO and Stage 1 Multi-Turn Visual Rework SFT.
- Never leak API keys, local usernames/paths, or Anthropic-style copyright refusal lecturing into training JSONLs. Keep `data/v4_final/*` read-only and isolate heavy artifacts in `.gitignore`.
