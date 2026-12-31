# Wildsbound MC AI Toolkit (Reference & Spatial Benchmark Archive)

This directory archives the original zero-dependency reference handbook, spatial reasoning benchmark generator/scorer, interactive HTML5 lab, and clean-room Tide Station task catalog (`Wildsbound_MC_AI_Toolkit`):

- `mc_spatial.py` — Deterministic 8-type 3D spatial reasoning generator (`mirror`, `pivot`, `hierarchy`, `views`, `occlusion`, `contact`, `uv`, `ambiguity`), exact JSON scorer (`score`), 4-rotation 288-seam adjacency checker (`seams`), and self-test (`selftest`).
- `Wildsbound_MC_AI_Guide.md` — Reference handbook on pixel-art cluster craft, LabPBR 1.3, 4-rotation seams, locomotion, particles, and evaluation protocols.
- `Wildsbound_MC_Tasks.jsonl` — 24 clean-room Tide Station tasks (6 families × 4 actions) with `review_only` checks separated from task inputs.
- `Wildsbound_MC_Lab.html` — Offline interactive Canvas lab (3D winged courier joint/occlusion toy + 16×16 3-variant 4-rotation tile seam debugger + reference index).
- `AGENTS.md` — Standalone local-agent working checklist.

## Training Format Alignment Note

Files in this directory are preserved verbatim as reference and evaluation utilities. All training JSONL records generated into `data/` by `scripts/build_track_h_toolkit.py` are strictly translated into the unified **Wildsbound Sculpted System** (`Blockbench free`, `box_uv: false`, LabPBR 1.3, Blender 5.3 Cycles), excluding Bedrock `box_uv: true` integer-cube boilerplate, Java 1.21.5 `items/` loader wrappers, and third-party web URLs.
