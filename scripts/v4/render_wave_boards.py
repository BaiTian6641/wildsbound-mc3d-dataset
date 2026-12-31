#!/usr/bin/env python3
"""Batch RayFlock 4-Node Cycles board renderer for Wave-2 assets (`--wave 2A --round 1|2`).

Renders all assets in the selected wave concurrently (up to 2 assets x 4 RayFlock workers)
using `pilot_assets/render_mc3d_board.py --mode dual --samples 64 --tile-size 640`.
Automatically skips any asset whose `board_r<round>.png` already exists and is newer than its `.bbmodel`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RENDER_SCRIPT = ROOT / "pilot_assets/render_mc3d_board.py"
SPECS_PATH = ROOT / "scripts/v4/wave2_specs.json"
WAVE2_ROOT = ROOT / "wave2_assets"


def render_one(spec: dict, rnd: int, samples: int, tile_size: int, force: bool) -> dict:
    slug = spec["slug"]
    adir = WAVE2_ROOT / slug
    out_dir = adir / f"r{rnd}_out"
    bb = out_dir / f"{slug}.bbmodel"
    board = adir / f"board_r{rnd}.png"
    if not bb.is_file():
        return {"slug": slug, "status": "missing_bbmodel", "board": str(board)}
    tex_dir = (out_dir / "Textures") if (out_dir / "Textures" / "albedo.png").is_file() else out_dir
    if not (tex_dir / "albedo.png").is_file():
        return {"slug": slug, "status": "missing_albedo_png", "board": str(board)}
    if board.is_file() and not force and board.stat().st_mtime >= bb.stat().st_mtime:
        return {"slug": slug, "status": "skipped_up_to_date", "board": str(board)}

    cmd = [
        "/usr/bin/python3",
        str(RENDER_SCRIPT),
        "--bbmodel", str(bb),
        "--textures-dir", str(tex_dir),
        "--out-board", str(board),
        "--mode", "dual",
        "--samples", str(samples),
        "--tile-size", str(tile_size),
        "--title", f"{slug} | R{rnd} ({spec['category']} / {spec['texture_mode']}) | RayFlock {samples}spp",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
    if res.returncode != 0 or not board.is_file():
        return {
            "slug": slug,
            "status": "failed",
            "error": (res.stderr or res.stdout)[-600:],
        }
    return {"slug": slug, "status": "ok", "board": str(board), "bytes": board.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", type=str, required=True, help="Wave ID (2A, 2B, 2C, 2D, or ALL)")
    ap.add_argument("--round", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--tile-size", type=int, default=640)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    specs = json.loads(SPECS_PATH.read_text(encoding="utf-8"))
    if args.wave.upper() != "ALL":
        specs = [s for s in specs if s["wave"].upper() == args.wave.upper()]

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(render_one, s, args.round, args.samples, args.tile_size, args.force) for s in specs]
        for f in concurrent.futures.as_completed(futs):
            r = f.result()
            print(f"[Render W={args.wave} R{args.round}] {r['slug']}: {r['status']}")
            results.append(r)

    results.sort(key=lambda x: x["slug"])
    failed = [r for r in results if r["status"] not in ("ok", "skipped_up_to_date")]
    print(json.dumps({"wave": args.wave, "round": args.round, "total": len(results), "failed": failed}, ensure_ascii=False, indent=2))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
