#!/usr/bin/env python3
"""Single-command deterministic runner + auditor + RLVR v4 scorer for Wave-2 `mc3d_craft.py` scripts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PILOT_DIR = ROOT / "pilot_assets"
COLAB_DIR = ROOT / "colab"

sys.path.insert(0, str(PILOT_DIR))
sys.path.insert(0, str(COLAB_DIR))
from audit_pilot_deai import audit_asset_dir  # noqa: E402
from rlvr_reward import evaluate_rollout  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--slug", type=str, required=True)
    ap.add_argument("--category", type=str, required=True)
    ap.add_argument("--mode", choices=["albedo_only", "labpbr_6ch"], required=True)
    ap.add_argument("--receipt", type=Path, default=None, help="Optional JSON path to write when all hard gates pass")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{PILOT_DIR}:{env.get('PYTHONPATH', '')}".rstrip(":")

    run_res = subprocess.run(
        ["/usr/bin/python3", str(args.script.resolve()), "--out-dir", str(args.out_dir.resolve())],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    if run_res.returncode != 0:
        out = {
            "all_passed": False,
            "stage": "exec_failed",
            "returncode": run_res.returncode,
            "stderr": run_res.stderr[-1500:],
            "stdout": run_res.stdout[-800:],
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        sys.exit(1)

    audit = audit_asset_dir(args.out_dir, args.slug, args.mode, script_path=args.script)
    code_src = args.script.read_text(encoding="utf-8")
    wrapped = f"```python\n{code_src}\n```"
    rlvr = evaluate_rollout(
        wrapped,
        args.slug,
        args.category,
        args.mode,
        verifiers_dir=COLAB_DIR / "verifiers",
        timeout_sec=45,
        python_exe="/usr/bin/python3",
    )

    zfight = int(audit.get("coplanar_zfight_pairs", 0))
    obb = float(audit.get("obb_connected_ratio", 0.0))
    reward = float(rlvr.get("reward", 0.0))
    craft_pen = float(rlvr.get("r_craft_penalty", 0.0))
    all_passed = bool(
        audit.get("passed")
        and zfight == 0
        and obb >= 0.999
        and reward >= 0.96
        and craft_pen == 0.0
    )

    summary = {
        "all_passed": all_passed,
        "slug": args.slug,
        "category": args.category,
        "mode": args.mode,
        "cubes": audit.get("cube_count"),
        "min_y": audit.get("min_y"),
        "coplanar_zfight_pairs": zfight,
        "obb_connected_ratio": obb,
        "audit_passed": bool(audit.get("passed")),
        "audit_failures": audit.get("failures", [])[:12],
        "rlvr_reward": reward,
        "rlvr_craft_penalty": craft_pen,
        "rlvr_errors": rlvr.get("errors", [])[:12],
        "script_hygiene_ok": bool((audit.get("script_hygiene") or {}).get("passed", True)),
    }
    if all_passed and args.receipt is not None:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not all_passed:
        sys.exit(2)


if __name__ == "__main__":
    main()
