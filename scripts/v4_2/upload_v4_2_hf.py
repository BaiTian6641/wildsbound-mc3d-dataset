#!/usr/bin/python3
"""Upload Wildsbound MC-3D v4.2 release artifacts to private HF repo TassP0lar/wildsbound-mc3d-dataset-v4.2."""
from __future__ import annotations

import os
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
REPO_ID = "TassP0lar/wildsbound-mc3d-dataset-v4.2"


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    tok = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=tok)
    who = api.whoami()
    print(f"[HF] Authenticated as: {who.get('name')}")

    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    print(f"[HF] Private dataset repo ready: {REPO_ID}")

    uploads = [
        (ROOT / "data/v4_2_final/HF_README_v4_2.md", "README.md"),
        (ROOT / "data/dataset_manifest_v4_2.json", "dataset_manifest_v4_2.json"),
        (ROOT / "data/dataset_report_v4_2.json", "dataset_report_v4_2.json"),
        (ROOT / "data/v4_2_final/verification_6gates_v4_2.json", "verification_6gates_v4_2.json"),
        (ROOT / "data/rsi_3tier_bench.jsonl", "rsi_3tier_bench.jsonl"),
        (ROOT / "data/rlvr_prompts_v4_2.jsonl", "rlvr_prompts_v4_2.jsonl"),
        (ROOT / "docs/RSI_SKILL_ABLATION_REPORT.md", "RSI_SKILL_ABLATION_REPORT.md"),
        (ROOT / "docs/V4_2_CLOUD_TRAINING_HANDOFF.md", "V4_2_CLOUD_TRAINING_HANDOFF.md"),
        (ROOT / "wildsbound_mc3d_colab_pack_v4_2.tar.gz", "wildsbound_mc3d_colab_pack_v4_2.tar.gz"),
    ]
    for src, dst in uploads:
        assert src.is_file(), f"Missing upload file: {src}"
        mb = src.stat().st_size / (1024 * 1024)
        print(f"[HF] Uploading {src.name} ({mb:.2f} MB) -> {REPO_ID}/{dst} ...")
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=dst,
            repo_id=REPO_ID,
            repo_type="dataset",
            commit_message=f"Upload v4.2 release artifact: {dst}",
        )
    print(f"[HF] ALL {len(uploads)} v4.2 artifacts uploaded successfully to {REPO_ID}!")


if __name__ == "__main__":
    main()
