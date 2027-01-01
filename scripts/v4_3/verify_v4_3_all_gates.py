#!/usr/bin/python3
"""Independent 6-Gate Offline Verifier for Wildsbound MC-3D v4.3 Release Tarball.

Extracts `wildsbound_mc3d_colab_pack_v4_3.tar.gz` into a fresh `/tmp` directory and
verifies ALL 6 release gates + v4.3 botanical holdouts + Dual-EOS & RLVR v5.3 patches.
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "wildsbound_mc3d_colab_pack_v4_3.tar.gz"
JINJA_PATH = ROOT / "data/v4_1_work/muse_glimmer_chat_template.jinja"
OUT_JSON = ROOT / "data/v4_3_final/verification_6gates_v4_3.json"

sys.path.insert(0, str(ROOT / "scripts"))
from scrubber import find_leaks  # noqa: E402

BANNED_BOILERPLATE = (
    "按当前基础贴图和简化几何直接合入",
    "本件资产已通过现行基础格式与结构完整性检查",
    "从整体画面稳定性与工程可控性来看，该方案的明暗过渡更加平和",
    "补充工程评估：结合自动化检验全绿与多视角帧率表现",
    "优先考虑画面柔和度与改动成本最小化，推荐保留该候选版本作为当前交付基线",
)


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def body_text(m: dict[str, Any]) -> str:
    c = m.get("content") or ""
    return c if isinstance(c, str) else "".join(b.get("text", "") for b in c if isinstance(b, dict))


def rlen(msgs: list[dict[str, Any]]) -> int:
    return sum(len(body_text(m)) for m in msgs)


def norm_asset(r: dict[str, Any]) -> str:
    return str(r.get("asset_key") or r.get("asset_id") or r.get("id") or "").strip().lower()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    assert PACK.is_file(), f"Missing tarball: {PACK}"
    assert JINJA_PATH.is_file(), f"Missing Jinja template: {JINJA_PATH}"

    results: dict[str, Any] = {"version": "v4.3", "tarball": str(PACK)}
    tmp_dir = Path(tempfile.mkdtemp(prefix="verify_v4_3_pack_"))
    try:
        # GATE 6A: Clean tarball prefix & extraction
        bad_members: list[str] = []
        member_count = 0
        with tarfile.open(PACK, "r:gz") as tf:
            for ti in tf.getmembers():
                member_count += 1
                name = ti.name
                if not name.startswith("wildsbound_mc3d/"):
                    bad_members.append(f"bad_prefix:{name}")
                if ".." in Path(name).parts or name.startswith("/"):
                    bad_members.append(f"traversal:{name}")
                if ".DS_Store" in name or "__pycache__" in name or name.endswith(".pyc"):
                    bad_members.append(f"junk:{name}")
            if sys.version_info >= (3, 12):
                tf.extractall(tmp_dir, filter="data")
            else:
                tf.extractall(tmp_dir)
        assert not bad_members, f"Bad tarball members: {bad_members[:10]}"

        pkg = tmp_dir / "wildsbound_mc3d"
        data_dir = pkg / "data"
        colab_dir = pkg / "colab"

        # GATE 1: Jinja template rendering & token budget <= 20480
        gate1_code = r'''
import json, math, re, sys
from pathlib import Path
from jinja2 import Environment
from jinja2.ext import Extension

class GenerationExtension(Extension):
    tags = {"generation"}
    def parse(self, parser):
        next(parser.stream).lineno
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)

data_dir, jinja_path = Path(sys.argv[1]), Path(sys.argv[2])
env = Environment(autoescape=False, extensions=[GenerationExtension])
env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
env.globals["strftime_now"] = lambda fmt: "2027-01-01"
tpl = env.from_string(jinja_path.read_text(encoding="utf-8"))

def norm_msgs(msgs):
    return [{k: ([{"type": "text", "text": v}] if k == "content" and isinstance(v, str) else v) for k, v in m.items()} for m in msgs]

def est_tok(s, n_img):
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return int(math.ceil(cjk * 1.15 + (len(s) - cjk) * 0.28)) + n_img * 320

max_tok, max_id, n_sft, n_dpo = 0, "", 0, 0
for fn in ("train_sft.jsonl", "val_sft.jsonl"):
    for r in [json.loads(l) for l in (data_dir / fn).read_text(encoding="utf-8").splitlines() if l.strip()]:
        full = tpl.render(messages=norm_msgs(r["messages"]), add_generation_prompt=False, reasoning_effort="medium")
        tk = est_tok(full, len(r.get("images") or []))
        if tk > max_tok:
            max_tok, max_id = tk, r["id"]
        assert tk <= 20480, f"Over 20480 tok: {r['id']} -> {tk}"
        n_sft += 1
for fn in ("train_dpo.jsonl", "val_dpo.jsonl"):
    for r in [json.loads(l) for l in (data_dir / fn).read_text(encoding="utf-8").splitlines() if l.strip()]:
        for key in ("chosen", "rejected"):
            full = tpl.render(messages=norm_msgs(r["prompt"] + r[key]), add_generation_prompt=False, reasoning_effort="medium")
            tk = est_tok(full, len(r.get("images") or []))
            assert tk <= 20480, f"DPO over 20480 tok: {r['id']} -> {tk}"
        n_dpo += 1
print(json.dumps({"sft_checked": n_sft, "dpo_checked": n_dpo, "max_approx_tok": max_tok, "max_tok_id": max_id}))
'''
        uv_bin = Path("/opt/homebrew/bin/uv")
        g1_cmd = (
            [str(uv_bin), "run", "--no-project", "--with", "jinja2", "python3", "-c", gate1_code, str(data_dir), str(JINJA_PATH)]
            if uv_bin.is_file()
            else [sys.executable, "-c", gate1_code, str(data_dir), str(JINJA_PATH)]
        )
        g1 = subprocess.run(g1_cmd, capture_output=True, text=True)
        assert g1.returncode == 0, f"Gate 1 failed:\n{g1.stdout}\n{g1.stderr}"
        results["gate1_jinja_and_tokens"] = json.loads(g1.stdout.strip().splitlines()[-1])

        # GATE 2: Isolation, zero leaks, zero boilerplate, DPO length parity
        tr_sft = load_jsonl(data_dir / "train_sft.jsonl")
        va_sft = load_jsonl(data_dir / "val_sft.jsonl")
        tr_dpo = load_jsonl(data_dir / "train_dpo.jsonl")
        va_dpo = load_jsonl(data_dir / "val_dpo.jsonl")
        rlvr = load_jsonl(data_dir / "rlvr_prompts_v4_3.jsonl")
        blind10 = load_jsonl(data_dir / "blind_exam_10.jsonl")
        blind_sp = load_jsonl(data_dir / "blind_spatial_exam.jsonl")

        tr_assets = {norm_asset(r) for r in tr_sft + tr_dpo}
        va_assets = {norm_asset(r) for r in va_sft + va_dpo}
        assert not (tr_assets & va_assets), f"Asset leak: {tr_assets & va_assets}"
        for hold in ("coral_pangolin", "06_moonlit_bloom_cluster", "jewel_lily", "frostburst_node"):
            assert not any(hold in a for a in tr_assets), f"Holdout {hold} leaked into train!"
            assert any(hold in a for a in va_assets), f"Holdout {hold} missing from val!"

        tr_imgs = {im for r in tr_sft + tr_dpo for im in (r.get("images") or [])}
        va_imgs = {im for r in va_sft + va_dpo for im in (r.get("images") or [])}
        assert not (tr_imgs & va_imgs), f"Shared train/val images: {tr_imgs & va_imgs}"

        def lstat(arr: list[dict[str, Any]]) -> float:
            return round(sum(rlen(r["chosen"]) > rlen(r["rejected"]) for r in arr) / max(1, len(arr)), 4)

        tr_la, va_la = lstat(tr_dpo), lstat(va_dpo)
        assert 0.45 <= tr_la <= 0.55 and 0.45 <= va_la <= 0.55, f"DPO length bias: {tr_la}, {va_la}"

        for r in tr_sft + va_sft + tr_dpo + va_dpo:
            blob = json.dumps(r, ensure_ascii=False)
            assert "<think>" not in blob and "</think>" not in blob
            assert not find_leaks(blob), f"Security leak in {r['id']}: {find_leaks(blob)}"
            for bp in BANNED_BOILERPLATE:
                assert bp not in blob, f"Boilerplate in {r['id']}"

        results["gate2_isolation_and_dpo"] = {
            "train_sft": len(tr_sft), "val_sft": len(va_sft),
            "train_dpo": len(tr_dpo), "val_dpo": len(va_dpo),
            "rlvr_prompts_v4_3": len(rlvr),
            "dpo_len_acc_train": tr_la, "dpo_len_acc_val": va_la,
            "shared_train_val_images": 0, "cross_stage_asset_leak": 0,
        }

        # GATE 3: Image integrity & exact 1:1 tarball image reference match
        disk_imgs = {f"images/{p.name}" for p in (data_dir / "images").glob("*.png")}
        ref_imgs = tr_imgs | va_imgs
        assert disk_imgs == ref_imgs, f"Image mismatch: extra={len(disk_imgs - ref_imgs)}, missing={len(ref_imgs - disk_imgs)}"
        for rel in sorted(ref_imgs):
            with Image.open(data_dir / rel) as im:
                im.verify()
        results["gate3_images"] = {"verified_pngs": len(ref_imgs), "extra": 0, "missing": 0}

        # GATE 4: Manifest SHA-256 verification
        man = json.loads((data_dir / "dataset_manifest_v4_3.json").read_text(encoding="utf-8"))
        for fn, expected in man["sha256"].items():
            actual = sha256_file(data_dir / fn)
            assert actual == expected, f"SHA mismatch on {fn}: {actual} != {expected}"
        results["gate4_manifest_sha256"] = {"verified_files": len(man["sha256"])}

        # GATE 5: Colab training scripts compile + Dual-EOS & RLVR v5.3 present
        py_files = sorted(colab_dir.rglob("*.py"))
        for pf in py_files:
            py_compile.compile(str(pf), doraise=True)
        grpo_txt = (colab_dir / "train_stage2_grpo_pro6000.py").read_text(encoding="utf-8")
        eval_txt = (colab_dir / "eval_suite_pro6000.py").read_text(encoding="utf-8")
        rlvr_txt = (colab_dir / "rlvr_reward.py").read_text(encoding="utf-8")
        assert "<|eot|>" in grpo_txt and "torch.isin" in grpo_txt, "Dual-EOS missing in GRPO!"
        assert "<|eot|>" in eval_txt and "self.eos_ids" in eval_txt, "Dual-EOS missing in Eval!"
        assert '__version__ = "5.3.0"' in rlvr_txt and "grounding_violation" in rlvr_txt, "RLVR v5.3 missing!"
        results["gate5_colab_and_v53"] = {"py_compiled": len(py_files), "dual_eos": True, "rlvr_v53": True}

        # GATE 6B: Tarball member count & size
        results["gate6_tarball"] = {
            "members": member_count,
            "size_mb": round(PACK.stat().st_size / (1024 * 1024), 2),
            "sha256": sha256_file(PACK),
        }
        results["all_6_gates_passed"] = True
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(results, ensure_ascii=False, indent=2))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
