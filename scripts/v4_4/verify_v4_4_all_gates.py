#!/usr/bin/python3
"""Independent 6-Gate Offline Verifier for Wildsbound MC-3D v4.4 Release Tarball."""
from __future__ import annotations

import hashlib
import json
import py_compile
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
PACK = ROOT / "wildsbound_mc3d_colab_pack_v4_4.tar.gz"
JINJA_PATH = ROOT / "data/v4_1_work/muse_glimmer_chat_template.jinja"
OUT_JSON = ROOT / "data/v4_4_final/verification_6gates_v4_4.json"

sys.path.insert(0, str(ROOT / "scripts"))
from scrubber import find_leaks  # noqa: E402

PURGED_IDS = {
    "v4_2_dpo_nh_02_fox_high_vs_astra",
    "v4_2_dpo_nh_06_palico_high_van_vs_gold",
    "v4_2_dpo_rsi_04_hive_t2_rsi_vs_gold_val",
}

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

    results: dict[str, Any] = {"version": "v4.4", "tarball": str(PACK)}
    tmp_dir = Path(tempfile.mkdtemp(prefix="verify_v4_4_pack_"))
    try:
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

        # GATE 1: Jinja rendering & <= 20480 token budget
        gate1_code = r'''
import json, math, sys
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
env.globals["strftime_now"] = lambda fmt: "2027-01-02"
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

        # GATE 2: Isolation, purged inverted DPOs, zero boilerplate, DPO length parity
        tr_sft = load_jsonl(data_dir / "train_sft.jsonl")
        va_sft = load_jsonl(data_dir / "val_sft.jsonl")
        tr_dpo = load_jsonl(data_dir / "train_dpo.jsonl")
        va_dpo = load_jsonl(data_dir / "val_dpo.jsonl")
        rlvr = load_jsonl(data_dir / "rlvr_prompts_v4_4.jsonl")

        dpo_ids = {r.get("id") for r in tr_dpo + va_dpo}
        assert not (dpo_ids & PURGED_IDS), f"Purged DPO IDs still present: {dpo_ids & PURGED_IDS}"

        tr_assets = {norm_asset(r) for r in tr_sft + tr_dpo}
        va_assets = {norm_asset(r) for r in va_sft + va_dpo}
        assert not (tr_assets & va_assets), f"Asset leak: {sorted(tr_assets & va_assets)}"
        assert "monsters/abyssal_lagiacrus" in va_assets and "monsters/abyssal_lagiacrus" not in tr_assets

        tr_imgs = {im for r in tr_sft + tr_dpo for im in (r.get("images") or [])}
        va_imgs = {im for r in va_sft + va_dpo for im in (r.get("images") or [])}
        assert not (tr_imgs & va_imgs), "Shared train/val images!"

        tr_w = sum(rlen(r["chosen"]) > rlen(r["rejected"]) for r in tr_dpo)
        va_w = sum(rlen(r["chosen"]) > rlen(r["rejected"]) for r in va_dpo)
        tr_acc = round(tr_w / max(1, len(tr_dpo)), 4)
        va_acc = round(va_w / max(1, len(va_dpo)), 4)
        assert 0.45 <= tr_acc <= 0.55 and 0.45 <= va_acc <= 0.55, f"DPO length bias: {tr_acc}/{va_acc}"

        by_trk: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in tr_dpo + va_dpo:
            by_trk[r.get("track", "other")].append(r)
        for trk, arr in by_trk.items():
            if len(arr) >= 6:
                acc = sum(rlen(x["chosen"]) > rlen(x["rejected"]) for x in arr) / len(arr)
                assert 0.40 <= acc <= 0.60, f"Subtrack {trk} length bias: {acc}"

        leaks, bp_hits = 0, 0
        for r in tr_sft + va_sft + tr_dpo + va_dpo:
            blob = json.dumps(r, ensure_ascii=False)
            if find_leaks(blob):
                leaks += 1
            if any(bp in blob for bp in BANNED_BOILERPLATE):
                bp_hits += 1
        assert leaks == 0 and bp_hits == 0, f"leaks={leaks}, bp_hits={bp_hits}"
        results["gate2_dpo_and_hygiene"] = {
            "train_sft": len(tr_sft),
            "val_sft": len(va_sft),
            "train_dpo": len(tr_dpo),
            "val_dpo": len(va_dpo),
            "purged_inverted_dpos_verified": 3,
            "train_dpo_len_acc": tr_acc,
            "val_dpo_len_acc": va_acc,
            "leaks": 0,
            "boilerplate": 0,
        }

        # GATE 3: Compile all .py, bash -n, and smoke-test mc_kinematics + mc_pixel_grid + RLVR v5.4
        py_files = sorted(colab_dir.rglob("*.py"))
        for pf in py_files:
            py_compile.compile(str(pf), doraise=True)
        sh_proc = subprocess.run(["bash", "-n", str(colab_dir / "run_aws_g7e_spot.sh")], capture_output=True, text=True)
        assert sh_proc.returncode == 0, f"bash -n failed: {sh_proc.stderr}"

        sys.path.insert(0, str(colab_dir))
        sys.path.insert(0, str(colab_dir / "verifiers"))
        import mc_kinematics, mc_pixel_grid, rlvr_reward  # type: ignore

        assert hasattr(mc_kinematics, "traveling_wave") and hasattr(mc_pixel_grid, "compile_pixel_matrix")
        assert hasattr(rlvr_reward, "evaluate_kinematics_rollout") and hasattr(rlvr_reward, "evaluate_pixel_grid_rollout")
        results["gate3_code_and_rlvr_v54"] = {
            "py_compiled": len(py_files),
            "bash_syntax_ok": True,
            "mc_kinematics_version": mc_kinematics.__version__,
            "mc_pixel_grid_version": mc_pixel_grid.__version__,
            "rlvr_prompts_v4_4": len(rlvr),
            "kinematics_prompts": sum(1 for r in rlvr if r.get("verifier") == "mc_kinematics_code_gate"),
            "pixel_grid_prompts": sum(1 for r in rlvr if r.get("verifier") == "mc_pixel_grid_matrix"),
        }

        # GATE 4: Manifest SHA-256 & counts verification via train_stage1_sft_pro6000.verify_manifest
        man = json.loads((data_dir / "dataset_manifest_v4_4.json").read_text(encoding="utf-8"))
        assert man["version"] == "v4.4"
        for fn, entry in man["files"].items():
            p = data_dir / fn
            assert p.is_file(), f"Missing {fn}"
            assert sha256_file(p) == entry["sha256"], f"SHA mismatch {fn}"
            if fn.endswith(".jsonl"):
                cnt = sum(1 for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
                assert cnt == entry["count"], f"Count mismatch {fn}"
        results["gate4_manifest"] = {"verified_files": len(man["files"]), "version": man["version"]}

        # GATE 5: All referenced images decode cleanly & 0 orphans
        all_imgs = sorted(tr_imgs | va_imgs)
        disk_imgs = sorted(f"images/{p.name}" for p in (data_dir / "images").glob("*.png"))
        assert all_imgs == disk_imgs, f"Image mismatch: ref={len(all_imgs)} disk={len(disk_imgs)}"
        for rel in all_imgs:
            with Image.open(data_dir / rel) as im:
                im.load()
        results["gate5_images"] = {"verified_pngs": len(all_imgs), "orphans": 0}

        # GATE 6: Tarball metadata
        results["gate6_tarball"] = {
            "members": member_count,
            "strict_root": "wildsbound_mc3d/",
            "bytes": PACK.stat().st_size,
            "mb": round(PACK.stat().st_size / (1024 * 1024), 2),
            "sha256": sha256_file(PACK),
        }
        results["overall"] = "ALL_6_GATES_PASS"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
