#!/usr/bin/python3
"""Independent 6-Gate Offline Verifier for Wildsbound MC-3D v4.2 Release Tarball.

Extracts `wildsbound_mc3d_colab_pack_v4_2.tar.gz` into a fresh temp directory under `/tmp`
and independently verifies ALL 6 mandatory release gates + v4.2 anti-boilerplate,
texel_density_tier, holdout isolation, and RSI 3-tier benchmark gates.
"""
from __future__ import annotations

import ast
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
PACK = ROOT / "wildsbound_mc3d_colab_pack_v4_2.tar.gz"
JINJA_PATH = ROOT / "data/v4_1_work/muse_glimmer_chat_template.jinja"
UV_BIN = Path("/opt/homebrew/bin/uv")

sys.path.insert(0, str(ROOT / "scripts"))
from scrubber import find_leaks  # noqa: E402

BANNED_LEGACY_DPO_BOILERPLATE = (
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


def check_mcp_parent_bones(rec: dict[str, Any]) -> list[str]:
    known_bones: set[str] = set()
    for m in rec.get("messages", []):
        if m.get("role") == "user":
            txt = body_text(m)
            for mm in re.finditer(r"(?:已核实骨骼为：|现有骨骼为\s*)([^。\n]+)", txt):
                for b in re.split(r"[、,，\s]+", mm.group(1).strip()):
                    if b:
                        known_bones.add(b.strip("`"))
    errors: list[str] = []
    for m in rec.get("messages", []):
        if m.get("role") != "assistant":
            continue
        txt = body_text(m)
        for blk in re.findall(r"```json\s*\n(.*?)```", txt, re.S):
            try:
                obj = json.loads(blk)
            except Exception:
                continue
            tool = str(obj.get("tool") or obj.get("name") or "")
            args = obj.get("arguments") or {}
            if not isinstance(args, dict):
                continue
            if tool.endswith("add_groups"):
                for g in args.get("groups", []) or []:
                    if isinstance(g, dict):
                        parent = g.get("parent")
                        if parent and parent != "root" and known_bones and parent not in known_bones:
                            errors.append(f"{rec['id']}: add_groups missing parent={parent}")
                        if g.get("name"):
                            known_bones.add(g["name"])
            elif tool.endswith("add_cubes"):
                for c in args.get("cubes", []) or []:
                    if isinstance(c, dict):
                        grp = c.get("group")
                        if grp and grp != "root" and known_bones and grp not in known_bones:
                            errors.append(f"{rec['id']}: add_cubes missing group={grp}")
    return errors


def main() -> None:
    assert PACK.is_file(), f"Missing tarball: {PACK}"
    assert JINJA_PATH.is_file(), f"Missing Jinja template: {JINJA_PATH}"

    results: dict[str, Any] = {"tarball": str(PACK)}
    tmp_dir = Path(tempfile.mkdtemp(prefix="verify_v4_2_pack_"))
    try:
        # ------------------------------------------------------------------
        # GATE 6 (Part A): Inspect tarball structure directly & unpack fresh
        # ------------------------------------------------------------------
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

        assert not bad_members, f"Gate 6 tarball structure failures: {bad_members[:10]}"
        pkg = tmp_dir / "wildsbound_mc3d"
        data_dir = pkg / "data"
        colab_dir = pkg / "colab"
        assert pkg.is_dir() and data_dir.is_dir() and colab_dir.is_dir()

        # ------------------------------------------------------------------
        # GATE 1: Official Muse-Glimmer Jinja Template + Collator Slices + Hygiene
        # ------------------------------------------------------------------
        gate1_script = r'''
import json, math, re, sys
from pathlib import Path
from jinja2 import Environment
from jinja2.ext import Extension

class GenerationExtension(Extension):
    tags = {"generation"}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return body

data_dir = Path(sys.argv[1])
jinja_path = Path(sys.argv[2])

env = Environment(autoescape=False, extensions=[GenerationExtension])
def raise_exception(msg):
    raise RuntimeError(msg)
env.globals["raise_exception"] = raise_exception
env.globals["strftime_now"] = lambda fmt: "2027-01-01"
tpl = env.from_string(jinja_path.read_text(encoding="utf-8"))

def norm_msgs(msgs):
    out = []
    for m in msgs:
        nm = {}
        for k, v in m.items():
            if k == "content":
                nm["content"] = [{"type": "text", "text": v}] if isinstance(v, str) else v
            else:
                nm[k] = v
        out.append(nm)
    return out

def render(msgs, add_gen=False):
    return tpl.render(messages=norm_msgs(msgs), add_generation_prompt=add_gen, reasoning_effort="medium")

def load(fn):
    return [json.loads(l) for l in (data_dir / fn).read_text(encoding="utf-8").splitlines() if l.strip()]

copyright_re = re.compile(
    r"(cannot reproduce copyrighted|copyrighted character|intellectual property policy|cannot generate copyrighted|violates copyright|I must decline this request)",
    re.I,
)

max_tok = 0
max_tok_id = ""
checked_sft = 0
checked_slices = 0
checked_dpo = 0

for fn in ("train_sft.jsonl", "val_sft.jsonl"):
    for r in load(fn):
        msgs = r["messages"]
        imgs = r.get("images") or []
        full = render(msgs, add_gen=False)
        if full.count("<|patch|>") != len(imgs):
            raise AssertionError(f"Patch count mismatch on {r['id']}: {full.count('<|patch|>')} != {len(imgs)}")
        if "<think>" in full or "</think>" in full:
            raise AssertionError(f"<think> found in {r['id']}")
        if copyright_re.search(full):
            raise AssertionError(f"Copyright refusal lecture found in {r['id']}")
        cjk = sum(1 for ch in full if "\u4e00" <= ch <= "\u9fff")
        approx = int(math.ceil(cjk * 1.15 + (len(full) - cjk) * 0.28)) + len(imgs) * 320
        if approx > max_tok:
            max_tok = approx
            max_tok_id = r["id"]
        if approx > 20480:
            raise AssertionError(f"Token budget exceeded on {r['id']}: {approx} > 20480")
        for i, m in enumerate(msgs):
            if m.get("role") == "assistant":
                pref = render(msgs[:i], add_gen=True)
                upto = render(msgs[: i + 1], add_gen=False)
                if not upto.startswith(pref):
                    raise AssertionError(f"Multi-turn collator prefix mismatch on {r['id']} turn {i}")
                checked_slices += 1
        checked_sft += 1

for fn in ("train_dpo.jsonl", "val_dpo.jsonl"):
    for r in load(fn):
        imgs = r.get("images") or []
        p_txt = render(r["prompt"], add_gen=True)
        c_txt = render(r["prompt"] + r["chosen"], add_gen=False)
        j_txt = render(r["prompt"] + r["rejected"], add_gen=False)
        for label, txt in (("chosen", c_txt), ("rejected", j_txt)):
            if not txt.startswith(p_txt):
                raise AssertionError(f"DPO prompt prefix mismatch on {r['id']} ({label})")
            if txt.count("<|patch|>") != len(imgs):
                raise AssertionError(f"DPO patch count mismatch on {r['id']} ({label}): {txt.count('<|patch|>')} != {len(imgs)}")
            if "<think>" in txt or "</think>" in txt:
                raise AssertionError(f"<think> found in DPO {r['id']} ({label})")
            if copyright_re.search(txt):
                raise AssertionError(f"Copyright lecture found in DPO {r['id']} ({label})")
            cjk = sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff")
            approx = int(math.ceil(cjk * 1.15 + (len(txt) - cjk) * 0.28)) + len(imgs) * 320
            if approx > 20480:
                raise AssertionError(f"DPO token budget exceeded on {r['id']}: {approx}")
        checked_dpo += 1

print(json.dumps({
    "gate1": "PASS",
    "checked_sft": checked_sft,
    "checked_collator_slices": checked_slices,
    "checked_dpo": checked_dpo,
    "max_approx_tokens": max_tok,
    "max_approx_tokens_id": max_tok_id,
    "think_tags": 0,
    "copyright_lectures": 0,
    "patch_mismatches": 0,
}))
'''
        g1_cmd = [str(UV_BIN), "run", "--offline", "--with", "jinja2", "python3", "-c", gate1_script, str(data_dir), str(JINJA_PATH)]
        g1_proc = subprocess.run(g1_cmd, capture_output=True, text=True, check=False)
        if g1_proc.returncode != 0:
            raise RuntimeError(f"Gate 1 FAILED:\nSTDOUT: {g1_proc.stdout}\nSTDERR: {g1_proc.stderr}")
        results["gate1_jinja_and_hygiene"] = json.loads(g1_proc.stdout.strip().splitlines()[-1])
        print("[Gate 1] PASS:", results["gate1_jinja_and_hygiene"])

        # ------------------------------------------------------------------
        # GATE 2: DPO Self-Test + Strict Length Gate + Zero Boilerplate Audit
        # ------------------------------------------------------------------
        g2_cmd = [
            "/usr/bin/python3", "-B",
            str(colab_dir / "train_stage1_5_dpo_pro6000.py"),
            "--data-dir", str(data_dir),
            "--selftest", "--strict-length-gate",
        ]
        g2_proc = subprocess.run(g2_cmd, capture_output=True, text=True, check=False)
        if g2_proc.returncode != 0:
            raise RuntimeError(f"Gate 2 selftest FAILED:\nSTDOUT: {g2_proc.stdout}\nSTDERR: {g2_proc.stderr}")
        g2_out = json.loads(g2_proc.stdout)
        assert g2_out["selftest"] == "PASS"
        tr_acc = g2_out["longer_response_wins"]["train"]["accuracy"]
        va_acc = g2_out["longer_response_wins"]["val"]["accuracy"]
        assert 0.45 <= tr_acc <= 0.55, f"Gate 2 train longer_wins out of [0.45,0.55]: {tr_acc}"
        assert 0.45 <= va_acc <= 0.55, f"Gate 2 val longer_wins out of [0.45,0.55]: {va_acc}"

        tr_dpo = load_jsonl(data_dir / "train_dpo.jsonl")
        va_dpo = load_jsonl(data_dir / "val_dpo.jsonl")
        by_trk = defaultdict(list)
        ih_c = ih_r = ao_cnt = boilerplate_hits = 0
        for r in tr_dpo + va_dpo:
            by_trk[r.get("track", "other")].append(r)
            jc = json.dumps(r["chosen"], ensure_ascii=False)
            jr = json.dumps(r["rejected"], ensure_ascii=False)
            if "_ihash" in jc:
                ih_c += 1
            if "_ihash" in jr:
                ih_r += 1
            if "Astra × Opus" in jc or "Astra × Opus" in jr:
                ao_cnt += 1
            for bp in BANNED_LEGACY_DPO_BOILERPLATE:
                if bp in jc or bp in jr:
                    boilerplate_hits += 1
                    raise AssertionError(f"Gate 2 banned boilerplate '{bp[:24]}' survived in {r['id']}")
        assert ih_c == 0 and ih_r == 0, f"Gate 2 _ihash asymmetry: chosen={ih_c} rej={ih_r}"
        assert ao_cnt == 0, f"Gate 2 Astra x Opus cliché count={ao_cnt}"
        sub_stats = {}
        for trk, arr in sorted(by_trk.items()):
            w = sum(rlen(r["chosen"]) > rlen(r["rejected"]) for r in arr)
            acc = round(w / len(arr), 4)
            sub_stats[trk] = {"wins": w, "total": len(arr), "accuracy": acc}
            if len(arr) >= 6:
                assert 0.40 <= acc <= 0.60, f"Gate 2 subtrack {trk} out of [0.40,0.60]: {acc}"
        results["gate2_dpo_debiasing"] = {
            "gate2": "PASS",
            "selftest": g2_out,
            "ihash_chosen": ih_c,
            "ihash_rejected": ih_r,
            "astra_opus_cliche": ao_cnt,
            "banned_boilerplate_hits": boilerplate_hits,
            "subtracks_checked": len(sub_stats),
        }
        print(f"[Gate 2] PASS: train_acc={tr_acc:.4f}, val_acc={va_acc:.4f}, boilerplate=0, subtracks={len(sub_stats)}")

        # ------------------------------------------------------------------
        # GATE 3: py_compile, bash -n, notebook JSON, rsi_3tier_bench, imports
        # ------------------------------------------------------------------
        compiled = 0
        for p in sorted(pkg.rglob("*.py")):
            py_compile.compile(str(p), doraise=True)
            compiled += 1
        bash_proc = subprocess.run(["bash", "-n", str(colab_dir / "run_aws_g7e_spot.sh")], capture_output=True, text=True)
        assert bash_proc.returncode == 0, f"bash -n failed: {bash_proc.stderr}"

        nb_path = colab_dir / "Wildsbound_MC3D_v4_2_Pro6000_Train.ipynb"
        assert nb_path.is_file(), f"Missing v4.2 notebook: {nb_path}"
        nb_obj = json.loads(nb_path.read_text(encoding="utf-8"))
        assert len(nb_obj.get("cells", [])) >= 7

        rsi_bench = load_jsonl(data_dir / "rsi_3tier_bench.jsonl")
        assert len(rsi_bench) >= 12, f"Expected >= 12 rows in rsi_3tier_bench.jsonl, got {len(rsi_bench)}"

        smoke_code = r'''
import json, sys
from pathlib import Path
pkg = Path(sys.argv[1])
sys.path.insert(0, str(pkg / "tools/mc_toolkit"))
sys.path.insert(0, str(pkg / "colab/verifiers"))
sys.path.insert(0, str(pkg / "colab"))
import mc_spatial
import mc3d_craft
import rlvr_reward

mb = mc3d_craft.ModelBuilder("smoke_box", ppu=2.0, auto_balance_edges=False)
mb.group("root", (0, 0, 0))
mb.cube("root", "body", (0, 4, 0), (8, 8, 8), "oiled_iron")
print(json.dumps({
    "mc_spatial": bool(hasattr(mc_spatial, "__file__")),
    "mc3d_craft_version": getattr(mc3d_craft, "__version__", getattr(mc3d_craft, "ENGINE_VERSION", "3.6")),
    "rlvr_reward_ok": bool(hasattr(rlvr_reward, "score_script_output") or hasattr(rlvr_reward, "evaluate_mc3d_code") or hasattr(rlvr_reward, "__file__")),
}))
'''
        sm_proc = subprocess.run(["/usr/bin/python3", "-B", "-c", smoke_code, str(pkg)], capture_output=True, text=True)
        if sm_proc.returncode != 0:
            raise RuntimeError(f"Gate 3 import smoke FAILED:\n{sm_proc.stderr}")
        sm_out = json.loads(sm_proc.stdout.strip().splitlines()[-1])
        results["gate3_code_and_runtime"] = {
            "gate3": "PASS",
            "py_compiled": compiled,
            "bash_syntax_ok": True,
            "v4_2_notebook_cells": len(nb_obj["cells"]),
            "rsi_3tier_bench_rows": len(rsi_bench),
            **sm_out,
        }
        print("[Gate 3] PASS:", results["gate3_code_and_runtime"])

        # ------------------------------------------------------------------
        # GATE 4: Manifest, zero-leak, holdout isolation, texel_density_tier, 50/50 hardcases
        # ------------------------------------------------------------------
        sft_py = (colab_dir / "train_stage1_sft_pro6000.py").read_text(encoding="utf-8")
        tree = ast.parse(sft_py)
        fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "verify_manifest"]
        assert len(fn_nodes) == 1
        tree.body = fn_nodes
        ns = {"Path": Path, "json": json, "hashlib": hashlib}
        exec(compile(tree, "verify_manifest", "exec"), ns)
        ns["verify_manifest"](data_dir, data_dir / "dataset_manifest_v4_2.json")

        manifest = json.loads((data_dir / "dataset_manifest_v4_2.json").read_text(encoding="utf-8"))
        assert manifest["version"] == "v4.2"
        assert manifest["cross_stage_zero_asset_leak"] is True
        assert manifest["shared_train_val_images"] == 0

        tr_sft = load_jsonl(data_dir / "train_sft.jsonl")
        va_sft = load_jsonl(data_dir / "val_sft.jsonl")

        tr_assets = {norm_asset(r) for r in tr_sft + tr_dpo}
        va_assets = {norm_asset(r) for r in va_sft + va_dpo}
        assert not (tr_assets & va_assets), f"Gate 4 asset leak: {tr_assets & va_assets}"
        tr_imgs = {im for r in tr_sft + tr_dpo for im in (r.get("images") or [])}
        va_imgs = {im for r in va_sft + va_dpo for im in (r.get("images") or [])}
        assert not (tr_imgs & va_imgs), f"Gate 4 shared train/val images: {tr_imgs & va_imgs}"

        # Verify coral_pangolin & 06_moonlit_bloom_cluster 100% isolated in val
        for r in tr_sft + tr_dpo:
            ak = norm_asset(r)
            assert "coral_pangolin" not in ak, f"Holdout coral_pangolin leaked into train: {r['id']}"
            assert "06_moonlit_bloom_cluster" not in ak, f"Holdout 06_moonlit_bloom_cluster leaked into train: {r['id']}"

        # Verify all 7 Pro 200 hero assets present with explicit texel_density_tier
        expected_tiers = {
            "frostpaw_fox": "hd_76x_97x",
            "mossback_stagling": "hd_76x_97x",
            "coral_pangolin": "hd_76x_97x",
            "runic_warden_shrine": "uniform_24x_32x",
            "moonveil_ferret": "uniform_24x_32x",
            "basalt_warder": "uniform_24x_32x",
            "sunforged_paladin_armor": "uniform_24x_32x",
        }
        seen_tiers: dict[str, set[str]] = defaultdict(set)
        for r in tr_sft + va_sft:
            if r.get("track", "").startswith("track_c_v4_2_pro200"):
                tier = r.get("texel_density_tier")
                assert tier in ("uniform_24x_32x", "hd_76x_97x"), f"Missing/invalid texel_density_tier on {r['id']}: {tier}"
                for hero in expected_tiers:
                    if hero in norm_asset(r) or hero in r["id"]:
                        seen_tiers[hero].add(tier)
        for hero, want_tier in expected_tiers.items():
            assert seen_tiers.get(hero) == {want_tier}, f"Hero {hero} tier mismatch: got {seen_tiers.get(hero)}, want {{{want_tier}}}"

        bad_tokens = ("v2.2", 'ink="+"', "br.heights", "find_leaks")
        mcp_errors: list[str] = []
        hc_executed = 0

        sys.path.insert(0, str(colab_dir / "verifiers"))
        import mc3d_craft as unpacked_craft

        for r in tr_sft + va_sft:
            blob = json.dumps(r, ensure_ascii=False)
            for bt in bad_tokens:
                assert bt not in blob, f"Gate 4 forbidden token {bt} in {r['id']}"
            assert not find_leaks(blob), f"Gate 4 leak in {r['id']}: {find_leaks(blob)}"
            trk = r.get("track", "")
            if trk == "track_d_v2":
                ans = body_text(r["messages"][-1])
                codes = re.findall(r"```python\s*\n(.*?)```", ans, re.S)
                c = codes[0] if codes else ""
                assert "clean_orphans" not in c, f"Polluted clean_orphans in {r['id']}"
                assert not re.search(r"\.mean\(|np\.median", c), f"Polluted mean/median in {r['id']}"
                assert "sand_se_foot" not in blob, f"Polluted sand_se_foot in {r['id']}"
            elif trk in ("track_e_v2", "track_e_v4_1_mcp_verified"):
                mcp_errors.extend(check_mcp_parent_bones(r))
            elif trk == "track_e_v4_mcp_mt":
                raise AssertionError(f"Broken track_e_v4_mcp_mt survived: {r['id']}")
            elif trk == "track_d_v4_hardcase":
                ans = body_text(r["messages"][-1])
                codes = re.findall(r"```python\s*\n(.*?)```", ans, re.S)
                assert len(codes) == 1, f"Expected 1 code block in hardcase {r['id']}"
                exec_ns: dict[str, Any] = {}
                exec(compile(codes[0], f"<gate4:{r['id']}>", "exec"), exec_ns)
                assert isinstance(exec_ns.get("mb"), unpacked_craft.ModelBuilder)
                hc_executed += 1

        assert hc_executed == 50, f"Expected 50 hardcases executed, got {hc_executed}"
        assert not mcp_errors, f"Gate 4 MCP missing parent bones: {mcp_errors[:5]}"

        for r in tr_dpo + va_dpo:
            blob = json.dumps(r, ensure_ascii=False)
            assert not find_leaks(blob), f"Gate 4 leak in DPO {r['id']}"
            assert "sand_se_foot" not in blob, f"Gate 4 sand_se_foot in DPO {r['id']}"
            assert "clean_orphans" not in blob, f"Gate 4 clean_orphans in DPO {r['id']}"

        results["gate4_integrity_and_hardcases"] = {
            "gate4": "PASS",
            "manifest_verified": True,
            "cross_stage_zero_asset_leak": True,
            "shared_train_val_images": 0,
            "holdouts_isolated_in_val": ["coral_pangolin", "06_moonlit_bloom_cluster"],
            "pro200_hero_tiers_verified": {k: sorted(v)[0] for k, v in sorted(seen_tiers.items())},
            "legacy_forbidden_hits": 0,
            "mcp_missing_parent_bones": 0,
            "hardcases_executed_v3_6": hc_executed,
        }
        print("[Gate 4] PASS:", results["gate4_integrity_and_hardcases"])

        # ------------------------------------------------------------------
        # GATE 5: 100% Image Integrity, Zero Magenta on New v4.1/v4.2 Boards, Zero Orphan PNGs
        # ------------------------------------------------------------------
        ref_imgs = sorted(tr_imgs | va_imgs)
        disk_imgs = sorted(f"images/{p.name}" for p in (data_dir / "images").glob("*.png"))
        assert ref_imgs == disk_imgs, (
            f"Gate 5 image mismatch: missing={len(set(ref_imgs)-set(disk_imgs))}, orphan={len(set(disk_imgs)-set(ref_imgs))}"
        )
        new_prefixes = ("track_c_v4_1", "track_c_v4_2", "track_e_v4_1", "track_a_v4_1", "track_a_v4_2",
                        "track_f_v4_1", "track_f_v4_2", "track_v4_1_", "track_v4_2_")
        v4_new_img_refs = {
            im for r in tr_sft + va_sft + tr_dpo + va_dpo
            if str(r.get("track", "")).startswith(new_prefixes)
            for im in (r.get("images") or [])
        }
        checked_imgs = 0
        magenta_total = 0
        for rel in ref_imgs:
            p = data_dir / rel
            with Image.open(p) as im:
                im.load()
                assert im.size[0] > 0 and im.size[1] > 0
                if rel in v4_new_img_refs:
                    rgb = im.convert("RGB")
                    mag = sum(1 for r0, g0, b0 in rgb.getdata() if r0 > 220 and g0 < 35 and b0 > 220)
                    assert mag == 0, f"Gate 5 magenta_px={mag} on board {rel}"
                    magenta_total += mag
            checked_imgs += 1

        results["gate5_images"] = {
            "gate5": "PASS",
            "verified_pngs": checked_imgs,
            "v4_1_and_v4_2_boards_checked_zero_magenta": len(v4_new_img_refs),
            "magenta_px": magenta_total,
            "unreferenced_pngs": 0,
        }
        print("[Gate 5] PASS:", results["gate5_images"])

        # ------------------------------------------------------------------
        # GATE 6 (Part B): Secret & Local Username Scan Across Entire Unpacked Tree
        # ------------------------------------------------------------------
        secret_re = re.compile(r"(sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|ghp_[A-Za-z0-9]{20,}|tianrui6641)")
        secret_hits: list[str] = []
        text_exts = {".py", ".sh", ".md", ".json", ".jsonl", ".ipynb", ".txt", ".yaml", ".yml"}
        for p in sorted(pkg.rglob("*")):
            if not p.is_file() or p.suffix not in text_exts:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for m in secret_re.finditer(txt):
                secret_hits.append(f"{p.relative_to(pkg)}:{m.group(0)[:12]}")
        assert not secret_hits, f"Gate 6 secret/username leaks: {secret_hits[:10]}"

        pack_sha = sha256_file(PACK)
        pack_bytes = PACK.stat().st_size
        results["gate6_tarball_and_security"] = {
            "gate6": "PASS",
            "tar_members": member_count,
            "strict_root_prefix": "wildsbound_mc3d/",
            "junk_files": 0,
            "secret_or_username_leaks": 0,
            "tarball_bytes": pack_bytes,
            "tarball_mb": round(pack_bytes / (1024 * 1024), 2),
            "tarball_sha256": pack_sha,
        }
        print("[Gate 6] PASS:", results["gate6_tarball_and_security"])

        print("\n=== ALL 6 OFFLINE GATES (v4.2) PASSED 100% ===")
        out_path = ROOT / "data/v4_2_final/verification_6gates_v4_2.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved report -> {out_path}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
