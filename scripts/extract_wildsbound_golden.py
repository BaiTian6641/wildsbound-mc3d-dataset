#!/usr/bin/env python3
"""Track C Extractor: Strictly read-only extraction of Wildsbound sealed golden assets
(.bbmodel + genuine geometry/texture/animation builder Scripts/*.py + clean Reviews/*.png + *_audit.json).

Produces up to three high-signal SFT sample families per asset:
  - track_c_golden_sculpt:    (Asset design spec & geometry contract -> Verified geometry/.bbmodel builder script)
  - track_c_golden_pbr_anim:  (Asset spec & LabPBR/FK rules -> Verified texture painter or FK animation script)
  - track_c_golden_seal_qa:   (Clean original Cycles Review PNGs + stats -> Ground-truth PASS audit)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scrubber import (
    is_copyrighted_path,
    save_normalized_image_file,
    scrub_text,
)

SYSTEM_GOLDEN_BUILDER = (
    "你是 Wildsbound（《怪物猎人：荒野》× Minecraft Dungeons × Cobblemon 风格）资深程序化 3D 技术美术与 Blockbench Python 工程师。"
    "请输出可直接用 `/usr/bin/python3`（标准库 + numpy + Pillow）运行的完整 `.bbmodel` 建模、6 通道 LabPBR 像素贴图或纯旋转 FK 动画生成脚本，"
    "严格满足高正交骨架、反水泥砖膨胀、父子实叠嵌合 >=0.20 BB、纯旋转 FK 动画与 0 孤点 / 0 棋盘格 / 0 纯黑死像素硬门禁。"
)

SYSTEM_GOLDEN_AUDITOR = (
    "你是 Wildsbound 3D 资产自动化与视觉审校专家。请结合多视角 Cycles 渲染板与模型统计数据，"
    "核验资产是否满足 MC Dungeons × Cobblemon 块面雕塑、比例剪影与 LabPBR 1.3 封版标准。"
)

EXCLUDED_SCRIPT_TOKENS = (
    "qa", "check", "verify", "audit", "compile", "render", "farm", "plates", "studio",
    "shots", "receipts", "proof", "readback", "reopen", "package", "delivery", "release",
    "seal_guard", "seam_layout", "exr", "mcp", "bench", "test_", "radiometry", "exposure",
    "same_sample", "provenance", "interchange", "reel", "gifs", "frames", "playback",
    "client", "jobs", "reproduce", "reload", "staging", "collect", "probes", "lists",
    "measures", "look", "sky", "radiance", "read_linear", "node_proof", "finish", "boards",
    "clearance", "forensic", "export",
)

GEOM_NAME_HINTS = ("sculpt", "shape", "forms", "build", "gen", "make", "create", "rig", "model", "geometry", "blocks")
PBR_ANIM_NAME_HINTS = ("paint", "pigment", "inks", "tex", "surfaces", "kinematics", "motion", "pose", "gesture", "anim", "terrain", "strokes")


def is_excluded_script(path: Path) -> bool:
    stem = path.stem.lower()
    return any(tok in stem for tok in EXCLUDED_SCRIPT_TOKENS)


def pick_golden_scripts(asset_dir: Path) -> list[tuple[str, Path]]:
    """Return up to 2 genuine authoring scripts: (role, path) where role in {'sculpt', 'pbr_anim'}."""
    scripts = [
        p for p in sorted(asset_dir.rglob("*.py"))
        if ".work" not in p.parts
        and not is_copyrighted_path(str(p))
        and not is_excluded_script(p)
    ]
    if not scripts:
        return []

    geom_cands: list[tuple[int, int, Path]] = []
    pbr_cands: list[tuple[int, int, Path]] = []

    for s in scripts:
        sz = s.stat().st_size
        if sz < 1200 or sz > 28000:
            continue
        txt = s.read_text(errors="ignore")
        # Skip pure assert/verification wrappers even if oddly named
        if txt.count("\nassert ") + txt.count("    assert ") > 15 and "elements" not in txt:
            continue
        lname = s.stem.lower()

        # Geometry / .bbmodel builder scoring
        g_score = 0
        if any(k in lname for k in GEOM_NAME_HINTS):
            g_score += 4
        if any(k in txt for k in ('"from"', "'from'", "add_cube", "add_box", "box(", "cube(")):
            g_score += 3
        if "bbmodel" in txt or '"elements"' in txt or "'elements'" in txt or "outliner" in txt:
            g_score += 2
        if "json.dump" in txt or "write_text" in txt or "write_bytes" in txt:
            g_score += 1
        if g_score >= 5:
            geom_cands.append((g_score, -abs(sz - 12000), s))

        # Texture painting / FK animation authoring scoring
        p_score = 0
        if any(k in lname for k in PBR_ANIM_NAME_HINTS):
            p_score += 4
        if any(k in txt for k in ("albedo", "roughness", "metallic", "emissive", "Image.new", "fromarray", "keyframes", "animators")):
            p_score += 3
        if p_score >= 5:
            pbr_cands.append((p_score, -abs(sz - 10000), s))

    picked: list[tuple[str, Path]] = []
    used: set[Path] = set()
    if geom_cands:
        geom_cands.sort(reverse=True)
        picked.append(("sculpt", geom_cands[0][2]))
        used.add(geom_cands[0][2])
    if pbr_cands:
        pbr_cands.sort(reverse=True)
        for _, _, sp in pbr_cands:
            if sp not in used:
                picked.append(("pbr_anim", sp))
                used.add(sp)
                break
    return picked


def pick_clean_review_pngs(asset_dir: Path, limit: int = 3) -> list[Path]:
    pngs = [
        p for p in sorted(asset_dir.rglob("*.png"))
        if "Reviews" in p.parts
        and ".work" not in p.parts
        and not is_copyrighted_path(str(p))
        and "atlas" not in p.name.lower()
        and "contact" not in p.name.lower()
    ]

    def rank(p: Path) -> tuple[int, str]:
        s = str(p)
        if "/A1/" in s:
            r = 0
        elif "/T2/" in s:
            r = 1
        elif "/W1W2/" in s:
            r = 2
        else:
            r = 3
        return (r, p.name)

    pngs.sort(key=rank)
    return pngs[:limit]


def summarize_bbmodel(bb_path: Path) -> dict | None:
    try:
        doc = json.loads(bb_path.read_text(errors="ignore"))
    except Exception:
        return None
    elems = [e for e in doc.get("elements", []) if e.get("type", "cube") == "cube"]
    if not elems:
        return None
    mins = [1e9, 1e9, 1e9]
    maxs = [-1e9, -1e9, -1e9]
    thin = 0
    ortho = 0
    for e in elems:
        fr = e.get("from", [0, 0, 0])
        to = e.get("to", [0, 0, 0])
        dims = [abs(to[i] - fr[i]) for i in range(3)]
        if min(dims) < 1.0:
            thin += 1
        rot = e.get("rotation", [0, 0, 0])
        if all(abs(float(r)) < 1e-4 for r in rot):
            ortho += 1
        for i in range(3):
            mins[i] = min(mins[i], fr[i], to[i])
            maxs[i] = max(maxs[i], fr[i], to[i])
    return {
        "name": bb_path.stem,
        "cubes": len(elems),
        "groups": len(doc.get("groups", [])),
        "animations": [a.get("name") for a in doc.get("animations", []) if isinstance(a, dict)],
        "resolution": doc.get("resolution", {}),
        "dims_bb": [round(maxs[i] - mins[i], 2) for i in range(3)],
        "min_y_bb": round(mins[1], 3),
        "thin_lt_1bb": thin,
        "thin_pct": round(100.0 * thin / len(elems), 1),
        "ortho_pct": round(100.0 * ortho / len(elems), 1),
    }


def load_spec_brief(asset_dir: Path) -> str:
    for cand in sorted(asset_dir.glob("*.md")):
        if is_copyrighted_path(str(cand)):
            continue
        txt = scrub_text(cand.read_text(errors="ignore")).strip()
        if len(txt) >= 120:
            return txt[:3000]
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--wildsbound-dir", type=Path, default=Path.home() / "Projects/Wildsbound")
    ap.add_argument("--max-edge", type=int, default=1024)
    args = ap.parse_args()

    assets_root = args.wildsbound_dir / "assets_src"
    images_dir = args.out_dir / "data/images"
    out_jsonl = args.out_dir / "data/raw_dumps/track_c_golden.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    asset_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for bb in sorted(assets_root.rglob("*.bbmodel")):
        if ".work" in bb.parts or is_copyrighted_path(str(bb)):
            continue
        rel = bb.relative_to(assets_root)
        adir = assets_root / rel.parts[0] / rel.parts[1] if len(rel.parts) >= 2 else bb.parent
        if adir not in seen_dirs:
            seen_dirs.add(adir)
            asset_dirs.append(adir)

    records: list[dict] = []
    for adir in asset_dirs:
        asset_id = str(adir.relative_to(assets_root))
        bbs = [p for p in sorted(adir.rglob("*.bbmodel")) if ".work" not in p.parts and not is_copyrighted_path(str(p))]
        summaries = [s for s in (summarize_bbmodel(b) for b in bbs[:4]) if s]
        if not summaries:
            continue

        audits = [
            p for p in sorted(adir.rglob("*audit*.json"))
            if ".work" not in p.parts and not is_copyrighted_path(str(p))
        ]
        audit_text = ""
        audit_passed = None
        for apath in reversed(audits):
            try:
                raw = apath.read_text(errors="ignore")
                d = json.loads(raw)
                audit_text = scrub_text(json.dumps(d, ensure_ascii=False, indent=2))[:2400]
                audit_passed = d.get("passed")
                if audit_passed is True:
                    break
            except Exception:
                continue

        spec_brief = load_spec_brief(adir)
        rev_pngs = pick_clean_review_pngs(adir, limit=3)
        saved_imgs = []
        for rp in rev_pngs:
            rel_img = save_normalized_image_file(rp, images_dir, max_edge=args.max_edge)
            if rel_img and rel_img not in saved_imgs:
                saved_imgs.append(rel_img)

        # Sample C1: Genuine geometry / PBR / FK builder scripts
        for role, builder in pick_golden_scripts(adir):
            code = scrub_text(builder.read_text(errors="ignore")).strip()
            if not (1000 <= len(code) <= 26000):
                continue
            role_desc = (
                "Blockbench `.bbmodel` 块面雕塑与骨骼层级构建脚本"
                if role == "sculpt"
                else "6 通道 De-AI LabPBR 像素贴图或纯旋转 FK 动画生成脚本"
            )
            prompt_lines = [
                f"请为 Wildsbound 资产 `{asset_id}` 编写{role_desc} `{builder.name}`。",
                f"目标几何规格摘要：\n```json\n{json.dumps(summaries[0], ensure_ascii=False, indent=2)}\n```",
            ]
            if spec_brief:
                prompt_lines.append(f"资产设计规格与风格要求：\n{spec_brief}")
            prompt_lines.append(
                "必须满足 Wildsbound 硬门禁：纯 cube 块面雕塑、所有浮点 <=4 位小数、UV 零重叠且正行列式、0 孤立单像素、0 2×2 棋盘格、0 纯黑死像素、纯旋转 FK 动画首尾闭合。"
            )
            imgs_c1 = saved_imgs[:1]
            if imgs_c1:
                prompt_lines.insert(1, "附图为该资产的原创多视角渲染参考板，请按此体块比例与色板实现脚本。")
                user_content: object = [{"type": "image"}, {"type": "text", "text": "\n\n".join(prompt_lines)}]
            else:
                user_content = "\n\n".join(prompt_lines)

            h = hashlib.sha256((asset_id + "|" + role + "|" + builder.name).encode()).hexdigest()[:10]
            records.append({
                "id": f"track_c1_{role}_{h}",
                "track": f"track_c_golden_{role}",
                "source_model": "wildsbound-sealed",
                "asset_id": asset_id,
                "stage": "sealed",
                "images": imgs_c1,
                "messages": [
                    {"role": "system", "content": SYSTEM_GOLDEN_BUILDER},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": f"```python\n{code}\n```"},
                ],
            })

        # Sample C2: Clean Multi-View Render + Passing Audit JSON -> Ground-Truth Seal Verification
        if saved_imgs and audit_text and audit_passed is True:
            h2 = hashlib.sha256((asset_id + "|c2|" + "|".join(saved_imgs)).encode()).hexdigest()[:10]
            user_c2 = [{"type": "image"} for _ in saved_imgs] + [{
                "type": "text",
                "text": (
                    f"请核验 Wildsbound 资产 `{asset_id}` 的多视角渲染图与几何统计：\n"
                    f"```json\n{json.dumps(summaries[0], ensure_ascii=False, indent=2)}\n```\n"
                    f"判断该资产是否通过 Wildsbound 封版门禁，并给出结构化审计结论。"
                ),
            }]
            asst_c2 = (
                f"### 视觉与工程门禁核验：`{asset_id}` — PASS\n\n"
                f"- **体块与比例**：共 `{summaries[0]['cubes']}` 块、`{summaries[0]['groups']}` 骨骼，包络 `{summaries[0]['dims_bb']}` BB，接地 `min_y_bb={summaries[0]['min_y_bb']}`，正交率 `{summaries[0]['ortho_pct']}%`，纤薄件占比 `{summaries[0]['thin_pct']}%`。\n"
                f"- **动画与拓扑**：动画 `{summaries[0]['animations']}`，纯 cube 块面雕塑，剪影轮廓清晰、无明显游离悬浮或穿模。\n"
                f"- **自动化审计结果（`passed: true`）**：\n```json\n{audit_text}\n```"
            )
            records.append({
                "id": f"track_c2_seal_{h2}",
                "track": "track_c_golden_seal_qa",
                "source_model": "wildsbound-sealed",
                "asset_id": asset_id,
                "stage": "sealed",
                "images": saved_imgs,
                "messages": [
                    {"role": "system", "content": SYSTEM_GOLDEN_AUDITOR},
                    {"role": "user", "content": user_c2},
                    {"role": "assistant", "content": asst_c2},
                ],
            })

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[Track C Golden] assets_scanned={len(asset_dirs)} samples={len(records)} -> {out_jsonl}")


if __name__ == "__main__":
    main()
