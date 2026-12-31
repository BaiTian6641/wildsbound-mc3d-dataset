#!/usr/bin/env python3
"""Prepare compact, factually-grounded distillation shards for parallel Gemini Neon & Carbon workers.

Covers:
  - 104 unused sealed Wildsbound GPT-6.3-Astra craft scripts -> 4 shards (2 Neon, 2 Carbon)
  - 126 verified single-asset sealed Astra .bbmodel builders -> 4 shards (2 Neon, 2 Carbon)
  - 27 verified GPT-6.3-Astra unified diffs + 1 Opus 5.5 moss_rune_golem 2-turn -> 1 shard (Carbon)
  - 50 schema-verified Blockbench MCP 2-turn chains -> 1 shard (Neon)
  - 50 exact-mechanics + anti-protruding-eye hardcases -> 1 shard (Carbon)
  - 100 v3 track_c_v2 robotic boilerplate user prompts to polish -> 2 shards (1 Neon, 1 Carbon)
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path("/Users/tianrui6641/Projects/wildsbound-mc3d-dataset")
V4_WORK = ROOT / "data" / "v4_work"
SHARD_DIR = V4_WORK / "shards"
DISTILL_DIR = V4_WORK / "distilled"
IMG_DIR = ROOT / "data" / "images"
SHARD_DIR.mkdir(parents=True, exist_ok=True)
DISTILL_DIR.mkdir(parents=True, exist_ok=True)


def reg_img(p: Path) -> str:
    h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    dst = IMG_DIR / f"{h}.png"
    if not dst.exists():
        shutil.copy2(p, dst)
    return f"data/images/{h}.png"


def build_moss_golem_multiturn() -> dict:
    """Create the missing 5th Opus 5.5 Pilot v5 2-turn Critique-to-Seal chain for moss_rune_golem."""
    gdir = ROOT / "pilot_assets" / "moss_rune_golem"
    v1_board = reg_img(gdir / "renders" / "moss_rune_golem_v1_board.png")
    v5_board = reg_img(gdir / "renders" / "moss_rune_golem_v5_board.png")
    v1_crit = (gdir / "v1_neon_critique.md").read_text(encoding="utf-8").strip()
    v5_code = (gdir / "build_moss_rune_golem.py").read_text(encoding="utf-8").strip()
    v5_crit = (gdir / "v5_neon_critique.md").read_text(encoding="utf-8").strip()
    return {
        "id": "v4_pilot_multiturn_moss_rune_golem",
        "library": "mc3d_lora",
        "track": "track_f_v4_pilot_multiturn",
        "sample_kind": "multiturn_loop",
        "sub_track": "track_f_pilot_2turn_critique_to_seal",
        "source_model": "opus55-gemini-pilot-v5-9.5plus",
        "curator_score": 9.6,
        "asset_id": "pilot_mob/moss_rune_golem",
        "stage": "W1W2_T2_A1_FINAL",
        "split_guard": "train",
        "images": [v1_board, v5_board],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": (
                            "请对 MC Dungeons 风格 Boss 资产 `moss_rune_golem`（`mob` / `labpbr_6ch`）的首版 6 视角 Cycles 渲染板"
                            "做严格视觉盲审，指出剪影、石块材质、胸口符文晶核与 LabPBR 通道上的 P0/P1 缺陷。"
                        ),
                    },
                ],
            },
            {"role": "assistant", "content": v1_crit},
            {
                "role": "user",
                "content": (
                    "现在请依据上面的 P0/P1 盲审意见，用独立可运行的 `/usr/bin/python3` 脚本彻底重雕 `moss_rune_golem` 到 `9.6/10` 封版标准："
                    "改用内嵌 `slope()` 巨石切面、深凹镶嵌胸口菱形符文晶核、1px `#0b0f1a` 暗釉护城河、零 `sin/cos` 零随机手绘 6 通道 LabPBR 1.3，"
                    "并补齐纯旋转 FK `idle` 与 `ground_slam` 循环动画。"
                ),
            },
            {"role": "assistant", "content": f"```python\n{v5_code}\n```"},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": "已按你的重雕脚本重新渲染出终版 6 视角 Cycles 审校板（附图）。请核验全部 P0/P1 缺陷是否已关闭并给出终审裁决。",
                    },
                ],
            },
            {"role": "assistant", "content": v5_crit},
        ],
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def compact_code_preview(code: str, max_chars: int = 1400) -> str:
    lines = code.splitlines()
    head = "\n".join(lines[:38])
    if len(head) > max_chars:
        head = head[:max_chars]
    # Also grab any palette/stencil/anim headers further down
    interesting = [
        l.strip() for l in lines[38:]
        if re.match(r"^(def |class |PALETTE|RAMPS|PAINT|STENCIL|EQUATOR|tint\(|BONES|ANIMS)", l.strip())
    ][:18]
    if interesting:
        return head + "\n# --- key declarations ---\n" + "\n".join(interesting)
    return head


def main() -> None:
    # 1. Build missing moss_rune_golem multiturn
    mg_mt = build_moss_golem_multiturn()
    write_jsonl(V4_WORK / "dossiers_pilot_extra.jsonl", [mg_mt])

    # 2. Load 230 mined Astra gold records
    astra_raw = [json.loads(l) for l in (V4_WORK / "dossiers_astra_gold_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    scripts = [r for r in astra_raw if r["track"] == "track_c_v4_astra_gold"]
    bbs = [r for r in astra_raw if r["track"] == "track_c_v4_astra_bbmodel"]

    # Partition scripts into organic/Neon vs hardsurface/Carbon
    neon_scripts = [r for r in scripts if r["category"] in ("endemic", "gathering", "monsters")]
    carbon_scripts = [r for r in scripts if r["category"] not in ("endemic", "gathering", "monsters")]

    def mk_astra_card(r: dict) -> dict:
        return {
            "id": r["id"],
            "asset_id": r["asset_id"],
            "category": r["category"],
            "role": r["role"],
            "has_image": bool(r.get("images")),
            "facts": r["facts"],
            "spec_hint": r.get("spec_hint", "")[:400],
            "code_preview": compact_code_preview(r["code"], 1300),
        }

    # Split into balanced ~25-32 item shards
    def split_n(lst: list, n: int) -> list[list]:
        k, m = divmod(len(lst), n)
        return [lst[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n)]

    manifest = {}

    for idx, ch in enumerate(split_n(neon_scripts, 2)):
        name = f"shard_neon_scripts_{idx}"
        write_jsonl(SHARD_DIR / f"{name}.jsonl", [mk_astra_card(r) for r in ch])
        manifest[name] = {"model": "Gemini Neon (High)", "kind": "astra_script", "count": len(ch)}

    for idx, ch in enumerate(split_n(carbon_scripts, 2)):
        name = f"shard_carbon_scripts_{idx}"
        write_jsonl(SHARD_DIR / f"{name}.jsonl", [mk_astra_card(r) for r in ch])
        manifest[name] = {"model": "Gemini Carbon (High)", "kind": "astra_script", "count": len(ch)}

    neon_bb = [r for r in bbs if r["category"] in ("endemic", "gathering")]
    carbon_bb = [r for r in bbs if r["category"] not in ("endemic", "gathering")]

    for idx, ch in enumerate(split_n(neon_bb, 2)):
        name = f"shard_neon_bb_{idx}"
        write_jsonl(SHARD_DIR / f"{name}.jsonl", [mk_astra_card(r) for r in ch])
        manifest[name] = {"model": "Gemini Neon (High)", "kind": "astra_bb", "count": len(ch)}

    for idx, ch in enumerate(split_n(carbon_bb, 2)):
        name = f"shard_carbon_bb_{idx}"
        write_jsonl(SHARD_DIR / f"{name}.jsonl", [mk_astra_card(r) for r in ch])
        manifest[name] = {"model": "Gemini Carbon (High)", "kind": "astra_bb", "count": len(ch)}

    # 3. Astra unified diffs (27) + moss_rune_golem multiturn (1)
    diffs = [json.loads(l) for l in (V4_WORK / "dossiers_astra_diffs_clean.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    diff_cards = []
    for r in diffs:
        msgs = r["messages"]
        u_txt = "".join(str(m.get("content", "")) for m in msgs if m["role"] == "user")
        a_txt = "".join(str(m.get("content", "")) for m in msgs if m["role"] == "assistant")
        diff_cards.append({
            "id": r["id"],
            "asset_id": r.get("asset_id", ""),
            "sample_kind": r.get("sample_kind", ""),
            "user_preview": u_txt[:900],
            "answer_preview": a_txt[:1500],
        })
    # Add moss_rune_golem multiturn (needs 3 CoTs — one per assistant turn!)
    diff_cards.append({
        "id": mg_mt["id"],
        "asset_id": mg_mt["asset_id"],
        "sample_kind": "multiturn_3turn",
        "turn_previews": [
            str(m["content"])[:700] for m in mg_mt["messages"] if m["role"] == "assistant"
        ],
    })
    write_jsonl(SHARD_DIR / "shard_carbon_diffs_0.jsonl", diff_cards)
    manifest["shard_carbon_diffs_0"] = {"model": "Gemini Carbon (High)", "kind": "astra_diffs", "count": len(diff_cards)}

    # 4. MCP (50) and Hardcases (50)
    mh = [json.loads(l) for l in (V4_WORK / "dossiers_mcp_and_hardcases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mcp_rows = [r for r in mh if "mcp" in r.get("sample_kind", "")]
    hc_rows = [r for r in mh if "mcp" not in r.get("sample_kind", "")]

    def mk_mh_card(r: dict) -> dict:
        u_msgs = [str(m.get("content", ""))[:500] for m in r["messages"] if m["role"] == "user"]
        a_msgs = [str(m.get("content", ""))[:700] for m in r["messages"] if m["role"] == "assistant"]
        return {
            "id": r["id"],
            "asset_id": r.get("asset_id", ""),
            "sample_kind": r.get("sample_kind", ""),
            "num_assistant_turns": len(a_msgs),
            "user_turns": u_msgs,
            "assistant_turns_preview": a_msgs,
        }

    write_jsonl(SHARD_DIR / "shard_neon_mcp_0.jsonl", [mk_mh_card(r) for r in mcp_rows])
    manifest["shard_neon_mcp_0"] = {"model": "Gemini Neon (High)", "kind": "mcp_2turn", "count": len(mcp_rows)}

    write_jsonl(SHARD_DIR / "shard_carbon_hardcases_0.jsonl", [mk_mh_card(r) for r in hc_rows])
    manifest["shard_carbon_hardcases_0"] = {"model": "Gemini Carbon (High)", "kind": "hardcases", "count": len(hc_rows)}

    # 5. Polish robotic boilerplate prompts in v3_clean track_c_v2 (100 rows)
    v3_polish = []
    for fn in ("v3_clean_train_sft.jsonl", "v3_clean_val_sft.jsonl"):
        for line in (V4_WORK / fn).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("track") == "track_c_v2":
                u_msg = next((m for m in r["messages"] if m["role"] == "user"), None)
                a_msg = next((m for m in r["messages"] if m["role"] == "assistant"), None)
                u_txt = ""
                if u_msg:
                    c = u_msg["content"]
                    u_txt = c if isinstance(c, str) else "\n".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
                v3_polish.append({
                    "id": r["id"],
                    "asset_id": r.get("asset_id", ""),
                    "sub_track": r.get("sub_track", ""),
                    "old_user_prompt": u_txt[:600],
                    "assistant_preview": (a_msg.get("content", "") if a_msg else "")[:700],
                })
    v3_neon = [x for x in v3_polish if x["asset_id"].startswith(("endemic/", "gathering/", "monsters/", "mounts/"))]
    v3_carbon = [x for x in v3_polish if x not in v3_neon]
    write_jsonl(SHARD_DIR / "shard_neon_v3polish_0.jsonl", v3_neon)
    write_jsonl(SHARD_DIR / "shard_carbon_v3polish_0.jsonl", v3_carbon)
    manifest["shard_neon_v3polish_0"] = {"model": "Gemini Neon (High)", "kind": "v3_prompt_polish", "count": len(v3_neon)}
    manifest["shard_carbon_v3polish_0"] = {"model": "Gemini Carbon (High)", "kind": "v3_prompt_polish", "count": len(v3_carbon)}

    (SHARD_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("TOTAL items across 13 shards:", sum(v["count"] for v in manifest.values()))


if __name__ == "__main__":
    main()
