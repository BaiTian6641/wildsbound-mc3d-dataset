#!/usr/bin/env python3
"""Package Track F (Pilot Calibration Assets v5 9.5+: Text->3D, v1 Neon Critique, A/B Visual Rework, v5 Seal QA)
into `data/raw_dumps/track_f_pilot.jsonl` with SHA-256 normalized PNG images."""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path

from scrubber import save_normalized_image_file, scrub_text

SYSTEM_MODELER = (
    "你是精通 MC Dungeons × Cobblemon × Wildsbound 风格的程序化 3D 技术美术与 Blockbench Python 工程师。"
    "请输出可直接用 `/usr/bin/python3`（标准库 + numpy + Pillow）运行的单文件完整 `.bbmodel` 与像素贴图生成脚本，"
    "严格遵守 90% 纯旋转方块雕塑 + 最多 10% 硬边镂空薄片、零孤立单像素、零 2×2 棋盘格、零四边暗/亮框、纯旋转 FK 闭合动画与解剖学关节枢轴规范。"
)

SYSTEM_CRITIC = (
    "你是 MC Dungeons × Cobblemon × Wildsbound 资深 3D 资产美术总监（遵循 `blockbench-sculpted-style v49.1`）。"
    "请基于 6 视角 RayFlock Cycles（Lit + Unlit Pure Pixel + 4-View）审校板进行客观、严苛的视觉审校，"
    "按 10 分制给出诚实评分、PASS/REWORK 判定，以及具体到方块名称与坐标/UV 的 P0/P1 定向返修清单。"
)

PILOT_META = [
    ("ember_kitsune", "creature", "albedo_only", "Cobblemon 风格原创四足灵狐（焰尾灵狐）：流线拱背狐身、大眼高光表情（无压眼粗眉）、双层蓬松狐尾与交叉硬透薄片火焰簇、冷暗暖亮单张手绘 Albedo（含接触影与毛色锯齿过渡）+ 呼吸摇尾/小跑纯旋转 FK 动画。"),
    ("moss_rune_golem", "mob", "labpbr_6ch", "MC Dungeons 风格精英怪（苔石符文傀儡）：倒三角驼背巨石体量、清晰腋下负空间、内凹兜帽石脸与窄符文眼、胸腔真中空 45° 发光菱形晶核与斜抱铁笼、背部叠层巨石与不对称苔岩/铁刺肩甲、硬透垂苔与 6 通道 LabPBR 1.3 + 砸地循环动画。"),
    ("warden_ranger_armor", "armor", "albedo_only", "MC Dungeons 风格 32 BB 玩家人形穿戴护甲（林地游侠套）：深悬尖顶兜帽与两段式垂尾、带羽梗缺口的硬透蓝绿羽饰与黄铜扣、四面缝线煮皮胸甲与斜挎背带、外展不对称护肩（抬臂零穿模）、双腿中线留白与分层护膝战靴、硬透破边林地披风、单张手绘 Albedo。"),
    ("soulfire_runeblade", "weapon", "labpbr_6ch", "MC Dungeons 经典重型阔剑（魂火符文阔剑）：50.8 BB 英雄比例、非共面 45° 菱形枪尖、镜像磨亮冷钢刃面与远端收薄、中轴深凹苍蓝魂火雕刻符文槽（1px 暗壕+分层发光）、双段上扬哥特角护手与 45° 菱形宝石、斜缠牛血红皮椭圆形握柄与倒梯形配重剑首、6 通道 LabPBR 1.3。"),
    ("gilded_dungeon_chest", "prop", "albedo_only", "MC Dungeons 风格交互宝箱（暗铁镀金地牢宝箱）：三层贴合拱顶木盖与包铁/镀金拱带（侧面露出温暖橡木山墙）、真中空红丝绒内腔与双层金币堆+红宝石+卷轴、四杆真镂空侧提环、外置后轴分离铰链与顶铰纹章盾形锁扣（45° 镶嵌红宝石，掀盖零穿模）、单张手绘 Albedo。"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    pilot_root = args.out_dir / "pilot_assets"
    images_dir = args.out_dir / "data/images"
    out_jsonl = args.out_dir / "data/raw_dumps/track_f_pilot.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for aid, cat, tmode, desc in PILOT_META:
        pdir = pilot_root / aid
        v1_script = pdir / f"build_{aid}_v1.py"
        v_final_script = pdir / f"build_{aid}.py"
        v1_board = pdir / "renders" / f"{aid}_v1_board.png"
        # Pick highest sealed review board (v5 9.5+ > v4 > v3 > v2)
        v_final_board = next(
            (pdir / "renders" / f"{aid}_{ver}_board.png" for ver in ("v5", "v4", "v3", "v2") if (pdir / "renders" / f"{aid}_{ver}_board.png").is_file()),
            pdir / "renders" / f"{aid}_v2_board.png",
        )
        v1_crit = pdir / "v1_neon_critique.md"
        v_final_crit = next(
            (pdir / f"{ver}_neon_critique.md" for ver in ("v5", "v4", "v3", "v2") if (pdir / f"{ver}_neon_critique.md").is_file()),
            pdir / "v2_neon_critique.md",
        )

        if not (v_final_script.is_file() and v_final_board.is_file()):
            continue

        asset_key = f"pilot_{cat}/{aid}"
        v_final_code = scrub_text(v_final_script.read_text(encoding="utf-8")).strip()

        # F1: Pure Text-Only -> Complete Standalone v5 9.5+ Sculpted & Hand-Painted Python Builder (ZERO reference image cheat!)
        tex_rule = (
            "单张 512×512 RGBA 纯手绘像素 `Textures/albedo.png`（Wildsbound 去 AI 7 阶色相偏移色板 + 关键英雄面逐像素手绘色号矩阵 `PAINT` + 次级面安静纯线性模型空间宏观光影 + 严禁 `sin/cos` 程序化波纹与 `random` 散点 + 硬透薄片严格二值 alpha {0,255}）"
            if tmode == "albedo_only"
            else "6 通道 512×512 LabPBR 1.3（`albedo/normal/roughness/metallic/height/emissive`，关键面逐像素手绘色号矩阵 + 次级面纯线性模型空间光影、严禁 `sin/cos` 波纹与 `random` 散点、7 阶暗色保真 `oiled_iron`/`tarnished_gold`、`height∈[118,136]`、逐岛单位法线 `normal_min_z>=245`、全 6 通道含外扩槽 0 棋盘 0 孤点、1px 非金属黑釉凹槽隔离自发光）"
        )
        f1_user = (
            f"请从零编写一个单文件、无外部依赖（仅标准库 + `numpy` + `Pillow`）、可直接运行的 Python 生成脚本，按 Wildsbound 9.5+ 英雄级标准构建原创资产 `{aid}`。\n\n"
            f"- **品类 / 贴图模式**：`{cat}` · `{tmode}`\n"
            f"- **美术与结构要求**：{desc}\n"
            f"- **输出契约**：接收 `--out-dir <DIR>`，输出 `<DIR>/{aid}.bbmodel` 与 {tex_rule}；满足 RFC-0016 `1.0–2.2 px/BB` 方形纹素连贯带、复合斜面 `slope()` 雕塑方块（最多 10% 硬透薄片）、接地 `min_y == 0.0`、零共面穿模、零孤立单像素、零 2×2 棋盘格、零四边暗/亮框与纯旋转闭合 FK 动画。"
        )
        records.append({
            "id": f"track_f_text23d_{aid}",
            "track": "track_f_pilot_text_to_3d",
            "source_model": "opus55-gemini-pilot-v5-9.5plus",
            "asset_id": asset_key,
            "stage": "w1w2",
            "images": [],
            "messages": [
                {"role": "system", "content": SYSTEM_MODELER},
                {"role": "user", "content": f1_user},
                {"role": "assistant", "content": f"```python\n{v_final_code}\n```"},
            ],
        })

        img_v1 = save_normalized_image_file(v1_board, images_dir, max_edge=1024) if v1_board.is_file() else None
        img_v2 = save_normalized_image_file(v_final_board, images_dir, max_edge=1024)

        # F2: v1 6-View Cycles Board -> Ruthless Independent Neon Art Director Critique (REWORK)
        if img_v1 and v1_crit.is_file():
            crit1 = scrub_text(v1_crit.read_text(encoding="utf-8")).strip()
            records.append({
                "id": f"track_f_v1_critique_{aid}",
                "track": "track_f_pilot_neon_critique",
                "source_model": "gemini-neon-qa",
                "asset_id": asset_key,
                "stage": "review",
                "images": [img_v1],
                "messages": [
                    {"role": "system", "content": SYSTEM_CRITIC},
                    {"role": "user", "content": [
                        {"type": "image"},
                        {"type": "text", "text": f"请对原创 MC Dungeons × Cobblemon 资产 `{aid}`（`{cat}` / `{tmode}`）的 v1 六视角 RayFlock Cycles（Lit + Unlit Pure Pixel + 4-View）审校板进行严苛的一票否决视觉审校，给出 10 分制评分、PASS/REWORK 判定以及精确到方块名与坐标/贴图的 P0/P1 返修清单。"},
                    ]},
                    {"role": "assistant", "content": crit1},
                ],
            })

            # F3: True A/B Visual Rework (v1 Board + Neon Critique + De-AI Charter -> Clean Reworked v5 9.5+ Script)
            if v1_script.is_file():
                v1_code = scrub_text(v1_script.read_text(encoding="utf-8")).strip()
                diff_lines = list(difflib.unified_diff(
                    v1_code.splitlines(), v_final_code.splitlines(),
                    fromfile=f"build_{aid}_v1.py", tofile=f"build_{aid}.py", lineterm="", n=2
                ))
                records.append({
                    "id": f"track_f_ab_rework_{aid}",
                    "track": "track_f_pilot_ab_rework",
                    "source_model": "opus55-gemini-pilot-v5-9.5plus",
                    "asset_id": asset_key,
                    "stage": "rework",
                    "images": [img_v1],
                    "messages": [
                        {"role": "system", "content": SYSTEM_MODELER},
                        {"role": "user", "content": [
                            {"type": "image"},
                            {"type": "text", "text": (
                                f"以下是资产 `{aid}` 的 v1 六视角审校图以及独立美术总监的 P0/P1 返修批注：\n\n{crit1}\n\n"
                                f"请针对每一条 P0/P1 问题实施 v5 9.5+ 英雄级结构与纯手绘贴图重构（沉入式复合斜面 `slope()` 雕塑、512×512 方形纹素、7 阶色相偏移色板、关键面逐像素手绘色号矩阵 `PAINT` + 次级面纯线性模型空间光影，彻底消除 `sin/cos` 波纹与 `random` 散点），输出可直接运行的完整单文件脚本。"
                            )},
                        ]},
                        {"role": "assistant", "content": f"已完成全部 P0/P1 英雄级雕塑与纯手绘去 AI 材质重构（关键改动摘要 `+{sum(1 for l in diff_lines if l.startswith('+'))}/-{sum(1 for l in diff_lines if l.startswith('-'))}` 行），完整可运行脚本如下：\n\n```python\n{v_final_code}\n```"},
                    ],
                })

        # F4: Final v5 9.5+ Reworked Board (A/B Comparison: v1 + v5 Final -> Independent Art Director Final Verification)
        if img_v1 and img_v2 and v_final_crit.is_file():
            crit2 = scrub_text(v_final_crit.read_text(encoding="utf-8")).strip()
            records.append({
                "id": f"track_f_final_ab_verify_{aid}",
                "track": "track_f_pilot_ab_verify",
                "source_model": "gemini-neon-qa",
                "asset_id": asset_key,
                "stage": "sealed",
                "images": [img_v1, img_v2],
                "messages": [
                    {"role": "system", "content": SYSTEM_CRITIC},
                    {"role": "user", "content": [
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "text", "text": f"图 1 为资产 `{aid}` 返修前（v1），图 2 为按 Wildsbound 9.5+ 雕塑与去 AI 纯手绘贴图宪章重构后的 v5 终版同机位六视角 RayFlock Cycles 审校板。请逐项复核结构雕塑、动画间隙与纯手绘像素工艺改进幅度，并给出最终评分与判定。"},
                    ]},
                    {"role": "assistant", "content": crit2},
                ],
            })

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[Track F Pilot] wrote {len(records)} high-purity samples -> {out_jsonl}")


if __name__ == "__main__":
    main()
