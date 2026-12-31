#!/usr/bin/env python3
"""Build non-saturated Stage-2 RLVR v3 prompt pool (`data/rlvr_prompts_v3.jsonl`).

Why v3 replaces v2 for Stage-2 GRPO:
  - Pre-SFT closed-book evaluation on `data/blind_spatial_exam.jsonl` (96q) proved that
    un-tuned `Muse-Glimmer-1.5-30B-Coder393` ALREADY scores 96/96 (100.0%) on single-box
    `mc_spatial_exact` math at BOTH `effort=medium` and `effort=low`.
  - Putting 256 saturated `mc_spatial_exact` prompts (72% of v2) into Stage-2 GRPO causes
    ~72% of steps to hit zero group reward variance (`r_std == 0 -> skipped update`).
  - v3 concentrates 92% of Stage-2 RLVR compute on genuine high-variance, non-saturated
    multimodal/3D modeling bottlenecks:
      * 60 Single-asset `.bbmodel` + LabPBR/Albedo generation prompts (`rlvr_prompts.jsonl`)
      * 16 Route-B `mc3d_craft` high-craft prompts (dynamic `ppu=2.1-2.6`, hero `set_chart`,
        zero Z-fighting, 100% 15-axis SAT OBB connectivity, 8 `labpbr_6ch` + 8 `albedo_only`)
      * 14 Track G executable geometry/skinning/shader/biomechanics/optics/compliance gates
      *  8 Anti-regression `mc_spatial_exact` sentinels (1 per category, 0 overlap w/ blind exam)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from scrubber import find_leaks  # noqa: E402

ROUTE_B_PROMPTS: list[dict] = [
    # 8 LabPBR 6-channel Route-B mc3d_craft prompts
    {
        "id": "rlvr_rb_01_stormforged_glaive",
        "asset_id": "rb_stormforged_glaive",
        "category": "weapon",
        "texture_mode": "labpbr_6ch",
        "brief": "风暴锻造长柄战戟（MC Dungeons 风格）：锻铁戟刃+弯曲钩刺+黄铜喉箍+菱形发光雷纹槽（1–2px `enamel_moat` 暗壕隔离）+深棕皮缠木柄与尾锤，挥砍与待机微晃纯旋转 FK。",
    },
    {
        "id": "rlvr_rb_02_basalt_brazier_altar",
        "asset_id": "rb_basalt_brazier_altar",
        "category": "prop",
        "texture_mode": "labpbr_6ch",
        "brief": "玄武岩符文火盆祭坛（MC Dungeons 地下城建筑道具）：三阶八角错台石座+四爪铸铁镂空火盆笼+暗壕隔离的发光琥珀炭核+正面古北欧符文石碑，火核呼吸与吊环微摆纯旋转 FK。",
    },
    {
        "id": "rlvr_rb_03_clockwork_sentinel_crab",
        "asset_id": "rb_clockwork_sentinel_crab",
        "category": "mob",
        "texture_mode": "labpbr_6ch",
        "brief": "发条黄铜守卫蟹（MC Dungeons 机械精英怪）：斜切穹顶铜壳（非阶梯积木）+左重钳右盾钳不对称武装+六只实叠嵌合机械步足+背部发光蓝晶能源槽，待机钳击与步态循环。",
    },
    {
        "id": "rlvr_rb_04_ashen_paladin_pauldron",
        "asset_id": "rb_ashen_paladin_pauldron",
        "category": "armor",
        "texture_mode": "labpbr_6ch",
        "brief": "灰烬圣骑重型胸肩甲套（32 BB 人形尺度）：多叠层锻铁胸甲+不对称黄铜狮纹左肩甲+厚革腰带扣+胸口暗壕隔离余烬纹章+硬透残破战披风，留足肩肘髋关节抬举净空。",
    },
    {
        "id": "rlvr_rb_05_frostspire_obelisk",
        "asset_id": "rb_frostspire_obelisk",
        "category": "landmark",
        "texture_mode": "labpbr_6ch",
        "brief": "霜尖符文方尖碑（地下城地标）：阶梯冷灰岩台基+四面内凹锻铁夹肋+顶部悬浮（借斜撑连通）冰蓝晶簇+碑身精细 `set_chart` 古符文阵列，符文脉动微倾纯旋转循环。",
    },
    {
        "id": "rlvr_rb_06_relic_alchemist_satchel",
        "asset_id": "rb_relic_alchemist_satchel",
        "category": "prop",
        "texture_mode": "labpbr_6ch",
        "brief": "遗迹炼金师工具箱（近景英雄道具）：皮革包角木箱+黄铜合页与双卡扣+侧挂发光药水瓶架（暗壕隔离）+顶盖半开结构露出瓶塞与量杯，开合与提手晃动纯旋转 FK。",
    },
    {
        "id": "rlvr_rb_07_obsidian_cleaver_greatsword",
        "asset_id": "rb_obsidian_cleaver_greatsword",
        "category": "weapon",
        "texture_mode": "labpbr_6ch",
        "brief": "黑曜断钢巨剑：宽厚双斜刃剑身+中心贯穿式发光灵魂符文槽（1px 暗壕）+弧形交叉锻铁护手+皮缠双手握柄与镶金剑首，蓄力呼吸微摆动画。",
    },
    {
        "id": "rlvr_rb_08_deepforge_golem_hound",
        "asset_id": "rb_deepforge_golem_hound",
        "category": "mob",
        "texture_mode": "labpbr_6ch",
        "brief": "深炉石铠猎犬（四足守护兽）：厚重前胸石铠+斜切眉骨与内陷发光双目+脊椎三枚熔岩晶刺+四足强壮爪垫实叠接地，低吼呼吸与警惕巡视纯旋转 FK。",
    },
    # 8 Albedo-only Route-B mc3d_craft prompts (MC Dungeons / Cobblemon hand-painted pixel craft)
    {
        "id": "rlvr_rb_09_cinder_fawn_cobble",
        "asset_id": "rb_cinder_fawn_cobble",
        "category": "creature",
        "texture_mode": "albedo_only",
        "brief": "余烬星角幼鹿（Cobblemon 风格）：修长四足优雅比例+头顶分叉火绒幼角（硬透薄片叶簇）+杏仁形高光大眼（保护 1px 眼神光）+蓬松短尾，呼吸与抬头警觉 FK 动画。",
    },
    {
        "id": "rlvr_rb_10_tidepool_hermit_drake",
        "asset_id": "rb_tidepool_hermit_drake",
        "category": "creature",
        "texture_mode": "albedo_only",
        "brief": "潮池寄壳幼龙（Cobblemon 风格）：多面斜切螺壳背甲（带手绘螺旋纹与苔痕，禁阶梯蛋糕）+圆润探头吻部+左右对称三爪前肢与厚尾，探头张望循环动画。",
    },
    {
        "id": "rlvr_rb_11_briar_owl_knight",
        "asset_id": "rb_briar_owl_knight",
        "category": "mob",
        "texture_mode": "albedo_only",
        "brief": "荆棘枭翼巡林卫（MC Dungeons 风格）：分层羽领斗篷+大眼眉羽与弯喙+折叠双翼（硬透羽尖薄片）+单手橡木短矛，警戒转头与振翼循环。",
    },
    {
        "id": "rlvr_rb_12_amber_acorn_chest",
        "asset_id": "rb_amber_acorn_chest",
        "category": "prop",
        "texture_mode": "albedo_only",
        "brief": "琥珀橡果密林宝箱（MC Dungeons 风格）：弧面斜切橡木箱盖+黄铜藤蔓包边与锁舌+箱盖顶部两片硬透橡叶+正面清晰 `set_chart` 锁孔纹章，含 `idle` 与 `open` 两组闭合 FK 动画。",
    },
    {
        "id": "rlvr_rb_13_harbor_signal_staff",
        "asset_id": "rb_harbor_signal_staff",
        "category": "weapon",
        "texture_mode": "albedo_only",
        "brief": "潮汐驿站黄铜信号法杖：斜切镂空黄铜灯笼杖头+中心手绘暖琥珀灯芯+左侧单枚活动小铜铃+木柄防滑布缠与护箍，挥动与铜铃滞后摇摆纯旋转 FK。",
    },
    {
        "id": "rlvr_rb_14_moss_badger_forager",
        "asset_id": "rb_moss_badger_forager",
        "category": "creature",
        "texture_mode": "albedo_only",
        "brief": "苔背寻菌獾（Cobblemon 风格）：低重心厚实四足躯干+黑白对比清晰面纹与尖吻+背脊三簇硬透小菇与青苔斑块+宽挖土前爪，嗅探与抖毛循环动画。",
    },
    {
        "id": "rlvr_rb_15_windward_ranger_helm",
        "asset_id": "rb_windward_ranger_helm",
        "category": "armor",
        "texture_mode": "albedo_only",
        "brief": "迎风游侠兜帽与半甲套（32 BB 尺度）：多层布褶风帽+皮革护肩与斜跨工具袋+铜扣腰带+背部硬透短披风，冷暗暖亮手绘 7 阶色簇，保留四肢活动净空。",
    },
    {
        "id": "rlvr_rb_16_lantern_sprite_familiar",
        "asset_id": "rb_lantern_sprite_familiar",
        "category": "creature",
        "texture_mode": "albedo_only",
        "brief": "提灯萤灵使魔（Cobblemon × Dungeons 混合风）：圆润斗篷小身躯+双片硬透发光叶翼+大眼眉骨进深+提着一盏微型手绘暖光玻璃灯，浮空摇摆与探头循环（脚尖或底座落地 `min_y == 0`）。",
    },
]


def format_route_b_prompt(spec: dict) -> str:
    mode = spec["texture_mode"]
    mode_desc = (
        "`labpbr_6ch`（6 通道 LabPBR 1.3：`albedo/normal/roughness/metallic/height/emissive`，512×512，发光区须 1–2px `enamel_moat` 暗壕隔离，金属与非金属粗糙度/金属度严格分明）"
        if mode == "labpbr_6ch"
        else "`albedo_only`（单张 512×512 手绘 RGBA 像素贴图：冷暗暖亮 7 阶色相偏移、显性结构接触影、保护有意为之的 1px 眼神光/焦面细节、硬透薄片严格 `alpha ∈ {0, 255}` 且透明像素 RGB 归零无渗边）"
    )
    return (
        "请输出**唯一一个完整、零占位符、可直接用 `/usr/bin/python3` 运行的 Route-B Python 脚本**（导入 `mc3d_craft` 库，单个 ```python ... ``` 代码块包裹）。\n\n"
        f"### 任务目标\n"
        f"- 资产 ID：`{spec['asset_id']}`（品类：`{spec['category']}` · 贴图模式：`{mode}`）\n"
        f"- 设计需求：{spec['brief']}\n\n"
        "### Route-B `mc3d_craft` v2.2 工程契约\n"
        "1. 接收 `--out-dir <DIR>`，通过 `from mc3d_craft import ModelBuilder` 构建 `mb = ModelBuilder(\"<asset_id>\", tex_w=512, tex_h=512, ppu=2.3)`（按体量在 `2.1–2.6` 之间动态选择 `ppu`，充分利用 512×512 图集像素密度，禁止偷懒照抄 `1.75` 造成 80% 空白）；\n"
        f"2. 调用 `mb.build(out_dir, mode=\"{mode}\")` 输出 `{spec['asset_id']}.bbmodel` 与 `{mode_desc}`；\n"
        "3. 必须包含清晰的多层块面剪影（`26–120` cubes，`min_y == 0.0`），至少 1 处高辨识度 `mb.set_chart(...)` 焦面像素画（或 `mb.plane(...)` 硬透薄片），双侧对称件严格镜像坐标与旋转符号；\n"
        "4. 斜切件 `mb.slope()` 必须跨轴内缩 `0.06–0.10 BB` 以保证 **3D 共面 Z-fighting 为 0**，父子件实叠嵌合 `>= 0.20 BB` 以保证 **15 轴 SAT OBB 连通率 == 1.0**；\n"
        "5. 至少 1 条首尾严格闭合的纯旋转 FK 循环动画（`>= 3` 关键帧，`max |rot| >= 1.5°`，非根骨 0 位移轨）；\n"
        "6. 零防御性作弊（严禁 `try/except: pass`、严禁 `finalize_patch` 刷边、严禁 `y % k` 周期取模条纹、严禁线性平滑渐变）。"
    )


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT)
    ap.add_argument("--spatial-sentinels", type=int, default=8, help="1 per category anti-regression sentinel count")
    args = ap.parse_args()

    data_dir = args.out_dir / "data"
    raw_dir = data_dir / "raw_dumps"

    rows: list[dict] = []

    # 1. Existing 60 single-asset prompts
    for r in load_jsonl(data_dir / "rlvr_prompts.jsonl"):
        item = dict(r)
        item["verifier"] = "bbmodel_labpbr_single_asset"
        item.setdefault("route", "standalone_or_craftlib")
        rows.append(item)

    # 2. 16 NEW Route-B mc3d_craft high-craft prompts (ppu 2.1-2.6, 8 labpbr + 8 albedo)
    for spec in ROUTE_B_PROMPTS:
        rows.append(
            {
                "id": spec["id"],
                "asset_id": spec["asset_id"],
                "category": spec["category"],
                "texture_mode": spec["texture_mode"],
                "verifier": "bbmodel_labpbr_single_asset",
                "route": "route_b_mc3d_craft",
                "prompt": format_route_b_prompt(spec),
            }
        )

    # 3. 14 Track G executable code/verifier prompts
    for r in load_jsonl(raw_dir / "rlvr_track_g_part.jsonl"):
        item = dict(r)
        item["route"] = "track_g_code_gate"
        rows.append(item)

    # 4. 8 Anti-regression mc_spatial_exact sentinels (1 per task_type, strictly disjoint from blind_spatial_exam)
    blind_spatial_prompts = {r["prompt"] for r in load_jsonl(data_dir / "blind_spatial_exam.jsonl")}
    blind_exam_prompts = {r["prompt"] for r in load_jsonl(data_dir / "blind_exam_10.jsonl")}
    seen_spatial_types: set[str] = set()
    sentinels: list[dict] = []
    for r in load_jsonl(raw_dir / "rlvr_track_h_part.jsonl"):
        if r.get("verifier") != "mc_spatial_exact":
            continue
        t = r.get("task_type", "")
        if t in seen_spatial_types or r["prompt"] in blind_spatial_prompts:
            continue
        seen_spatial_types.add(t)
        item = dict(r)
        item["route"] = "spatial_sentinel"
        sentinels.append(item)
        if len(sentinels) >= args.spatial_sentinels:
            break
    rows.extend(sentinels)

    # Strict validation: unique IDs, zero leaks, zero overlap with blind exams
    seen_ids: set[str] = set()
    for r in rows:
        rid = r["id"]
        assert rid not in seen_ids, f"Duplicate RLVR v3 id: {rid}"
        seen_ids.add(rid)
        assert r["prompt"] not in blind_spatial_prompts, f"Leak into blind_spatial_exam: {rid}"
        assert r["prompt"] not in blind_exam_prompts, f"Leak into blind_exam_10: {rid}"
        leaks = find_leaks(json.dumps(r, ensure_ascii=False))
        assert not leaks, f"FATAL secret/path leak in {rid}: {leaks}"

    out_path = data_dir / "rlvr_prompts_v3.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "out_path": str(out_path),
        "total": len(rows),
        "by_verifier": dict(sorted(Counter(r["verifier"] for r in rows).items())),
        "by_route": dict(sorted(Counter(r.get("route", "unknown") for r in rows).items())),
        "by_texture_mode": dict(sorted(Counter(r.get("texture_mode", "n/a") for r in rows).items())),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
