#!/usr/bin/env python3
"""Build the v4.1 RLVR bank from the read-only v4 briefs.

Run with --verify to check the saved bank and execute the examples and all
routing probes. Run from a trusted checkout, since this executes Python.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
COLAB = ROOT / "colab"
VERIFIERS = COLAB / "verifiers"
sys.path[:0] = [str(ROOT / "scripts"), str(COLAB)]
from scrubber import find_leaks  # noqa: E402

A = "route_a_astra_opus_standalone"
# This is the trainer's dispatch key. The installed library is v3.6.
B = "route_b_mc3d_craft_v35"
TRACK_G = "track_g_code_gate"
SPATIAL = "spatial_sentinel"
ASSET = "bbmodel_labpbr_single_asset"
ALBEDO = "albedo_only"
PBR = "labpbr_6ch"
FENCE = re.compile(r"^```python\n(.*?)^```$", re.M | re.S)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# Replace the design as well as the identifier. The lantern is exam 06,
# and honey_hive and sandstar are also in the SFT and DPO validation splits.
NEW_DESIGNS = {
    "camp_scoutfly_lantern": (
        "camp_signal_winch",
        "营地升旗绞盘，双橡木轴座之间架空黄铜滚筒，暗铁棘轮与偏心摇柄联动，"
        "布质三角信号旗系在绳端。循环演示摇柄收绳和棘爪回落。",
    ),
    "gather_honey_hive": (
        "gather_reed_seedpods",
        "河岸芦荚采集点，浅水石台托住三根弯曲的苇秆。剖开的木质种荚露出两排青白种子，"
        "外侧卷叶随风错相摆动。",
    ),
    "endemic_sandstar": (
        "endemic_river_skimmer",
        "溪涧滑水蜥，扁宽的青灰躯干伏在石面，半展开的橙色颈扇与细长划水尾形成反差，"
        "警觉时颈扇打开，尾尖随后摆动。",
    ),
}

# These three scene IDs also occurred verbatim in validation. Keep the
# original verifier and invariants, and exercise them on independent scenes.
NEW_SCENES = {
    "rlvr_g_03_manifold_canopy_weights": (
        "scene/caravan_awning",
        "编写 Blender Python 脚本为可收拢的商队篷布生成双层封闭四边网格。"
        "按铰接横杆分配每点最多 4 个归一化权重，正反面对应点同权。"
        "在半收拢姿态验证 UV、三角化绕序、单连通分量与每边恰有两个邻面。",
    ),
    "rlvr_g_06_blender53_gltf_scene_guard": (
        "scene/windmill_gearbox",
        "编写 Blender 5.3 Python 脚本导入风车齿轮箱 glTF，将轮轴从四元数切换为 XYZ 欧拉角，"
        "复验世界矩阵误差 <1e-5。为总装与剖视场景开启 use_fake_user，保存重开后"
        "检查木纹像素贴图用 Closest、润滑油流场用 Linear 或 Cubic，体积链中禁用 ShaderNodeMixRGB。",
    ),
    "rlvr_g_11_provenance_sha256_gate": (
        "scene/mountain_observatory",
        "编写山顶观星台夜景发布审计脚本。对照工程文件逐张核验远景、穹顶与无雾图侧车的 "
        "blend_sha256，用射线检查望远镜视线并验证目标的 NDC 绝对值 <0.97。"
        "核验天顶 B>G>R、地平线饱和度 <=0.12、无死白裁切及有雾与无雾图 MAD >0.05。",
    ),
}

MODES = {
    ALBEDO: (
        "仅输出单张 `Textures/albedo.png`（512×512，RGBA，sRGB）。手绘冷暗暖亮的色阶和关节接触影，"
        "用局部色簇表现微光，邻面反光要克制。透明区 RGB 统一，岛外留干净的边距。"
    ),
    PBR: (
        "在 `Textures/` 输出 512×512 的 LabPBR 1.3 六图。仅 `albedo.png` 和 `emissive.png` 写 sRGB。"
        "`normal.png` 用 OpenGL +Y 单位法线，Z >= 245，长度误差 <= 0.015。`height.png` 中性 128，"
        "范围 [118, 136]。`roughness.png` 标准差 >= 6，`metallic.png` 中 40–145 占比 <= 12%。\n"
        "按实际材质选用 R/M。精钢 forged_steel（STEEL_HERO）48–86/204–242，古金 tarnished_gold"
        "（GOLD_ANTIQUE）70–108/186–234，油铁 oiled_iron 95–145/166–212，眼睛 glossy_eye 28–46/0。"
        "发光芯 M=0，与金属之间留 1px 暗釉沟 enamel_moat（M=0，E=0）。用 `(mat, tone, height_or_None)` "
        "分离色阶与起伏，反光用 None。验证编译、回读和 a1 审计。"
    ),
}

CRAFT = """先定黑色剪影、支撑点和留空，再用有方向的色簇表现结构。大面保留 `60%–85%` 安静的手绘中间色，最强对比留给焦点。避免孤立噪点、棋盘格、重复斜杠、周期条纹、线性渐变和四边描框。禁止为通过检测而加噪或自动刷边。
- 成品 22–130 个旋转方块，薄件保留真实截面。零厚度裁切片至多占 15%，alpha 只取 0 或 255。禁用网格、体素阶梯和随意微旋转。
- `slope()` 是加法。先内收核心，再用外露斜面桥接转折，跨轴内缩 0.06–0.10 BB。禁止埋没斜面或共面重叠。关节实叠 >= 0.20 BB，世界空间零容差 SAT OBB 全连通，旋转后 `min_y == 0.0`。
- 密度 `1.50–2.20 px/BB`，默认 `ppu=2.0`，`aspect <= 1.25`。逐面整数 UV，正行列式，零重叠，边距 >= 2px，禁用纯黑，平面着色与最近邻采样。
- 父子骨骼按真实支点做纯旋转 FK，至少一条 24fps 循环，同一骨骼同轴摆幅 >= 1.5°，至少三帧，首尾时间分别为 0 与片长，姿态闭合。"""

INSTRUCTIONS = {
    A: (
        "Route A 独立实现，限标准库、NumPy 和 Pillow。按 ZYX 欧拉旋转定位方块，"
        "用外露局部 ±Y 面中心求斜块中心，按端点和延长量求轴向块。自行实现逐面 UV 打包、"
        "模型空间明暗、接触影、原生分辨率手绘字符图和动画导出。"
    ),
    B: (
        "Route B 使用 `mc3d_craft` v3.6、标准库、NumPy 和 Pillow。自定义安静材质用 `style=\"quiet\"`，"
        "保持 `auto_balance_edges=False`。每个面只选一种底绘方式，`mb.brush` 配 `base=\"quiet\"`、"
        "`mb.set_stencil` 或 `mb.set_chart`。可在底绘上另加眼部图层。"
    ),
}

FORM = {
    "creature": "先收小颅核，围绕冠顶、太阳穴、颧颊和下颌塑形。像素眼直接画在头面上，两眼各留左上角 2×1 角膜高光，保护瞳孔与高光，严禁凸眼盒。",
    "mob": "先内收颅核，再露出斜切眉骨。眼窝内凹 >= 0.5 BB，瞳孔绘于后壁，正面 Front 与 3/4 Hero 都无遮挡。眼数以简报为准，无眼造型保留空腔。",
    "armor": "按 32 BB 人形安排肩肘活动净空，护肩绕左右关节独立转动。盔壳由内向外搭建，视缝内凹 >= 0.5 BB，Front 与 3/4 Hero 均须清楚。",
    "weapon": "刃口薄于 1 BB，握柄四面共用连续的非周期缠带。晶槽凹入 >= 0.5 BB。仅在有刃处开锋，盾、杖与钝器按简报保留自身结构。",
    "prop": "容器分造底板和围壁，保留 >= 2.5 BB 的真空腔。沿木材走向手绘偏心木结，石材用错开的短接缝，活动件绕铰点转动。",
    "landmark": "分开搭建承重墩和跨梁，保留真实的孔洞与内壁。手绘错缝砌石，木件的纹理沿受力方向延伸。通行拱门为 32 BB 人形留足净空。",
    "gathering": "分开搭建基座和可采部分，开口处用独立侧壁围出真空腔。沿木纤维或岩层手绘断续色簇，把最亮的几笔留在采集点。",
}
FORM["endemic"] = FORM["creature"]

# Independent, executable technique studies. The grip's four panel windows
# follow the +Z, +X, -Z, -X face winding of the same 2 BB square cross section.
STUDIES = {
    "creature": '''mb.group("head", (0, 5, 1), parent="root")
mb.group("tail", (0, 3, -5), parent="root")
mb.cube("root", "body", (0, 3, -1.8), (6, 6, 7.5), "fur_warm")
mb.sculpt_cranium("head", "skull", (0, 6.6, 3), (10, 8, 8), "fur_warm")
mb.cube("head", "ear_L", (3, 10.6, 3), (2.4, 3, 0.85), "fur_warm", rot=(0, 0, -24))
mb.mirror_x("ear_L", "ear_R")
ink = {"*": ("glossy_eye", 6, None), "p": ("glossy_eye", 0, None),
       "i": ("glossy_eye", 4, None)}
mb.paint_eye_pair("skull_core", "south",
                  ["**pp", "pppp", "ppii", ".ii."],
                  ["**pp", "pppp", "iipp", ".ii."],
                  [(3, 4), (8, 4)], ink, protect_eyes=True)

def tuft(br: CraftBrush):
    br.stamp(5, 2, ["....ll", "..llll", "lll..."], ink={"l": (5, None)})

mb.brush("body", "east", tuft, base="quiet")
mb.seg("tail", "tail_tip", (0, 3, -5), (0, 5, -10), 2, 2, "fur_warm", ext=0.25)
mb.add_anim("idle", 2, {"tail": [(0, (0, 0, 0)), (1, (0, 12, 0)), (2, (0, 0, 0))]})''',
    "mob": '''mb.group("head", (0, 6, 0), parent="root")
mb.cube("root", "mantle", (0, 3.5, 0), (8, 7, 6), "weathered_slate_tile")
mb.sculpt_helm_shell("head", "helm", (0, 10, 0), (10, 9, 8), "volcanic_obsidian")
mb.recessed_eye_cavity("head", "visor", (0, 10, 4.34), 9.2, 4.5, depth=0.55,
                       wall_mat="oiled_iron", brow_mat="forged_steel", host="helm_core")

def fissure(br: CraftBrush):
    br.stamp(5, 5, ["dd....", ".ddd..", "...dd.", "....dd"], ink={"d": (1, None)})

mb.brush("mantle", "south", fissure, base="quiet")
mb.add_anim("idle", 2, {"head": [(0, (0, 0, 0)), (1, (0, 10, 0)), (2, (0, 0, 0))]})''',
    "armor": '''mb.group("chest", (0, 3, 0), parent="root")
mb.group("helm", (0, 8, 0), parent="chest")
mb.cube("chest", "plate", (0, 4.5, 0), (10, 9, 6), "oiled_iron")
mb.sculpt_helm_shell("helm", "shell", (0, 12, 0), (10, 9, 8))
mb.recessed_eye_cavity("helm", "visor", (0, 12, 4.34), 9.2, 4.5, depth=0.55,
                       wall_mat="oiled_iron", brow_mat="forged_steel", host="shell_core")

def inlay(br: CraftBrush):
    br.stamp(6, 4, ["gg....gg", ".gg..gg.", "..gggg..", "...gg..."],
             ink={"g": ("tarnished_gold", 4, None)})

mb.brush("plate", "south", inlay, base="quiet")
mb.group("arm_L", (4.6, 7, 0), parent="chest")
mb.group("arm_R", (-4.6, 7, 0), parent="chest")
mb.cube("arm_L", "pauldron_L", (6.2, 7, 0), (4, 3, 6.5), "forged_steel", rot=(0, 0, -15))
mb.mirror_x("pauldron_L", "pauldron_R", dst_group="arm_R")
mb.cube("arm_L", "upper_guard_L", (6.5, 5.2, 0), (2.8, 2.2, 5.2), "oiled_iron")
mb.mirror_x("upper_guard_L", "upper_guard_R", dst_group="arm_R")
mb.add_anim("idle", 2, {"arm_L": [(0, (0, 0, 0)), (1, (0, 0, 8)), (2, (0, 0, 0))],
                        "arm_R": [(0, (0, 0, 0)), (1, (0, 0, -8)), (2, (0, 0, 0))]})''',
    "weapon": '''mb.group("hilt", (0, 4, 0), parent="root")
mb.cube("hilt", "grip", (0, 4, 0), (2, 8, 2), "leather_wrap")
mb.cube("hilt", "guard", (0, 9.5, 0), (9, 4, 2.4), "oiled_iron")
mb.cube("hilt", "spine", (0.5, 16.25, 0), (3, 11, 1.4), "oiled_iron")
mb.cube("hilt", "blade", (-1.4, 17, 0), (1.5, 12, 0.8), "forged_steel", role="blade_edge")
mb.recessed_rune_socket("hilt", "seal", (0, 9.5, 2.15), 5.16, 5.16, depth=0.55,
                        wall_mat="tarnished_gold")

sigil = ["gggggggggg", "gggggggggg", "gggmmmmggg", "gggm44mggg", "ggm2662mgg",
         "ggm2662mgg", "gggm44mggg", "gggmmmmggg", "gggggggggg", "gggggggggg"]
mb.set_chart("seal_backplate", "south", sigil,
             {"g": ("tarnished_gold", 3, None), "m": ("enamel_moat", 0, 120),
              "2": ("soul_crystal", 2, None), "4": ("soul_crystal", 4, None),
              "6": ("soul_crystal", 6, None)},
             protect_mask=[[mark != "g" for mark in row] for row in sigil])

def wrap(br: CraftBrush):
    br.stamp(0, 4, ["....dddddd......", "..ddd....dddd...", "ddd.........dddd"],
             ink={"d": (1, None)})
    br.stamp(12, 9, ["..lllll.", "lll...ll"], ink={"l": (5, None)}, wrap=True)

for i, face in enumerate(("south", "east", "north", "west")):
    mb.brush("grip", face, wrap, panel_window=(4 * i, 0, 16, 16), base="quiet")
mb.add_anim("idle", 2, {"hilt": [(0, (0, 0, 0)), (1, (0, 8, 0)), (2, (0, 0, 0))]})''',
    "prop": '''mb.register_material("heartwood", "462b1c 5d3924 754a2e 8b5b38 a16e43 b58150 c59460", style="quiet")
mb.cube("root", "floor", (0, 0.75, 0), (9, 1.5, 7), "heartwood")
mb.cube("root", "side_L", (3.8, 3.5, 0), (1.2, 5, 6.6), "heartwood")
mb.mirror_x("side_L", "side_R")
mb.cube("root", "back", (0, 3.45, -2.8), (7.6, 5, 1.2), "heartwood")
mb.cube("root", "front", (0, 3.45, 2.8), (7.6, 5, 1.2), "heartwood")
mb.cube("root", "hinge", (0, 5.8, -3.2), (5, 0.85, 1.3), "oiled_iron")
mb.group("lid", (0, 5.7, -3.2), parent="root")
mb.cube("lid", "cover", (0, 6.3, 0), (9.4, 1.3, 7.4), "oiled_iron", rot=(-20, 0, 0),
        origin=(0, 5.7, -3.2))

def knot(br: CraftBrush):
    br.stamp(2, 3, ["....dddd....", "..ddd..ddd..", "ddd..ll..ddd", "...llll....."],
             ink={"d": (1, None), "l": (5, None)})

mb.brush("front", "south", knot, base="quiet")
mb.add_anim("open", 2, {"lid": [(0, (0, 0, 0)), (1, (-40, 0, 0)), (2, (0, 0, 0))]})''',
    "landmark": '''mb.cube("root", "plinth", (0, 1, 0), (14, 2, 8), "weathered_slate_tile")
mb.cube("root", "pier_L", (5, 7, 0), (3, 11, 6), "weathered_slate_tile")
mb.mirror_x("pier_L", "pier_R")
mb.cube("root", "lintel", (0, 13.5, 0), (13.5, 3, 7), "moss_stone")
mb.group("bell", (0, 12, 0), parent="root")
mb.cube("bell", "chime", (0, 10.5, 0), (2, 4, 2), "tarnished_gold")
mb.cube("bell", "clapper", (0, 8, 0), (0.85, 2, 0.85), "oiled_iron")

def chip(br: CraftBrush):
    br.stamp(6, 1, ["..ll.....", "..lldd...", "....ddd..", "......ddd"],
             ink={"l": (5, None), "d": (1, None)})

mb.brush("lintel", "south", chip, base="quiet")
mb.add_anim("idle", 2, {"bell": [(0, (0, 0, 0)), (1, (8, 0, 0)), (2, (0, 0, 0))]})''',
}
STUDIES["endemic"] = STUDIES["creature"]
STUDIES["gathering"] = STUDIES["prop"]


def example(asset_id: str, category: str, mode: str) -> str:
    checks = ""
    if category in ("creature", "endemic", "mob", "armor"):
        checks = """
assert audit["eye_visibility"]
for eyes in audit["eye_visibility"].values():
    assert eyes["front"] == eyes["hero"] == eyes["total"]"""
    return f'''from argparse import ArgumentParser
from mc3d_craft import CraftBrush, ModelBuilder

parser = ArgumentParser()
parser.add_argument("--out-dir", default=".")
out_dir = parser.parse_args().out_dir
mb = ModelBuilder("{asset_id}", tex_w=512, tex_h=512, ppu=2.0, auto_balance_edges=False)
mb.group("root", (0, 0, 0))
{STUDIES[category]}

audit = mb.audit_geometry_visibility()
assert audit["strict_obb_connected_ratio"] == 1 and audit["buried_slope_count"] == 0{checks}
result = mb.build(out_dir, mode="{mode}")
assert result["changed_focal_mask_count"] == 0'''


def design_brief(rec: dict[str, Any]) -> str:
    """Extract only the authored design, before the old shared contract."""
    text = rec["prompt"]
    match = re.search(r"^(?:### 资产简报\n|(?:- )?设计需求：)([^\n]+)", text, re.M)
    if not match:
        raise ValueError(f"Missing asset brief for {rec['id']}")
    brief = match[1].replace(f"（资产 ID：`{rec['asset_id']}`）", "")
    brief = brief.replace("1px 眼神光", "左上角 2×1 眼神光")
    brief = brief.replace("半透明", "硬透薄片表现的通透感").replace("半透鞘翅", "硬透鞘翅")
    brief = brief.replace("半透发光", "硬透发光").replace("硬透半透感", "硬透")
    if rec["route"] == A:
        brief = brief.replace("`set_chart`", "字符图").replace("`leather_wrap`", "皮革缠带")
    return brief


def upgrade_record(rec: dict[str, Any]) -> dict[str, Any]:
    out = dict(rec)
    if rec["route"] == SPATIAL:
        qid = rec["question_id"]
        out["asset_id"] = f"spatial_math/{qid}"
        question = rec["prompt"].removesuffix(" 只回一行 JSON，字段 id 与 answer。")
        out["prompt"] = (
            f"题号（question_id）`{qid}`\n{question}\n"
            f'只回一行 JSON，按 `{{"id": "{qid}", "answer": ...}}` 填写，省略号处填入题目要求的值。'
        )
        return out
    if rec["route"] == TRACK_G:
        if rec["id"] in NEW_SCENES:
            out["asset_id"], out["prompt"] = NEW_SCENES[rec["id"]]
        return out

    if rec["route"] == "route_b_mc3d_craft_v3":
        out["route"] = B
    route, category, mode = out["route"], out["category"], out["texture_mode"]
    aid = rec["asset_id"]
    if aid in NEW_DESIGNS:
        aid, brief = NEW_DESIGNS[aid]
        out.update(id=f"rlvr_{aid}", asset_id=aid)
    else:
        brief = design_brief(rec)
    if not re.fullmatch("[a-z0-9_]+", aid):
        raise ValueError(f"Unexpected asset identifier {aid!r}")

    sections = [
        f"### 资产简报 · `{aid}` · `{category}` · `{mode}`\n{brief}",
        f"仅返回一个 Python 代码块，脚本须完整、确定且可直接用 `/usr/bin/python3` 运行。{INSTRUCTIONS[route]}"
        "禁止调用子进程、访问网络、吞掉异常或依赖外部资产。",
        f"接收 `--out-dir <DIR>`，在该目录写出 `{aid}.bbmodel`（Blockbench free，format_version 4.10，"
        f"box_uv 为 false，数值最多四位小数）。贴图要求如下。\n{MODES[mode]}",
        f"### 造型与绘制\n{FORM[category]}\n{CRAFT}",
    ]
    if route == B:
        sections.append(
            "### 可运行的局部技法示例\n只借鉴适合简报的结构和笔触。成品须按简报重新设计比例、部件、配色、焦点与动作，"
            "不要照搬示例造型或添加无关部件。\n"
            f"```python\n{example(aid, category, mode)}\n```"
        )
    out["prompt"] = "\n\n".join(sections)
    return out


def holdout_texts(row: dict[str, Any]) -> list[str]:
    messages = row.get("messages") or row["prompt"]
    if isinstance(messages, str):
        return [messages]
    texts = []
    for message in messages:
        if message["role"] == "user":
            content = message["content"]
            if isinstance(content, str):
                texts.append(content)
            else:
                texts.extend(part["text"] for part in content if part["type"] == "text")
    return texts


def verify_holdouts(rows: list[dict[str, Any]]) -> None:
    exam = load_jsonl(DATA / "blind_exam_10.jsonl")
    assert len(exam) == 10
    # The blind exam embeds its design IDs in Chinese parentheses.
    names = {name for item in exam for name in re.findall(r"（([a-z0-9_]+)）", item["prompt"])}
    assert len(names) == 6
    exam_names = names.copy()
    holdouts = exam + load_jsonl(DATA / "blind_spatial_exam.jsonl")
    for split in ("sft", "dpo"):
        for path in (DATA / f"val_{split}.jsonl", DATA / f"v4_final/val_{split}_v4.jsonl"):
            records = load_jsonl(path)
            assert records, path
            holdouts.extend(records)

    ids = {row[key] for row in holdouts for key in ("id", "question_id") if row.get(key)}
    assets = {row[key] for row in holdouts for key in ("asset_id", "asset_key") if row.get(key)}
    # Also catch e.g. gather_NAME vs gathering/NAME. A spatial task type is
    # not a question ID, so compare its actual question and ID separately.
    names.update(asset.split("/")[-1] for asset in assets if not asset.startswith("spatial_math/"))
    texts = {text.strip() for row in holdouts for text in holdout_texts(row)}
    ids.update(qid for text in texts for qid in re.findall(r"S\d+-\d+", text))
    for row in rows:
        rid, aid, prompt = row["id"], row["asset_id"], row["prompt"]
        assert rid not in ids and aid not in ids | assets, rid
        assert not any(aid == name or aid.endswith(("_" + name, "/" + name)) for name in names), rid
        assert prompt.strip() not in texts, rid
        if row["route"] == SPATIAL:
            question = prompt.splitlines()[1]
            assert row["question_id"] not in ids and not any(question in text for text in texts), rid
        elif row["verifier"] == ASSET:
            assert prompt.splitlines()[1] not in texts, rid
            assert not any(name in prompt for name in exam_names), rid


def verify_prompts_v4_1(rows: list[dict[str, Any]], src_rows: list[dict[str, Any]]) -> dict[str, Any]:
    import train_stage2_grpo_pro6000 as trainer
    from rlvr_reward import TRACK_G_VERIFIER_SIGNATURES

    systems = {
        A: trainer.SYSTEM_RLVR_DEFAULT, B: trainer.SYSTEM_RLVR_ROUTE_B,
        TRACK_G: trainer.SYSTEM_RLVR_TRACK_G, SPATIAL: trainer.SYSTEM_RLVR_SPATIAL,
    }
    assert len(src_rows) == len(rows) == len({r["id"] for r in rows}) == 423
    assert len({r["prompt"] for r in rows}) == 423
    counts = Counter((r["route"], r.get("texture_mode")) for r in rows)
    assert counts == {(A, ALBEDO): 74, (A, PBR): 151, (B, ALBEDO): 114, (B, PBR): 62,
                      (TRACK_G, None): 14, (SPATIAL, None): 8}, counts
    verify_holdouts(rows)

    for src, row in zip(src_rows, rows):
        rid, prompt, route = row["id"], row["prompt"], row["route"]
        assert row == upgrade_record(src), rid
        assert not find_leaks(json.dumps(row, ensure_ascii=False)), rid
        assert trainer.select_system_prompt(row) == systems[route], rid
        assert not re.search(r"""ink\s*=\s*['"]\+['"]|br\.heights|v2\.2|v3\.0|foreleg_L|(?:albedo_only|labpbr_6ch)\s*==""", prompt), rid
        blocks = FENCE.findall(prompt)
        assert len(blocks) == int(route == B) and prompt.count("```") == 2 * len(blocks), rid
        if route == SPATIAL:
            assert row["verifier"] == "mc_spatial_exact" and row["question_id"] == src["question_id"]
            assert f'{{"id": "{row["question_id"]}", "answer": ...}}' in prompt, rid
        elif route == TRACK_G:
            assert row["verifier"] in TRACK_G_VERIFIER_SIGNATURES, rid
        else:
            mode = row["texture_mode"]
            assert row["verifier"] == ASSET and mode in prompt and "albedo.png" in prompt, rid
            if mode == ALBEDO:
                assert not re.search(r"pbr|roughness|metallic|normal|height|emissive|六通道|金属度|法线|粗糙度", prompt, re.I), rid
            else:
                assert ALBEDO not in prompt, rid
                assert all(f"{ch}.png" in prompt for ch in ("normal", "roughness", "metallic", "height", "emissive")), rid
            if route == B:
                assert f'mb.build(out_dir, mode="{mode}")' in blocks[0], rid
                compile(blocks[0], rid, "exec")
            else:
                assert "mc3d_craft" not in prompt, rid

    return {
        "total_prompts": len(rows),
        "by_route": dict(Counter(r["route"] for r in rows)),
        "by_texture_mode": dict(Counter(r["texture_mode"] for r in rows if "texture_mode" in r)),
        "system_prompt_routing": len(rows),
        "spatial_exact_ids": counts[SPATIAL, None],
        "forbidden_or_mixed_mode": 0,
        "blind_and_val_leaks": 0,
    }


# Track G has no examples. Use a runnable graph check to exercise its
# code path, including the execution step after AST validation.
TRACK_PROBE = """```python
def components(neighbors):
    unseen = set(neighbors)
    groups = []
    while unseen:
        start = unseen.pop()
        group = {start}
        stack = [start]
        while stack:
            adj = neighbors[stack.pop()] & unseen
            unseen.difference_update(adj)
            group.update(adj)
            stack.extend(adj)
        groups.append(group)
    return groups

assert components({0: {1}, 1: {0}}) == [{0, 1}]
assert len(components({0: set(), 1: set()})) == 2
```"""


def verify_rollout(row: dict[str, Any]) -> str:
    """Check dispatch and successful execution, independently of design quality."""
    from rlvr_reward import evaluate_prompt_rollout

    route = row["route"]
    if route == SPATIAL:
        completion = json.dumps({"id": row["question_id"], "answer": row["expected_answer"]})
    elif route == TRACK_G:
        completion = TRACK_PROBE
    else:
        # Both asset routes share the same reward function. Route A has no
        # embedded code, so use a category/mode fixture only for this probe.
        code = (FENCE.findall(row["prompt"])[0] if route == B
                else example(row["asset_id"], row["category"], row["texture_mode"]))
        completion = f"```python\n{code}\n```"

    res = evaluate_prompt_rollout(completion, row, python_exe=sys.executable)
    assert res["verifier"] == row["verifier"] and not res["errors"], (row["id"], res["errors"])
    assert res["r_exec"] == 0.20 and res["r_compile"] > 0, row["id"]
    if route == SPATIAL:
        assert res["reward"] == 1, row["id"]
    elif route in (A, B):
        assert all(res[key] == row[key] for key in ("asset_id", "category", "texture_mode")), row["id"]
        assert res["reward"] >= 0.95 and res["geom_meta"]["min_y_bb"] == 0, (row["id"], res)
        assert res["craft_meta"]["texel_aspect_gt_125_count"] == 0, row["id"]
    return route


def verify_execution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from rlvr_reward import __version__ as reward_version
    from verifiers.mc3d_craft import __version__ as craft_version

    assert craft_version.startswith("3.6.") and reward_version.startswith(("5.2.", "5.3."))
    playbook = (ROOT / "docs/SMALL_MODEL_PROMPT_PLAYBOOK.md").read_text(encoding="utf-8")
    blocks = FENCE.findall(playbook)
    assert blocks and playbook.count("```") == 2 * len(blocks)
    for i, code in enumerate(blocks, 1):
        compile(code, f"playbook:{i}", "exec")
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-B", "-"], input=code, text=True, cwd=tmp,
                           env={"PYTHONPATH": str(VERIFIERS)}, timeout=35, check=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        checked = Counter(pool.map(verify_rollout, rows))
    assert checked == Counter(row["route"] for row in rows)
    return {"engine": craft_version, "reward_verifier": reward_version,
            "playbook_examples_executed": len(blocks), "prompt_examples_executed": checked[B],
            "rollout_routing": sum(checked.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-path", type=Path, default=DATA / "rlvr_prompts_v4.jsonl")
    parser.add_argument("--out-path", type=Path, default=DATA / "rlvr_prompts_v4_1.jsonl")
    parser.add_argument("--verify", action="store_true", help="Verify the existing output and run the full suite")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so all verification assertions are enabled")
    src_rows = load_jsonl(args.in_path)
    rows = load_jsonl(args.out_path) if args.verify else [upgrade_record(r) for r in src_rows]
    report = verify_prompts_v4_1(rows, src_rows)
    if args.verify:
        report.update(verify_execution(rows))
    else:
        if args.in_path.resolve() == args.out_path.resolve():
            parser.error("The v4 source is read-only")
        args.out_path.parent.mkdir(parents=True, exist_ok=True)
        args.out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
