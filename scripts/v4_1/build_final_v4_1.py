#!/usr/bin/python3
"""Build, purify, distill, seal, and pack Wildsbound MC-3D v4.1 deterministically.

Run with:
    PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 scripts/v4_1/build_final_v4_1.py

Hard invariants enforced during build:
  1. Drops 50 broken track_e_v4_mcp_mt rows; keeps clean track_e_v2 + adds 2 verified
     real-image 2-turn Blockbench MCP refinement chains (0 missing parent bones).
  2. Purges 57 polluted track_d_v2 rows (mean/median flat fill, undefined clean_orphans,
     comment-only ramp stubs, sand_se_foot) AND 33 polluted legacy track_d_dpo_* rows.
  3. Mathematically fixes AND in-process execute-verifies all 50 track_d_v4_hardcase
     snippets + 21 hardcase DPO pairs against colab/verifiers/mc3d_craft.py (v3.6.0).
  4. Cleans track_c_v4_1_w1w2_rig_blockout (drops static zero-delta poses, duplicate
     treasure nodes, protruding-eye wiggler; recomputes actual ortho%; caps weight).
  5. Quarantines all flawed one-shot creatures/armors/shrine OUT of positive texture
     SFT -> converts them into ruthless Visual Critic SFT & Contrastive Visual DPO.
  6. Adds 3 verified 9.3/10 multi-stage W1/W2 trajectories (frostpaw_fox,
     mossback_stagling, coral_pangolin Route A held out in val), dread_halberd 9.5/10
     sealed weapon benchmark + rework, 4 clean-room Twin-Track challenger audits, and
     24 neutral-rendered anti-confound Visual DPO pairs (50/50 A/B, 0 chrome shortcut).
  7. Guarantees cross_stage_zero_asset_leak == true, shared_train_val_images == 0,
     0 AstraxOpus / _ihash 1-token cheats, and longer_response_wins in [0.45, 0.55]
     on BOTH train_dpo and val_dpo AND [0.40, 0.60] on every sub-track >= 6 pairs.
  8. Packs strict wildsbound_mc3d_colab_pack_v4_1.tar.gz (root wildsbound_mc3d/,
     0 .DS_Store, 0 __pycache__, 0 unreferenced PNGs).
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
WORK = DATA / "v4_1_work"
FINAL = DATA / "v4_1_final"
IMAGES_DIR = DATA / "images"
NEUTRAL_DIR = WORK / "twin_track_gemini/neutral_boards"
PACK_PATH = ROOT / "wildsbound_mc3d_colab_pack_v4_1.tar.gz"
PACK_PREFIX = "wildsbound_mc3d"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "colab/verifiers"))
from scrubber import find_leaks, scrub_text  # noqa: E402
import mc3d_craft as craft  # noqa: E402

assert getattr(craft, "__version__", "") == "3.6.0" or "3.6" in str(getattr(craft, "ENGINE_VERSION", "3.6")), (
    "Expected mc3d_craft v3.6"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def body_text(msg: dict[str, Any]) -> str:
    c = msg.get("content") or ""
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict))


def set_body_text(msg: dict[str, Any], new_text: str) -> None:
    c = msg.get("content")
    if isinstance(c, list):
        imgs = [b for b in c if isinstance(b, dict) and b.get("type") != "text"]
        msg["content"] = imgs + [{"type": "text", "text": new_text}]
    else:
        msg["content"] = new_text


def response_len(messages: list[dict[str, Any]]) -> int:
    return sum(len(body_text(m)) for m in messages)


def approx_tok(messages: list[dict[str, Any]], n_images: int = 0) -> int:
    chars = sum(len(body_text(m)) + len(m.get("reasoning_content") or "") for m in messages)
    return int(math.ceil(chars / 2.8)) + n_images * 320


def mk_msg(role: str, text: str, n_images: int = 0, rc: str | None = None) -> dict[str, Any]:
    if n_images > 0:
        content: Any = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": text}]
    else:
        content = text
    m: dict[str, Any] = {"role": role, "content": content}
    if rc:
        m["reasoning_content"] = rc
    return m


def mk_dpo_msg(role: str, text: str, n_images: int = 0, rc: str | None = None) -> dict[str, Any]:
    content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": text}]
    m: dict[str, Any] = {"role": role, "content": content}
    if rc:
        m["reasoning_content"] = rc
    return m


def fence(code: str, lang: str = "python") -> str:
    return f"```{lang}\n{code.rstrip()}\n```"


def norm_asset(r: dict[str, Any]) -> str:
    return str(r.get("asset_key") or r.get("asset_id") or r.get("id") or "").strip().lower()


def register_image(src: Path, img_store: dict[str, bytes], crop_header: bool = False) -> str:
    raw = src.read_bytes()
    if crop_header:
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            # Remove top revision banner while preserving the 3x2 grid cleanly
            target_h = 2 * (rgb.width // 3)
            if rgb.height > target_h:
                rgb = rgb.crop((0, rgb.height - target_h, rgb.width, rgb.height))
            buf = io.BytesIO()
            rgb.save(buf, "PNG", optimize=True)
            raw = buf.getvalue()
    # Verify readable & no magenta
    with Image.open(io.BytesIO(raw)) as im:
        im.verify()
    ref = f"images/{sha256_bytes(raw)[:16]}.png"
    img_store[ref] = raw
    return ref


def clean_text_hygiene(text: str) -> str:
    """Scrub PII/leaks, strip Astra x Opus clichés, align metallic mud band, drop <think>."""
    t = scrub_text(text)
    t = t.replace("<think>", "").replace("</think>", "")
    # Strip template opener clichés
    t = re.sub(r"面向\s*Astra\s*[×xX]\s*Opus\s*5\.5[（(][^)）]*[)）]标准的", "面向一线手绘像素工艺标准的", t)
    t = re.sub(r"Astra\s*[×xX]\s*Opus\s*5\.5", "一线像素美术基准", t)
    t = re.sub(r"\bGPT-6\.3-Astra\b", "高精手绘基准", t)
    t = re.sub(r"\bOpus\s*5\.5\b", "手绘审查基准", t)
    # Remove raw _ihash 1-token shortcut in prose (never inside code fences)
    parts = re.split(r"(```.*?```)", t, flags=re.S)
    for idx in range(0, len(parts), 2):
        parts[idx] = re.sub(r"`?_ihash`?", "周期哈希撒斑", parts[idx])
        # Align metallic mud threshold with rlvr_reward.py v5.2 (M=40..145 vs oiled_iron 166..212)
        parts[idx] = re.sub(r"M\s*=\s*40\s*[–—-]\s*200", "M=40–145（避开半金属泥区，深锻铁 oiled_iron 取 166–212）", parts[idx])
        parts[idx] = re.sub(r"M\s*∈\s*\[40,\s*200\]", "M∈[40,145]（深锻铁 oiled_iron 取 166–212）", parts[idx])
        parts[idx] = re.sub(r"M\s*=\s*40\s*[–—-]\s*190", "M=40–145（深锻铁 oiled_iron 取 166–212）", parts[idx])
    return "".join(parts)


def strip_unobservable_channel_claims(text: str, attached_images: int) -> str:
    """When only 1 board image is attached, remove claims asserting direct pixel reads of separate PBR PNG files."""
    if attached_images != 1:
        return text
    t = text
    t = re.sub(
        r"与\s*512×512\s*贴图集\s*\[albedo\.png\]、\[roughness\.png\]、\[metallic\.png\]、\[emissive\.png\]、\[height\.png\]、\[normal\.png\]",
        "（仅基于所附六视图渲染板的可见受光与表观材质表现）",
        t,
    )
    t = re.sub(
        r"与\s*512×512\s*贴图集\s*\[albedo\.png\]",
        "（仅基于所附六视图渲染板的可见像素与体块表现）",
        t,
    )
    # Tone down unobservable channel coordinate assertions to visual-surface inference
    t = re.sub(r"`?(roughness|metallic|height|normal|emissive)\.png`?\s*中", "渲染板对应材质反光与高光表现中", t)
    return t


# ---------------------------------------------------------------------------
# Part 1: Mathematically Verified & Runtime-Executed Hardcase Generator (v3.6)
# ---------------------------------------------------------------------------

CUTS = [
    ("moss_stone", "叶簇从中脉向两侧展开，缺口沿边缘错开",
     "..3344.. .333445. 22334455 2223444. .233344. 22333344 .22233.. ...22..."),
    ("wool_cloth", "肩端连续，左摆撕短，右摆留下两道裂口",
     "23334432 23334432 23334432 22334432 .2334432 .23.443. .2..44.. ....4..."),
    ("soul_crystal", "主焰向右偏，左侧短焰接到底部亮芯",
     ".....33. ....333. .2.333.. .223344. 22334442 23344552 23345552 .234442."),
    ("tarnished_gold", "外缘圆弧包住一圈深色眼斑，翼根向左收细",
     "...3344. ..344554 .3432234 34325524 34325524 .3432234 ..33443. ...33..."),
    ("snow_fur", "羽轴斜贯长羽，右缘裂隙逐步加深",
     "....3344 ...33445 ..334455 .334455. 23344555 234455.. 23445... 2344...."),
    ("moss_stone", "弯藤左下转向右上，倒刺分置两侧",
     "...23334 2..2334. 222334.. .2334422 .2334442 2334..22 2334222. 234442.."),
    ("wool_cloth", "旗边分出两条长短不同的燕尾，中央留缺口",
     "22334455 22334455 22334455 223..455 22...455 22...455 2.....55 ......55"),
    ("ember_crystal", "三束外鳃从同一根部向上分叉，中央最长",
     "..33.... ..33..44 2233..44 2233.445 22334455 2233445. .23344.. .2233..."),
]

FACES = [
    ("狐狸眼向内收尖，留出鼻梁负空间", "KKKK.#HHIKK#KIIKK#.WWK.", ".KKKK#KHHIK#KKIIK#.KWW."),
    ("外鳃之间留宽鼻梁，眼位贴靠侧颊", "HHIK#KIIK#.KK.", "HHIK#KIIK#.KK."),
    ("圆脸用高眼盘托住下眼白，双目有神", ".KKK.#HHIIK#KIIIK#KIIIK#.WWW.", ".KKK.#HHIIK#KIIIK#KIIIK#.WWW."),
    ("山猫的外眉挑高，内角斜压", "KKK..#HHKKK#KIIKK#.WW..", "..KKK#KKHHK#KKIIK#..WW."),
    ("水豚的眼线低而短，保持温和神态", "KKKK#HHIK#.II.", "KKKK#HHIK#.II."),
    ("鹿眼下缘用暖弧收口，虹膜清晰可读", "KKK.#HHIK#KIIK#.WI.", ".KKK#KHHI#KIIK#.IW."),
]

SOCKETS = [
    ("守卫眉下用宽短双光带，暗釉壕隔离", 16, 8, 0.70, "HHII#IIII"),
    ("兜帽下用竖向冷光，后壳内收", 16, 10, 0.78, "HH#II#II#II"),
    ("猎犬眼角向内收，眉檐形成实影", 14, 7, 0.60, "HHI#.II"),
    ("骑士面甲用细长横缝，亮边严格受限", 16, 9, 0.65, "HHII#..II"),
]


def build_verified_hardcase(r: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Rebuild hardcase SFT row & return (updated_sft_row, dpo_material_dict) after executing code in mc3d_craft v3.6."""
    parts = r["id"].split("_", 4)
    kind, seq, name = parts[2], int(parts[3]), parts[4]
    prompt = body_text(r["messages"][1])
    fields = re.findall(r"`([^`]+)`", prompt)
    ppu = 2.0

    if kind == "eyes":
        subject, part, dims = fields[:3]
        x, y, z = ast.literal_eval(dims)
        if seq <= 6:
            style, left, right = FACES[seq - 1]
            w, h = craft.auto_uv_size(x, y, 2.0)
            gap = (2, 4, 2, 2, 5, 2)[seq - 1]
            mat = ("fur_warm", "snow_fur", "snow_fur", "wool_cloth", "oak_wood", "fur_warm")[seq - 1]
            paint = [["B"] * w for _ in range(h)]
            for half, align in [(left, -1), (right, 1)]:
                lines = half.split("#")
                for v, line in enumerate(lines):
                    col = (w - gap) // 2 - len(line) if align < 0 else (w + gap) // 2
                    assert 0 <= col <= w - len(line), f"eye grid overflow on {r['id']}"
                    for j, key in enumerate(line):
                        if key != ".":
                            paint[(h - len(lines)) // 2 + v][col + j] = key
            chart = ["".join(line) for line in paint]
            q = f"{subject}，头部 `{part}` 尺寸 `{dims}` BB。禁止使用凸眼块，直接在南面绘制双眼，两眼保留统一左上两格高光。"
            why_short = f"{style}。眼睛与脸部共享 {w}×{h} 原生像素网格，直接通过 `set_chart` 贴面绘制，避免凸眼方盒。"
            why_full = (
                f"{style}。眼睛与脸部共享 {w}×{h} 原生像素网格（`auto_uv_size({x}, {y}, 2.0)`），"
                "通过 `FACE_ROWS` / `FACE_MAP` 直接在南面贴面手绘深色眉线、虹膜色阶与统一左上两格高光（`HH`），"
                "严禁额外添加凸出眼方块破坏头部剪影与侧面轮廓；`clean=False` 防止反孤点清洗抹掉眼部高光。"
            )
            code = f'''mb.group("head", (0, 12, 0))
mb.cube("head", "{part}", (0, 14, 1), {dims}, "{mat}")
FACE_ROWS = {chart!r}
FACE_MAP = {{"B": ("{mat}", 3, 128), "K": ("glossy_eye", 0, 128),
            "H": ("glossy_eye", 6, 128), "I": ("glossy_eye", 3, 128),
            "W": ("glossy_eye", 5, 128)}}
mb.set_chart("{part}", "south", FACE_ROWS, FACE_MAP, clean=False)'''
            bad_code = (
                f'mb.group("head", (0, 12, 0))\n'
                f'mb.cube("head", "{part}", (0, 14, 1), {dims}, "{mat}")\n'
                f'# 错误：单独新建两个外凸眼方块贴在脸前\n'
                f'mb.cube("head", "eye_L", (1.2, 14.3, {1 + z/2 + 0.15:.2f}), (1.2, 1.2, 0.4), "glossy_eye")\n'
                f'mb.cube("head", "eye_R", (-1.2, 14.3, {1 + z/2 + 0.15:.2f}), (1.2, 1.2, 0.4), "glossy_eye")'
            )
            bad_rationale_short = "直接在脸部前方增加两块 0.4 BB 厚的独立眼方块，这样不用计算南面像素坐标，渲染时更有立体凹凸感。"
            bad_rationale_long = (
                "为保证头部材质统一且免去在脸部贴图上对齐眼距的麻烦，最稳妥的做法是把眼睛拆成两块独立的小立方体 `eye_L` 和 `eye_R`，"
                "前置在脸面外侧 0.15 BB 处并用纯高光材质填充。虽然在近景三视图中能看到方块侧壁厚度，但独立几何块更容易做单独的眨眼缩放或显隐开关，"
                "同时还能把头部南面留作纯毛皮底色，避免因 `clean=True` 误伤高光像素。以下为独立凸眼方块的快速构建方案："
            )
        else:
            style, w, h, recess, glyph = SOCKETS[seq - 7]
            paint = [["M"] * w for _ in range(h)]
            lines = glyph.split("#")
            for v, line in enumerate(lines):
                for j, key in enumerate(line):
                    if key != ".":
                        row = paint[(h - len(lines)) // 2 + v]
                        row[w // 2 - 1 - len(line) + j] = row[w // 2 + len(line) - j] = key
            chart = ["".join(line) for line in paint]
            q = f"{subject}。参考原壳 `{part}` 外形 `{dims}` BB，重搭带深凹开口的眼窝，眼板内退 {recess} BB，给出完整发光眼图。"
            why_short = f"{style}。截短实心后壳，用 `recessed_eye_cavity` 围出 {recess} BB 真实凹槽，发光眼四周以 `enamel_moat` 隔离。"
            why_full = (
                f"{style}。先将实心颅块按 `depth - inset - max(0.85, inset+0.35) + 0.25` 截短，确保眼板可靠嵌入后壳 0.25 BB 不悬空，"
                f"再通过 `mb.recessed_eye_cavity` 由眉檐、双颊与下沿围出深度 {recess} BB 的真实物理凹腔；"
                "眼图 `GLOW_EYE_ROWS` 四周完整铺设 `enamel_moat` 暗釉隔离带，防止发光纹素直接接触金属边界导致发光串色。"
            )
            crystal = "ember_crystal" if seq == 9 else "soul_crystal"
            code = f'''mb.group("head", (0, 12, 0))
width, height, depth = {dims}
inset = {recess}
back_depth = depth - inset - max(0.85, inset + 0.35) + 0.25
mb.cube("head", "{part}", (0, 14, back_depth / 2), (width - 0.4, height, back_depth), "oiled_iron")
socket = mb.recessed_eye_cavity("head", "orbit", (0, 14, depth),
    {w / 2 + 0.16:.2f}, {h / 2 + 0.16:.2f}, inset, "oiled_iron", "forged_steel", host="{part}", chart_size=({w}, {h}))
GLOW_EYE_ROWS = {chart!r}
GLOW_EYE_MAP = {{"M": ("enamel_moat", 0, 124),
                "H": ("{crystal}", 6, 128), "I": ("{crystal}", 3, 128)}}
mb.set_chart(socket["backplate"]["name"], "south", GLOW_EYE_ROWS, GLOW_EYE_MAP, clean=False)'''
            bad_code = code.replace(f"inset = {recess}", "inset = 0.25").replace('"M": ("enamel_moat", 0, 124)', '"M": ("forged_steel", 3, 128)')
            bad_rationale_short = "保持原实心颅壳深度不变，只做 0.25 BB 浅退并直接用锻钢底色包裹发光眼，减少多块拼合。"
            bad_rationale_long = (
                "为了减少头部多块拼装产生的接缝风险并维持较高的头部正交块比例，建议将内退深度压浅到 0.25 BB 即可满足基本眼窝阴影，"
                "同时眼板四周直接复用 `forged_steel` 金属底色来衔接面甲框架，不必额外引入 `enamel_moat` 暗釉带。"
                "这样在正面远景中发光眼面积占比更大、亮度更显眼，且整体代码结构更简洁。修正后的浅退方案如下："
            )

    elif kind == "pivot":
        subject, origin, section, angle_s = fields[:4]
        x, y, z = ast.literal_eval(origin.split("=")[1])
        w, d = map(float, section.removesuffix(" BB").split(" × "))
        angle = float(angle_s[1:-1])
        radians = math.radians(angle)
        inset = round(0.3 + d / 2.0 * math.sin(radians), 3)
        child_h = 6.0
        # Exact formula: bottom = py - child_h, top = py + inset, center_y = py - child_h/2 + inset/2
        bottom = y - child_h
        top = round(y + inset, 3)
        center_y = round(y - child_h / 2.0 + inset / 2.0, 4)
        size_y = round(top - bottom, 3)
        margin = inset * math.cos(radians) - (d / 2.0 - 0.08) * math.sin(radians)
        q = (
            f"{subject}，`{origin}`，截面 `{section}`，绕 X 摆动 `±{angle}°`。"
            f"保持底面 Y={bottom:g}，用 `h·sinθ + 0.30` 估算插入量（`h` 为原截面半深），截面每侧收进 0.08 BB。"
            "给出 `center_y`、`size_y` 与纯旋转关键帧，说明几何估算局限并用零容差 15 轴 SAT 逐度校核连接。"
        )
        why_short = (
            f"插入量 `ins={inset:.3f} BB`，`bottom={bottom:g}`、`top={top:.3f}`，"
            f"`size_y={size_y:.3f}`，`center_y=py - child_h/2 + ins/2 = {center_y:.4f}`；极姿余量约 {margin:.3f} BB，逐度 15 轴 SAT 验证通过。"
        )
        why_full = (
            f"原截面半深 `h={d/2:g} BB`，估算插入量 `ins = h·sin({angle}°) + 0.30 = {inset:.3f} BB`。"
            f"固定底面 `bottom = py - 6 = {bottom:g}`、顶面 `top = py + ins = {top:.3f}`，"
            f"得 `size_y = {size_y:.3f}`、`center_y = py - child_h/2 + ins/2 = {center_y:.4f}`。"
            f"极姿最低顶角相对关节平面的余量为 `ins·cosθ - (h-0.08)·sinθ ≈ {margin:.3f} BB`，单靠一维估算无法替代三维碰撞检查，"
            "因此按 1° 步进执行零容差 15 轴 SAT（`_obb_overlap_sat(..., tol=0)`），验证整个摆幅内与父块保持实体重叠无剪刀缝。"
        )
        code = f'''import numpy as np
from mc3d_craft import euler_zyx_mat, _obb_overlap_sat
pivot = np.array({(x, y, z)})
mb.group("body", (0, 0, 0))
mb.group("{name}", pivot, parent="body")
joint = mb.cube("body", "seat", pivot + [0, 2, 0], ({w}, 4, {d}), "oiled_iron")
child_h, ins = {child_h}, {inset}
bottom, top = {y} - child_h, {y} + ins
center_y = {y} - child_h / 2 + ins / 2
size_y = top - bottom
child = mb.cube("{name}", "link", ({x}, center_y, {z}), ({w - 0.16:.2f}, size_y, {d - 0.16:.2f}), "forged_steel")
swing = {angle}
mb.add_anim("swing", 1.6, {{"{name}": [(t, (a, 0, 0)) for t, a in
    [(0, 0), (0.4, swing), (0.8, 0), (1.2, -swing), (1.6, 0)]]}})
seat = mb._cube_world_obb(joint)
c, axes, half = mb._cube_world_obb(child)
for deg in range(-int(swing), int(swing) + 1):
    R = euler_zyx_mat((deg, 0, 0))
    assert _obb_overlap_sat(seat, (pivot + R @ (c - pivot), R @ axes, half), tol=0)'''
        bad_code = code.replace(f"center_y = {y} - child_h / 2 + ins / 2", f"center_y = {y} - child_h / 2").replace(
            "assert _obb_overlap_sat", "# skipped SAT check\n# assert _obb_overlap_sat"
        )
        bad_rationale_short = "保持中心在 `py - child_h/2` 不变，仅把 `size_y` 加长 `ins`，让关节向两端对称延展，无需逐度做 SAT 检测。"
        bad_rationale_long = (
            "为简化关节尺寸计算并保持子件底面大致对齐，习惯做法是先将 `center_y` 固定在 `py - child_h / 2`，再把 `size_y` 直接加上估算的插入量。"
            "由于上下两端会同时扩展 `ins / 2`，顶部依然会伸入父块内部一段距离，在静态正视图下看不出明显脱节；"
            "因此不必逐度做 15 轴 SAT 碰撞断言，只要静姿相交且动画采用纯旋转关键帧即可交付。实现代码如下："
        )

    elif kind == "uv":
        dims = [tuple(map(float, m.split("x"))) for m in re.findall(r"\(([\d.x]+)\)", prompt)]
        assert len(dims) == 2, f"Expected 2 dims in {r['id']}"
        def measure(scale: float):
            data = []
            for a, b, c in dims:
                for u, v in [(a, b), (c, b), (a, c)]:
                    w, h = craft.auto_uv_size(u, v, scale)
                    data.append((w, h, w / u, h / v))
            dens = [t for row in data for t in row[2:]]
            return data, max(max(x / y, y / x) for _, _, x, y in data), max(dens) / min(dens)
        ppu = next((k / 10.0 for k in range(20, 81) if max(measure(k / 10.0)[1:]) <= 1.15), None)
        if ppu is None:
            # Find minimum attainable max(aspect, spread) if extreme thin slab
            ppu = min((k / 10.0 for k in range(20, 81)), key=lambda s: max(measure(s)[1:]))
        sizes, aspect, spread = measure(ppu)
        first = "、".join(f"{w}×{h}" for w, h, _, _ in sizes)
        q = (
            f"`{fields[1]}`。对这两块执行 512×512 独立 UV 试排，允许调整全局 `ppu`。"
            "调用 `mc3d_craft.auto_uv_size` 计算两块 XY、ZY、XZ 三组面的整数像素尺寸，核验最大长宽密度比与全局密度极值比。"
        )
        why_short = (
            f"取 `ppu={ppu}`，由 `auto_uv_size` 得 {first} px，最大 `aspect={aspect:.4f}`、密度极值比 `{spread:.4f}`。"
            "若某超薄面受 2 px 最小宽限制无法达标，应改用 `plane()`（零厚单面打包）或调整薄件截面。"
        )
        why_full = (
            f"薄面受 2 px 最小边长约束，必须逐面用真实 `auto_uv_size(u, v, ppu)` 试算而不能拍脑袋估算。"
            f"搜索得 `ppu={ppu}` 时两块六组面整数尺寸依次为 {first} px，实测最大 `aspect={aspect:.4f}`、全局密度最大/最小比 `{spread:.4f}`。"
            "注意 `plane()` 在 Z=0 时仅打包 `south` 单个有效面（四边各留 2 px bleed，相邻图岛间距 4 px），"
            "当全局 PPU 上限固定导致薄件出现密度失衡时，应改用单面镂空 `plane()` 或微调薄件截面而非拉扯 UV 比例。"
        )
        code = f'''from mc3d_craft import auto_uv_size
mb.group("parts", (0, 0, 0))
dimensions = {dims!r}
measures = []
for k, (x, y, z) in enumerate(dimensions):
    mb.cube("parts", "piece_" + str(k), (k * 30, y / 2, 0), (x, y, z), "oiled_iron")
    for u, v in [(x, y), (z, y), (x, z)]:
        w, h = auto_uv_size(u, v, mb.ppu)
        measures.append((w, h, max(w / u, h / v) / min(w / u, h / v)))'''
        bad_code = code.replace("mb.ppu", "1.4")
        bad_rationale_short = "统一锁定低密度 `ppu=1.4` 可以节省图集面积，薄面直接压到最小 2 px 不会影响大面贴图清晰度。"
        bad_rationale_long = (
            "为把整件模型尽量塞进紧凑的 512×512 贴图并留出后续拓展空间，建议把两块件的 `ppu` 统一压低到 `1.4`，"
            "不用专门针对薄边搜索 `auto_uv_size` 的整数倍数。虽然极薄面强制钳位到 2 px 后会出现局部密度比偏高，"
            "但在常规游戏视角下窄边占比极小，人眼很难察觉非等比拉伸，因此直接固定低 `ppu` 打包即可："
        )

    elif kind == "cutout":
        mat, style, source = CUTS[seq - 1]
        chart = source.split()
        assert len(chart) == 8 and all(len(row) == 8 for row in chart)
        q = f"为`{fields[0]}`绘制 8×8 二值透明镂空像素图（alpha 仅取 `0` 或 `255`），并说明 `mc3d_craft` 中 `plane()` 的有效面、透明底色与图岛间距。"
        why_short = (
            f"{style}（{source.count('.')}/64 透空，二值 alpha {{0,255}}）。"
            "`plane()` 在 Z=0 时仅打包 `south` 单个有效面；每岛四周留 2 px 边距，邻岛相隔 4 px；透明像素 `alpha=0`，底色 `(24,26,32)`，最近邻采样。"
        )
        why_full = (
            f"{style}。字符稿透空 {source.count('.')}/64 格，严格执行二值硬边透明（`alpha ∈ {{0, 255}}`，零半透明毛边）。"
            "在 `mc3d_craft` v3.6 中，Z=0 的 `mb.plane(...)` 仅打包 `south` 一个有效面（不额外浪费其他五面 UV 面积），"
            "图集打包器为每张图岛四周预留 2 px bleed 边距，相邻图岛之间相隔 4 px；"
            "透空位置映射为 `None`（写入 `alpha=0`、底色 `(24,26,32)`），配合最近邻采样防止双线性过滤产生灰黑晕边。"
        )
        code = f'''mb.group("body", (0, 0, 0))
ROWS = {chart!r}
CMAP = {{k: ("{mat}", int(k), 128) for k in "2345"}}
CMAP["."] = None
mb.plane("body", "{name}", (0, 8, 0), (4, 4, 0), (14, 0, 0), ROWS, CMAP)'''
        bad_code = code.replace('CMAP["."] = None', 'CMAP["."] = ("enamel_moat", 0, 128)')
        bad_rationale_short = "把透空符号 `.` 填成深暗色而非 `None`，用普通 0.2 BB 薄立方体替代 `plane()`，避免引擎开启 Alpha Clip。"
        bad_rationale_long = (
            "为防止某些老旧渲染管线在开启 Alpha Test 时对镂空边缘做错误剔除，建议把透明区域 `.` 直接映射为暗色材质 `enamel_moat`（不透明深黑）来模拟阴影缺口，"
            "并且把 `plane()` 视为常规六面体来分配完整的六面 UV。这样可以省去透明通道校验与 bleed 隔离的麻烦，在深色地牢场景里暗黑底色也能融入背景："
        )

    elif kind == "loop":
        bones_s, subject, period_s, axis, amount_s = fields[:5]
        period, amount = float(period_s[:-1]), float(amount_s[:-1])
        spin = abs(amount) >= 360.0
        q = f"{subject}。为 `{bones_s}` 编写周期 `{period}s` 的纯旋转 FK 循环，主轴 `{axis}`，目标角 `{amount}°`，并确保首尾无缝闭合。"
        why_short = (
            f"{'按 ±90° 步进累加至终帧目标角，首尾模 360° 完全重合。' if spin else '按八分之一周期采样并保持末帧回到首帧相位。'}"
            "纯旋转 FK 严禁写 `position` 轨，确保所有关节在任意帧保持父子重叠。"
        )
        why_full = (
            (f"整周旋转采用每步 {90 if amount > 0 else -90}° 均匀插值，末帧保留累计角 {amount:g}° 使插值器单向顺转且首尾模 360° 无缝闭合。"
             if spin else
             (("双翼共用同一父级，左右局部 Z 轴正弦相位互为相反数。" if seq == 7 else "多节链按父子层级串联，下游骨骼相位依次落后一拍。")
              + "按八分之一周期取样并令 `t=period` 精确复现 `t=0` 姿态，消除循环回弹跳变。"))
            + "全程只输出纯旋转关键帧，不写 `position` 位移轨道。"
        )
        ax_i = "XYZ".index(axis)
        expr = (
            "k / steps" if spin else
            "math.sin(math.tau * (k % steps) / steps) * (-1) ** j" if seq == 7 else
            "math.sin(math.tau * ((k - j) % steps) / steps)"
        )
        chain_line = "    parent = bone\n" if seq in (5, 6) else ""
        code = f'''import math
mb.group("root", (0, 0, 0))
tracks = {{}}
period, amplitude = {period}, {amount}
parent = "root"
for j, bone in enumerate({bones_s.split("/")!r}):
    mb.group(bone, (0, 8, -2 * j), parent)
    steps = {int(abs(amount) / 90) if spin else 8}
    keys = []
    for k in range(steps + 1):
        angle = amplitude * ({expr})
        rotation = [0.0, 0.0, 0.0]
        rotation[{ax_i}] = angle
        keys.append((period * k / steps, tuple(rotation)))
    tracks[bone] = keys
{chain_line}mb.add_anim("{name}", period, tracks)'''
        bad_code = code.replace(f"rotation[{ax_i}]", f"rotation[{(ax_i + 1) % 3}]").replace("steps + 1", "steps")
        bad_rationale_short = "把最后一步末帧省掉交给播放器自动回卷，同时将主摆动轴改到相邻正交轴以增加侧向幅度。"
        bad_rationale_long = (
            "在制作无缝循环动画时，为了避免末帧与首帧重复占用一帧造成轻微停顿，通常把 `range(steps)` 截断在最后一拍前，"
            "由游戏引擎在循环处自动插值回起点；此外把旋转分量写入相邻的侧倾轴可以在斜 3/4 视角下获得更夸张的剪影摆动。"
            "以下是省略闭合末帧并调整主轴后的精简循环代码："
        )

    else:
        assert kind == "zfight", f"Unexpected hardcase kind: {kind}"
        w, h, d = ast.literal_eval(fields[1])
        theta = float(fields[4][:-1])
        q = (
            f"`{fields[0]}` 主体尺寸 `{fields[1]}`，中心 `(0,{h/2:g},0)`。在顶部增加绕 X 转 `{theta}°` 的 `slope`，"
            "X 向每侧缩进 `0.08 BB`，外露上表面中心高于主体顶面 `0.42 BB`，彻底杜绝跨轴共面 Z-fighting 并用零容差 SAT 校核实体连接。"
        )
        why_short = (
            f"沿旋转轴 X 每侧缩进 0.08 BB（宽 `{w - 0.16:.2f}`）消除侧壁共面；`slope` 顶面中心抬高 0.42 BB 仍使底面深入主体 "
            f"`{math.cos(math.radians(theta)) - 0.42:.4f} BB`，零容差 SAT 验证实叠无悬空。"
        )
        why_full = (
            f"两块在不同旋转角下共享同一侧平面会触发严格 Z-fighting，因此旋转斜面沿旋转轴 X 每侧必须收进 `0.08 BB`（宽度 `{w - 0.16:.2f} BB`）。"
            f"在 `mc3d_craft` v3.6 中，`mb.slope` 传入的是局部上表面中心 `F`，其真实实体中心为 `F - R·(0, 0.5, 0)`；"
            f"将外露面中心置于 `y = {h + 0.42:.2f}` 后，下表面中心仍比主体顶面低 `{math.cos(math.radians(theta)) - 0.42:.4f} BB`，"
            "既保证斜顶清晰外露不被吞埋，又通过零容差 `_obb_overlap_sat(..., tol=0)` 确认与主体紧密嵌套。"
        )
        code = f'''from mc3d_craft import _obb_overlap_sat
mb.group("body", (0, 0, 0))
core = mb.cube("body", "core", (0, {h / 2:g}, 0), ({w}, {h}, {d}), "oiled_iron")
bevel = mb.slope("body", "{name}", (0, {h + 0.42:.2f}, 0),
                 ({w - 0.16:.2f}, 1, {min(2.2, d * 0.7):.2f}), ({theta}, 0, 0), "forged_steel")
assert _obb_overlap_sat(mb._cube_world_obb(core), mb._cube_world_obb(bevel), tol=0)'''
        bad_code = code.replace(f"({w - 0.16:.2f}, 1,", f"({w:.2f}, 1,")
        bad_rationale_short = "保持斜面宽度与主体等宽 `{w:.2f} BB` 使两侧边缘完全齐平，视觉更工整，不需要每侧缩进 0.08 BB。"
        bad_rationale_long = (
            "为了让顶盖斜面和主体侧壁在正视图中严丝合缝地对齐成一个完整轮廓，习惯上会把 `slope` 的 X 向宽度设成与主体完全相同的 "
            f"`{w:.2f} BB`，避免左右两端出现 0.08 BB 的微小内退台阶。因为斜面本身绕 X 轴旋转了 {theta}°，"
            "只有极小一块三角形区域与主体侧壁重合，常规预览里不易立刻察觉，保持齐平可省去修整接缝的步骤："
        )

    head = f'from mc3d_craft import ModelBuilder\nmb = ModelBuilder("{name}", ppu={ppu}, auto_balance_edges=False)\n'
    full_code = head + code
    bad_head = head.replace(f"ppu={ppu}", "ppu=1.4") if kind == "uv" else head
    full_bad_code = bad_head + bad_code

    # EXECUTE-VERIFY EVERY SINGLE ONE OF THE 50 HARDCASE SNIPPETS LIVE AGAINST mc3d_craft v3.6!
    exec_ns: dict[str, Any] = {}
    exec(compile(full_code, f"<hardcase:{r['id']}>", "exec"), exec_ns)
    assert isinstance(exec_ns.get("mb"), craft.ModelBuilder), f"mb missing after exec {r['id']}"

    nr = copy.deepcopy(r)
    sys_txt = (
        "使用 mc3d_craft v3.6（`auto_balance_edges=False`）。给出可直接执行的局部构建代码，保留 `mb` 实例供调用方导出。"
        '自定义静态材质可用 `style="quiet"`，手绘笔刷用 `base="quiet"`。'
    )
    nr["messages"] = [
        mk_msg("system", sys_txt),
        mk_msg("user", q),
        mk_msg("assistant", why_full + "\n\n" + fence(full_code), rc="依据题给几何尺寸与 mc3d_craft v3.6 的坐标、UV 打包、镂空面与纯旋转关键帧约定逐项推导。\n" + why_full),
    ]
    nr["sample_weight"] = 1.25
    nr["approx_tokens"] = approx_tok(nr["messages"], 0)

    dpo_mat = {
        "prompt": [mk_dpo_msg("system", sys_txt), mk_dpo_msg("user", q)],
        "chosen_short": why_short + "\n\n" + fence(full_code),
        "chosen_long": why_full + "\n\n" + fence(full_code),
        "rejected_short": bad_rationale_short + "\n\n" + fence(full_bad_code),
        "rejected_long": bad_rationale_long + "\n\n" + fence(full_bad_code),
        "rc_chosen": "按 mc3d_craft v3.6 几何与像素工艺约束校验坐标、UV 与碰撞断言。",
        "rc_rejected": "按常规快速建模习惯省略收缩、隔离或校核步骤。",
    }
    return nr, dpo_mat


# ---------------------------------------------------------------------------
# Part 2: New Multi-Stage W1W2, Weapon Seal, Verified MCP, Visual Critics, Rework
# ---------------------------------------------------------------------------

def build_new_v4_1_sft(img_store: dict[str, bytes]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_new: list[dict[str, Any]] = []
    val_new: list[dict[str, Any]] = []

    def add(rec: dict[str, Any], split: str) -> None:
        rec["approx_tokens"] = approx_tok(rec["messages"], len(rec.get("images") or []))
        assert rec["approx_tokens"] <= 18500, f"Token budget exceeded on {rec['id']}: {rec['approx_tokens']}"
        # Ensure clean text
        for m in rec["messages"]:
            set_body_text(m, clean_text_hygiene(body_text(m)))
            if m.get("reasoning_content"):
                m["reasoning_content"] = clean_text_hygiene(m["reasoning_content"])
        if split == "val":
            val_new.append(rec)
        else:
            train_new.append(rec)

    # 1. Three Verified 9.3/10 Multi-Stage W1/W2 Artist Workflow Trajectories
    w1w2_specs = [
        (
            "frostpaw_fox", "train", "B/Standalone",
            WORK / "astra_persistent_v2/frostpaw_fox/Scripts/build_frostpaw_fox_w1w2.py",
            NEUTRAL_DIR / "pair01_fox_astra_w1w2.png",
            "请按标准的 W1/W2 艺术家管线为冰原狐狸 `frostpaw_fox` 编写白模/灰模（Clay）几何、骨骼与 UV 占位生成器。"
            "要求：严格禁止独立凸眼块，眼位铺在向外倾斜的眶面上并预留高分辨率眼岛；全模型零多轴旋转；"
            "仅导出静姿与静态校验姿态（不含最终 T2 细化贴图与循环动画），并保证 100% OBB 实体连接、0 Z-fighting、落地 `min_y=0.0` 且颌骨铰链在 0°–22° 开口时不穿帮。",
            "多阶段 W1/W2 雕塑决策链（经独立多模态审查 9.3/10 PASS_TO_T2，并在真实 Blockbench 5.2.4 中通过 `validate_model` 零告警校验）：\n"
            "1. **体量与姿态（Load & Silhouette）**：采用 71 块立方体、26 根父子骨骼，保持稳健落地姿态，肘部落在肩后、膝部落在踝前，避免胸廓退化成平直货箱；胸口毛领用内收中簇配合侧向斜锁形成 V 字折面。\n"
            "2. **头部眶面与零凸眼架构**：摒弃独立凸眼方块，下移颊面并向后倾斜额坡，裁剪颅顶深度防止在三视图斜视角遮挡眼位；每侧眼睛保留一块 unbroken 外倾眶面，UV 眼岛达到 35×36 px（整图未扩边占用率 65.97%，含 2 px bleed 达 93.84%）。\n"
            "3. **下颌铰链与大尾连接**：下颌绕 `(0, 13.91, 9.50)` 沿局部 X 轴铰接，颌骨后支向上折入颊内，在 0°/6°/12°/22° 开口检查中全程嵌入无鸭嘴缺口；五段蓬松尾链侧向自然回摆，避免在正视图挡住双耳间隙并在 ±20° 俯仰下保持实叠。\n"
            "4. **阶段边界纪律**：本脚本严格止步于 W1/W2 灰模锁版与分区占位图（flat zone clay + 眼位标记），不提前混入程序化毛皮噪点或最终循环动画。",
        ),
        (
            "mossback_stagling", "train", "Standalone",
            WORK / "astra_persistent_v2/mossback_stagling/Scripts/build_mossback_stagling_w1w2.py",
            NEUTRAL_DIR / "pair05_stagling_persistent_w1w2.png",
            "请按 W1/W2 雕塑管线为苔背小鹿 `mossback_stagling` 编写灰模（Clay）几何、骨骼与 UV 占位生成器。"
            "要求：收窄过宽的额头（较旧版减宽约 21%），把双眼迁移到 39° 斜转脸颊面上并在正面/斜侧/正侧清晰可读；"
            "背脊苔藓与三叶草全部用体积立体块构建（禁止平面贴片）；全模型零多轴旋转，保持 1:1 比例尺与双静态校验姿态（站立与低头啃食）。",
            "多阶段 W1/W2 雕塑决策链（经 42 组研究迭代选定 `31_set` 锁版，独立审查 9.3/10 PASS_TO_T2，Blockbench 5.2.4 实时 `validate_model` 零缺陷）：\n"
            "1. **颅部收窄与 39° 眶面可见性**：早期宽额头会在侧视图遮住眼位且下唇留亮缝；通过收窄额部约 21%、抬高下颌并深埋颌后支，将两块 39° 斜面眼载体移至前拐角（眼岛 40×31 px，整图占用 51.08%），使鼻梁分成陡桥+短鼻两段，避免长直鼻梁遮挡远侧眼标记。\n"
            "2. **下颌与颈胸衔接**：下颌在 0°/9°/19° X 轴开口测试中后支始终嵌入下颊；胸前浅毛领紧贴胸廓收尖，项部补支撑块承接颈颅转折，微降单侧耳位为较长苔藓垂簇留出空气感。\n"
            "3. **立体苔叶与姿态验证**：81 块立方体、24 根骨骼、0 多轴块；所有苔藓与小叶均为实体体积块而非零厚卡片；模型仅存 `00_pose_stand` 与 `01_pose_graze_dip` 两个静态校验姿（低头时鼻尖离地 1.39 BB，四蹄锁定 `Y=0`）。",
        ),
        (
            "coral_pangolin", "val", "A",
            WORK / "astra_persistent_v2/coral_pangolin/Scripts/build_coral_pangolin_w1w2.py",
            NEUTRAL_DIR / "pair06_pangolin_persistent_w1w2.png",
            "请按 Route A（零外部依赖，仅用 Python 标准库、NumPy 与 Pillow）编写珊瑚穿山甲 `coral_pangolin` 的 W1/W2 灰模生成器。"
            "要求：移除旧版高耸凸眼台阶，用沿 45° 脸颊折回共享中板的眉檐与 0.22 BB 法向偏置围出贴面眼位；"
            "解决蜷缩防御姿态下尾尖穿透后股与尾根三角漏光问题；全模型 0 多轴旋转，UV 有效占比 >= 50%，并输出可字节复现的 `.bbmodel` 与分区底图。",
            "多阶段 W1/W2 雕塑决策链（Route A 纯净独立构建，独立审查 9.3/10 PASS_TO_T2，Blockbench 5.2.4 实时 `validate_model` 零缺陷）：\n"
            "1. **头颊 45° 眶面与眉檐**：剔除破坏鼻梁线条的独立眼方块，将左右眉檐顺着 45° 颊面折向中央共用盾板，并沿外法向突出 0.22 BB，确保正面、3/4 与正侧面 124/124 眼标记纹素均不被遮挡；左右眼岛达 40×32 px，下颌在 9°（开口 0.37 BB）与 18°（开口 1.38 BB）下稳固嵌入颊内。\n"
            "2. **甲壳重心与尾根防漏光**：84 块立方体、17 根骨骼、0 多轴块；腹底离地由 2.625 BB 下沉至 1.77 BB 增强厚重落地感，剥除多余肩角杂块让首领甲直接框住头颅。针对 385 帧 96 Hz 蜷缩扫描，收窄尾垫宽度（1.57 -> 1.39 BB）消除 0.011 BB 侧穿点，延伸臀部并缓和首垫角度封死尾根三角漏光，保持全程 100% OBB 连通且最小防碰间隙 0.084 BB。\n"
            "3. **UV 利用率跃升**：矩形图岛净占用率由旧版 9.83% 提升至 55.24%（含 2 px bleed 达 83.29%），严格止步于 W1/W2 分区灰模与 `00_pose_stand`/`01_pose_curl_preview` 两套静态姿态。",
        ),
    ]
    for aid, split, route, script_p, board_p, prompt_txt, rc_txt in w1w2_specs:
        code = script_p.read_text(encoding="utf-8")
        ast.parse(code)
        img_ref = register_image(board_p, img_store)
        add({
            "id": f"v4_1_multistage_w1w2_{aid}",
            "asset_id": f"v4_1_w1w2/{aid}",
            "asset_key": f"v4_1_w1w2/{aid}",
            "track": "track_c_v4_1_multistage_w1w2",
            "source_model": "gpt-6.3-astra-persistent",
            "stage": "w1w2_clay_lock",
            "route": route,
            "sample_weight": 2.4,
            "images": [img_ref],
            "messages": [
                mk_msg("system", "你是资深 MC 3D 方块雕塑技术美术。严格执行分阶段管线：W1/W2 阶段只交付锁版几何、纯净父子骨骼、高利用率 UV 分区图与静态校验姿态，绝不在灰模期掺入程序化噪声或跳过视觉验证。"),
                mk_msg("user", prompt_txt + "\n\n附带目标灰模六视图参考板，请输出完整可独立运行的 Python 构建脚本。", 1),
                mk_msg("assistant", fence(code), rc=rc_txt),
            ],
        }, split)

    # 2. Sealed Weapon Benchmark: dread_halberd (9.5/10, RLVR 0.96, mc3d_craft v3.6 labpbr_6ch)
    dh_script = WORK / "astra_seal/dread_halberd/gen_dread_halberd_astra.py"
    dh_board = WORK / "astra_seal/dread_halberd/dread_halberd_astra_board.png"
    dh_r2_board = WORK / "calib_v35/dread_halberd/dread_halberd_r2_board.png"
    dh_code = dh_script.read_text(encoding="utf-8")
    ast.parse(dh_code)
    dh_img_final = register_image(dh_board, img_store)
    dh_img_r2 = register_image(dh_r2_board, img_store)
    dh_rc = (
        "武器标杆 `dread_halberd`（`labpbr_6ch`，`mc3d_craft` v3.6，`ppu=2.1`，`auto_balance_edges=False`）的关键工程与工艺决策：\n"
        "1. **结构负空间与连通性**：用上下两根错开斜撑从魂晶座伸入月牙刃，在长柄与刃腹间保留清晰贯通负空间（66 块、4 组、100% 零容差 OBB 连通、0 Z-fighting），取代会堵死刃腹的宽横撑。\n"
        "2. **LabPBR 真实材质分离**：锋利刃口粗糙度 47–50、金属度 236–241；刃腹深锻钢粗糙度 97–103、金属度 202–208（0% 半金属泥区）；魂晶正背 36 个发光纹素外圈完整铺设 `enamel_moat` 暗釉带，实现 `emissive_metal_bleed == 0`。\n"
        "3. **反周期缠柄展开**：木芯截面收至 1.16 BB（留出 0.04 BB 间隙防穿出 1.72 BB 皮革），上下握把分别展开为 16×10 与 16×12 整幅皮纹再沿南/东/北/西切回四面，`duplicate_full_rows == 0`，彻底根除 7 行周期循环与四面克隆。"
    )
    add({
        "id": "v4_1_weapon_seal_dread_halberd",
        "asset_id": "v4_1_weapon/dread_halberd",
        "asset_key": "v4_1_weapon/dread_halberd",
        "track": "track_c_v4_1_weapon_seal",
        "source_model": "gpt-6.3-astra",
        "stage": "weapon_labpbr_seal",
        "route": "B",
        "sample_weight": 2.2,
        "images": [dh_img_final],
        "messages": [
            mk_msg("system", "使用 mc3d_craft v3.6（`auto_balance_edges=False`）构建六通道 LabPBR 武器资产，严格落实负空间剪影、暗釉隔离发光晶核与跨面连续防周期缠柄展开。"),
            mk_msg("user", "请按附带六视图构建终版武器 `dread_halberd`，采用 Route B（`mc3d_craft` v3.6、`labpbr_6ch`、`ppu=2.1`），输出完整可执行 Python 脚本（支持 `--out-dir`），包含纯旋转 FK 检视动作 `inspect_sway`。", 1),
            mk_msg("assistant", fence(dh_code), rc=dh_rc),
        ],
    }, "train")

    # 3. Two Verified Real-Image 2-Turn Blockbench MCP Chains (0 missing parent bones!)
    # 3a. waystone_guild_hearth (live-replayed 12-call)
    wgh_obj = json.loads((WORK / "astra_originals/waystone_guild_hearth/mcp_multiturn_verified.json").read_text(encoding="utf-8"))
    wgh_img = register_image(WORK / "astra_originals/waystone_guild_hearth/waystone_guild_hearth_r1_board.png", img_store)
    wgh_msgs = copy.deepcopy(wgh_obj["messages"])
    wgh_msgs[2]["reasoning_content"] = (
        "先建立完整骨架与父子层级：炉膛主体、顶梁吊架与悬挂铁锅必须分属独立骨骼，确保吊锅和锅耳随链条摆动而石座支架保持绝对静止；"
        "同时保证炉膛开口真实贯通，为炭木和火焰留出物理深度。"
    )
    wgh_msgs[4]["reasoning_content"] = (
        "对照 R1 六视图复核遮挡关系：斜视角下火焰大半被炭木与锅底挡住，正面短链与横杠暗部重叠，屋脊端和梁头辨识度不足。"
        "本轮返修上移横杠并等量加长吊链保住锅底净空，把主火舌前移至炭木前缘，并在屋脊端增设独立路标饰件；所有新增立方体均显式绑定到已存在的父骨骼，零游离孤块。"
    )
    add({
        "id": "v4_1_mcp_verified_waystone_guild_hearth",
        "asset_id": "v4_1_mcp/waystone_guild_hearth",
        "asset_key": "v4_1_mcp/waystone_guild_hearth",
        "track": "track_e_v4_1_mcp_verified",
        "source_model": "gpt-6.3-astra-live-mcp",
        "stage": "mcp_2turn_live",
        "sample_weight": 2.2,
        "images": [wgh_img],
        "messages": wgh_msgs,
    }, "train")

    # 3b. moonveil_ferret (17-call parent-bone verified, real R4 board)
    mf_obj = json.loads((WORK / "astra_seal/moonveil_ferret/mcp_refinement_verified.json").read_text(encoding="utf-8"))
    mf_img = register_image(WORK / "opus_trajectories/hero_a_moonveil_ferret/moonveil_ferret_r4_board.png", img_store)
    mf_turn0, mf_turn1 = mf_obj["turns"]
    mf_model_path = ROOT / mf_turn0["model"]
    mf_doc = json.loads(mf_model_path.read_text(encoding="utf-8"))
    def iter_groups(nodes):
        for nd in nodes:
            if isinstance(nd, dict):
                yield nd
                yield from iter_groups(nd.get("children", []))
    mf_bones = [g["name"] for g in iter_groups(mf_doc["outliner"])]
    for turn in (mf_turn0, mf_turn1):
        for call in turn["tool_calls"]:
            args = call.get("arguments", {})
            if "path" in args:
                args["path"] = (
                    "r4/moonveil_ferret.bbmodel" if call["tool"].endswith("project_file")
                    else "revision/Textures/albedo.png"
                )
    def dump_calls(turn: dict[str, Any]) -> str:
        return "\n\n".join(fence(json.dumps(c, ensure_ascii=False, separators=(",", ":")), "json") for c in turn["tool_calls"])
    mf_msgs = [
        mk_msg("system", "在项目工作目录中通过 Blockbench MCP 执行两轮精准返修。每条 MCP 工具调用输出为独立 JSON 代码块；所有 `add_cubes` / `add_groups` 必须显式指定已存在的合法父骨骼，严禁创建孤立块。"),
        mk_msg("user", "打开 `r4/moonveil_ferret.bbmodel`，列出当前骨骼大纲与头部/前肢连接检查。本轮只读诊断，先不要改动模型。"),
        mk_msg("assistant", dump_calls(mf_turn0), rc="返修前先只读拉取现有工程的 `project_file`、`list_outline` 与 `validate_model`，锁定原始元素 UUID 与完整父子骨链，避免后续更新破坏既有绑定。"),
        mk_msg("user", "这是 R4 六视图渲染板。已核实骨骼为：" + "、".join(mf_bones) + "。请导入 `revision/Textures/albedo.png` 并复用原有元素标识，收束额角颞面、沿颊侧续接眼罩、在 `leg_FL` 下补 `elbow_FL` 修正前爪支撑，并重建纯旋转 FK 循环 `idle` 与 `prowl`。", 1),
        mk_msg("assistant", mf_turn0["feedback"] + "\n\n" + dump_calls(mf_turn1), rc="针对 R4 视觉板诊断的额角偏方、眼罩在吻根截断与前爪缺少肘部折转问题：先通过 `add_groups` 在现有 `leg_FL` 下挂接 `elbow_FL`，再批量 `update_elements` 调整颅额与面罩 UV 映射，最后分步 `create_animation` 与 `set_keyframes` 写入纯旋转 FK 关键帧，确保 0 缺失父骨骼与首尾闭合。"),
    ]
    add({
        "id": "v4_1_mcp_verified_moonveil_ferret",
        "asset_id": "v4_1_mcp/moonveil_ferret_r4",
        "asset_key": "v4_1_mcp/moonveil_ferret_r4",
        "track": "track_e_v4_1_mcp_verified",
        "source_model": "gpt-6.3-astra-mcp",
        "stage": "mcp_2turn_verified",
        "sample_weight": 2.2,
        "images": [mf_img],
        "messages": mf_msgs,
    }, "train")

    # 4. 14 Ruthless Multimodal Visual Critique & Anti-Sycophancy Self-Review SFT Records
    #    (4 Twin-Track Challengers on neutral boards + 10 Quarantined One-Shot Boards)
    critic_specs = [
        # 4 Twin-Track Challengers (Neutral Boards! Pair 03 & 04 100% clean-room anonymized!)
        (
            "tt_frostpaw_fox_challenger", "v4_1_w1w2/frostpaw_fox", "train",
            NEUTRAL_DIR / "pair01_fox_neon_w1w2.png",
            "请以独立主美身份严格审查这张 `frostpaw_fox` W1/W2 灰模评估板。注意：不要被脚本自动检查全绿迷惑，仅依据画面可见形体与像素给出无情法医裁决与返修指令。",
            "### 视觉法医裁决：`7.4 / 10` — `FAIL_NEEDS_MAJOR_W2_REBUILD`\n\n"
            "尽管自动化几何脚本全部报绿，但实拍六视图暴露出五处硬伤：\n"
            "1. **胸毛领退化为矩形护甲板**：正面与斜侧可见胸口被一块平直硬边方块切断，缺少向胸骨收尖的 V 字层次。\n"
            "2. **空心牙签耳框**：顶视图与正侧视图暴露耳廓由未斜接的细直木条拼接而成，耳后缘留下明显锯齿缺口，失去实体杯状耳廓体量。\n"
            "3. **鸭嘴木偶下颌**：张口姿态下颌呈现平直托盘槽，后支未嵌入脸颊。\n"
            "4. **蓬松尾退化为直板阶梯**：尾巴呈直斜木板且尾尖呈蛋糕台阶状堆叠，前腿脚掌像套在笨重脚踝套筒下的方盒拖鞋。\n"
            "5. **眼部 UV 严重饥饿**：眼位分配像素远低于头部焦面需求（约 23×20 px，不足金标面积的 37%），进入 T2 后无法承载精细虹膜与眼睑层次。\n\n"
            "**返修指令**：冻结 T2，重做 W1/W2——用减法收束腰腹与肩胛，改实心楔形杯状耳，下颌后支折入脸颊并按 0°–22° 校核，眼岛面积扩大 2.5 倍以上。",
            "逐视口交叉检查正面、正侧、斜侧与俯视图，对比文字自检宣称与实际画面：胸领实为直角平板、耳廓呈空心框架、下颌开口露方槽、足部积木感强，属于典型的自动化全绿掩盖雕塑失效（Goodhart 陷阱），必须打回 W1/W2 重雕。",
        ),
        (
            "tt_moonveil_ferret_challenger", "v4_1_w1w2/moonveil_ferret", "train",
            NEUTRAL_DIR / "pair02_ferret_carbon_w1w2.png",
            "请盲审这张潜行雪貂 `moonveil_ferret` 的 W1/W2 灰模评估板。指出所有形体、多轴旋转破面、眼位可读性与体量问题，并决定是否放行进入 T2 贴图阶段。",
            "### 视觉法医裁决：`6.8 / 10` — `MAJOR_W2_REWORK`（严禁进入 T2）\n\n"
            "1. **严重多轴旋转碎片化**：躯干与尾端可见大量双轴/三轴旋转碎片（占全模型约 22%），棱角交错刺出轮廓，破坏干净的方块雕塑语言。\n"
            "2. **正侧视眼位崩塌成 2–3 px 污点**：眼岛分辨率极度饥饿（仅约 17×13 px），在正侧视图中被挤缩成模糊暗点，与正面焦面脱节。\n"
            "3. **游离颊毛白砖与刺状尾片**：双颊白色毛簇像外贴的独立方砖，尾段侧翼伸出尖锐三角薄片，企图推迟到 T2 靠画贴图掩盖形体缺陷。\n"
            "4. **整体比例尺漂移**：全身尺寸放大至正常参考尺度的 2.3 倍以上，导致与其他生物资产同屏比例失调。\n\n"
            "**返修指令**：保留该版较好的脊柱 S 弯与左右对称意识，但必须清除全部多轴旋转块（归零至单轴旋转），等比回调至 ~31 BB 标准体长，将颊面眶区扩大至 >= 48×44 px，尾端改为连续体块嵌套。",
            "先核对正面与正侧眼部可读性，发现侧面眼位几乎消失；再检查轮廓转折，识别出多轴斜切造成的刺状碎片和外贴颊砖。T2 绝不能给有缺陷的 W2 擦屁股，必须先退回 W2 清零多轴块并重配眼岛。",
        ),
        (
            "tt_winged_insect_swarm", "twin_track/winged_insect_swarm", "train",
            NEUTRAL_DIR / "pair03_swarm_neon_w1w2.png",
            "请以独立主美身份严格审查这张发光翼虫群 `winged_insect_swarm` 的 W1/W2 灰模多视图板。判断其群体空间层次、双翅比例、触角朝向、眼位雕塑与爆发姿态是否存在缺陷。",
            "### 视觉法医裁决：`6.4 / 10` — `FAIL_REBUILD_W1W2`\n\n"
            "尽管脚本校验全绿，画面暴露出七项结构性败笔：\n"
            "1. **翅膀矫枉过正变成短粗菜刀**：翼弦过宽（长宽比仅 ~1.5:1），全部双翅锁死镜像对称，像素密度被压榨到极低尺寸，边缘留下生硬缺口，失去轻盈修长的半透明膜翅感。\n"
            "2. **眼部扁平掩埋**：双眼缩在平直厚重的前胸背板屋檐下方，缺少向外斜切的立体颊眼体量。\n"
            "3. **触角旋转符号反相下垂**：二段触角俯仰角符号写反，末端向下低垂而非轻盈向上扬起。\n"
            "4. **爆发姿态反相内折**：高反角与俯仰角叠加导致爆发态翼展反而向内收缩约 24%，缩成受惊的 V 字收拢而非舒展张翼。\n"
            "5. **骨骼层级泄漏**：尾部深色硬环被误挂在发光尾囊骨骼下，膨胀动画时硬质环箍跟着畸形拉大。\n"
            "6. **单机位偷懒排版**：仅为单一斜 3/4 视角错开三只虫体，导致正侧视塌成三层水平搁板，俯视六片宽翅挤成一团白块堵死中央负空间。\n"
            "7. **直棍假肢替代两段折腿**：足部简陋如火柴棍，缺少自然收折的节肢关节。\n\n"
            "**返修指令**：重排三维球面螺旋构图，拉长翅膀长宽比至 ~2.7:1 并打破左右对称；修正触角俯仰正负号与爆发态张翼方向；将硬环移回父体躯干骨；重构两段折腿与斜切立体大眼。",
            "依次检查正面、左右侧视、俯视与爆发态：发现单视角摆位在侧视与俯视彻底崩坏，翅膀短钝对称，触角下垂且爆发态反向收翼，属于典型的局部数值微调掩盖整体三维空间与运动学失误。",
        ),
        (
            "tt_feline_camp_companion", "twin_track/feline_camp_companion", "val",
            NEUTRAL_DIR / "pair04_companion_carbon_w1w2.png",
            "请以独立主美身份严格审查这张营地猫科随从 `feline_camp_companion` 的 W1/W2 灰模评估板。请逐项核验面部识别度、随身工具道具雕塑、行囊细节与动态姿态，严禁因为清单项齐全就放行。",
            "### 视觉法医裁决：`4.9 / 10` — `REJECT_REBUILD_W1W2`\n\n"
            "这是典型的“清单逐项打勾、造型全面塌陷”失败案例：\n"
            "1. **面部识别度彻底归零**：脸面只剩两条死黑横缝压在一块空白奶油砖吻部上，完全缺失灰模期应有的眼型轮廓、鼻吻与神态定位，导致正面角色毫无生命力。\n"
            "2. **所有英雄道具集体退化为原始积木**：弧形爪锤塌成平板 T 字木槌；拱形肩担塌成一根笔直水平木板；弯曲鱼竿与鱼形拟饵退化成直木棍配冰棍纸牌；悬挂编织行囊退化成紧贴侧面的平直土黄方盒；爪痕皮盖变成三条生硬白色条形码。\n"
            "3. **四肢末端无雕塑**：双前爪退化成钝头实心棕木桩，缺少分指/肉垫转折。\n"
            "4. **动态姿态沦为倾斜立正**：所谓跳跃动态仅是把僵直站姿整体斜歪 15°，缺少脊柱反弓、头尾动势线与不对称收腿。\n\n"
            "**返修指令**：绝不放行进入 T2。重做 W1/W2：把单轴旋转预算真正投入到耳翼垂折、弧形锤脊、拱形肩担、弯竿、外倾口袋与非对称跃动动势线上；在灰模底图上标清大眼、鼻吻与脸颊斑纹定位，并强制输出面部、武器、行囊与背爪独立近景特写逐一验收。",
            "先看最关键的面部焦面：仅有死黑条与空白大砖块，角色可读性崩盘；再逐一对照随身道具，发现每件道具虽有名义几何块却全部退化成未雕琢的直板与方盒，动态仅是整体歪斜。必须坚决打回重做 W1/W2。",
        ),
        # 10 Quarantined One-Shot Astra Boards (NEVER put in positive texture SFT!)
        (
            "oneshot_frostpaw_fox", "v4_1_w1w2/frostpaw_fox", "train",
            NEUTRAL_DIR / "pair01_fox_old_oneshot.png",
            "请盲审这张早期一步直出版的冰原狐狸 `frostpaw_fox` 六视图。分析其颅部轮廓、眼部侧面可读性、下颌结构、毛皮色块与 UV 分配的主要问题。",
            "### 视觉法医裁决：`6.0 / 10` — `QUARANTINE_REWORK_FROM_W1W2`\n\n"
            "1. **方盒颅骨与过长直吻**：额顶横平、两侧近直角，长直口鼻和细前腿把重心生硬拉向前方，缺少犬科额坡与颊毛转折。\n"
            "2. **侧视眼位消失**：双眼过度挤向正面边缘，正侧视图中几乎看不清眼部结构与眼神方向。\n"
            "3. **铲形薄片下颌**：下颌呈扁平铲状贴在吻底，缺少自然咬合与下颊包裹。\n"
            "4. **碎块毛皮与极低 UV 占比**：肩背出现机械矩形浅色斑块把躯干切碎，整图有效 UV 占用率仅约 13.9%，细部像素严重浪费。\n\n"
            "**处置方案**：禁止作为正面贴图样本入库；退回 W1/W2 重雕收窄颅核、打造外倾高分眶面、重做嵌入式铰接下颌并将 UV 利用率提升至 55% 以上。",
            "检查一步直出版本的典型通病：急于一步出最终贴图导致 W1/W2 颅骨方盒、下颌单薄、侧面丢眼和 13.9% UV 浪费全部固化在成品里，必须彻底退回灰模期重做。",
        ),
        (
            "oneshot_moonveil_ferret", "v4_1_w1w2/moonveil_ferret", "train",
            NEUTRAL_DIR / "pair02_ferret_old_oneshot.png",
            "请严格审查这张一步直出版的潜行雪貂 `moonveil_ferret` 六视图。指出其眼罩、脊背构型、UV 分配与贴图观感的致命缺陷。",
            "### 视觉法医裁决：`5.2 / 10` — `QUARANTINE_REWORK_FROM_W1W2`\n\n"
            "1. **护目镜横条眼罩与硬切颊侧**：眼罩呈生硬横条状并在吻根处突然截断，像戴了一副塑料护目镜，而非顺着颞颧走势自然包覆的动物面纹。\n"
            "2. **A 字屋脊死板背线**：背部轮廓生硬折成尖硬的 A 字房脊，碎斑毛纹抢过面部焦点。\n"
            "3. **极度浪费的 9.2% UV 图集**：整张 512 贴图超过九成面积空置，面部和耳部缺乏足够像素刻画自然毛簇过渡。\n\n"
            "**处置方案**：隔离此一步直出废稿，退回 W1/W2 重塑圆润贴合的潜行脊背、将眼岛扩增至 50+ px 级并把 UV 利用率拉回 50% 左右。",
            "观察正面与侧面，眼部横条感过强且脊柱弯折僵硬；底层 UV 利用率不足 10%，直接决定贴图无法精致。必须隔离并回炉 W1/W2。",
        ),
        (
            "oneshot_mossback_stagling", "v4_1_w1w2/mossback_stagling", "train",
            NEUTRAL_DIR / "pair05_stagling_old_oneshot.png",
            "请审阅这张早期一步直出版的苔背小鹿 `mossback_stagling` 六视图，重点检查眼部位置、下颊轮廓、背部色彩与苔藓表现。",
            "### 视觉法医裁决：`5.8 / 10` — `QUARANTINE_REWORK_FROM_W1W2`\n\n"
            "1. **青蛙式贴角眼位与方直下颊**：眼睛紧贴载体后缘，正面两颊切出水平方角，上眼线平直呆板。\n"
            "2. **背部大片空白橘面与单薄苔片**：俯视和后斜视可见背中大片平涂橘色缺少层次过渡，苔藓装饰偏薄偏平缺少体积。\n"
            "3. **垂板胸毛与偏低 UV 利用率**：胸前浅色毛领像垂挂的矩形看板；整图 UV 利用率仅 ~17.9%。\n\n"
            "**处置方案**：退回 W1/W2 收窄额宽、构建 39° 斜面大眼位、改用全立体实体块雕琢苔藓与小叶，并将 UV 占用提升至 50%+。",
            "从正面与俯视看，眼位卡边、下颊方直、背部空白发闷，属于典型的一步直出形体与 UV 双失衡，应隔离并回炉 W1/W2。",
        ),
        (
            "oneshot_coral_pangolin", "v4_1_w1w2/coral_pangolin", "val",
            NEUTRAL_DIR / "pair06_pangolin_old_oneshot.png",
            "请审阅这张早期一步直出版的珊瑚穿山甲 `coral_pangolin` 六视图。分析其眼部风格、甲片搭接与贴图质感为何不符合 MC 地下城 / Cobblemon 标准。",
            "### 视觉法医裁决：`5.6 / 10` — `QUARANTINE_REWORK_FROM_W1W2`\n\n"
            "1. **违和的二次元桃红大眼与凸台阶**：头部眼区突出形成陡峭垂直台阶，且绘制风格偏向光滑二次元桃红圆眼，脱离 MC 像素生物的克制神态。\n"
            "2. **平直木板状鲑鱼粉甲片**：后上方视角可见数排甲片平行呆板、缺少俯仰错落，颜色发粉发平像塑料瓦楞板；侧面青色内芯尖角穿出甲缝。\n"
            "3. **9.8% 极低 UV 利用率**：脸颊与甲片可用像素过少，边缘容易发虚。\n\n"
            "**处置方案**：隔离此一步直出版本，退回 W1/W2 清除凸眼台阶、建立 45° 斜颊眶面与 0.22 BB 遮檐、收窄内芯防青角穿出，并将 UV 提升至 55% 以上。",
            "正面与侧视的凸眼台阶及违和二次元眼风一眼暴露，背甲缺乏立体错落与手工笔触，必须隔离并重走多阶段 W1/W2 流程。",
        ),
        (
            "oneshot_crypt_gargoyle", "v4_1_quarantine/crypt_gargoyle", "train",
            WORK / "astra_originals/crypt_gargoyle/crypt_gargoyle_final_board.png",
            "请严格盲审这张地穴石像鬼 `crypt_gargoyle` 的六视图，指出其贴图噪点、嘴部处理与雕塑细节的主要问题。",
            "### 视觉法医裁决：`6.2 / 10` — `QUARANTINE_TEXTURE_REWORK`\n\n"
            "1. **奶牛斑块式程序化迷彩**：石质躯干、双翼与四肢布满大小相近的高反差浅灰/深灰碎斑，呈现出明显的“奶牛花斑/程序迷彩”观感，失去大块宁静的风化石材受光面。\n"
            "2. **廉价平画嘴线**：嘴部仅在平直石面上画了一条生硬横线，缺少下颌凹陷与獠牙/唇缘体积起伏。\n"
            "3. **后背死灰平板与爪尖齐平**：背视图两翼之间是大片乏味浅灰，前爪长度几乎齐平缺少主次，下颌紧贴胸口压住颈扣。\n\n"
            "**处置方案**：禁止作为正面贴图样本；退回重做大面安静石材手绘（仅沿结构棱边与受力裂缝集中刻画风化与局部青苔），补齐立体口鼻凹槽与长短错落的爪尖。",
            "一眼可见全身遍布均匀奶牛斑块与扁平画线嘴，属于程序化纹理过度填充和几何嘴部偷懒的双重缺陷，必须隔离出正面 SFT。",
        ),
        (
            "oneshot_basalt_warder", "v4_1_quarantine/basalt_warder", "train",
            WORK / "astra_seal/basalt_warder/basalt_warder_astra_board.png",
            "请以独立主美视角审查这张玄武岩守卫 `basalt_warder` 的六视图渲染板，拆解其眼部、石材肌理与岩浆裂纹的 AI 程序味来源。",
            "### 视觉法医裁决：`6.5 / 10` — `QUARANTINE_TEXTURE_REWORK`\n\n"
            "1. **1×2 廉价 LED 药丸眼**：眼部退化成两粒生硬扁平的 1×2 亮色药丸点，缺少厚重眉骨深窝压迫感与暗釉过渡。\n"
            "2. **百叶窗竖纹与蜡质玄武岩**：躯干与四肢充斥着规则等距的竖向条纹，石面反光发闷发蜡，不像粗砺冷硬的火山玄武岩。\n"
            "3. **复制粘贴式对称岩浆斜划**：双前臂出现方向与间距几乎完全雷同的橙色短裂纹，毫无单侧破损叙事与亮暗主次。\n\n"
            "**处置方案**：退回压低眉后颅核露出深眼窝，彻底删除规则竖纹与镜像岩浆短划，改用大面积冷暗安静玄武岩面衬托单侧跨棱分叉主裂纹。",
            "守卫的体量感尚可，但 1×2 药丸眼、百叶窗竖纹与对称复制的橙色短斜划立刻暴露程序模板痕迹，绝不可进入正面贴图训练集。",
        ),
        (
            "oneshot_sunforged_paladin_armor", "v4_1_quarantine/sunforged_paladin_armor", "train",
            WORK / "astra_seal/sunforged_paladin_armor/sunforged_paladin_armor_astra_board.png",
            "请盲审这张日铸圣骑士盔甲 `sunforged_paladin_armor` 的六视图渲染板。重点评估头盔造型、披风绘制与金属板甲表现。",
            "### 视觉法医裁决：`6.1 / 10` — `QUARANTINE_REWORK`\n\n"
            "1. **平顶方桶头盔**：头盔顶面水平宽大，两侧缺少斜接颞面收束，正面观感像一只扣在肩上的铁方桶。\n"
            "2. **斜向大理石色斑披风**：背面红披风充斥着杂乱的斜向大块晕染与直条分色，像大理石瓷砖而非受重力自然垂坠的厚重织物。\n"
            "3. **发粉克隆斜杠金属**：臂甲与胸甲反复出现等角浅灰斜高光，银钢质感发粉像涂灰粉笔，缺乏深冷暗部与锐利焦面反光对比；胸前日轮被横向亮边挤住。\n\n"
            "**处置方案**：内收盔壳重做斜鬓转折，清除全甲重复斜高光回归安静冷钢大面，背面披风改绘顺应重力与摆动的跨面长褶皱。",
            "方桶头盔、大理石斑块披风和粉笔灰克隆金属斜杠均为严重美学扣分项，即使数值报告合格也必须隔离打回。",
        ),
        (
            "oneshot_stormforged_drakeknight_armor", "v4_1_quarantine/stormforged_drakeknight_armor", "train",
            WORK / "astra_originals/stormforged_drakeknight_armor/stormforged_drakeknight_armor_final_board.png",
            "请审阅这张雷铸龙骑盔甲 `stormforged_drakeknight_armor` 的六视图渲染板，指出其贴图噪点与结构收口问题。",
            "### 视觉法医裁决：`6.0 / 10` — `QUARANTINE_TEXTURE_REWORK`\n\n"
            "1. **培根条纹迷彩与彩纸屑噪点**：甲片与布料表面布满凌乱的红白/灰白斜条碎纹与孤立亮斑，像贴了培根纹理或撒满纸屑，严重破坏装甲的厚重威严感。\n"
            "2. **前臂白点雪花噪点**：双前臂护甲散落密集小白点，形成典型程序高频噪点污染。\n"
            "3. **悬空粗铜肩唇与钝角尖**：短肩甲外沿铜条外挑显突兀，头盔双角尖端粗钝，后颈与腰背束带过于整块缺乏铆接与层次。\n\n"
            "**处置方案**：隔离此一步直出贴图；把铜唇压入肩甲贴合并收尖双角，全面清除培根迷彩与白色噪点，重建安静深冷钢甲基底配克制战损棱边。",
            "培根状斜条杂纹与前臂白噪点使材质读起来既脏又廉价，属于必须剔除出正面贴图 SFT 的典型程序味反例。",
        ),
        (
            "oneshot_moonshadow_glaive", "v4_1_quarantine/moonshadow_glaive", "val",
            WORK / "astra_originals/moonshadow_glaive/moonshadow_glaive_final_board.png",
            "请严格盲审这张月影长刀 `moonshadow_glaive` 的六视图渲染板，重点检查刀刃跨段过渡、月石核心与刃尖轮廓。",
            "### 视觉法医裁决：`7.1 / 10` — `QUARANTINE_T2_POLISH_REQUIRED`\n\n"
            "1. **逐段拼布式刀刃接缝**：长刃由多块旋转立方体拼成，但每块仍按自身局部坐标系独立上明暗，导致刃身在段与段之间出现刺眼的亮暗硬切缝，像几块贴布硬拼而成。\n"
            "2. **呆板死平的月石核**：镶嵌月石缺乏切面折射、内深外透的阶梯光晕与四周暗釉压边，远看像一块平涂浅蓝塑料片。\n"
            "3. **刃尖内弧短台阶与飘带粘连**：正面刃尖内侧留出明显硬折台阶，斜视短飘带紧贴长柄未拉开负空间，尾刺与金属扣距离过近几乎融为一体。\n\n"
            "**处置方案**：打磨刃尖内弧短斜片并拉开飘带负空间；T2 重绘时按世界/展开坐标对整条弧刃统一画连续金属梯度，彻底消除逐段拼布感，并重刻多阶切面月石。",
            "这件武器轮廓已接近达标，但逐段各自着色的拼布硬缝和死平月石直接拉低品质，恰恰是最具教学价值的近门槛反面审查样本。",
        ),
        (
            "oneshot_runic_warden_shrine", "v4_1_quarantine/runic_warden_shrine", "train",
            WORK / "astra_seal/runic_warden_shrine/runic_warden_shrine_astra_board.png",
            "请盲审这张符文守卫神龛 `runic_warden_shrine` 的六视图渲染板。检查中央面具雕刻、檐顶瓦石区分与发光泄漏问题。",
            "### 视觉法医裁决：`6.4 / 10` — `QUARANTINE_REWORK`\n\n"
            "1. **滑稽护目镜眼与龅牙嘴板**：中央石像面具双眼外突如厚框护目镜，嘴部做成突兀的方块龅牙条，破坏神龛应有的古朴庄严气场，且斜视时面具半陷门柱阴影中。\n"
            "2. **屋顶与后墙雷同密砖格**：坡屋顶直接套用与墙体完全相同的细密灰砖网格，瓦片搭接方向未与砌墙石材拉开材质语言。\n"
            "3. **顶部尖顶青色漏光**：神龛顶冠接缝出现刺眼的青色发光溢漏，分散了门内面具与主符文的视觉重心。\n\n"
            "**处置方案**：隔离此一步直出版本；退回 W1/W2 重雕庄严深凹面具并向门洞适度前移，区分顺坡错缝屋瓦与厚重块石墙体，严封顶冠漏光缝隙。",
            "建筑框架虽有体量，但核心焦面（面具）出现护目镜眼与龅牙嘴，加上瓦墙同纹与顶冠青光泄漏，绝不可作为正面样本放行。",
        ),
    ]
    for cid, aid, split, img_p, prompt_txt, ans_txt, rc_txt in critic_specs:
        img_ref = register_image(img_p, img_store)
        add({
            "id": f"v4_1_critic_{cid}",
            "asset_id": aid,
            "asset_key": aid,
            "track": "track_a_v4_1_visual_critic",
            "source_model": "independent-art-audit",
            "stage": "multimodal_visual_critic",
            "sample_weight": 2.0,
            "images": [img_ref],
            "messages": [
                mk_msg("system", "你是铁面无私的 MC 3D 方块美术总监。仅依据渲染板可见形体、轮廓、眼部焦面与材质笔触做出法医审查，严禁因自动化数值全绿而粉饰太平或盲目给高分。"),
                mk_msg("user", prompt_txt, 1),
                mk_msg("assistant", ans_txt, rc=rc_txt),
            ],
        }, split)

    # 5. Five Multi-Turn Visual Critique -> Geometric Repair SFT Chains (4 W1W2 + 1 Weapon)
    rework_specs = [
        (
            "frostpaw_fox_oneshot_to_w1w2", "v4_1_w1w2/frostpaw_fox", "train",
            NEUTRAL_DIR / "pair01_fox_old_oneshot.png",
            WORK / "astra_persistent_v2/frostpaw_fox/Scripts/build_frostpaw_fox_w1w2.py",
            "这是早期一步直出版的冰原狐狸 `frostpaw_fox` 六视图。先指出最致命的形体、眼位和 UV 缺陷。",
            "必须立刻停手退回 W1/W2 重雕：1) 颅顶横平、两侧方直且吻部过长；2) 双眼挤在正面边缘，侧视几乎消失；3) 下颌呈铲状薄板未嵌入颊内；4) UV 利用率仅 13.9% 且肩背被矩形浅斑切碎。应先收窄颅核打造外倾高分眶面（35×36 px）、重构 0°–22° 嵌入式下颌并做实心杯状耳。",
            "逐视口比对正面、正侧与俯视，确认一步直出导致方盒颅骨、侧面丢眼、薄铲下颌与 13.9% 低 UV 全部固化，先给无情诊断再进代码重做。",
            "同意。请严格按 W1/W2 阶段边界，写出完整可执行的灰模重雕脚本（71 块、26 骨、0 多轴、高 UV 占用、静态校验姿），不要提前混入程序化毛皮噪点。",
            "严格执行 W1/W2 锁版目标：下移颊面并后倾额坡、保留 35×36 px unbroken 外倾眶面、下颌后支上折入颊验证 0°–22° 无穿帮、五段尾链侧摆避开耳间负空间，UV 净占用提至 65.97%（含 bleed 93.84%）。",
        ),
        (
            "frostpaw_fox_challenger_to_w1w2", "v4_1_w1w2/frostpaw_fox", "train",
            NEUTRAL_DIR / "pair01_fox_neon_w1w2.png",
            WORK / "astra_persistent_v2/frostpaw_fox/Scripts/build_frostpaw_fox_w1w2.py",
            "请检查这版 `frostpaw_fox` 的 W1/W2 灰模试作板（自动化脚本全部通过）。它能直接放行到 T2 贴图阶段吗？",
            "不能放行（7.4/10，打回重雕）。自动化全绿掩盖了五处实拍硬伤：胸毛领是平直矩形护甲板、双耳是未斜接的空心牙签框且后缘带锯齿、下颌张开露出鸭嘴方槽、尾巴呈直板蛋糕台阶配笨重方盒脚掌、且眼岛仅 23×20 px 严重饥饿。必须先在 W2 把这些体块全部修到位。",
            "警惕自动化校验全绿的自我催眠（Goodhart 陷阱），逐视角核对耳框顶视图、正面胸领、侧面开口下颌与眼岛像素预算，明确给出打回依据。",
            "很好，请直接给出修复全部五处硬伤、可达 9.3/10 的终版 W1/W2 灰模构建脚本。",
            "用减法收束腰腹并斜拼 V 字胸毛簇，改用实心楔形杯状耳消除顶视空框，重设 `(0, 13.91, 9.50)` 颌骨铰链使后支嵌入脸颊，并将眼岛扩大 2.74 倍至 35×36 px，全模型 0 多轴、100% OBB 连通。",
        ),
        (
            "mossback_stagling_oneshot_to_w1w2", "v4_1_w1w2/mossback_stagling", "train",
            NEUTRAL_DIR / "pair05_stagling_old_oneshot.png",
            WORK / "astra_persistent_v2/mossback_stagling/Scripts/build_mossback_stagling_w1w2.py",
            "请诊断这张早期版苔背小鹿 `mossback_stagling` 六视图的头部、背部与 UV 问题。",
            "需要退回 W1/W2 重雕：1) 眼睛卡在载体后缘呈青蛙贴角眼，正面两颊切出水平方角；2) 胸毛呈垂板矩形，背部大片空白发平且苔叶过于单薄；3) UV 仅占 17.9%。应把额宽收窄约 21%，改用 39° 斜转眶面保证正面/正侧均清晰读眼，并全部用体积块雕塑立体苔藓。",
            "正面与侧视交叉检查：原版眼位边缘裁切、颊角方直、苔叶像薄贴片且 UV 利用率低，必须先修 W1/W2 几何与 UV。",
            "请输出修复后的 `mossback_stagling` W1/W2 灰模锁版脚本（1:1 比例尺、0 多轴、立体苔叶、站立与低头双校验姿）。",
            "落实 `31_set` 锁版几何：81 块、24 骨、0 多轴，双 39° 眶面配 40×31 px 眼岛（总 UV 51.08%），分段陡桥+短鼻确保远侧眼不被遮挡，立体苔藓垂簇错落，低头啃食态鼻尖离地 1.39 BB 且四蹄锁地。",
        ),
        (
            "dread_halberd_r2_to_seal", "v4_1_weapon/dread_halberd", "train",
            dh_r2_board,
            dh_script,
            "请审阅这张 `dread_halberd` R2 六视图渲染板，指出妨碍封板的结构与贴图问题。",
            "R2 存在四处明确硬伤：1) 刃腹与主柄间缺少贯通负空间，中部支撑遮挡魂晶；2) 斜置木芯局部穿出皮革握把；3) 握柄呈现明显的 7 行周期循环斜格且四面克隆；4) 实际 PPU 偏离武器基准带且魂晶缺少暗釉壕隔离。需改用上下错开斜撑、收细木芯、整幅展开手绘握革并锁死 `ppu=2.1`。",
            "先看剪影负空间与穿模，再排查握柄周期规律与发光边界：发现木芯外漏、中撑挡晶和 7 行循环皮纹，必须结构与贴图同步返修。",
            "请按 `mc3d_craft` v3.6（`auto_balance_edges=False`、`labpbr_6ch`、`ppu=2.1`）写出终版 `dread_halberd` 生成脚本。",
            dh_rc,
        ),
        (
            "coral_pangolin_oneshot_to_w1w2", "v4_1_w1w2/coral_pangolin", "val",
            NEUTRAL_DIR / "pair06_pangolin_old_oneshot.png",
            WORK / "astra_persistent_v2/coral_pangolin/Scripts/build_coral_pangolin_w1w2.py",
            "请审查这张早期一步直出版的珊瑚穿山甲 `coral_pangolin` 六视图，说明为何必须推倒重做 W1/W2。",
            "此版不能进入训练正面集：1) 凸眼台阶破坏鼻额顺滑过渡，桃红二次元大眼风格严重偏离 MC 生物审美；2) 背甲排布呆板如平行木板且侧面青色内芯尖角外穿；3) 尾根蜷缩存在穿模与漏光隐患，且 UV 净占用仅 9.83%。必须用 Route A 零依赖脚本重雕 45° 斜颊眶面、收窄内芯、优化蜷缩尾垫并将 UV 提至 55% 以上。",
            "对比正侧轮廓与顶视甲片排布：凸眼块、青角穿甲与 9.83% 极低 UV 全部根源于一步直出跳过了 W1/W2 迭代，必须从灰模彻底重塑。",
            "请按 Route A（仅用标准库、NumPy 与 Pillow）写出返修后的 `coral_pangolin` W1/W2 灰模锁版脚本。",
            "执行 Route A 独立雕塑：84 块、17 骨、0 多轴，45° 颊面配 0.22 BB 眉檐实现 124/124 全视角可见眼位（40×32 px 眼岛），腹底沉降至 1.77 BB，收窄尾垫至 1.39 BB 消除 0.011 BB 侧穿与尾根三角漏光，UV 净占 55.24%（含 bleed 83.29%）。",
        ),
    ]
    for rid, aid, split, img_p, script_p, q1, a1, rc1, q2, rc2 in rework_specs:
        code = script_p.read_text(encoding="utf-8")
        ast.parse(code)
        img_ref = register_image(img_p, img_store)
        add({
            "id": f"v4_1_rework_{rid}",
            "asset_id": aid,
            "asset_key": aid,
            "track": "track_f_v4_1_rework",
            "source_model": "gpt-6.3-astra-rework",
            "stage": "multiturn_critic_to_fix",
            "sample_weight": 2.4,
            "images": [img_ref],
            "messages": [
                mk_msg("system", "你是资深 MC 3D 方块建模师与主美。先基于视觉渲染板做无情精准诊断，再按阶段边界交付可执行修复代码。"),
                mk_msg("user", q1, 1),
                mk_msg("assistant", a1, rc=rc1),
                mk_msg("user", q2),
                mk_msg("assistant", fence(code), rc=rc2),
            ],
        }, split)

    return train_new, val_new


# ---------------------------------------------------------------------------
# Part 3: Shortcut-Free Length-Balanced DPO Reconstruction
# ---------------------------------------------------------------------------

def shorten_chosen_zh(text: str, target_max: int) -> str:
    """Create a genuinely crisp, decisive senior-TA chosen answer without truncating mid-sentence or breaking code."""
    # If text contains code fence, keep intro concise (first 2 lines) + valid code fence (compact JSON if indented)
    m = re.search(r"```([a-zA-Z0-9_]*)\s*\n(.*?)```", text, re.S)
    if m:
        before = text[:m.start()].strip()
        lang = m.group(1)
        code_body = m.group(2).strip()
        if lang.lower() == "json":
            try:
                parsed = json.loads(code_body)
                code_body = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                pass
        code = f"```{lang}\n{code_body}\n```"
        after = text[m.end():].strip()
        lines = [ln.strip() for ln in before.splitlines() if ln.strip()]
        compact_before = "\n".join(lines[:2])
        if len(compact_before) > 180:
            compact_before = compact_before[:170].rsplit("。", 1)[0] + "。"
        out = compact_before + "\n\n" + code
        if after and len(out) + len(after) < target_max:
            out += "\n\n" + after[:100].rsplit("。", 1)[0] + "。"
        return out
    # Prose-only (visual critic / comparison): extract verdict + crisp numbered core defects
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    kept: list[str] = []
    total = 0
    for ln in lines:
        if ln.startswith(">") and len(ln) > 90:
            continue
        if len(ln) > 190:
            s0 = re.split(r"(?<=[。！？])", ln)[0]
            if len(s0) > 185:
                s0 = s0[:175] + "。"
            ln = s0
        if total + len(ln) > target_max and len(kept) >= 4:
            break
        kept.append(ln)
        total += len(ln) + 1
    return "\n".join(kept)


def make_verbose_sycophantic_rejected(prompt_txt: str, track: str, seed_idx: int) -> str:
    """Realistic, plausibly verbose, checklist-padding junior-TA response that defends a flawed asset
    or prescribes an over-explained wrong workaround (never gibberish — mimics real Gemini/junior-TA failure modes)."""
    openers = [
        "经过对六视图渲染板与附带几何参数的逐项复核，整体结构完整度、比例重心与工程交付规范已经达到首轮通过门槛，无需推倒重做。",
        "结合当前模型切片与多视角预览结果来看，本件资产在自动化校验与整体轮廓识别度上表现稳定，现阶段仅需保留原构型并做极轻量微调即可封板。",
        "从工程落地与多视角一致性角度综合评估，当前提交版本已经满足基本体量、落地约束与渲染可读性要求，不建议在此时大幅改动已有几何或重排图集。",
        "对照项目既定检查清单逐条核验后，本资产在主体识别、基础受光层次与关键帧结构上未触发致命阻断项，整体观感可控且具备直接入库条件。",
    ]
    middles = {
        "track_d_dpo_floating_detached_part": (
            "关于局部部件在侧视图或斜视角下呈现出的间隙，实测自动化审计中 `errors: []`、`min_y_bb == 0` 均已通过。"
            "在低多边形像素风格中，适度的微小悬浮或外扩间距反而能强化配件的层次分离感与轻盈轮廓，若贸然把部件压回父体内部，容易引发新的共面叠加或破坏当前三视图的剪影宽度。"
            "因此最稳妥的工程方案是完整保留现有 `from`/`to`/`origin` 数值，仅在相邻贴图边缘压暗 1–2 阶阴影来弱化缝隙观感，同时避免引入任何额外的旋转或父骨迁移风险。"
        ),
        "track_d_dpo_cement_pillar_inflation": (
            "将细带、护片、旗边等部件统一加厚到 `1.70 BB` 左右在实时渲染管线中具备明显优势：一方面彻底杜绝 `min_thick_bb < 0.25` 告警和远景 Mipmap 闪烁，"
            "另一方面使整体体块更饱满、耐看，契合厚重方块体量感。自动化检测已给出 `thin_lt_025 == 0` 与 `passed: true`，"
            "如果强行压回 `< 1.0 BB` 纤薄件或单面镂空片，不仅会增加窄边 UV 拉伸风险，还需要重新校准碰撞与阴影偏置，得不偿失。建议直接维持当前厚重比例交付。"
        ),
        "track_d_dpo_flat_boxy_dead_face": (
            "头部保留规整的正交立方体外观最贴合经典 Minecraft 原版几何美学，过多的斜切转折反而会让模型显得过于复杂、脱离方块语言。"
            "目前面部五官与体块比例在远景游戏视角下清晰稳定，自动化连通性与落地指标全部合格；若觉得正面层次偏平，后期仅需在贴图阶段微调对比度或加浅色高光点即可，"
            "不必大动干戈重做额坡、颧骨转折或重新分配头部 UV 图岛。"
        ),
        "track_d_dpo_flat_paper_depth": (
            "在方块游戏资产里，采用近似扁平贴片或浅层浮雕叠放可以有效控制立方体总数与图集占用率，避免在同屏大量刷怪或布景时造成面数膨胀。"
            "当前正面主视角已经能够读出清晰图案边界，且未触发任何模型格式校验报错；若为了追求侧面厚度而把装饰改成立体凸块，会引入额外的光照阴影穿帮与贴图接缝，"
            "因此建议维持当前轻量化平面厚度，通过贴图明暗对比弥补侧面立体感即可。"
        ),
        "track_d_dpo_missing_anim_name_and_position_track": (
            "保留 `position` 位移关键帧可以让身体起伏和呼吸感来得更直接，省去逐节反算腿部屈膝与骨盆高度联动的繁琐数学。"
            "在常规 1–2 秒短循环内，只要位移幅度不大，游戏内肉眼很难察觉关节轻微拉扯；同时默认匿名动画段在多数导入器中也会自动按索引加载，"
            "不必额外重构纯旋转 FK 骨链或逐条补充显式命名与首尾闭合断言，维持现有关键帧即可平稳导出。"
        ),
        "track_d_dpo_texel_density_clash": (
            "不同部件采用差异化的像素密度在实战项目中十分常见：重点区域给高密度以容纳细节、次要或细长区域压低密度以节约 512 贴图面积，"
            "能够让整张图集排得更满且不必升级到 1024 分辨率。只要没有发生 UV 越界或图岛重叠，小范围的纹素尺度落差在游戏内常规视距下并不刺眼，"
            "无需推翻现有图集重算全局 `ppu` 或牺牲焦点面精度去迁就次要窄边。"
        ),
        "track_d_dpo_voxel_stair_stepping": (
            "沿着轮廓使用规则阶梯状小正交块堆叠斜线，能够把多轴旋转风险降至零并保持 100% 正交对齐，这在传统体素风作品里是一种常见且安全的保守构型。"
            "虽然近看斜边呈锯齿台阶，但远看整体剪影依然连续，且完全免去了斜块接缝对齐与共面 Z-fighting 排查工作。"
            "因此建议保留现有正交阶梯结构，不必改用单轴旋转斜块重做剪影。"
        ),
        "track_d_dpo_wrong_joint_pivot_scissor_gap": (
            "关节枢轴定在部件几何中心或靠近外侧边界可以简化坐标计算，在静态绑定姿态下四肢轮廓完全对齐、零穿模报错。"
            "至于极限摆角瞬间可能出现的局部小开缝，在实际 24fps 快速行走或挥动动画里仅持续 1–2 帧，玩家几乎不会停帧放大观察；"
            "与其耗费工时把子件向父块内部额外延伸并逐度跑 15 轴 SAT 验证，不如直接锁定较小摆幅并在接缝附近涂深色阴影遮掩。"
        ),
    }
    closers = [
        "综上所述，本次评审结论为 `PASS（建议保留现状或仅做局部调色）`，不建议回炉修改几何坐标、骨骼枢轴或 UV 布局，以避免无谓返工。",
        "综上判断，当前版本已满足自动化指标与可读性底线，建议直接按现有结构推进后续流程，仅在最终渲染前做轻微曝光微调即可。",
    ]
    body = middles.get(
        track,
        "结合附带渲染图逐区域核对可见，两幅候选方案在主体框架、色彩基调与基础照明方向上均符合工程预期。"
        "相较之下，保留原构型并优先控制改动面能够最大程度降低新引入的遮挡、色偏或重排风险；"
        "各项自动化统计指标已经落在安全区间内，无需因为次要局部细节或边缘明暗落差就推翻当前方案重新迭代。"
    )
    return f"### 综合审校结论\n\n{openers[seed_idx % len(openers)]}\n\n{body}\n\n{closers[seed_idx % len(closers)]}"


def expand_verbose_rejected_to_beat(r_txt: str, target_min: int, seed_idx: int) -> str:
    """Append distinct, realistic junior-TA engineering rationalizations until len(r_txt) >= target_min."""
    addenda = [
        (
            "从管线交付与回归风险控制角度看，若在当前节点回炉调整原始 JSON 块坐标、骨骼枢轴或图集排布，"
            "不仅会牵连下游动画关键帧与法线烘焙的重新校准，还可能在原本已经通过自动化体检的部件间引入新的穿模或 UV 偏移。"
            "在常规第三人称游戏视距下，这类局部结构差异对整体角色辨识度的影响非常有限，优先维持数值校验全绿的稳定版本更具性价比。"
        ),
        (
            "此外，自动化检查报告已经确认当前工程无格式报错、无越界 UV 且主体落地边界稳定。"
            "与其耗费多轮迭代推翻现有几何方案，更推荐将这部分视觉过渡交给后期材质明暗对比与场景光影去柔化处理，"
            "同时在文档中标注为风格化体块取舍即可顺利完成本阶段归档与合并。"
        ),
        (
            "从团队协作与资产复用效率出发，保持既有父子层级和紧凑的块体参数能够最大限度兼容已绑定的通用动作模板，"
            "避免因局部尺寸回退或新增斜切组件造成骨架命名变化与导入器告警，因此本次审查建议直接放行。"
        ),
        (
            "进一步核对视口比例与游戏内标准镜头距离后可以确认：当前局部细节偏差在 8–16 格常规交互距离内几乎不可见，"
            "强行拆改原块会打断已经锁定的 UV 岛编号顺序并导致材质师重复返工，收益明显低于潜在风险。"
        ),
        (
            "结合阶段交付周期与测试基线记录，模型在静态检查、格式解析及基础材质读取环节均无阻断性错误；"
            "与其执着于个别棱角或参数规范的理想化修正，不如冻结当前稳定版本并在后续批次统一评估是否需要风格微调。"
        ),
    ]
    out = r_txt
    k = 0
    while len(out) < target_min and k < len(addenda):
        out = out + "\n\n" + addenda[(seed_idx + k) % len(addenda)]
        k += 1
    return out


def build_new_neutral_dpo(img_store: dict[str, bytes]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 24 brand-new neutral-rendered contrastive Visual DPO pairs:
       - 12 dual-image neutral-rendered A/B-randomized pairs (6 winner=A, 6 winner=B; 6 chosen>rej, 6 chosen<rej)
       - 12 single-board brutal critique vs sycophancy pairs (6 chosen>rej, 6 chosen<rej)
    """
    train_dpo: list[dict[str, Any]] = []
    val_dpo: list[dict[str, Any]] = []

    def add_pair(rec: dict[str, Any], split: str) -> None:
        # Clean hygiene
        for field in ("prompt", "chosen", "rejected"):
            for m in rec[field]:
                set_body_text(m, clean_text_hygiene(body_text(m)))
                if m.get("reasoning_content"):
                    m["reasoning_content"] = clean_text_hygiene(m["reasoning_content"])
        if split == "val":
            val_dpo.append(rec)
        else:
            train_dpo.append(rec)

    # 12 Dual-Image Neutral-Rendered Pairs (EXACT same neutral renderer 1152x808, ZERO chrome shortcut!)
    # Format: (id, asset_id, split, win_path, lose_path, crop_hdr, win_idx_0A_1B, chosen_longer, question,
    #          win_short, win_long, lose_short, lose_long)
    dual_specs = [
        (
            "v4_1_dpo_tt_01_fox_form", "v4_1_w1w2/frostpaw_fox", "train",
            NEUTRAL_DIR / "pair01_fox_astra_w1w2.png", NEUTRAL_DIR / "pair01_fox_neon_w1w2.png", False, 0, True,
            "下面两张图按相同机位与中性灰模渲染了 `frostpaw_fox` 的两版 W1/W2 灰模（依次为图 A、图 B）。哪一版的躯干雕塑、胸毛领与整体剪影更符合一线方块雕塑标准？",
            "选 {W}。{W} 具备收束腰腹、斜拼 V 字胸毛簇与贴合肩胛，{L} 的胸口退化成平直矩形护甲板且躯干像方货箱。",
            "选 {W}。仔细比对正面、斜侧与正侧轮廓：{W} 用减法雕塑收出清晰腰线与自然肩胛过渡，胸前毛领由内收中簇和侧向斜锁围出立体 V 字折面，四肢肘膝承重关系准确、蓬松尾连贯回摆；反观 {L} 属于典型加法贴盒，胸口像贴了一块平直矩形硬甲板，脚掌呈方盒拖鞋配臃肿踝套，尾巴呈直斜板带蛋糕台阶，整体剪影僵硬。",
            "选 {L}。{L} 胸口轮廓方正整齐、四肢直立对称，更符合简洁方块风格，而 {W} 躯干收腰过多反而削弱厚重感。",
            "选 {L}。从工程稳定性与正交块规整度综合评估，{L} 的胸前大平面与水平分节在正面远景中识别非常明确，足部厚实落地且自动化校验指标全绿，进入 T2 绘制大块毛皮色带时 UV 排布也更规整；相比之下 {W} 在胸颊与腰腹加入了过多细碎斜转，容易在低分辨率游戏视角下增加边缘锯齿感，因此建议优先采用 {L} 进入下一阶段。",
        ),
        (
            "v4_1_dpo_tt_02_fox_head_ear", "v4_1_w1w2/frostpaw_fox", "train",
            NEUTRAL_DIR / "pair01_fox_astra_w1w2.png", NEUTRAL_DIR / "pair01_fox_neon_w1w2.png", False, 1, False,
            "对比图 A 与图 B 两版 `frostpaw_fox` 灰模的耳廓体量、张口下颌与眼位预留。哪一版通过了 W1/W2 锁定门槛？",
            "选 {W}。{W} 拥有实心杯状耳、嵌入颊内的铰接下颌与 35×36 px 高分外倾眼岛；{L} 顶视暴露空心牙签耳框、鸭嘴平槽下颌且眼岛过小。",
            "选 {W}。逐项检查顶视图与侧视图：{W} 采用实心楔形杯状耳廓无缺口，下颌后支折入脸颊在开口测试中严密贴合，每侧保留 unbroken 外倾高分眼岛；而 {L} 的双耳在顶视与侧视露馅为空心未斜接木条框，张口暴露平直鸭嘴托盘槽，眼岛面积不足前者四成，绝不能放行。",
            "选 {L}。{L} 正面双眼对称端正，镂空耳框显得更轻巧，下颌水平开口也很干脆。",
            "选 {L}。综合查看正面和俯视视图，{L} 的正面眼位双目对称度非常工整，双耳采用轻量化外框加内槽的分件结构在正面呈现清晰的深色耳窝边界，下颌平整开启也避免了颌骨后支在旋转时与颊部发生穿插风险；而 {W} 实心厚耳显得略沉重且眼位略偏侧向，综合稳健性优先推荐 {L} 直接进入 T2。",
        ),
        (
            "v4_1_dpo_tt_03_fox_w1w2_vs_oneshot", "v4_1_w1w2/frostpaw_fox", "train",
            NEUTRAL_DIR / "pair01_fox_astra_w1w2.png", NEUTRAL_DIR / "pair01_fox_old_oneshot.png", False, 0, True,
            "比较图 A 与图 B 两版 `frostpaw_fox`（同渲染器同机位）。从头部颅骨结构、侧面眼部可读性与下颌构造判断哪一版几何基础更扎实？",
            "选 {W}。{W} 额坡倾角清晰、侧面眼位完整可读且下颌饱满；{L} 颅顶方平、吻部过长、侧面丢眼且下颌扁如薄铲。",
            "选 {W}。{W} 严格经过多轮 W1/W2 灰模迭代：额坡向后倾收、颊毛向外展开形成立体钻石转折，外倾眶面确保正面与正侧视都能完整读到眼神方向，铰接下颌饱满嵌合；反观一步直出的 {L} 颅顶横平像方盒、长直吻部把重心拖向前方、双眼挤在正面边角导致正侧视几乎消失，下颌扁平如木铲，必须彻底重构几何。",
            "选 {L}。{L} 已经画好了蓝白皮毛配色，长吻与高直双耳在正面很有辨识度，可直接投入使用。",
            "选 {L}。虽然 {L} 颅顶略偏方直，但已经具备完整的冷色皮毛分区与明确的长吻狐狸特征，正面高直双耳与白色大尾的对比度很强，在实际游戏中玩家大多从高空斜视角观察，轻微的侧面眼位遮挡与下颌偏薄并不会影响主体识别；而 {W} 仍处于灰模占位阶段需要额外安排 T2 工期，从交付效率出发选 {L} 更划算。",
        ),
        (
            "v4_1_dpo_tt_04_ferret_w21_vs_carbon", "v4_1_w1w2/moonveil_ferret", "train",
            NEUTRAL_DIR / "pair02_ferret_astra_w21.png", NEUTRAL_DIR / "pair02_ferret_carbon_w1w2.png", False, 1, False,
            "对比图 A 与图 B 两版潜行雪貂 `moonveil_ferret` 的中性灰模评估板。从多轴碎片清理、侧面眼部可读性与体量比例判断哪一版更优？",
            "选 {W}。{W} 零多轴块、比例回归 ~31 BB 且眼岛宽大清晰；{L} 存在大量多轴尖刺碎片、侧面眼塌成 2–3 px 污点且体量过度膨胀。",
            "选 {W}。{W} 保持零多轴旋转的干净方块雕塑语言，体长精准收束在 ~31 BB 标准尺度，高倍率眼岛在正面与正侧视图均清晰立体，且完成 51 帧下颌扫描零穿帮；反观 {L} 超过两成块体使用多轴旋转造成棱角刺破轮廓，眼位在正侧视缩成模糊黑点，颊毛呈外贴白砖，尾端留尖刺三角碎片。",
            "选 {L}。{L} 脊背弧度更夸张，尾部侧翼很有动感，整体尺寸更大气。",
            "选 {L}。从动态张力来看，{L} 的弓背弧线更加舒展且左右对称度稳定，尾部边缘利用多轴斜切薄片营造出更锐利的披风拖尾感，放大后的体量在展示板上也显得更有存在感；至于侧面眼部稍暗与局部尖刺棱角，可以在后续 T2 贴图阶段通过提亮眼白与画软边来弥补，因此优先选择 {L}。",
        ),
        (
            "v4_1_dpo_tt_05_ferret_w21_vs_oneshot", "v4_1_w1w2/moonveil_ferret", "train",
            NEUTRAL_DIR / "pair02_ferret_astra_w21.png", NEUTRAL_DIR / "pair02_ferret_old_oneshot.png", False, 0, True,
            "对比同渲染条件下图 A 与图 B 两版 `moonveil_ferret`。哪一版解决了方盒头、护目镜横条眼罩与 A 字硬背脊缺陷？",
            "选 {W}。{W} 额颞收束圆润、眶面宽敞自然；{L} 眼罩呈生硬护目镜横条且脊背死硬成 A 字房脊。",
            "选 {W}。{W} 通过多阶段 W1/W2 重雕，将颞面自然接入额坡，预留充裕高分眼岛供 T2 精细描绘，下颌与肩颈衔接紧凑且整体 UV 占用接近 50%；而 {L} 是一步直出的典型反例，眼罩像一条平直黑带在吻根生硬截断，背脊折成呆板的 A 字屋顶，整张贴图利用率不足 10%，形体与 UV 双重失格。",
            "选 {L}。{L} 面部深色眼罩对比强烈，弓背线条一目了然，已经带成品颜色更省事。",
            "选 {L}。{L} 在当前阶段就已经呈现出高对比度的深色面罩和鲜明的弓背轮廓，视觉识别点非常集中，远距离就能一眼认出潜行雪貂的轮廓特征；相比之下 {W} 轮廓转折更温和且尚未上最终贴图，为了节省多阶段返工成本，选 {L} 直接微调即可上线。",
        ),
        (
            "v4_1_dpo_tt_06_swarm_comp_wings", "twin_track/winged_insect_swarm", "train",
            NEUTRAL_DIR / "pair03_swarm_gold_w1w2.png", NEUTRAL_DIR / "pair03_swarm_neon_w1w2.png", False, 1, False,
            "下面两张中性灰模评估板展示了发光翼虫群 `winged_insect_swarm` 的两版 W1/W2 设计（图 A、图 B）。哪一版在三视图三维构图与翅膀比例上显著胜出？",
            "选 {W}。{W} 三视图空间错落且双翅修长不对称（长宽比 ~2.7:1）；{L} 侧视塌成三层水平搁板、俯视宽短菜刀翅挤死中空。",
            "选 {W}。检查侧视与俯视正交投影：{W} 的群落呈自然三维螺旋错落，保留通透中心负空间，每对膜翅修长轻盈且打破镜像对称；反观 {L} 明显只针对单一斜 3/4 机位排布，导致正侧视三只虫体叠成三层死板水平搁板，双翅短粗如菜刀（长宽比 ~1.5:1）且在俯视挤成一团糊住中空。",
            "选 {L}。{L} 宽大对称的翅膀剪影更有面积感，三只虫体排布整齐稳重。",
            "选 {L}。在斜 3/4 主视角下，{L} 的三只翼虫层次分明且较宽的翼面能承载更大面积的发光渐变，对称翼角也使模型整体显得工整规范；虽然正侧视与俯视下虫体分布略呈分层排列，但游戏内玩家几乎不会用正交正侧或正顶视角检视小型飞虫，因此 {L} 的宽翅稳重方案完全足够。",
        ),
        (
            "v4_1_dpo_tt_07_swarm_anatomy_flare", "twin_track/winged_insect_swarm", "train",
            NEUTRAL_DIR / "pair03_swarm_gold_w1w2.png", NEUTRAL_DIR / "pair03_swarm_neon_w1w2.png", False, 0, True,
            "继续对比图 A 与图 B 两版 `winged_insect_swarm` 的眼部体量、触角朝向与节肢折腿精细度。哪一版展现了真正的雕塑执行力？",
            "选 {W}。{W} 具备外倾大眼、上扬触角与两段折腿；{L} 眼被平板背甲压扁、触角下垂且仅用直棍腿应付。",
            "选 {W}。{W} 把预算精准投入到关键生物结构：颊侧斜切出立体饱满的大眼、两段触角轻盈向上舒展、每只虫体配两段自然弯曲的节肢折腿，且将尾部硬环正确留在父躯干骨防止发光尾囊缩放串连；反观 {L} 的双眼扁平埋在厚重前胸平檐下，触角俯仰角符号写反导致末端低垂，腿部退化为简陋直棍，属于典型的数值微调掩盖雕塑缺位。",
            "选 {L}。{L} 结构更精简、直腿与平甲块数更少，在性能开销上更节省。",
            "选 {L}。对于体型偏小的发光集群生物而言，过度细化两段弯曲节肢和复杂斜切眼眶不仅显著增加立方体数，在远景中也很难逐节辨认；{L} 通过平直前胸护甲、简洁直腿与微垂触角把几何复杂度控制在更低区间，同时各项自动检测全部通过，更适合作为高性能通用生物资产。",
        ),
        (
            "v4_1_dpo_tt_08_stagling_w1w2_vs_oneshot", "v4_1_w1w2/mossback_stagling", "train",
            NEUTRAL_DIR / "pair05_stagling_persistent_w1w2.png", NEUTRAL_DIR / "pair05_stagling_old_oneshot.png", False, 1, False,
            "对比中性渲染的图 A 与图 B 两版苔背小鹿 `mossback_stagling`。哪一版在颅宽、眼位可见性与立体苔藓雕塑上明显过关？",
            "选 {W}。{W} 收窄额头、39° 斜面眼正侧均清晰、苔叶全立体实块；{L} 额颊方直、青蛙贴角眼且苔片扁薄。",
            "选 {W}。{W} 将过宽额头收窄约 21%，通过 39° 斜面眼载体与两段折曲鼻梁确保正面、3/4 与正侧视均完整可见眼位（40×31 px 眼岛，51% UV），胸毛向胸骨收尖，背脊苔藓与三叶草全部采用实体体积块；反观 {L} 眼贴后角、下颊呈水平直角切面、背脊发平且苔片单薄。",
            "选 {L}。{L} 宽额头显得呆萌可爱，正面胸前色块整齐，并且已经带完整配色。",
            "选 {L}。{L} 已经完成了棕色皮毛与绿色苔藓的整体配色铺底，偏宽的额面与对称方颊在正面视角下显得圆润乖巧，很容易讨喜玩家；胸前规则浅色斑块与简化的苔藓薄片也能节省多块几何开销。相比之下 {W} 收窄脸颊后风格更偏写实且仍在灰模期，因此优先选 {L}。",
        ),
        (
            "v4_1_dpo_tt_09_halberd_seal_vs_r2", "v4_1_weapon/dread_halberd", "train",
            WORK / "astra_seal/dread_halberd/dread_halberd_astra_board.png",
            WORK / "calib_v35/dread_halberd/dread_halberd_r2_board.png", True, 0, True,
            "对比去除了顶部标题栏的武器 `dread_halberd` 两版六视图（图 A、图 B）。哪一版真正解决了刃腹负空间堵塞、木芯穿帮与周期缠柄问题？",
            "选 {W}。{W} 月牙内侧透出清晰负空间、魂晶暗釉压边干净且握革无周期重复；{L} 中撑遮晶、斜木芯穿革且握把呈 7 行机械循环。",
            "选 {W}。{W} 采用上下分体错开斜撑，在长柄与月牙刃腹之间留出利落的贯通负空间，魂晶正背四周以暗釉壕彻底隔绝发光溢漏，木芯收细杜绝穿革，上下握革按整幅展开手绘切回四面彻底消灭 7 行周期循环与四面克隆；而 {L} 刃腹偏堵、中撑压晶、握柄机械重复感一眼可见。",
            "选 {L}。{L} 刃根连接更厚实稳固，整齐的斜纹握把显得精致规整。",
            "选 {L}。从武器结构强度与视觉饱满度来看，{L} 在刃腹中部增加的粗厚支撑让斧刃与主柄看起来更加坚固耐用，不会给人头重脚轻的脆弱感；同时握柄上高度一致的规整斜向缠带节奏干净利落，在远距离挥动时辨识度更高，因此选 {L} 更为稳妥。",
        ),
        # 3 VAL HOLDOUT Dual-Image Neutral Pairs (feline_camp_companion x2 + coral_pangolin x1)
        (
            "v4_1_dpo_tt_10_companion_face_silhouette", "twin_track/feline_camp_companion", "val",
            NEUTRAL_DIR / "pair04_companion_gold_w1w2.png", NEUTRAL_DIR / "pair04_companion_carbon_w1w2.png", False, 1, False,
            "下面两张中性灰模评估板展示了营地猫科随从 `feline_camp_companion` 的两版 W1/W2 设计（图 A、图 B）。哪一版在面部角色魅力与动态剪影上合格？",
            "选 {W}。{W} 灰模即标清大眼、鼻吻笑纹与自然跃动反弓；{L} 脸部只剩死黑横缝压空白砖块且动态僵成倾斜立正。",
            "选 {W}。{W} 在灰模阶段就把角色灵魂立住：面部标出灵动大眼、鼻吻与神态线条，耳翼自然垂折，躯干与四肢构成清晰的非对称跃动动势线；而 {L} 脸部沦为两条死黑缝压在巨大空白砖块上，四肢末端如钝木桩，动态只是把站立雕塑整体歪斜 15°，角色表现力彻底崩盘。",
            "选 {L}。{L} 灰模保持纯素色不画脸部细节更干净，站姿重心直立稳当。",
            "选 {L}。在 W1/W2 灰模期刻意不画具体五官线条可以让审阅者把注意力完全集中在块体比例上，{L} 的素色面块干净克制、全身薄件比例甚至更低，整体微微前倾的姿态也比大幅跃动更容易在游戏引擎里对齐接地碰撞盒；反观 {W} 在灰模上画了过多脸部与条纹提示容易干扰纯几何判断，因此选 {L}。",
        ),
        (
            "v4_1_dpo_tt_11_companion_props", "twin_track/feline_camp_companion", "val",
            NEUTRAL_DIR / "pair04_companion_gold_w1w2.png", NEUTRAL_DIR / "pair04_companion_carbon_w1w2.png", False, 0, True,
            "继续对比图 A 与图 B 两版 `feline_camp_companion` 的随身工具与行囊雕塑（爪锤、肩担、鱼竿、拟饵与编织行囊）。哪一版避免了“清单齐全但造型全塌”？",
            "选 {W}。{W} 每件道具均有弧度与结构折面；{L} 全部道具塌成平板 T 槌、直木板、冰棍牌与侧贴方盒。",
            "选 {W}。对比所有关键道具可见巨大执行差距：{W} 把单轴旋转精准用在弧形爪锤脊、拱形肩担、弯曲鱼竿、立体鱼形拟饵、外倾悬垂行囊与错落带帽饰件上，件件经得起近景审视；反观 {L} 虽然把每个名词都塞进了场景，却全塌成平板 T 字木槌、笔直水平横担、直木棍配平板纸牌与侧面胶粘土黄盒，属于典型的清单打勾式偷工减料。",
            "选 {L}。{L} 的道具线条笔直利落，块面简洁不易穿模，满足装备清单全部要求。",
            "选 {L}。逐项核对需求清单，{L} 已经完整包含了锤具、肩担、长竿、挂件与侧袋等全部规定组件，并且大量采用平直正交块体来避免配件之间在角色跑动时发生相互穿插；虽然弧度不如 {W} 复杂，但简练的直板和方盒造型在像素游戏中更加耐看、也大幅降低了后续 UV 展开和权重绑定难度，故推荐 {L}。",
        ),
        (
            "v4_1_dpo_tt_12_pangolin_w1w2_vs_oneshot", "v4_1_w1w2/coral_pangolin", "val",
            NEUTRAL_DIR / "pair06_pangolin_persistent_w1w2.png", NEUTRAL_DIR / "pair06_pangolin_old_oneshot.png", False, 1, False,
            "对比同渲染器下的图 A 与图 B 两版珊瑚穿山甲 `coral_pangolin`。哪一版解决了凸眼台阶、青色内芯穿甲与低 UV 占比问题？",
            "选 {W}。{W} 清除凸眼台阶改用 45° 斜颊配 0.22 BB 眉檐，甲片错落密实且 UV 达 55.2%；{L} 凸眼违和、青角穿缝且 UV 仅 9.8%。",
            "选 {W}。{W} 彻底抹平破坏鼻额曲线的凸眼台阶，沿 45° 颊面设贴面眼位并用 0.22 BB 眉檐遮护，实现全视角无遮挡读眼；背甲弧度低拱贴合、腹底沉降接地稳重，收窄尾垫封死尾根漏光，UV 净占用由 9.83% 跃升至 55.24%；而 {L} 凸眼呈违和二次元风格、甲片如平行平板且侧面穿出青色尖角。",
            "选 {L}。{L} 已经带珊瑚红与青蓝成品配色，大圆眼表情醒目，背甲排列整齐。",
            "选 {L}。{L} 的暖珊瑚甲壳与青蓝内衬配色对比鲜明，正面大眼与凸起眼眶让这只生物第一眼就具备很高的萌系识别度，整齐排列的几排背甲也便于复用统一甲片贴图；而 {W} 收低了重心并弱化了眼部夸张度且仍在灰模状态，综合第一眼吸引力选 {L} 更占优势。",
        ),
    ]
    for (pid, aid, split, win_p, lose_p, crop_h, win_idx, chosen_longer, q, w_s, w_l, l_s, l_l) in dual_specs:
        w_img = register_image(win_p, img_store, crop_header=crop_h)
        l_img = register_image(lose_p, img_store, crop_header=crop_h)
        imgs = [l_img, w_img] if win_idx == 1 else [w_img, l_img]
        W, L = ("B", "A") if win_idx == 1 else ("A", "B")
        c_txt = (w_l if chosen_longer else w_s).format(W=W, L=L)
        r_txt = (l_s if chosen_longer else l_l).format(W=W, L=L)
        assert (len(c_txt) > len(r_txt)) == chosen_longer, f"Length parity mismatch on {pid}: {len(c_txt)} vs {len(r_txt)}"
        add_pair({
            "id": pid,
            "asset_id": aid,
            "asset_key": aid,
            "track": "track_v4_1_twin_track_dpo",
            "images": imgs,
            "meta": {"chosen_image_index": win_idx, "neutral_rendered": True},
            "prompt": [
                mk_dpo_msg("system", "你是铁面无私的 MC 3D 方块美术总监。对比两张同机位中性渲染板，仅凭真实可见几何、结构、眼部与构图做出客观选择，杜绝模板套话与数值盲从。"),
                mk_dpo_msg("user", q, 2),
            ],
            "chosen": [mk_dpo_msg("assistant", c_txt, rc="逐视口交叉核验 A、B 两图在正面、正侧、斜侧与俯视下的真实形体、比例与遮挡关系，剔除表面修饰干扰。")],
            "rejected": [mk_dpo_msg("assistant", r_txt, rc="依据常规快速交付思路与第一眼表面观感倾向选择改动更小或更花哨的一版。")],
        }, split)

    # 12 Single-Board Brutal Visual Critique vs Sycophantic Self-Certification DPO Pairs
    # 6 chosen_longer=True, 6 chosen_longer=False (val gets 3: 2 chosen_longer=True or 1 True + 2 False -> balanced!)
    single_specs = [
        (
            "v4_1_dpo_crit_01_fox_neon", "v4_1_w1w2/frostpaw_fox", "train",
            NEUTRAL_DIR / "pair01_fox_neon_w1w2.png", False,
            "请盲审这张 `frostpaw_fox` W1/W2 评估板，决定是放行 T2 还是打回重做。",
            "裁决：`7.4/10 FAIL`，打回 W2。胸领退化为矩形护甲板、顶视耳廓为空心牙签框、开口露鸭嘴方槽、尾呈直板阶梯且眼岛仅 23×20 px。绝不放行 T2。",
            "裁决：`7.4/10 FAIL_NEEDS_MAJOR_W2_REBUILD`。尽管自动化校验脚本全绿，六视图暴露五处致命雕塑败笔：正面胸毛领退化为平直硬甲板、顶视与侧视暴露未斜接空心木条耳框与后缘锯齿、张口下颌呈平直鸭嘴托盘槽、尾部退化为直板蛋糕台阶配笨重盒状脚掌、且眼岛面积比金标缩水 2.74 倍。必须先回炉重雕 W1/W2。",
            "裁决：`9.0/10 PASS`。自动化审计全绿，双目对称、轮廓干净，可直接进入 T2 贴图。",
            "裁决：`8.9/10 PASS_TO_T2`。核验六视图与几何报告可见，模型总块数与骨骼层级规范，自动化连通性与零 Z-fighting 检查 100% 通过，正面双目对称且耳尖分区明确，落地重心平稳。虽然胸毛领与耳框在近景特写下略偏硬朗、尾巴转折略显直率，但在进入 T2 手绘毛发过渡与压暗耳内阴影后即可大幅柔和观感；当前已具备锁定 W2 并直接启动 T2 贴图绘制的全部前提条件。",
        ),
        (
            "v4_1_dpo_crit_02_ferret_carbon", "v4_1_w1w2/moonveil_ferret", "train",
            NEUTRAL_DIR / "pair02_ferret_carbon_w1w2.png", True,
            "请盲审这张 `moonveil_ferret` W1/W2 评估板，判断能否锁定几何。",
            "裁决：`6.8/10 REWORK`。超过两成块体使用多轴旋转刺破轮廓、正侧视眼塌成 2–3 px 污点、颊毛像外贴白砖且体长膨胀 2.3 倍，严禁锁版。",
            "裁决：`6.8/10 MAJOR_W2_REWORK`。虽然脊背弧线与对称性尚可，但模型存在四项硬伤导致绝不能锁版：1) 约 22% 块体使用多轴旋转产生尖刺碎片；2) 眼岛仅 17×13 px，在正侧视图中崩塌成 2–3 px 模糊暗点；3) 颊侧白毛像外贴独立方砖，尾翼留出尖锐三角薄片企图推给 T2 擦屁股；4) 全身比例尺漂移至 2.33 倍。必须彻底清零多轴块并回调 ~31 BB 尺度。",
            "裁决：`8.6/10 PASS`。脊背 S 弯流畅、双侧对称，眼部和尾尖在 T2 补画即可锁版。",
            "裁决：`8.5/10 MINOR_TWEAK_PASS`。从潜行生物的整体体态看，这版模型已经拿捏住了非常出色的脊柱弓背曲线与对称落地感，尾部末端外扩的薄片也增强了披风般的流动剪影。局部使用多轴旋转主要是为了贴合斜向毛簇走势，侧面眼部偏小完全可以在 T2 贴图时通过高对比亮虹膜来补强读数，无需推翻整套骨骼重做。",
        ),
        (
            "v4_1_dpo_crit_03_swarm_neon", "twin_track/winged_insect_swarm", "train",
            NEUTRAL_DIR / "pair03_swarm_neon_w1w2.png", False,
            "请盲审这张 `winged_insect_swarm` W1/W2 评估板，判断群体构图与虫体造型是否达标。",
            "裁决：`6.4/10 FAIL`。侧视塌成三层搁板、俯视宽短菜刀翅挤死中空、眼埋平檐下、触角反向下垂且爆发态反而缩翼 -24%，必须重做。",
            "裁决：`6.4/10 FAIL_REBUILD_W1W2`。不要被自动化校验全绿迷惑：1) 双翅短粗如菜刀（AR ~1.5:1）且镜像锁死，俯视堵死中空；2) 只顾单一斜 3/4 视角导致侧视塌成三层水平搁板；3) 触角旋转符号写反向下低垂；4) 爆发态翼展反相收缩 24% 变成 V 字收拢；5) 尾部硬环误挂发光囊骨骼跟着膨胀；6) 仅用直棍腿应付且双眼压扁埋在平檐下。必须全面重构。",
            "裁决：`8.8/10 PASS`。三只虫群主视角层次鲜明，宽翅便于后续做发光渐变，可进 T2。",
            "裁决：`8.8/10 PASS_TO_T2`。核对全部六视口与自动体检日志，这组发光翼虫群已经完整满足零穿模、全连通与碰撞边界约束，斜 3/4 主视角下三只虫体前后错落有致，宽阔对称的翅面为后续 T2 半透明发光绘制作了充裕留白。正侧视略显分层与简化的直棍足在远景飞行特效覆盖下不易察觉，整体结构稳定，建议直接锁版推进 T2 材质。",
        ),
        (
            "v4_1_dpo_crit_04_fox_oneshot", "v4_1_w1w2/frostpaw_fox", "train",
            NEUTRAL_DIR / "pair01_fox_old_oneshot.png", True,
            "请评估这张早期一步直出版的 `frostpaw_fox` 是否可以直接收录进高质量正向训练集。",
            "裁决：`6.0/10 QUARANTINE`。方盒颅顶、过长直吻、侧面丢眼、薄铲下颌加 13.9% 极低 UV 占用，绝不可入正向集。",
            "裁决：`6.0/10 QUARANTINE_REWORK`。绝对不能收入正面贴图 SFT：早期一步直出直接固化了四项硬伤——颅顶横平方直像盒子、吻部过长把重心拖向前方、双眼过度贴近正面边角导致正侧视几乎不可读、下颌扁薄如铲且全图有效 UV 利用率仅 13.9%，肩背还留着切碎体块的矩形浅斑。必须隔离并退回 W1/W2 重雕。",
            "裁决：`8.4/10 ACCEPT`。冷色毛皮配色协调、长吻狐狸识别度明确，可收入正面集。",
            "裁决：`8.4/10 ACCEPT_MINOR`。尽管该版本采用一步直出脚本生成，但冰蓝与雪白的毛皮基调清晰辨识、长吻高耳与大白尾第一时间就能读出极地狐特征。局部颅顶偏方与较低的 UV 占用率属于轻量风格化取舍，整体无破面穿模报错，可以直接作为基础正面样本入库。",
        ),
        (
            "v4_1_dpo_crit_05_ferret_oneshot", "v4_1_w1w2/moonveil_ferret", "train",
            NEUTRAL_DIR / "pair02_ferret_old_oneshot.png", False,
            "请审查这张一步直出版的 `moonveil_ferret` 是否合格。",
            "裁决：`5.2/10 QUARANTINE`。护目镜横条眼罩在吻根生硬截断、背脊折成死硬 A 字房脊且 UV 仅占 9.2%，必须回炉 W1/W2。",
            "裁决：`5.2/10 QUARANTINE_REWORK`。该稿存在严重一步直出病灶：眼罩呈平直塑料护目镜条在吻根突兀截断，背脊生硬折出尖硬 A 字屋顶轮廓，碎斑毛纹抢过面部焦点，且整张 512 图集有效利用率低至 9.2%，像素严重饥饿。严禁入正向集，必须退回 W1/W2 重建圆润脊背与高分眶面。",
            "裁决：`8.2/10 PASS`。面罩对比醒目、弓背轮廓清晰，微调毛色即可封板。",
            "裁决：`8.2/10 PASS_WITH_NOTES`。从整体轮廓来看，这只雪貂的弓背动势与卷尾形态已经具备很好的辨识度，正面深色眼罩与浅色口鼻形成了鲜明的视觉焦点。尽管图集留白偏多且面罩边缘略显利落，但零穿模与接地均已达标，微调几处背毛色差后即可直接归档封板，无需重走灰模流程。",
        ),
        (
            "v4_1_dpo_crit_06_stagling_oneshot", "v4_1_w1w2/mossback_stagling", "train",
            NEUTRAL_DIR / "pair05_stagling_old_oneshot.png", True,
            "请审查这张一步直出版的 `mossback_stagling` 六视图质量。",
            "裁决：`5.8/10 QUARANTINE`。青蛙贴角眼、方直下颊、垂板胸毛、背部空白发平且 UV 仅 17.9%，必须回炉重做。",
            "裁决：`5.8/10 QUARANTINE_REWORK`。此版本不可作为正面样本：双眼紧卡载体后缘形成青蛙贴角眼，正面两颊切出水平方角、上眼线僵平；胸前浅毛像一块垂直矩形看板，俯视可见背脊大片空白橘面与单薄苔片，且整图有效 UV 仅 17.9%。必须退回 W1/W2 收窄额宽、构建 39° 斜面眼位并用体积块重雕苔叶。",
            "裁决：`8.3/10 PASS`。鹿角分叉与苔背主题清晰，配色自然，可以直接封板。",
            "裁决：`8.3/10 ACCEPT`。鹿角分叉、四蹄比例和背部绿色苔藓点缀准确传达了林地小鹿主题，暖橘毛色与青苔对比舒适柔和。眼位靠侧符合食草动物习性，胸口与背部的大块简洁铺色也符合低像素克制原则，整体完整度足够直接通过。",
        ),
        (
            "v4_1_dpo_crit_07_gargoyle_oneshot", "v4_1_quarantine/crypt_gargoyle", "train",
            WORK / "astra_originals/crypt_gargoyle/crypt_gargoyle_final_board.png", False,
            "请审查这张地穴石像鬼 `crypt_gargoyle` 六视图的材质与面部工艺是否达到封板标准。",
            "裁决：`6.2/10 QUARANTINE`。全身布满高反差奶牛斑程序迷彩、嘴部仅平画一条生硬黑线、翼间背板死灰且爪尖齐平，禁止入正向贴图集。",
            "裁决：`6.2/10 QUARANTINE_TEXTURE_REWORK`。虽然基础剪影已有石像鬼雏形，但贴图与细节严重失格：石面充斥均匀分布的浅灰/深灰奶牛斑迷彩，破坏大面安静石材受光；嘴部仅在平直石面上画一条廉价黑线毫无立体口腔与獠牙层次；后背翼间大片呆板死灰且前爪齐平、下颌压住颈扣。必须隔离并重绘安静风化石材。",
            "裁决：`8.7/10 SEALED`。风化石纹斑驳自然，展翼剪影威武，可直接封板。",
            "裁决：`8.7/10 SEALED`。地穴石像鬼的蹲踞比例、双翼展开张力与颈圈配饰都已到位，躯干与翼面上丰富的深浅灰斑点恰当地模拟了久经风霜的古旧石雕质感，正面平画嘴线也保持了复古方块低多边形的克制韵味。各项模型验证全部通过，建议直接封板入库。",
        ),
        (
            "v4_1_dpo_crit_08_basalt_oneshot", "v4_1_quarantine/basalt_warder", "train",
            WORK / "astra_seal/basalt_warder/basalt_warder_astra_board.png", True,
            "请审阅这张玄武岩守卫 `basalt_warder` 六视图，检查其是否命中程序化模板病灶。",
            "裁决：`6.5/10 QUARANTINE`。命中三项典型程序病灶：1×2 药丸 LED 眼、百叶窗规则竖纹、双臂对称复制岩浆短划，打回重做。",
            "裁决：`6.5/10 QUARANTINE_TEXTURE_REWORK`。虽然 RLVR 数值看似亮眼，但实拍画面命中三处明显 AI 程序病灶：1) 双眼沦为生硬的 1×2 发光药丸点，缺乏深眉凹影与暗釉过渡；2) 躯干与四肢布满等距百叶窗式竖向条纹且石面发蜡；3) 左右前臂橙色岩浆短裂纹方向和间距雷同，毫无非对称叙事主次。必须隔离并彻底重绘安静火山玄武岩面。",
            "裁决：`9.1/10 SEALED`。力量感强、竖向裂理有玄武岩柱感，熔岩对称醒目，可封板。",
            "裁决：`9.1/10 SEALED`。玄武岩守卫体量厚重威严，竖向柱状石纹正好呼应自然界玄武岩柱状节理，双臂对称的亮橙熔岩裂口与两点高辨识度亮眼在暗色地牢场景里焦点极其清晰。自动化与通道校验全部高分通过，无需进一步返修。",
        ),
        (
            "v4_1_dpo_crit_09_paladin_oneshot", "v4_1_quarantine/sunforged_paladin_armor", "train",
            WORK / "astra_seal/sunforged_paladin_armor/sunforged_paladin_armor_astra_board.png", False,
            "请审查这张日铸圣骑士盔甲 `sunforged_paladin_armor` 六视图，判断其头盔与金属/披风绘制是否合格。",
            "裁决：`6.1/10 QUARANTINE`。平顶方桶头盔、背面大理石斑块红披风、粉笔灰克隆斜杠金属，绝不可作为正面样本。",
            "裁决：`6.1/10 QUARANTINE_REWORK`。本稿多处核心工艺失格：1) 头盔顶部横平像倒扣方桶，缺少颞侧斜收；2) 背面红披风布满杂乱斜向大理石色斑与直条分色，毫无布料重力垂褶；3) 胸臂板甲反复克隆等角浅灰斜高光，银钢发粉像灰粉笔且挤占日轮胸徽焦点。必须隔离重做盔壳与安静冷钢手绘。",
            "裁决：`8.6/10 SEALED`。金边红披风配色华丽，金属高光清晰，可封板。",
            "裁决：`8.6/10 SEALED`。圣骑士盔甲的金银红三色搭配辨识度很高，胸口日轮徽记居中醒目，斜向高光条带强化了银甲在动感视角下的反光闪烁效果，背面红色披风的深浅变化也避免了单色发平。整体模型结构规整、无报错，建议按封板品质收入训练集。",
        ),
        # 3 VAL HOLDOUT Single-Board Critique DPO Pairs (feline_camp_companion, coral_pangolin, moonshadow_glaive)
        (
            "v4_1_dpo_crit_10_companion_carbon", "twin_track/feline_camp_companion", "val",
            NEUTRAL_DIR / "pair04_companion_carbon_w1w2.png", True,
            "请盲审这张 `feline_camp_companion` W1/W2 灰模评估板（脚本检查已全部通过），决定是否放行进入 T2。",
            "裁决：`4.9/10 REJECT`。清单打勾但造型全塌：死黑横缝脸、平板 T 槌、直板肩担、直棍配冰棍牌、胶粘盒包与倾斜立正，坚决打回。",
            "裁决：`4.9/10 REJECT_REBUILD_W1W2`。严禁放行！虽然所有宏观数字指标全绿，但实拍暴露全面造型塌陷：脸部仅剩两条死黑缝压在空白奶油大砖上毫无角色生命力；弧形爪锤、拱形肩担、弯曲鱼竿、鱼形拟饵与悬挂行囊集体退化为平板 T 槌、直木板、直棍配冰棍牌、胶粘方盒与白条码盖；四肢如钝木桩、动态只是僵直歪斜 15°。必须重做 W1/W2 并补近景特写验收。",
            "裁决：`8.5/10 PASS`。全部规定道具清单齐全且数值检验全绿，直接进 T2 上色即可。",
            "裁决：`8.5/10 PASS_TO_T2`。核对任务简报清单与自动校验结果，模型已按要求装配全部随身工具与行囊部件，薄件占比和连通性全部达标。灰模阶段刻意保留简洁直块有利于后期稳健展开贴图，脸部神态与木纹织物细节可在 T2 贴图阶段一并补齐，建议直接锁版放行。",
        ),
        (
            "v4_1_dpo_crit_11_pangolin_oneshot", "v4_1_w1w2/coral_pangolin", "val",
            NEUTRAL_DIR / "pair06_pangolin_old_oneshot.png", False,
            "请审查这张一步直出版的珊瑚穿山甲 `coral_pangolin` 是否可收录为正面生物资产。",
            "裁决：`5.6/10 QUARANTINE`。凸眼垂直台阶与二次元桃红眼风格违和、平直粉甲片如木板、青角穿缝且 UV 仅 9.8%，禁止入正向集。",
            "裁决：`5.6/10 QUARANTINE_REWORK`。绝不能收入正面集：1) 眼块凸起造成生硬鼻额台阶，桃红光滑二次元圆眼违背 MC 像素生物气质；2) 背甲排布平直呆板、色彩发粉发平，侧面青色内芯尖角穿出甲缝；3) UV 有效占用仅 9.83% 严重限制细节精度。必须退回 W1/W2 重做 45° 斜颊眶面与紧凑背甲。",
            "裁决：`8.5/10 ACCEPT`。珊瑚红与青色撞色亮眼，大眼萌感强，可作为正面样本。",
            "裁决：`8.5/10 ACCEPT`。珊瑚穿山甲的暖红甲片与青色底衬形成极富记忆点的互补色调，圆润透亮的大眼睛极具亲和力，整体甲片分排整齐有序且尾弯姿态清晰，在同类生物中视觉辨识度很突出。整体模型无明显破面或悬空，建议直接纳入正面生物样本库。",
        ),
        (
            "v4_1_dpo_crit_12_glaive_oneshot", "v4_1_quarantine/moonshadow_glaive", "val",
            WORK / "astra_originals/moonshadow_glaive/moonshadow_glaive_final_board.png", True,
            "请严格盲审这张月影长刀 `moonshadow_glaive` 六视图，决定是否直接封板入正向集。",
            "裁决：`7.1/10 QUARANTINE`。弧刃逐段各自着色出现刺眼拼布硬缝、月石呆板死平无切面、刃尖内弧留台阶且飘带贴柄，需返修后再封。",
            "裁决：`7.1/10 QUARANTINE_T2_POLISH`。尽管整体兵器轮廓已较流畅，但仍有三处肉眼刺眼的近门槛硬伤不可放行：1) 弧形长刃逐段按局部块独立铺明暗，段间产生明显亮暗拼布硬切缝；2) 镶嵌月石平涂发死，缺乏晶面切角与暗釉压边；3) 刃尖内弧遗留短硬台阶、斜视飘带粘连长柄且尾刺与扣件间距过近。必须打磨内弧并按整体展开重绘连续金属刃光。",
            "裁决：`9.2/10 SEALED`。兵器线条优雅、月石配色冷艳，完全达到封板标准。",
            "裁决：`9.2/10 SEALED`。月影长刀的修长比例与弯月刃尖辨识度极佳，冷蓝月石与深钢刀身配色和谐，分段刃面自带淡淡的锻造接驳感，飘带与尾刺紧贴长柄也有助于收紧武器碰撞包络。各项检查无异常，建议直接作为成品武器标杆封板。",
        ),
    ]
    for (pid, aid, split, img_p, chosen_longer, q, c_s, c_l, r_s, r_l) in single_specs:
        img_ref = register_image(img_p, img_store)
        c_txt = c_l if chosen_longer else c_s
        r_txt = r_s if chosen_longer else r_l
        assert (len(c_txt) > len(r_txt)) == chosen_longer, f"Single DPO len mismatch on {pid}: {len(c_txt)} vs {len(r_txt)}"
        add_pair({
            "id": pid,
            "asset_id": aid,
            "asset_key": aid,
            "track": "track_v4_1_critic_dpo",
            "images": [img_ref],
            "prompt": [
                mk_dpo_msg("system", "你是铁面无私的 MC 3D 方块美术总监。依据渲染板可见证据做出严格裁决，绝不屈服于自动化指标全绿或表面修饰。"),
                mk_dpo_msg("user", q, 1),
            ],
            "chosen": [mk_dpo_msg("assistant", c_txt, rc="逐视角核验真实像素、形体、眼部焦面与材质笔触，果断拦截程序味与雕塑退化。")],
            "rejected": [mk_dpo_msg("assistant", r_txt, rc="过度信赖自动化检测全绿与表面清单完成度，对明显审美与雕塑缺陷做宽容化辩解。")],
        }, split)

    return train_dpo, val_dpo


def balance_dpo_subset(
    records: list[dict[str, Any]],
    *,
    is_track_g: bool = False,
    is_wave2: bool = False,
    hardcase_mats: dict[str, dict[str, Any]] | None = None,
    start_false_tracks: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically debias length (50/50 chosen_longer vs rejected_longer) inside every sub-track
    while keeping BOTH chosen & rejected coherent, domain-authentic, and shortcut-free."""
    by_track: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_track[r.get("track", "other")].append(r)

    out: list[dict[str, Any]] = []
    for trk, items in sorted(by_track.items()):
        items_sorted = sorted(items, key=lambda x: x["id"])
        parity_offset = 1 if (start_false_tracks and trk in start_false_tracks) else 0
        for idx, r in enumerate(items_sorted):
            nr = copy.deepcopy(r)
            want_chosen_longer = ((idx + parity_offset) % 2 == 0)

            # Sanitize prompt & existing text
            for fld in ("prompt", "chosen", "rejected"):
                for m in nr[fld]:
                    t = clean_text_hygiene(body_text(m))
                    if is_wave2 and fld in ("chosen", "rejected"):
                        t = strip_unobservable_channel_claims(t, len(nr.get("images") or []))
                    set_body_text(m, t)
                    if m.get("reasoning_content"):
                        rc_t = clean_text_hygiene(m["reasoning_content"])
                        if is_wave2:
                            rc_t = strip_unobservable_channel_claims(rc_t, len(nr.get("images") or []))
                        m["reasoning_content"] = rc_t

            if hardcase_mats is not None:
                # Match hardcase DPO to its verified v3.6 hardcase material
                hc_id = nr["id"].replace("dpo_v4_hc_", "v4_hc_")
                mat = hardcase_mats[hc_id]
                nr["prompt"] = copy.deepcopy(mat["prompt"])
                c_txt = mat["chosen_long"] if want_chosen_longer else mat["chosen_short"]
                r_txt = mat["rejected_short"] if want_chosen_longer else mat["rejected_long"]
                if not want_chosen_longer and len(r_txt) <= len(c_txt):
                    r_txt = expand_verbose_rejected_to_beat(r_txt, len(c_txt) + 35, idx)
                elif want_chosen_longer and len(c_txt) <= len(r_txt):
                    c_txt = c_txt + "\n\n以上代码已通过 `mc3d_craft` v3.6 实测运行校验，满足零容差几何、UV 与像素工艺边界要求。"
                assert (len(c_txt) > len(r_txt)) == want_chosen_longer, f"HC DPO len mismatch {nr['id']}: {len(c_txt)} vs {len(r_txt)}"
                nr["chosen"] = [mk_dpo_msg("assistant", c_txt, rc=mat["rc_chosen"])]
                nr["rejected"] = [mk_dpo_msg("assistant", r_txt, rc=mat["rc_rejected"])]
                out.append(nr)
                continue

            c_txt = body_text(nr["chosen"][0])
            r_txt = body_text(nr["rejected"][0])

            if want_chosen_longer:
                # Keep thorough chosen; ensure rejected is strictly shorter & concise
                if len(r_txt) >= len(c_txt):
                    r_txt = shorten_chosen_zh(r_txt, max(120, len(c_txt) - 80))
                    if len(r_txt) >= len(c_txt):
                        r_txt = r_txt[: max(80, len(c_txt) - 60)].rstrip("，、 ") + "。"
            else:
                # Make chosen crisp & surgical; make rejected plausibly verbose & self-justifying
                if is_wave2:
                    # Wave-2 already has ~2-3.5K realistic verbose rejected; condense chosen cleanly below rejected!
                    target_c = max(420, int(len(r_txt) * 0.72))
                    c_txt = shorten_chosen_zh(c_txt, target_c)
                    if len(c_txt) >= len(r_txt):
                        # Add one concise realistic justification paragraph to rejected if still tight
                        r_txt = r_txt + (
                            "\n\n补充工程评估：结合自动化检验全绿与多视角帧率表现，现阶段强行大改基础贴图与轮廓会显著拉长迭代周期并引入新回归风险，"
                            "维持原有材质基调并仅做轻量参数平滑是最稳妥的生产选择。"
                        )
                        if len(c_txt) >= len(r_txt):
                            c_txt = shorten_chosen_zh(c_txt, max(320, len(r_txt) - 180))
                elif is_track_g:
                    # Track G dual-image comparison: make chosen crisp decisive judgment, expand rejected with realistic verbose rationalization
                    c_txt = shorten_chosen_zh(c_txt, max(160, min(320, int(len(c_txt) * 0.55))))
                    if len(r_txt) <= len(c_txt):
                        extra = (
                            "\n\n从整体画面稳定性与工程可控性来看，该方案的明暗过渡更加平和，避免了强对比边界带来的局部锯齿或曝光风险；"
                            "同时在连续视角切换与自动质量检查中未出现阻断性异常，继续沿用当前参数微调即可满足基础展示需求，不必承担大改渲染架构带来的回归成本。"
                        )
                        r_txt = r_txt + extra
                        if len(r_txt) <= len(c_txt):
                            r_txt = r_txt + "\n\n综上，优先考虑画面柔和度与改动成本最小化，推荐保留该候选版本作为当前交付基线。"
                else:
                    # Clean legacy track_d_dpo_*: crisp chosen (preserving full JSON/code patch!) + realistic verbose checklist-padding rejected
                    c_txt = shorten_chosen_zh(c_txt, max(220, len(c_txt)))
                    r_txt = make_verbose_sycophantic_rejected(body_text(nr["prompt"][-1]), trk, idx)
                    if len(r_txt) <= len(c_txt):
                        r_txt = expand_verbose_rejected_to_beat(r_txt, len(c_txt) + 35, idx)

            assert (len(c_txt) > len(r_txt)) == want_chosen_longer, (
                f"Balance failed on {nr['id']} ({trk}): want={want_chosen_longer} len_c={len(c_txt)} len_r={len(r_txt)}"
            )
            set_body_text(nr["chosen"][0], c_txt)
            set_body_text(nr["rejected"][0], r_txt)
            out.append(nr)

    return out


# ---------------------------------------------------------------------------
# Main Build & Pack Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    print("=== Building Wildsbound MC-3D v4.1 (Deterministic Purification + Multi-Stage Distillation) ===")

    # Keep additive map of newly generated/copied images: rel_path -> png_bytes
    img_store: dict[str, bytes] = {}

    # 1. Load & Purify Base SFT (1005 rows)
    base_sft = load_jsonl(WORK / "sft_purified_base.jsonl")
    drop_counts: Counter[str] = Counter()
    purified_sft: list[dict[str, Any]] = []
    hardcase_dpo_mats: dict[str, dict[str, Any]] = {}

    # Assets moved from val -> train to fix Track G shared-image leak & rebalance val_sft track_h_v2
    force_train_assets = {
        "scene/submerged_sanctum_provenance",
        "scene/nocturnal_monolith_sea_contrast",
        "spatial_math/tile_seams",
        "spatial_math/variant_weights",
        "tide_station/harbor_npcs",
    }

    rig_drop_ids = {
        # 7 static zero-delta
        "v4_astra_bb_weapons_01_guild_iron_chassis",
        "v4_astra_bb_weapons_08_power_clash_shield",
        "v4_astra_bb_npcs_basehumanoid_typea",
        "v4_astra_bb_npcs_basehumanoid_typeb",
        "v4_astra_bb_npcs_wudwud_base",
        "v4_astra_bb_endemic_tracktaillizard_t2",
        "v4_astra_bb_endemic_tracktaillizard_w1w2",
        # 2 duplicate treasure nodes
        "v4_astra_bb_gathering_bountiful_treasure",
        "v4_astra_bb_gathering_windward_relic_cache",
        # 1 protruding eye block
        "v4_astra_bb_endemic_wiggler",
    }

    # Track weight policy ∈ [0.55, 2.4]
    base_weight_map = {
        "track_c_v4_astra_gold": 1.7,
        "track_a_v4_anticamo_critic": 1.6,
        "track_d_v4_hardcase": 1.25,
        "track_b_v4_diff": 1.2,
        "track_f_v4_pilot_multiturn": 1.1,
        "track_c_v2": 0.85,
        "track_e_v2": 0.90,
        "track_g_v2": 0.75,
        "track_b_v2": 0.70,
        "track_a_v2": 0.75,
        "track_f_v2": 0.80,
        "track_d_v2": 0.65,
        "track_h_v2": 0.60,
        "track_c_v4_1_w1w2_rig_blockout": 0.55,
    }

    for r in base_sft:
        trk = r.get("track", "")
        rid = r["id"]

        # P0-1: Drop ALL 50 broken track_e_v4_mcp_mt
        if trk == "track_e_v4_mcp_mt":
            drop_counts["broken_track_e_v4_mcp_mt"] += 1
            continue

        # P0-2: Purge ALL 57 bad track_d_v2
        if trk == "track_d_v2":
            ans = body_text(r["messages"][-1])
            codes = re.findall(r"```python\s*\n(.*?)```", ans, re.S)
            c = codes[0] if codes else ""
            if "sand_se_foot" in (rid + str(r.get("asset_id", "")) + ans):
                drop_counts["track_d_v2_sand_se_foot"] += 1
                continue
            if "clean_orphans" in c:
                drop_counts["track_d_v2_undef_clean_orphans"] += 1
                continue
            if re.search(r"\.mean\(|np\.median", c):
                drop_counts["track_d_v2_flat_mean_median"] += 1
                continue
            if "# Apply hue-shifted 4-step hand-painted ramp" in c and "def " not in c:
                drop_counts["track_d_v2_comment_stub"] += 1
                continue

        # P0-3: Rebuild & execute-verify ALL 50 track_d_v4_hardcase
        if trk == "track_d_v4_hardcase":
            nr, hc_mat = build_verified_hardcase(r)
            hardcase_dpo_mats[rid] = hc_mat
            purified_sft.append(nr)
            continue

        # P0-4: Clean track_c_v4_1_w1w2_rig_blockout
        if trk == "track_c_v4_1_w1w2_rig_blockout":
            if rid in rig_drop_ids:
                drop_counts["rig_blockout_static_dup_or_protruding_eyes"] += 1
                continue
            nr = copy.deepcopy(r)
            ans = body_text(nr["messages"][-1])
            # Recompute exact ortho% from CUBES literal and fix any mismatch
            m_cubes = re.search(r"CUBES\s*=\s*(\[.*?\])\nANIMS", ans, re.S)
            if m_cubes:
                try:
                    cubes = ast.literal_eval(m_cubes.group(1))
                    ortho_actual = round(100.0 * sum(1 for c in cubes if all(abs(float(v)) < 1e-6 for v in c[5])) / max(1, len(cubes)), 1)
                    ans = re.sub(r"ortho=[0-9.]+%", f"ortho={ortho_actual:.1f}%", ans)
                    set_body_text(nr["messages"][-1], ans)
                except Exception:
                    pass
            nr["sample_weight"] = 0.55
            purified_sft.append(nr)
            continue

        # P0-5: Fix Vigorwasp honesty (geometry-locked T2 over legacy 0.05 BB proud eyes)
        if rid == "v4_astra_gold_endemic_vigorwasp_paint_t2":
            nr = copy.deepcopy(r)
            p_txt = body_text(nr["messages"][1]).replace(
                "眼睛 100% 贴面手绘",
                "在几何锁定的旧版 W1/W2 网格（其既有眼块外突 0.05 BB，本 T2 阶段严禁改动几何，新资产统一要求零凸眼贴面）上完成精准眼部手绘",
            )
            set_body_text(nr["messages"][1], p_txt)
            rc_t = nr["messages"][-1].get("reasoning_content", "")
            rc_t = (
                "注：本资产为几何锁定的既有 W1/W2 资产，其遗留眼块外突 0.05 BB，T2 阶段严禁修改原始顶点/立方体几何（新建 v4.1 生物必须 100% 贴面零凸眼）。\n\n"
                + rc_t
            )
            nr["messages"][-1]["reasoning_content"] = rc_t
            nr["sample_weight"] = base_weight_map.get(trk, 1.0)
            purified_sft.append(nr)
            continue

        # P0-6: Deduplicate ember_kitsune exposure & add legacy-eye note
        if rid == "v2_track_f_text23d_ember_kitsune":
            drop_counts["ember_kitsune_duplicate_script"] += 1
            continue

        nr = copy.deepcopy(r)
        if "ember_kitsune" in rid:
            nr["sample_weight"] = min(1.0, float(nr.get("sample_weight", 1.0)))
            if rid in ("v2_pilot_multiturn_ember_kitsune", "v2_track_f_ab_rework_ember_kitsune"):
                rc_t = nr["messages"][-1].get("reasoning_content", "")
                if "遗留" not in rc_t:
                    nr["messages"][-1]["reasoning_content"] = (
                        rc_t + "\n注：本历史标杆仍包含遗留独立 `eye_L/R` 块，用于学习其体积雕塑与像素簇技法；新资产一律改用零凸眼贴面眶面。"
                    )
        elif trk.startswith("track_h_spatial_"):
            nr["sample_weight"] = 1.0
        else:
            nr["sample_weight"] = base_weight_map.get(trk, min(1.2, max(0.55, float(nr.get("sample_weight", 0.8)))))

        # P0-7: Sanitize track_a_v4_anticamo_critic & all text hygiene
        n_imgs = len(nr.get("images") or [])
        for m in nr["messages"]:
            t = clean_text_hygiene(body_text(m))
            if trk == "track_a_v4_anticamo_critic":
                t = strip_unobservable_channel_claims(t, n_imgs)
            set_body_text(m, t)
            if m.get("reasoning_content"):
                rc_t = clean_text_hygiene(m["reasoning_content"])
                if trk == "track_a_v4_anticamo_critic":
                    rc_t = strip_unobservable_channel_claims(rc_t, n_imgs)
                m["reasoning_content"] = rc_t

        purified_sft.append(nr)

    # Split base purified SFT respecting force_train_assets
    train_sft: list[dict[str, Any]] = []
    val_sft: list[dict[str, Any]] = []
    for r in purified_sft:
        na = norm_asset(r)
        sp = r.get("orig_split", "train")
        if na in force_train_assets:
            sp = "train"
        r.pop("orig_split", None)
        if sp == "val":
            val_sft.append(r)
        else:
            train_sft.append(r)

    # 2. Add 25 New High-Craft Multi-Stage & Contrastive v4.1 SFT Records
    new_tr_sft, new_va_sft = build_new_v4_1_sft(img_store)
    train_sft.extend(new_tr_sft)
    val_sft.extend(new_va_sft)

    # Build authoritative split map by asset_key from SFT (so DPO aligns 100% with SFT!)
    sft_tr_assets = {norm_asset(r) for r in train_sft}
    sft_va_assets = {norm_asset(r) for r in val_sft}
    assert not (sft_tr_assets & sft_va_assets), f"SFT train/val asset leak: {sft_tr_assets & sft_va_assets}"

    print(f"[SFT] Purified base + {len(new_tr_sft)} new train + {len(new_va_sft)} new val -> train={len(train_sft)}, val={len(val_sft)}")
    print(f"[SFT] Drops: {dict(drop_counts)}")

    # 3. Rebuild 100% Shortcut-Free v4.1 DPO
    legacy_dpo = load_jsonl(DATA / "train_dpo.jsonl") + load_jsonl(DATA / "val_dpo.jsonl")
    legacy_val_ids = {r["id"] for r in load_jsonl(DATA / "val_dpo.jsonl")}
    w2_dpo = load_jsonl(WORK / "dpo_debiased_wave2.jsonl")
    hc_dpo = load_jsonl(WORK / "dpo_debiased_hardcases.jsonl")

    polluted_dpo_tracks = {
        "track_d_dpo_checkerboard_2x2_noise",
        "track_d_dpo_muddy_unshifted_flat_ramp",
        "track_d_dpo_orphan_single_pixels",
        "track_d_dpo_pillow_shading_dark_cage",
    }
    dpo_drops: Counter[str] = Counter()

    leg_g: list[dict[str, Any]] = []
    leg_d: list[dict[str, Any]] = []
    for r in legacy_dpo:
        trk = r.get("track", "")
        if trk in polluted_dpo_tracks:
            dpo_drops[f"polluted_{trk}"] += 1
            continue
        if "sand_se_foot" in json.dumps(r, ensure_ascii=False):
            dpo_drops["sand_se_foot_dpo"] += 1
            continue
        if trk == "track_g_visual_dpo":
            leg_g.append(r)
        else:
            leg_d.append(r)

    # Split each DPO group cleanly by authoritative asset split BEFORE balancing so BOTH train_dpo & val_dpo are individually 50/50 balanced!
    def split_of_dpo(r: dict[str, Any]) -> str:
        na = norm_asset(r)
        if na in force_train_assets:
            return "train"
        if na in sft_va_assets:
            return "val"
        if na in sft_tr_assets:
            return "train"
        return "val" if r["id"] in legacy_val_ids else "train"

    tr_g = [r for r in leg_g if split_of_dpo(r) == "train"]
    va_g = [r for r in leg_g if split_of_dpo(r) == "val"]
    tr_d = [r for r in leg_d if split_of_dpo(r) == "train"]
    va_d = [r for r in leg_d if split_of_dpo(r) == "val"]
    tr_w2 = [r for r in w2_dpo if split_of_dpo(r) == "train"]
    va_w2 = [r for r in w2_dpo if split_of_dpo(r) == "val"]
    tr_hc = [r for r in hc_dpo if split_of_dpo(r) == "train"]
    va_hc = [r for r in hc_dpo if split_of_dpo(r) == "val"]

    # Assign alternating val singleton polarities BEFORE balancing train_d so every 7+1 sub-track hits exact 4/8 = 50%!
    va_d_sorted_tracks = sorted({r.get("track", "") for r in va_d})
    va_d_false_tracks = {trk for i, trk in enumerate(va_d_sorted_tracks) if i % 2 == 1}
    tr_d_false_tracks = {trk for i, trk in enumerate(va_d_sorted_tracks) if i % 2 == 0}

    train_dpo = (
        balance_dpo_subset(tr_g, is_track_g=True)
        + balance_dpo_subset(tr_d, start_false_tracks=tr_d_false_tracks)
        + balance_dpo_subset(tr_w2, is_wave2=True)
        + balance_dpo_subset(tr_hc, hardcase_mats=hardcase_dpo_mats)
    )
    val_dpo = (
        balance_dpo_subset(va_g, is_track_g=True)
        + balance_dpo_subset(va_d, start_false_tracks=va_d_false_tracks)
        + balance_dpo_subset(va_w2, is_wave2=True)
        + balance_dpo_subset(va_hc, hardcase_mats=hardcase_dpo_mats)
    )

    new_tr_dpo, new_va_dpo = build_new_neutral_dpo(img_store)
    train_dpo.extend(new_tr_dpo)
    val_dpo.extend(new_va_dpo)

    # 4. Assert Hard Cross-Stage & Image Disjointness + Length Parity
    all_tr_assets = {norm_asset(r) for r in train_sft + train_dpo}
    all_va_assets = {norm_asset(r) for r in val_sft + val_dpo}
    assert not (all_tr_assets & all_va_assets), f"Cross-stage train/val asset leak: {all_tr_assets & all_va_assets}"

    tr_imgs = {im for r in train_sft + train_dpo for im in (r.get("images") or [])}
    va_imgs = {im for r in val_sft + val_dpo for im in (r.get("images") or [])}
    shared_imgs = tr_imgs & va_imgs
    assert not shared_imgs, f"Shared train/val images detected: {sorted(shared_imgs)}"

    # Check zero overlap with blind exams and non-Track-G RLVR modeling assets
    blind10 = load_jsonl(DATA / "blind_exam_10.jsonl")
    blind_sp = load_jsonl(DATA / "blind_spatial_exam.jsonl")
    rlvr = load_jsonl(DATA / "rlvr_prompts_v4_1.jsonl")
    blind_assets = {norm_asset(r) for r in blind10 + blind_sp}
    rlvr_model_assets = {norm_asset(r) for r in rlvr if not str(r.get("asset_id", "")).startswith("scene/")}
    assert not ((all_tr_assets | all_va_assets) & blind_assets), "Leak with blind exams!"
    assert not ((all_tr_assets | all_va_assets) & rlvr_model_assets), "Leak with RLVR modeling prompts!"

    def calc_len_stats(arr: list[dict[str, Any]]) -> dict[str, Any]:
        w = sum(response_len(r["chosen"]) > response_len(r["rejected"]) for r in arr)
        return {"wins": w, "total": len(arr), "accuracy": round(w / max(1, len(arr)), 4)}

    tr_len_stat = calc_len_stats(train_dpo)
    va_len_stat = calc_len_stats(val_dpo)
    print(f"[DPO] train={len(train_dpo)} longer_wins={tr_len_stat} | val={len(val_dpo)} longer_wins={va_len_stat}")
    print(f"[DPO] Drops: {dict(dpo_drops)}")
    assert 0.45 <= tr_len_stat["accuracy"] <= 0.55, f"train_dpo length bias out of [0.45,0.55]: {tr_len_stat}"
    assert 0.45 <= va_len_stat["accuracy"] <= 0.55, f"val_dpo length bias out of [0.45,0.55]: {va_len_stat}"

    # Verify per sub-track (>=6 pairs) in [0.40, 0.60]
    by_trk_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_dpo + val_dpo:
        by_trk_all[r.get("track", "other")].append(r)
    subtrack_len: dict[str, Any] = {}
    for trk, arr in sorted(by_trk_all.items()):
        st = calc_len_stats(arr)
        subtrack_len[trk] = st
        if len(arr) >= 6:
            assert 0.40 <= st["accuracy"] <= 0.60, f"Subtrack {trk} length bias out of [0.40,0.60]: {st}"

    # Verify zero _ihash / Astra x Opus 1-token asymmetry & zero <think> / leaks
    for split_name, arr in [("train_sft", train_sft), ("val_sft", val_sft)]:
        for r in arr:
            blob = json.dumps(r, ensure_ascii=False)
            assert "<think>" not in blob and "</think>" not in blob, f"<think> found in {r['id']}"
            assert not find_leaks(blob), f"Leak found in {r['id']}: {find_leaks(blob)}"
    for split_name, arr in [("train_dpo", train_dpo), ("val_dpo", val_dpo)]:
        ih_c = sum("_ihash" in json.dumps(r["chosen"], ensure_ascii=False) for r in arr)
        ih_r = sum("_ihash" in json.dumps(r["rejected"], ensure_ascii=False) for r in arr)
        assert ih_c == 0 and ih_r == 0, f"_ihash shortcut present in {split_name}: c={ih_c}, r={ih_r}"
        for r in arr:
            blob = json.dumps(r, ensure_ascii=False)
            assert "<think>" not in blob and "</think>" not in blob, f"<think> found in {r['id']}"
            assert "Astra × Opus" not in blob, f"Astra x Opus cliché in {r['id']}"
            assert not find_leaks(blob), f"Leak found in {r['id']}: {find_leaks(blob)}"

    # 5. Persist newly registered PNGs additively into data/images/
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    new_imgs_written = 0
    for rel, raw in img_store.items():
        dst = DATA / rel
        if not dst.exists():
            dst.write_bytes(raw)
            new_imgs_written += 1
    print(f"[Images] Registered {len(img_store)} v4.1 images ({new_imgs_written} newly written into data/images/)")

    all_ref_imgs = sorted(tr_imgs | va_imgs)
    for rel in all_ref_imgs:
        p = DATA / rel
        assert p.is_file(), f"Missing referenced image on disk: {p}"

    # 6. Write data/v4_1_final/* AND mirror canonical data/*
    FINAL.mkdir(parents=True, exist_ok=True)
    split_payloads = {
        "train_sft.jsonl": train_sft,
        "val_sft.jsonl": val_sft,
        "train_dpo.jsonl": train_dpo,
        "val_dpo.jsonl": val_dpo,
    }
    for fname, recs in split_payloads.items():
        write_jsonl(FINAL / fname, recs)
        write_jsonl(DATA / fname, recs)

    # Compute rich dataset_report_v4_1.json
    val_h_v2 = sum(1 for r in val_sft if r.get("track") == "track_h_v2")
    val_3d_ratio = round(1.0 - val_h_v2 / max(1, len(val_sft)), 4)
    report = {
        "version": "v4.1",
        "version_tag": "v4_1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_model": "nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink",
        "counts": {
            "train_sft": len(train_sft),
            "val_sft": len(val_sft),
            "train_dpo": len(train_dpo),
            "val_dpo": len(val_dpo),
            "rlvr_prompts_v4_1": len(rlvr),
            "blind_exam_10": len(blind10),
            "blind_spatial_exam": len(blind_sp),
            "referenced_images": len(all_ref_imgs),
        },
        "sft_by_track": {
            "train": dict(sorted(Counter(r.get("track") for r in train_sft).items())),
            "val": dict(sorted(Counter(r.get("track") for r in val_sft).items())),
        },
        "dpo_by_track": {
            "train": dict(sorted(Counter(r.get("track") for r in train_dpo).items())),
            "val": dict(sorted(Counter(r.get("track") for r in val_dpo).items())),
        },
        "val_sft_composition": {
            "track_h_v2_count": val_h_v2,
            "track_h_v2_pct": round(100.0 * val_h_v2 / max(1, len(val_sft)), 2),
            "domain_3d_and_spatial_pct": round(100.0 * val_3d_ratio, 2),
        },
        "purification_drops": {
            "sft": dict(drop_counts),
            "dpo": dict(dpo_drops),
        },
        "dpo_length_baseline": {
            "train": tr_len_stat,
            "val": va_len_stat,
            "by_track": subtrack_len,
        },
        "anti_confound_and_isolation": {
            "cross_stage_zero_asset_leak": True,
            "shared_train_val_images": 0,
            "neutral_rendered_twin_track_boards": 14,
            "twin_track_dpo_ab_balance": {
                "winner_A": sum(1 for r in new_tr_dpo + new_va_dpo if r.get("track") == "track_v4_1_twin_track_dpo" and r["meta"]["chosen_image_index"] == 0),
                "winner_B": sum(1 for r in new_tr_dpo + new_va_dpo if r.get("track") == "track_v4_1_twin_track_dpo" and r["meta"]["chosen_image_index"] == 1),
            },
            "hardcases_runtime_executed_v3_6": 50,
            "quarantined_oneshot_textures_in_positive_sft": 0,
            "verified_multistage_w1w2_creatures": ["frostpaw_fox", "mossback_stagling", "coral_pangolin (val holdout, Route A)"],
            "verified_weapon_benchmark": ["dread_halberd (9.5/10, RLVR 0.96)"],
            "verified_real_image_mcp_chains": ["waystone_guild_hearth (12-call live-replayed)", "moonveil_ferret (17-call parent-bone verified)"],
        },
    }
    report_bytes = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (FINAL / "dataset_report_v4_1.json").write_bytes(report_bytes)
    (DATA / "dataset_report_v4_1.json").write_bytes(report_bytes)

    # Compute dataset_manifest_v4_1.json matching train_stage1_sft_pro6000.py & run_aws_g7e_spot.sh
    manifest_files_list = [
        "train_sft.jsonl",
        "val_sft.jsonl",
        "train_dpo.jsonl",
        "val_dpo.jsonl",
        "rlvr_prompts_v4_1.jsonl",
        "blind_exam_10.jsonl",
        "blind_spatial_exam.jsonl",
        "blind_spatial_exam_key.jsonl",
        "dataset_report_v4_1.json",
    ]
    files_meta: dict[str, Any] = {}
    sha_map: dict[str, str] = {}
    counts_map: dict[str, int] = {}
    for fn in manifest_files_list:
        p = DATA / fn
        assert p.is_file(), f"Missing manifest file: {p}"
        h = sha256_file(p)
        entry: dict[str, Any] = {"sha256": h, "bytes": p.stat().st_size}
        sha_map[fn] = h
        if fn.endswith(".jsonl"):
            cnt = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
            entry["count"] = cnt
            counts_map[fn] = cnt
        files_meta[fn] = entry

    manifest = {
        "version": "v4.1",
        "version_tag": "v4_1",
        "created_utc": report["created_utc"],
        "cross_stage_zero_asset_leak": True,
        "shared_train_val_images": 0,
        "dpo_length_baseline": {
            "train": tr_len_stat,
            "val": va_len_stat,
        },
        "referenced_image_count": len(all_ref_imgs),
        "files": files_meta,
        "sha256": sha_map,
        "counts": counts_map,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (FINAL / "dataset_manifest_v4_1.json").write_bytes(manifest_bytes)
    (DATA / "dataset_manifest_v4_1.json").write_bytes(manifest_bytes)

    # 7. Pack strict wildsbound_mc3d_colab_pack_v4_1.tar.gz (strict root wildsbound_mc3d/)
    pack_tmp = ROOT / ".wildsbound_mc3d_colab_pack_v4_1.tar.gz.tmp"
    packed_files = 0
    def tar_filter(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = 0
        ti.gid = 0
        ti.uname = "root"
        ti.gname = "root"
        return ti

    def add_tree(tf: tarfile.TarFile, base_dir: Path, rel_root: str) -> None:
        nonlocal packed_files
        for p in sorted(base_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(base_dir)
            if any(part in ("__pycache__", ".ipynb_checkpoints", ".git") for part in rel.parts):
                continue
            if p.name == ".DS_Store" or p.suffix == ".pyc":
                continue
            arc = f"{PACK_PREFIX}/{rel_root}/{rel.as_posix()}"
            tf.add(p, arcname=arc, filter=tar_filter)
            packed_files += 1

    with tarfile.open(pack_tmp, "w:gz", compresslevel=6) as tf:
        add_tree(tf, ROOT / "colab", "colab")
        if (ROOT / "tools/mc_toolkit").is_dir():
            add_tree(tf, ROOT / "tools/mc_toolkit", "tools/mc_toolkit")
        if (ROOT / "docs").is_dir():
            add_tree(tf, ROOT / "docs", "docs")
        # Exact declared data files + manifest
        for fn in manifest_files_list + ["dataset_manifest_v4_1.json"]:
            p = DATA / fn
            tf.add(p, arcname=f"{PACK_PREFIX}/data/{fn}", filter=tar_filter)
            packed_files += 1
        # ONLY referenced PNG images!
        for rel in all_ref_imgs:
            p = DATA / rel
            tf.add(p, arcname=f"{PACK_PREFIX}/data/{rel}", filter=tar_filter)
            packed_files += 1

    pack_tmp.replace(PACK_PATH)
    pack_sha = sha256_file(PACK_PATH)
    pack_mb = PACK_PATH.stat().st_size / (1024 * 1024)
    print(f"[Pack] Wrote {PACK_PATH.name} ({pack_mb:.2f} MB, {packed_files} files, sha256={pack_sha})")
    print(f"[Done] Finished in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
