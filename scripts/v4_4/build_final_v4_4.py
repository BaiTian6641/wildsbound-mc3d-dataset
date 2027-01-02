#!/usr/bin/python3
"""Build, seal, verify, and pack Wildsbound MC-3D v4.4 deterministically.

Extends immutable `data/v4_3_final/*` (READ-ONLY) with all 6 locked /grill-me upgrades:
  0. Purges 3 legacy inverted DPO pairs where old flat-plastic Neon beat Astra
     (`v4_2_dpo_nh_02_fox_high_vs_astra`, `v4_2_dpo_nh_06_palico_high_van_vs_gold`,
      `v4_2_dpo_rsi_04_hive_t2_rsi_vs_gold_val`).
  1. Track A — `v5-lean` anti-defensive skills & 4 unshackled `Neon (High) + v5-lean`
     trajectories (`basalt_warder`, `Palico T2`, `Palico W1/W2`, `StatusToad`) +
     4 balanced `v5-lean` vs old over-constrained `v4` visual DPO pairs.
  2. Track B — Modular Apex Boss sub-modules (`rathalos_v3_5` & `nergigante` in `train`;
     `abyssal_lagiacrus` strictly isolated in `val`), `mc_kinematics.py` 2–3 clip batches,
     and real `REDTEAM_AUDIT_V1 (R1 FAIL) -> R2/R3/R4 PASS` multi-turn surgical rework
     SFT + visual DPO pairs.
  3. Track C — Pure human `16x16` JAPPA palette-indexed pixel-matrix SFT (`54` train +
     `12` val via `mc_pixel_grid.py`), `16` `mc-pixel-world` Agent-Callable JSON tool-call
     SFT records, and `20` (`16` train + `4` val) real visual DPO pairs contrasting crisp
     JAPPA pixel matrices against Wildsbound `a18eb73c` procedural PIL blob icons.
  4. Track D — Cold `5.0`-baseline anti-sycophancy Red-Team Critic SFT grounded in
     `Style-Card v1.1` Section 7.
  5. `rlvr_prompts_v4_4.jsonl` extending `v4.3` (`471 -> 499` prompts) with `14`
     `mc_kinematics_code_gate` + `14` `mc_pixel_grid_matrix` unseen prompts for RLVR v5.4.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
V4_3_FINAL = DATA / "v4_3_final"
V4_4_WORK = DATA / "v4_4_work"
V4_4_FINAL = DATA / "v4_4_final"
IMAGES_DIR = DATA / "images"
PACK_PATH = ROOT / "wildsbound_mc3d_colab_pack_v4_4.tar.gz"
PACK_PREFIX = "wildsbound_mc3d"

WILDSBOUND = Path("/Users/tianrui6641/Projects/Wildsbound")
MONSTERS = WILDSBOUND / "assets_src/monsters"
V5_LEAN_DIR = DATA / "v4_2_work/neon_high_v5_lean"
RSI_SKILLS_DIR = DATA / "v4_2_work/rsi_skills"
NEON_BENCH_DIR = DATA / "v4_2_work/neon_high_benchmark"
PIXEL_CACHE = V4_4_WORK / "pixel_grid_cache/pixel_grid_manifest.json"

PURGE_INVERTED_DPO_IDS = {
    "v4_2_dpo_nh_02_fox_high_vs_astra",
    "v4_2_dpo_nh_06_palico_high_van_vs_gold",
    "v4_2_dpo_rsi_04_hive_t2_rsi_vs_gold_val",
}

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/v4_2"))
sys.path.insert(0, str(ROOT / "colab/verifiers"))
from scrubber import find_leaks  # noqa: E402
from build_final_v4_2 import (  # noqa: E402
    BANNED_BOILERPLATE,
    approx_tok_gate1,
    clean_text,
    fence,
    fit_python_script_under_budget,
    load_jsonl,
    mk_dpo_msg,
    mk_msg,
    norm_asset,
    register_image,
    response_len,
    sha256_file,
    write_jsonl,
)
import mc_pixel_grid  # noqa: E402


SYS_V5_LEAN = (
    "你是 Wildsbound（Minecraft Dungeons × Cobblemon 风格）首席 3D 美术与技术美术专家。"
    "遵循极简原则驱动工艺：第一眼剪影、角色灵气与温暖手绘质感优先，仅守极简物理工程底线（纯方块、接地、零重叠 UV、零共面闪烁），"
    "绝不陷入防御性数值堆砌或机械塑料平涂。先给出精炼造型/材质思考，再输出完整可运行的 Python 实现。"
)

SYS_BOSS_MODULAR = (
    "你是 Wildsbound 大型复杂 Boss（300–600 块、60+ 骨骼、18 动作）模块化技术美术与生物力学动画专家。"
    "严禁单轮硬塞 1500 行单脚本；必须按解剖子模块（骨架躯干 / 头角颌 / 双壳翼膜 / 渐收棘刺）或每轮 2–3 条动画批次拆解，"
    "并优先调用洁净室 `mc_kinematics.py` 原语（严格负相移波浪、最短弧欧拉解缠、指定脚骨接地、链式帧错峰）消灭物理翻车。"
)

SYS_PIXEL_GRID = (
    "你是 Minecraft JAPPA × MC Dungeons × Cobblemon 首席 2D 像素画师。"
    "严禁调用 `PIL.ImageDraw` 的椭圆/矩形/多边形或 `sin/cos` 程序化噪点函数画糊成一团的图标！"
    "请先用 2D 空间思维规划轮廓、暖亮冷暗 OKLab 色板与像素簇，再输出严格可由 `mc_pixel_grid.compile_pixel_matrix` 编译的 16×16 调色板字符矩阵 JSON。"
)

SYS_PIXEL_WORLD = (
    "你是 Wildsbound 资产管线策划代理。面向批量 2D 物品/方块与 LabPBR 1.3 材质需求，"
    "请先给出简洁的物理与造型策划，再输出严格符合 `mc-pixel-world`（无 VAE 纯像素物理世界模型）API 契约的 JSON 调用参数。"
)

SYS_REDTEAM_CRITIC = (
    "你是 Wildsbound 冷启动零宽容红队审校官（Style-Card v1.1 第 7 节）。"
    "严禁拍马屁虚高打分（禁止使用空泛夸赞词），必须从中性 `5.0 / 10` 基准起步，逐像素、逐帧指出真实 P0/P1 缺陷并给出精确外科返修动作。"
)


def scrub(txt: str) -> str:
    t = clean_text(txt)
    t = re.sub(r"/Users/[^\s`'\"<>]+", "<WORKSPACE>", t)
    t = re.sub(r"192\.168\.\d+\.\d+", "<LAN_HOST>", t)
    t = re.sub(r"\b(?:baitian6641|tianrui6641|flare|polar)\b", "artist", t, flags=re.I)
    return t


def register_capped_image(src: Path, img_store: dict[str, bytes], max_side: int = 1536) -> str:
    """Register PNG capped to <= max_side px (cached by path+mtime for fast deterministic rebuilds)."""
    assert src.is_file(), f"Missing image: {src}"
    cache_dir = V4_4_WORK / "resized_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"{hashlib.md5(str(src).encode()).hexdigest()[:12]}_{src.stat().st_size}_{max_side}.png"
    cp = cache_dir / key
    if not cp.is_file():
        im = Image.open(src).convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        im.save(cp, format="PNG", optimize=True)
    return register_image(cp, img_store)


def extract_python_functions(py_path: Path, fn_keywords: tuple[str, ...], max_chars: int = 16000) -> str:
    """Extract focused modular functions from a large boss builder via AST (never dumps 100KB monoliths)."""
    src = py_path.read_text(encoding="utf-8", errors="replace")
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return scrub(src[:max_chars])
    picked: list[str] = []
    # Keep concise imports header
    header = [ln for ln in lines[:45] if ln.startswith(("import ", "from ", "def _"))]
    if header:
        picked.append("\n".join(header[:18]))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            nm = node.name.lower()
            if any(kw in nm for kw in fn_keywords):
                seg = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                picked.append(seg)
    joined = "\n\n".join(picked)
    if len(joined) < 400:
        joined = "\n".join(lines[:220])
    if len(joined) > max_chars:
        joined = joined[:max_chars].rsplit("\n", 1)[0] + "\n# ... (module excerpt capped for 20K budget)\n"
    return scrub(joined)


def balance_dpo_pair(
    rid: str,
    track: str,
    asset_key: str,
    imgs: list[str],
    prompt_text: str,
    chosen_think: str,
    chosen_body: str,
    rejected_think: str,
    rejected_body: str,
    want_chosen_longer: bool,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Ensure natural, non-boilerplate DPO length parity without padding clichés."""
    c_body, r_body = scrub(chosen_body), scrub(rejected_body)
    c_th, r_th = scrub(chosen_think), scrub(rejected_think)
    if want_chosen_longer and len(c_body) <= len(r_body):
        cut = max(36, len(c_body) - 18)
        r_body = r_body[:cut].rsplit("，", 1)[0].rstrip("。，、") + "。"
    elif (not want_chosen_longer) and len(c_body) >= len(r_body):
        cut = max(36, len(r_body) - 18)
        c_body = c_body[:cut].rsplit("，", 1)[0].rstrip("。，、") + "。"
    assert (len(c_body) > len(r_body)) == want_chosen_longer, f"Length balance failed for {rid}: c={len(c_body)} r={len(r_body)} want={want_chosen_longer}"
    return {
        "id": rid,
        "track": track,
        "asset_key": asset_key,
        "images": imgs,
        "prompt": [
            mk_dpo_msg("system", SYS_REDTEAM_CRITIC),
            mk_dpo_msg("user", scrub(prompt_text), n_images=len(imgs)),
        ],
        "chosen": [mk_dpo_msg("assistant", c_body, rc=c_th)],
        "rejected": [mk_dpo_msg("assistant", r_body, rc=r_th)],
        "meta": meta,
    }


def build_track_a_v5_lean(img_store: dict[str, bytes]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Track A: v5-lean anti-defensive skills + 4 unshackled Neon High builds + 4 visual DPO pairs."""
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []

    w1_skill = scrub((RSI_SKILLS_DIR / "skill_w1w2_mcd_cobblemon_v5_lean.md").read_text(encoding="utf-8"))
    t2_skill = scrub((RSI_SKILLS_DIR / "skill_t2_handpaint_mcd_v5_lean.md").read_text(encoding="utf-8"))

    # 4 unshackled v5-lean SFT records
    specs = [
        (
            "v4_4_v5lean_basalt_warder_w1w2",
            "v4_1_quarantine/basalt_warder",
            V5_LEAN_DIR / "w1w2_basalt_warder_v5_lean/Scripts/build_basalt_warder_w1w2.py",
            [V5_LEAN_DIR / "w1w2_basalt_warder_v5_lean/Reviews/W1W2/basalt_warder_v5_lean_dual.png"],
            f"请按照 `v5-lean` 去防御性雕刻原则，从零构建 MC 地下城重型火山傀儡 `basalt_warder` 的 Stage-1 W1/W2 素模脚本（目标：红石傀儡级肩背一体巨像、零露肩轴、粗壮前倾大拳、厚实分趾巨柱腿、透光胸炉与背百叶、+X 45°锐利红晶簇与 -X 三面垂挂立体苔藓）。\n\n参考原则：\n{w1_skill}",
            "摒弃过约束的方垫外壳禁令，聚焦 MC 地下城红石傀儡的一体巨像剪影：收紧腰胯拉开负空间、肩胸斜坡直接融为一体彻底消除露肩轴，用 5 枚 45° 菱形渐收红晶簇打破剪影，并在 -X 肩甲前/侧/后三面做出真实立体垂挂苔藓与透光 3 栏胸炉、3 叶背百叶。",
            "已完成 `basalt_warder` `v5-lean` Stage-1 W1/W2 素模与 2 姿势骨架（`141` 块纯方块、`18` 骨、单连通组件、零露肩轴、`384×384` `1.90 px/BB` 均匀 UV、透光胸炉与背百叶、三面垂挂立体苔藓）：",
        ),
        (
            "v4_4_v5lean_palico_t2",
            "npcs/palico_companion",
            V5_LEAN_DIR / "t2_palico_v5_lean/Scripts/paint_palico_t2_v5_lean.py",
            [V5_LEAN_DIR / "t2_palico_v5_lean/Reviews/T2/palico_t2_v5_lean_dual.png"],
            f"请在 100% 锁定几何与 UV 的前提下，按 `v5-lean` 去防御性手绘原则为 `Palico_Hope` 绘制 6 通道 LabPBR 1.3 贴图（严禁追求死板平涂塑料或机械梯度公式，重点做出蓬松冷象牙羊毛笔触、暖色虎斑猫脸与大眼高光、温润木纹希望锤与棱纹缝线帽顶）。\n\n参考原则：\n{t2_skill}",
            "摆脱 `quiet_grad_le16` / `mean_grad` 数值手铐：把猫脸暖蜂蜜虎斑与冷象牙羊毛拉开明度与色温对比，用 5×5 宝石感绿金渐变猫眼 + 左上高光 + 暖杏色腮红托起第一眼灵气，羊毛采用 3D 色簇与冷灰褐暗窝表现蓬松质感，同时保证 1,218 个 UV 岛 2px 外扩零漏缝与 6 通道物理分离。",
            "已完成 `Palico_Hope` `v5-lean` 6 通道 LabPBR 1.3 手绘贴图（几何/UV 100% 字节锁定，2px 无冲突外扩，零死黑死白）：",
        ),
        (
            "v4_4_v5lean_palico_w1w2",
            "npcs/palico_companion",
            V5_LEAN_DIR / "w1w2_palico_v5_lean/Scripts/build_palico_w1w2.py",
            [
                V5_LEAN_DIR / "w1w2_palico_v5_lean/Renders/final_rest_clay.png",
                V5_LEAN_DIR / "w1w2_palico_v5_lean/Renders/final_leap_clay.png",
            ],
            f"请按 `v5-lean` 去防御性原则构建 `Palico_Hope`（希望套艾露猫）Stage-1 W1/W2 素模与跳跃指路验模姿态（重点：大开脸萌系猫脸窗口、暖软紧凑飞行帽拒绝大灯罩吞脸、清晰三角领巾、粗壮英雄感希望大锤、完整背具与 S 形猫尾）。\n\n参考原则：\n{w1_skill}",
            "优先保证 MC 地下城 × Cobblemon 的 Q 萌头身比与第一眼表情窗口：压低过高的帽顶并打开正面脸框让大眼与 `:3` 猫嘴完整透光，将希望大锤自然外展至 `-X` 负空间避免与耳罩穿模，完整构建木桶背包、左铁壶、导虫灯、钓竿鱼饵与 3 节 S 形翘尾。",
            "已完成 `Palico_Hope` `v5-lean` Stage-1 W1/W2 素模（`148` 块纯方块、`18` 骨、`Y=0` 接地、`512×512` `5.0 px/u` 零重叠 UV 与干净 `01_pose_leap_point` 验模姿态）：",
        ),
        (
            "v4_4_v5lean_status_toad_w1w2",
            "endemic/status_toad",
            V5_LEAN_DIR / "w1w2_status_toad_v5_lean/Scripts/build_status_toad_w1w2.py",
            [
                V5_LEAN_DIR / "w1w2_status_toad_v5_lean/Renders/status_toad_rest_clay.png",
                V5_LEAN_DIR / "w1w2_status_toad_v5_lean/Renders/status_toad_inflated_clay.png",
            ],
            f"请按 `v5-lean` 去防御性原则构建 `StatusToad`（瓦斯蛙）Stage-1 W1/W2 素模与整躯河豚圆球充气骨架（严禁机械套用哺乳动物禁突眼规则；还原 Cobblemon 风格立体蛙眼、宽蛙嘴、厚实三趾短腿、4 棘高膜背帆与实心 3 阶方球充气）。\n\n参考原则：\n{w1_skill}",
            "尊重蛙类物种解剖：精简至 68 块厚实干净大块体（不做百块碎楔），保留高辨识度立体蛙眼与后掠眉角、宽大蛙嘴沟与厚实三趾脚掌，并内置 7 块 3 阶轴对齐实心内胆驱动整躯圆球充气，彻底杜绝背面裂沟与分离白球。",
            "已完成 `StatusToad` `v5-lean` Stage-1 W1/W2 素模与三态验模（`68` 块纯方块、`19` 骨、`256×256` 零重叠 UV、静息 `Y=0` 落地、充气 `Y=0.02` 一体圆球零裂沟）：",
        ),
    ]
    for rid, akey, py_p, img_paths, uprompt, think, intro in specs:
        assert py_p.is_file(), f"Missing v5-lean script: {py_p}"
        code = scrub(fit_python_script_under_budget(py_p, max_code_tokens=18200))
        rel_imgs = [register_capped_image(p, img_store) for p in img_paths]
        ans = f"{intro}\n\n{fence('python', code)}"
        sft.append({
            "id": rid,
            "track": "track_c_v4_4_v5lean_unshackled",
            "asset_key": akey,
            "images": rel_imgs,
            "messages": [
                mk_msg("system", SYS_V5_LEAN),
                mk_msg("user", uprompt, n_images=len(rel_imgs)),
                mk_msg("assistant", ans, rc=think),
            ],
            "meta": {"source_model": "gemini-4-neon-high", "skill": "v5-lean"},
        })

    # 4 visual DPO pairs: v5-lean (chosen) vs old over-constrained v4 (rejected), 2/4 longer balance & 2/4 A/B balance
    dpo_specs = [
        (
            "v4_4_dpo_v5lean_01_basalt_w1w2",
            "v4_1_quarantine/basalt_warder",
            V5_LEAN_DIR / "w1w2_basalt_warder_v5_lean/Reviews/W1W2/basalt_warder_v5_lean_dual.png",
            NEON_BENCH_DIR / "eval_basalt_warder_w1w2_4way/cand_B2_dual.png",
            True,
            True,
            "玄武岩守卫 W1/W2 素模对比",
            "图 A 展现完整的 MC 地下城红石傀儡体量：肩背一体厚重无露轴、前倾大拳与厚实分趾巨柱腿、透光 3 栏胸炉与 3 叶背百叶，+X 45° 锐利红晶簇与 -X 三面垂挂立体苔藓形成强对比；图 B 被过约束的软壳禁令束缚成了灰白直筒与方垫苔藓、假搓衣板背栅，明显逊色。",
            "图 B 的浅灰方块表面更平整规整、轮廓棱角收敛，肩甲与背部处理较为克制紧凑，适合作为偏简洁的保守素模方案继续推进。",
        ),
        (
            "v4_4_dpo_v5lean_02_palico_t2",
            "npcs/palico_companion",
            V5_LEAN_DIR / "t2_palico_v5_lean/Reviews/T2/palico_t2_v5_lean_dual.png",
            NEON_BENCH_DIR / "eval_palico_t2_5way/cand_P2_dual.png",
            False,
            False,
            "艾露猫希望套 T2 6通道 LabPBR 对比",
            "图 B（去梯度枷锁版）明显胜出：冷象牙羊毛呈现蓬松手绘色簇，暖蜂蜜虎斑脸与大眼高光瞬间拉开面部焦点，橄榄帽顶缝线与温润木纹希望锤层次丰富；图 A 因死守静谧留白梯度数值把毛绒画成了平涂死白塑料，眼睛也偏小失神。",
            "图 A 表面过渡极为干净平滑，羊毛与面部色区保持高度统一的静谧大块留白，没有多余笔触起伏，且背具各部件分区界限分明，整体看起来更接近低噪点工业渲染规范，因此优先推荐图 A 作为当前阶段的标准材质基线。",
        ),
        (
            "v4_4_dpo_v5lean_03_palico_w1w2",
            "npcs/palico_companion",
            V5_LEAN_DIR / "w1w2_palico_v5_lean/Renders/final_rest_clay.png",
            NEON_BENCH_DIR / "eval_palico_w1w2_4way/cand_C1_clay.png",
            True,
            False,
            "艾露猫希望套 W1/W2 素模对比",
            "图 B 彻底摆脱大灯罩雪人问题：帽檐紧凑圆润、正面大开脸让萌猫五官清晰透亮，配有标志性三角领巾与外展粗壮的英雄感希望大锤，整体比例贴合 MC 地下城 × Cobblemon；图 A 宽大平直帽罩把脸压成一条暗缝，锤子偏细小。",
            "图 A 的外撇帽檐呈大面积连续斜坡，整体轮廓呈对称金字塔形，颈部无额外三角领巾叠加，视觉上更简约工整。",
        ),
        (
            "v4_4_dpo_v5lean_04_status_toad_w1w2",
            "endemic/status_toad",
            V5_LEAN_DIR / "w1w2_status_toad_v5_lean/Renders/status_toad_rest_clay.png",
            NEON_BENCH_DIR / "eval_status_toad_w1w2_4way/cand_T3_clay.png",
            False,
            True,
            "瓦斯蛙 W1/W2 素模对比",
            "图 A 仅用 68 块厚实干净大块体还原了 Cobblemon 敦实角蛙的立体蛙眼、宽大蛙嘴与三趾壮腿，一眼可读；图 B 盲目套用禁突眼规则把青蛙做成尖嘴无脸石刺猬且块面细碎。",
            "图 B 采用 137 块斜切小块紧密贴合出陡峭的 45° 尖吻楔形轮廓，并将眼眶完全藏于眉角阴影内以实现零凸出结构，同时通过高密度斜面拼接提高几何还原度，因此在严格轮廓吻合度上优先推荐图 B 作为素模标准。",
        ),
    ]
    for rid, akey, win_p, lose_p, chosen_is_a, want_longer, title, c_txt, r_txt in dpo_specs:
        w_rel = register_capped_image(win_p, img_store)
        l_rel = register_capped_image(lose_p, img_store)
        imgs = [w_rel, l_rel] if chosen_is_a else [l_rel, w_rel]
        prompt = (
            f"请作为冷启动审校官，从 **Minecraft Dungeons × Cobblemon 第一眼美术灵气与体量感** 对比图 A 与图 B（{title}），"
            "选出真正适合入训与生产的优胜方案，并指出落败方因过度防御性规则导致的具体视觉缺陷。"
        )
        dpo.append(
            balance_dpo_pair(
                rid=rid,
                track="track_v4_4_v5lean_dpo",
                asset_key=akey,
                imgs=imgs,
                prompt_text=prompt,
                chosen_think="以第一眼游戏成品观感为核心，拒绝用平涂塑料或机械条款打勾否定鲜活造型与笔触。",
                chosen_body=c_txt,
                rejected_think="机械核对数值阈值与保守合规条款，忽视整体艺术表现力。",
                rejected_body=r_txt,
                want_chosen_longer=want_longer,
                meta={"chosen_image_index": 0 if chosen_is_a else 1, "chosen_source": "neon-high-v5-lean", "rejected_source": "neon-high-v4-overconstrained"},
            )
        )

    return sft, dpo


def build_track_b_d_monsters(
    img_store: dict[str, bytes],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Track B (Modular Boss + mc_kinematics + R1->R4 Rework) & Track D (Cold 5.0 Red-Team Critic).

    train: `rathalos_v3_5` + `nergigante`
    val (strictly isolated holdout): `abyssal_lagiacrus`
    """
    tr_sft: list[dict[str, Any]] = []
    va_sft: list[dict[str, Any]] = []
    tr_dpo: list[dict[str, Any]] = []
    va_dpo: list[dict[str, Any]] = []

    nerg = MONSTERS / "nergigante"
    lagi = MONSTERS / "abyssal_lagiacrus"
    rath = MONSTERS / "rathalos_v3_5"

    # 1. Modular Boss Sub-Assembly & mc_kinematics SFT (train: nergigante + rathalos_v3_5; val: abyssal_lagiacrus)
    mod_specs = [
        # (split, id, asset_key, script_path, fn_keywords, imgs, prompt, think, intro)
        (
            "train", "v4_4_boss_mod_nerg_head_horns_spikes", "monsters/nergigante",
            nerg / "Scripts/build_nergigante_w1w2.py",
            ("head", "horn", "jaw", "spike"),
            [nerg / "Reviews/W1W2_R4/W1W2_R4_02_head_ramhorns_snout_claws_and_tail_macro.png"],
            "面对 599 块大型古龙 `nergigante`（灭尽龙），严禁单轮写完 1500 行总脚本。请仅编写**头部/粗壮盘羊双角/下颌与 2 阶渐收棘刺子模块**（杜绝冰棍刺阵列，确保零裸多轴块并可挂载到 84 骨母骨架）。",
            "按解剖子模块拆解复杂度：先扩宽盘羊角基座 1.5× 沿眉弓外展再螺旋回勾，将原本均粗矩形冰棍刺改为粗根+尖梢 2 阶渐收方块簇（亦可直接复用 `mc_kinematics.build_tapered_spike_cluster`），保持单轴骨嵌套零裸多轴块。",
            "以下为灭尽龙 `W1W2 R4` 头部、粗基盘羊双角与 2 阶渐收棘刺子模块实现：",
        ),
        (
            "train", "v4_4_boss_mod_nerg_wings_membrane", "monsters/nergigante",
            nerg / "Scripts/build_nergigante_w1w2.py",
            ("wing", "membrane", "skin", "torso"),
            [nerg / "Reviews/W1W2_R4/W1W2_R4_03_broad_tattered_wings_divebomb_and_tapered_3stage_spikes.png"],
            "请为灭尽龙 `nergigante` 编写**拱背肩胛躯干 + 双壳连续蒙皮翼膜（RFC-0004）子模块**，要求翼展与弦宽充足、背腹独立 UV 岛且在俯冲极姿下无翻面退化。",
            "大型古龙翼膜必须用 0.20 BB 双壳连续蒙皮而非硬纸板方块，同时在躯干模块拉高肩胛拱峰、收紧骨盆形成捕食者流线，确保后续 96Hz 翼膜面积比稳定落在 `[0.35x, 2.20x]`。",
            "以下为灭尽龙拱背躯干与双壳蒙皮翼膜子模块实现：",
        ),
        (
            "train", "v4_4_boss_mod_nerg_t2_obsidian_wings", "monsters/nergigante",
            nerg / "Scripts/build_nergigante_t2.py",
            ("ramp", "wing", "hide", "horn", "spike"),
            [nerg / "Reviews/T2_R2/T2_R2_02_head_horns_eye_wings_and_3stage_spikes_macro.png"],
            "针对灭尽龙 `T2 R1` 出现的三角函数波点翼膜（`sin(u*21)*cos(v*15)`）与葡萄紫/泡泡糖粉跑偏配色，请重写**黑曜炭岩体表 + JAPPA 手绘色簇翼膜 + 暗尖盘羊角纹理子模块**。",
            "彻底删除所有 `sin/cos` 雷达波点循环，将主色板拉回低饱和火山黑曜炭黑（`L 14–48`）与暗酒红瘀伤胸腹，盘羊角加纵向条纹、横环与暗炭尖端，翼膜背腹统一 2×2/3×2 手绘色簇并保持 `R_std >= 20` 真实粗糙度分层。",
            "以下为灭尽龙 `T2 R2` 火山黑曜体表与手绘色簇翼膜子模块：",
        ),
        (
            "train", "v4_4_boss_mod_nerg_a1_kinematics_batch", "monsters/nergigante",
            nerg / "Scripts/build_nergigante_a1.py",
            ("divebomb", "slam", "walk", "gallop", "ground", "unwrap", "stagger"),
            [nerg / "Reviews/A1_R3/A1_R3_02_divebomb_4phase_topple_sleep_death_and_curves.png"],
            "请为灭尽龙编写**高危核心动作批次（`01 walk` / `02 gallop` / `04 double_paw_slam` / `11 divebomb`）**，结合 `mc_kinematics.py` 原语根治欧拉万向锁炸翼、全骨同帧僵直与盲目全局 `min_y` 悬空脚。",
            "大怪 18 条动画严禁一次堆砌；本批聚焦 4 条高危战斗动作：用 `mc_kinematics.euler_unwrap_keyframes(..., max_step_deg=85)` 拆出 2 段展翼过渡（`max_wing_euler_step = 56° < 90°`），用 `solve_planted_root_y` 仅按承重脚骨反解接地，用 `stagger_chain_timestamps` 错开骨盆→胸→头→尾 2–6 帧，并把 `11 divebomb` 棘刺爆碎精准对齐 `F62` 砸地帧。",
            "以下为灭尽龙 `A1 R3` 核心 4 动作运动学批次实现：",
        ),
        (
            "train", "v4_4_boss_mod_rathalos_v35_head_wings", "monsters/rathalos_v3_5",
            rath / "Scripts/build_rathalos_v3_5_w1w2.py",
            ("head", "crest", "wing", "membrane", "tail"),
            [rath / "Reviews/W1W2/W1W2_01_silhouette_ortho_and_hunter_scale.png"] if (rath / "Reviews/W1W2/W1W2_01_silhouette_ortho_and_hunter_scale.png").is_file() else [],
            "请为 `rathalos_v3_5`（雄火龙 v3.5）编写**头冠尖喙 + 飞龙双翼蒙皮 + 棘尾子模块**，遵循 MCD × Cobblemon 立体块面语言与零多轴裸块规范。",
            "雄火龙需突出后掠尖冠、修长上颌鼻棘与宽大双壳翼膜，采用单轴骨嵌套保证无裸多轴方块，翼指骨枢纽落在真实膜面折叠线上。",
            "以下为 `rathalos_v3_5` 头冠、双翼蒙皮与棘尾子模块：",
        ),
        (
            "train", "v4_4_boss_mod_rathalos_v35_t2_scales", "monsters/rathalos_v3_5",
            rath / "Scripts/build_rathalos_v3_5_t2.py",
            ("scale", "wing", "membrane", "belly", "head"),
            [rath / "Reviews/T2/T2_01_turnaround_and_world_cohesion.png"] if (rath / "Reviews/T2/T2_01_turnaround_and_world_cohesion.png").is_file() else [],
            "请为 `rathalos_v3_5` 编写**赤红龙鳞 + 斑驳火纹翼膜 LabPBR 1.3 纹理子模块**，保持 JAPPA 4-Step 暖亮冷暗色簇与真实粗糙度分离。",
            "龙鳞采用大跨度暖红至深棕冷暗的色相偏移，单鳞内反差控制在 10–15% 避免棋盘噪点，翼膜斑纹顺翼指走向手绘色团且零程序化网格循环。",
            "以下为 `rathalos_v3_5` 赤红龙鳞与翼膜 LabPBR 子模块：",
        ),
        # VAL HOLDOUT: abyssal_lagiacrus (100% isolated in val!)
        (
            "val", "v4_4_boss_mod_lagi_shockers_hood_val", "monsters/abyssal_lagiacrus",
            lagi / "Scripts/build_abyssal_lagiacrus_w1w2.py",
            ("shocker", "crystal", "hood", "head", "tail"),
            [lagi / "Reviews/W1W2_R4/W1W2_R4_02_head_hood_shockers_neck_claws_and_tail_macro.png"],
            "面对 66 骨两栖海龙 `abyssal_lagiacrus`（冥海龙），请单独编写**背电晶簇（替换 4×4 荧光灯管阵列）+ 眼镜蛇头冠 + 尖矛海蛇尾鳍子模块**。",
            "彻底废除 16–20 根均粗竖直冰棍数组，改用 2 对（4–6 根）宽基座、后掠 30°–50° 的多面渐收大晶簇配合次级碎晶，抬高头冠支撑角 +18°–28°，并将尾尖 `tail_4..6` 收束成锐利海蛇矛鳍。",
            "以下为冥海龙 `W1W2 R4` 背电晶簇、头冠与矛尾子模块：",
        ),
        (
            "val", "v4_4_boss_mod_lagi_t2_obsidian_crystals_val", "monsters/abyssal_lagiacrus",
            lagi / "Scripts/build_abyssal_lagiacrus_t2.py",
            ("crystal", "carapace", "plastron", "membrane"),
            [lagi / "Reviews/T2_R2/T2_R2_02_head_hood_eye_jaw_shockers_membranes_and_claws_macro.png"],
            "针对冥海龙 `T2 R1` 出现的电晶四边黑描边牢笼、百叶窗腹甲与牛仔布洗白蓝甲壳，请重写**深渊黑曜靛蓝甲壳 + 底座单边暗壕电晶 + 手绘腹甲子模块**。",
            "把甲壳压回深渊黑曜黑靛（`#0B0E18 -> #161E34 -> #223258`），将 `1px` 暗护壕严格限定在晶体插入甲壳的底座接缝（绝不给独立晶面四边画黑框），删除腹甲 `for ry` 直线百叶窗改画手绘岩Ivory 色团，并将双眼改为冥海龙标志性的灼热绯红竖瞳。",
            "以下为冥海龙 `T2 R2` 深渊黑曜甲壳与电晶纹理子模块：",
        ),
        (
            "val", "v4_4_boss_mod_lagi_a1_swim_vortex_kinematics_val", "monsters/abyssal_lagiacrus",
            lagi / "Scripts/build_abyssal_lagiacrus_a1.py",
            ("swim", "vortex", "wave", "slither", "roar", "hipcheck"),
            [lagi / "Reviews/A1_R3/A1_R3_01_underwater_3d_swim_and_vortex_board.png"],
            "请为冥海龙编写**水下巡游 + 漩涡蓄力 + 陆地鳄步核心动画批次**，使用 `mc_kinematics.py` 原语根治 `sin(th + k*s)` 倒着游、四肢外撇蜘蛛腿、陆地 6 条动作忘 K 腿与微波炉刚体旋转。",
            "严格使用 `mc_kinematics.traveling_wave(..., direction='head_to_tail')` 保证 `sin(th - k*s)` 从头颈向尾尖推进（`-2π` 总相移，振幅从胸 3° 递增至尾尖 22°），水下四肢后收贴胁 `-75°..-85°`，陆地鳄步 4 相位逐关节 K 帧并错开链式帧差。",
            "以下为冥海龙 `A1` 水下波浪与陆地鳄步运动学批次：",
        ),
    ]
    for split, rid, akey, py_p, kws, img_ps, uprompt, think, intro in mod_specs:
        if not py_p.is_file():
            continue
        code = extract_python_functions(py_p, kws, max_chars=15500)
        rel_imgs = [register_capped_image(p, img_store) for p in img_ps if p.is_file()]
        rec = {
            "id": rid,
            "track": "track_b_v4_4_modular_boss",
            "asset_key": akey,
            "images": rel_imgs,
            "messages": [
                mk_msg("system", SYS_BOSS_MODULAR),
                mk_msg("user", uprompt, n_images=len(rel_imgs)),
                mk_msg("assistant", f"{intro}\n\n{fence('python', code)}", rc=think),
            ],
            "meta": {"uses_mc_kinematics": "a1_" in rid or "kinematics" in rid},
        }
        (tr_sft if split == "train" else va_sft).append(rec)

    # 2. Track D — Cold 5.0-Baseline Anti-Sycophancy Red-Team Critic SFT (train: nergigante; val: abyssal_lagiacrus)
    nerg_audit = scrub((nerg / "Reviews/REDTEAM_AUDIT_V1.md").read_text(encoding="utf-8"))
    lagi_audit = scrub((lagi / "Reviews/REDTEAM_AUDIT_V1.md").read_text(encoding="utf-8"))

    tr_sft.append({
        "id": "v4_4_redteam_critic_nergigante_v1",
        "track": "track_d_v4_4_cold_redteam_critic",
        "asset_key": "monsters/nergigante",
        "images": [
            register_capped_image(nerg / "Reviews/W1W2/W1W2_01_silhouette_ortho_and_hunter_scale.png", img_store),
            register_capped_image(nerg / "Reviews/T2/T2_02_head_horns_eye_wings_and_3stage_spikes_macro.png", img_store),
            register_capped_image(nerg / "Reviews/A1/A1_02_divebomb_4phase_aerial_and_curves.png", img_store),
        ],
        "messages": [
            mk_msg("system", SYS_REDTEAM_CRITIC),
            mk_msg("user", "请对 `nergigante`（灭尽龙）初版三阶段成果（W1W2 / T2 / A1）执行冷启动零宽容红队审校。禁止拍马屁虚高分，从中性 `5.0 / 10` 起步，逐项列出 P0/P1 阻断项与精确代码修复方案。", n_images=3),
            mk_msg("assistant", nerg_audit, rc="必须剥离自动化指标全绿的确认偏误，从 5.0 基准逐图逐帧核验：翼膜面积比 0.007x-9.070x 欧拉炸翼、22帧静止雕像、垂直电梯俯冲、均粗冰棍刺与 sin/cos 波点翼膜均属 P0 驳回项。"),
        ],
        "meta": {"baseline_score_start": 5.0, "verdict": "FAIL"},
    })
    va_sft.append({
        "id": "v4_4_redteam_critic_lagiacrus_v1_val",
        "track": "track_d_v4_4_cold_redteam_critic",
        "asset_key": "monsters/abyssal_lagiacrus",
        "images": [
            register_capped_image(lagi / "Reviews/W1W2/W1W2_02_head_hood_jaw_shockers_and_webbed_claws_macro.png", img_store),
            register_capped_image(lagi / "Reviews/T2/T2_02_head_hood_eye_jaw_shockers_membranes_and_claws_macro.png", img_store),
            register_capped_image(lagi / "Reviews/A1/A1_01_underwater_3d_swim_and_vortex_board.png", img_store),
        ],
        "messages": [
            mk_msg("system", SYS_REDTEAM_CRITIC),
            mk_msg("user", "请对 `abyssal_lagiacrus`（冥海龙）初版三阶段成果（W1W2 / T2 / A1）执行冷启动零宽容红队审校。禁止虚高放行，从中性 `5.0 / 10` 起步，列出全部 P0/P1 阻断项与修复方案。", n_images=3),
            mk_msg("assistant", lagi_audit, rc="冷启动逐帧核查：水下巡游波形相位写反（+k*s 倒着游）、陆地 6 条动作完全没 K 腿、微波炉 360° 刚体自旋、4×4 荧光管电晶阵列、电晶四边黑框与牛仔布洗白蓝甲壳均为直接 P0 阻断。"),
        ],
        "meta": {"baseline_score_start": 5.0, "verdict": "FAIL"},
    })

    # 3. Visual Red-Team R4/R2/R3 (PASS) vs R1 (FAIL) DPO Pairs (3 train nergigante + 3 val abyssal_lagiacrus = 6 pairs, 3/6 longer!)
    boss_dpo_specs = [
        (
            "train", "v4_4_dpo_boss_01_nerg_w1w2_r4_vs_r1", "monsters/nergigante",
            nerg / "Reviews/W1W2_R4/W1W2_R4_02_head_ramhorns_snout_claws_and_tail_macro.png",
            nerg / "Reviews/W1W2/W1W2_02_ram_horns_eyes_jaw_forearms_and_tail_macro.png",
            True, True, "灭尽龙 W1W2 头部盘羊角与棘刺（R4 返修 vs R1 初版）",
            "图 A（R4 返修版）彻底治好了 R1 的均粗冰棍刺与细折盘羊角：盘羊角基座扩宽 1.5× 浑厚扫出，全身棘刺改为宽根尖梢 2 阶渐收簇，前肢肌理与掠食者弯爪更有压迫感；图 B（R1）棘刺像排成排的矩形冰棍棒、角根单薄。",
            "图 B 的棘刺粗细规格统一整齐，角部线条偏纤细利落，整体块面排布更规则易于程序化批量复用。",
        ),
        (
            "train", "v4_4_dpo_boss_02_nerg_t2_r2_vs_r1", "monsters/nergigante",
            nerg / "Reviews/T2_R2/T2_R2_02_head_horns_eye_wings_and_3stage_spikes_macro.png",
            nerg / "Reviews/T2/T2_02_head_horns_eye_wings_and_3stage_spikes_macro.png",
            False, False, "灭尽龙 T2 黑曜岩体表与翼膜（R2 返修 vs R1 初版）",
            "图 B（R2）删掉 `sin/cos` 雷达波点翼膜与葡萄紫/泡泡糖粉，回归深沉火山黑曜炭岩、暗酒红瘀伤与暗尖纵纹盘羊角，手绘色簇统一耐看；图 A（R1）翼膜充满程序化数学波点与违和亮紫色。",
            "图 A 的高饱和紫粉撞色在远距离下明暗对比更加跳脱醒目，翼膜上规律分布的几何斑点与弧带纹理结构感强，能够在无需复杂手绘笔刷的情况下提供高密度细节观感，因此优先保留图 A 配色方案。",
        ),
        (
            "train", "v4_4_dpo_boss_03_nerg_a1_r3_vs_r1", "monsters/nergigante",
            nerg / "Reviews/A1_R3/A1_R3_02_divebomb_4phase_topple_sleep_death_and_curves.png",
            nerg / "Reviews/A1/A1_02_divebomb_4phase_aerial_and_curves.png",
            True, True, "灭尽龙 A1 俯冲破棘与倒地蜷眠（R3 返修 vs R1 初版）",
            "图 A（R3）解决了 R1 灾难级的欧拉炸翼（`0.007x–9.070x -> 0.379x–2.113x`）与垂直电梯俯冲：起跳蓄力明确、`-74°` 陡俯冲并在 `F62` 砸地帧精准爆棘、睡眠形成真实 C 形蜷缩且全 18 动作链式错峰；图 B（R1）僵直平降且翼膜翻转。",
            "图 B 保持平缓稳定的机身姿态与统一同步的关键帧节点，曲线结构简单对称，运动轨迹可预测性更高。",
        ),
        (
            "val", "v4_4_dpo_boss_04_lagi_w1w2_r4_vs_r1_val", "monsters/abyssal_lagiacrus",
            lagi / "Reviews/W1W2_R4/W1W2_R4_02_head_hood_shockers_neck_claws_and_tail_macro.png",
            lagi / "Reviews/W1W2/W1W2_02_head_hood_jaw_shockers_and_webbed_claws_macro.png",
            False, False, "冥海龙 W1W2 背电晶簇与头冠（R4 返修 vs R1 初版）",
            "图 B（R4）把 4×4 荧光灯管阵列重雕为宽基后掠 30°–50° 的纪念碑级多面电晶尖簇，抬高眼镜蛇头冠并收尖海蛇矛尾，彻底具备深渊海龙霸气；图 A（R1）背部插满细直小棍、头冠扁平。",
            "图 A 背部采用 4 排均匀密集的竖直电晶阵列，排列整齐且单块体尺寸一致，配合水平展平的头冠与方正爪部结构能够最大化降低建模复杂度并保持对称均衡，因此推荐图 A 作为基础造型。",
        ),
        (
            "val", "v4_4_dpo_boss_05_lagi_t2_r2_vs_r1_val", "monsters/abyssal_lagiacrus",
            lagi / "Reviews/T2_R2/T2_R2_02_head_hood_eye_jaw_shockers_membranes_and_claws_macro.png",
            lagi / "Reviews/T2/T2_02_head_hood_eye_jaw_shockers_membranes_and_claws_macro.png",
            True, True, "冥海龙 T2 深渊黑曜甲壳与电晶（R2 返修 vs R1 初版）",
            "图 A（R2）将洗白牛仔蓝压回深渊黑曜黑靛配克制电蓝脊光与绯红竖瞳，移除电晶四边黑描边牢笼（仅底座 1px 暗壕）并用手绘岩色团取代百叶窗腹甲；图 B（R1）满眼黑框晶体与程序横条纹。",
            "图 B 偏亮的钴蓝甲壳与每片晶体四边完整黑框使边缘轮廓在浅色背景下更清晰，横向规律腹甲线条也显得更整洁。",
        ),
        (
            "val", "v4_4_dpo_boss_06_lagi_a1_r3_vs_r1_val", "monsters/abyssal_lagiacrus",
            lagi / "Reviews/A1_R3/A1_R3_01_underwater_3d_swim_and_vortex_board.png",
            lagi / "Reviews/A1/A1_01_underwater_3d_swim_and_vortex_board.png",
            False, False, "冥海龙 A1 水下巡游与 C 环漩涡（R3 返修 vs R1 初版）",
            "图 B（R3）修正了倒着游的波浪相位（严格 `sin(th - k*s)` 头向尾推进）、四肢流线后收贴胁并盘出真正 3D C 环漩涡；图 A（R1）四肢僵直外撇如蜘蛛且微波炉刚体旋转。",
            "图 A 水下四肢始终向两侧平展保持大面积轮廓覆盖，且漩涡蓄力阶段躯干姿态稳定不变仅做整体水平旋转，画面主体重心居中、不易在旋转过程中产生视角遮挡，因此判定图 A 更稳定。",
        ),
    ]
    for split, rid, akey, win_p, lose_p, chosen_is_a, want_longer, title, c_txt, r_txt in boss_dpo_specs:
        w_rel = register_capped_image(win_p, img_store)
        l_rel = register_capped_image(lose_p, img_store)
        imgs = [w_rel, l_rel] if chosen_is_a else [l_rel, w_rel]
        prompt = (
            f"请作为冷启动红队审校官对比大型 Boss 返修前后图板（{title}），"
            "从真实造型压迫感、JAPPA 去 AI 手绘质感与生物力学运动逻辑出发选出优胜版，严禁因局部整齐或指标合规而误判。"
        )
        rec = balance_dpo_pair(
            rid=rid,
            track="track_v4_4_boss_redteam_dpo",
            asset_key=akey,
            imgs=imgs,
            prompt_text=prompt,
            chosen_think="结合红队逐帧/逐像素缺陷清单，确认返修版彻底消灭了冰棍刺/波点/黑框/倒游/炸翼等 P0 硬伤。",
            chosen_body=c_txt,
            rejected_think="仅看局部整齐度而忽略了严重的美术跑偏与物理穿帮。",
            rejected_body=r_txt,
            want_chosen_longer=want_longer,
            meta={"chosen_image_index": 0 if chosen_is_a else 1, "stage_comparison": title},
        )
        (tr_dpo if split == "train" else va_dpo).append(rec)

    return tr_sft, va_sft, tr_dpo, va_dpo


def build_track_c_pixel_grid(
    img_store: dict[str, bytes],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Track C: Pure human JAPPA 16x16 pixel-matrix SFT + mc-pixel-world JSON calls + 20 blob-vs-gold DPO pairs."""
    assert PIXEL_CACHE.is_file(), f"Run extract_pixel_grid_gold_and_blobs.py first: {PIXEL_CACHE}"
    manifest = json.loads(PIXEL_CACHE.read_text(encoding="utf-8"))

    tr_sft: list[dict[str, Any]] = []
    va_sft: list[dict[str, Any]] = []
    tr_dpo: list[dict[str, Any]] = []
    va_dpo: list[dict[str, Any]] = []

    # 1. Direct 16x16 Palette-Indexed Pixel Matrix SFT (54 train + 12 val)
    for rec in manifest["gold_records"]:
        split = rec["split"]
        stem = rec["stem"]
        akey = f"pixel_grid_{split}/{stem}"
        card_rel = register_capped_image(Path(rec["card"]), img_store, max_side=512)
        audit = rec["audit"]
        payload = {"palette": rec["palette"], "rows": rec["rows"]}
        think = (
            f"目标为 Minecraft JAPPA 风格 `16×16` 透明物品图标 `{stem}`。禁止使用 PIL 椭圆/矩形或三角噪点涂抹，"
            f"直接在 `16×16` 像素网格中规划清晰剪影（实体占比 `{audit['fill_ratio']*100:.1f}%`，`{audit['unique_colors']}` 色暖亮冷暗 OKLab 色板，"
            f"亮度跨度 `{audit['oklab_l_span']}`），保证硬透明边缘、零孤立 1px 飞点与零死黑/死白。"
        )
        ans = (
            f"以下为 `{stem}` 的 `16×16` 调色板像素矩阵（可直接通过 `mc_pixel_grid.compile_pixel_matrix` 编译为硬 Alpha RGBA PNG）：\n\n"
            f"{fence('json', json.dumps(payload, ensure_ascii=False, indent=2))}"
        )
        item = {
            "id": f"v4_4_pxgrid_{split}_{stem}",
            "track": "track_c_v4_4_pixel_grid_matrix",
            "asset_key": akey,
            "images": [card_rel],
            "messages": [
                mk_msg("system", SYS_PIXEL_GRID),
                mk_msg(
                    "user",
                    f"请参考附图的 Minecraft JAPPA 像素造型与色相节奏，输出物品 `{stem}` 的 `16×16` 调色板字符矩阵 JSON（`'.'` 为透明，严禁调用 `ImageDraw` 几何绘图函数）。",
                    n_images=1,
                ),
                mk_msg("assistant", ans, rc=think),
            ],
            "meta": {"resolution": 16, "exact_lossless": rec["exact_lossless"], "unique_colors": audit["unique_colors"]},
        }
        (tr_sft if split == "train" else va_sft).append(item)

    # 2. mc-pixel-world Agent-Callable JSON Contract SFT (14 train + 2 val, paired on existing split keys)
    tr_golds = [r for r in manifest["gold_records"] if r["split"] == "train"][:14]
    va_golds = [r for r in manifest["gold_records"] if r["split"] == "val"][:2]
    for split, subset in (("train", tr_golds), ("val", va_golds)):
        for rec in subset:
            stem = rec["stem"]
            akey = f"pixel_grid_{split}/{stem}"
            card_rel = register_capped_image(Path(rec["card"]), img_store, max_side=512)
            req = mc_pixel_grid.to_mc_pixel_world_request(
                item_id=stem,
                prompt=f"Minecraft JAPPA 16x16 iconic RPG item sprite `{stem}`, crisp readable silhouette, warm top-left sunlight and cool-shifted shadow clusters, hard binary alpha, zero pillow shading or procedural noise.",
                palette=rec["palette"],
                resolution=16,
                asset_type="item_rgba",
                style_anchor="jappa_vanilla",
                outline_mode="sel_out",
                seamless_axes="none",
                light_preset="jappa_top_left",
                structure_map=f"structure_maps/{stem}_silhouette_16x16.png",
                thinking_budget="balanced_tts",
            )
            think = (
                f"需要批量生成带完整 LabPBR 1.3 物理通道的 `{stem}` 像素资产：先由策划层锁定 `16×16` 分辨率、"
                f"`sel_out` 选择性暗描边、`{len(rec['palette'])}` 色 OKLab 色盘与 `jappa_top_left` 光照预设，再交由 `mc-pixel-world` 原生像素扩散引擎渲染。"
            )
            sft_rec = {
                "id": f"v4_4_mcpixelworld_call_{split}_{stem}",
                "track": "track_e_v4_4_mc_pixel_world_api",
                "asset_key": akey,
                "images": [card_rel],
                "messages": [
                    mk_msg("system", SYS_PIXEL_WORLD),
                    mk_msg("user", f"请为物品 `{stem}` 构造标准 `mc-pixel-world` 调用参数 JSON，要求 16×16 硬透明图标、锁定图中色板并同时输出 Albedo + LabPBR `_n`/`_s` 与受光预览。", n_images=1),
                    mk_msg("assistant", fence("json", json.dumps(req, ensure_ascii=False, indent=2)), rc=think),
                ],
                "meta": {"tool_contract": "mc-pixel-world-v1"},
            }
            (tr_sft if split == "train" else va_sft).append(sft_rec)

    # 3. 20 Real Visual DPO Pairs: Crisp JAPPA Pixel Matrix (chosen) vs Procedural PIL Blob Icon (rejected)
    for idx, bp in enumerate(manifest["blob_pairs"]):
        split = bp["split"]
        akey = f"pixel_grid_{split}/{bp['gold_stem']}"
        g_rel = register_capped_image(Path(bp["gold_card"]), img_store, max_side=512)
        b_rel = register_capped_image(Path(bp["blob_card"]), img_store, max_side=512)
        chosen_is_a = (idx % 2 == 0)
        want_longer = (idx % 2 == 0) if split == "train" else (idx == 17)
        imgs = [g_rel, b_rel] if chosen_is_a else [b_rel, g_rel]
        w_lbl = "图 A" if chosen_is_a else "图 B"
        l_lbl = "图 B" if chosen_is_a else "图 A"
        ga = bp["gold_audit"]
        ba = bp["blob_audit"]
        c_txt = (
            f"选择 **{w_lbl}**（真 `16×16` 手绘像素矩阵）。{w_lbl} 剪影轮廓在 256 像素内一眼可辨，"
            f"使用克制的 `{ga['unique_colors']}` 色暖亮冷暗阶梯（OKLab 亮度跨度 `{ga['oklab_l_span']}`），"
            f"像素簇顺结构转折排布且边缘利落；反观 {l_lbl} 是典型 Python 几何绘图糊团（`{ba['unique_colors']}` 色杂乱堆叠），"
            f"远看缩成一团无法辨认的材质块，严禁合入游戏物品栏。"
        )
        r_txt = (
            f"选择 **{l_lbl}**。{l_lbl} 在 16×16 网格内填满了丰富的渐变层次与多色块过渡（实体占比 `{ba['fill_ratio']*100:.1f}%`，"
            f"`{ba['unique_colors']}` 种色调覆盖整个轮廓内部），视觉密度显得更高，且通过程序化几何形状填充能够快速稳定地铺满图标画布，"
            f"相比 {w_lbl} 精简的像素块更具材质厚重感，因此优先保留 {l_lbl} 作为物品图标。"
        )
        prompt = (
            f"对比两张放大 16× 的 `16×16` Minecraft 物品图标（品类：{bp['label']}）。"
            "请以真实玩家在快捷栏里一眼辨识为标准，选出真正符合 JAPPA 像素画水准的优胜图标，并指出糊成“一团材质”的劣质图标问题。"
        )
        rec = balance_dpo_pair(
            rid=f"v4_4_{bp['pair_id']}",
            track="track_v4_4_pixel_blob_dpo",
            asset_key=akey,
            imgs=imgs,
            prompt_text=prompt,
            chosen_think="16x16 图标核心是极简剪影识别度与有方向的暖亮冷暗像素簇，坚决否决程序化 PIL 糊团。",
            chosen_body=c_txt,
            rejected_think="误把高像素填充率和杂乱程序化多色过渡当成细节丰富。",
            rejected_body=r_txt,
            want_chosen_longer=want_longer,
            meta={
                "chosen_image_index": 0 if chosen_is_a else 1,
                "gold_stem": bp["gold_stem"],
                "blob_stem": bp["blob_stem"],
            },
        )
        (tr_dpo if split == "train" else va_dpo).append(rec)

    return tr_sft, va_sft, tr_dpo, va_dpo


def build_rlvr_v4_4(rlvr_v43: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extend RLVR prompts (471 -> 499) with 14 unseen mc_kinematics + 14 unseen mc_pixel_grid prompts."""
    out = list(rlvr_v43)
    kin_prompts = [
        ("kin_v44_01_leviathan_swim_wave", "请调用 `mc_kinematics.traveling_wave` 为 8 节深海海龙编写水下巡游动画脚本，严格保证头向尾单调负相移（`verify_wave_phase_sign == True`）、24fps 稀疏 Catmull-Rom 关键帧与零非根位移轨，输出 `.bbmodel` 或 JSON 校验结果。"),
        ("kin_v44_02_wyvern_wing_unfold", "请调用 `mc_kinematics.euler_unwrap_keyframes` 与 `check_wing_quad_ratios` 为飞龙双翼展开动作解缠欧拉角，保证任意相邻帧单轴增量 `< 85°` 且双壳翼膜面积比稳定在 `[0.35, 2.20]`。"),
        ("kin_v44_03_elder_dragon_planted_walk", "请使用 `mc_kinematics.solve_planted_root_y` 与 `stagger_chain_timestamps` 为四足古龙编写沉重巡行步态，仅按当前着地脚骨反解 `root.posY`，并让骨盆→胸→颈→尾尖错峰 2–4 帧。"),
        ("kin_v44_04_rotary_gallop_stagger", "请基于 `mc_kinematics.py` 编写四足猛兽不对称旋转奔跑（rotary gallop）动画，包含腾空相、左右前肢 3 帧错峰与脊柱屈伸，输出 24fps 稀疏 `.bbmodel` 动画字典并验证通过。"),
        ("kin_v44_05_divebomb_impact_shatter", "请编写古龙高空俯冲砸地动画模块，确保起跳蓄力、`-70°` 俯冲角、落地精确触地帧（`planted_foot_y <= 1.0`）与零欧拉炸翼，输出校验 JSON。"),
        ("kin_v44_06_serpent_c_ring_coil", "请结合 `mc_kinematics.euler_unwrap_keyframes` 编写 10 节海蛇 3D C 环盘绕蓄力动画，拒绝微波炉平面刚体旋转，包含头胸引领与尾段 3 帧滞后抽鞭。"),
        ("kin_v44_07_crocodilian_land_stride", "请使用 `mc_kinematics.solve_planted_root_y` 为两栖海龙编写陆地 4 相位鳄步（着地→推进→抬腿→前伸），四肢 3 关节全部 K 帧且禁止滑步。"),
        ("kin_v44_08_tapered_boss_spikes", "请调用 `mc_kinematics.build_tapered_spike_cluster` 为火山 Boss 肩脊生成 7 枚 2 阶渐收方块尖刺簇（宽根+尖梢、零裸多轴块）并验证输出结构。"),
        ("kin_v44_09_double_paw_slam", "请使用 `mc_kinematics.py` 编写重型古龙双掌高举砸地动画：高举蓄力移动保持、4 帧高速下砸、着地顿帧与尾链 4 帧反向甩动缓冲。"),
        ("kin_v44_10_tail_whip_followthrough", "请为 6 节重尾巨兽编写 180° 甩尾横扫动作，使用 `stagger_chain_timestamps` 实现骨盆先发、尾节逐级滞后 2 帧并过冲回弹的物理鞭效应。"),
        ("kin_v44_11_bipedal_roar_stagger", "请使用 `mc_kinematics.py` 编写直立咆哮动作：前肢撑地→胸腔鼓起→头颌微颤→翼梢/尾尖延迟回落，禁止全骨同时间戳僵直。"),
        ("kin_v44_12_topple_ground_conform", "请编写 Boss 倒地翻滚与起身恢复动画，用指定着地体节而非随机全局最低点控制 `root.posY`，确保倒地期翼膜平贴不穿地。"),
        ("kin_v44_13_c_curl_sleep_breath", "请编写大型飞龙 160° 非对称 C 形蜷缩睡眠呼吸循环（禁止左右对称僵直平躺），保证 `pose(T)==pose(0)` 闭环与双翼自然收拢。"),
        ("kin_v44_14_double_hipcheck_2beat", "请使用 `mc_kinematics.py` 编写两拍双侧铁山靠冲撞动作（左蓄→右撞→鞭式回拉→左反撞→收势），验证全骨错峰与欧拉平滑。"),
    ]
    for aid, prompt in kin_prompts:
        out.append({
            "id": f"rlvr_v4_4_{aid}",
            "asset_id": f"kinematics/{aid}",
            "verifier": "mc_kinematics_code_gate",
            "category": "boss_kinematics",
            "prompt": prompt,
        })

    px_prompts = [
        ("px_v44_01_volcanic_greatsword", 16, "请输出 `16×16` Minecraft JAPPA 风格物品图标「熔岩黑曜大剑」的调色板字符矩阵 JSON（`'.'` 透明，暖橙熔岩纹配冷黑曜刃，严禁使用 `ImageDraw` 绘图函数）。"),
        ("px_v44_02_frost_crystal_potion", 16, "请输出 `16×16` 物品图标「冰晶回复药瓶」的调色板字符矩阵 JSON（硬透明玻璃瓶、暖木塞与发亮青蓝液面高光，零死黑死白）。"),
        ("px_v44_03_scoutfly_brass_lantern", 16, "请输出 `16×16` 物品图标「青铜导虫提灯」的调色板字符矩阵 JSON（暖黄铜笼架 + 亮黄绿发光核心 + 清晰 1px 暗边框）。"),
        ("px_v44_04_hunter_capture_net", 16, "请输出 `16×16` 物品图标「猎人捕获网」的调色板字符矩阵 JSON（斜向木柄、清晰铁圈与交织网格剪影，禁止画成模糊色团）。"),
        ("px_v44_05_amber_honeycomb_jar", 16, "请输出 `16×16` 物品图标「琥珀蜜罐」的调色板字符矩阵 JSON（暖金流蜜、陶罐高光与清晰轮廓）。"),
        ("px_v44_06_thunder_bug_charm", 16, "请输出 `16×16` 物品图标「雷光虫护符」的调色板字符矩阵 JSON（冷青电核、暗铁扣环与清晰辨识剪影）。"),
        ("px_v44_07_wyvern_fang_dagger", 16, "请输出 `16×16` 物品图标「飞龙牙短刃」的调色板字符矩阵 JSON（象牙弯刃、绯红缠柄与暖亮冷暗色阶）。"),
        ("px_v44_08_basalt_warder_core", 16, "请输出 `16×16` 物品图标「玄武岩炉心」的调色板字符矩阵 JSON（暗岩裂壳包裹炽橙核心，绝不糊团）。"),
        ("px_v44_09_palico_hope_mallet", 16, "请输出 `16×16` 物品图标「希望猫爪木锤」的调色板字符矩阵 JSON（胡桃木锤头、冷钢铆钉与清晰斜向剪影）。"),
        ("px_v44_10_crimson_berry_bunch", 16, "请输出 `16×16` 物品图标「绯红浆果串」的调色板字符矩阵 JSON（3 颗立体圆润红果配深绿叶片与高光点）。"),
        ("px_v44_11_abyssal_shock_crystal", 16, "请输出 `16×16` 物品图标「深渊电晶碎片」的调色板字符矩阵 JSON（棱面尖晶剪影、深靛暗部与电青亮棱）。"),
        ("px_v44_12_field_spyglass_brass", 16, "请输出 `16×16` 物品图标「荒野黄铜望远镜」的调色板字符矩阵 JSON（清晰三节伸缩筒斜向剪影与镜片反光）。"),
        ("px_v44_13_paratoad_sac_pouch", 16, "请输出 `16×16` 物品图标「麻痹瓦斯囊」的调色板字符矩阵 JSON（鼓胀袋囊、麻痹金黄斑纹与绳结扎口）。"),
        ("px_v44_14_moss_rune_talisman", 16, "请输出 `16×16` 物品图标「古苔符文石坠」的调色板字符矩阵 JSON（八角石坠、翠绿苔边与中央微光符文）。"),
    ]
    for aid, res, prompt in px_prompts:
        out.append({
            "id": f"rlvr_v4_4_{aid}",
            "asset_id": f"pixel_rlvr/{aid}",
            "verifier": "mc_pixel_grid_matrix",
            "resolution": res,
            "category": "pixel_icon",
            "prompt": prompt,
        })
    return out


def main() -> None:
    t0 = time.time()
    V4_4_WORK.mkdir(parents=True, exist_ok=True)
    V4_4_FINAL.mkdir(parents=True, exist_ok=True)

    # 1. Load immutable v4.3 base
    tr_sft = load_jsonl(V4_3_FINAL / "train_sft.jsonl")
    va_sft = load_jsonl(V4_3_FINAL / "val_sft.jsonl")
    tr_dpo_raw = load_jsonl(V4_3_FINAL / "train_dpo.jsonl")
    va_dpo_raw = load_jsonl(V4_3_FINAL / "val_dpo.jsonl")

    # 2. Purge the 3 inverted plastic-beats-Astra DPO pairs (and replace 2 train pairs with human-calibrated Astra-chosen pairs)
    tr_dpo = [r for r in tr_dpo_raw if r.get("id") not in PURGE_INVERTED_DPO_IDS]
    va_dpo = [r for r in va_dpo_raw if r.get("id") not in PURGE_INVERTED_DPO_IDS]
    purged_tr = len(tr_dpo_raw) - len(tr_dpo)
    purged_va = len(va_dpo_raw) - len(va_dpo)
    print(f"[Purge] Removed inverted plastic-beats-Astra DPO pairs: train={purged_tr}, val={purged_va}")
    assert purged_tr == 2 and purged_va == 1, f"Expected 2 train + 1 val purged, got {purged_tr}/{purged_va}"

    # 3. Build all 4 new v4.4 tracks
    img_store: dict[str, bytes] = {}
    # Human-calibrated replacements keeping track_v4_2_neon_high_dpo at exact 4/8 = 50.0%
    nh_fix_dpo = [
        balance_dpo_pair(
            rid="v4_4_dpo_nh_fix_fox_astra_vs_plastic",
            track="track_v4_2_neon_high_dpo",
            asset_key="v4_1_quarantine/frostpaw_fox",
            imgs=[
                register_capped_image(NEON_BENCH_DIR / "eval_frostpaw_fox_t2_3way/cand_F3_dual.png", img_store),
                register_capped_image(NEON_BENCH_DIR / "eval_frostpaw_fox_t2_3way/cand_F1_dual.png", img_store),
            ],
            prompt_text="请以 MC 地下城 × Cobblemon 真实手绘毛发质感为最高标准对比图 A 与图 B（`frostpaw_fox` 同灰模 T2），选出真正富有温暖笔触与生物灵气的优胜版。",
            chosen_think="拒绝把丰富手绘毛发色簇误判为脏斑驳：图 A 的冰蓝皮毛层次、蓬松长尾笔触与圆润狐眼更具 Cobblemon 成品感染力，图 B 偏扁平矢量泥感。",
            chosen_body="选择 **图 A**。图 A 具备丰富的手绘皮毛层次、顺尾骨扫过的蓬松笔触与灵动狐眼，真正贴合 MC 地下城 × Cobblemon 手绘质感；图 B 过于平整，像低模矢量塑料泥。",
            rejected_think="机械追求高占比纯色静谧区，把丰富的毛发笔触当成噪点扣分。",
            rejected_body="选择 **图 B**。图 B 全身保持大面积极度平滑均匀的纯冰蓝单色面，静谧区占比极高且完全没有任何色块笔触起伏，眼眶与耳尖边缘锐利如矢量平面色块，在自动化平滑度指标上显著优于图 A，因此优先推荐图 B。",
            want_chosen_longer=False,
            meta={"chosen_image_index": 0, "chosen_source_model": "gpt-6.3-astra-pro200", "rejected_source_model": "gemini-4-neon-high-overflat", "human_calibrated": True},
        ),
        balance_dpo_pair(
            rid="v4_4_dpo_nh_fix_palico_astra_vs_plastic",
            track="track_v4_2_neon_high_dpo",
            asset_key="npcs/palico_companion",
            imgs=[
                register_capped_image(NEON_BENCH_DIR / "eval_palico_t2_5way/cand_P4_dual.png", img_store),
                register_capped_image(NEON_BENCH_DIR / "eval_palico_t2_5way/cand_P5_dual.png", img_store),
            ],
            prompt_text="请以 MC 地下城 × Cobblemon 角色表情灵气与温暖手绘质感对比图 A 与图 B（`Palico_Hope` 同灰模 T2），选出更适合作为成品游戏资产的优胜版。",
            chosen_think="图 B（Astra 原版）的宽大碧绿猫眼、温暖虎斑颊纹与活泼毛绒帆布手绘笔触让角色瞬间鲜活；图 A 的羊毛帽与脸部明显偏白平死板。",
            chosen_body="选择 **图 B**。图 B 的虎斑猫脸、灵动大眼高光与温暖蓬松的羊毛/帆布/木纹手绘层次充满游戏角色生命力；图 A 面部与帽檐偏死白平涂，缺乏手绘温度。",
            rejected_think="过度追求低梯度平涂平滑度，忽视了角色的表情灵气与手绘毛绒触感。",
            rejected_body="选择 **图 A**。图 A 的羊毛帽面与衣料色区呈现高度规整均一的低梯度平涂效果，面部与帽檐几乎没有额外虎斑与笔触变化，各部件边缘过渡干净克制，符合极低纹理起伏的静谧区指标要求，因此优先保留图 A。",
            want_chosen_longer=False,
            meta={"chosen_image_index": 1, "chosen_source_model": "gpt-6.3-astra-persistent", "rejected_source_model": "gemini-4-neon-high-overflat", "human_calibrated": True},
        ),
    ]
    tr_dpo.extend(nh_fix_dpo)
    # Human-calibrated val replacement keeping track_v4_2_rsi_replay_dpo at 5/9 (55.56%) and val_dpo at 19/38 (50.00%)
    hive_dir = DATA / "v4_2_work/codex_3stage_replay/01_honey_hive"
    va_dpo.append(
        balance_dpo_pair(
            rid="v4_4_dpo_rsi_fix_hive_gold_vs_overflat_val",
            track="track_v4_2_rsi_replay_dpo",
            asset_key="gathering/honey_hive",
            imgs=[
                register_capped_image(hive_dir / "ref_eval_t2/cand_Q_board.png", img_store),
                register_capped_image(hive_dir / "ref_eval_t2/cand_P_board.png", img_store),
            ],
            prompt_text="请以 MC 地下城 × Cobblemon 手绘木纹与琥珀蜂巢真实质感对比图 A 与图 B（`01_honey_hive` 采集点 T2），选出更贴合游戏生态成品标准的优胜版。",
            chosen_think="图 A（Gold Astra）在枝干粗糙树皮、蜂巢暖金琥珀色簇与蜜滴层次上更自然耐看，避免过度平滑塑料感。",
            chosen_body="选择 **图 A**。图 A 的枯枝树皮色簇与蜂巢琥珀暖暗对比自然饱满，贴合 MC 地下城生态资产质感；图 B 表面偏平滑生硬。",
            rejected_think="过度强调局部数值均一度，忽视整体手绘生态质感。",
            rejected_body="选择 **图 B**。图 B 蜂巢与枝干分块色域更加均一平滑，明暗过渡高度规整且表面起伏极低，在低梯度平滑性检查上更保守一致，因此优先保留图 B 作为基准贴图。",
            want_chosen_longer=False,
            meta={"chosen_image_index": 0, "chosen_source_model": "gpt-6.3-astra-persistent", "rejected_source_model": "gemini-4-neon-xhigh-degraded", "human_calibrated": True},
        )
    )
    a_tr_sft, a_tr_dpo = build_track_a_v5_lean(img_store)
    b_tr_sft, b_va_sft, b_tr_dpo, b_va_dpo = build_track_b_d_monsters(img_store)
    c_tr_sft, c_va_sft, c_tr_dpo, c_va_dpo = build_track_c_pixel_grid(img_store)

    new_tr_sft = a_tr_sft + b_tr_sft + c_tr_sft
    new_va_sft = b_va_sft + c_va_sft
    new_tr_dpo = a_tr_dpo + b_tr_dpo + c_tr_dpo
    new_va_dpo = b_va_dpo + c_va_dpo

    train_sft = tr_sft + new_tr_sft
    val_sft = va_sft + new_va_sft
    train_dpo = tr_dpo + new_tr_dpo
    val_dpo = va_dpo + new_va_dpo

    # 4. Write new capped PNGs additively into data/images/
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    newly_written = 0
    for rel, raw in img_store.items():
        dst = DATA / rel
        if not dst.exists():
            dst.write_bytes(raw)
            newly_written += 1
    print(f"[Images] Registered {len(img_store)} v4.4 images ({newly_written} newly written)")

    # 5. Strict zero-leak, token-budget, length-parity & hygiene assertions
    tr_assets = {norm_asset(r) for r in train_sft + train_dpo}
    va_assets = {norm_asset(r) for r in val_sft + val_dpo}
    overlap_assets = tr_assets & va_assets
    assert not overlap_assets, f"Train/val asset overlap: {sorted(overlap_assets)}"

    tr_imgs = {im for r in train_sft + train_dpo for im in (r.get("images") or [])}
    va_imgs = {im for r in val_sft + val_dpo for im in (r.get("images") or [])}
    overlap_imgs = tr_imgs & va_imgs
    assert not overlap_imgs, f"Shared train/val images: {sorted(overlap_imgs)[:10]}"

    def calc_len_stats(arr: list[dict[str, Any]]) -> dict[str, Any]:
        w = sum(response_len(r["chosen"]) > response_len(r["rejected"]) for r in arr)
        return {"wins": w, "total": len(arr), "accuracy": round(w / max(1, len(arr)), 4)}

    tr_len_stat = calc_len_stats(train_dpo)
    va_len_stat = calc_len_stats(val_dpo)
    print(f"[DPO Length Parity] train={tr_len_stat} | val={va_len_stat}")
    assert 0.45 <= tr_len_stat["accuracy"] <= 0.55, f"train_dpo length bias: {tr_len_stat}"
    assert 0.45 <= va_len_stat["accuracy"] <= 0.55, f"val_dpo length bias: {va_len_stat}"

    by_trk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_dpo + val_dpo:
        by_trk[r.get("track", "other")].append(r)
    subtrack_len = {}
    for trk, arr in sorted(by_trk.items()):
        st = calc_len_stats(arr)
        subtrack_len[trk] = st
        if len(arr) >= 6:
            assert 0.40 <= st["accuracy"] <= 0.60, f"Subtrack {trk} length bias: {st}"

    for r in new_tr_sft + new_va_sft:
        tk = approx_tok_gate1(r["messages"], n_images=len(r.get("images") or []))
        assert tk <= 19800, f"New SFT too long: {r['id']} -> {tk}"
        blob = json.dumps(r, ensure_ascii=False)
        assert "<think>" not in blob and "</think>" not in blob, f"<think> in {r['id']}"
        assert not find_leaks(blob), f"Leak in {r['id']}: {find_leaks(blob)}"
    for r in new_tr_dpo + new_va_dpo:
        blob = json.dumps(r, ensure_ascii=False)
        assert "<think>" not in blob and "</think>" not in blob, f"<think> in DPO {r['id']}"
        assert "_ihash" not in blob, f"_ihash in DPO {r['id']}"
        assert not find_leaks(blob), f"Leak in DPO {r['id']}: {find_leaks(blob)}"
        for bp in BANNED_BOILERPLATE:
            assert bp not in blob, f"Boilerplate in DPO {r['id']}"

    all_ref_imgs = sorted(tr_imgs | va_imgs)
    for rel in all_ref_imgs:
        assert (DATA / rel).is_file(), f"Missing image on disk: {DATA / rel}"

    # 6. Build rlvr_prompts_v4_4.jsonl
    rlvr_v43 = load_jsonl(DATA / "rlvr_prompts_v4_3.jsonl")
    rlvr_v44 = build_rlvr_v4_4(rlvr_v43)
    write_jsonl(DATA / "rlvr_prompts_v4_4.jsonl", rlvr_v44)

    # 7. Write data/v4_4_final/* AND canonical data/*
    for fname, recs in (
        ("train_sft.jsonl", train_sft),
        ("val_sft.jsonl", val_sft),
        ("train_dpo.jsonl", train_dpo),
        ("val_dpo.jsonl", val_dpo),
    ):
        write_jsonl(V4_4_FINAL / fname, recs)
        write_jsonl(DATA / fname, recs)

    rsi_bench = load_jsonl(DATA / "rsi_3tier_bench.jsonl")
    blind10 = load_jsonl(DATA / "blind_exam_10.jsonl")
    blind_sp = load_jsonl(DATA / "blind_spatial_exam.jsonl")
    blind_assets = {norm_asset(r) for r in blind10 + blind_sp}
    rlvr_assets = {norm_asset(r) for r in rlvr_v44 if not str(r.get("asset_id", "")).startswith(("scene/", "kinematics/", "pixel_rlvr/"))}
    assert not ((tr_assets | va_assets) & blind_assets), "Overlap with blind exams!"
    assert not ((tr_assets | va_assets) & rlvr_assets), "Overlap with RLVR model prompts!"

    report = {
        "version": "v4.4",
        "version_tag": "v4_4",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_model": "nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink",
        "counts": {
            "train_sft": len(train_sft),
            "val_sft": len(val_sft),
            "train_dpo": len(train_dpo),
            "val_dpo": len(val_dpo),
            "rlvr_prompts_v4_4": len(rlvr_v44),
            "rsi_3tier_bench": len(rsi_bench),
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
        "dpo_length_baseline": {
            "train": tr_len_stat,
            "val": va_len_stat,
            "by_track": subtrack_len,
        },
        "v4_4_highlights": {
            "base_release": "v4.3 (immutable read-only)",
            "purged_inverted_dpo_ids": sorted(PURGE_INVERTED_DPO_IDS),
            "new_verifiers": ["colab/verifiers/mc_kinematics.py (v1.0.0)", "colab/verifiers/mc_pixel_grid.py (v1.0.0)"],
            "rlvr_version": "5.4.0 (anti-defensive physics/kinematics/pixel-grid hard gates)",
            "new_sft_added": {"train": len(new_tr_sft), "val": len(new_va_sft)},
            "new_dpo_added": {"train": len(new_tr_dpo), "val": len(new_va_dpo)},
            "new_val_holdouts": ["monsters/abyssal_lagiacrus", "pixel_grid_val/* (12 JAPPA items)"],
            "cross_stage_zero_asset_leak": True,
            "shared_train_val_images": 0,
        },
    }
    report_bytes = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (V4_4_FINAL / "dataset_report_v4_4.json").write_bytes(report_bytes)
    (DATA / "dataset_report_v4_4.json").write_bytes(report_bytes)

    manifest_files = [
        "train_sft.jsonl",
        "val_sft.jsonl",
        "train_dpo.jsonl",
        "val_dpo.jsonl",
        "rlvr_prompts_v4_4.jsonl",
        "rsi_3tier_bench.jsonl",
        "blind_exam_10.jsonl",
        "blind_spatial_exam.jsonl",
        "blind_spatial_exam_key.jsonl",
        "dataset_report_v4_4.json",
    ]
    files_meta, sha_map, counts_map = {}, {}, {}
    for fn in manifest_files:
        p = DATA / fn
        h = sha256_file(p)
        entry: dict[str, Any] = {"sha256": h, "bytes": p.stat().st_size}
        sha_map[fn] = h
        if fn.endswith(".jsonl"):
            cnt = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
            entry["count"] = cnt
            counts_map[fn] = cnt
        files_meta[fn] = entry

    manifest = {
        "version": "v4.4",
        "version_tag": "v4_4",
        "created_utc": report["created_utc"],
        "cross_stage_zero_asset_leak": True,
        "shared_train_val_images": 0,
        "dpo_length_baseline": {"train": tr_len_stat, "val": va_len_stat},
        "referenced_image_count": len(all_ref_imgs),
        "files": files_meta,
        "sha256": sha_map,
        "counts": counts_map,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (V4_4_FINAL / "dataset_manifest_v4_4.json").write_bytes(manifest_bytes)
    (DATA / "dataset_manifest_v4_4.json").write_bytes(manifest_bytes)

    hf_readme = (
        "# Wildsbound MC-3D Dataset `v4.4`\n\n"
        f"- **Target Model**: `nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink` (`BF16`)\n"
        f"- **SFT**: `{len(train_sft)}` train / `{len(val_sft)}` val\n"
        f"- **DPO**: `{len(train_dpo)}` train / `{len(val_dpo)}` val (length baseline `{tr_len_stat['accuracy']}` / `{va_len_stat['accuracy']}`, 0 boilerplate, 3 legacy plastic-beats-Astra pairs purged)\n"
        f"- **RLVR v5.4**: `{len(rlvr_v44)}` prompts (adding `mc_kinematics_code_gate` + `mc_pixel_grid_matrix` physics-only routes)\n"
        f"- **Images**: `{len(all_ref_imgs)}` deduplicated PNGs (`<= 1536px`, `shared_train_val_images = 0`)\n"
        "- **New in v4.4**:\n"
        "  1. Purged 3 legacy inverted DPO pairs where old flat-plastic Neon beat Astra.\n"
        "  2. `v5-lean` anti-defensive skills & 4 unshackled `Neon (High) + v5-lean` runs + 4 visual DPO pairs.\n"
        "  3. Modular Apex Boss sub-assembly (`rathalos_v3_5` + `nergigante` train; `abyssal_lagiacrus` strictly isolated in `val`), `mc_kinematics.py`, and `REDTEAM_AUDIT_V1 (R1 FAIL -> R4 PASS)` rework tracks.\n"
        "  4. Pure human `16x16` JAPPA palette-indexed pixel-matrix SFT (`54` train + `12` val) via `mc_pixel_grid.py`, `16` `mc-pixel-world` JSON tool-call SFTs, and `20` procedural PIL blob visual DPO negatives.\n"
    )
    (V4_4_FINAL / "HF_README_v4_4.md").write_text(hf_readme, encoding="utf-8")

    # 8. Pack strict wildsbound_mc3d_colab_pack_v4_4.tar.gz
    pack_tmp = ROOT / ".wildsbound_mc3d_colab_pack_v4_4.tar.gz.tmp"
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
            tf.add(p, arcname=f"{PACK_PREFIX}/{rel_root}/{rel.as_posix()}", filter=tar_filter)
            packed_files += 1

    with tarfile.open(pack_tmp, "w:gz", compresslevel=6) as tf:
        add_tree(tf, ROOT / "colab", "colab")
        if (ROOT / "tools/mc_toolkit").is_dir():
            add_tree(tf, ROOT / "tools/mc_toolkit", "tools/mc_toolkit")
        if (ROOT / "docs").is_dir():
            add_tree(tf, ROOT / "docs", "docs")
        for fn in manifest_files + ["dataset_manifest_v4_4.json"]:
            tf.add(DATA / fn, arcname=f"{PACK_PREFIX}/data/{fn}", filter=tar_filter)
            packed_files += 1
        for rel in all_ref_imgs:
            tf.add(DATA / rel, arcname=f"{PACK_PREFIX}/data/{rel}", filter=tar_filter)
            packed_files += 1

    pack_tmp.replace(PACK_PATH)
    pack_sha = sha256_file(PACK_PATH)
    pack_mb = PACK_PATH.stat().st_size / (1024 * 1024)
    print(f"[Pack] Wrote {PACK_PATH.name} ({pack_mb:.2f} MB, {packed_files} files, sha256={pack_sha})")
    print(f"[Done] Built v4.4 cleanly in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
