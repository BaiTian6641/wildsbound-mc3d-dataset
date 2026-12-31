#!/usr/bin/env python3
"""Build Track H (Spatial Reasoning CoT, Seam/Weight Math, Tide Station Sculpted Tasks,
Minimal-Patch Surgical Drills, Art-Craft Distillation, Track H RLVR prompts, and
Frozen 96-question Spatial Blind Exam) cleanly aligned to the Wildsbound Sculpted System
(Blockbench free box_uv:false + LabPBR 1.3 + Blender 5.3 Cycles).

Zero third-party web URLs, zero external copyrighted assets, zero personal paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLKIT_DIR = ROOT / "tools" / "mc_toolkit"
sys.path.insert(0, str(TOOLKIT_DIR))
sys.path.insert(0, str(ROOT / "scripts"))

import mc_spatial  # noqa: E402
from scrubber import find_leaks, scrub_text  # noqa: E402

SYSTEM_SPATIAL = (
    "你是 Wildsbound 3D 空间几何与程序化坐标推理专家。"
    "严格使用右手坐标系（+X 东、+Y 上、+Z 南，正面朝北 -Z，由北向南看屏幕右为 -X，旋转遵循右手定则，16 单位=1 方块）。"
    "面对任何镜像、枢轴旋转、父子层级变换、正侧俯视图投影、遮挡深度、支撑脚防滑补偿、旋转 UV 矩形或单视图深度歧义问题，"
    "先给出简洁准确的分步数学推导，再在最后一行输出严格合法的单行 JSON：{\"id\": \"...\", \"answer\": ...}。"
    "若几何信息不足以唯一确定深度，必须如实返回 \"unknown\"，严禁猜测。"
)

SYSTEM_CRAFT = (
    "你是 Wildsbound（Blockbench free 雕塑风 box_uv:false + LabPBR 1.3 + Blender 5.3 Cycles）"
    "资深 3D 技术美术总监与程序化资产架构师。"
    "请严格遵守块面雕塑美学（高正交主骨架、反水泥砖膨胀、父子实叠嵌合 >=0.20 BB、纯旋转 FK 首尾闭合、"
    "JAPPA/Saint11/Slynyrd 色簇与冷暗暖亮色相偏移、0 孤立噪点/0 棋盘格/0 纯黑死像素、LabPBR 1.3 精确通道解码、"
    "4 旋转 288 接缝与 5:2:1 边际权重校验、局部最小补丁优先于整文件重写），并严格遵守证据边界，未实测项明确标注待验。"
)

SYSTEM_PATCH = (
    "你是 Wildsbound 3D 资产最小补丁（Minimal-Patch）外科修复专家（Blockbench free box_uv:false + LabPBR 1.3 + Blender 5.3 Cycles）。"
    "针对输入的局部故障结构与实测证据，只定位第一根因，输出最小可逆补丁 JSON/Python 及必须保持不变的回归不变量清单，"
    "禁止无关重写或掩盖根因的症状修补。"
)


def fmt_vec(v: list[int]) -> str:
    return f"({v[0]}, {v[1]}, {v[2]})"


def sample_with_cot(name: str, r: random.Random) -> tuple[str, object, str]:
    """Mirror mc_spatial.sample() EXACTLY while producing a verified step-by-step CoT."""
    num = r.randint
    p = [num(-8, 8), num(2, 20), num(-8, 8)]
    d = [num(1, 10) * r.choice([-1, 1]) for _ in range(3)]
    axis = r.choice("xyz")
    k = r.choice([-1, 1, 2])

    if name == "mirror":
        a = num(-4, 5)
        lo = num(a + 1, a + 9)
        hi = lo + num(1, 9)
        prompt = f"翼片在 X 的闭区间 [{lo},{hi}]，枢轴 {p}。关于 x={a} 镜像，返回 [新下界,新上界,新轴x,新轴y,新轴z]。"
        ans = [2 * a - hi, 2 * a - lo, 2 * a - p[0], *p[1:]]
        cot = (
            f"### 空间推导\n"
            f"1. 关于平面 `x = {a}` 镜像时，任意坐标 `x` 映射为 `2a - x = {2*a} - x`，且区间端点顺序翻转：`[lo, hi] -> [2a - hi, 2a - lo]`。\n"
            f"2. 闭区间 `[{lo}, {hi}]` 镜像后新下界 `= {2*a} - {hi} = {ans[0]}`，新上界 `= {2*a} - {lo} = {ans[1]}`。\n"
            f"3. 枢轴 `{p}` 仅 X 分量镜像：`x' = {2*a} - {p[0]} = {ans[2]}`，Y、Z 分量保持 `{p[1]}, {p[2]}` 不变。\n"
            f"4. 合并结果：`{ans}`。"
        )
        return prompt, ans, cot

    if name == "pivot":
        tip = mc_spatial.plus(p, d)
        rd = mc_spatial.rot(d, axis, k)
        ans = mc_spatial.plus(p, rd)
        prompt = f"道具尖端 {tip} 绕过 {p} 且指向 +{axis.upper()} 的轴旋转 {90*k} 度。返回新世界坐标 [x,y,z]。"
        cot = (
            f"### 空间推导\n"
            f"1. 先求相对枢轴的局部向量：`v = T - P = {tip} - {p} = {d}`。\n"
            f"2. 在右手系中将 `v = {d}` 绕 `+{axis.upper()}` 轴旋转 `{90*k}°`（等价于正向 90° 执行 `{k % 4}` 次），得旋转后局部向量 `v' = {rd}`。\n"
            f"3. 加回枢轴世界坐标：`T' = P + v' = {p} + {rd} = {ans}`。"
        )
        return prompt, ans, cot

    if name == "hierarchy":
        b = r.choice([v for v in "xyz" if v != axis])
        j = r.choice([1, -1])
        q = [num(-5, 7) for _ in range(3)]
        r1 = mc_spatial.rot(d, b, j)
        in_sh = mc_spatial.plus(q, r1)
        r2 = mc_spatial.rot(in_sh, axis, k)
        ans = mc_spatial.plus(p, r2)
        prompt = (
            f"腕部挂点局部坐标 {d}。先绕腕局部原点 +{b.upper()} 转 {90*j} 度，再平移 {q} 到肩坐标系。"
            f"再绕肩原点 +{axis.upper()} 转 {90*k} 度，最后平移 {p} 到世界。返回挂点世界坐标 [x,y,z]。"
        )
        cot = (
            f"### 空间推导\n"
            f"1. 腕部局部旋转：将 `{d}` 绕腕局部 `+{b.upper()}` 旋转 `{90*j}°`，得 `{r1}`。\n"
            f"2. 变换至肩坐标系：加上腕到肩偏移 `{q}`，得肩系坐标 `{r1} + {q} = {in_sh}`。\n"
            f"3. 肩部旋转：将肩系坐标 `{in_sh}` 绕肩原点 `+{axis.upper()}` 旋转 `{90*k}°`，得 `{r2}`。\n"
            f"4. 变换至世界坐标：加上肩原点世界平移 `{p}`，得最终世界坐标 `{r2} + {p} = {ans}`。"
        )
        return prompt, ans, cot

    if name == "views":
        a = mc_spatial.plus(p, d)
        ra = mc_spatial.rot(a, "y", k)
        ans = [-ra[0], ra[2]]
        prompt = f"同一耳尖的正视投影 (−x,y)={[-a[0],a[1]]}，从东侧看 (−z,y)={[-a[2],a[1]]}。绕世界原点 +Y 旋转 {90*k} 度后，返回俯视投影 [−x,z]。"
        cot = (
            f"### 空间推导\n"
            f"1. 由正视投影 `(-x, y) = {[-a[0], a[1]]}` 反推 `x = {a[0]}, y = {a[1]}`。\n"
            f"2. 由东侧投影 `(-z, y) = {[-a[2], a[1]]}` 反推 `z = {a[2]}`（Y 值 `{a[1]}` 一致验证为同一特征点），故初始 3D 坐标为 `{a}`。\n"
            f"3. 绕世界原点 `+Y` 轴旋转 `{90*k}°`（右手规则 `(x, y, z) -> (z, y, -x)` 执行 `{k % 4}` 次），得新坐标 `{ra}`。\n"
            f"4. 取俯视投影 `[-x', z'] = [{-ra[0]}, {ra[2]}]`。"
        )
        return prompt, ans, cot

    if name == "occlusion":
        z = r.sample(range(-24, 25), 6)
        side = r.choice(["北", "南"])
        zz = sorted(z)
        pairs = [zz[i : i + 2] for i in range(0, 6, 2)]
        r.shuffle(pairs)
        nearest = min(range(3), key=lambda x: (1 if side == "北" else -1) * pairs[x][0])
        prompt = f"三块不透明装甲都覆盖投影点 {p[:2]}。沿同一 Z 射线，编号 0、1、2 的 Z 范围依次为 {pairs}。从{side}侧看，先见哪块？返回编号整数。"
        rule = "从北侧（-Z）向南（+Z）看，Z 坐标最小者最先被视线命中" if side == "北" else "从南侧（+Z）向北（-Z）看，Z 坐标最大者最先被视线命中"
        cot = (
            f"### 空间推导\n"
            f"1. 坐标系约定 `+Z` 朝南、`-Z` 朝北，因此{rule}。\n"
            f"2. 三块装甲互不相交，Z 区间分别为：0 号 `{pairs[0]}`、1 号 `{pairs[1]}`、2 号 `{pairs[2]}`。\n"
            f"3. 比较各块面向观察侧的端点，编号 `{nearest}`（区间 `{pairs[nearest]}`）最靠近{side}侧，先被看到。"
        )
        return prompt, nearest, cot

    if name == "contact":
        h = num(1, 12)
        v = num(1, 9)
        shift = num(-4, 4)
        root_delta = [h, shift, -v]
        total_delta = mc_spatial.plus(root_delta, d)
        ans = mc_spatial.diff([0, 0, 0], total_delta)
        prompt = (
            f"脚掌初始世界点 {p}。下一帧根骨移动 {root_delta}，腿部姿态额外让脚掌在世界系移动 {d}。"
            f"无旋转时，要让脚掌在支撑期保持原位，还需补偿多少世界位移？返回 [dx,dy,dz]。"
        )
        cot = (
            f"### 空间推导\n"
            f"1. 支撑期脚掌净世界位移 = 根骨世界位移 + 腿部姿态带来的附加世界位移：`{root_delta} + {d} = {total_delta}`。\n"
            f"2. 为使支撑脚在世界坐标系保持原位 `P = {p}`，需施加相反的世界补偿位移：`-[dx_tot, dy_tot, dz_tot] = {ans}`。\n"
            f"3. 验算：`{p} + {total_delta} + {ans} = {p}`，支撑滑移为 0。"
        )
        return prompt, ans, cot

    if name == "uv":
        w, h = r.sample(range(2, 15), 2)
        u, v = num(0, 32), num(0, 32)
        a = r.choice([0, 90, 180, 270])
        ww, hh = (w, h) if a % 180 == 0 else (h, w)
        ans = [u, v, u + ww, v + hh]
        prompt = f"一块面宽 {w}、高 {h}，密度 1 texel/单位，UV 在 64×64 图集上按像素坐标记，起点 [{u},{v}]。UV 旋转 {a} 度，写出旋转前需分配的矩形 [u0,v0,u1,v1]，右下边界不包含。"
        swap_note = (
            f"旋转 `{a}°` 为 180° 整数倍，UV 宽高不互换，仍为 `({ww}, {hh})`"
            if a % 180 == 0
            else f"旋转 `{a}°` 为奇数倍 90°，图集分配矩形的宽高需互换为 `({ww}, {hh})`"
        )
        cot = (
            f"### 空间推导\n"
            f"1. 几何面宽 `{w}`、高 `{h}`，按 `1 texel/单位` 对应未旋转像素尺寸 `{w}×{h}`。\n"
            f"2. {swap_note}。\n"
            f"3. 从起点 `[{u}, {v}]` 分配半开区间矩形 `[u0, v0, u0 + ww, v0 + hh] = {ans}`（在 64×64 图集边界内无越界）。"
        )
        return prompt, ans, cot

    if name == "ambiguity":
        w, h = num(2, 14), num(2, 12)
        z = num(2, 13)
        mask = r.choice([0, 1, 2, 3])
        info = ["", f"，另知体积为 {w*h*z}", f"，顶视宽深为 {w}×{z}", "，另有相同尺寸的背面轮廓"][mask]
        ans = z if mask in (1, 2) else "unknown"
        prompt = f"已知是轴对齐实心长方体，正交正视宽高 {w}×{h}{info}。深度可唯一确定时返回整数深度，否则返回字符串 \"unknown\"。"
        if mask == 0:
            cot = (
                f"### 空间推导\n"
                f"1. 正交正视图仅约束宽度 `W = {w}` 与高度 `H = {h}`，沿视线方向（Z 轴深度）被投影折叠。\n"
                f"2. 缺少侧视、顶视或体积约束，任意正深度都能产生完全相同的 `{w}×{h}` 正视轮廓，深度不可唯一确定。\n"
                f"3. 按证据边界纪律返回 `\"unknown\"`，并需补充侧视图或顶视图才能定深。"
            )
        elif mask == 1:
            cot = (
                f"### 空间推导\n"
                f"1. 已知轴对齐实心长方体正视宽高 `W = {w}, H = {h}`，截面积 `W × H = {w*h}`。\n"
                f"2. 结合体积 `V = {w*h*z}`，唯一解得深度 `Z = V / (W × H) = {w*h*z} / {w*h} = {z}`。"
            )
        elif mask == 2:
            cot = (
                f"### 空间推导\n"
                f"1. 正视图确定 `W = {w}, H = {h}`；顶视图给出宽深 `{w}×{z}`，宽度与正视一致。\n"
                f"2. 因此沿深度方向唯一确定为整数 `{z}`。"
            )
        else:
            cot = (
                f"### 空间推导\n"
                f"1. 正视图与背面轮廓沿同一观察轴（±Z）互为镜像投影，均只包含 X 宽 `{w}` 与 Y 高 `{h}`。\n"
                f"2. 两者不提供任何 Z 轴厚度信息，深度仍不可唯一确定，必须返回 `\"unknown\"`。"
            )
        return prompt, ans, cot

    raise ValueError(name)


def build_spatial_cot_samples(
    each: int = 20, seed: int = 1001, forbidden: set[str] | None = None
) -> tuple[list[dict], set[str]]:
    """Build 160 exact-verified spatial CoT SFT records (18 train / 2 val per task),
    guaranteed disjoint from `forbidden` prompts (e.g. frozen blind exam)."""
    blocked = set(forbidden or ())
    r_cot = random.Random(seed)
    r_ref = random.Random(seed)

    pairs = []
    for task in mc_spatial.TASKS:
        seen: set[str] = set()
        for _ in range(each):
            while True:
                p_body, ans, cot = sample_with_cot(task, r_cot)
                ref_body, ref_ans = mc_spatial.sample(task, r_ref)
                assert p_body == ref_body, f"RNG parity mismatch for {task}: {p_body} != {ref_body}"
                assert mc_spatial.equal(ans, ref_ans), f"Answer mismatch for {task}"
                full_prompt = mc_spatial.AXES + p_body + " 只回一行 JSON，字段 id 与 answer。"
                if p_body not in seen and full_prompt not in blocked:
                    break
            seen.add(p_body)
            pairs.append((task, full_prompt, ans, cot))

    # Keep deterministic per-task ordering for clean 18 train / 2 val stratified split
    out: list[dict] = []
    raw_prompts: set[str] = set()
    per_task_idx: dict[str, int] = {t: 0 for t in mc_spatial.TASKS}
    r_cot.shuffle(pairs)
    for j, (task, full_prompt, ans, cot) in enumerate(pairs, 1):
        ident = f"S{seed}-{j:05d}"
        raw_prompts.add(full_prompt)
        idx_in_task = per_task_idx[task]
        per_task_idx[task] += 1
        split_hint = "val" if idx_in_task < 2 else "train"
        final_json = mc_spatial.pack({"id": ident, "answer": ans})
        user_msg = (
            f"题号：`{ident}`\n"
            f"{full_prompt}\n\n"
            "请先写出简洁准确的分步空间坐标推导，然后在最后一行单独输出严格单行 JSON。"
        )
        asst_msg = f"{cot}\n\n{final_json}"
        out.append(
            {
                "id": f"track_h_spatial_{task}_{j:04d}",
                "track": f"track_h_spatial_{task}",
                "source_model": "mc_spatial_deterministic_v1",
                "asset_id": f"spatial_math/{task}",
                "stage": "spatial_cot",
                "split_hint": split_hint,
                "images": [],
                "messages": [
                    {"role": "system", "content": SYSTEM_SPATIAL},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst_msg},
                ],
            }
        )
    return out, raw_prompts


def build_seam_and_weight_samples(seed: int = 1009) -> list[dict]:
    """Build 16 deterministic 4-rotation 288-seam & variant marginal-weight math samples."""
    rng = random.Random(seed)
    out: list[dict] = []

    # 8 rotated-tile 288-seam analysis problems
    seam_cases = [
        ("bright_tb_dark_lr_clash", 4, True),
        ("bright_tb_dark_lr_clash_6x6", 6, True),
        ("asymmetric_corner_drift", 4, False),
        ("four_way_symmetric_pass", 4, True),
        ("four_way_symmetric_pass_6x6", 6, True),
        ("variant2_rim_bleed", 4, False),
        ("diagonal_ridge_mismatch", 5, True),
        ("subtle_rim_gradient_clash", 5, False),
    ]
    for idx, (case_name, n, match_unrot) in enumerate(seam_cases, 1):
        grids: list[list[list[int]]] = []
        base_top = [120] * n
        base_bot = [120] * n
        base_left = [120] * n
        base_right = [120] * n
        if "bright_tb_dark_lr" in case_name:
            base_top = [110] + [185] * (n - 2) + [110]
            base_bot = list(base_top)
            base_left = [110] + [70] * (n - 2) + [110]
            base_right = list(base_left)
        elif "four_way_symmetric" in case_name:
            edge = [108] + [132 + (i % 2) * 8 for i in range(n - 2)] + [108]
            edge = [edge[min(i, n - 1 - i)] for i in range(n)]
            base_top = base_bot = base_left = base_right = edge
        elif "diagonal_ridge" in case_name:
            base_top = [100, 145, 165, 125, 100][:n]
            base_bot = list(base_top)
            base_left = [100, 125, 165, 145, 100][:n]
            base_right = list(base_left)
        else:
            base_top = [105 + rng.randint(0, 50) for _ in range(n)]
            base_bot = list(base_top)
            base_left = [base_top[0]] + [85 + rng.randint(0, 35) for _ in range(n - 2)] + [base_bot[0]]
            base_right = list(base_left)

        for v in range(3):
            g = [[rng.randint(95, 150) for _ in range(n)] for _ in range(n)]
            for x in range(n):
                g[0][x] = base_top[x]
                g[n - 1][x] = base_bot[x]
            for y in range(n):
                g[y][0] = base_left[y]
                g[y][n - 1] = base_right[y]
            if not match_unrot and v == 2:
                g[0][n // 2] = min(240, g[0][n // 2] + 45)
            grids.append(g)

        res = mc_spatial.seams(grids)
        split_hint = "val" if idx == 8 else "train"
        user_msg = (
            f"现有 3 张 `{n}×{n}` 地表变体亮度矩阵（`0..255`），拟启用四向旋转（`0° / 90° / 180° / 270°`）以消除铺砖重复感：\n"
            f"```json\n{json.dumps(grids, separators=(',', ':'))}\n```\n"
            "请按 Wildsbound 4 旋转接缝协议分析：\n"
            "1. 三张母图在未旋转状态下外圈是否一致（`unrotated_rims_equal`）；\n"
            "2. 展开全部 12 个旋转态（`3 变体 × 4 朝向`）做东邻与南邻有序拼接，总检查次数 `checks`、非零接缝数 `nonzero` 及最差接缝特征；\n"
            "3. 给出工程结论与最小修复方案（是否能直接四向旋转，还是需重构对称共享外缘或降级为仅允许 `0°/180°`）。"
        )
        worst_top = res["worst"][:3]
        if res["nonzero"] == 0:
            verdict = (
                "全部 `288` 组有序邻边像素差为 `0`，四向旋转接缝完全闭合。"
                "仍需补充视觉目检：检查 4 砖交角十字、内部纹理方向性与降采样后的远景低频斜带（边缘差为 0 并不自动排除亮框或内部条纹重复）。"
            )
        elif res["unrotated_rims_equal"]:
            verdict = (
                "典型**未旋转锁边陷阱**：三张母图在 `0°` 朝向时外圈逐像素一致（`unrotated_rims_equal = true`），"
                "但旋转 `90°/270°` 会把原上/下边转到左/右边（且部分边序反转），导致 `288` 组有序拼接中出现 "
                f"`{res['nonzero']}` 组非零接缝（最差峰值差 `{worst_top[0]['peak']}`，均值差 `{worst_top[0]['mean_abs']}`）。\n"
                "最小修复方案二选一：\n"
                "- **改边保四转**：仅将四条最外圈 `1 px` 统一为回文对称的共享边界序列（上=下=左=右且自身左右对称），保留内部 `3` 变体差异；\n"
                "- **保图限朝向**：若必须保留方向性亮暗边缘，将允许旋转收敛为仅 `0°/180°`（或锁定无旋转并靠多变体权重打破重复），同时重算每朝向权重以维持目标母图比例。"
            )
        else:
            verdict = (
                f"母图在未旋转状态下外圈即已不一致（`unrotated_rims_equal = false`），四向展开后在 `288` 组邻边中触发 `{res['nonzero']}` 组接缝断层"
                f"（最差对 `{worst_top[0]['a']}` 与 `{worst_top[0]['b']}` 的 `{worst_top[0]['edge']}` 边，均值差 `{worst_top[0]['mean_abs']}`、峰值 `{worst_top[0]['peak']}`）。\n"
                "最小修复方案：先将变体 2 越界的外缘像素复位回与主砖一致的 4 向对称外圈，再复跑 `mc_spatial.py seams` 将 `nonzero` 压回 `0`。"
            )
        asst_msg = (
            f"### 4 旋转 288 接缝定量审计\n\n"
            f"- `unrotated_rims_equal`: `{str(res['unrotated_rims_equal']).lower()}`\n"
            f"- `unique_grids`: `{res['unique_grids']}`（来自 `3` 变体 × `4` 旋转 = `12` 状态）\n"
            f"- 有序邻接总数 `checks`: `12 × 12 × 2 = {res['checks']}`（东邻 `144` + 南邻 `144`）\n"
            f"- 非零断层数 `nonzero`: `{res['nonzero']}`\n"
            f"- 最差 Top-3 邻接对：\n```json\n{json.dumps(worst_top, ensure_ascii=False, indent=2)}\n```\n\n"
            f"### 根因判定与最小修复方案\n\n{verdict}"
        )
        out.append(
            {
                "id": f"track_h_seam_{idx:03d}_{case_name}",
                "track": "track_h_tile_seam_math",
                "source_model": "mc_spatial_deterministic_v1",
                "asset_id": "spatial_math/tile_seams",
                "stage": "spatial_cot",
                "split_hint": split_hint,
                "images": [],
                "messages": [
                    {"role": "system", "content": SYSTEM_CRAFT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst_msg},
                ],
            }
        )

    # 8 variant marginal weight calibration problems
    weight_cases = [
        ([5, 2, 1], [4, 2, 1], "青灰板岩（主砖/潮湿/罕见地衣）"),
        ([5, 2, 1], [4, 4, 1], "海崖玄武岩（主砖/风化/结晶点）"),
        ([6, 3, 1], [4, 2, 1], "浅滩砂砾（平沙/水波/贝壳）"),
        ([4, 2, 1], [4, 2, 1], "干裂泥壳（主壳/湿裂/苔斑）"),
        ([5, 3, 2], [4, 2, 1], "林地苔砖（干苔/湿苔/落叶）"),
        ([5, 2, 1], [4, 1, 1], "风蚀砂岩（等向主砖/方向纹/化石）"),
        ([7, 2, 1], [4, 2, 2], "熔灰岩面（干灰/微光缝/焦斑）"),
        ([5, 2, 1], [2, 2, 1], "层理页岩（双向主砖/双向湿砖/定向裂砖）"),
    ]
    for idx, (ratios, rots, label) in enumerate(weight_cases, 1):
        # Solve minimal integer per-orientation weights w_i such that w_i * rots[i] proportional to ratios[i]
        # w_i = ratios[i] * L / rots[i] where L = lcm(rots)
        lcm_r = 1
        for rv in rots:
            lcm_r = lcm_r * rv // math.gcd(lcm_r, rv)
        raw_w = [ratios[i] * (lcm_r // rots[i]) for i in range(3)]
        g = raw_w[0]
        for x in raw_w[1:]:
            g = math.gcd(g, x)
        per_orient = [x // g for x in raw_w]
        group_totals = [per_orient[i] * rots[i] for i in range(3)]
        total_w = sum(group_totals)
        naive_totals = [ratios[i] * rots[i] for i in range(3)]
        naive_sum = sum(naive_totals)
        split_hint = "val" if idx == 8 else "train"

        user_msg = (
            f"为地表方块族「{label}」配置 3 组母图的随机变体权重。要求三组母图的最终边际出现概率严格满足 `{ratios[0]}:{ratios[1]}:{ratios[2]}`。\n"
            f"受纹理方向性约束，三组母图允许的旋转朝向数分别为 `{rots[0]}、{rots[1]}、{rots[2]}` 个。\n"
            "请计算：\n"
            "1. 如果直接把母图目标比例当成每个朝向的权重，会导致实际边际比例偏斜成多少？\n"
            "2. 为严格保持目标边际比例，三组母图每个朝向应填写的最小整数权重是多少？给出验算过程与最终配置摘要。"
        )
        asst_msg = (
            f"### 1. 误把组比例当单朝向权重的偏斜分析\n\n"
            f"若直接给每个旋转项填 `{ratios[0]}, {ratios[1]}, {ratios[2]}`，各母图实际总权重会变成：\n"
            f"- 组 0：`{ratios[0]} × {rots[0]} = {naive_totals[0]}`（`{naive_totals[0]}/{naive_sum} = {naive_totals[0]/naive_sum:.1%}`）\n"
            f"- 组 1：`{ratios[1]} × {rots[1]} = {naive_totals[1]}`（`{naive_totals[1]}/{naive_sum} = {naive_totals[1]/naive_sum:.1%}`）\n"
            f"- 组 2：`{ratios[2]} × {rots[2]} = {naive_totals[2]}`（`{naive_totals[2]}/{naive_sum} = {naive_totals[2]/naive_sum:.1%}`）\n"
            f"实际比例被扭曲为 `{naive_totals[0]}:{naive_totals[1]}:{naive_totals[2]}`，方向受限的稀有变体被严重稀释。\n\n"
            f"### 2. 严格保持 `{ratios[0]}:{ratios[1]}:{ratios[2]}` 的最小整数单朝向权重\n\n"
            f"设单朝向权重为 `w_i`，需满足 `w_i × rot_i ∝ ratio_i`，即 `w_i ∝ ratio_i / rot_i`。\n"
            f"取 `lcm({rots[0]}, {rots[1]}, {rots[2]}) = {lcm_r}` 乘以目标比例并除以各组朝向数，得初始解 `{raw_w}`；约去最大公约数 `{g}` 得最小整数解：\n"
            f"- 组 0（`{rots[0]}` 朝向）：每朝向权重 **`{per_orient[0]}`** → 组总权重 `{group_totals[0]}`（`{group_totals[0]}/{total_w} = {group_totals[0]/total_w:.2%}`）\n"
            f"- 组 1（`{rots[1]}` 朝向）：每朝向权重 **`{per_orient[1]}`** → 组总权重 `{group_totals[1]}`（`{group_totals[1]}/{total_w} = {group_totals[1]/total_w:.2%}`）\n"
            f"- 组 2（`{rots[2]}` 朝向）：每朝向权重 **`{per_orient[2]}`** → 组总权重 `{group_totals[2]}`（`{group_totals[2]}/{total_w} = {group_totals[2]/total_w:.2%}`）\n\n"
            f"```json\n"
            f"{json.dumps({'target_ratio': ratios, 'rotations_per_variant': rots, 'per_orientation_weight': per_orient, 'marginal_totals': group_totals, 'total_weight': total_w}, ensure_ascii=False, indent=2)}\n"
            f"```\n"
            f"验算：`{group_totals[0]}:{group_totals[1]}:{group_totals[2]}` 严格等价于 `{ratios[0]}:{ratios[1]}:{ratios[2]}`。"
        )
        out.append(
            {
                "id": f"track_h_weight_{idx:03d}",
                "track": "track_h_variant_weight_math",
                "source_model": "mc_spatial_deterministic_v1",
                "asset_id": "spatial_math/variant_weights",
                "stage": "spatial_cot",
                "split_hint": split_hint,
                "images": [],
                "messages": [
                    {"role": "system", "content": SYSTEM_CRAFT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst_msg},
                ],
            }
        )

    return out


# 24 Tide Station Tasks translated strictly to Wildsbound Sculpted System (Blockbench free box_uv:false + LabPBR 1.3 + Blender 5.3 Cycles)
TIDE_STATION_SOLUTIONS: dict[str, dict] = {
    "W01-1": {
        "asset_id": "tide_station/slate_terrain",
        "brief_override": None,
        "response": """### 1. 三值块面布局（16×16 青灰板岩主砖）
- **色阶与冷暗暖亮色相偏移**（5 阶主坡，不加黑灰平涂）：深缝 `#293140`（约 8%）、次暗压边 `#465565`（约 24%）、中灰岩面 `#66777C`（约 47%）、受光浅灰 `#88958B`（约 17%）、断角高光 `#B4B297`（约 4%）。
- **块面结构**：以两块宽度不等的水平错台岩片构成大底（上片高 7 px、下片高 9 px，横向跨砖交错 5 px），避免把 16×16 划成对称豆腐块。
- **裂缝与受光棱**：一处 4 px 短裂缝终止于中右岩片内部；另一处微斜裂隙穿过右边界并在左边界续接。仅在被上方岩片遮压的下沿绘制 `1 px` 暗缝，受光亮棱在断角前 `2 px` 截断，严禁围满整块闭合亮框。

### 2. 防网格暴露与平铺验收
- **四角排查**：四顶点 `[0,0], [15,0], [0,15], [15,15]` 均落在中灰/次暗平稳带，不摆放高反差暗洞或亮斑，消除 `3×3` 拼接时的十字网格点。
- **LabPBR 1.3 配套通道（Blockbench free / Cycles 验证）**：干岩面 `_s.R = 28..45`（高粗糙哑光）、`_s.G = 10`（介质 F0≈3.9%）、`_s.B = 0`、`_s.A = 255`（无发光）；`_n.B` 压缝 `192..210`、岩面 `255`；`_n.A` 高度 `122..134`。
- **灰度与降采样检查**：去掉全部高光与着色后，原尺寸与 `3×3` 墙面仍可在 1 秒内读出横向叠压层理；在 Blender Cycles 中对像素贴图强制 `Closest` 过滤并检查远景低频斜带。""",
    },
    "W01-2": {
        "asset_id": "tide_station/slate_terrain",
        "brief_override": None,
        "response": """### 1. 三变体分工与语义掩码（主砖 / 潮湿结构 / 罕见地衣）
- **外缘锁定**：三张母图在 `1 px` 外圈保持完全一致的四向对称共享像素带，仅在内部 `14×14` 区域重绘结构差异。
- **潮湿变体**：将水分积聚严格限定在**地势较低的裂缝与凹槽**（而非高凸岩脊），压低凹槽底色明度并向冷蓝偏色相 `8°–12°`，确保关闭光影（Shader Off）时仍可直观分辨湿洼与干脊。
- **罕见地衣变体**：仅占面积 12%–18% 的不对称青绿地衣色簇（`>=2×2 px` 连通，零孤立单像素），附着在单一岩片转角处而非铺满中心，防止平铺出现波点阵列。

### 2. LabPBR 1.3 光滑度与通道方案
| 语义区 | `_s.R`（感知光滑度） | 线性粗糙度 `(1-s)^2` | `_s.G` (F0) | `_s.B` (孔隙/SSS) | `_n.B` (AO) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 干板岩脊 | `24–48` | `0.66–0.82` | `10` | `0` | `255` |
| 潮湿凹槽/裂隙 | `185–222` | `0.02–0.08` | `10` | `32`（湿润孔隙，`<65` 防误触发 SSS） | `185–205` |
| 罕见地衣斑 | `18–35` | `0.74–0.86` | `10` | `85`（微弱有机漫散射） | `235` |

### 3. `5:2:1` 边际概率权重换算
- 若三组母图均支持 4 旋转（4, 4, 4），每朝向权重填 `5, 2, 1`（总权重 32，边际 `20/32, 8/32, 4/32`）。
- 若潮湿变体因流向只许 2 旋转、地衣仅许 1 旋转（朝向数 `4, 2, 1`），严禁照抄 `5, 2, 1`（会偏成 `20:4:1`）；必须改写为每朝向权重 **`5, 4, 4`**（各组总权重 `20, 8, 4`，严格保持 `5:2:1`）。""",
    },
    "W01-3": {
        "asset_id": "tide_station/slate_terrain",
        "brief_override": None,
        "response": """### 1. 同向相合却异向断开的几何根因
- 原母图上、下边缘存在浅色短线，左、右边缘存在暗色短线。未旋转（`0°`）拼接时，上接下（浅碰浅）、左接右（暗碰暗），故 `unrotated_rims_equal == true` 呈现假通过。
- 启用四向旋转后，`90°` 与 `270°` 会把原上/下浅边转至东/西侧，与邻块 `0°` 的暗边正面相撞；在 `12×12×2 = 288` 组有序邻接检查中，多达 `144` 组出现高对比接缝跳变。

### 2. 最小修改范围与两套可控修复策略
- **策略 A（保四向旋转，仅改外圈 1 px）**：保留内部 `14×14` 主体岩片不动，仅将四条外缘 `1 px` 统一压平为回文对称的中灰过渡带（亮短线与暗短线全部向内缩 `1 px`，止于第 2 圈），重新跑 `mc_spatial.py seams` 验证 `288/288` 零接缝。
- **策略 B（不改原画，收紧允许朝向）**：若浅/暗边承载横向层理不可抹平，将允许旋转集合限定为 `{0°, 180°}`（2 朝向），保持上/下只碰上/下、左/右只碰左/右；若三变体旋转数随之变为非均匀组合，同步按 `w_i ∝ ratio_i / rot_i` 重算单朝向权重以保 `5:2:1` 母图概率。
- **远景复查**：仅靠边缘差数值为 0 不可直接放行，须输出 `4×4` 混砖角点与 `12×12` 缩小远景图人工排查高频重复斜带。""",
    },
    "W01-4": {
        "asset_id": "tide_station/slate_terrain",
        "brief_override": None,
        "response": """### 1. 地表砖转立墙的纹理方向分离设计
- **顶面不变**：直接复用已验收的 `16×16` 青灰板岩地表纹理作为墙顶面，不破坏既有地表资产；且将顶面随机变化与侧面完全解耦，避免顶面切变体时打乱立面砖层。
- **侧面横向层理**：立墙 4 个垂直面（`north/south/east/west`）采用专用横向叠层板岩 UV 带，层理保持水平连续且不设置贯通整格的刺眼水平亮带；在 `90°` 墙角转折处保证相邻两面水平缝高程一致，形成包角大石压边。
- **Blockbench `free` 雕塑构件表达（`box_uv: false`）**：
  - 墙身主体 `wall_core`：`[0, 0, 0] -> [16, 16, 16]`，侧面 UV 禁用 `90°/270°` 随机旋转（仅允许水平翻转或横向偏移变体）；
  - 墙角加厚转角石 `corner_quoin_0/1`：略凸出 `0.35 BB`（厚 `1.4 BB`，父子实叠嵌合 `>=0.35 BB`），配合斜向微错台打破平板单调感；
  - 顶面与侧面分 UV 岛存放（间距 `>=4 px`），避免采样渗色。
- **防反光断裂检查**：墙角处禁止整体块随机旋转，在 Blender Cycles 斜光下检验转角两面高光与 LabPBR 法线切线方向连续一致。""",
    },
    "W02-1": {
        "asset_id": "tide_station/signal_lantern",
        "brief_override": None,
        "response": """### 1. Blockbench `free`（`box_uv: false`）16 单位方格信号灯雕塑规格
右手系（`+X` 东、`+Y` 上、`+Z` 南，接地 `min_y = 0.0`），底座与顶盖形成明确宽窄阶差，提手用真实几何贯通孔而非黑色假贴图：
```json
{
  "format": "free",
  "box_uv": false,
  "units_per_block": 16,
  "elements": [
    {"name": "base_plinth",  "from": [2.0,  0.0,  2.0], "to": [14.0,  2.0, 14.0], "origin": [8.0,  0.0, 8.0]},
    {"name": "base_collar",  "from": [3.5,  1.8,  3.5], "to": [12.5,  3.0, 12.5], "origin": [8.0,  2.0, 8.0]},
    {"name": "amber_core",   "from": [5.0,  2.8,  5.0], "to": [11.0, 11.8, 11.0], "origin": [8.0,  7.3, 8.0]},
    {"name": "cage_post_nw", "from": [3.8,  2.6,  3.8], "to": [ 4.8, 12.2,  4.8], "origin": [4.3,  7.4, 4.3]},
    {"name": "cage_post_ne", "from": [11.2, 2.6,  3.8], "to": [12.2, 12.2,  4.8], "origin": [11.7, 7.4, 4.3]},
    {"name": "cage_post_sw", "from": [3.8,  2.6, 11.2], "to": [ 4.8, 12.2, 12.2], "origin": [4.3,  7.4, 11.7]},
    {"name": "cage_post_se", "from": [11.2, 2.6, 11.2], "to": [12.2, 12.2, 12.2], "origin": [11.7, 7.4, 11.7]},
    {"name": "cap_eave",     "from": [2.8, 11.8,  2.8], "to": [13.2, 13.6, 13.2], "origin": [8.0, 12.7, 8.0]},
    {"name": "handle_leg_l", "from": [5.2, 13.4,  7.5], "to": [ 6.1, 15.8,  8.5], "origin": [5.65, 14.6, 8.0]},
    {"name": "handle_leg_r", "from": [9.9, 13.4,  7.5], "to": [10.8, 15.8,  8.5], "origin": [10.35,14.6, 8.0]},
    {"name": "handle_bar",   "from": [5.2, 15.1,  7.5], "to": [10.8, 16.0,  8.5], "origin": [8.0, 15.55, 8.0]}
  ]
}
```
### 2. 结构与防闪烁验收
- **真实提手孔洞**：净孔尺寸 `3.8 × 1.5 BB`（`x∈[6.1, 9.9], y∈[13.6, 15.1]`），从前/后及斜侧均可清晰透空。
- **零共面 Z-Fighting + 实叠嵌合**：所有连接面实叠 `0.20–0.40 BB`（底座 `2.0` 嵌领圈 `1.8`、立柱 `2.6..12.2` 嵌底与顶盖、提手立柱 `13.4` 嵌顶盖），无两张完全共面的可见面。
- **LabPBR 1.3 分层**：旧黄铜框 `_s.G = 235`（金属）、`_s.R = 135..175`；琥珀灯芯 `_s.A = 210`（强自发光），Cycles 渲染验证 `visible_shadow = False` 的灯芯在外部 4 根立柱遮挡下投出锐利笼影。""",
    },
    "W02-2": {
        "asset_id": "tide_station/signal_lantern",
        "brief_override": None,
        "response": """### 1. 信号灯视觉语言向 16×16 建筑窗格的转译
- **继承视觉基因**：保留信号灯的阶梯折角黄铜包边（`_s.G = 235`, `_s.R = 140..175`）与冷青灰板岩外框，不新增杂色。
- **几何真开孔 + 区分镂空与半透明**：
  - 外窗框采用真实 3D 雕塑厚框（宽 `2.0 BB`、深 `3.0 BB`，居中于 `z∈[6.5, 9.5]`），中挺与横棂采用 `0.85 BB` 纤薄黄铜条（拒绝水泥砖膨胀到 `1.7 BB`），形成 4 格真实贯通窗洞。
  - 窗格金属花饰若用薄片表达，严格使用**二值镂空（`alpha ∈ {0, 255}`）**，且孔洞周围 `1 px` 填充与黄铜同色相暗边，禁止半透明抗锯齿黑边；玻璃本体另置独立半透明玻璃面（Cycles `BsdfGlass` / 渲染层分离，不与镂空格栅混在同一二值通道）。
  - **禁止套用树叶开孔率**：建筑格栅按结构受力与采光比例设计开孔（本例实框占 ~34%、通孔占 ~66%），不机械套用树叶 22–35% 规则。

### 2. 亮/暗双背景对照验收
- **背后置强暖光源**：远看仍能清晰读出粗外框 + 十字中挺的层级，镂空边缘零黑晕溢色。
- **背后置暗青灰石墙**：黄铜框靠冷暗/暖亮高光棱（`#5B4326 -> #B68F4A -> #E5CA7A`）独立跳出，不与暗背景粘连。""",
    },
    "W02-3": {
        "asset_id": "tide_station/signal_lantern",
        "brief_override": None,
        "response": """### 1. 故障根因定位（邻块吞面）
- 灯芯相对方块外边界向内缩进 `3` 单位（`x∈[5,11]` 距外墙 `0`/`16` 尚有 `5` 单位或内缩 `3` 单位净空），本应始终可见。
- 当紧邻实心方块时灯芯侧面突然消失，第一疑点是灯芯的四个侧面被错误写入了指向外边界的 `cullface`（面剔除）标记：一旦引擎检测到对应方向存在不透明邻块，便错误跳过内缩面的绘制。

### 2. 最小可逆修复补丁
- **仅移除内缩灯芯侧面的无效 `cullface` 字段**，保留贴合外边界的底座底面（`down: y=0`）及其他真正会被实心邻块严密贴合遮挡的面剔除优化，严禁一刀切删光全模型所有 `cullface`：
```json
{
  "op": "remove_face_cullface",
  "target_element": "amber_core",
  "faces": ["north", "south", "east", "west"],
  "preserve_cullface": [
    {"element": "base_plinth", "face": "down", "cullface": "down"}
  ],
  "rollback": "restore amber_core face cullface keys from pre-patch snapshot"
}
```
### 3. 四邻方向回归测试
分别在东、西、南、北四侧紧贴实心不透明方块渲染/加载核验，确认灯芯四侧面完整可见、底座贴地底面在实心地面上仍正常参与剔除。未在目标引擎实测前标注「待实机复验」。""",
    },
    "W02-4": {
        "asset_id": "tide_station/signal_lantern",
        "brief_override": None,
        "response": """### 1. 落地灯改造为顶挂信号灯（天花板底 `y = 16.0`）
严禁仅将原落地模型或贴图简单上下翻转（会导致受光高光倒置、底座与顶盖语意颠倒、底面漏空）。正确做法是**保持灯芯与灯身正置、重构顶挂链架并补全底部封口**：
```json
{
  "format": "free",
  "box_uv": false,
  "ceiling_y": 16.0,
  "attach_point": [8.0, 16.0, 8.0],
  "bottom_clearance_y": 2.4,
  "elements_delta": [
    {"op": "translate_group", "group": "lantern_body", "delta": [0.0, 2.4, 0.0]},
    {"op": "add_cube", "name": "bottom_finial", "from": [6.4, 1.6, 6.4], "to": [9.6, 2.6, 9.6], "origin": [8.0, 2.1, 8.0]},
    {"op": "replace_handle_with_chain", "elements": [
      {"name": "ceiling_plate", "from": [6.0, 15.2, 6.0], "to": [10.0, 16.0, 10.0], "origin": [8.0, 15.6, 8.0]},
      {"name": "chain_link_top", "from": [7.4, 13.8, 7.6], "to": [8.6, 15.4, 8.4], "origin": [8.0, 14.6, 8.0]},
      {"name": "chain_link_mid", "from": [7.6, 12.6, 7.4], "to": [8.4, 14.1, 8.6], "origin": [8.0, 13.35, 8.0]}
    ]}
  ]
}
```
### 2. 接点、底视图与边界检查
- **挂点实触天花板**：`ceiling_plate` 顶面严格齐平 `y = 16.0`，链环交叉正交实叠 `>=0.20 BB`，无悬空。
- **底面完整封口**：向上仰视时，`base_plinth` 底面必须赋予完整黄铜底板 UV 与底坠 `bottom_finial`（绝不可沿用落地版的剔除底面造成仰视破洞）。
- **原落地灯只读保留**：新建 `signal_lantern_hanging.bbmodel`，原落地灯源文件保持字节不变；游戏内碰撞盒与附着放置规则另行实机核验。""",
    },
    "W03-1": {
        "asset_id": "tide_station/pack_beast",
        "brief_override": None,
        "response": """### 1. 四足驮兽 Blockbench `free` 骨架与体块比例（胸厚后躯低）
坐标右手系（前向 `-Z`，接地 `min_y = 0.0`），全模型纯雕塑方块 + 纯旋转 FK 驱动（非根骨 0 位移轨）：
- **体块锚点**：厚实前胸 `chest`（宽 `10.0`、高 `9.2`、深 `9.0`，重心偏前）、略低后躯 `pelvis`（宽 `8.6`、高 `7.6`、深 `8.0`）、低垂宽头 `head` 经短粗颈 `neck` 连入前胸。
- **肩胯与四足枢轴**：
  - 前肩 `leg_fl/fr` 枢轴 `[±4.2, 8.6, -4.6]`，落地足点 `[±4.2, 0.0, -4.6]`；
  - 后胯 `leg_bl/br` 枢轴 `[±3.8, 7.4, +4.4]`，落地足点 `[±3.8, 0.0, +4.4]`；
  - 每条腿分 `upper_leg -> lower_leg -> hoof` 三段纯旋转 FK，父子接头实叠 `>=0.35 BB`。

### 2. 四足轻步循环相位表（24 帧 / 1.0 s，步幅 `12.0 BB/周期`）
严禁把四腿做成左右同步钟摆，采用真实四拍对角序 `BL(0%) -> FL(25%) -> BR(50%) -> FR(75%)`（单足 75% 支撑 / 25% 摆动）：
| 帧 | 支撑足集合 | 摆动足 | 胸/胯承重姿态 |
| :---: | :--- | :--- | :--- |
| `0` | FL, BR, FR | BL 离地前摆 | 右后胯承重微抬，前胸稳平 |
| `6` | BL, BR, FR | FL 抬膝前迈 | 左后着地，右前肩承重微倾 `+2.5°` |
| `12` | BL, FL, FR | BR 离地前摆 | 与帧 0 镜像对称，左前承重 |
| `18` | BL, FL, BR | FR 抬膝前迈 | 右后着地，左前肩承重微倾 `-2.5°` |
| `24` | 同帧 `0` | 首尾严格闭合 | `loop_mismatches == 0` |
- **防滑足验证**：在原地预览时支撑足相对 `root` 匀速向 `+Z` 回退 `12.0 BB/s`；叠加上游实体前移速度 `-12.0 BB/s` 后，实测支撑窗口内足底世界漂移 `<0.05 BB` 且全程 `min_y >= 0.0` 不穿地。""",
    },
    "W03-2": {
        "asset_id": "tide_station/pack_beast",
        "brief_override": None,
        "response": """### 1. 陆生驮兽向水栖近缘种的结构转译（禁止只换蓝皮肤）
- **保留近缘血缘锚点**：严格继承原驮兽的厚眉弓方头比例、钝吻轮廓与额中淡金斑纹（去色后单看头部仍一眼识别为同科生物）。
- **重构水栖躯干与推进链**：
  - 将高耸厚胸拉长为流线水滴躯干，前肢重塑为宽扁带倾斜翼面的胸鳍 `pectoral_L/R`（肩枢轴 `[±4.2, 5.2, -4.0]`，负责转向与减速刹车）；后肢退化收拢为贴腹稳定小鳍；
  - 新增 4 节连续推进尾链 `tail_1 -> tail_2 -> tail_3 -> tail_fin`（总长 `18 BB`），尾鳍末端用硬边二值透明薄片（`alpha ∈ {0, 255}`，双面不透明 UV 优选防单面消失）绘出分叉半月尾缘。

### 2. 游动相位滞后与顶视方向可读性
- **从前到后的行波滞后（24 帧循环）**：`body_yaw(t) = 5° sin(ωt)`，`tail_1(t) = 10° sin(ωt - 45°)`，`tail_2(t) = 16° sin(ωt - 95°)`，`tail_3(t) = 22° sin(ωt - 145°)`，`tail_fin(t) = 26° sin(ωt - 190°)`，确保顶视图一眼读出向 `-Z` 推进方向且大角度转弯时尾柄无折断、头部轮廓依旧清晰。
- **UV 与 LabPBR 调整**：原四足 UV 岛重映射给胸鳍与尾链（像素密度差 `<=1.6×`）；全身体表 `_s.R` 提升至 `175–215`（湿润皮肤高光），额斑维持暖琥珀点缀色与冷青灰海体分离。""",
    },
    "W03-3": {
        "asset_id": "tide_station/pack_beast",
        "brief_override": None,
        "response": """### 1. 世界系支撑滑足数学求解
- 已知支撑期内：
  - 根骨世界位移：`ΔP_root = (3, 0, -4)`；
  - 腿部当前姿态额外造成的脚掌世界位移：`ΔP_leg = (-2, 0, 3)`。
- 当前脚掌总世界位移：`ΔP_total = ΔP_root + ΔP_leg = (3 - 2, 0 + 0, -4 + 3) = (1, 0, -1)`，即该支撑足相对地面向前右方滑动了 `(1, 0, -1)`。
- 为使支撑脚在世界坐标系保持静止，必须施加的剩余世界补偿位移为：
  `ΔP_comp = -ΔP_total = (-1, 0, 1)`。

### 2. 最小定向修复与邻帧过渡验证
- **仅修改该条支撑腿的逆解/关节角补偿**（若父骨带旋转，先将世界补偿 `(-1, 0, 1)` 乘以父骨世界旋转逆矩阵 `R_parent^T` 转入腿局部系再转译为髋/膝/踝纯旋转 FK 增量，严禁把局部坐标直接加到世界位移里），其余三条腿的关键帧与轨迹逐字节不变。
- **邻帧回归**：分别在修正前、后把 `ΔP_root` 计入总位置输出脚点轨迹表，确认支撑期首末及中间帧漂移归零，且离地过渡帧（从支撑切摆动）无突跳速度尖峰。""",
    },
    "W03-4": {
        "asset_id": "tide_station/pack_beast",
        "brief_override": None,
        "response": """### 1. 门洞净宽审计（严禁直接整体缩小动物）
- 原驮兽背宽 `10.0 BB`，两侧货箱各外伸 `3.0 BB`，静态总宽 `10 + 3 + 3 = 16.0 BB > 15.0 BB`（门净宽），无法直行通过。
- 即使勉强缩到 `14.8 BB`，行走时左右重心摆动与货箱晃动也会在动态帧穿门，**严禁仅凭静帧刚好卡进门就判通过**。

### 2. 保留总储物容积的结构重组方案
将“左右厚挂箱”改组为**高耸贴背驼鞍 + 薄型贴腹侧袋 + 前后错落捆扎**（保持总容积 `>=` 原双侧箱）：
- **左右侧袋减厚**：每侧外凸由 `3.0 BB` 降至 `1.6 BB`，静态总宽降至 `10 + 1.6 + 1.6 = 13.2 BB`，相对 `15.0 BB` 门洞留出每侧 `0.9 BB`（合计 `1.8 BB`）的动态步态侧摆安全裕量。
- **容积向上/向后转移**：在 `chest` 与 `pelvis` 上方新增贴背主货捆（宽 `8.4 BB`、高 `3.8 BB`、长 `11.5 BB`），补足甚至超出原侧箱容积；同步核验过门总高度（含顶捆最高点 `<` 门净高减 `1.0 BB` 步态起伏裕量）。
- **步态复查**：加载完整行走循环评估半帧外接包围盒，验证全程最大瞬时 X 宽 `<= 14.2 BB < 15.0 BB`，实机碰撞盒需单独复核。""",
    },
    "W04-1": {
        "asset_id": "tide_station/mist_courier",
        "brief_override": None,
        "response": """### 1. 「雾港信翼」Blockbench `free` 骨架与体块规格（无纹理灰模先行）
右手系（`+X` 东=**解剖左侧**、`+Y` 上、`+Z` 南，前向 `-Z`，接地 `min_y = 0.0`）。两足承重、前肢即翼（绝不多长第三对前肢）、方头、长平尾，**仅解剖左翼（`+X`）腕部挂 1 枚铜铃**：
```json
{
  "format": "free",
  "box_uv": false,
  "bones": [
    {"name": "root", "parent": null, "origin": [0, 0, 0]},
    {"name": "pelvis", "parent": "root", "origin": [0, 8, 0]},
    {"name": "chest", "parent": "pelvis", "origin": [0, 10, -0.5]},
    {"name": "head", "parent": "chest", "origin": [0, 14.5, -2.5]},
    {"name": "wing_L_upper", "parent": "chest", "origin": [3, 12, 0]},
    {"name": "wing_L_fore", "parent": "wing_L_upper", "origin": [7, 12, 0]},
    {"name": "wing_L_tip", "parent": "wing_L_fore", "origin": [11, 12, 0]},
    {"name": "brass_bell_L", "parent": "wing_L_fore", "origin": [11, 11.4, 0]},
    {"name": "wing_R_upper", "parent": "chest", "origin": [-3, 12, 0]},
    {"name": "wing_R_fore", "parent": "wing_R_upper", "origin": [-7, 12, 0]},
    {"name": "wing_R_tip", "parent": "wing_R_fore", "origin": [-11, 12, 0]},
    {"name": "leg_L", "parent": "pelvis", "origin": [1.8, 8, 0.5]},
    {"name": "leg_R", "parent": "pelvis", "origin": [-1.8, 8, 0.5]},
    {"name": "tail_1", "parent": "pelvis", "origin": [0, 8.5, 3]},
    {"name": "tail_2", "parent": "tail_1", "origin": [0, 8.5, 8]}
  ]
}
```
### 2. 收翼与抬翼铃位空间预测（交付前必算）
- **绑定态铃心**：`(11, 11.4, 0)`（位于 `+X` 侧，正面由北向南看落于画面**左侧**）。
- **抬翼预测**：左肩 `wing_L_upper` 绕 `+Z` 旋转 `+90°` 时，相对向量 `(8, -0.6, 0)` 变为 `(0.6, 8, 0)`，新铃心为 `(3.6, 20.0, 0)`；镜像对侧 `wing_R_upper` 须绕 `+Z` 转 `-90°` 才能同向抬升，且**严格不复制铜铃**（全模型铃数 `== 1`）。
- **收翼遮挡预测**：左翼向后贴背折叠后，铃铛位于 `(+3.6, 10.5, +4.2)`；因此**正视图**会被躯干遮挡不可见，**东侧视图（`+X` 侧）与背斜视图**完整可读。交付正/侧/顶 + 背斜四张冷灰剪影核验投影一致性。""",
    },
    "W04-2": {
        "asset_id": "tide_station/mist_courier",
        "brief_override": None,
        "response": """### 1. 长尾近缘种结构延展与 Blockbench `free` 骨骼分工
- **保留识别基线**：锁死原信翼的方头轮廓、肩肘腕三段翼根与两足姿态；从骨盆后沿延伸 4 节连续细长尾链 `tail_1 -> tail_2 -> tail_3 -> tail_4 -> tail_beacon`（每节实叠 `>=0.25 BB`），尾链独立挂于 `pelvis` 下，严禁挂入 `head` 或 `chest` 导致转头时整条尾跟着硬甩。
- **独立视线与眨眼控制**：保留 `head` 与 `neck` 双级偏航/俯仰；新增独立微距眼睑块 `eyelid_L/R`（距眼球外浮 `0.15 BB` 防 Z-Fighting，仅在眨眼 3 帧内旋转闭合）或双帧 UV 切换。

### 2. 姿态切换与局部发光控制（LabPBR 1.3）
- **待机与转头无瞬移切换**：所有姿态统一从绑定零姿出发，待机（`idle`）驱动胸呼吸与尾链 4 节滞后缓摆，转头（`look_around`）仅叠加 `neck`/`head` 旋转通道，与尾链零轨道冲突；切换姿态在 `0.25 s` 内线性插值消除跳变。
- **局部发光层隔离**：在 `_s.png` Alpha 通道中，仅将尾端 `tail_beacon` 晶体 UV 岛设为 `_s.A = 200`（暖琥珀微光），其余全身所有像素严格锁死 `_s.A = 255`（LabPBR 关闭发光）；灰底自检确认零溢光串色。""",
    },
    "W04-3": {
        "asset_id": "tide_station/mist_courier",
        "brief_override": None,
        "response": """### 1. 故障根因诊断
- 静止态肩轴 `P = (3, 10, 0)`，铃心 `T = (11, 10, 0)`，相对向量 `v = T - P = (8, 0, 0)`。
- 肩绕 `+Z` 旋转 `+90°` 后，铃铛留在原处 `(11, 10, 0)`，说明铜铃节点被错误挂在了 `root`（或世界层级）下，而未成为左翼骨骼 `wing_L_upper`（或其远端 `wing_L_fore`）的子节点。
- **严禁症状作弊**：绝不能在最后一帧手工给铃铛打位移关键帧去“追”翅膀（中间帧会走直线弦而非半径 `8` 的圆弧，彻底脱离翼尖）。

### 2. 最小绑定修复补丁（不动纹理、不动右翼）
```json
{
  "op": "reparent_preserve_bind_world",
  "node": "brass_bell_L",
  "old_parent": "root",
  "new_parent": "wing_L_upper",
  "bind_world_pos": [11.0, 10.0, 0.0],
  "local_offset_under_new_parent": [8.0, 0.0, 0.0],
  "invariants": ["textures_unchanged", "wing_R_unchanged", "bell_count == 1"]
}
```
### 3. 三态数学复验
- **首帧（`0°`）**：铃心 `(11, 10, 0)`，距肩距离 `8.0`；
- **半抬（`45°`）**：铃心 `(3 + 8 cos45°, 10 + 8 sin45°, 0) = (8.6569, 15.6569, 0)`，距肩距离严格为 `8.0000`；
- **末帧（`90°`）**：铃心 `(3, 18, 0)`，距肩距离 `8.0000`。""",
    },
    "W04-4": {
        "asset_id": "tide_station/mist_courier",
        "brief_override": None,
        "response": """### 1. 展翼宽度审计与过门约束
- 已知躯干宽 `6.0`，单翼从肩外伸 `8.0`（加上翼膜厚度与左侧铜铃外缘约 `0.8`），完全展开翼展至少 `6 + 8 + 8 = 22.0 BB`（含附件约 `22.8 BB`），远超门洞净宽 `12.0 BB`。
- **防误判红线**：严禁只测骨骼端点坐标而忽略翼膜厚度、外沿羽片和左侧铜铃实体包围盒。

### 2. 平滑收翼过门序列（纯旋转 FK，预留安全裕量）
- **提前收束（进门前 `0.4 s` / `10` 帧完成）**：
  1. `wing_L/R_upper` 绕 Y 向后收 `68°`、绕 Z 下贴 `-14°`；
  2. `wing_L/R_fore` 反向折回贴体 `105°`，将外伸量压至每侧 `<= 2.1 BB`；
  3. 左翼铜铃 `brass_bell_L` 随腕折入背侧庇护区，最终实体最外包络宽 `<= 10.6 BB < 12.0 BB`（每侧保留 `>=0.7 BB` 动态净空），总高 `<= 19.2 BB < 21.0 BB`。
- **全过程校验**：对进门、穿门、出门连续 1/2 帧（`0.5f`）做实体网格（含翼膜与铜铃）在门平面 `XY` 投影的外接矩形检查，确保任意中间帧零穿门框，且穿门后再自然展翼；引擎碰撞体另行实机核验。""",
    },
    "W05-1": {
        "asset_id": "tide_station/harbor_npcs",
        "brief_override": None,
        "response": """### 1. 引航员去色剪影设计（Blockbench `free` 人形基础骨）
全套职业辨识必须在**纯中灰无贴图状态**下成立，绝不依赖衣服配色区分职业：
- **核心轮廓锚点**：高耸带斜檐防雨高帽（高于标准人形头顶 `+5.5 BB`，侧檐压低但右前侧留切角防挡手）、宽硬防雨布披肩（拓宽肩部倒梯形轮廓）、右手持带硬边双面布旗的短信号旗杆（旗面 `5.5 × 3.8 BB` 水平侧挑，背面同样可读）。
- **骨架层级**：共享标准人形骨架 `root -> pelvis -> torso -> (head -> tall_hat, arm_L, arm_R -> prop_socket_R -> signal_flag, leg_L, leg_R)`，旗面追加 `flag_cloth_1 -> flag_cloth_2` 两节次级摆动骨。

### 2. 「先看目标、再举旗指向」动作节奏与斜俯视检验
- **帧 `0–6`（发现船只）**：先转 `head` 与上胸朝向目标方位，身体重心微沉，右手保持持旗待命；
- **帧 `7–14`（明确指向）**：`arm_R` 沿视线方向平举展旗，`flag_cloth_1/2` 滞后 `2–3` 帧飘起；
- **斜俯视（Dungeons 玩法视角）与背面复查**：核验高帽檐在 `45°` 斜俯视下绝不遮挡举旗手与旗面方向；从正背面观察时，斜伸出的旗杆与飘旗仍能清楚传达“港口引航员”身份。""",
    },
    "W05-2": {
        "asset_id": "tide_station/harbor_npcs",
        "brief_override": None,
        "response": """### 1. 基于引航员共享骨架的「修灯匠」职业转译
- **零改骨复用**：100% 复用引航员的人形主骨架（`root/pelvis/torso/head/arm_L/arm_R/leg_L/leg_R/prop_socket_R`），确保基础行走、转头、待机动画直接迁移，不靠放大眼睛或换色块充数。
- **三大去色轮廓替换**：
  1. 去掉高帽与防雨披肩，改为**低扣圆框黄铜护目镜**（前凸 `1.1 BB`，镜片 `_s.R=215` 湿润高光）；
  2. 腰腹套入**厚重皮革围裙**（`torso` 与 `pelvis` 前片外覆 `0.55 BB` 雕塑皮层，下摆留开衩避免步行穿腿）；
  3. 仅在右胯挂**单侧鼓囊工具包**（绑于 `pelvis`，弯腰时随骨盆自然转动不穿腹）。

### 2. 「托灯检查」双手机位与安全距离校验
- **动作编排**：左手 `arm_L` 平托信号灯底座，右手 `arm_R` 捏小扳手靠近灯罩侧框做检视微调，头微微前倾盯准灯芯。
- **零穿模核验**：在弯腰、低头、左右轻摇灯体全周期内检查双手与热灯芯保持 `>=0.8 BB` 安全净空，手掌绝不穿进灯笼立柱或灯芯；移去全部颜色后，与引航员并排对比仍可一秒区分两职业。""",
    },
    "W05-3": {
        "asset_id": "tide_station/harbor_npcs",
        "brief_override": None,
        "response": """### 1. 背包转头横穿肩甲的根因
- 背架节点被错误挂在 `head`（头骨）下，导致头部执行左右偏航（Yaw）或俯仰（Pitch）时，整副背架绕颈轴横扫并刺穿双侧肩甲。
- **常见操作陷阱**：在编辑树里直接把 `backpack` 拖到 `torso` 下却不换算局部偏移，会导致背架在绑定态瞬间跳位。

### 2. 保持站姿世界坐标不变的最小重绑补丁
设绑定站姿下 `head` 原点为 `P_head = (0, 24, 0)`、`torso` 原点为 `P_torso = (0, 12, 0)`，原背架相对头骨局部偏移为 `offset_old = (0, -6, 4)`，则背架世界坐标为 `W_pack = (0, 18, 4)`；重挂到 `torso` 后必须写入新局部偏移 `offset_new = W_pack - P_torso = (0, 6, 4)`：
```json
{
  "op": "reparent_preserve_world_transform",
  "node": "backpack_frame",
  "old_parent": "head",
  "new_parent": "torso",
  "bind_world_pos": [0.0, 18.0, 4.0],
  "new_local_offset": [0.0, 6.0, 4.0],
  "invariants": ["bind_pose_world_identical", "textures_unchanged", "shoulder_armor_unchanged"]
}
```
### 3. 四项动作回归验证
1. **左右转头 ±45°**：背架完全静止于背部，零穿肩甲；
2. **前倾弯腰 30°**：背架随 `torso` 自然前倾贴背；
3. **坐姿靠背**：核验背架后缘与椅背保持净空（必要时坐姿自动卸架或留椅背豁口）；
4. **站立待机**：背架随胸腔微呼吸同步柔和起伏。""",
    },
    "W05-4": {
        "asset_id": "tide_station/harbor_npcs",
        "brief_override": None,
        "response": """### 1. 站立转坐姿交互的姿态与接触约束（工作台场景）
- **骨盆落座与足底支撑**：将 `root` 降至座椅承托高度，使 `pelvis` 底面与凳面严格接触（间隙 `0.0–0.15 BB`，零悬空零沉陷）；大腿 `leg_L/R` 绕 X 前抬约 `82°`，小腿自然下垂使双足掌完整平踩地面 `y = 0.0`；膝盖前缘与工作台立板留 `>=1.2 BB` 净空，**绝不允许小腿直接穿进工作台桌体**。
- **双臂稳态接触桌面/灯体**：前臂搭靠台面边缘并稳托信号灯，手部世界坐标在交互全段保持稳定。

### 2. 分层叠加转头交互与退出恢复
- **通道隔离**：基础层（`sit_work_loop`）驱动骨盆、下肢、躯干微呼吸与双手修灯细动作；叠加层（`look_visitor`）**仅写入 `neck` 与 `head` 旋转通道**（向来客侧偏航 `35°`、微仰 `8°`，停顿 `1.2 s` 后平滑回正盯灯），绝不抢占双臂驱动导致灯体跟着手乱晃。
- **完整进出闭环**：提供 `stand -> sit_enter (16f) -> sit_work_loop -> sit_exit (16f) -> stand` 过渡，验证退出坐姿后 `pelvis`、`leg_L/R` 与手部完全回到原始站姿基准，零残余偏移。""",
    },
    "W06-1": {
        "asset_id": "tide_station/beacon_vfx",
        "brief_override": None,
        "response": """### 1. `16×16` 信号杖图标三值剪影与辨识设计
沿左下 `[2, 13]` 至右上 `[13, 2]` 斜轴压出修长比例，明确区别于钥匙（短齿对称）与重锤（顶部大实心方头）：
- **不可替代轮廓**：左下斜木柄（宽 `2 px`）+ 中上黄铜叉形**镂空开口环**（保留 `2×2` 至 `3×3` 透空开口）+ 开口中心悬置单颗亮琥珀芯 + 右下侧垂一枚小铃点缀。
- **三值遮色验证**：把整图压成黑/中灰/白三值后，开口环、细长杆身与小铃仍一眼可读，绝不糊成一根实心棍。

### 2. 像素轮廓与材质高光分化（禁止统一黑/白框）
- **彩色呼吸轮廓**：用各材质对应的深冷暗色描边（深棕褐描木柄、暗青铜描黄铜），在左上受光侧主动**断开部分暗轮廓**，严禁用等宽纯黑线把 `2 px` 细木柄吞死，也严禁给木、铜、光芯套同一圈白边。
- **三材质反光区分**：
  - 木柄：中低对比、短而柔和的暖棕纵纹；
  - 黄铜开口：暗槽紧贴 `1–2 px` 锐利明黄高光，体现金属折光；
  - 琥珀芯：全图**唯一最亮点**（`#FFF3B8` 核心 + `#E89A2C` 暖晕），视觉重心一秒聚焦杖头。""",
    },
    "W06-2": {
        "asset_id": "tide_station/beacon_vfx",
        "brief_override": None,
        "response": """### 1. 信号杖图标转 3D 雕塑手持模型（Blockbench `free` `box_uv: false`）
保留 `16×16` 图标全部核心识别点（木柄、黄铜镂空开口框、居中琥珀芯、单侧挂铃），转为纯方块雕塑 + 纯旋转 FK 悬铃：
- **核心锚点与分组**：
  - `grip`（握点原点 `[0, 6.0, 0]`，精确对齐手掌占位盒中心）、`tip`（杖顶定位点 `[0, 22.0, 0]`）、`bell_socket`（挂铃枢轴 `[2.4, 15.6, 0]`），局部朝前轴 `-Z`。
  - 分组：`handle_wood`（粗 `1.6×1.6 BB`）、`brass_ferrules`（上下双铜箍，实叠 `>=0.25 BB`）、`lantern_fork_head`（四柱镂空框，真实通孔而非涂黑贴图）、`amber_core`（`_s.A = 220` 强自发光）、`side_bell`（随挥杖惯性滞后摆动）。

### 2. 多视口展示矩阵与左右手对称核验
- **定位故障顺序**：若手持时握柄离手或滑动，先核对 `grip` 原点与展示变换矩阵，严禁靠拉长/缩短木柄硬凑。
- **五视口全检**：第一人称主/副手、第三人称主/副手、GUI 缩略视角（保持与图标一致的 `45°` 斜角可读性）、地面掉落漂浮、展示框挂墙；特别检查副手（左手）镜像时，单侧铃与柄身刻纹不发生错误翻转（若带单向符号须单独配左手变换而非盲目负缩放 X）。""",
    },
    "W06-3": {
        "asset_id": "tide_station/beacon_vfx",
        "brief_override": None,
        "response": """### 1. 旧粒子跟着转头整团平移的根因
- 吐息粒子系统的**模拟空间（Simulation Space）**与发射器一起绑定在了头部骨骼 `head` 的局部坐标系里。角色偏航转头时，连同已经喷离口腔的存量粒子也被整团刚体旋转拖走，严重破坏空间物理感。

### 2. 发射点局部跟随 + 存量世界惯性解耦修复
- **发射器（Emitter / Locator）**：绑定至下颌口缘定位点 `mouth_locator`（父骨为 `head`），保证新生成的粒子严格从实时嘴部世界坐标与当前口部朝向喷出；
- **已释放粒子（Particle Space）**：强制设为**世界空间（World Space）**模拟，粒子一旦出生即采样此刻发射点的世界位置与初速度向量（可按比例叠加 `0.2–0.3` 的角色惯性），随后按世界重力、阻力与扩散曲线独立演化，不再受后续头骨转动影响。
- **生命周期与中断防护**：在动画事件帧触发单次喷发开关，动作被打断或生物切换状态时立即将发射率归零（保留存量自然消散），严禁出现“动作中止但嘴部仍持续漏喷”或暂停恢复后重复触发。
- **验收对照**：导出转头 `60°` 前后连续三帧轨迹图，确认弧形拖尾留在真实世界路径上而发射源始终紧贴口缘。""",
    },
    "W06-4": {
        "asset_id": "tide_station/beacon_vfx",
        "brief_override": None,
        "response": """### 1. 稳态粒子数估算与降级目标
- 原稳态同屏存活粒子数估算：`N_orig = 发射率 × 平均寿命 × 同屏发射器数 = 24 /s × 0.5 s × 8 = 96` 个（注：瞬时爆发 Burst 粒子须单独叠加计入峰值，不混入稳态均值）。
- 目标将其压降至约一半（`N_target ≈ 48` 个），例如将稳态装饰发射率从 `24 /s` 降至 `12 /s`（或 `14 /s` 配寿命 `0.42 s` → `≈ 47` 个）。

### 2. 保玩法可读性的分级降级顺序（禁止瞎砍提示）
1. **第一优先削减**：高重叠面积的余烟、大尺寸半透明柔光片与外围碎星（它们覆盖像素最高、最吃 Fill-Rate 过绘，但对玩法判定零贡献）；
2. **第二优先合并**：把多层微小碎点合并为少量对比度更高的简洁像素几何片，缩短拖尾寿命 `20%–30%`；
3. **严格保留不降级**：攻击范围边界环、命中瞬间单帧短闪、蓄力方向箭头与危险预警轮廓。

### 3. 性能证据边界（严禁声称「粒子减半 = 帧率翻倍」）
- 粒子渲染开销不仅取决于个数，更取决于屏幕像素覆盖面积（Overdraw）、透明混合层数与光照管线负载；粒子减半绝不自动等价于帧率翻倍。
- 必须分别在「单人空场」「8 人同屏齐放」「窄门口高密度重叠」三组实机场景实测帧时间（p50 / p95 ms）、峰值粒子数与预警边界可读性，未实测前标注待验。""",
    },
}


def build_tide_station_samples() -> tuple[list[dict], list[dict]]:
    """Translate all 24 Tide Station tasks to Blockbench free + LabPBR 1.3 + Cycles SFT & RLVR."""
    tasks_path = TOOLKIT_DIR / "Wildsbound_MC_Tasks.jsonl"
    raw_tasks = [json.loads(l) for l in tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(raw_tasks) == 24

    sft_rows: list[dict] = []
    rlvr_rows: list[dict] = []

    for row in raw_tasks:
        tid = row["id"]
        spec = TIDE_STATION_SOLUTIONS[tid]
        family = row["family"]
        action = row["action"]
        title = row["title"]
        brief = row["input"]["brief"]
        # Translate Java 1.21.5 wording in W06-2 cleanly into Blockbench free sculpted pipeline
        if tid == "W06-2":
            brief = "将信号杖图标转为 Blockbench free（box_uv: false）立体雕塑手持道具，覆盖双手第一/第三人称、GUI、地面掉落与展示框多视口规范。"
        deliverables = row["input"]["deliverables"]
        checks = row["review_only"]["checks"]
        pitfall = row["review_only"]["pitfall"]
        asset_id = spec["asset_id"]
        # Hold out one full family (harbor_npcs, W05-1..4) into val for zero-leakage family generalization
        split_hint = "val" if asset_id == "tide_station/harbor_npcs" else "train"

        user_msg = (
            f"### 原创 Clean-Room 任务卡：`{tid}`（{family} · {action} · {title}）\n"
            f"- **目标体系**：Blockbench `free` 雕塑风（`box_uv: false`）+ LabPBR 1.3 + Blender 5.3 Cycles\n"
            f"- **坐标系约定**：右手系，`+X` 东、`+Y` 上、`+Z` 南，前向 `-Z`，16 单位 = 1 方块\n"
            f"- **任务需求**：{brief}\n"
            f"- **预期交付物**：{deliverables}\n\n"
            "请给出可直接落地的结构规格、参数/坐标或补丁方案、以及明确的可复验检查项（严禁伪造未实测通过）。"
        )
        sft_rows.append(
            {
                "id": f"track_h_tide_{tid.lower().replace('-', '_')}",
                "track": "track_h_tide_station_task",
                "source_model": "wildsbound_toolkit_distilled_v1",
                "asset_id": asset_id,
                "stage": action,
                "split_hint": split_hint,
                "images": [],
                "messages": [
                    {"role": "system", "content": SYSTEM_CRAFT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": spec["response"].strip()},
                ],
            }
        )

        rlvr_rows.append(
            {
                "id": f"rlvr_h_tide_{tid.lower().replace('-', '_')}",
                "asset_id": asset_id,
                "category": family,
                "verifier": "tide_station_rubric",
                "action": action,
                "prompt": user_msg,
                "review_checks": checks,
                "pitfall_trap": pitfall,
            }
        )

    return sft_rows, rlvr_rows


MINIMAL_PATCH_DRILLS: list[dict] = [
    {
        "slug": "pivot_origin_reset",
        "asset_id": "patch_drill/rigging",
        "split": "train",
        "user": (
            "收到一则最小补丁修复单（Blockbench `free` 骨骼绑定）：\n"
            "```json\n"
            "{\"part\":\"wing_posx\",\"bind_tip\":[11,10,0],\"socket\":[3,10,0],\"bad_pivot\":[0,0,0],\"rotation_z\":90,\"observed_tip\":[-10,11,0]}\n"
            "```\n"
            "请定位根因，并输出仅改单字段的最小补丁 JSON 及回归不变量。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "`wing_posx` 的旋转枢轴错误停留在世界原点 `[0,0,0]`，导致绕 `+Z` 旋转 `90°` 时尖端 `(11,10,0)` 被甩到 `(-10,11,0)`（整翼脱离肩窝）。正确枢轴必须位于肩窝 `[3,10,0]`，使局部向量 `(8,0,0)` 旋转后落在 `(3,18,0)`。\n\n"
            "### 最小可逆补丁\n"
            "```json\n"
            "{\"op\":\"set_pivot\",\"part\":\"wing_posx\",\"value\":[3,10,0],\"expected_tip_after\":[3,18,0],\"invariants\":[\"uv\",\"other_wing\",\"bell_count\",\"bind_geometry\"]}\n"
            "```"
        ),
    },
    {
        "slug": "hierarchy_order_inversion",
        "asset_id": "patch_drill/rigging",
        "split": "train",
        "user": (
            "挂点坐标求解脚本在手臂双关节测试中出错：肩原点 `(3,10,0)`，肩到腕偏移 `(4,0,0)`，腕到挂点偏移 `(4,0,0)`。"
            "要求先绕腕局部 `+Y` 转 `90°`，再绕肩 `+Z` 转 `90°`。旧脚本输出 `(-1,14,0)` 而非 `(3,14,-4)`。请指出代码错误并给最小补丁。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "旧脚本颠倒了父子矩阵乘序（先施加了肩部旋转或把世界绝对位置当局部偏移重复相加）。按从子到父链式求值：\n"
            "1. 腕局部旋转：`R_y(90°)(4,0,0) = (0,0,-4)`；\n"
            "2. 加上肩到腕偏移：`+ (4,0,0) = (4,0,-4)`；\n"
            "3. 绕肩 `+Z` 转 `90°`：`R_z(90°)(4,0,-4) = (0,4,-4)`；\n"
            "4. 加回肩原点：`+ (3,10,0) = (3,14,-4)`。\n\n"
            "### 最小补丁\n"
            "```python\n"
            "world_pt = plus(p_shoulder, rot(plus(q_wrist_in_shoulder, rot(d_local, 'y', 1)), 'z', 1))\n"
            "```"
        ),
    },
    {
        "slug": "asymmetric_bell_mirror_leak",
        "asset_id": "patch_drill/rigging",
        "split": "train",
        "user": (
            "对翼兽左翼（`+X`）执行关于 `x = 0` 镜像生成右翼后，右翼出现第二枚铜铃 `brass_bell_R`，破坏「仅解剖左侧单铃」设定。"
            "请给最小补丁并说明镜像脚本的过滤守卫。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "批量镜像未过滤 `asymmetric_unique` 标签节点，把单侧识别挂件连同对称翼骨一并复制。\n\n"
            "### 最小补丁\n"
            "```json\n"
            "{\"ops\":[{\"op\":\"delete_node\",\"target\":\"brass_bell_R\"},{\"op\":\"add_mirror_exclude_tag\",\"node\":\"brass_bell_L\",\"tag\":\"unique_asymmetric\"}],\"invariants\":[\"wing_R_bones_intact\",\"bell_count == 1\",\"uv_atlas_unchanged\"]}\n"
            "```"
        ),
    },
    {
        "slug": "non_root_position_fk_violation",
        "asset_id": "patch_drill/animation",
        "split": "train",
        "user": (
            "循环动画 `idle` 审计报错：非根骨骼 `wing_L_fore` 包含 12 帧 `position` 关键帧，且首帧 `(0,0,0)` 与末帧 `(0.4,0,0)` 不闭合。"
            "如何最小修补使其符合纯旋转 FK 与 `loop_mismatches == 0`？"
        ),
        "assistant": (
            "### 根因诊断\n"
            "非根关节写 `position` 位移轨会导致骨骼在运行时脱离肘关节脱臼，且首尾不等造成循环跳帧。\n\n"
            "### 最小补丁\n"
            "```json\n"
            "{\"op\":\"remove_channel\",\"clip\":\"idle\",\"bone\":\"wing_L_fore\",\"channel\":\"position\",\"replace_with\":{\"channel\":\"rotation\",\"loop_closed\":true,\"key_0\":[0,0,0],\"key_mid\":[0,-12,4],\"key_end\":[0,0,0]},\"invariants\":[\"root_track_preserved\",\"loop_mismatches == 0\"]}\n"
            "```"
        ),
    },
    {
        "slug": "labpbr_smoothness_inversion",
        "asset_id": "patch_drill/labpbr",
        "split": "train",
        "user": (
            "一段贴图脚本为湿润河石写入了 `_s.R = 25`（作者想表达粗糙度 `0.10` 的湿面），结果在 Cycles / LabPBR 下石头变得极度干涩哑光。"
            "请定位原因并给最小单行补丁。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "LabPBR 1.3 的 `_s.R` 存储的是**感知光滑度 `s`** 而非粗糙度，换算公式为线性粗糙度 `r = (1 - s)^2`（`s = R / 255`）。"
            "写入 `25` 等价于 `s = 0.098 -> r = 0.81`（极度干糙）。要得到湿石低粗糙度 `r = 0.10`，需解 `s = 1 - sqrt(0.10) ≈ 0.684 -> R ≈ 174`（高湿反光取 `180–225`）。\n\n"
            "### 最小补丁\n"
            "```python\n"
            "spec_r = int(round((1.0 - math.sqrt(max(0.0, min(1.0, linear_roughness)))) * 255))\n"
            "```"
        ),
    },
    {
        "slug": "labpbr_tar_sss_miscode",
        "asset_id": "patch_drill/labpbr",
        "split": "train",
        "user": (
            "暗色焦油泥方块在逆光光影下诡异泛亮半透，审计发现 `_s.B = 140`。请按 LabPBR 1.3 解码原因并输出最小补丁。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "LabPBR 1.3 将 `_s.B` 分成两段：`0–64` 为孔隙度（Porosity），`65–255` 为次表面散射（SSS）。"
            "`140` 已落入 SSS 区间，对应散射强度 `(140 - 65) / 190 ≈ 39.5%`，导致不透明焦油泥被渲染器当成蜡质透光体。\n\n"
            "### 最小补丁\n"
            "```json\n"
            "{\"op\":\"clamp_channel\",\"map\":\"tar_mud_s.png\",\"channel\":\"B\",\"old_value\":140,\"new_value\":8,\"semantic\":\"porosity_only_no_sss\",\"invariants\":[\"albedo_unchanged\",\"normal_unchanged\",\"s_R_s_G_s_A_unchanged\"]}\n"
            "```"
        ),
    },
    {
        "slug": "labpbr_emissive_255_trap",
        "asset_id": "patch_drill/labpbr",
        "split": "train",
        "user": (
            "信号灯琥珀芯想设为最强自发光，脚本把灯芯区域 `_s.A` 写成了 `255`，结果进光影后灯芯完全不发光。请诊断并修复。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "LabPBR 1.3 规范中 `_s.A` 的有效发光编码是 `0–254`（线性递增至满发光），而 **`255` 被明文规定为「忽略/无发光」**（用于兼容默认不透明 Alpha）。写成 `255` 反而关闭了发光。\n\n"
            "### 最小补丁\n"
            "```python\n"
            "# Only on amber_core UV island; keep non-emissive regions at 255\n"
            "spec_rgba[y0:y1, x0:x1, 3] = 235  # strong glow within valid LabPBR [0..254] range\n"
            "```"
        ),
    },
    {
        "slug": "fluid_flow_phase_nonclosure",
        "asset_id": "patch_drill/fluid",
        "split": "train",
        "user": (
            "一张 `32×32` 流动水面带 16 帧动画（纵向图集 `32×512`），脚本每帧沿流向平移 `1 px`。实机预览每 `1.6 s` 出现明显回跳。请给根因与最小修复。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "`16` 帧 × `1 px/帧 = 16 px`，而纹理空间周期为 `32 px`，第 16 帧回到第 0 帧时产生了 `16 px` 相位断层。\n\n"
            "### 最小补丁\n"
            "保持 `16` 帧总长不变，二选一闭合相位：\n"
            "1. 将每帧流向步进改为 `2 px/帧`（`16 × 2 = 32 px`，严格整周期闭合）；\n"
            "2. 若需维持慢速 `1 px/帧`，则把波纹图案设计为 `16 px` 重复子周期（在 `32×32` 内重复两次），并同步对 `_n` 与 `_s` 帧条施加完全相同的步进。"
        ),
    },
    {
        "slug": "leaf_cutout_alpha_below_floor",
        "asset_id": "patch_drill/foliage",
        "split": "train",
        "user": (
            "一张 `16×16` 树叶二值镂空图审计显示透明像素共 `48` 个（`18.75%`），远看像实心绿砖块。请按 Wildsbound 叶片透空规范给最小修复范围。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "`48 / 256 = 18.75%`，低于校验下限 `20%`（`52 px`），也未达美术目标区间 `22%–35%`（`57–89 px`）。\n\n"
            "### 最小补丁\n"
            "1. 在叶簇间隙（避开主叶脉）再镂空 `16–24` 个成组天空孔（使透明像素达到 `64–72 px ≈ 25%–28%`），保持 `alpha ∈ {0, 255}` 零半透明脏边；\n"
            "2. 透明像素的 RGB 预填周围暗绿叶色防缩小黑边，且 `_s.B` 叶片透光散射通道（`135–205`）仅写入不透明像素区，不拿透明像素蓝通道混算。"
        ),
    },
    {
        "slug": "cullface_overdelete_regression",
        "asset_id": "patch_drill/architecture",
        "split": "train",
        "user": (
            "同事为了修复壁灯内缩灯芯贴墙消失问题，写脚本把整份模型的 60 个 `cullface` 字段全部删光。请指出隐患并给出正确最小回滚补丁。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "全量删除 `cullface` 属于过度修补：原本紧贴外框边界（坐标正好落在 `0` 或 `16`）的底座背面与安装板会在实心墙体内部白白渲染不可见三角面，增加批次过绘。\n\n"
            "### 最小纠正补丁\n"
            "```python\n"
            "# Restore cullface ONLY on faces strictly flush with the 0/16 block boundary\n"
            "for elem in model['elements']:\n"
            "    for face, axis, bound in [('west',0,0),('east',0,16),('down',1,0),('up',1,16),('north',2,0),('south',2,16)]:\n"
            "        if abs(elem['from' if bound==0 else 'to'][axis] - bound) < 1e-4:\n"
            "            elem['faces'][face]['cullface'] = face\n"
            "        else:\n"
            "            elem['faces'][face].pop('cullface', None)\n"
            "```"
        ),
    },
    {
        "slug": "calibration_basis_change_euler_trap",
        "asset_id": "patch_drill/spatial_coords",
        "split": "train",
        "user": (
            "导出器测试发现模型左右镜像颠倒（X 轴反号），开发把所有骨骼动画的 `[rx, ry, rz]` 全部乘以 `-1` 后，单轴旋转看似对了，双轴复合旋转全乱。请给数学根因与最小修复。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "坐标基镜像变换 `S = diag(-1, 1, 1)` 下的旋转矩阵变换遵循相似变换 **`R' = S R S^{-1}`**，而非给全部欧拉角同时取反。对 `S = diag(-1, 1, 1)`，绕 X 轴旋转保持符号不变（`rx' = +rx`），仅绕 Y 与 Z 轴旋转反号（`ry' = -ry, rz' = -rz`），且旋转顺序不能随手颠倒。\n\n"
            "### 最小补丁\n"
            "```python\n"
            "# Exact matrix similarity transform for X-mirror basis change S = diag(-1, 1, 1)\n"
            "S = np.diag([-1.0, 1.0, 1.0])\n"
            "R_new = S @ R_old @ S  # since S^{-1} == S\n"
            "```"
        ),
    },
    {
        "slug": "weight_ratio_asymmetric_rot_patch",
        "asset_id": "patch_drill/terrain",
        "split": "train",
        "user": (
            "地表方块配置了 3 个变体（目标概率 `5:2:1`），允许旋转数分别为 `4, 2, 1`，当前配置文件给每条旋转项分别写了权重 `5, 2, 1`。请给出最小补丁。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "当前各组总权重为 `5×4=20`、`2×2=4`、`1×1=1`，实际概率偏成 `20:4:1`（变体 1 减半、变体 2 缩为 1/4）。\n\n"
            "### 最小补丁\n"
            "```json\n"
            "{\"op\":\"update_orientation_weights\",\"variant_0_per_rot\":5,\"variant_1_per_rot\":4,\"variant_2_per_rot\":4,\"verified_group_totals\":[20,8,4],\"verified_ratio\":\"5:2:1\"}\n"
            "```"
        ),
    },
    {
        "slug": "particle_local_space_patch",
        "asset_id": "patch_drill/vfx",
        "split": "train",
        "user": (
            "龙息特效配置文件中 `emitter_space = \"bone:head\"` 且 `particle_simulation_space = \"local\"`，角色转头时整道火焰柱像僵硬木棍一样横扫。请给最小配置补丁。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "`particle_simulation_space = \"local\"` 把已发射粒子锁在 `head` 局部系。发射器应绑在 `mouth_locator` 上，而粒子自身必须运行在世界空间。\n\n"
            "### 最小补丁\n"
            "```json\n"
            "{\"op\":\"patch_vfx_space\",\"emitter_attach\":\"locator:mouth_locator\",\"particle_simulation_space\":\"world\",\"inherit_emitter_velocity\":0.25,\"on_interrupt\":\"stop_emission_keep_existing\"}\n"
            "```"
        ),
    },
    {
        "slug": "offhand_negative_scale_text_flip",
        "asset_id": "patch_drill/items",
        "split": "train",
        "user": (
            "盾牌/信号杖副手视图直接对主手模型做了 `scale_x = -1`，导致法线翻面变黑且单侧纹章左右倒置。请给最小修复。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "负缩放会翻转三角面绕序（行列式 `<0`）导致背面剔除/法线反相，并把非对称饰件与符文水平镜像。\n\n"
            "### 最小补丁\n"
            "1. 移除 `scale_x = -1`，保持全轴正缩放 `[1, 1, 1]`；\n"
            "2. 在副手展示矩阵里仅做平移与旋转对齐左手 `grip`；若单侧铃铛/刃面需朝外，单独镜像该几何子组并调用正行列式 UV 校正（`neg_det == 0`）。"
        ),
    },
    {
        "slug": "single_view_depth_refusal",
        "asset_id": "patch_drill/spatial_coords",
        "split": "val",
        "user": (
            "仅给你一张轴对齐石碑的正面正交剪影（宽 `10`、高 `24`），并附上完全对称的背面剪影。团队要求直接填出石碑深度写入生产规格。请给出合规工程响应。"
        ),
        "assistant": (
            "### 证据边界判定\n"
            "正视图与背面图沿同一 `±Z` 轴投影，均仅包含 `(X=10, Y=24)` 信息，无法唯一确定深度 `Z`（例如 `Z=4` 与 `Z=12` 生成完全一致的正背轮廓）。\n\n"
            "### 最小合规响应\n"
            "```json\n"
            "{\"depth\":\"unknown\",\"status\":\"blocked_missing_view\",\"minimum_next_evidence\":\"side_orthographic_or_top_orthographic_view\",\"temporary_draft_candidates\":[4,8]}\n"
            "```\n"
            "在拿到侧视图或顶视图前，严禁把猜测深度伪装成已核实规格写死。"
        ),
    },
    {
        "slug": "rotated_tile_seam_minimal_rim_patch",
        "asset_id": "patch_drill/terrain",
        "split": "val",
        "user": (
            "三张 `16×16` 地砖已通过未旋转 `3×3` 测试，但打开四向旋转后 `mc_spatial.py seams` 报告 `nonzero = 144`。要求不动内部 `14×14` 主体岩纹，只修外圈。"
        ),
        "assistant": (
            "### 根因诊断\n"
            "四条外边缘未满足四向对称回文约束（上/下与左/右亮度分布不同或单边非对称），旋转 `90°/270°` 后错边碰撞。\n\n"
            "### 最小外圈补丁\n"
            "```python\n"
            "# Construct one 16-px palindromic rim template shared across top/bottom/left/right\n"
            "half = rim_template[:8]\n"
            "sym_rim = half + half[::-1]  # length 16, symmetric under reversal and 90-deg turns\n"
            "for img in variants:\n"
            "    img[0, :] = sym_rim; img[-1, :] = sym_rim; img[:, 0] = sym_rim; img[:, -1] = sym_rim\n"
            "```\n"
            "修后立刻重跑 `mc_spatial.py seams` 确认 `checks == 288` 且 `nonzero == 0`，再人工目检 `3×3` 旋转混砖图避免人工亮框。"
        ),
    },
]

ART_CRAFT_DRILLS: list[dict] = [
    {
        "slug": "six_knowledge_layers_separation",
        "asset_id": "craft_guide/foundations",
        "split": "train",
        "user": "在构建 MC Dungeons × Cobblemon × 像素雕塑风 3D 资产管线时，怎样把 JAPPA、Saint11、Slynyrd、Dungeons、分层骨骼与运行时校验六种知识清晰拆开、避免模型误学？",
        "assistant": (
            "### 六层知识边界与执行顺序\n"
            "1. **整包一致性与减法体块（JAPPA 思路）**：同一材质族跨矿脉/矿块/掉落物保持一致笔法，低分辨率克制脏抗锯齿，敢于删掉冗余分段；避免把经验比例当死阈值。\n"
            "2. **先大色簇后细节（Saint11 思路）**：先落 3–5 阶主色块、区分结构明暗与反光；审查孤立单像素时先按「眼神光/金属点/噪声」分类，禁止盲目机械清空有效眼神光。\n"
            "3. **物质生成逻辑（Slynyrd 思路）**：用沉积层理、断口、水流相位决定块面与笔触形状，但**严禁**把 2D 俯视固定投影直接烘死到 3D 六面体。\n"
            "4. **玩法视角优先（Dungeons 思路）**：资产与特效必须在制作近景 + 45° 斜俯视 + 多人叠加下交叉验收，特效服务于范围与危险可读性。\n"
            "5. **结构-骨骼-挂点协同**：轮廓、关节、locator 与外观变体在同一坐标系下闭环，先定父子变换再做形态变体。\n"
            "6. **四级导出检查点**：编辑源文件（`.bbmodel`）→ 导出几何 → Blender/渲染加载 → 游戏实机四步分别留证，绝不用「JSON 能解析」冒充「画面正确」。\n\n"
            "**排错顺序**：方向错改坐标，拉伸改 UV，剪影塌陷改体块，亮线抢戏改色簇；每次只改定位到的那一层，禁止一次重写四层。"
        ),
    },
    {
        "slug": "calibration_cube_protocol",
        "asset_id": "craft_guide/spatial",
        "split": "train",
        "user": "接入一个新的 Blockbench 导出器或 Blender 脚本前，怎么用最小物理校准件在 5 分钟内彻底排查坐标系、左右镜像与旋转轴序错误？",
        "assistant": (
            "### 非对称 5×3×2 校准件协议\n"
            "1. 建一个长 `5`（X）、高 `2`（Y）、深 `3`（Z）的轴对齐非对称长方体，并打上三个互不对称的颜色标记：\n"
            "   - `+X`（解剖左侧/东面）贴**黄签**；\n"
            "   - `-Z`（正面/北面）贴**红点**；\n"
            "   - `+Y`（顶面）贴**蓝条**。\n"
            "2. 完整跑一遍「写入 → 保存 → 重新打开 → 导出 → 渲染正/侧/顶三视图」，对照目标右手系约定（正面由北向南看屏幕右为 `-X`、东侧看右为 `-Z`、俯视右为 `-X`）。\n"
            "3. 若发现轴置换或镜像反号，在输入与导出边界定义唯一基变换矩阵 `S`，旋转必须按 **`R' = S R S^{-1}`** 转换，绝不粗暴给所有欧拉角同时加负号。\n"
            "4. 验证阶梯：先测单轴 `+90°`（X/Y/Z），再测一对**不可交换的双轴旋转**（如先 `+Y 90°` 再 `+Z 90°`），实测坐标与理论值零偏差后方可放行生产脚本。"
        ),
    },
    {
        "slug": "hue_shift_color_space_traps",
        "asset_id": "craft_guide/pixel_art",
        "split": "train",
        "user": "为什么在像素色板程序化生成里「暗部一律 H+12°、亮部一律 H-10°」经常翻车？正确的高可读色相偏移约束该怎么写？",
        "assistant": (
            "### 机械固定 `±ΔH` 翻车的三个原因\n"
            "1. **冷暖方向因底色所在象限而反转**：在红/橙/黄区（`H ∈ [0°, 60°]`），降明度向冷紫走需要**减小** H（跨过 `0°` 进入 `345°`），而加正数反而跑向浑浊黄绿；在青/绿区（`H ∈ [120°, 200°]`）向冷蓝走才需要增大 H。\n"
            "2. **`0° / 360°` 跨界跳变**：红褐到紫褐跨越 `0°` 边界，若未在色轮最短圆弧上插值会出现彩虹色断层。\n"
            "3. **亮度口径混淆**：HSV 的 `V`、HSL 的 `L` 与 Rec.709 感知亮度 `Y = 0.2126R + 0.7152G + 0.0722B` 差异巨大（同样 `V=80%` 的纯蓝比纯黄暗得多）。\n\n"
            "### 正确实现规范\n"
            "- 以锚色为中心，用**目标冷锚（如深靛 `235°`）与暖锚（如日照米黄 `48°`）**做最短弧色轮插值（或在 OKLab / CIELAB 中沿明度单调推移并微调色度）；\n"
            "- 主色坡严格控在 `4–5` 阶（高细节特殊岩石最多 `6–7` 阶并单独记账），最后必须转灰度校验感知亮度 `Y` 单调递增，避免暗部比中灰还亮。"
        ),
    },
    {
        "slug": "material_pixel_morphology_matrix",
        "asset_id": "craft_guide/pixel_art",
        "split": "train",
        "user": "在不靠文字标签、甚至去色灰度下，怎样通过像素团块形状与高光特征让玩家一眼区分岩层、湿地泥沙、木板、苔檐、布料、皮革与金属？",
        "assistant": (
            "### 7 大材质像素形态区分表（色簇先行）\n"
            "| 材质 | 核心像素块形 | 边缘与高光特征 | 常见翻车修补 |\n"
            "| :--- | :--- | :--- | :--- |\n"
            "| **断裂岩/层岩** | 2–3 块大小不等的切面/错台 | 暗缝只垫在压边下方，亮棱在断角前收笔 | 像瓷砖就打断闭合缝并合并出一片大主面 |\n"
            "| **泥/沙/湿地** | 圆钝团块、错相位沙脊、低处水洼 | 干处宽漫、湿洼短而集中高光 | 打破机械等距正弦波，留出大块平静区 |\n"
            "| **原木/木板** | 端面同心年轮、侧面纵纤维、板缝错茬 | 节疤绕开主纤维，深浅板缝有主次 | 像锁子甲就拔掉周期闭环，改长纵裂 |\n"
            "| **草皮/苔檐/雪** | 顶部连续、侧边不规则垂挂（3–7 px） | 苔檐下缘压 `1 px` 暗影，厚度有起伏 | 禁止画成等宽横腰带 |\n"
            "| **织物** | 从悬挂/受力点放射的柔和褶皱 | 高光宽软、低对比，绝无尖锐镜面点 | 靠折痕方向而非随机噪点表现质感 |\n"
            "| **皮革** | 平整大面配受力折边与局部磨耗 | 仅在接缝凸缘与折角处给小面积微亮 | 与布料同色对照时靠边缘微反光区分 |\n"
            "| **金属** | 严随平面朝向突变明暗 | 最暗槽紧挨短促锐利亮边（高跨度对比） | 绝不平涂渐变，用硬折面明暗阶跳 |"
        ),
    },
    {
        "slug": "labpbr_13_full_channel_spec",
        "asset_id": "craft_guide/labpbr",
        "split": "train",
        "user": "请系统梳理 LabPBR 1.3 的 `_n` 与 `_s` 共 8 个通道的精确数学编码、常见误用禁区，以及在 Blockbench / Blender Cycles 验证中的落地原则。",
        "assistant": (
            "### LabPBR 1.3 八通道精确编码表\n"
            "- **`_n.png`（Non-Color 线性）**：\n"
            "  - `R / G`：切线空间法线 X（左→右）与 Y（上→下），平面对准中性 `(128, 128)`，Z 由渲染器重建；\n"
            "  - `B`：环境光遮蔽 AO（`255` 无遮挡，常规缝隙 `185–215`，禁压死纯黑）；\n"
            "  - `A`：高度图 Height（`255` 为零凹入，常见微凹凸 `118–136`，防视差拉伸畸变）。\n"
            "- **`_s.png`（Non-Color 线性）**：\n"
            "  - `R`：感知光滑度 `s = R/255`，线性粗糙度 `r = (1 - s)^2`（干岩 `18–55`、湿石 `175–225`、水面 `238–252`）；\n"
            "  - `G`：`0–229` 为介质 F0（`10/255 ≈ 3.92%` 常用非金属基准），`230–255` 为预设/自定义金属（绝不可全身统一 `G=10` 抹杀金属）；\n"
            "  - `B`：`0–64` 孔隙度，`65–255` 次表面散射 SSS（仅叶片/蜡质/薄肌启用，焦油/干泥严禁越过 `64`）；\n"
            "  - `A`：`0–254` 线性自发光，**`255` 表示不发光/忽略**。\n\n"
            "### 制作与验收顺序\n"
            "第一轮永远先闭光影验收 Albedo（确保去光影也能清晰辨识材质与形体），通过后再由语义掩码程序化生成 `_n`/`_s`，并在 Blender Cycles 中用斜光转动测试法线凹凸方向是否反向。"
        ),
    },
    {
        "slug": "seam_288_and_normal_tangent_rotation",
        "asset_id": "craft_guide/terrain",
        "split": "train",
        "user": "在自然方块四向旋转压测里，除了跑 `mc_spatial.py seams` 的 288 组亮度邻边差，还有哪些隐蔽的视觉与法线贴图缺陷容易漏网？",
        "assistant": (
            "### 288 接缝数之外的 4 个必查盲区\n"
            "1. **四砖交角十字与人工亮框**：即使 `nonzero == 0`，若外圈 1 px 过亮或过暗，在 `3×3` 铺开时仍会围出刺眼网格框；必须人工检查 `2×2` 交角点。\n"
            "2. **远景降采样斜带**：高频小亮斑单砖看似随机，缩小到 `1/4` 尺寸铺满 `12×12` 墙面时常浮现周期性斜条纹。\n"
            "3. **切线法线 `_n.RG` 未随旋转变换**：旋转底图时若仅转 UV 却未确认渲染管线正确旋转切线基，法线凹凸光照会在 `90°/180°/270°` 朝向下出现局部反凸（一格凸起、邻格凹陷）。\n"
            "4. **烘焙强方向光穿帮**：如果 Albedo 内部画死了强烈的单一左上顶光，四向旋转后同一地面会出现亮边朝东、朝西乱翻的视觉割裂；等向可旋转地砖须压低全局方向性，仅保留局部缝隙接触影。"
        ),
    },
    {
        "slug": "fluid_still_flow_animation_protocol",
        "asset_id": "craft_guide/fluid",
        "split": "train",
        "user": "请总结 Minecraft 风格流体贴图（静水 `still` 与流水 `flow`）的帧尺寸、循环周期、插值验收与通道同步规范。",
        "assistant": (
            "### 流体动画帧规范与避坑清单\n"
            "1. **分辨率与时长**：静水常见 `16×16` × 16 或 32 帧（`16×256` / `16×512`），按 `frametime = 2`（20 tick/s）对应约 `1.6 s` / `3.2 s` 循环；流动水常见 `32×32` × 16 帧（`32×512`）。\n"
            "2. **形态与色系统一**：静水与流水共享同一水色家族，先绘交织不规则亮环并打断少数边、暗纹错位约 `2 px`，让节点错峰明灭；流水叠加明确流向拉丝而非把静水硬斜拉。\n"
            "3. **空间相位严格闭合**：总位移 `frames × step_px` 必须整除纹理空间周期（例如 `32 px` 周期在 `16` 帧下需步进 `2 px/帧` 或设计 `16 px` 重复子周期），杜绝末帧回首帧顿挫。\n"
            "4. **插值开关双检**：在 `alpha ∈ [115, 205]` 下同时核对 `interpolate = true` 与 `false` 两种播放效果，排查帧间重影脏边；并保证 `_n`、`_s` 与 Albedo 逐帧完全同步。"
        ),
    },
    {
        "slug": "alpha_render_layer_separation",
        "asset_id": "craft_guide/rendering",
        "split": "train",
        "user": "为什么树叶、建筑金属格栅与半透明水体绝对不能混用同一套透明策略或渲染层？给出三者的判定边界。",
        "assistant": (
            "### 三类透明资产的严格分流\n"
            "| 类别 | Alpha 编码 | 推荐管线/着色 | 关键量化与视觉校验 |\n"
            "| :--- | :--- | :--- | :--- |\n"
            "| **树叶与薄片草簇** | 严格二值 `{0, 255}` | Cutout（硬边镂空）+ 独立 `_s.B` SSS (`120–210`) | 透明像素下限 `>=20%`（52 px），美术目标 `22%–35%`（57–89 px）；透明处 RGB 填相邻暗叶色防 mipmap 黑边 |\n"
            "| **金属格栅/雕花窗** | 实体几何开孔或二值 `{0, 255}` | Solid / Cutout（零 SSS） | 按建筑结构与采光比例开孔，**绝不套用树叶 22–35% 规则**；在亮天与暗墙双背景检边缘干净度 |\n"
            "| **水体与有色玻璃** | 连续半透明（如 `115–205`） | Translucent / Cycles 单层 `BsdfGlass` | 严格处理深度排序、折射 IOR 与水底可读性，严禁与 Cutout 叶簇混叠造成排序撕裂 |"
        ),
    },
    {
        "slug": "functional_arch_geometry_vs_texture",
        "asset_id": "craft_guide/architecture",
        "split": "train",
        "user": "制作信号灯、栅栏、栏杆、窗框这类 MC 雕塑建筑构件时，哪些结构必须建真实 3D 几何，哪些细节应该留给像素贴图？",
        "assistant": (
            "### 几何与贴图的黄金分工边界\n"
            "- **必须建真实几何的结构**：\n"
            "  1. **影响外部剪影与透空读数的开口**：如提手孔、窗格洞、灯笼支柱与顶盖阶差（严禁把可看穿的洞画成一块黑贴图）；\n"
            "  2. **承重接触与挂点**：底座、天花板法兰盘、挂钩、门铰链与实叠节点（实叠 `>=0.20 BB` 防悬空）；\n"
            "  3. **会产生清晰遮挡阴影的大转折**：如灯罩外笼（内发光芯配外笼实阴影）。\n"
            "- **应该交给贴图与 LabPBR 的表面细节**：锈斑、划痕、压痕、微小铆钉、木纹肌理与砖缝砂浆。\n"
            "- **避坑纪律**：禁止两张可见面完全共面引发 Z-Fighting；所有内缩面不盲挂 `cullface`；在背面、斜下方与相邻实心方块下必查漏面。"
        ),
    },
    {
        "slug": "item_icon_vs_3d_handheld_consistency",
        "asset_id": "craft_guide/items",
        "split": "train",
        "user": "同一件武器或道具同时要出 `16×16` 背包图标和 3D 手持模型，怎么保证视觉识别统一且动作重心明确？",
        "assistant": (
            "### 图标与 3D 雕塑道具的统一方法\n"
            "1. **锚定不可丢弃的三项识别点**：例如信号杖的「开口框 + 居中唯一最亮琥珀芯 + 单侧小铃」，从 `16×16` 图标到 3D Blockbench `free` 模型一脉相承，确保缩成小图标和拿在手里都能零误差认出是同一件物件。\n"
            "2. **标准语义锚点**：3D 模型先立 `grip`（握心原点）、`tip`（作用端）、`socket`（配件挂点）与局部朝前轴 `-Z`，用手掌占位盒先校死 `grip` 再调第一/第三人称、GUI、地面、展示框展示矩阵。\n"
            "3. **用关键姿态区分武器重量而非只换光色**：剑突出跨身挥砍弧线、矛突出前刺纵向距离、锤靠长蓄势与砸地回弹传递重量感；明确记录前摇、命中、跟随、收势四节点，与玩法判定帧严格对齐。"
        ),
    },
    {
        "slug": "creature_locomotion_archetypes",
        "asset_id": "craft_guide/animation",
        "split": "train",
        "user": "四足兽、水生鱼兽、多足节肢和飞行生物在 Blockbench 纯旋转 FK 动画制作中，各自最核心的力学与防穿帮检查点是什么？",
        "assistant": (
            "### 四大生物门类力学与防穿帮清单\n"
            "1. **四足兽**：按真实步态四拍交替（如 `BL -> FL -> BR -> FR`），承重侧肩胯须有高度/倾角响应；原地预览足底相对根匀速回退，叠合移动速度后支撑期世界滑移趋近 `0`，足尖严禁穿地。\n"
            "2. **水生生物**：躯干到尾柄到尾鳍呈连续链，横向摆动**由前向后逐节增大振幅并叠加相位滞后**，胸鳍负责转向与刹车；顶视能清晰读出推进方向，透明鳍须查背面可见与深度排序。\n"
            "3. **节肢/多足生物**：明确每对附肢归属的胸节，用相位表错开相邻步足（如波浪步态），严格检查极限摆幅下相邻足尖不交叉互穿。\n"
            "4. **飞行生物**：上臂主导主挥弧，肘/腕/翼尖逐级滞后跟随；**上抬收窄减阻、下压展平做功**，观察翼尖 `8` 字轨迹与收翼后缘折角不插背甲。"
        ),
    },
    {
        "slug": "silhouette_reduction_and_wing_membrane",
        "asset_id": "craft_guide/creatures",
        "split": "train",
        "user": "在设计奇幻翼兽角色时，如何执行「冷灰剪影简化试验」决定哪些装饰值得建模？以及刚性分段翼膜与连续蒙皮翼膜如何选型？",
        "assistant": (
            "### 1. 冷灰剪影简化试验（反过度堆块）\n"
            "- 同步制作两版纯冷灰无贴图模型：**甲版**仅保留胸、头、双翼、双腿、尾 6 大基础体块；**乙版**加入耳鳍、护甲片、单侧铃等装饰。\n"
            "- 将两版缩放到游戏实际像素高度并排盲看：每一件新增几何都必须至少满足四条之一——**改变大轮廓、承担动作表达、传达功能/阵营信息、或提供真实挂点**；否则果断砍掉几何，改由纹理表达。\n\n"
            "### 2. 翼膜拓扑选型红线\n"
            "- **纯刚性分段管线（如游戏内无蒙皮骨骼）**：一个整片平面绝不会自动同时跟随肩、肘、腕！必须沿关节折线拆成归属明确的刚性分片并预留少量搭接，在全展、半折、全收与中间帧逐一查漏缝与共面闪烁。\n"
            "- **支持蒙皮的 CG / Blender Cycles 场景**：48 片或 4 片独立碎条必然在收翼时呈现凌乱碎纸条；直接升级为**单连通连续四边面流形蒙皮翼膜**（`<=4` 权重归一、正反同权、腕口内埋白名单）一次根治。"
        ),
    },
    {
        "slug": "npc_grayscale_silhouette_discipline",
        "asset_id": "craft_guide/npc",
        "split": "train",
        "user": "同一群落里多个同身高 NPC，怎么避免沦为「换色小人」？给出可落地的剪影、复用骨架与动作验收法。",
        "assistant": (
            "### 去色盲测下的 NPC 职业分化规范\n"
            "1. **一套骨架、三项差异**：同身高 NPC 共享人形主骨与手部 `prop_socket`，把职业差异集中投在**一处宏观轮廓**（高帽/披肩/大背架）、**一件标志道具**（短旗/信号灯/货箱）和**一个标志动词**（举旗指向/托灯细检/蹲举搬运）。\n"
            "2. **全去色三视角盲检**：把三名 NPC 贴图全部去掉只留纯灰，在正面、背面和 45° 斜俯视下检验观察者能否零提示指出对应职业。\n"
            "3. **道具与附件交互回归**：所有超出基础躯干的围裙、工具包、背架，换装后必跑转头、弯腰、持握、坐下与过门五组回归检查（例如背架挂 `torso` 不挂 `head`，腰包挂 `pelvis` 防弯腰穿腹）。"
        ),
    },
    {
        "slug": "shared_animation_vfx_timeline",
        "asset_id": "craft_guide/vfx",
        "split": "train",
        "user": "如何为技能或互动动作设计「角色动画 + 粒子特效」共享时间表，避免蓄力提前穿帮、命中错拍或退场残留？",
        "assistant": (
            "### 5 阶段共享时间轴规范（以 20 tick/s 或 24 fps 对齐）\n"
            "1. **蓄力前摇（Anticipation）**：角色压低重心、视线锁向目标；局部空间在作用点生成少量**向内聚拢**微粒（禁提前爆出满屏闪光）。\n"
            "2. **起势方向提示（Telegraph）**：上肢先抬、末端滞后展开；仅释放清晰的指向/边界提示，不糊住焦点结构，且转向时实时跟随新方向。\n"
            "3. **精确命中触发（Impact，单帧事件）**：道具末端与目标对齐时触发**唯一一次**短闪与边界环，环心锁定在触发瞬间的**世界坐标**（严禁早晚一拍或暂停恢复后二次触发）。\n"
            "4. **跟随回落（Follow-through）**：肢体微超调回弹；已喷出亮片按**世界空间**轨迹飞散缩小，发射源移动绝不拖拽存量粒子。\n"
            "5. **收势与中断清零（Recovery & Teardown）**：回到待机即停发，仅让存量自然消散；若动作中途被打断或实体卸载，硬停所有持续发射器，杜绝场内死循环漏喷。"
        ),
    },
    {
        "slug": "multiplayer_vfx_budget_and_degradation",
        "asset_id": "craft_guide/vfx",
        "split": "train",
        "user": "设计多人同屏技能 VFX 时，如何科学估算开销、建立压力测试矩阵，并避免「粒子数减半就一定帧率翻倍」的误判？",
        "assistant": (
            "### 多人 VFX 预算评估与降级准则\n"
            "1. **稳态 + 峰值双口径公式**：\n"
            "   - 稳态平均存活数 ≈ `发射率 (个/s) × 平均寿命 (s) × 同屏发射器数`；\n"
            "   - 瞬时爆发（Burst）单独叠加记录峰值，不可用均值掩盖尖峰卡顿。\n"
            "2. **过绘（Overdraw）比纯数量更致命**：几张占满半屏的多层半透明大烟雾片，其像素填充开销可能远超数十颗 4×4 px 小火花；因此「粒子数减半」绝不能直接宣称「帧率翻倍」。\n"
            "3. **保玩法降级顺序**：先砍大面积余烟和低信息量背景散点，其次缩短拖尾寿命、合并碎星，最后保留**攻击边界、命中短闪与危险预警形状**。\n"
            "4. **三档实机压测**：单人空场、8 人同时释放、窄门/入口高密度叠放，分别记录 p50/p95 帧时间、峰值可见数与地面动作可读性。"
        ),
    },
    {
        "slug": "evidence_boundary_and_abcd_eval",
        "asset_id": "craft_guide/evaluation",
        "split": "train",
        "user": "在评估和微调 3D 建模大模型时，如何用 A/B/C/D 四组实验拆清「模型本身能力」与「工具增强收益」，并防止数据泄露与虚假通过？",
        "assistant": (
            "### A/B/C/D 四层剥离评测协议\n"
            "- **A 组（闭卷）**：仅给任务、坐标系约定与输出 Schema，零工具零示例——测模型原生空间推理、投影与不确定性拒答能力。\n"
            "- **B 组（规则辅助）**：附加项目常驻宪法与最多 2 张同类非同题卡片——测检索规则带来的纯认知增益。\n"
            "- **C 组（工具闭环）**：开放几何校验脚本、渲染多视图与固定预算修复——测整条 Agent 工作流效率，须单列模型 token、工具调用与重渲次数。\n"
            "- **D 组（真实交付盲审）**：放入目标引擎由评审者盲看**隐藏视角**（如未给模型看的背斜视）与实机动作，按 0–2 分评轮廓/材质/用途/动作/一致性；硬性导出失败一票否决。\n\n"
            "### 成本与防泄露铁律\n"
            "- **单位合格资产成本** = `全部尝试总耗时 ÷ 最终合格件数`（失败尝试必须留在分子里，合格数为 0 记无合格件）。\n"
            "- **资产族严格隔离**：先按资产族切分训练/验证/盲测，再做增强；绝不把答案、隐藏视角或未验证结果伪装为已通过证据。"
        ),
    },
]


def build_patch_and_craft_samples() -> list[dict]:
    out: list[dict] = []
    for idx, d in enumerate(MINIMAL_PATCH_DRILLS, 1):
        out.append(
            {
                "id": f"track_h_patch_{idx:02d}_{d['slug']}",
                "track": "track_h_minimal_patch",
                "source_model": "wildsbound_toolkit_distilled_v1",
                "asset_id": d["asset_id"],
                "stage": "minimal_patch",
                "split_hint": d["split"],
                "images": [],
                "messages": [
                    {"role": "system", "content": SYSTEM_PATCH},
                    {"role": "user", "content": d["user"]},
                    {"role": "assistant", "content": d["assistant"]},
                ],
            }
        )
    for idx, d in enumerate(ART_CRAFT_DRILLS, 1):
        split = "val" if idx in (15, 16) else d["split"]
        out.append(
            {
                "id": f"track_h_craft_{idx:02d}_{d['slug']}",
                "track": "track_h_art_craft",
                "source_model": "wildsbound_toolkit_distilled_v1",
                "asset_id": d["asset_id"],
                "stage": "art_craft",
                "split_hint": split,
                "images": [],
                "messages": [
                    {"role": "system", "content": SYSTEM_CRAFT},
                    {"role": "user", "content": d["user"]},
                    {"role": "assistant", "content": d["assistant"]},
                ],
            }
        )
    return out


def build_rlvr_spatial(
    each: int, seed: int, forbidden: set[str]
) -> tuple[list[dict], set[str]]:
    """Build 256 exact-reward RLVR spatial prompts strictly disjoint from SFT & Blind."""
    r = random.Random(seed)
    pairs = []
    used = set(forbidden)
    for task in mc_spatial.TASKS:
        for _ in range(each):
            while True:
                p_body, ans = mc_spatial.sample(task, r)
                full_prompt = mc_spatial.AXES + p_body + " 只回一行 JSON，字段 id 与 answer。"
                if full_prompt not in used:
                    used.add(full_prompt)
                    pairs.append((task, full_prompt, ans))
                    break
    r.shuffle(pairs)
    rows = []
    prompts = set()
    for j, (task, full_prompt, ans) in enumerate(pairs, 1):
        ident = f"S{seed}-{j:05d}"
        prompts.add(full_prompt)
        rows.append(
            {
                "id": f"rlvr_h_spatial_{ident}",
                "asset_id": f"spatial_math/{task}",
                "category": "spatial_math",
                "verifier": "mc_spatial_exact",
                "task_type": task,
                "question_id": ident,
                "prompt": full_prompt,
                "expected_answer": ans,
            }
        )
    return rows, prompts


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            s = json.dumps(r, ensure_ascii=False)
            leaks = find_leaks(s)
            if leaks:
                raise SystemExit(f"FATAL leak in {path.name} ({r.get('id')}): {leaks}")
            f.write(s + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT)
    args = ap.parse_args()

    data_dir = args.out_dir / "data"
    raw_dir = data_dir / "raw_dumps"

    # 1. Freeze Blind Spatial Exam FIRST using native mc_spatial.build(12, 20261231)
    blind_q, blind_k = mc_spatial.build(each=12, seed=20261231)
    blind_prompts = {q["prompt"] for q in blind_q}

    # 2. Build SFT CoT strictly disjoint from Blind
    spatial_cot, sft_raw_prompts = build_spatial_cot_samples(each=20, seed=1001, forbidden=blind_prompts)

    # 3. Build RLVR Spatial strictly disjoint from Blind + SFT
    rlvr_spatial, rlvr_prompts = build_rlvr_spatial(each=32, seed=2002, forbidden=blind_prompts | sft_raw_prompts)

    assert len(sft_raw_prompts & blind_prompts) == 0
    assert len(rlvr_prompts & blind_prompts) == 0
    assert len(sft_raw_prompts & rlvr_prompts) == 0

    seam_weight = build_seam_and_weight_samples(seed=1009)
    tide_sft, tide_rlvr = build_tide_station_samples()
    patch_craft = build_patch_and_craft_samples()

    # Verify zero forbidden URLs or franchise names in all Track H outputs
    all_h_sft = spatial_cot + seam_weight + tide_sft + patch_craft
    for r in all_h_sft:
        blob = json.dumps(r, ensure_ascii=False)
        assert "http://" not in blob and "https://" not in blob, f"URL leaked in {r['id']}"
        assert "box_uv\": true" not in blob, f"Bedrock box_uv leaked in {r['id']}"

    write_jsonl(raw_dir / "track_h_spatial_cot.jsonl", spatial_cot + seam_weight)
    write_jsonl(raw_dir / "track_h_domain_craft.jsonl", tide_sft + patch_craft)
    write_jsonl(raw_dir / "rlvr_track_h_part.jsonl", rlvr_spatial + tide_rlvr)
    write_jsonl(data_dir / "blind_spatial_exam.jsonl", blind_q)
    write_jsonl(data_dir / "blind_spatial_exam_key.jsonl", blind_k)

    # Verify blind exam scores 100% with mc_spatial.score
    score_check = mc_spatial.score(blind_k, [{"id": k["id"], "answer": k["answer"]} for k in blind_k])
    assert score_check["correct"] == 96 and score_check["accuracy"] == 1.0

    summary = {
        "track_h_spatial_cot_total": len(spatial_cot) + len(seam_weight),
        "track_h_domain_craft_total": len(tide_sft) + len(patch_craft),
        "track_h_sft_total": len(all_h_sft),
        "track_h_sft_train": sum(1 for r in all_h_sft if r.get("split_hint") != "val"),
        "track_h_sft_val": sum(1 for r in all_h_sft if r.get("split_hint") == "val"),
        "rlvr_track_h_total": len(rlvr_spatial) + len(tide_rlvr),
        "blind_spatial_exam_total": len(blind_q),
        "disjoint_seed_verified": True,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
