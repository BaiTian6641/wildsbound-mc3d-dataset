#!/usr/bin/python3
"""Generate `data/rsi_3tier_bench.jsonl` and `data/rlvr_prompts_v4_2.jsonl` cleanly for v4.2.

Guarantees:
- 0 asset_id / asset_key overlap with v4.1/v4.2 SFT, DPO, or blind exams.
- Adds 24 fresh unseen `uniform_24x_32x` anti-mixel, companion/soft-fleece, and sparse
  Bezier/Catmull-Rom animation RLVR prompts to the verified 423-prompt v4.1 pool (447 total).
- Builds 18 structured 3-Tier RSI offline evaluation prompts (`6 tasks × 3 tiers`:
  `tier1_vanilla`, `tier2_skill_guided`, `tier3_ref_and_critique`) grounded in our
  empirical RSI Skill Ablation & `Neon High` vs `XHigh` benchmark findings.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RSI_SKILLS = DATA / "v4_2_work/rsi_skills"


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def norm(s: Any) -> str:
    return str(s or "").strip().lower()


def main() -> None:
    # Collect all forbidden asset IDs from SFT, DPO, and blind exams
    forbidden: set[str] = set()
    for fn in (
        "v4_1_final/train_sft.jsonl",
        "v4_1_final/val_sft.jsonl",
        "v4_1_final/train_dpo.jsonl",
        "v4_1_final/val_dpo.jsonl",
        "blind_exam_10.jsonl",
        "blind_spatial_exam.jsonl",
    ):
        for r in load_jsonl(DATA / fn):
            for k in ("asset_id", "asset_key", "id"):
                if r.get(k):
                    forbidden.add(norm(r[k]))
                    forbidden.add(norm(str(r[k]).split("/")[-1]))
    # Also forbid all 7 v4.2 Pro 200 hero assets & 3 replay assets
    forbidden.update({
        "frostpaw_fox", "mossback_stagling", "coral_pangolin", "runic_warden_shrine",
        "moonveil_ferret", "basalt_warder", "sunforged_paladin_armor",
        "01_honey_hive", "02_status_toad", "03_palico_companion", "06_moonlit_bloom_cluster",
    })

    # 1. Build data/rlvr_prompts_v4_2.jsonl (423 v4.1 + 24 fresh uniform_24x_32x & sparse-curve prompts)
    base_rlvr = load_jsonl(DATA / "rlvr_prompts_v4_1.jsonl")
    seen_rlvr = {norm(r.get("asset_id")) for r in base_rlvr}

    new_rlvr_specs = [
        # 8 Uniform 24x-32x Anti-Mixel Creatures (adaptive 128/256 atlas, 1.5-2.0 px/BB, head/body <= 1.25x, 4x4-6x5 flush eyes)
        ("v42_glacier_stoat", "creature", "albedo_only", "route_a_astra_opus_standalone", "256×128",
         "霜原白鼬（Cobblemon × MC 地下城 32× 均匀密度）：流线拱背长躯、冰蓝围脖、贴面 5×4 px 杏仁琥珀眼，禁止 64× 超密混像素与凸眼块，含稀疏 Bezier 嗅探与奔跃循环"),
        ("v42_cinder_marmot", "creature", "albedo_only", "route_a_astra_opus_standalone", "256×128",
         "余烬土拨鼠（32× 均匀反混像素）：厚实圆滚体态、烤焦红褐绒毛与火山灰颊斑、贴面 4×4 px 亮眼，含警戒直立与刨土 24fps 稀疏关键帧动画"),
        ("v42_fern_axolotl", "creature", "albedo_only", "route_a_astra_opus_standalone", "256×128",
         "蕨叶六角恐龙（24×–32× 均匀像素）：宽圆两栖头、三对硬透二值外鳃（alpha 0/255）、柔和贴面圆眼、波浪游动纯旋转 FK 稀疏曲线"),
        ("v42_amber_panglet", "creature", "albedo_only", "route_a_astra_opus_standalone", "256×256",
         "琥珀幼甲兽（32× 均匀像素）：层叠瓦片背甲与安静无斑驳甲面、45° 斜颊贴面眼、稳重四足步态与半蜷防御姿态"),
        ("v42_lichen_badger", "creature", "albedo_only", "route_a_astra_opus_standalone", "256×256",
         "地衣蜜獾（32× 均匀像素）：低重心前倾肩背、深炭与奶油双色面纹、体积苔簇背饰（非薄片）、贴面深邃眼位与重爪挥击动作"),
        ("v42_tide_otter", "creature", "albedo_only", "route_a_astra_opus_standalone", "256×128",
         "潮汐海獭（24×–32× 均匀像素）：流线水獭躯干、胸抱贝壳、清晰三趾脚蹼、贴面 5×4 px 高光眼、仰漂拍贝与潜游循环"),
        ("v42_dusk_jerboa", "creature", "albedo_only", "route_a_astra_opus_standalone", "128×128",
         "暮沙跳鼠（24× 紧凑图集）：大耳长后肢反关节、细长刷尖尾、贴面 4×4 px 大眼（head/body <= 1.25×），含高弹跳腾空循环"),
        ("v42_briar_hedgehog", "creature", "albedo_only", "route_a_astra_opus_standalone", "256×128",
         "荆棘刺猬（32× 均匀像素）：层次分明的方块化刺冠簇（禁止碎针炸刺）、温暖奶油腹面（严格分组遮罩零跨区渗色）、小步疾走循环"),
        # 8 Soft-Garment Companions & Multi-Material 6-Channel LabPBR (uniform 32x, 0 camo mottling)
        ("v42_lantern_felyne", "npc", "labpbr_6ch", "route_b_mc3d_craft_v36", "256×256",
         "营地提灯猫侍从（32× 六通道 LabPBR）：竖织橄榄针织兜帽（零迷彩斑块）、洁净奶油绒领、>=5px 亮眼与 :3 微笑、锻钢小锤头与暗釉隔离导虫灯"),
        ("v42_hearth_gnome", "npc", "labpbr_6ch", "route_b_mc3d_craft_v36", "256×256",
         "炉火侏儒铁匠（32× 六通道 LabPBR）：厚羊毛毡帽、粗布围裙与真皮工具带、锻铁钳与微红炭钳尖（严格单像素暗沟防发光溢出）、锤铁循环"),
        ("v42_moss_pilgrim", "npc", "labpbr_6ch", "route_b_mc3d_craft_v36", "256×256",
         "苔原行脚旅人（32× 六通道 LabPBR）：宽檐斗笠与双层麻布披肩（静区 70–76%）、背负卷席与铜铃木杖、稳健迈步与举杖照路动作"),
        ("v42_frost_courier", "npc", "labpbr_6ch", "route_b_mc3d_craft_v36", "256×256",
         "霜路信使犬侍（32× 六通道 LabPBR）：毛领厚绒风帽、饱和赤陶围巾、挂腰铜锁信筒、明朗贴面犬眼与雪地小跑稀疏 Bezier 循环"),
        ("v42_basalt_brazier_golem", "mob", "labpbr_6ch", "route_b_mc3d_craft_v36", "384×384",
         "火山炉心小巨像（32× 零混像素 1.00×）：猩猩式前倾侧面 S 曲线、零外露方形肩轴、内斜 V 型怒眉与深凹 3 栏胸炉、四片背部百叶窗，重踏与双拳砸地稀疏 Bezier 动作"),
        ("v42_suncrest_warden_armor", "armor", "labpbr_6ch", "route_b_mc3d_craft_v36", "256×256",
         "旭纹守卫全套板甲（32× 1.00× 六通道 LabPBR）：收颞面甲头盔与凹槽暖光眼缝、非自发光烫金胸徽、哑光深红三段披风与后胫皮带金属扣、零半金属泥区"),
        ("v42_obsidian_citadel_obelisk", "architecture", "labpbr_6ch", "route_b_mc3d_craft_v36", "384×384",
         "黑曜遗迹符文方尖碑（32× 六通道 LabPBR）：厚重台阶基座、真实物理凹槽符文槽（克制冷蓝发光峰值 <= 190 零溢出）、风化青苔与干净静区石面"),
        ("v42_gilded_reliquary_chest", "prop", "labpbr_6ch", "route_b_mc3d_craft_v36", "256×256",
         "鎏金圣匣宝箱（32× 六通道 LabPBR）：深胡桃木箱体、冷锻钢包角与暖金浮雕太阳锁扣、真实内腔与铰链开盖稀疏 Bezier 弹跳动画"),
        # 8 Anti-Banding Organic Props, Weapons & Sparse-Curve Kinematics
        ("v42_amber_sap_totem", "prop", "labpbr_6ch", "route_b_mc3d_craft_v36", "256×256",
         "琥珀树汁图腾（32× 六通道 LabPBR）：严禁水平条带（anti-banding），弧形 2–4px 水粉木纹与半透焦糖树脂滴、微发光虫珀核，含缓慢呼吸微光姿态"),
        ("v42_moonstone_halberd", "weapon", "labpbr_6ch", "route_b_mc3d_craft_v36", "256×256",
         "月辉长戟（32× 六通道 LabPBR）：双斜撑贯通刃腹负空间、暗釉隔离发光月晶核、跨面展开零周期皮革缠柄、挥舞检视纯旋转 FK"),
        ("v42_cinder_warhammer", "weapon", "labpbr_6ch", "route_b_mc3d_craft_v36", "256×256",
         "余烬战锤（32× 六通道 LabPBR）：斜切八角锻钢锤首与凹槽熔芯、非周期缠皮长柄、金属/木/皮清晰粗糙度阶梯、重击蓄力检视动画"),
        ("v42_coral_tide_lantern", "prop", "labpbr_6ch", "route_b_mc3d_craft_v36", "256×256",
         "珊瑚潮汐提灯（32× 六通道 LabPBR）：镂空铜笼框架与独立摇摆提环父子骨骼、暗釉隔绝碧蓝荧光灯芯、微风轻摆 Catmull-Rom 闭环"),
        ("v42_spore_bell_shroom", "prop", "labpbr_6ch", "route_a_astra_opus_standalone", "256×256",
         "孢铃巨菇簇（32× 六通道 LabPBR）：三株错落弧伞与多变非重复白色菌斑（严禁 1 点机械复制）、柔和菌褶阴影、弹性轻摇 Catmull-Rom 循环"),
        ("v42_wind_chime_waypost", "prop", "labpbr_6ch", "route_a_astra_opus_standalone", "256×256",
         "风铃路标木桩（32× 六通道 LabPBR）：斜撑木牌、悬挂铜管风铃链（多节链式父子骨骼相位滞后 1 拍）、零非根位移稀疏曲线"),
        ("v42_obsidian_greatsword", "weapon", "labpbr_6ch", "route_b_mc3d_craft_v36", "256×256",
         "黑曜巨剑（32× 六通道 LabPBR）：宽厚斜切剑脊、深锻钢护手、连贯展开零重复革柄、克制紫晶凹槽（0 金属泥区、0 发光串色）"),
        ("v42_quartz_geode_shrine", "architecture", "labpbr_6ch", "route_b_mc3d_craft_v36", "384×384",
         "晶簇石龛（32× 六通道 LabPBR）：非对称拱顶石廊与立体苔垫、多高度斜插锐利晶簇、真实进深内室与克制暖光焦点"),
    ]

    added_rlvr: list[dict[str, Any]] = []
    for aid, cat, tmode, route, atlas_sz, brief in new_rlvr_specs:
        assert norm(aid) not in forbidden, f"RLVR asset collision with SFT/DPO/blind: {aid}"
        assert norm(aid) not in seen_rlvr, f"Duplicate RLVR asset: {aid}"
        seen_rlvr.add(norm(aid))
        is_route_a = route.startswith("route_a")
        route_clause = (
            "Route A 独立实现，仅限标准库、NumPy 和 Pillow，自行实现 ZYX 欧拉旋转、逐面整数 UV 打包与原生分辨率像素绘制。"
            if is_route_a else
            "Route B 使用 `mc3d_craft` v3.6（`auto_balance_edges=False`）构建，完整输出 `.bbmodel` 与所需通道 PNG。"
        )
        tex_clause = (
            f"输出单张自适应图集 `Textures/albedo.png`（`{atlas_sz}`，RGBA，sRGB），严格遵守 `24×–32×` 均匀反混像素规范（`body_median ∈ [1.5, 2.0] px/BB`，`head/body <= 1.25×`，眼岛 `4×4–6×5 px` 贴面手绘，严禁凸眼盒）。"
            if tmode == "albedo_only" else
            f"输出完整六通道 LabPBR 1.3 图集 `Textures/{{albedo,roughness,metallic,normal,height,emissive}}.png`（`{atlas_sz}`，统一 `24×–32×` 反混像素 `body_median ∈ [1.5, 2.0] px/BB`，`head/body <= 1.25×`），金属/非金属严格二元分离（`0` 半金属泥区），自发光严格限定凹槽内核并由暗釉隔离。"
        )
        prompt = (
            f"### 资产简报 · `{aid}` · `{cat}` · `{tmode}` · `uniform_24x_32x`\n"
            f"{brief}\n\n"
            f"仅返回一个 Python 代码块，接收 `--out-dir <DIR>`，在该目录写出 `{aid}.bbmodel`（Blockbench free，format_version 4.10，box_uv 为 false，小数位 <= 4）。{route_clause}\n"
            f"{tex_clause}\n\n"
            "### 造型、去 AI 笔触与稀疏动画硬约束\n"
            "- 严格采用大块面雕塑体积 + `68%–76%` 安静水粉静区，零 2×2 棋盘格、零 1px 孤点、零 1D 水平条带、零纯黑 `#000000`、零四边黑框，全矩形 8 邻域 `2 px` UV 外扩零漏角。\n"
            "- 世界空间零容差 15 轴 SAT 100% 实体连通，0 Z-fighting，落地 `min_y == 0.0`。\n"
            "- 动画采用原生 24fps 稀疏可编辑曲线（`bezier` + `catmullrom`，线性关键帧 `< 10%`，严禁逐帧烘焙线性倾倒；非 `root` 骨零位移、全骨零缩放，循环首尾精确闭合）。"
        )
        added_rlvr.append({
            "id": f"rlvr_{aid}",
            "asset_id": aid,
            "category": cat,
            "texture_mode": tmode,
            "texel_density_tier": "uniform_24x_32x",
            "prompt": prompt,
            "verifier": "bbmodel_labpbr_single_asset",
            "route": route,
            "prompt_optimizer": "v4.2 Anti-Mixel & Sparse-Curve Expansion",
        })

    all_rlvr = base_rlvr + added_rlvr
    write_jsonl(DATA / "rlvr_prompts_v4_2.jsonl", all_rlvr)
    print(f"[RLVR v4.2] Wrote {len(all_rlvr)} prompts (423 v4.1 + {len(added_rlvr)} new uniform_24x_32x) -> data/rlvr_prompts_v4_2.jsonl")

    # 2. Build data/rsi_3tier_bench.jsonl (6 canonical MC-3D tasks × 3 tiers = 18 eval cases)
    skill_excerpts = {
        "sculpt": (RSI_SKILLS / "exp_skill_sculpt_anti_box_v4.md").read_text(encoding="utf-8")[:1600],
        "antimixel": (RSI_SKILLS / "exp_skill_texel_density_antimixel_v4.md").read_text(encoding="utf-8")[:1600],
        "companion": (RSI_SKILLS / "exp_skill_t2_character_companion_v4.md").read_text(encoding="utf-8")[:1600],
        "creature": (RSI_SKILLS / "exp_skill_t2_creatures_amphibian_v4.md").read_text(encoding="utf-8")[:1600],
        "prop": (RSI_SKILLS / "exp_skill_t2_props_organics_v3.md").read_text(encoding="utf-8")[:1600],
        "kinematics": (RSI_SKILLS / "exp_skill_kinematics_multiview_check_v3.md").read_text(encoding="utf-8")[:1600],
    }

    bench_tasks = [
        (
            "bench_01_w1w2_golem_anatomy",
            "w1w2_sculpt",
            "sculpt",
            "设计一只 32× 尺度的玄武岩守卫灰模（W1/W2 Clay）骨架与雕塑规范：包含非对称晶簇/苔藓肩甲、前倾猩猩式侧面 S 曲线、内斜 V 型怒眉、3–4 栏凹陷胸炉、4 片背部百叶与分趾柱腿。",
            "反例警示（基于真实盲测退化样本）：严禁画出侧面笔直如木板、外露方形水平肩连杆、平直无分趾木板脚、缺失背部百叶窗或把绿苔做成粘在盒子上的光滑绿砖。",
            {"expected_gates": ["forward_hunch_side_profile", "zero_exposed_shoulder_axles", "v_scowl_brow", "recessed_furnace_and_rear_louvers", "split_toe_pillars"]},
        ),
        (
            "bench_02_w1w2_deformable_toad",
            "w1w2_sculpt",
            "sculpt",
            "设计一只具备 1.7× 鼓气膨胀变形姿态的两栖毒蛙 W1/W2 灰模，要求静姿具 50° 锐利楔形吻与四棘背帆，鼓气态呈等轴球形且 360° 无缝无裂口。",
            "反例警示（基于真实盲测退化样本）：外层薄板膨胀时极易在尾根和背部撕开黑缝，四肢也不可呈僵直 T-pose；必须在体内预埋不透明实心内胆并在膨胀极姿验证 >= 0.5 BB 重叠。",
            {"expected_gates": ["solid_core_backing", "isotropic_inflation_sphere", "flank_hugging_limbs", "recessed_orbital_eyes"]},
        ),
        (
            "bench_03_t2_antimixel_creature",
            "t2_antimixel_fur",
            "antimixel",
            "为一头 22 BB 长的雪鼬生物规划统一 24×–32× 反混像素 UV 图集与单 Albedo 贴面眼手绘方案，彻底消除 64×–128× 超密高清割裂感。",
            "反例警示（基于真实盲测退化样本）：切勿把小体量生物硬塞进 512×512 强凑 50%+ 占用率（会逼出 76×–114× 躯干与 200× 眼睛混像素），也严禁在蓝色毛皮上飘浮 1–2 px 孤立白点和画成惊恐方盒眼。",
            {"expected_gates": ["adaptive_pot_canvas_256x128", "body_ppu_1_5_to_2_0", "head_body_ratio_le_1_25", "flush_almond_eyes_5x4_to_6x5", "zero_detached_specks"]},
        ),
        (
            "bench_04_t2_companion_6ch",
            "t2_companion_labpbr",
            "companion",
            "为一只穿戴竖织橄榄针织兜帽、白色绒毛领、芥末黄背带裤、锻钢木槌、铸铁三孔茶壶与导虫灯的萌系猫侍从设计 6 通道 LabPBR 贴图与质检方案。",
            "反例警示（基于真实盲测退化样本）：1) 严禁套用重甲高对比笔触把白绒领画成脏灰斑驳；2) 严禁把帽顶画成块状迷彩或压扁成 2–3 px 眯缝死眼；3) 必须用真实邻像素亮度梯度（quiet_le16 ∈ [68%, 76%]）防 Goodhart 自检造假，且锤头金属钉/木桶斜向三爪痕/零溢出灯芯一个不能漏。",
            {"expected_gates": ["tall_glossy_eyes_5_6px", "ribbed_olive_knit_zero_camo", "spotless_fleece_grad_2_2_to_3_5", "forged_steel_stud_M230", "diagonal_3claw_slashes", "zero_emissive_leak"]},
        ),
        (
            "bench_05_t2_organic_prop_antibanding",
            "t2_prop_labpbr",
            "prop",
            "为悬于曲折枯枝上的野生蜂巢与 5 只小蜜蜂制定 6 通道 LabPBR 手绘规范，确保 Cycles AgX 渲染下冷灰树皮、焦糖蜂蜡与琥珀滴蜜三层明度/色温拉开。",
            "反例警示（基于真实盲测退化样本）：严禁在蜂蜡与法线贴图上写出 1D 水平 `y` 轴条带波纹（banding），也不能让树皮与蜂蜡明度撞色发白或让蜜蜂背面糊成死黑泥块。",
            {"expected_gates": ["zero_1d_horizontal_banding", "scalloped_2_4px_gouache_clusters", "bark_wax_honey_value_separation", "isolated_honey_glow"]},
        ),
        (
            "bench_06_a1_sparse_kinematics",
            "a1_sparse_animation",
            "kinematics",
            "为猫侍从编写 24fps 原生 `.bbmodel` 动作脚本（含 `01_pose_leap_point` 腾空指路、`run_hop` 奔跳与 `atk_hammer_swing` 全身重锤劈击），要求动画师可直接二次编辑且零穿模。",
            "反例警示（基于真实盲测退化样本）：1) 严禁像旧版烘焙那样倾倒 2,700+ 条 100% 线性逐帧关键帧；2) 严禁为保眼睛不被遮挡而把帽子骨骼向后猛掀 `-15°` 导致侧视图帽檐离缝浮空，也不得让重锤劈击退化成直立半空轻拍；3) 渲染核验必须锁死世界 `z = 0` 地面与叠加静态 `r0 + dr`。",
            {"expected_gates": ["sparse_bezier_catmullrom_lt_10pct_linear", "zero_nonroot_pos_and_scale", "flush_hat_brim_side_view", "committed_smash_lunge", "fixed_z0_ground_clearance"]},
        ),
    ]

    bench_rows: list[dict[str, Any]] = []
    for tid, stage, sk_key, base_prompt, critique_hint, rubric in bench_tasks:
        # Tier 1: Vanilla (baseline capability)
        bench_rows.append({
            "id": f"{tid}__tier1_vanilla",
            "task_group": tid,
            "tier": "tier1_vanilla",
            "stage": stage,
            "prompt": base_prompt,
            "rubric": rubric,
        })
        # Tier 2: Skill-Guided (isolated Gen-3/Gen-4 RSI skill context)
        bench_rows.append({
            "id": f"{tid}__tier2_skill_guided",
            "task_group": tid,
            "tier": "tier2_skill_guided",
            "stage": stage,
            "skill_ref": sk_key,
            "prompt": f"{base_prompt}\n\n### 遵循领域工艺规范\n{skill_excerpts[sk_key]}",
            "rubric": rubric,
        })
        # Tier 3: Reference + Anti-Failure Critique (explicit blind-audit failure avoidance)
        bench_rows.append({
            "id": f"{tid}__tier3_ref_and_critique",
            "task_group": tid,
            "tier": "tier3_ref_and_critique",
            "stage": stage,
            "skill_ref": sk_key,
            "prompt": f"{base_prompt}\n\n### 遵循领域工艺规范\n{skill_excerpts[sk_key]}\n\n### 独立盲审避坑清单\n{critique_hint}",
            "rubric": rubric,
        })

    write_jsonl(DATA / "rsi_3tier_bench.jsonl", bench_rows)
    print(f"[RSI Bench] Wrote {len(bench_rows)} 3-tier eval rows (6 tasks × 3 tiers) -> data/rsi_3tier_bench.jsonl")


if __name__ == "__main__":
    main()
