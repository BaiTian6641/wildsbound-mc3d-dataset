#!/usr/bin/env python3
"""Build Stage 2 Dual-Mode RLVR / GRPO prompt pool (60 tasks: 30 albedo_only + 30 labpbr_6ch)
AND the frozen 10-prompt Blind Exam (`data/blind_exam_10.jsonl`, strictly excluded from training)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

WILDSBOUND_ROOT = Path.home() / "Projects/Wildsbound"

# (asset_id, category, texture_mode, desc)
RLVR_TASKS = [
    # --- 30 Albedo-Only MC Dungeons & Cobblemon Tasks ---
    ("cb_spark_fox", "creature", "albedo_only", "电尾小狐（Cobblemon 风格）：四足优雅剪影、大眼高光眉骨进深、蓬松闪电尾尖（硬透薄片耳簇），暖橙与冷靛色相偏移手绘 Albedo"),
    ("cb_dew_turtle", "creature", "albedo_only", "露珠叶龟：圆润厚实背甲+顶部 2 片硬透薄片嫩叶+呆萌探头表情，呼吸与迈步纯旋转 FK"),
    ("cb_cloud_owl", "creature", "albedo_only", "云羽小枭：蓬松团状体块+分叉硬透羽冠+双层折叠翼，眨眼点头与展翅 FK 动画"),
    ("cb_coral_slime", "creature", "albedo_only", "珊瑚凝胶灵：圆润多层块面身+顶部小珊瑚分枝+可爱大眼与跳动挤压纯旋转姿态"),
    ("cb_acorn_bear", "creature", "albedo_only", "橡果幼熊：厚实蹲坐比例+橡果帽顶冠+毛绒领圈，挥爪打招呼循环动画"),
    ("cb_lantern_moth", "creature", "albedo_only", "提灯夜蛾：圆滚绒毛躯干+左右对称硬透薄片大彩翅（alpha 0/255）+触角羽饰，振翅循环"),
    ("cb_pebble_pup", "creature", "albedo_only", "卵石幼犬：方正块面岩甲背+垂耳大眼+摇尾四足站姿"),
    ("cb_frost_weasel", "creature", "albedo_only", "霜尾雪鼬：流线长躯干+大蓬松围脖+冰蓝尖尾，俯身嗅探循环"),
    ("cb_sprout_deer", "creature", "albedo_only", "嫩芽小鹿：修长四足+树枝幼角（硬透小叶）+大眼白斑背脊"),
    ("cb_ember_newt", "creature", "albedo_only", "炭火蝾螈：低趴两栖躯干+背脊火焰薄片鳍+圆眼笑嘴"),
    ("mcd_bone_knight", "mob", "albedo_only", "地牢重甲骷髅：不对称破损肩甲+镂空头盔眼窝+长剑圆盾姿态"),
    ("mcd_bog_zombie", "mob", "albedo_only", "沼泽苔藓行尸：佝偻剪影+挂肩硬透海草条+破烂皮甲"),
    ("mcd_candle_ghost", "mob", "albedo_only", "烛火幽灵：漂浮破损斗篷下摆（硬透薄片）+头顶融蜡小烛台"),
    ("mcd_stone_sentinel", "mob", "albedo_only", "遗迹小石像兵：厚重方正四肢+刻纹胸板+手持石矛"),
    ("mcd_goblin_tinker", "mob", "albedo_only", "地精工匠：大耳尖鼻表情丰富+背负工具木箱+扳手"),
    ("mcd_frost_archer", "mob", "albedo_only", "霜原弓手：毛领风帽+破损斗篷薄片+骨制短弓"),
    ("mcd_armor_paladin", "armor", "albedo_only", "圣骑士板甲套装（32 BB 玩家人形尺度）：带面甲羽饰头盔+多层护肩+纹章胸甲，保证四肢抬举零穿模"),
    ("mcd_armor_rogue", "armor", "albedo_only", "暗影游侠皮甲套：尖兜帽+单侧护肩+背后硬透破边披风"),
    ("mcd_armor_mage", "armor", "albedo_only", "星辰法师袍与宽檐尖帽：层次领口+腰间卷轴袋+硬透下摆"),
    ("mcd_armor_viking", "armor", "albedo_only", "北境狂战皮毛甲：双角头盔+厚毛领肩甲+铆钉腰带"),
    ("mcd_sword_broad", "weapon", "albedo_only", "英雄阔剑：厚实斜角宽刃+金铜护手+深红缠皮柄"),
    ("mcd_axe_double", "weapon", "albedo_only", "战斧：对称厚刃斧头+暗铁捆箍+木纹长柄"),
    ("mcd_shield_kite", "weapon", "albedo_only", "纹章鸢盾：多层木芯+金属包边+浮雕盾徽+背面握把"),
    ("mcd_bow_hunter", "weapon", "albedo_only", "猎手复合弓：分段弯臂+纤薄弓弦+皮缠握把"),
    ("mcd_chest_oak", "prop", "albedo_only", "地牢铁箍宝箱：橡木厚箱体+暗铁角铁+真中空内腔与掀盖 FK 动画"),
    ("mcd_bookshelf_altar", "prop", "albedo_only", "附魔书台：石雕底座+斜放厚魔法书+两侧垂布硬透薄片"),
    ("mcd_tavern_barrel", "prop", "albedo_only", "酒馆橡木酒桶架：八面木桶+铁箍+木龙头+双脚垫架"),
    ("mcd_dungeon_banner", "prop", "albedo_only", "地牢挂旗立柱：锻铁旗杆+硬透破边纹章旗帜+微风 FK 摆动"),
    ("mcd_cauldron_brew", "prop", "albedo_only", "女巫魔药坩埚：三足黑铁锅+底部木柴架+冒泡绿药液面"),
    ("mcd_signpost_camp", "prop", "albedo_only", "营地木质路牌：斜插风化木柱+两块错角指向木牌+挂灯铁钩"),
    # --- 30 LabPBR 1.3 6-Channel Tasks (Wildsbound + High-Craft MC Dungeons) ---
    ("camp_scoutfly_lantern", "prop", "labpbr_6ch", "导虫营地悬吊提灯：橡木+锻铁支架悬吊真中空四角铁框玻璃灯笼，内含 3 只发光苍绿导虫，纯旋转 FK 轻摆"),
    ("camp_cooking_tripod", "prop", "labpbr_6ch", "猎人营地三脚铁锅架：三根木架顶部铁箍捆扎、细铁链悬吊铸铁汤锅，底部炭火余烬发光核心"),
    ("camp_supply_crate", "prop", "labpbr_6ch", "远征补给木箱：橡木榫卯箱体+暗油浸铁包角与锁扣、可掀盖纯旋转 FK 动画"),
    ("camp_tent_brazier", "prop", "labpbr_6ch", "防风铁艺火盆：四足锻铁盆架+真中空镂空栅栏火膛+炽热炭块发光核心"),
    ("dungeon_wall_sconce", "prop", "labpbr_6ch", "古代遗迹壁挂火把架：暗铁花纹背板+铁环抱箍+木柄油布火把与苍蓝灵魂火核心"),
    ("dungeon_iron_chandelier", "prop", "labpbr_6ch", "地下城八角铁艺吊灯：细铁链悬吊八角暗铁轮环+6 根蜡烛与暖黄微光焰心"),
    ("dungeon_alchemy_stand", "prop", "labpbr_6ch", "便携调和台：橡木双层矮桌+真中空玻璃蒸馏瓶+细铜管+草药研钵"),
    ("dungeon_waystone_totem", "prop", "labpbr_6ch", "沙原指路石碑：风化砂岩雕柱+斜插锻铁风向标+系带布条纯旋转摆动"),
    ("gather_honey_hive", "gathering", "labpbr_6ch", "原生蜂蜜蜂巢：树枝挂点+多层厚实蜂巢块面雕塑+金黄渗蜜高光+3 只盘旋工蜂"),
    ("gather_blue_mushroom_cluster", "gathering", "labpbr_6ch", "蓝蘑菇采集丛：腐木根基+高低错落 5 朵厚伞盖蓝菇+微光孢子点"),
    ("gather_dragonite_ore", "gathering", "labpbr_6ch", "辉龙石矿脉：深灰玄武岩底座+多角度斜插蓝绿晶簇+微弱内发光晶核"),
    ("gather_bonepile_desert", "gathering", "labpbr_6ch", "荒野兽骨堆：风化肋骨弧排+头骨块面雕塑+砂砾基座"),
    ("gather_bitterbug_log", "gathering", "labpbr_6ch", "苦虫枯木桩：中空树桩+树皮剥落层+栖息于树洞口的立体苦虫"),
    ("gather_flashbug_nest", "gathering", "labpbr_6ch", "闪光虫巢穴：吊挂藤蔓篮+中空编织口+中央苍白强发光闪光虫群"),
    ("gather_nitroshroom_vent", "gathering", "labpbr_6ch", "爆裂菇地热簇：焦黑火山岩+橙红裂纹发光菌盖+细薄菌膜裙边"),
    ("endemic_vigorwasp", "endemic", "labpbr_6ch", "活力蜂：圆润厚实条纹腹+薄翅+下方抱持的发光绿蜜囊+悬停振翅 FK 动画"),
    ("endemic_wiggler", "endemic", "labpbr_6ch", "摇曳鳗：砂孔基座+6 节纯旋转 FK 柔性长颈+呆萌大眼扁头+顶部细须"),
    ("endemic_status_toad", "endemic", "labpbr_6ch", "麻痹瓦斯蛙：圆胖蹲姿两栖体块+鼓胀发光喉囊+四趾蹼足+呼吸起伏 FK"),
    ("endemic_downy_crake", "endemic", "labpbr_6ch", "柔毛秧鸡：蓬松白色圆球身+细长双脚+俏皮尖喙+点头啄食动画"),
    ("endemic_scarab_jewel", "endemic", "labpbr_6ch", "宝石圣甲虫：金属感红绿鞘翅甲壳+六足细肢+头部双角+爬行循环动画"),
    ("endemic_floating_jelly", "endemic", "labpbr_6ch", "珊瑚浮空水母：半透发光伞盖+6 条垂坠细触须纯旋转波浪摆动"),
    ("endemic_sandstar", "endemic", "labpbr_6ch", "沙之星夜行鼠：大耳朵薄耳廓+长绒尾+亮蓝发光尾尖+警觉抬头循环"),
    ("weapon_iron_greatsword", "weapon", "labpbr_6ch", "铁制大剑：厚实双刃斜角剑身+暗铁护手+皮革缠柄+剑柄配重球"),
    ("weapon_bone_hammer", "weapon", "labpbr_6ch", "巨骨大锤：兽骨巨锤头+暗铁绑箍与铆钉+粗木握柄"),
    ("weapon_lantern_staff", "weapon", "labpbr_6ch", "导虫长杖：橡木长杆+顶部锻铁挂钩+小号中空导虫提灯挂坠纯旋转摆动"),
    ("weapon_twin_daggers", "weapon", "labpbr_6ch", "双刃短刀：微弯斜角钢刃+深铜护手+缠布刀柄"),
    ("armor_scout_helmet", "armor", "labpbr_6ch", "侦察猎人皮盔：皮革帽檐+暗铜护目镜（双镜片）+侧边羽毛装饰"),
    ("armor_iron_pauldron", "armor", "labpbr_6ch", "锻铁肩甲：三层叠片暗铁护肩+黄铜铆钉+皮革肩带扣"),
    ("landmark_kunafa_windchime", "landmark", "labpbr_6ch", "风音村风铃塔架：木质立柱+斜挑屋檐+5 根纤细铜管风铃纯旋转摇曳"),
    ("landmark_oilwell_pipe", "landmark", "labpbr_6ch", "涌油谷铸铁管道阀：粗暗铁弯管+法兰盘+手轮阀门+底座支架"),
]

BLIND_EXAM_10 = [
    ("exam_01_cb_creature_albedo", "text_to_3d", "albedo_only", "从零构建一只 Cobblemon 风格的原创四足生物『星苔幼狸（star_moss_tanuki）』：厚实圆润剪影、大眼眉骨进深、背后两片硬透嫩叶、手绘冷暗暖亮单张 Albedo 与呼吸摇尾 FK 动画。"),
    ("exam_02_mcd_boss_labpbr", "text_to_3d", "labpbr_6ch", "从零构建 MC Dungeons 风格精英怪『黑曜符文守卫（obsidian_rune_warden）』：厚重倒三角躯干、不对称裂石肩甲、胸腔发光紫晶核心、6 通道 LabPBR 1.3 贴图与重踏循环动画。"),
    ("exam_03_armor_set_albedo", "text_to_3d", "albedo_only", "从零构建 32 BB 玩家尺度的『秘银游侠护甲套（mithril_ranger_set）』：头盔+双肩+胸甲+硬透薄片斗篷，严格保留四肢抬举关节净空，单张手绘 Albedo。"),
    ("exam_04_weapon_labpbr", "text_to_3d", "labpbr_6ch", "从零构建 MC Dungeons 经典武器『裂霜重战锤（frostcleave_warhammer）』：厚重冰铁锤头、发光霜纹凹槽（1px 暗壕隔离）、皮缠长柄，6 通道 LabPBR 1.3。"),
    ("exam_05_dungeon_prop_albedo", "text_to_3d", "albedo_only", "从零构建地牢交互道具『锻铁星盘书桌（astral_lectern_desk）』：斜放雕花魔法书、旋转黄铜星环、真中空书架下层，单张手绘 Albedo 与星环旋转 FK 动画。"),
    ("exam_06_wildsbound_lantern", "text_to_3d", "labpbr_6ch", "经典回归测试：从零构建 Wildsbound 营地导虫悬吊提灯（scoutfly_lantern），真中空四角铁框玻璃笼+3 只发光导虫+6 通道 LabPBR 1.3+纯旋转轻摆循环。"),
    ("exam_07_mcp_authoring", "mcp_tool_call", "albedo_only", "使用 Blockbench MCP 工具调用序列（create_project / add_groups / add_cubes / add_planes / set_keyframes / validate_model / capture_multi_view）搭建一盏带硬透飘带的地牢壁挂提灯骨架。"),
    ("exam_08_aesthetic_critique", "critique", "albedo_only", "法医审校题：某 Cobblemon 四足生物的侧视图进深压缩为正面宽度的 20%、头部像素密度为 3.4 px/BB 而躯干为 0.8 px/BB、大腿旋转枢轴放在大腿立方体正中心导致行走帧脱节。请按 P0/P1 输出诊断与最小修改清单。"),
    ("exam_09_texture_deai_fix", "repair", "labpbr_6ch", "法医修复题：audit_ecology_asset.py 报 checker_2x2=48、singles_orphans=112、border_darker_faces=19、height_range=[92,164]、normal_min_z=218。请给出根因分析与可直接运行的 Python 修复函数。"),
    ("exam_10_anim_compile_fix", "repair", "labpbr_6ch", "编译修复题：compile_bbmodel.py 报 KeyError: 'name'，且 audit 发现 leg_L 骨骼存在 6 个 position 关键帧、idle 动画 loop_mismatches=2。请给出最小精确修复补丁。"),
]


def make_rlvr_prompt(asset_id: str, cat: str, tex_mode: str, desc: str) -> str:
    if tex_mode == "albedo_only":
        tex_contract = (
            "2. `<DIR>/Textures/albedo.png`（单张手绘 RGBA 像素贴图，分辨率 `256x256`：自带冷暗/暖亮色相偏移明暗与结构接触影；"
            "硬边镂空薄片严格使用二值透明度 `alpha ∈ {0, 255}`，严禁半透明脏边）"
        )
        gate_extra = "单张手绘 Albedo 严禁脏灰低饱和平涂、严禁四边暗框、跨部位像素密度落差 `<= 2.0×`"
    else:
        tex_contract = (
            "2. `<DIR>/Textures/albedo.png`, `normal.png`, `roughness.png`, `metallic.png`, `height.png`, `emissive.png`"
            "（LabPBR 1.3 六通道，分辨率 `256x256`，`height ∈ [118, 136]`，`normal_min_z >= 245`）"
        )
        gate_extra = "必须 100% 通过 `compile_bbmodel.py` + `verify_compiler.py` + `audit_ecology_asset.py --stage a1`"

    return f"""请输出**唯一一个完整、零占位符、可直接用 `/usr/bin/python3`（仅标准库 + `numpy` + `Pillow`）运行的 Python 脚本**，用单个 ```python ... ``` 代码块包裹。

### 任务目标
资产 ID：`{asset_id}`（品类：`{cat}` · 贴图模式：`{tex_mode}`）
设计需求：{desc}

### 运行契约
脚本接收 `--out-dir <DIR>`，在 `<DIR>` 下输出：
1. `<DIR>/{asset_id}.bbmodel`（Blockbench `free` 格式 JSON，`format_version: "4.10"`, `box_uv: false`）
{tex_contract}

### 必须通过的确定性硬门禁
1. 90% 纯旋转方块雕塑 + 最多 10–15% 硬边镂空薄片（零复杂非平面网格），块数 `24–110`，接地 `min_y_bb == 0.0`，所有浮点 `<= 4` 位小数；
2. 严禁 MagicaVoxel 体素阶梯堆叠与水泥砖膨胀，父子连接实叠嵌合 `>= 0.20 BB`，关节 `origin` 放在解剖学交点；
3. 全局 UV 零重叠（`uv_overlaps == 0`），正行列式（`neg_det == 0`），`checker_2x2 == 0`、`singles_orphans == 0`、`dead_black_px == 0`；
4. {gate_extra}；
5. 至少 1 条循环动画 `idle`（必含 `"name": "idle"`, `"loop": "loop"`），首尾帧严格闭合（`loop_mismatches == 0`），非根骨骼 `0` 条 `position` 轨。
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    out_jsonl = args.out_dir / "data/rlvr_prompts.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for asset_id, cat, tex_mode, desc in RLVR_TASKS:
            rec = {
                "id": f"rlvr_{asset_id}",
                "asset_id": asset_id,
                "category": cat,
                "texture_mode": tex_mode,
                "prompt": make_rlvr_prompt(asset_id, cat, tex_mode, desc),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    exam_jsonl = args.out_dir / "data/blind_exam_10.jsonl"
    with exam_jsonl.open("w", encoding="utf-8") as f:
        for eid, task_type, tex_mode, prompt in BLIND_EXAM_10:
            f.write(json.dumps({
                "id": eid,
                "task_type": task_type,
                "texture_mode": tex_mode,
                "prompt": prompt,
            }, ensure_ascii=False) + "\n")

    vdir = args.out_dir / "colab/verifiers"
    vdir.mkdir(parents=True, exist_ok=True)
    for fname in ("audit_ecology_asset.py", "compile_bbmodel.py", "verify_compiler.py"):
        src = WILDSBOUND_ROOT / "tools/asset_compiler" / fname
        if src.is_file():
            shutil.copy2(src, vdir / fname)

    print(f"[RLVR v2] wrote {len(RLVR_TASKS)} dual-mode RLVR prompts -> {out_jsonl} + {len(BLIND_EXAM_10)} frozen blind exam -> {exam_jsonl}")


if __name__ == "__main__":
    main()
