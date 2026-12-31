#!/usr/bin/env python3
"""Build Stage-2 RLVR v4 prompt bank (`data/rlvr_prompts_v4.jsonl`, 420+ non-saturated prompts).

Expands RLVR v3 (98 prompts) with +325 distinct Route-B `mc3d_craft.py` v2.2 single-asset
`.bbmodel` prompts spanning 5 underserved MC Dungeons x Cobblemon categories:
  - 65 Cobblemon-style fantasy creatures (`creature`)
  - 65 MC Dungeons monsters & bosses (`mob`)
  - 65 Wearable character armor sets (`armor`, 32 BB humanoid scale)
  - 65 Classic weapons, shields & staves (`weapon`)
  - 65 Interactive dungeon furniture & architectural props (`prop` / `landmark`)

Every prompt enforces:
  - Route B `mc3d_craft.py` v2.2 (`ppu` in 2.1–2.6, hero `set_chart` / `plane`, 0 Z-fighting, 1.0 SAT OBB)
  - 50/50 split between `albedo_only` and `labpbr_6ch`
  - ZERO overlap with `blind_exam_10.jsonl`, `blind_spatial_exam.jsonl`, Wave-2 31 assets, or SFT val holdouts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from scrubber import find_leaks  # noqa: E402

WAVE2_SLUGS = {
    "frost_owlkin", "coral_seahorse", "pebble_pangolin", "lantern_moth", "dewdrop_axolotl",
    "thunder_lynx", "spore_capybara", "starlight_stag", "sand_jerboa", "obsidian_sentinel",
    "bog_necromancer", "clockwork_beetle_juggernaut", "crypt_wraith_knight", "fungal_brute",
    "cinder_hound_alpha", "crystal_mimic_boss", "paladin_sunplate_armor", "shadow_rogue_cloak_armor",
    "frostbite_shaman_armor", "runesmith_forge_armor", "astral_mage_robe_armor", "sunforged_tower_shield",
    "thornwood_greatbow", "arcane_hourglass_staff", "twin_obsidian_daggers", "stormcaller_warhammer",
    "alchemist_brewing_bench", "runic_waystone_obelisk", "dungeon_portcullis_arch",
    "enchanted_lectern_orrery", "tavern_hearth_cauldron",
}

# Rich curated concept banks (65 unique concepts per category = 325 total!)
CREATURE_CONCEPTS = [
    ("glacier_stoat", "冰川雪貂", "修长灵活四足体型、蓝白冷暖色相偏移绒毛、大眼高光眉骨、蓬松冰晶尾尖（硬透冰刺薄片），嗅探与弓背跳跃循环"),
    ("ember_newt", "余烬火蝾螈", "低矮伏地四足躯干、背脊三簇琥珀发光火腺、圆润大眼与微笑短吻、长尾末端火焰薄片，爬行与甩尾循环"),
    ("meadow_jackalope", "草甸角兔", "敏捷后肢与竖直大耳、额顶分叉嫩枝小角（硬透草叶薄片）、暖棕毛色与奶油胸毛、短圆绒尾，竖耳警觉与原地微跳循环"),
    ("tide_otterling", "潮汐海獭幼兽", "圆润流线型水栖躯干、腹前怀抱多面斜切发光海贝、胡须与立耳、宽桨尾，仰浮摇摆与拍贝壳循环"),
    ("copper_scarab_pet", "赤铜圣甲幼虫", "多面斜切穹顶铜壳（禁阶梯堆砌）、可掀开半透鞘翅与发光腹节、六只对称弧形步足与弯角，展翅与步态循环"),
    ("cloud_puffin", "云羽海鹦", "胖圆企鹅式双足躯干、鲜艳斜切三色鸟喙、可折叠厚翼与硬透尾羽薄片、大眼高光，左右摇摆与展翼循环"),
    ("quartz_gecko", "石英壁虎", "贴地四足与宽趾吸盘、背部六边形斜切水晶背鳞、大眼垂直瞳孔（1px 眼神光）、断续发光长尾，抬头吐信与摆尾循环"),
    ("willow_fawnling", "柳芽幼鹿", "纤细四足与踏地小蹄、肩颈垂落硬透柳叶丝带、温柔杏仁大眼、白斑背毛，低头啃草与摇耳循环"),
    ("cinder_hedgehog", "炭刺豪猪", "滚圆厚实躯干、背部放射状斜切炭红尖刺（非杂乱随机）、粉棕鼻尖与豆眼、四只短爪，蜷缩微震与探头循环"),
    ("aurora_jellysprite", "极光水母灵", "半透明斜切八瓣伞盖、内部悬垂发光核、六条分层硬透飘带触须（底部落地支撑点 `min_y==0`），呼吸起伏与触须摆动循环"),
    ("amber_ferret", "琥珀长尾鼬", "修长 S 形柔性脊椎分节、琥珀颈毛围领、尖耳与机警大眼、蓬松双色长尾，探身张望与绕尾循环"),
    ("moss_froglet", "青苔树蛙", "宽大蹲坐后腿与三趾蹼爪、背覆层叠青苔与两朵硬透小花、鼓胀喉囊与金色大眼，鼓喉鸣叫与微蹲蓄力循环"),
    ("storm_kestrel", "雷羽红隼", "收束流线猛禽躯干、锐利斜切钩喙、双层折叠翼与硬透雷纹飞羽、利爪抓握石座，偏头瞄准与半展双翼循环"),
    ("honey_bumblebear", "蜜蜂绒熊幼崽", "敦实圆润四足幼熊、黄黑暖调色相偏移绒毛、背部两片硬透透明小蜂翼、憨厚圆耳与吻部，摇摆踏步与振翅循环"),
    ("lunar_chinchilla", "月影龙猫", "超大圆扇形双耳、蓬松圆团身躯与月银渐层毛簇、星纹额标、卷曲大绒尾，抱爪轻颤与抖耳循环"),
    ("basalt_armadillo", "玄武岩犰狳", "五段弧形斜切岩甲带、金属质感甲缝暗槽、尖吻与小圆耳、粗壮掘土前爪，点头刨地与甲片微张循环"),
    ("nectar_hummingbird", "花蜜蜂鸟灵", "小巧菱形胸腹、细长直喙、高频硬透薄片双翼、悬停花枝底座连通 `min_y==0`，高频振翼与点喙循环"),
    ("frost_seal_pup", "霜绒海豹幼仔", "饱满水滴形流线躯干、前鳍肢撑地与双叶后尾鳍、雪白厚绒毛配冰蓝接触影、黑亮大圆眼，拍鳍与扭身循环"),
    ("breeze_dragonet", "微风雏龙", "纤巧四足幼龙、背生一对硬透薄片风翼、头顶后掠双短角、下颌绒须与长尾叶尖，振翼抬头与摆尾循环"),
    ("sun_chameleon", "暖阳变色龙", "高拱脊冠与锥形眼眶（大眼高光）、钳状双趾抓握树枝底座、螺旋卷尾、七阶暖绿橙色簇，转动头部与卷尾微摆循环"),
    ("pebble_crabkin", "鹅卵石寄居蟹", "顶部背负多面斜切苔石壳、左右不对称圆润双钳、四对步足实叠接地、探出双柄大眼，举钳摇摆与横移步态循环"),
    ("velvet_batling", "绒耳小蝠", "蓬松紫褐绒毛身躯、宽大硬透锯齿膜翼、超大折叠尖耳与俏皮虎牙、爪扣小树枝底座，扇翼与倒挂微晃循环"),
    ("orchid_mantis_pet", "兰花螳螂幼灵", "优雅纤细前胸、花瓣状硬透宽叶前肢与腿饰、大复眼与双触须、粉白暖色调色簇，挥镰与触须轻摆循环"),
    ("magma_salamander", "熔岩巨鲵", "厚重宽头四足两栖体、背脊裂隙发光岩浆槽（1px 暗壕）、粗短强力尾、三趾宽掌，呼吸膨胀与缓慢迈步循环"),
    ("silver_foxkit", "银雪幼狐", "优雅修长四足、尖长双耳与雪白颊毛簇、冷蓝与暖灰对比色簇、三条蓬松分叉尾巴，摇尾与倾头警觉循环"),
    ("reed_heron_chick", "芦苇鹭雏", "细长双腿与三趾抓地、修长弯曲颈项、羽冠硬透细羽与尖长啄喙、收拢双翼，点水啄食与理羽循环"),
    ("acorn_squirrel", "橡果松鼠灵", "灵巧蹲坐身躯、前爪抱持发光小橡果、尖耳簇毛、比身体还大的弧形蓬松卷尾，啃果与抖尾循环"),
    ("obsidian_crow", "黑曜乌鸦使魔", "酷感深蓝黑冷光羽衣、金属光泽锐喙与胸口黄铜小徽章、硬透分叉尾羽、利爪踏石，偏头呱叫与拍翅循环"),
    ("crystal_snail", "晶壳蜗牛", "螺旋多面斜切晶簇背壳（非梯田块）、柔软躯体配四根触角与大眼、背壳内发光星点，伸缩触角与缓慢前移循环"),
    ("bramble_boarlet", "荆棘小野猪", "结实低重心四足、翘起象牙小獠牙、背部硬透荆棘藤叶背鬃、短尾摇摆，拱地与甩头循环"),
    ("star_axolotl_flyer", "星翼六角龙", "漂浮修长躯干（尾尖连通底座）、六片硬透星斑羽鳃、透明感尾鳍与微笑宽吻、大眼高光，游动波浪与摆鳃循环"),
    ("cinnamon_redpanda", "肉桂小熊猫", "蓬松圆脸与白边圆耳、深褐四肢与暖红棕背毛、粗大环纹长尾、前爪微抬，站立挥爪与摆尾循环"),
    ("jade_cicada_spirit", "翠玉蝉灵", "雕刻感玉绿斜切胸背甲、双对硬透脉络金边蝉翼、宝石红复眼、六足抱枝，振翅共鸣与微倾循环"),
    ("dune_fennec", "沙丘耳廓狐", "标志性超大三角形双耳、纤巧沙金毛色四足、蓬松尖尾与灵动大眼、颈挂小蓝布巾，抖耳听风与摇尾循环"),
    ("cobalt_kingfisher", "钴蓝翠鸟", "饱和钴蓝与暖橘胸腹撞色、修长直喙、紧凑水滴体态与硬透短尾羽，俯冲蓄力与点头循环"),
    ("thistle_porcupine", "蓟花小豪猪", "圆润灰棕身躯、背部斜切紫尖蓟刺与硬透小紫花、圆润鼻头与短爪，摇刺与左右张望循环"),
    ("driftwood_turtle", "浮木背龟", "八边形斜切老木纹穹顶龟壳、背上长出硬透小苔藓芽、粗短四足三爪与温和探头，伸颈与四足慢爬循环"),
    ("frost_penguin_chick", "冰绒企鹅雏", "圆滚滚蓝灰羽绒体、短小可拍打双鳍、鹅黄小喙与大眼、橙色双蹼脚，左右摇摆走路与拍鳍循环"),
    ("spark_lynx_cub", "火花猞猁幼崽", "修长前腿与耳尖黑色毛簇（硬透薄片）、金色电纹颊毛、大爪垫与短粗尾，伏低蓄势与甩耳循环"),
    ("lotus_carp_spirit", "莲韵锦鲤灵", "流线弧形鱼身（尾鳍连通水波石座）、红白金三色手绘鳞斑、宽大硬透纱质胸鳍与双叶尾鳍、长触须，游弋 S 形摆尾循环"),
    ("ash_moth_larva", "灰烬灯蛾幼体", "五节饱满肉虫分节、每节带一对发光琥珀气孔与短绒刺、圆润萌系头壳与大眼，拱背蠕动与抬头循环"),
    ("granite_badger", "花岗岩穴獾", "宽厚低矮四足体、白眉黑眼面纹、背覆斜切浅灰岩板、强壮挖掘前爪，刨土与摇头循环"),
    ("saffron_cockatiel", "藏红花玄凤鹦鹉", "标志性竖起硬透羽冠、颊部橙红腮斑、修长收拢双翼与长尾羽、爪扣栖木，点头抖冠与展翅循环"),
    ("plum_tanuki", "梅韵狸猫", "圆鼓鼓肚皮与暖褐毛色、深色眼罩花纹、背系硬透大荷叶斗篷、蓬松大尾巴，拍肚摇摆与抖尾循环"),
    ("glimmer_firefly_bug", "微光大萤火虫", "圆润深靛甲壳、半掀硬透薄翅、饱满发光黄绿尾灯（暗壕隔离）、大眼与羽状触角，振翅与尾灯微摆循环"),
    ("pine_marten_scout", "松林貂斥候", "矫健细长躯干、奶油喉斑、尖耳大眼、腰系微型皮革小包与蓬松长尾，探身观察与甩尾循环"),
    ("coral_puffer", "珊瑚河豚灵", "圆润斜切多面鼓胀身躯、均匀斜切小刺与暖橙粉条纹、大圆眼与小巧硬透胸鳍，鼓气微涨与摆鳍循环"),
    ("slate_gargoyle_pup", "板岩小石像鬼", "紧凑蹲坐石雕幼兽、尖耳短角、折叠蝙蝠石翼、青灰板岩冷暗暖亮色簇，歪头警戒与展翼循环"),
    ("honeycomb_bee_pet", "蜂巢胖蜜蜂", "敦实圆滚分段躯干、暖金黑褐条纹手绘簇、双片硬透半透感翅脉、绒毛颈领与小触角，悬停微晃与振翅循环"),
    ("mist_crane_chick", "云雾丹顶雏", "优雅细腿与修长颈部、头顶绯红羽冠斑、雪白收翼配墨黑飞羽边，迈步与展翼点头循环"),
    ("copper_mole_miner", "赤铜矿鼹鼠", "圆胖地下潜行体、头戴带发光晶灯的黄铜矿帽、宽大铲形前爪、粉红尖鼻，挥爪刨掘与摇头循环"),
    ("mint_slime_cat", "薄荷果冻猫", "Q 弹斜切圆润猫躯、尖耳与微笑猫嘴、背部半浮硬透薄荷叶、卷曲发光尾，弹性微压与摇尾循环"),
    ("cinder_peacock", "余烬火孔雀", "高雅长颈与头顶羽冠、身后展开多层硬透火焰眼斑尾屏（非实心铁板）、赤金与靛青撞色，抖屏与昂首循环"),
    ("lichen_sloth", "地衣树懒", "慵懒四肢长爪抱住苔木树干、圆脸微笑眼纹、背毛覆满青绿地衣色簇，缓慢抬头与挥爪循环"),
    ("obsidian_beetle_pup", "黑曜犀牛甲虫", "圆润厚重黑曜甲壳、前端威风 Y 型斜切独角、蓝紫微光腹缝、六足稳固抓地，顶角蓄力与踏步循环"),
    ("sunpetal_duckling", "阳瓣小鸭灵", "圆润鹅黄绒毛躯干、颈围一圈硬透花瓣领、橘红扁喙与大眼、橙色双蹼，摇尾迈步与拍小翅循环"),
    ("frost_weasel_knight", "霜刃白鼬", "直立敏捷身躯、雪白绒毛配冰蓝围巾（硬透尾端）、背负冰晶短匕、机敏大眼，摆尾警戒与抱胸循环"),
    ("amber_scorpion_pet", "琥珀小蝎灵", "透明暖橙琥珀质感分节身躯、高翘弧形晶尾、对称双小钳与八只细步足，翘尾摆动与夹钳循环"),
    ("clover_lambkin", "三叶草小羊", "蓬松云朵感多块斜切羊毛体、下垂软耳与黑亮萌眼、颈挂小铜铃与硬透三叶草，摇铃点头与小跳循环"),
    ("storm_eel_drake", "雷电鳗龙", "波浪形修长龙鳗躯干（两处支撑点着地）、背脊电蓝硬透鳍帆、双胡须与发光眼眸，S 形摆动与昂头循环"),
    ("birch_owl_fledgling", "桦木小猫头鹰", "白黑桦树皮斑纹羽衣、圆盘大脸与金黄大眼、两侧耳羽簇、小巧爪子抓紧圆木，180° 偏头与眨耳循环"),
    ("ruby_pangolin_cub", "红玉小穿山甲", "圆润红棕斜切鳞甲、大眼与尖长吻、粗壮前爪与厚鳞长尾，探嗅与卷尾摆动循环"),
    ("seafoam_hippocamp", "海沫海马兽", "昂首骏马头配珊瑚鬃毛（硬透薄片）、卷曲长鱼尾支撑底座、薄荷青与珍珠白高雅色簇，昂首与摆鳍循环"),
    ("ochre_meerkat", "赭石狐獴哨兵", "直立细长躯干、黑眼圈与尖鼻、两前爪搭腹、修长尾支撑三点站立，左右快速巡视循环"),
    ("lantern_koala", "提灯考拉灵", "灰蓝绒毛圆耳身躯、四爪抱紧古木柱、手旁挂一盏微型暖光符文灯，打盹微晃与抱木循环"),
]

MOB_CONCEPTS = [
    ("ironclad_skeleton_guard", "铁甲骷髅卫兵", "瘦削肋骨骨架配厚重破损锻铁肩胸甲、斜切裂口头盔、右手残缺铁剑左手木圆盾、发光幽蓝眼窝，警戒步态与举盾循环"),
    ("cinder_magma_brute", "余烬熔岩巨怪", "宽肩窄腰倒三角巨兽体态、黑曜岩臂铠配深凹发光熔岩裂隙（1px 暗壕）、不对称巨右拳、双角怒眉，捶胸与重步循环"),
    ("swamp_spore_shaman", "沼泽孢子萨满", "佝偻身躯披覆硬透破损苔袍、木雕图腾面具、左手提毒孢法杖、背部鼓胀发光毒菌囊，摇杖施法与晃身循环"),
    ("frostbound_draugr", "寒霜尸鬼战士", "青灰冻土皮肤与霜白胡须、残破维京圆盾与战斧、肩插冰凌斜切块、冰蓝发光双眼，挥斧蓄力与步态循环"),
    ("clockwork_turret_walker", "发条炮台步行机", "四足机械蜘蛛底盘、顶部旋转黄铜八角炮塔与单管重炮、背后齿轮箱与发光锅炉核心，炮塔巡视与迈步循环"),
    ("void_stalker_hound", "虚空潜行猎犬", "精瘦弓背四足掠食者、深紫黑骨甲配品红发光肋缝、无眼裂口尖颚、刃状长尾，伏低潜行与扑咬循环"),
    ("sandstone_scarab_golem", "砂岩圣甲傀儡", "厚重古埃及风砂岩躯干、胸口嵌入青金石与黄金太阳纹章、双臂巨盾状岩拳、背部斜切甲壳，重步与合拳循环"),
    ("plague_crow_doctor", "瘟疫乌鸦术士", "修长黑色风衣轮廓与硬透撕裂下摆、经典长鸟嘴面具与宽檐帽、手提发光翠绿药炉提灯，晃灯巡游与点头循环"),
    ("abyssal_anchor_drowned", "深渊锚锤溺尸", "海藻与藤壶覆盖的厚重躯干、右肩扛巨型锈铁船锚、头戴破损潜水铜盔（发光目镜），拖锚迈步与重砸循环"),
    ("amber_spider_matriarch", "琥珀织网蛛母", "硕大斜切琥珀色腹部（内嵌发光卵纹）、八只分节锐利步足实叠接地、六枚发光复眼与毒螯，步足交替与抬螯循环"),
    ("runic_armor_phantom", "符文空甲幽魂", "空心悬浮感锻铁胸甲与战盔（内部暗影芯柱连通）、发光冰蓝符文铭文、双持巨刃，飘浮微晃与挥斩循环"),
    ("briar_treant_warden", "荆棘树人守卫", "粗壮扭曲树干躯干、不对称粗木巨臂与硬透荆棘藤叶冠、胸腔树洞藏暖琥珀心核，重踏与摆臂循环"),
    ("obsidian_gargoyle_boss", "黑曜石像鬼领主", "魁梧恶魔双角与蝠翼（硬透翼膜破口）、全身冷灰黑曜雕纹、双爪握持裂地重戟，振翼咆哮与待机循环"),
    ("copper_furnace_mimic", "铜炉拟态怪", "铸铁冶炼炉外壳掀开化为锯齿血盆大口、炉膛内部烈焰核（暗壕隔离）、四条粗短铁腿，张口喷火与蹦跳循环"),
    ("crimson_cultist_acolyte", "绯红教团祭司", "高耸尖顶兜帽与硬透红黑金边长袍、面部金属假面、双手捧发光血晶魔典，诵经漂浮与翻书循环"),
    ("crystal_scorpion_warden", "紫晶巨蝎守卫", "厚重紫晶与深岩拼合体、双巨钳带锯齿刃边、高拱五节结晶毒尾、六只稳健岩足，挥钳与毒尾前刺循环"),
    ("storm_elemental_djinn", "风暴元素魔灵", "旋风锥形底座连通上身锻铜护臂与胸环、双肩雷云斜切块、发光青白雷目，旋身蓄力与双臂托雷循环"),
    ("bone_chariot_stalker", "白骨猎杀者", "四足骨兽下盘配双刃螳螂骨臂、头骨双角与脊椎骨刺、冷暖象牙色相偏移手绘骨质，疾跑与双刃交错循环"),
    ("moss_troll_berserker", "苔原巨魔狂战士", "宽厚驼背体型、肩生青苔与硬透小灌木、单手拖巨型石棒、獠牙下颚，砸地蓄力与呼吸循环"),
    ("molten_slime_king", "熔岩史莱姆王", "多层斜切黑曜硬壳半包发光岩浆体、头顶斜戴残破鎏金王冠、底座熔岩飞溅块，弹跳压扁与王冠微晃循环"),
    ("ice_wraith_reaper", "寒冰幽魂死神", "瘦长飘逸冰蓝破烂斗篷（硬透下摆）、冰晶骷髅面、双手握持月牙寒冰巨镰，漂浮滑行与横斩循环"),
    ("basalt_ram_charger", "玄武岩冲锋公羊", "粗壮四足与厚重肩铠、一对巨大螺旋黑曜羊角（非平滑弯管）、鼻喷赤红火星槽，低头蓄力冲撞循环"),
    ("alchemical_homunculus", "炼金玻璃罐魔像", "锻铁框架保护中心发光翡翠药液核心、粗大黄铜管道接双机械拳、玻璃目镜面罩，步态与双拳撞击循环"),
    ("graveyard_bell_keeper", "墓园敲钟守墓人", "高大驼背长袍身形、右肩背负巨型裂纹青铜古钟、左手持铁锤与魂火提灯，举锤敲钟与迈步循环"),
    ("dusk_moth_horror", "暮光巨蛾妖", "厚绒毛胸腹配四片巨大硬透骷髅眼斑蛾翼、羽状大触须、六只细长黑爪，振翼悬停与俯扑循环"),
    ("rust_knight_juggernaut", "锈铁无畏重骑", "极厚多层斜切铆钉重甲、桶形十字缝头盔、右手巨型链锤左手塔盾，重步踏击与举盾循环"),
    ("emerald_serpent_guardian", "翡翠遗迹蛇卫", "盘绕石基座的高昂蛇身、头生金饰羽冠、颈部展开硬透眼镜蛇兜帽、吐信双獠牙，昂首摇摆与扑咬循环"),
    ("sulfur_imp_bomber", "硫磺炸弹小恶魔", "矮小狡黠恶魔体态、双尖角与蝠耳、双手高举燃烧导火索铁炸弹、尖尾，蹦跳助跑与抛掷循环"),
    ("glacier_yeti_brawler", "冰川雪怪拳手", "宽厚雪白厚毛双臂、冰蓝皮肤面庞与怒眉、双腕套冰岩重拳套，砸地与双拳互击循环"),
    ("clockwork_owl_sentinel", "发条机械枭卫", "锐利黄铜与黑铁拼装猫头鹰、旋转齿轮胸口与发光红玉目镜、可展开刃羽双翼，180° 扫描与展翼循环"),
    ("fungal_spore_cannon", "毒菌炮手怪", "粗壮四根菌根足支撑倾斜巨伞菌炮筒、炮口发光毒绿孢子核、侧面小菌群装饰，蓄力后坐与微晃循环"),
    ("ashen_executioner", "灰烬刽子手", "高大肌肉轮廓配皮围裙与铁链肩挂、蒙面铁笼头罩、双持宽刃斩首巨斧，拖斧步态与高举重劈循环"),
    ("quartz_hound_packleader", "石英晶背狼王", "矫健狼形身躯、颈背丛生锐利斜切粉白晶簇、发光冰目、蓬松硬毛尾，仰头嚎叫与疾步循环"),
    ("sunken_coral_colossus", "沉海珊瑚巨像", "不对称巨型珊瑚左臂与破船木右臂、胸嵌发光海渊核心、藤壶青苔遍布，重踏与摆臂循环"),
    ("shadow_puppet_assassin", "影偶刺客", "修长黑色木偶关节躯体、十字木架背饰与硬透暗影丝带、双持紫焰短刃、白色裂纹面具，疾闪与交叉斩循环"),
    ("gilded_pharaoh_mummy", "鎏金法老木乃伊", "绷带交错手绘纹理躯干、蓝金条纹头冠与胡须、胸口圣甲虫护符、手握连枷与权杖，蹒跚迈步与施法循环"),
    ("thunder_boar_behemoth", "雷霆巨彘妖兽", "巨型四足战猪、双对弯曲巨獠牙、背脊镶嵌导电黄铜柱与发光电弧槽，刨蹄蓄力与顶撞循环"),
    ("mire_toad_monarch", "泥沼蟾蜍王", "肥硕低趴巨蟾、头戴锈铁荆棘小冠、鼓胀发光毒囊与宽大巨口、背生苔藓疣块，鼓腮与猛扑循环"),
    ("arcane_eye_construct", "奥术魔眼构装体", "三层互锁旋转黄铜符文环包裹中心发光巨眼（底座能量柱连通 `min_y==0`），外环逆向旋转循环"),
    ("ironwood_stag_fiend", "铁木魔鹿", "枯木骨骼感修长四足、巨大枯枝鹿角挂硬透幽灵灯笼、胸口肋骨内藏发光魂火，昂首踏步与甩角循环"),
    ("blight_rat_alchemist", "疫鼠炼金怪", "弓背巨鼠体态、背负玻璃药液大罐与铜管、戴护目镜、手持滴液玻璃瓶、长鳞尾，摇瓶与溜步循环"),
    ("magma_crab_juggernaut", "熔岩巨蟹霸主", "厚重黑曜裂纹背甲、双巨型熔岩破城钳、六只尖刺步足、发光火山口背脊，举钳砸地与横移循环"),
    ("spectral_banner_bearer", "幽灵战旗骑兵", "残破黑铁半身甲、高举硬透破损发光战旗长杆、腰悬长剑、披风飘动，挥旗鼓舞与巡游循环"),
    ("obsidian_centipede_head", "黑曜百足虫魔", "六节拱起黑曜甲壳体（多足接地）、前端巨大毒颚与发光复眼、节间赤红发光缝，波浪爬行与咬合循环"),
    ("frost_knight_lancer", "寒霜长枪骑士", "蓝钢重甲与冰晶羽饰头盔、手持长冰晶骑枪与尖头盾、背部硬透霜蓝披风，挺枪突刺与警戒循环"),
    ("amber_wasp_queen", "琥珀蜂后怪", "修长黄黑铠甲胸腹、四片硬透金脉大翅、锋利尾刺、六足抓握蜂巢石座，振翅与翘尾蜇刺循环"),
    ("dungeon_cage_brute", "囚笼巨魔", "魁梧石肤怪兽、头部与肩部套着破损锻铁囚笼、手拖断铁链与巨锤，甩链与重击循环"),
    ("void_book_mimic", "虚空魔典怪", "巨型皮革镶铜古书张开露出利齿与紫光眼睛、书页化作硬透翅膀扑动，合口啃咬与扇页循环"),
    ("terracotta_spearman", "陶俑长矛卫", "古朴陶土与青铜铠甲武士、方正坚毅面雕、双手斜持青铜长矛、肩甲层叠，踏步刺矛循环"),
    ("cinder_bat_baron", "余烬蝠王", "高大吸血鬼蝠人轮廓、宽大焦黑带火边硬透翼膜、锐利双耳与赤瞳、红黑领口，张翼威慑与掠击循环"),
    ("deepstone_drill_golem", "深岩钻头傀儡", "粗壮黑铁机身、右臂为多面斜切旋转钻头、左臂重钳、头顶黄色警告晶灯，钻头旋转与重步循环"),
    ("witch_cauldron_walker", "女巫魔锅步行怪", "四条木枝脚撑起冒泡黑铁大魔锅、锅内翠绿发光毒液与浮骨、木勺自行搅拌，蹦跳与搅锅循环"),
    ("jade_lion_guardian", "翡翠镇墓石狮", "威严蹲坐东方石狮轮廓、卷云鬃毛块面雕塑、脚踩绣球、青玉冷暖色簇，张口低吼与摇首循环"),
    ("thorn_knight_warden", "荆棘守墓骑士", "暗绿锈铁铠甲缠绕硬透荆棘玫瑰藤、无面铁盔、双持荆棘巨剑，拔剑戒备与重斩循环"),
    ("scarlet_oni_samurai", "赤鬼武士", "魁梧红肤双角恶鬼、层叠漆红大铠与兜帽前立、手扛带钉铁金碎棒，挥棒横扫与踏步循环"),
    ("crystal_golem_archer", "晶簇弓箭傀儡", "轻盈石晶拼合躯干、肩扛大型结晶弩机、发光蓝晶箭槽与单眼头盔，拉弦瞄准与发射循环"),
    ("bog_alligator_brute", "泥沼鳄鱼巨汉", "直立厚重鳄鱼人、锯齿背脊与粗长鳄尾、手提木质船桨大棒、皮革护腕，甩尾与挥棒循环"),
    ("clockwork_jester", "发条小丑偶", "瘦长红蓝格菱纹木偶、双铃铛尖帽、机械弹簧腰与双弯匕，滑稽摇摆与挥匕循环"),
    ("glacier_mammoth_bull", "冰原猛犸巨兽", "雄伟拱背长毛巨象、巨型弯曲斜切象牙、粗壮四柱腿、冰晶覆背，甩鼻踏地与摇头循环"),
    ("soul_lantern_wraith", "魂灯怨灵", "缠绕锁链的幽蓝半身灵体（锁链落地支撑）、胸腔铁笼内囚发光魂火、利爪长臂，晃笼与爪击循环"),
    ("bronze_minotaur_guard", "青铜牛头迷宫卫", "雄壮牛首人身、宽大青铜鼻环与双弯角、厚重皮裙与双刃青铜巨斧，喷气踏蹄与劈砍循环"),
    ("prism_crystal_hydra_head", "棱晶三头幼龙", "厚实晶岩躯干分出三条错落龙颈与尖吻、三色微光核心、四足稳立，三头交替低吼循环"),
    ("ash_crow_scarecrow", "灰烬乌鸦稻草人", "木架底座与破布麻袋躯干、南瓜裂口发光灯头、硬透稻草袖穗与肩栖小乌鸦，摇晃与挥臂循环"),
    ("runic_anvil_golem", "符文铁砧傀儡", "倒梯形铁砧状宽厚上身、双臂为铸铁锤头、胸口烧红符文烙印，双锤捶地与重步循环"),
    ("abyss_nautilus_knight", "深海鹦鹉螺骑士", "背负巨型斜切螺旋螺壳盾、手持珊瑚三叉戟、甲壳头盔与发光蓝目，挺戟与护盾循环"),
]

ARMOR_CONCEPTS = [
    ("vanguard_steel_plate", "先锋精钢板甲套", "32 BB 标准人形分层：斜切面甲头盔、双层重叠精钢肩甲、胸甲浮雕棱线、厚革腰带扣与护腿，预留肩肘髋活动净空"),
    ("verdant_druid_vestments", "苍翠德鲁伊法衣套", "木雕鹿角头环、肩覆硬透橡叶披肩、深绿麻布长衫配皮革药囊腰带、藤缠护腕，纯手绘 7 阶色簇"),
    ("ember_knight_cuirass", "余烬骑士重铠套", "黑铁锻造胸肩甲配 1px 暗壕发光熔岩纹路、红羽硬透盔饰、铆钉护臂与铁靴"),
    ("arctic_explorer_parka", "极地探险家厚裘套", "厚毛领防风兜帽、双层绗缝皮革大衣、黄铜扣具斜背带、毛边长靴，纯手绘暖棕冰蓝对比"),
    ("clockwork_artificer_rig", "发条工匠护具套", "黄铜护目镜帽、单侧机械齿轮左肩甲、多口袋工具围裙、皮革手套与铜护膝"),
    ("shadow_hunter_trench", "暗影猎人长风衣套", "宽檐猎帽与半面围巾、立领深靛皮风衣（硬透下摆开衩）、交叉弹袋胸带、银扣护腕"),
    ("royal_sentinel_gilded", "皇家禁卫鎏金甲套", "高耸金饰盔顶、蓝钢配 Antique Gold 浮雕胸甲、红色硬透短披风、精致护胫"),
    ("swamp_alchemist_coat", "沼泽炼金师大衣套", "防毒鸟嘴半面罩帽、墨绿油布斗篷、腰挂双发光药瓶架（暗壕隔离）、厚胶手套"),
    ("dragonbone_barbarian", "龙骨狂战重装套", "双角兽骨头盔、巨型不对称肩骨甲、厚兽皮胸带与腰甲、骨刺护腕，去 AI 骨质色簇"),
    ("celestial_cleric_raiment", "星穹牧师圣袍套", "鎏金日轮冠冕、洁白与深蓝金边圣披肩（硬透垂带）、胸口发光蓝晶圣徽、精致护臂"),
    ("iron_miner_exosuit", "黑铁矿工护工套", "带发光晶矿灯的铆钉安全盔、厚帆布肩背带与铁护肩、腰挂铁镐扣环、包头钢靴"),
    ("crimson_samurai_oyoroi", "绯红大铠武士套", "月牙前立武士兜、层叠漆红竹甲片胸肩甲、系带草摺裙甲、黑铁护手"),
    ("desert_nomad_scarf_gear", "沙海游牧轻甲套", "缠头防沙面巾与护目镜、硬透垂坠披巾、轻量铜片胸甲、宽布腰带与绑腿"),
    ("frost_valkyrie_mail", "寒霜女武神链板套", "双翼金属头盔、冰蓝冷钢鳞片胸肩甲、白色毛领、硬透冰蓝披风与银饰护腿"),
    ("obsidian_warlock_mantle", "黑曜术士法袍套", "尖角深紫黑曜冠帽、浮雕符文硬肩领、胸前发光紫晶吊坠（暗壕隔离）、撕裂感长袍下摆"),
    ("harbor_captain_coat", "潮汐港长海风衣套", "双角航海帽配黄铜徽章、藏青金扣双排扣大衣、单侧绳结肩章、皮质高筒海靴"),
    ("moss_guardian_barkmail", "苔林守卫树皮甲套", "古树皮斜切面甲与胸甲、肩生青苔与硬透小藤叶、藤编腰带、木纹护胫"),
    ("storm_dragoon_armor", "雷霆龙骑士轻板套", "流线后掠龙翼头盔、蓝银色斜切胸甲与雷纹徽章、不对称长盾左肩、锋利护膝"),
    ("crypt_warden_shroud", "地穴典狱长重袍套", "铁栅面罩兜帽、肩挂锻铁锁链、暗灰厚布长袍、腰悬铜钥匙串、铁包皮靴"),
    ("amber_bee_keeper_suit", "琥珀养蜂护具套", "宽檐纱网帽（斜切框架+网格像素画）、暖黄厚帆布护胸、皮革手套与腰间蜂蜡壶"),
    ("sun_paladin_crusader", "烈阳十字圣铠套", "平顶大铁盔带十字视缝、白底金边战袍罩板甲、双层厚肩甲、圣印腰扣"),
    ("jade_monk_vestments", "翠玉武僧练功套", "额带与珠串项链、青绿与米白交领劲装、厚布缠臂护腕、束脚布靴"),
    ("volcanic_smith_apron", "火山锻匠隔热套", "翻折护目锻造面罩、单侧厚黑铁护肩、铆钉厚革长围裙配灼热符文扣、耐火重手套"),
    ("starlight_astrologer", "星光占星师斗篷套", "宽边尖顶星纹巫帽、深靛金星绣纹硬透斗篷、黄铜星盘胸针、修身护腕长靴"),
    ("thorn_ranger_leathers", "荆棘游侠轻皮套", "深绿兜帽配硬透叶边、斜切鞣革胸护与护臂、背负箭筒支架、森林迷彩系绑腿"),
    ("bone_necromancer_regalia", "骸骨死灵法装套", "肋骨造型胸甲框架、兜帽下发光幽绿眼槽、破损硬透暗灰披风、骨环腰带"),
    ("copper_diver_rig", "深海铜盔潜水甲套", "经典螺栓球形黄铜头盔（发光蓝玻视窗）、厚帆布铅重胸背带、铜护肩与配重铁靴"),
    ("crystal_spellblade_mail", "晶刃魔剑士轻甲套", "单边晶簇装饰肩甲、银灰修身板甲配冰蓝魔力纹、硬透半身战裙、精致护手"),
    ("autumn_harvest_warden", "秋收守望者猎装套", "枫叶暖橙硬透披肩、深棕绗缝皮甲、黄铜树叶胸扣、厚实登山护腿与皮靴"),
    ("gilded_gladiator_harness", "鎏金角斗士战具套", "冠羽弧面角斗盔、单侧重型多叠层护臂与宽肩甲、交叉革胸带、金属护胫"),
    ("lunar_shinobi_garb", "月影忍者夜行套", "蒙面额护头巾、轻便深靛分块护胸、手里剑腰袋、硬透飘带围巾、分趾忍靴"),
    ("deepstone_dwarven_plate", "深岩矮人符文重甲", "矮壮宽肩 32 BB 重板甲、几何古符文浮雕胸甲与腰带、厚重方肩甲、铁钉重靴"),
    ("scarlet_inquisitor_coat", "绯红审判官长袍套", "高领暗红大衣、纯白硬透披肩与金丝圣徽、皮革封扣护胸、高筒扣带长靴"),
    ("briar_beastmaster_pelt", "荆棘驯兽师毛皮套", "狼首造型兜帽、厚实兽毛肩领、缝线粗革背心、兽牙腰饰与绑带护腿"),
    ("arcane_scribe_robes", "奥术书记官袍服套", "方形学者冠帽、深紫金边多层法衣、腰挂卷轴筒与墨水瓶、书扣胸带"),
    ("plague_ward_brigandine", "净疫钉甲外套", "暗铜铆钉布面钉甲、硬挺皮立领、双肩药草囊、护目镜挂颈、扣带厚靴"),
    ("coral_reef_guard_armor", "珊瑚礁卫贝甲套", "多层珍珠母贝斜切胸肩甲、海蓝布衬里、硬透海带披风、贝壳护腕与护胫"),
    ("twilight_archer_brigand", "暮光弓手轻甲套", "单侧高耸挡箭护肩、不对称护弓左臂甲、深紫褐鞣革胸甲、箭囊背带"),
    ("sand_guardian_lamellar", "流沙卫士札甲套", "暖金与青铜札片胸甲、头巾配额心蓝宝石、硬透飘动腰巾、凉鞋式护胫"),
    ("thunder_berserker_mail", "雷怒狂战锁板套", "双角锻铁战盔、交叉铁链胸甲配发光雷晶心核、粗犷毛边肩甲与重拳护手"),
    ("meadow_herbalist_apron", "草甸草药师行装套", "编织宽边草帽配硬透小花、浅亚麻衬衣与深褐皮革围裙、腰挂采药袋与小镰"),
    ("obsidian_templar_helm", "黑曜圣殿重铠套", "棱角锋利黑曜面盔、厚重菱形浮雕胸甲、暗壕隔离紫晶圣印、长摆铁裙甲"),
    ("wind_messenger_jerkin", "疾风信使轻装套", "风镜皮帽、轻量流线羽饰肩甲、青蓝硬透长围巾、斜背信筒与轻便快靴"),
    ("frost_giant_fur_plate", "霜巨毛皮铁铠套", "厚重灰白狼毛肩领、冷钢铆钉腹甲、冰晶腰扣、粗革裹腿与厚底雪靴"),
    ("golden_sun_priestess", "金阳祭司法衣套", "辐射状金阳头饰、暖白与赤金绣纹法袍、硬透垂坠袖摆、胸口琥珀日盘"),
    ("iron_clock_knight", "铁钟守卫重甲套", "圆拱青铜盔、齿轮边缘肩甲、厚重钟形护胸、机械发条背饰、铆钉重胫甲"),
    ("emerald_forest_knight", "翠林骑士板甲套", "叶形雕纹绿钢胸肩甲、藤蔓金饰边、硬透森林绿战披风、优雅护臂护腿"),
    ("ashen_pyromancer_wraps", "灰烬咒火师布装套", "焦边硬透灰褐长兜帽、交叉防火布带缠胸、腰挂余烬火种笼（暗壕隔离）、焦黑护腕"),
    ("silver_moon_paladin", "银月圣骑铠甲套", "新月盔冠、冷银抛光精钢胸甲配深蓝珐琅底、双肩月牙护盾、银扣战靴"),
    ("tinker_goggles_vest", "发明家工具马甲套", "多层可翻折黄铜护目镜、皮革多袋工程背心、右臂辅助铜架、便携电池背箱"),
    ("canyon_prospector_gear", "峡谷勘探者行头", "牛仔宽檐皮帽、红棕帆布护肩短披风、挂满矿石袋与指南针的宽腰带、绑腿靴"),
    ("mystic_lotus_garb", "玄莲修行装", "莲瓣发冠、青粉冷暖过渡分层宽袖法衫、硬透飘带、云纹护腕"),
    ("void_rift_raider_armor", "裂隙掠夺者重甲", "尖锐不对称黑铁肩刺、胸口品红裂隙能量核心（暗壕隔离）、厚革战裙、暗钢护腿"),
    ("bronze_hoplite_cuirass", "青铜重步兵胸铠", "高马鬃红羽头盔、解剖轮廓雕塑青铜胸甲、皮条战裙、青铜护胫"),
    ("lichen_scout_ghillie", "地衣斥候伪装套", "多层硬透青苔与落叶伪装斗篷、轻革护胸与护腕、暗色绑腿、低反光纯手绘 Albedo"),
    ("amber_paladin_vest", "琥珀圣卫半甲套", "锻铁与琥珀晶板镶嵌胸甲、金边肩甲、厚革腰带与半裙、稳固铁护胫"),
    ("glacier_mage_mantle", "冰川大法师披风套", "冰晶冠状高领、深蓝绒面镶白毛长袍、肩部悬空冰晶饰片（斜撑连通）、符文袖口"),
    ("crimson_buccaneer_vest", "绯红海盗轻装套", "羽毛三角帽、暗红镶金短马甲、宽斜肩火铳带、翻边皮高靴"),
    ("granite_warden_shell", "花岗岩守望石铠", "厚实切石板拼接胸肩甲、青苔嵌缝、硬透符文布腰带、重石护膝"),
    ("saffron_nomad_brigandine", "藏红游商钉甲套", "暖橙黄镶铜片轻钉甲、深褐头巾、腰系钱袋与水壶、软皮长靴"),
    ("soulfire_sentinel_plate", "魂火哨兵铠甲套", "暗蓝黑铁重甲、胸甲与双肩开槽嵌入发光幽蓝魂火（1–2px 暗壕隔离）、高领护颈"),
    ("birch_archer_tunic", "白桦林弓手劲装", "桦木纹皮革护肩、米白与墨绿分色猎装、硬透短斗篷、护指弓手套与绑腿"),
    ("copper_alchemist_apron", "赤铜炼金重装套", "铜框防溅面罩、重革耐酸围裙、左肩双药水导管、铆钉防滑长靴"),
    ("dusk_duelist_doublet", "暮光决斗者礼甲", "精致羽帽、不对称左肩斗篷与银丝修身胸甲、宽翻边手套、修长击剑长靴"),
    ("basalt_colossus_harness", "玄武巨力战铠套", "超厚分层黑岩肩胸块、锻铁束带固定、背后发光赤热散热槽、沉重铁护腿"),
]

WEAPON_CONCEPTS = [
    ("frostbite_halberd", "霜噬长戟", "宽月牙锻钢斧刃+顶刺矛尖+钩刺背钩、冰蓝发光符文槽（暗壕隔离）、皮缠橡木长杆与尾铁"),
    ("suncrest_kite_shield", "烈阳纹章鸢盾", "多层斜切钢边盾框、浮雕古金太阳徽记 `set_chart`、背面皮握带与臂环"),
    ("cinder_battleaxe", "余烬双刃战斧", "对称弧形厚重黑铁双斧刃、斧面灼热余烬符文槽（暗壕隔离）、黄铜喉箍与 `leather_wrap` 握柄"),
    ("moss_druid_crook", "青苔德鲁伊牧杖", "扭曲古橡木斜切拐头、杖头悬吊发光翡翠晶球（斜枝连通）、硬透青苔藤叶缠绕"),
    ("obsidian_katana_sheath", "黑曜太刀与刀鞘", "修长微弯薄刃（0.35 BB 真薄刃）、菱形黑曜镡护手、`leather_wrap` 菱格刀柄、镶铜木鞘"),
    ("runic_heavy_crossbow", "符文重型劲弩", "双层反曲钢弓臂、实木槽身与黄铜绞盘齿轮、弓槽内发光蓝晶箭矢、清晰扳机结构"),
    ("astral_spellbook_open", "星辉悬浮魔典", "厚重鎏金皮封面半展、多层纸页斜切堆叠、书页中心手绘古星阵 `set_chart`、漂浮发光蓝星核"),
    ("copper_flintlock_blunderbuss", "赤铜喇叭口火铳", "八角喇叭形黄铜枪管、精细扳机击锤机械件、胡桃木枪托配铆钉钢托底"),
    ("amber_glaive_polearm", "琥珀长刀", "宽阔上扬刀身、背脊黄铜锯齿、刀根琥珀宝石嵌座（暗壕隔离）、深褐皮缠长柄"),
    ("storm_buckler_shield", "雷纹小圆盾", "八边形多层斜切钢盾、中心凸起发光雷晶盾脐、边缘铆钉、背面实木握把"),
    ("bone_reaper_scythe", "骸骨收割巨镰", "大型弧形惨白巨骨镰刃、暗红布带缠绕接榫、弯曲木骨长杆、杆尾悬挂小魂火灯"),
    ("emerald_rapier_foil", "翡翠细剑", "极纤细菱形精钢剑刃（0.35 BB）、镂空笼形黄铜护手（留真实负空间孔洞）、绿晶剑首"),
    ("clockwork_wrench_mace", "发条重型扳手锤", "工业风重型黄铜扳手锤头、侧面外露啮合小齿轮、深蓝铁管柄与 `leather_wrap` 握把"),
    ("crystal_prism_wand", "棱晶三棱魔杖", "优雅纤细木银拼合杖身、顶端三爪铜托夹持发光多面紫晶、底部垂坠小晶穗"),
    ("iron_spiked_flail", "黑铁钉球链锤", "带 8 枚斜切尖刺的黑铁重球、三节互锁铁环短链（实叠连通 `obb==1.0`）、橡木护手长柄"),
    ("velvet_grimoire_chained", "锁链黑绒魔书", "暗紫厚革精装书体、锻铁包角与斜跨铁链锁扣、封面发光古符文 `set_chart`"),
    ("sand_scimitar_blade", "流沙弯刀", "优美大弧度薄弯刃、刀身镂空小孔与金丝花纹、弯钩黄铜护手、深红缠柄"),
    ("abyssal_trident_spear", "深渊三叉戟", "三股错落锋利青铜戟尖、中脊发光海蓝晶核（暗壕隔离）、珊瑚缠绕节杆"),
    ("forged_blacksmith_tongs_hammer", "锻匠巨型双头锤", "宽大方正锻钢锤面配倒角斜边、侧面烫印符文凹槽、黄铜加固颈套与木柄"),
    ("thorn_whip_sword", "荆棘节刃剑", "五段错齿分节黑铁剑身、节间青绿发光荆棘槽、护手盘绕硬透绿叶荆条"),
    ("glacier_lance_javelin", "冰川寒霜骑枪", "螺旋棱面冰晶长枪尖、宽大冷钢锥形护手盾盘、冰蓝流苏硬透枪缨"),
    ("gilded_censer_flail", "鎏金香炉法锤", "镂空八角黄铜球形香炉（内部可见发光炭火核）、短链连至雕花木柄"),
    ("shadow_kunai_pair", "暗影双苦无", "对称菱形薄刃黑钢苦无、尾部圆环与硬透深紫布带、刀面微光符文"),
    ("dwarven_runic_pickaxe", "矮人符文战镐", "一侧尖锐鹤嘴一侧宽凿刃、镐身几何符文槽（暗壕隔离）、加固橡木双箍长柄"),
    ("lantern_bell_crosier", "铃灯牧师权杖", "大弧形弯曲鎏金杖顶、下方悬吊八角发光小提灯与双小铃、深蓝布缠柄"),
    ("volcanic_obsidian_club", "黑曜石锯齿大棒", "木石复合扁平阿兹特克风重棒、两侧嵌入 10 枚锋利斜切黑曜石刃片、绳缠握柄"),
    ("phoenix_feather_fan", "火凤羽扇法器", "鎏金扇骨展开七片层次分明硬透火羽（暖红橙金 7 阶色簇）、扇柄坠流苏"),
    ("silver_moon_chakram", "银月环形刃", "八边形镂空环形薄钢刃（中心大负空间洞）、外缘四处锋利月牙刃、单侧皮握套"),
    ("bog_blowgun_totem", "沼泽图腾吹箭筒", "竹木节段长筒、筒口彩绘部落图腾木雕面具、侧面绑缚三支硬透羽尾毒镖"),
    ("runesmith_anvil_shield", "铁砧堡垒巨盾", "厚重阶梯倒角黑铁巨盾、上部观察窗孔洞、盾面发光熔炉符文 `set_chart`"),
    ("crimson_vampire_blade", "绯红血族长剑", "纤长暗红钢刃、蝙蝠双翼造型斜切护手、护手心嵌发光红宝石、黑革缠柄"),
    ("oak_druid_buckler", "古橡活木圆盾", "粗犷老橡木拼板圆盾、铁箍包边、盾面盘踞青苔与硬透小橡叶"),
    ("arcane_compass_astrolabe", "奥术浑仪法器", "双层交叉黄铜刻度环、中心悬置发光蓝星指针、雕花木质单手握柄"),
    ("thunder_tonfa_pair", "雷铁双拐", "L 型锻铁格斗双拐、前端发光电蓝撞击头（暗壕隔离）、防滑斜缠皮柄"),
    ("crystal_harp_bow", "晶弦竖琴长弓", "竖琴与反曲弓融合轮廓、鎏金弓框配晶蓝发光弓弦与符文音孔"),
    ("plague_censer_staff", "疫医毒雾法杖", "铁钩杖头挂六角铁笼玻璃药罐（翠绿发光液）、木杆绑皮革卷轴"),
    ("iron_bastard_sword", "黑铁手半长剑", "经典写实宽厚血槽直剑、简洁斜切直护手、长 `leather_wrap` 握柄与八角配重剑首"),
    ("coral_shell_hammer", "珊瑚巨螺战锤", "巨型多面斜切海螺壳锤头、藤壶与青铜箍加固、漂流木长柄"),
    ("lunar_crescent_glaive", "弦月长镰刀", "修长新月形银钢刃、刃背镂空星点、深靛布缠杆与银尾锥"),
    ("alchemist_mortar_mace", "炼金铜钵权杖", "顶部镂空黄铜药钵盛发光紫晶粉、钵下三层节环、皮缠短柄"),
    ("frost_crystal_greataxe", "寒晶裂冰巨斧", "不对称冰晶与冷钢融合巨斧、冰棱倒角发光核心、白毛领护箍与铁柄"),
    ("obsidian_tower_pavise", "黑曜狙击立盾", "大型落地矩形斜切黑曜盾、底部双铁钉撑脚、盾面黄铜铆钉与符文阵"),
    ("copper_repeating_pistol", "赤铜转轮手铳", "精细六发黄铜转轮弹巢、短八角枪管、雕花核桃木握把"),
    ("briar_thorn_spear", "荆棘长矛", "叶形宽钢矛头、矛颈缠绕硬透带刺绿藤、深褐橡木长杆与铁镦"),
    ("soulfire_execution_blade", "魂火断罪巨剑", "宽平断头刃型、剑脊贯通发光青蓝魂火槽（1–2px 暗壕）、厚铁环护手"),
    ("jade_dragon_halberd", "青玉盘龙戟", "青钢方天双耳月牙刃、黄铜龙纹箍、硬透绯红长穗、黑漆木长杆"),
    ("sandstone_relic_scepter", "砂岩太阳权杖", "顶部镂空黄金日轮环绕发光琥珀核心、阶梯青金石柄环、深木短柄"),
    ("mechanical_saw_cleaver", "发条锯齿大砍刀", "重工业锯齿钢刃、刀背连杆齿轮装饰、铜铆钉护手与粗革握把"),
    ("starlight_lantern_rod", "星光灯笼短杖", "雕花银框六面小星灯（内含发光金星核）、优雅弯曲短杖身"),
    ("granite_maul_breaker", "花岗岩破城巨槌", "巨大八角斜切花岗岩锤头、十字锻铁箍带锁紧、粗橡木长柄"),
    ("emerald_dagger_kukri", "翡翠反曲狗腿刀", "标志性前倾弯刃、翡翠绿晶嵌槽、黄铜护指与 `leather_wrap` 手柄"),
    ("void_scythe_halberd", "虚空裂隙镰戟", "双段不对称黑曜弯镰与顶刺、紫红发光能量刃缘（暗壕隔离）、暗钢长杆"),
    ("golden_bell_mace", "金钟仪式权锤", "六瓣莲花形古金锤头、每瓣带小透孔与红晶嵌饰、红木缠金柄"),
    ("arctic_harpoon_spear", "极地倒刺鱼叉", "双倒钩冷钢重叉头、绳索绕柄固定、骨质配重尾端"),
    ("lichen_totem_club", "地衣图腾木棒", "粗犷树瘤重棒、雕刻部落面孔 `set_chart`、青苔与硬透小菇附生"),
    ("royal_rapier_main_gauche", "皇家左手格挡匕", "宽三角护手格挡短剑、精致鎏金卷边、菱形薄刃与天鹅绒缠柄"),
    ("cinder_torch_club", "余烬火炬战棒", "铸铁镂空火篮顶部燃烧硬透烈焰与炭核、铁箍加固焦木重柄"),
    ("silver_mirror_shield", "银镜魔法小盾", "八角抛光冷银镜面、雕花古金外框、四个发光蓝晶角钉"),
    ("tinker_tesla_staff", "发条电弧线圈杖", "顶部双层铜绕线圈与金属球电极、蓝白发光电弧核心（暗壕隔离）、绝缘木柄"),
    ("crimson_war_banner_pike", "绯红战旗长枪", "锋利长钢枪尖下方悬挂硬透撕裂金边红战旗、枪杆配铜箍"),
    ("obsidian_knuckle_caestus", "黑曜重型拳套", "一对包覆手指的斜切黑曜铁拳套、指节嵌发光赤红符文、厚革腕带"),
    ("maple_longbow_recurve", "枫木长反曲弓", "暖红枫木与角片复合优雅弓臂、中央皮革握把、双端骨质弓梢"),
    ("deepstone_flanged_mace", "深岩六翼钉头锤", "六片锋利放射状锻铁锤翼（非臃肿方块）、顶部尖锥、黄铜颈环与皮柄"),
    ("astral_prism_glaive", "星棱晶刃长枪", "透明感蓝紫多面晶刃、银框镂空托座、深蓝布缠细长枪杆"),
    ("rust_cleaver_butcher", "锈铁屠夫巨剁刀", "宽大厚重单刃钢板剁刀、刀尖圆孔、铁链挂环与铆钉木柄"),
]

PROP_CONCEPTS = [
    ("dungeon_weapon_rack", "地牢兵器架", "厚橡木 A 字框架与铁包角、架上斜倚长剑/战斧/圆盾三件武器，稳固接地与微晃挂盾循环"),
    ("blacksmith_forge_anvil", "铁匠锻造火炉与铁砧台", "切石垒砌拱形煤炭火炉（真凹陷火膛+发光余烬炭堆）连带一侧黑铁铁砧与水淬桶，炭火呼吸循环"),
    ("potion_apothecary_shelf", "炼金药水架柜", "三层深橡木拱顶置物架、错落摆放 6 只红蓝绿发光玻璃药瓶与研钵，瓶盖微晃循环"),
    ("hanging_iron_brazier_stand", "锻铁悬吊火盆架", "弧形锻铁立柱支架、铁链悬吊镂空铁笼火盆（内含真凹陷炭火与硬透火舌），火盆轻摆循环"),
    ("ancient_stone_well", "古石地牢水井", "八边形切石井壁（真实中空深井腔）、双木柱与斜瓦小顶棚、木绞盘悬吊木水桶，绞盘缓转循环"),
    ("merchant_supply_crate_stack", "行商补给木箱堆", "三只错落叠放的铁箍橡木货箱、半开顶箱露出发光晶矿与布卷、侧挂提灯，灯笼微晃循环"),
    ("enchanted_rune_pedestal", "附魔符文石座", "三阶八角灰岩基座、四面刻 `set_chart` 古符文、顶部铜爪托举悬浮旋转蓝晶，晶核微转循环"),
    ("dungeon_iron_cage_gibbet", "地牢铁栅吊笼架", "粗重木铁绞架立柱、短铁链悬吊真实中空锻铁条笼、内部放一只发光幽灵提灯，铁笼轻晃循环"),
    ("library_scroll_desk", "档案馆卷轴书桌", "雕花橡木斜坡写字台、摊开羊皮卷轴与鹅毛笔墨水瓶、桌角立式黄铜烛台，烛焰微摆循环"),
    ("camp_supply_tent_mini", "营地行军帐篷", "双坡帆布木桩帐篷（内部真实中空阴影）、掀开帘门与硬透绳旗、门前摆木箱与灯，帘旗微飘循环"),
    ("stone_gargoyle_fountain", "石像鬼壁泉池", "半圆切石蓄水池（真实凹陷水面）、背板雕石像鬼口吐水柱、青苔点缀，水面微光循环"),
    ("clockwork_gear_console", "发条机械控制盘", "倾斜黄铜仪表台、三组外露咬合大齿轮、拉杆把手与发光压力表盘，齿轮缓转与拉杆微动循环"),
    ("graveyard_crypt_sarcophagus", "地穴石棺祭台", "厚重斜切灰岩棺身与微错开石棺盖、雕花金属锁扣、棺周四支短烛，烛火微摆循环"),
    ("tavern_ale_barrel_rack", "酒馆橡木桶架", "双层弧形铁箍橡木酒桶架、黄铜龙头与下方接酒木杯、顶部小木牌，龙头滴动微晃循环"),
    ("crystal_geode_shrine", "晶洞圣坛碑", "剖开的巨大黑岩晶洞（真凹陷内壁丛生斜切紫晶簇）、前方石阶与青铜香炉，紫晶微光循环"),
    ("wooden_signpost_lantern", "十字路标提灯柱", "沧桑橡木主柱、三块不同朝向斜切木路牌、顶部铁臂挂发光玻璃灯笼，灯笼摇摆循环"),
    ("obsidian_portal_frame_mini", "黑曜微型传送门框", "三阶玄武岩底座+厚重斜切黑曜拱框（真实中央大负空间门洞+硬透紫光裂隙膜）、两侧小火盆，光膜波动循环"),
    ("alchemist_distiller_still", "炼金黄铜蒸馏器", "圆肚铜釜架在炭炉上、弯折铜导管接入玻璃冷凝瓶（发光翡翠液）、木质支架，釜盖微震循环"),
    ("armory_mannequin_stand", "兵器库木甲架", "十字橡木底座与人偶木架、挂放半身锻铁胸甲与头盔、底座旁倚放铁盾，轻晃循环"),
    ("mossy_bridge_balustrade", "青苔石桥栏杆柱", "两根古切石桥柱与中间雕花石栏板、柱顶铸铁灯座、攀附硬透青苔与藤叶，灯火微晃循环"),
    ("minecart_ore_wagon", "矿车晶矿运输车", "斜切铆钉铁皮矿车厢、四只铸铁轮踏在一段短木枕铁轨上、车内满载发光蓝金矿簇，车轮微滚循环"),
    ("tribal_totem_pillar", "部落彩绘木图腾柱", "三层叠雕动物与符文脸谱木柱、两侧伸出硬透羽翼木板、底座石块与小火盆，羽翼微颤循环"),
    ("royal_throne_chair", "地牢王座石椅", "高背斜切灰岩与黑铁王座、红绒坐垫与靠背、扶手端雕狮首、背后硬透残破王旗，旗帜微摆循环"),
    ("garden_herb_planter_box", "草药培育木花槽", "铁角加固橡木长槽、深褐湿润土床、长出三簇硬透草药叶与发光小浆果，叶片轻拂循环"),
    ("dungeon_lever_mechanism", "地牢重型铁拉杆座", "切石基座、槽口锻铁长拉杆与红色晶球握把、侧面齿轮联动指示灯，拉杆扳动循环"),
    ("explorer_map_table", "探险家沙盘地图桌", "宽大橡木桌配四只斜撑腿、桌面铺展开大陆手绘海图 `set_chart`、压图指南针与微型旗标，指南针微转循环"),
    ("cinder_brazier_pillar", "余烬石柱火炬台", "雕纹玄武岩高柱、顶部四爪铁碗盛发光熔炭与硬透火苗、柱身铁链环绕，火苗摇曳循环"),
    ("crystal_lantern_post", "晶核路灯柱", "典雅弯曲黑铁锻造灯柱、顶端六角镂空玻璃灯箱内置发光蓝晶、底座石墩与青苔，灯箱微摆循环"),
    ("treasure_coin_chest_open", "敞口金币宝箱", "厚橡木与古金包边大宝箱（箱盖 65° 掀开）、箱内真实凹陷堆满手绘金币堆与红绿宝石，箱盖微颤循环"),
    ("herbalist_drying_rack", "草药风干木架", "双立柱横杆木架、垂挂 5 束硬透倒吊干草药与蒜瓣束、下方摆编织竹篮，草药束轻摇循环"),
    ("stone_sundial_pedestal", "古石日晷仪", "八角雕花石柱底座、倾斜黄铜刻度圆盘 `set_chart` 与三角形铜晷针、青苔嵌边，微光循环"),
    ("iron_wall_sconce_torch", "壁挂锻铁双火把架", "切石墙板底座、对称铸铁双臂托举两支燃烧木火把（硬透火焰）、中挂铁盾饰，火光摇曳循环"),
    ("bakery_brick_oven_mini", "营地砖砌烤炉", "拱形红砖切石烤炉（真实中空黑洞炉膛+发光柴火）、烟囱顶冒小块木柴架与木铲，火光呼吸循环"),
    ("mystic_cauldron_tripod", "三脚铁架神秘坩埚", "三根斜叉锻铁支架、铁钩悬吊圆肚黑铁锅（内盛发光紫药液）、锅底柴堆火炭，吊锅轻摆循环"),
    ("harbor_mooring_bollard", "港口系船铁桩与缆绳", "厚重海蚀石码头块、铸铁系船双耳桩、盘绕粗麻缆绳与旁置黄铜海灯，灯笼微晃循环"),
    ("runic_bell_shrine", "符文古钟龛", "双木柱翘角石顶小钟龛、中央悬吊刻符文青铜大钟与木撞锤，古钟轻摆循环"),
    ("frost_ice_crystal_altar", "寒霜冰晶祭坛", "冷蓝切石阶梯祭坛、中央矗立多面斜切巨型冰晶簇（内发光心）、四周冰锥，晶核微颤循环"),
    ("clockwork_pendulum_clock", "发条落地摆钟", "高挑深橡木雕花钟壳、上部黄铜大表盘 `set_chart`、中部中空玻璃窗可见金色钟摆，钟摆左右摆动循环"),
    ("bone_trophy_arch", "巨兽骨角营地拱门", "两根巨型弯曲兽角斜立成拱（顶榫连通）、顶部绑皮革战旗与发光骨灯，战旗微摆循环"),
    ("weaver_loom_frame", "木质手工织布机", "精准木框与滚轴结构、拉紧多彩手绘经纬织布面、侧放梭子与线团，滚轴微转循环"),
    ("dungeon_trap_spike_plate", "地牢伸缩尖刺机关板", "厚重切石与锻铁边框方形地砖、9 枚尖锐斜切钢刺自孔洞探出、边缘符文触发环，钢刺微震循环"),
    ("alchemist_crystal_incubator", "炼金晶核培养舱", "黄铜上下封盖与四根铜护栏、中间玻璃柱内悬发光幼晶（底部管道连通），幼晶微转循环"),
    ("camp_cooking_spit", "营地烤肉架", "石圈炭火坑（真实凹陷+发光红炭）、双木叉架起穿肉铁签、旁放木碗与水壶，铁签缓转循环"),
    ("ancient_stone_door_seal", "封印古石大门", "宏伟双扇浮雕灰岩门框、门缝嵌黄铜圆盘封印锁 `set_chart`、两侧壁挂火盆，封印盘微转循环"),
    ("cartographer_globe_stand", "航海家黄铜地球仪", "三足雕花木座、斜置黄铜子午环托举八边形多面手绘彩图星体球，星体球缓转循环"),
    ("mushroom_fairy_lantern_stump", "菌灯古树桩", "苍老苔藓空心树桩、侧生层叠发光蓝菌伞、桩洞内嵌微型木门与暖光圆窗，菌伞微晃循环"),
    ("forge_quench_trough", "锻造石质淬火水槽", "厚重切石长方水槽（真实凹陷青蓝水面）、槽边斜搭一把烧红未完工铁剑与铁钳，水汽微晃循环"),
    ("sanctuary_bookcase_tall", "圣所高大书架", "四层深橡木隔板书架、错落塞满红蓝绿金脊精装典籍与一颗发光水晶球，晶球微光循环"),
    ("wooden_crane_hoist", "地牢木质起吊机", "稳固石木基座、斜伸吊臂与滑轮组、麻绳悬吊铁箍货箱（实叠连通），货箱微晃循环"),
    ("emerald_offering_bowl", "翡翠圣泉供奉钵", "雕花石莲台座、宽口青铜巨钵（真实凹陷盛满发光翠绿圣水）、钵沿四颗宝石，圣水微漾循环"),
    ("prison_key_cabinet", "狱卒铁钥匙壁柜", "铁皮加固木壁柜（柜门半开）、内部挂钩排列 4 把造型各异的黄铜古钥匙，钥匙微摆循环"),
    ("desert_amphora_cluster", "沙漠彩陶双耳罐组", "三只高低错落的斜切八角双耳彩陶罐、带手绘几何纹、靠置木箱与干燥苇草，草叶轻拂循环"),
    ("runic_compass_floor_tile", "符文罗盘地板圣印", "16×16 扩展建筑地台、嵌入式青铜罗盘指针与发光蓝晶方位点、四边倒角石框，指针缓转循环"),
    ("hunter_trophy_plaque", "猎人徽章壁挂牌", "盾形深橡木底板、中央固定雕刻巨龙角与交叉短剑、下方黄铜铭牌，稳固微晃循环"),
    ("ice_lantern_cairn", "冰原石堆路标灯", "五块错落平衡叠放的冷灰扁石、中空石龛内置发光琥珀雪灯、顶覆积雪，灯光呼吸循环"),
    ("steampunk_boiler_tank", "蒸汽铜锅炉罐", "卧式铆钉赤铜圆罐（八角斜切柱）、顶部安全阀烟囱、压力表与底部燃煤炉膛，阀门微震循环"),
    ("woodcutter_chopping_block", "伐木敦与嵌斧", "粗壮年轮橡木树墩（手绘同心年轮 `set_chart`）、顶面斜劈嵌着一把铁伐木斧、旁堆劈柴，轻颤循环"),
    ("velvet_display_cushion", "天鹅绒圣物展示台", "雕花木柱台座、深红金穗软垫上陈列一只发光鎏金圣杯（真凹陷杯口），微光循环"),
    ("abyssal_anchor_monument", "深海断锚纪念碑", "海蚀礁石基座、半埋巨型生锈船锚、缠绕硬透海藻与发光蓝螺，海藻微摆循环"),
    ("alchemist_scale_balance", "炼金黄铜天平", "大理石底座与黄铜立柱、横梁悬吊双铜秤盘（左放砝码右放发光晶石），横梁左右微摆循环"),
    ("medieval_catapult_mini", "微型攻城投石机", "坚固木框架与四轮、绷紧绳索绞轴、长木抛臂端置石兜与发光火石，抛臂微颤循环"),
    ("stone_owl_statue", "古石猫头鹰雕像", "阶梯苔石基座上蹲坐块面雕塑石猫头鹰、大圆眼嵌微光黄玉、肩部青苔点缀，微光循环"),
    ("guild_notice_board", "公会悬赏告示板", "双木柱斜瓦顶公告牌、板面钉着 4 张手绘悬赏纸单与红蜡封、角挂小提灯，纸角微摆循环"),
    ("crystal_chime_arch", "晶铃祈福小拱门", "优雅双弯木拱门、门楣垂挂 5 枚长短不一的发光风铃晶柱、石基座配苔草，晶柱轻摆循环"),
    ("obsidian_brazier_throne_altar", "黑曜双火祭台", "宽大对称黑曜阶梯祭台、中央凹槽陈放古卷轴、左右两座对称镂空熔岩小火盆，火盆呼吸循环"),
]


def load_optimized_prompt_specs() -> tuple[dict, dict]:
    neon = json.loads((ROOT / "data/v4_work/prompt_spec_neon_organic.json").read_text(encoding="utf-8"))
    carbon = json.loads((ROOT / "data/v4_work/prompt_spec_carbon_hardsurface.json").read_text(encoding="utf-8"))
    return neon, carbon


def format_v4_astra_opus_prompt(
    asset_id: str,
    category: str,
    mode: str,
    title: str,
    brief: str,
    route: str,
    neon: dict,
    carbon: dict,
) -> str:
    full_brief = f"{title}（资产 ID：`{asset_id}`）：{brief}"
    if route == "route_a_astra_opus_standalone":
        base = neon["rlvr_route_a_template_zh"].format(
            asset_name=asset_id,
            category=category,
            render_mode=mode,
            brief=full_brief,
        )
    else:
        base = neon["rlvr_route_b_v3_template_zh"].format(
            asset_name=asset_id,
            category=category,
            render_mode=mode,
            brief=full_brief,
        )
    # Append Gemini Carbon's hard-surface / LabPBR / anti-defensive block for hard-surface & PBR assets
    if category in ("armor", "weapon", "prop", "landmark") or mode == "labpbr_6ch":
        base = base.rstrip() + "\n\n" + carbon["rlvr_hardsurface_labpbr_block_zh"].strip()
    return base


def load_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-path", type=Path, default=ROOT / "data/rlvr_prompts_v4.jsonl")
    args = ap.parse_args()

    neon, carbon = load_optimized_prompt_specs()
    data_dir = ROOT / "data"
    raw_v3 = load_jsonl(data_dir / "rlvr_prompts_v3.jsonl")
    rows = []
    # Upgrade legacy v3 prompts cleanly with Astra x Opus anti-camo + flush-eye reminder
    addon_v3 = (
        "\n\n### Astra × Opus 5.5 风格防退化红线（v4 统一标定）\n"
        "- 大面保留 `60%–92%` 宁静模型空间线性受光区，彻底禁止 `_ihash` 数字迷彩噪斑、四边同心暗/亮框笼与 `y % k` 周期横纹；\n"
        "- 生物眼睛 **100% 贴面手绘**（或 `0.02–0.05 BB` 零厚度眨眼面片），怪物/头盔眼窝向内凹陷 `0.3–0.8 BB` 藏于挑檐眉骨下，严禁外凸方块眼盒；\n"
        "- 严禁 `min(size) >= 1.334 BB` 水泥砖膨胀，披风/绑带/刃口/书页保持真实纤薄 `0.30–0.80 BB`，容器掏出 `>= 2.5 BB` 真中空内腔，盔甲采用舒展英雄 A 字站姿。"
    )
    for r in raw_v3:
        r2 = dict(r)
        if "Astra × Opus 5.5 风格防退化红线" not in r2.get("prompt", "") and r2.get("verifier") == "bbmodel_labpbr_single_asset":
            r2["prompt"] = r2["prompt"].rstrip() + addon_v3
        if r2.get("route") == "standalone_or_craftlib":
            r2["route"] = "route_a_astra_opus_standalone"
        elif r2.get("route") == "route_b_mc3d_craft":
            r2["route"] = "route_b_mc3d_craft_v3"
            r2["prompt"] = r2["prompt"].replace("mc3d_craft` v2.1", "mc3d_craft` v3.0").replace("mc3d_craft` v2.2", "mc3d_craft` v3.0").replace("mc3d_craft v2", "mc3d_craft v3.0")
        r2["prompt_optimizer"] = "Gemini Neon (High) + Gemini Carbon (High)"
        rows.append(r2)

    seen_ids = {r["id"] for r in rows}
    seen_assets = {r.get("asset_id", "") for r in rows}
    blind_prompts = {r["prompt"] for r in load_jsonl(data_dir / "blind_exam_10.jsonl") + load_jsonl(data_dir / "blind_spatial_exam.jsonl")}
    val_assets = {r.get("asset_id", "") for r in load_jsonl(data_dir / "v4_work/v3_clean_val_sft.jsonl")}

    banks = [
        ("creature", CREATURE_CONCEPTS),
        ("mob", MOB_CONCEPTS),
        ("armor", ARMOR_CONCEPTS),
        ("weapon", WEAPON_CONCEPTS),
        ("prop", PROP_CONCEPTS),
    ]

    added = 0
    for cat, concepts in banks:
        for idx, (slug, title, brief) in enumerate(concepts, 1):
            assert slug not in WAVE2_SLUGS, f"Collision with Wave-2 asset: {slug}"
            aid = f"v4_{cat}_{slug}"
            rid = f"rlvr_v4_{cat}_{idx:02d}_{slug}"
            assert rid not in seen_ids and aid not in seen_assets and aid not in val_assets, f"Duplicate/leak: {rid}"
            if cat == "creature":
                mode = "albedo_only" if (idx % 3 != 0) else "labpbr_6ch"
            elif cat in ("weapon", "armor"):
                mode = "labpbr_6ch" if (idx % 3 != 0) else "albedo_only"
            else:
                mode = "labpbr_6ch" if (idx % 2 == 1) else "albedo_only"
            cat_out = "landmark" if (cat == "prop" and idx % 5 == 0) else cat
            # 50/50 split: standalone Astra x Opus Route A vs upgraded zero-camo mc3d_craft v3.0 Route B
            route = "route_a_astra_opus_standalone" if (idx % 2 == 1) else "route_b_mc3d_craft_v3"
            prompt = format_v4_astra_opus_prompt(aid, cat_out, mode, title, brief, route, neon, carbon)
            assert prompt not in blind_prompts, f"Prompt leaked into blind exam: {rid}"
            assert "v2.2" not in prompt, f"Stale v2.2 reference in {rid}"
            rec = {
                "id": rid,
                "asset_id": aid,
                "category": cat_out,
                "texture_mode": mode,
                "verifier": "bbmodel_labpbr_single_asset",
                "route": route,
                "prompt_optimizer": "Gemini Neon (High) + Gemini Carbon (High)",
                "prompt": prompt,
            }
            leaks = find_leaks(json.dumps(rec, ensure_ascii=False))
            assert not leaks, f"Leak in {rid}: {leaks}"
            rows.append(rec)
            seen_ids.add(rid)
            seen_assets.add(aid)
            added += 1

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    with args.out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rep = {
        "total_prompts": len(rows),
        "added_v4": added,
        "by_verifier": dict(Counter(r.get("verifier", "") for r in rows).most_common()),
        "by_route": dict(Counter(r.get("route", "") for r in rows).most_common()),
        "by_category": dict(Counter(r.get("category", "other") for r in rows).most_common()),
        "by_texture_mode": dict(Counter(r.get("texture_mode", "n/a") for r in rows).most_common()),
    }
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
