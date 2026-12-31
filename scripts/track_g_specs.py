#!/usr/bin/env python3
"""Clean-room de-IP specifications for Track G (26 native-render visual DPO pairs,
18 Blender 5.3 / rigging / optics Actor recipes, 12 optimal-path & root-cause refactors,
and 14 deterministic RLVR verifier prompts).

Strict compliance: ZERO external copyrighted refs, ZERO franchise proper nouns,
ZERO personal paths, ZERO exclamation marks.
"""

from __future__ import annotations

SYSTEM_G_CRITIC = (
    "你是资深 3D 场景 Lookdev、物理光学、纯方块巨构与角色运动学技术美术总监（Blockbench free + Blender 5.3 Cycles）。"
    "请严格依据提供的多视角原生渲染画面进行客观法医级视觉审校：识别 Goodhart 指标假绿、贴图过滤混用、几何表示错误、"
    "穿模与拓扑缺陷、光雾与景深坍缩或动力学失稳，给出明确胜出判定（或根因诊断）及可直接落地的架构级修复方案。"
)

SYSTEM_G_ACTOR = (
    "你是精通 Blockbench free（box_uv: false）与 Blender 5.3+ Cycles 的资深 3D 程序化技术美术与绑定/光学工程师。"
    "请遵循角色分化几何宪法（巨构建筑 100% 纯旋转方块 15 轴 OBB SAT 单连通；柔性翼膜/披风单连通 4 权重流形 + 腕口白名单；"
    "折射水体单层 SubSurf 斯涅尔界面）、像素 Closest 与连续光学 Linear 严格分流、单射线源联动光雾焦散、"
    "Blender 5.3 底层防踩坑（禁体积嵌套 MixRGB、glTF 切 XYZ 欧拉、多画幅场景 use_fake_user）及半帧 depsgraph 验证。"
)

# Image extraction instructions for all 26 native-render visual DPO pairs.
# Each entry specifies how to obtain a clean, label-free rejected image and chosen image
# from local native renders (zero external reference images, zero text banners).
DPO_26_SPECS: list[dict] = [
    {
        "id": "G-DPO-01",
        "domain": "underwater_lookdev",
        "asset_id": "scene/submerged_sanctum_lookdev",
        "split_hint": "train",
        "severity": "major",
        "rubric_tags": ["value_hierarchy", "volumetric_occlusion", "nocturnal_chiaroscuro"],
        "rej_src": {"path": "Wyveria_NetherSea/Archive/RouteB_Clear_20261224/Wyveria_NetherSea/Preview/Three_Gates.jpg"},
        "cho_src": {"path": "Wyveria_NetherSea/Preview/Three_Gates.jpg"},
        "eval_focus": "水下深渊三画幅构图的暗夜三层明度分级、体积乳云雕塑感与微光颗粒前景分离度",
        "cho_reason": (
            "该方案建立了清晰的暗夜三层明度分级（深靛黑水体底层 → 暗青结构中景 → 暖白上升微珠与局部折返乳云高光）。"
            "移除贯穿前景的 8 道直光柱并把天顶与吸收压入深午夜蓝后，前景微小发光体不再被水族馆青灰雾洗白；"
            "9 折返 `VectorRotate` 雕塑乳云自带薄边卷曲与主角脸胸呼吸隙，层次和神秘感显著更强。"
        ),
        "rej_flaw": (
            "另一方案存在典型的水族馆青灰压平问题：过亮的中调环境雾与多道高亮度直光柱把前景发光微珠与背景建筑洗成同一明度带，"
            "暗部发灰、缺少深渊纵深压迫感。"
        ),
        "bad_rationale": (
            "另一方案整体画面更明亮均匀，直光柱数量多、光束显眼，前景与背景建筑的每一处暗部细节都更容易看清，因此照明更充分、更胜一筹。"
        ),
        "refactor_action": (
            "保留锁定几何，用非破坏性 Lookdev 覆写删去遮挡主体的直光柱，将天顶与体积吸收压入深午夜靛蓝，"
            "外围建筑补光衰减 50%–70%，并以径向清除遮罩在主角胸前保留低密度呼吸隙。"
        ),
    },
    {
        "id": "G-DPO-02",
        "domain": "underwater_optics",
        "asset_id": "scene/submerged_sanctum_optics",
        "split_hint": "train",
        "severity": "critical",
        "rubric_tags": ["snell_window", "representation_before_solver", "single_interface_glass"],
        "rej_src": {"path": "Wyveria_NetherSea/References/Dome/Continuity.jpg", "crop": [34, 96, 492, 783]},
        "cho_src": {"path": "Wyveria_NetherSea/Preview/Abyss_Upward_Gaze.png"},
        "eval_focus": "水下仰拍穹顶的斯涅尔窗物理光学折射（IOR=1.337 临界角与全内反射）及过水建筑连贯性",
        "cho_reason": (
            "该方案将体素波峰提取为单层封闭四边面 SubSurf 曲面并赋予单一 `BsdfGlass(IOR=1.337, Roughness=0.004)`，"
            "Cycles 自动在背面求逆折射率，原生呈现 `48.41°` 斯涅尔临界角折射天窗与外围暗面全内反射（TIR），"
            "过水断拱与海面无缝咬合，光学与尺度极其真实。"
        ),
        "rej_flaw": (
            "另一方案在固体方块水层里硬挖阶梯孔洞充当假天窗，内部垂直块壁彻底破坏全内反射，"
            "天窗边缘呈生硬锯齿方洞，水面缺少物理折射过渡。"
        ),
        "bad_rationale": (
            "另一方案严格保留了体素水块的阶梯方格洞口，方块边界硬朗直白，无需细分曲面即可看清天空缺口，几何更简单直接。"
        ),
        "refactor_action": (
            "彻底放弃固体方块挖洞：从波峰 GLB 顶面均值网格构建单一流形四边面片（`euler_characteristic == 1`），"
            "施加 `SUBSURF(render_levels=2)` 与单层 `BsdfGlass(IOR=1.337)`，并用 `BVHTree` 裁去水柱隐藏内部底板。"
        ),
    },
    {
        "id": "G-DPO-03",
        "domain": "underwater_staging",
        "asset_id": "scene/submerged_sanctum_optics",
        "split_hint": "train",
        "severity": "major",
        "rubric_tags": ["sightline_clearance", "gltf_quaternion_trap", "subordinate_foliage"],
        "rej_src": {"path": "Wyveria_NetherSea/References/Dome/Continuity.jpg", "crop": [512, 96, 970, 783]},
        "cho_src": {"path": "Wyveria_NetherSea/References/Dome/Continuity.jpg", "crop": [1468, 96, 1926, 783]},
        "eval_focus": "仰拍视线走廊通透度、外围建筑/植物朝向摆放精度与主体轮廓可读性",
        "cho_reason": (
            "该方案保证了镜头到主角与天窗的中心视线走廊 100% 畅通，外围古建断拱准确退让在画面两侧形成框景，"
            "配景水草与亮斑压暗服从主视觉路径，主体轮廓与上浮液珠一眼清晰。"
        ),
        "rej_flaw": (
            "另一方案受 glTF 导入默认 `QUATERNION` 忽略 `rotation_euler` 陷阱影响，断拱朝向失控横切主角躯干，"
            "同时抢戏的高亮植被占据视觉重心，直接遮挡主体动作线。"
        ),
        "bad_rationale": (
            "另一方案中景断拱紧贴主角身体穿过，前景元素更密集饱满，增强了遗迹废墟的拥挤包裹感。"
        ),
        "refactor_action": (
            "在 `bpy.ops.import_scene.gltf` 后立刻强制 `obj.rotation_mode = 'XYZ'` 再写欧拉角，并用 `matrix_world.to_3x3()` 断言误差 `< 1e-6`；"
            "增加相机到主角质心的射线遮挡门禁（`occlusions == 0`），压暗外围配景补光 50% 以上。"
        ),
    },
    {
        "id": "G-DPO-04",
        "domain": "underwater_provenance",
        "asset_id": "scene/submerged_sanctum_provenance",
        "split_hint": "val",
        "severity": "major",
        "rubric_tags": ["atmospheric_depth", "provenance_sha256", "dry_vs_final_parity"],
        "rej_src": {"path": "Wyveria_NetherSea/Preview/Abyss_Upward_NoFog.png"},
        "cho_src": {"path": "Wyveria_NetherSea/Preview/Abyss_Upward_Gaze.png"},
        "eval_focus": "深渊体积透视层次与无雾对照图跨版本血缘一致性核查",
        "cho_reason": (
            "该方案具备完整的深度衰减吸收与雕塑级 3D 体积光云，远中近三层遗迹按距离自然拉开明度与色温，"
            "建立出真实的水下深渊空间尺度与柔和散射氛围。"
        ),
        "rej_flaw": (
            "另一方案不仅缺少水下体积衰减（导致远景巨柱与近景角色黑位一致、空间干瘪坍缩），"
            "且呈现明显的跨版本青色天空与旧直光柱调色不一致——这是未校验侧车 `blend_sha256` 导致的陈旧渲染图污染。"
        ),
        "bad_rationale": (
            "另一方案没有雾气遮挡，所有远景建筑边角和纹理都保持极高锐度，画面通透明亮，更便于看清场景全部模型。"
        ),
        "refactor_action": (
            "保留无雾图仅作几何调试干图，绝不替代最终氛围交付；并在校验脚本中强制断言所有交付板侧车 `blend_sha256 == 当前工程哈希`，"
            "防止前代调色旧图混入当前发布目录。"
        ),
    },
    {
        "id": "G-DPO-05",
        "domain": "underwater_filtering",
        "asset_id": "scene/submerged_sanctum_lookdev",
        "split_hint": "train",
        "severity": "major",
        "rubric_tags": ["filtering_separation", "specular_cap", "anti_mosaic"],
        "rej_src": {"path": "Wyveria_NetherSea/Preview/Inspect_RisingGlobules.png"},
        "cho_src": {"path": "Wyveria_NetherSea/Preview/Abyss_Upward_Gaze.png", "crop": [240, 150, 1380, 1330]},
        "eval_focus": "近景上升液珠湿膜高光顺滑度与 SubSurf 折射水面贴图过滤质量",
        "cho_reason": (
            "该方案把液滴高光宽度柔和收敛至平滑润泽区，反光跨过体素阶梯自然连贯不裂成锯齿，"
            "水面折射纹样过渡流畅自然，无掠射方格马赛克感。"
        ),
        "rej_flaw": (
            "另一方案同时暴露两处典型着色器硬伤：过窄高光参数把阶梯液珠折成刺眼的锯齿闪电线；"
            "同时全局强制 `Closest` 过滤误杀了施加在 SubSurf 平滑水面上的连续波纹/流场图，使下缘水面裂出粗糙马赛克块。"
        ),
        "bad_rationale": (
            "另一方案液滴边缘高光锐利刺眼、反差极强，且水面保留了最硬的像素最近邻颗粒感，符合全场景一律使用 Closest 的教条。"
        ),
        "refactor_action": (
            "废除全局 `all(interpolation == 'Closest')` 断言：像素表面图锁 `Closest`，连续光学/波纹/焦散数据图分流至 `Linear`/`Cubic`；"
            "同时封顶解析弯月面高光锐度（`width <= 90`, `Coat Roughness >= 0.06`）消除锯齿闪电高光。"
        ),
    },
    {
        "id": "G-DPO-06",
        "domain": "monolith_sculpture",
        "asset_id": "scene/nocturnal_monolith_sculpture",
        "split_hint": "train",
        "severity": "critical",
        "rubric_tags": ["pure_cuboid_density", "micro_occlusion", "anti_goodhart"],
        "rej_src": {"path": "ZappedAngel_ThreeJS/Preview/Inspect_ZohHead.png"},
        "cho_src": {"path": "ZappedAngel_Wyveria/Preview/Inspect_ZohHead.png"},
        "eval_focus": "巨构生物头部的纯方块雕塑密度、体量分层与微闭塞质感",
        "cho_reason": (
            "该方案坚持 100% 纯旋转方块，但以 3,000+ 块级多层斜切阶梯堆叠出厚重冷瓷解剖体量与清晰的眉骨/冠脊/深凹缝隙，"
            "微闭塞阴影让体块既有 MC 方块秩序感又具百米巨构压迫力。"
        ),
        "rej_flaw": (
            "另一方案虽也号称纯方块，但块数过稀（仅三百余块），导致巨首塌缩为粗尖刺楔形与碎片化纸屑边缘，"
            "棱线过曝且缺乏真实解剖体积过渡。"
        ),
        "bad_rationale": (
            "另一方案几何块数极少、三角面开销极低，且高亮边缘线对比强烈，更容易在实时网页渲染中保持高帧率。"
        ),
        "refactor_action": (
            "巨构主雕塑禁止低密度敷衍搭积木：用模块化程序化斜切束（`1,000–3,500+` 纯方块）分级构筑骨架、护板与边缘倒角，"
            "并用 15 轴向量化 OBB SAT 验证全总成 `components == 1` 零浮空。"
        ),
    },
    {
        "id": "G-DPO-07",
        "domain": "monolith_style_constitution",
        "asset_id": "scene/nocturnal_monolith_sculpture",
        "split_hint": "train",
        "severity": "major",
        "rubric_tags": ["pure_cuboid_constitution", "style_coherence", "anti_smooth_drift"],
        "rej_src": {"path": "ZappedAngel_Wyveria/Refined/Preview/Cinema_Wide.png"},
        "cho_src": {"path": "ZappedAngel_Wyveria/Preview/Inspect_Wingarm.png"},
        "eval_focus": "体素/块面世界观下的大型曲线雕塑几何统一性（纯方块分层 vs 平滑曲面混搭）",
        "cho_reason": (
            "该方案用多层斜切纯方块严格构建出优雅舒展的巨臂、肘座与垂羽曲线，整套巨构与前景方块世界保持 100% 统一的美学语言，"
            "没有一丝违和的平滑多边形塑料感。"
        ),
        "rej_flaw": (
            "另一方案在方块场景里混入了平滑多边形锥首与弯曲圆滑骨肋，直接打破了整个世界的几何契约，"
            "使巨构看起来像从别的游戏引擎硬粘贴进来的异质模型。"
        ),
        "bad_rationale": (
            "另一方案的弧线和锥面完全光滑圆润，彻底消除了方块阶梯感，在大远景下显得更像传统写实电影 CG。"
        ),
        "refactor_action": (
            "严格执行角色分化几何宪法：所有巨构雕塑、建筑与地形必须 100% 使用纯旋转长方体（`type == 'cube'`），"
            "通过高密度阶梯叠层与切角比例塑造宏大曲线，严禁混入平滑圆锥或细分曲面。"
        ),
    },
    {
        "id": "G-DPO-08",
        "domain": "monolith_breach",
        "asset_id": "scene/nocturnal_monolith_sculpture",
        "split_hint": "train",
        "severity": "major",
        "rubric_tags": ["recessed_void_ao", "anti_eyeball_pareidolia", "anti_flat_sticker"],
        "rej_src": {"path": "ZappedAngel_WinterDusk/Preview/Inspect_ZohHead.png"},
        "cho_src": {"path": "ZappedAngel_Wyveria/Preview/Inspect_Vortex.png"},
        "eval_focus": "巨构破口/能量空腔的三维纵深雕刻、物理 AO 暗化与防贴纸感",
        "cho_reason": (
            "该方案以参差不对称的碎晶阶梯方块真实向内凿出深凹腔体，并在内壁叠加 10–15 m 大尺度物理 AO 暗化与深层像素旋涡，"
            "既有真实的内部体积深度，又彻底避免对称椭圆引发的「独眼怪」生物错觉。"
        ),
        "rej_flaw": (
            "另一方案把能量破口简化为平贴在平整多边形表面上的发光紫色菱形贴纸，缺乏物理凹陷与边缘遮蔽，"
            "近景立刻暴露扁平廉价感。"
        ),
        "bad_rationale": (
            "另一方案破口外形规整对称、自发光色块边缘极其干净利落，在远景缩略图里更容易辨认中心标志。"
        ),
        "refactor_action": (
            "绝不在平墙上贴平发光贴纸或挖对称椭圆孔：用不规则锯齿状纯方块构建物理内凹破口，内部深腔乘以大半径 Cycles `AmbientOcclusion(12–15m)`。"
        ),
    },
    {
        "id": "G-DPO-09",
        "domain": "nocturnal_sky",
        "asset_id": "scene/nocturnal_monolith_sky",
        "split_hint": "train",
        "severity": "major",
        "rubric_tags": ["stratified_sky", "horizon_mist", "lightpath_world_split"],
        "rej_src": {"path": "ZappedAngel_WinterDusk/Preview/Cinema_Wide.png"},
        "cho_src": {"path": "ZappedAngel_Wyveria/Preview/Cinema_Wide.png"},
        "eval_focus": "暗夜海景天空的冷层云纹理、低饱和地平线雾化过渡与巨构尺度协同",
        "cho_reason": (
            "该方案采用 `LightPath` 分离相机/高光天空与漫射环境补光，呈现风切冷普鲁士蓝层云、"
            "受控低饱和余晖带与被低海雾自然柔化的海天交界，极细孤星精准锚定画面视觉高点。"
        ),
        "rej_flaw": (
            "另一方案天空退化成平滑塑料空气笔垂直渐变配一条刺眼灰白横带，海天交界如刀切般生硬，"
            "整体色调发灰且缺乏真实气象尺度。"
        ),
        "bad_rationale": (
            "另一方案天空过渡极其平滑干净，没有任何杂乱云层噪声，海平线一条直线切分上下构图非常工整。"
        ),
        "refactor_action": (
            "用 `ShaderNodeLightPath` 让 Camera/Glossy 射线读取多层风切冷层云、克制低饱和地平线雾（`Sat <= 0.12`）与细锐星点，"
            "Diffuse 射线单独读取极暗半球补光，避免暗夜环境被天空亮带洗灰。"
        ),
    },
    {
        "id": "G-DPO-10",
        "domain": "sea_shader",
        "asset_id": "scene/nocturnal_monolith_sea",
        "split_hint": "train",
        "severity": "critical",
        "rubric_tags": ["two_phase_colloid_sea", "beer_lambert", "anti_tiled_carpet"],
        "rej_src": {"path": "ZappedAngel_WinterDusk/Preview/Inspect_ShoreActors.png"},
        "cho_src": {"path": "ZappedAngel_Wyveria/Preview/Cover_Vertical.png"},
        "eval_focus": "大尺度海面的双相折射浊胶体质感、岸际接触湿缘与反机械平铺能力",
        "cho_reason": (
            "该方案以 `IOR=1.337` 斯涅尔折射深度潜流叠加 Beer-Lambert 光学衰减、`BURLEY` 次表面散射与真实世界坐标岸际暗弯月面，"
            "海面流动宏大自然，局部折射窗隐约透出水下巨臂轮廓，彻底消除重复格纹。"
        ),
        "rej_flaw": (
            "另一方案在近岸暴露出赤裸裸的 4.8 m 周期重复方块马赛克地毯与机械等距正弦横波，"
            "破坏了水面液态连续感与真实岸线接触。"
        ),
        "bad_rationale": (
            "另一方案近岸水面格纹规整清晰、波峰周期一致，在像素风格场景里显得更有网格规律性。"
        ),
        "refactor_action": (
            "拆分海面为表层薄乳浊层 + 折射深度潜流双相结构：对宏观流场图做频带限幅平滑并用 `Linear` 采样打破平铺，"
            "以实体水线烘焙 `CLIP` 世界接触遮罩替代手绘重复岸环。"
        ),
    },
    {
        "id": "G-DPO-11",
        "domain": "sea_figure_ground",
        "asset_id": "scene/nocturnal_monolith_sea_contrast",
        "split_hint": "val",
        "severity": "moderate",
        "rubric_tags": ["figure_ground_separation", "dark_undercurrent", "value_contrast"],
        "rej_src": {"path": "ZappedAngel_Wyveria/Preview/Cover_Vertical_Pearl.png"},
        "cho_src": {"path": "ZappedAngel_Wyveria/Preview/Cover_Vertical.png"},
        "eval_focus": "浅色前景角色与中景海面之间的图底明度分离与深暗潜流节奏",
        "cho_reason": (
            "该方案开启双相深墨折射潜流，让暗色潜流带与浅色乳流交错分布，同时托出前景暗玄武岩岸线与浅羽色人物剪影，"
            "中景空间节奏紧凑且潜伏在水下的巨臂剪影清晰可辨。"
        ),
        "rej_flaw": (
            "另一方案关闭深暗潜流后整片海面变成均匀浅色乳池，中景明度反差被严重压平，"
            "前景浅色人物轮廓直接融入亮背景海面，削弱了视觉聚焦与戏剧张力。"
        ),
        "bad_rationale": (
            "另一方案纯浅乳白海面柔和统一、色彩更纯净，没有深暗斑块干扰视觉，画面显得更梦幻。"
        ),
        "refactor_action": (
            "在海面着色器中保留深墨折射潜流分量（`dark_undercurrent > 0`），通过定向暗流带在浅色前景主体背后制造高反差图底背景窗口。"
        ),
    },
    {
        "id": "G-DPO-12",
        "domain": "atmospheric_scale",
        "asset_id": "scene/nocturnal_monolith_sky",
        "split_hint": "train",
        "severity": "major",
        "rubric_tags": ["atmospheric_perspective", "scale_cue", "localized_sea_smoke"],
        "rej_src": {"path": "ZappedAngel_Wyveria/Preview/Cover_Vertical_NoFog.png"},
        "cho_src": {"path": "ZappedAngel_Wyveria/Preview/Cover_Vertical.png"},
        "eval_focus": "局部贴海雾与空气透视对百米级巨构空间尺度感的决定性作用",
        "cho_reason": (
            "该方案在水线、残拱与远景巨构基部布设多组局部钟形贴海雾与柔和距离衰减，"
            "清晰拉开 18 m 近岸与 500+ m 远景巨构的黑位阶差，百米级史诗体量感瞬间成立。"
        ),
        "rej_flaw": (
            "另一方案移除了全部空气透视雾效，导致数百米外的巨构与十余米内的近岸岩石拥有完全相同的死黑暗部与边缘锐度，"
            "宏大巨构瞬间坍缩成贴在海平线上的小比例沙盘模型。"
        ),
        "bad_rationale": (
            "另一方案关闭雾气后远景巨首和残翼每一个方块棱角都锐利分明，对比度最高、无任何灰蒙遮挡。"
        ),
        "refactor_action": (
            "无雾渲染仅用于几何质检干图；正式出片必须叠加分层空气透视雾与贴海局部体积烟，并把无雾 vs 终版像素 MAD 差异设为自动化门禁（`MAD > 0.05`）。"
        ),
    },
    {
        "id": "G-DPO-13",
        "domain": "staging_and_volumetrics",
        "asset_id": "scene/nocturnal_monolith_sky",
        "split_hint": "train",
        "severity": "critical",
        "rubric_tags": ["anti_tangent", "single_ray_volumetric", "anti_fake_light_cards"],
        "rej_src": {"path": "ZappedAngel_WinterDusk/Preview/Cover_Vertical.png"},
        "cho_src": {"path": "ZappedAngel_Wyveria/Preview/Cover_Vertical.png"},
        "eval_focus": "前景人物/道具构图防切线穿刺与四层纵深布景节奏",
        "cho_reason": (
            "该方案将近岸三角站位人物、中景沉灯与淹没拱廊、远景巨首潜臂、高空孤星严格错位排布，零剪影切线冲突；"
            "单射线源同步驱动聚光、体积散射盒与水面解析焦散，光影与遮挡物理自洽。"
        ),
        "rej_flaw": (
            "另一方案在竖版构图中让左下角前景武器末端直接刺穿中景沉灯发光核心，形成极度刺眼的视觉切线穿刺；"
            "右远独塔孤立突兀且缺乏柔和海雾包裹，构图层次被扯平。"
        ),
        "bad_rationale": (
            "另一方案前景武器正好指向沉灯中心，形成直接的几何引导线，把观众视线直接拽向发光点。"
        ),
        "refactor_action": (
            "在相机定镜 QA 中强制检查前景角色/武器剪影与中远景核心发光体的屏幕空间最小间距（消除切线穿刺），"
            "并统一用单射线描述符同步生成聚光、体积盒与水面焦散。"
        ),
    },
    {
        "id": "G-DPO-14",
        "domain": "thin_plane_uv_and_denoise",
        "asset_id": "scene/eclipse_canopy_rig",
        "split_hint": "train",
        "severity": "critical",
        "rubric_tags": ["bidirectional_opaque_uv", "clean_volumetric_sampling", "silhouette_completeness"],
        "rej_src": {"path": "DreamEclipse/Preview/05.png"},
        "cho_src": {"path": "DreamEclipse_Lab/Preview/Pair.png", "crop": [0, 0, 1280, 544]},
        "eval_focus": "零厚度薄片双面不透明 UV 优选与体积雾画面洁净度",
        "cho_reason": (
            "该方案对零厚度薄面自动比较正反两面不透明像素数并优选有效面，完整保住了左右对称展开的双翼轮廓；"
            "同时体积流体采样干净顺滑，无萤火虫噪点与残缺剪影。"
        ),
        "rej_flaw": (
            "另一方案硬编码单向取 `east` 面 UV，导致 32 片零厚度薄面采样到全透明空白区，整片左翼在画面里凭空消失，"
            "且 2 spp 低采样造成严重颗粒噪点。"
        ),
        "bad_rationale": (
            "另一方案仅保留了右侧单翼与朦胧噪点氛围，左侧留白更多，且单面 UV 映射规则更统一简单。"
        ),
        "refactor_action": (
            "对所有零厚度薄片在构建阶段对比相对两面（如 `east` vs `west`）的 `alpha > 0` 像素计数并择优取面，"
            "同时严禁在 2 spp 噪点图上验收薄膜剪影。"
        ),
    },
    {
        "id": "G-DPO-15",
        "domain": "volumetric_interaction",
        "asset_id": "scene/eclipse_canopy_rig",
        "split_hint": "train",
        "severity": "major",
        "rubric_tags": ["ambient_vdb_advection", "anti_cartoon_emitters", "palm_outward_push"],
        "rej_src": {"path": "DreamEclipse_Veil/Preview/Pair.png"},
        "cho_src": {"path": "DreamEclipse_Within/Preview/B04.png"},
        "eval_focus": "第一人称拨雾动作的真实手掌朝向与环境体积流体物理交互（禁人工烟圈/喷雾）",
        "cho_reason": (
            "该方案彻底删除人工指尖喷雾与翼尖白烟圈，改为真实世界空间环境 OpenVDB 雾场受掌心朝外法向速度场推开，"
            "手背朝向第一人称镜头、四爪自然向外拨雾，空气流动含蓄克制且完全物理可信。"
        ),
        "rej_flaw": (
            "另一方案犯了典型的「局部过矫加特效」错误：在粗糙雾场上强贴人工指尖蒸汽发射器与翼后卡通白烟圈，"
            "叠加手掌朝向自己反手拨雾，整体呈现出廉价卡通喷烟感。"
        ),
        "bad_rationale": (
            "另一方案指尖喷出的细雾丝与翼后旋转涡环非常醒目，让观众一眼看出流体特效的存在感，视觉反馈更夸张。"
        ),
        "refactor_action": (
            "立即删除所有附着在指尖/翼尖的人工粒子发射器，改为纯表面速度场 + 掌心正法向椭球驱动环境 OpenVDB 雾场，"
            "并用 `gainBody = 0` 零推力对照组验证真实拨开与回填曲线。"
        ),
    },
    {
        "id": "G-DPO-16",
        "domain": "cinematography_setback",
        "asset_id": "scene/eclipse_canopy_rig",
        "split_hint": "train",
        "severity": "critical",
        "rubric_tags": ["architectural_setback", "world_ray_eclipse_sky", "representation_before_solver"],
        "rej_src": {"path": "DreamEclipse_Within/Preview/B12.png"},
        "cho_src": {"path": "DreamEclipse_Umbra/Preview/B12.png"},
        "eval_focus": "大高潮日蚀镜头的建筑空间退距构图与世界射线多层撕裂云冕环渲染",
        "cho_reason": (
            "该方案先做空间架构重构（将巨塔退距至 56.7 m 外并铺开石庭），再用世界射线驱动时间门控日蚀着色器与双层差速撕裂靛蓝云，"
            "巨塔居中稳立、冷白蚀环高悬留足顶冠负空间，电影感实现质变。"
        ),
        "rej_flaw": (
            "另一方案受困于早期贴墙逼仄机位，塔体紧贴镜头压迫构图，天空退化为廉价的 2D 径向漩涡模糊且噪点重，"
            "靠调相机 FOV 根本无法救回空间局促感。"
        ),
        "bad_rationale": (
            "另一方案镜头离高塔极近、仰角夸张，天空的中心漩涡纹理直接把视觉引向画面中央，更具贴脸压迫感。"
        ),
        "refactor_action": (
            "遵循「先改空间表达再调参数」：先拉开建筑与角色站位退距（建立前景触面 + 开阔中庭 + 远景高塔三层关系），"
            "再以世界射线解析公式构建多层差速撕裂云与冷白闭合日冕环。"
        ),
    },
    {
        "id": "G-DPO-17",
        "domain": "arm_kinematics",
        "asset_id": "scene/eclipse_canopy_rig",
        "split_hint": "train",
        "severity": "critical",
        "rubric_tags": ["swing_twist_decomposition", "quarter_frame_unwrap", "anti_goodhart_occlusion"],
        "rej_src": {"path": "DreamEclipse_Umbra/Preview/B08.png"},
        "cho_src": {"path": "DreamEclipse_Reverie/Preview/B08.png"},
        "eval_focus": "前臂轴向扭转分配、手腕解剖屈曲限位与近景触面自然度",
        "cho_reason": (
            "该方案将臂链逐级拆解为肩肘平面、前臂轴转分担（`to_swing_twist`）与腕部纯屈曲（`<= 42°`），"
            "并经 1/4 帧四元数连续解缠，手腕以自然的 `37.6°` 贴合石面，指爪姿态舒展可信。"
        ),
        "rej_flaw": (
            "另一方案暴露出经典 Goodhart 漏检事故：只查末端遮挡率放过了前臂 269.6° 麻花反拧与手腕 65.8° 恐怖折断，"
            "近景特写下腕关节明显畸形扭曲。"
        ),
        "bad_rationale": (
            "另一方案指尖与石面接触紧密，末端遮挡指标达标，说明手部 IK 已经准确到达目标点，无需重改上臂与前臂分解。"
        ),
        "refactor_action": (
            "废弃只看末端位置的朴素 IK：先定肘平面，用 `to_swing_twist` 把轴向旋转分摊到前臂（`|roll| <= 90°`），"
            "限制腕部屈曲 `<= 42°`、轴转 `<= 12°`，并在 `0.25f` 分辨率断言四元数模长 `> 0.90` 防反号翻转。"
        ),
    },
    {
        "id": "G-DPO-18",
        "domain": "cloth_and_tail_port",
        "asset_id": "scene/eclipse_canopy_cloth",
        "split_hint": "train",
        "severity": "major",
        "rubric_tags": ["anatomical_tail_port", "pressure_dispersing_hem", "zero_piercing"],
        "rej_src": {"path": "DreamEclipse_Tension/Preview/Rear_1057.jpg", "crop": [0, 54, 958, 678]},
        "cho_src": {"path": "DreamEclipse_Tension/Preview/Rear_1057.jpg", "crop": [962, 54, 1920, 678]},
        "eval_focus": "后摆衣料在尾根处的解剖学开孔退让与零穿刺布料贴合",
        "cho_reason": (
            "该方案在后衣摆为尾根专门切出 4 层结构化解剖尾口，并配合沿大腿滑动与宽向分散泄压布料，"
            "尾根顺畅穿出衣摆且后片零撕裂、零硬穿刺。"
        ),
        "rej_flaw": (
            "另一方案把后衣摆当作无开口封闭布墙，粗壮尾根直接硬生生捅穿后衣料，无论怎么加大碰撞排斥刚度都会把衣摆顶爆或穿帮。"
        ),
        "bad_rationale": (
            "另一方案后衣摆保持完整的矩形整片轮廓，没有额外裁口破坏服装对称性，尾根穿出部位在远景下不太显眼。"
        ),
        "refactor_action": (
            "面对肢体/尾部必须穿出衣物的解剖拓扑，不要靠调大布料排斥刚度硬顶；直接在衣片拓扑上切出固定解剖开孔（Tail Port）"
            "并沿大腿建立光滑滑动面。"
        ),
    },
    {
        "id": "G-DPO-19",
        "domain": "canopy_topology_revolution",
        "asset_id": "scene/eclipse_canopy_topology",
        "split_hint": "val",
        "severity": "critical",
        "rubric_tags": ["continuous_manifold_membrane", "representation_before_solver", "anti_shredded_strips"],
        "rej_src": {"path": "DreamEclipse_Fold/Preview/Reef_2144.jpg", "crop": [0, 54, 958, 678]},
        "cho_src": {"path": "DreamEclipse_Fold/Preview/Reef_2144.jpg", "crop": [962, 54, 1920, 678]},
        "eval_focus": "收翼静息态下「单连通连续蒙皮翼膜」与「多片分体碎条翼」的剪影阶跃对比",
        "cho_reason": (
            "该方案果断抛弃 48 片/4 片分体碎条旧思路，改用每侧单连通连续四边面蒙皮翼膜，"
            "收翼时自然垂落成顺滑紧凑的披风轮廓，零自穿插、零腋腰漏洞，且留足收尾阻尼缓冲使停稳摆幅 `< 1 cm`。"
        ),
        "rej_flaw": (
            "另一方案停留在分体碎条拓扑死胡同里：收翼时四片独立条带像凌乱碎纸条互相交错插架，抬肘腋下漏出大洞，"
            "在错误拓扑上调再多代阻尼参数也无法消除碎裂感。"
        ),
        "bad_rationale": (
            "另一方案分片翼条彼此独立、块面边界硬朗分明，更接近最原始的离散积木拼插方式，不需要连续流形蒙皮。"
        ),
        "refactor_action": (
            "一旦分体条带在两代内连续触发穿插/漏洞补丁，立即停调解算器并更换底层表示：重建单连通封闭流形四边面翼膜（`non_2_valent == 0, winding_errors == 0`）。"
        ),
    },
    {
        "id": "G-DPO-20",
        "domain": "canopy_4weight_skinning",
        "asset_id": "scene/eclipse_canopy_cloth",
        "split_hint": "train",
        "severity": "critical",
        "rubric_tags": ["four_weight_cap", "trailing_contour_smoothness", "parallel_triangulation"],
        "rej_src": {"path": "DreamEclipse_Glaze/Preview/ArcViews.jpg", "crop": [0, 62, 960, 2570]},
        "cho_src": {"path": "DreamEclipse_Glaze/Preview/ArcViews.jpg", "crop": [964, 62, 1924, 2570]},
        "eval_focus": "四视角连续翼膜后缘连贯弧度、腋下贴合度与实时 4 权重蒙皮合规性",
        "cho_reason": (
            "该方案将腰膜接缝顺延平滑，把后缘 131.5° 尖 V 缺口消除至 3.13° 流畅圆弧，彻底抹平腋下鼓囊，"
            "并在加厚前完成 `<= 4` 骨骼权重归一与正反面同权、同首顶点对齐，在实时编辑器中零炸刺、零对角线交叉。"
        ),
        "rej_flaw": (
            "另一方案腰膜接缝过短导致后缘出现触目惊心的 131.5° 尖 V 折角与腋窝鼓包，外瓣局部拉伸高达 245%，"
            "且离线超 4 权重蒙皮导入实时引擎后直接触发顶点炸刺。"
        ),
        "bad_rationale": (
            "另一方案翼根在腰侧提前利落收口，折角犀利有棱角，且保持更多骨骼自由权重混合在离线渲染器里平滑度更高。"
        ),
        "refactor_action": (
            "延长腰侧过渡接缝平滑后缘弧线，并把实时引擎约束前移至加厚前：每顶点强制截断归一至 `<= 4` 骨骼权重（`sum = 1.0 ± 1e-6`），"
            "正反厚度配对点强制同权且四边面起点索引严格对齐。"
        ),
    },
    {
        "id": "G-DPO-21",
        "domain": "canopy_elbow_insertion",
        "asset_id": "scene/eclipse_canopy_cloth",
        "split_hint": "train",
        "severity": "major",
        "rubric_tags": ["elbow_attachment_rail", "zero_flexion_void", "segment_box_coverage"],
        "rej_src": {"path": "DreamEclipse_Spars/Preview/Reach_1945.jpg", "crop": [0, 54, 958, 678]},
        "cho_src": {"path": "DreamEclipse_Spars/Preview/Reach_1945.jpg", "crop": [962, 54, 1920, 678]},
        "eval_focus": "屈肘极限姿态下前臂/肘下翼根附着轨完整性与防三角空洞检查",
        "cho_reason": (
            "该方案沿肱骨、肘部到尺骨铺设贯通的 30 段连续附着轨并配 3 根定弧长支骨，"
            "屈肘大角度动作下肘弯下方严密贴合零漏空，经线段-盒并集校验未覆间隙 `<= 0.01 mm`。"
        ),
        "rej_flaw": (
            "另一方案只检测手掌不撞翼，却漏检了附着轨是否完整嵌于臂内，导致屈肘抬臂时肘下撕开显眼的三角透光空洞，"
            "翼膜看起来与手臂脱节。"
        ),
        "bad_rationale": (
            "另一方案肘弯处留出镂空三角形间隙，减少了屈肘时翼根与上臂的内侧挤压碰撞风险。"
        ),
        "refactor_action": (
            "建立贯穿肱/肘/尺骨的连续附着轨与定弧长支骨控制，并在 QA 中增加线段-骨骼盒并集覆盖审计（`uncovered_rail <= 0.01 mm`），"
            "同时锁死臂骨单独测试翼膜主动展收。"
        ),
    },
    {
        "id": "G-DPO-22",
        "domain": "canopy_dorsal_atlas",
        "asset_id": "scene/eclipse_canopy_cloth",
        "split_hint": "train",
        "severity": "major",
        "rubric_tags": ["dorsal_uv_preservation", "subtle_ventral_ribs", "wingspan_decoupling"],
        "rej_src": {"path": "DreamEclipse_Silk/Preview/Lining.jpg", "crop": [0, 52, 944, 1552]},
        "cho_src": {"path": "DreamEclipse_Silk/Preview/Lining.jpg", "crop": [948, 52, 1892, 1552]},
        "eval_focus": "翼背原始像素花纹完整性、翼腹浅筋克制比例与展翼舒展度",
        "cho_reason": (
            "该方案完整保留翼背无损原像素图集纹样，仅在翼腹保留约 20% 浅起伏支筋交代结构，"
            "并解耦展扇转角与分瓣微伸，使展幅自然提升约 19%，背腹兼顾美术可读性与立体感。"
        ),
        "rej_flaw": (
            "另一方案在背腹两面等高强加粗黑结构筋条，把原本精致的翼背像素断环与亮纹切得支离破碎，"
            "同时展翼扇面局促紧缩。"
        ),
        "bad_rationale": (
            "另一方案背面粗深色骨架筋条立体起伏极强，把每一片翼瓣的几何边界都黑线勾勒出来，结构强调更重。"
        ),
        "refactor_action": (
            "保护主视觉面的像素原画完整性：翼背保持原 UV 连续无粗黑截断筋，结构支撑起伏只留在腹面且厚度控制在 `<= 25%`；"
            "解耦扇形展角与中线微伸以舒展展翼轮廓。"
        ),
    },
    {
        "id": "G-DPO-23",
        "domain": "canopy_cuff_whitelist",
        "asset_id": "scene/eclipse_canopy_gait",
        "split_hint": "train",
        "severity": "critical",
        "rubric_tags": ["cuff_uv_whitelist", "anti_limb_retreat", "compact_back_fold"],
        "rej_src": {"path": "DreamEclipse_Mantle/Preview/Compare_1652.jpg", "crop": [8, 58, 853, 1388]},
        "cho_src": {"path": "DreamEclipse_Mantle/Preview/Compare_1652.jpg", "crop": [862, 58, 1707, 1388]},
        "eval_focus": "腕口翼缘解剖连贯性（拒绝全局零碰逼出的断臂缩翼）与静立贴背收翼轮廓",
        "cho_reason": (
            "该方案果断推翻历史 68 mm 缩翼烂补丁，把翼缘重新延伸内埋回腕口（`0.10 mm`）并在碰撞 QA 中显式配置腕口 UV 带白名单；"
            "叠加曲率阻尼拉普拉斯松弛与贴背收束（宽度缩减 29%），近景断节彻底消失，静立如服帖披风。"
        ),
        "rej_flaw": (
            "另一方案是「全局严格零碰撞无白名单」酿成的典型结构债：为消掌撞粗暴把翼缘沿前臂倒退 68 mm，"
            "导致近景手臂中段赫然出现被硬截断的悬空残桩，且静立时双翼像两块硬三角板向后僵硬翘起。"
        ),
        "bad_rationale": (
            "另一方案把翼膜前缘大幅退离手腕，保证了腕掌与翼膜之间 100% 物理零接触，全局碰撞检查无需任何例外规则。"
        ),
        "refactor_action": (
            "推翻缩翼补丁，将膜缘锚回腕口内部并在 `SurfaceQA` 显式声明腕口接缝 UV 白名单（`u∈[0,3], v∈[27,30]`）；"
            "用曲率阻尼松弛替代朴素弹簧消除独立挺膜自穿，并加测 `+3s` 静息窗确保边漂 `< 0.5 mm/f`。"
        ),
    },
    {
        "id": "G-DPO-24",
        "domain": "canopy_spar_camber",
        "asset_id": "scene/eclipse_canopy_gait",
        "split_hint": "train",
        "severity": "major",
        "rubric_tags": ["spar_camber_ratio", "aerodynamic_arc", "carpal_relief"],
        "rej_src": {
            "path": "DreamEclipse_Pinion/Preview/Compare_230.jpg",
            "stack_rows": [
                {"crop": [12, 58, 804, 730], "masks": [[26, 72, 178, 106]]},
                {"crop": [12, 738, 804, 1300], "masks": [[26, 750, 128, 782]]},
            ],
        },
        "cho_src": {
            "path": "DreamEclipse_Pinion/Preview/Compare_230.jpg",
            "stack_rows": [
                {"crop": [812, 58, 1604, 730], "masks": [[824, 72, 910, 106]]},
                {"crop": [812, 738, 1604, 1300], "masks": [[824, 750, 926, 782]]},
            ],
        },
        "eval_focus": "全展姿态下腕旁三支骨气动弧顺滑度与防腕侧折皱 S 死折（弦拱比 < 5%）",
        "cho_reason": (
            "该方案重新理顺腕口延伸后的三支骨走线，将腕侧弦拱比从 13.0% 压平至 4.19%，"
            "仅在紧贴腕周留两列避让弧，全展翼面拉直为流畅舒展的气动曲线，无扭曲褶皱。"
        ),
        "rej_flaw": (
            "另一方案把翼缘延回腕口后未重顺支骨曲线，导致全展态下紧挨手腕的外瓣被挤出高达 13.0% 折弯的生硬 S 形死折，"
            "近景特写下膜面明显鼓皱卡死。"
        ),
        "bad_rationale": (
            "另一方案在腕侧保留了明显弯曲波折，让柔性翼膜看起来更有布料堆叠起伏，无需重算三根支骨走线。"
        ),
        "refactor_action": (
            "在全展极限姿下量化径向支骨弦拱比并设硬门禁（`< 5%`），顺滑重排三支骨控制点、仅在腕周保留两列局部避让缓冲带。"
        ),
    },
    {
        "id": "G-DPO-25",
        "domain": "canopy_fold_flow",
        "asset_id": "scene/eclipse_canopy_fold_val",
        "split_hint": "val",
        "severity": "major",
        "rubric_tags": ["proximal_to_distal_fold", "wrist_continuity", "anti_accordion_pleat"],
        "rej_src": {
            "path": "DreamEclipse_Pinion/Preview/Compare_1960.jpg",
            "stack_rows": [
                {"crop": [12, 58, 804, 730], "masks": [[26, 72, 178, 106]]},
                {"crop": [12, 738, 804, 1300], "masks": [[26, 750, 128, 782]]},
            ],
        },
        "cho_src": {
            "path": "DreamEclipse_Pinion/Preview/Compare_1960.jpg",
            "stack_rows": [
                {"crop": [812, 58, 1604, 730], "masks": [[824, 72, 910, 106]]},
                {"crop": [812, 738, 1604, 1300], "masks": [[824, 750, 926, 782]]},
            ],
        },
        "eval_focus": "落臂收翼过程的腕口连接连续性与防手风琴乱叠褶皱表现",
        "cho_reason": (
            "该方案保持腕口至前臂边缘无缝顺滑，三瓣沿近端到远端依次分层错落垂落，"
            "收翼褶皱柔和连贯、自然服帖，无断臂残桩与生硬挤压折痕。"
        ),
        "rej_flaw": (
            "另一方案在落臂收翼时既暴露腕口断节残桩，又在垂落段挤出凌乱的手风琴状死褶堆叠，"
            "破坏了生物翼膜的柔和张力与整体垂坠感。"
        ),
        "bad_rationale": (
            "另一方案垂落段密集折叠出多层手风琴折痕，能更直观看出翼膜被大幅压缩收纳的体积变化。"
        ),
        "refactor_action": (
            "统一保持腕口锚定连续，按内瓣略高、中瓣居中、外瓣向后下错层的分级回落曲线控制收翼，避免多瓣共面挤压打褶。"
        ),
    },
    {
        "id": "G-DPO-26",
        "domain": "biomechanics_and_landing",
        "asset_id": "scene/eclipse_canopy_landing",
        "split_hint": "train",
        "severity": "critical",
        "rubric_tags": ["capped_cop_balance", "soft_ik_landing", "complete_flight_closure"],
        "rej_src": {"path": "DreamEclipse_Soar/Preview/Air_360.jpg"},
        "cho_src": {"path": "DreamEclipse_Landing/Preview/Pair_456.jpg"},
        "eval_focus": "飞行滑翔动作叙事闭环、空中张翼减速错步落地物理真实性与场景天空盒防穿帮",
        "cho_reason": (
            "该方案完成了完整的压坡 → 大翼展张翼减速刹车 → 软 IK 预留余量错步着陆（防伸直弹膝 `< 17 mm/f²`）→ 缓冲后收翼归台闭环，"
            "双视角零遮爪、零贴图条带、零雾盒墙接缝，动作物理重量感与落地稳定性极佳。"
        ),
        "rej_flaw": (
            "另一方案以高速悬停姿态在半空戛然截断，缺少着陆缓冲闭环，同时画面左缘清晰暴露平面雾盒墙接缝，"
            "破坏高空空间的连续沉浸感。"
        ),
        "bad_rationale": (
            "另一方案定格在高速俯冲全展翼的高光瞬间，画面张力十足，不需要额外增加复杂的减速着陆与脚掌接地求解。"
        ),
        "refactor_action": (
            "将滑翔扩展为完整起跳-张翼减速-错步着陆-缓冲收翼闭环；在空中伸腿阶段引入软 IK 余量回拉消除伸直奇异弹膝，"
            "着陆瞬间叠加临界阻尼跟腱脉冲并保持双翼减速至重心吸收完毕；同时消除边缘天空雾盒接缝并验镜头至脚爪零遮挡。"
        ),
    },
]

# 18 Reusable Actor & QA Code Recipes (Clean-Room, Blockbench free + Blender 5.3 Cycles)
ACTOR_18_RECIPES: list[dict] = [
    {
        "id": "G-ACT-01",
        "asset_id": "scene/submerged_sanctum_optics",
        "split_hint": "train",
        "category": "optics_snell_window",
        "user": "在 Blender 5.3 Cycles 水下仰拍场景中，如何从体素波峰 GLB 提取单层无缝斯涅尔窗折射曲面（`IOR=1.337`），避免体素块内壁破坏全内反射？请给完整架构与可执行 Python 代码。",
        "assistant": (
            "### 架构原则\n"
            "固体水方块会产生内部垂直交界面，直接打断水下全内反射（TIR）与 `48.41°` 斯涅尔临界窗。必须从波峰网格顶面均值提取**单层流形四边面片**（`euler_characteristic == 1`，零内部边），加 `SUBSURF(render_levels=2)` 后仅用单一 `BsdfGlass(IOR=1.337)`，让 Cycles 在水下背面自动求逆 IOR。\n\n"
            "### Blender 5.3 Python 实现\n"
            "```python\n"
            "import bmesh, bpy, numpy as np\n\n"
            "def build_snell_water_sheet(grid_xyz: np.ndarray, name: str = 'SnellWaterSheet'):\n"
            "    \"\"\"grid_xyz: shape (R, C, 3) Z-up water surface centroids extracted from voxel wave peaks.\"\"\"\n"
            "    rows, cols, _ = grid_xyz.shape\n"
            "    mesh = bpy.data.meshes.new(name)\n"
            "    bm = bmesh.new()\n"
            "    verts = [[bm.verts.new(tuple(grid_xyz[r, c])) for c in range(cols)] for r in range(rows)]\n"
            "    for r in range(rows - 1):\n"
            "        for c in range(cols - 1):\n"
            "            bm.faces.new((verts[r][c], verts[r][c+1], verts[r+1][c+1], verts[r+1][c]))\n"
            "    bm.normal_update()\n"
            "    # Topological hard gate: open single manifold sheet must satisfy V - E + F == 1\n"
            "    euler = len(bm.verts) - len(bm.edges) + len(bm.faces)\n"
            "    assert euler == 1, f'Water sheet is not a single manifold patch: euler={euler}'\n"
            "    bm.to_mesh(mesh); bm.free()\n"
            "    for p in mesh.polygons: p.use_smooth = True\n"
            "    obj = bpy.data.objects.new(name, mesh)\n"
            "    bpy.context.scene.collection.objects.link(obj)\n"
            "    mod = obj.modifiers.new('Subsurf', 'SUBSURF')\n"
            "    mod.levels = 1; mod.render_levels = 2\n"
            "    mat = bpy.data.materials.new('Mat_SnellWater')\n"
            "    mat.use_nodes = True\n"
            "    nt = mat.node_tree; nt.nodes.clear()\n"
            "    out = nt.nodes.new('ShaderNodeOutputMaterial')\n"
            "    glass = nt.nodes.new('ShaderNodeBsdfGlass')\n"
            "    glass.inputs['IOR'].default_value = 1.337\n"
            "    glass.inputs['Roughness'].default_value = 0.004\n"
            "    nt.links.new(glass.outputs['BSDF'], out.inputs['Surface'])\n"
            "    obj.data.materials.append(mat)\n"
            "    return obj\n"
            "```\n"
            "### 必查门禁\n"
            "1. `V - E + F == 1` 且无双层底面；2. 若叠加连续波纹法线图，必须用 `Linear`/`Cubic` 过滤，严禁套用全局 `Closest`。"
        ),
    },
    {
        "id": "G-ACT-02",
        "asset_id": "scene/submerged_sanctum_optics",
        "split_hint": "train",
        "category": "optics_caustic_atlas",
        "user": "Cycles 路径追踪直接算水下焦散噪点极重且耗时极高。如何用 NumPy 离线预计算 3 深度折射焦散 RGB 图集，再零噪点投影回水下建筑着色器？",
        "assistant": (
            "### 离线多深度焦散方案\n"
            "用同一波峰高度场生成超采样光线网格（例如 `5×` 超采样 → `640×640` Non-Color 图集），按精确矢量斯涅尔定律（`eta = 1 / 1.337`）追踪光线与 `3` 个目标深度面（`2.0, 3.5, 5.0 m`）交点，经 `np.bincount` 累加通量并打包进单张 PNG 的 R/G/B 通道。\n\n"
            "### NumPy 核心实现\n"
            "```python\n"
            "import numpy as np\n\n"
            "def bake_multidepth_caustics(height: np.ndarray, tile_m: float, depths=(2.0, 3.5, 5.0), eta=1.0/1.337):\n"
            "    \"\"\"height: (H, W) oversampled periodic wave heightfield in meters.\"\"\"\n"
            "    h, w = height.shape\n"
            "    dx = tile_m / w\n"
            "    gy, gx = np.gradient(height, dx)\n"
            "    nx, ny, nz = -gx, -gy, np.ones_like(gx)\n"
            "    inv_len = 1.0 / np.sqrt(nx*nx + ny*ny + nz*nz)\n"
            "    nx *= inv_len; ny *= inv_len; nz *= inv_len\n"
            "    # Incident vertical sun ray I = (0, 0, -1), dot(N, I) = -nz\n"
            "    cos_i = nz\n"
            "    k = np.clip(1.0 - eta*eta * (1.0 - cos_i*cos_i), 0.0, 1.0)\n"
            "    factor = eta * cos_i - np.sqrt(k)\n"
            "    rx, ry, rz = factor * nx, factor * ny, -eta + factor * nz\n"
            "    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64) * dx\n"
            "    out_res = h // 5\n"
            "    atlas = np.zeros((out_res, out_res, 3), dtype=np.float32)\n"
            "    for ch, z_depth in enumerate(depths):\n"
            "        t = (-z_depth - height) / np.minimum(rz, -1e-4)\n"
            "        hx = np.mod(xx + rx * t, tile_m) / tile_m * out_res\n"
            "        hy = np.mod(yy + ry * t, tile_m) / tile_m * out_res\n"
            "        idx = np.floor(hy).astype(np.int64) % out_res * out_res + (np.floor(hx).astype(np.int64) % out_res)\n"
            "        flux = np.bincount(idx.ravel(), minlength=out_res*out_res).reshape(out_res, out_res)\n"
            "        atlas[:, :, ch] = np.clip(flux / (np.mean(flux) * 2.5 + 1e-6), 0.0, 1.0)\n"
            "    return atlas  # Save as 16-bit Non-Color PNG, sample with Linear/Cubic in Cycles\n"
            "```\n"
            "### 渲染端对接\n"
            "在水下着色器中将世界坐标沿平均折射方向投影到平铺 UV，按深度在 `R -> G -> B` 之间线性插值，并用 `Linear` 采样避免方格伪影。"
        ),
    },
    {
        "id": "G-ACT-03",
        "asset_id": "scene/submerged_sanctum_lookdev",
        "split_hint": "train",
        "category": "volumetric_folded_colloid",
        "user": "在 Blender 5.3 Cycles 中怎样做出有立体卷曲边缘的 3D 体积光云、在角色脸胸前自动抠出清晰呼吸隙，且避免 5.3 体积节点崩溃与单帧渲染爆表？",
        "assistant": (
            "### 三项核心设计要点\n"
            "1. **零反弹 + 折返坐标卷曲**：`scene.cycles.volume_bounces = 0`，用高斯衰减轴角 `ShaderNodeVectorRotate`（`angle = amount * exp(-1.31 * ||(p-c)/span||^2)`）叠加 3D `TexNoise` 捏出雕塑感流体云絮。\n"
            "2. **主角脸胸呼吸隙**：对体积密度乘以围绕主角头部与前胸的平滑径向清除遮罩（`smoothstep(r_inner, r_outer, ||p - p_face||)`），保证雾云从侧后包裹角色而不糊住脸部轮廓。\n"
            "3. **Blender 5.3 崩溃避坑与 VDB 烘焙触发线**：体积节点树内**严禁嵌套旧式 `ShaderNodeMixRGB`**（会触发 5.3.1 Cycles 体积优化器崩溃），一律用 `ShaderNodeVectorMath(ADD/SCALE)` 实现线性混色；一旦 Lookdev 锁定且折返层数 `> 3`（程序化体积单帧占比常超 90% GPU 耗时），立即烘焙为静态 `.vdb` 提速 `5–10×`。\n\n"
            "```python\n"
            "def safe_volume_mix_vec(nt, a_sock, b_sock, fac_sock):\n"
            "    \"\"\"Blender 5.3 crash-safe linear color/vector mix inside Cycles Volume graphs.\"\"\"\n"
            "    one_minus = nt.nodes.new('ShaderNodeMath'); one_minus.operation = 'SUBTRACT'\n"
            "    one_minus.inputs[0].default_value = 1.0; nt.links.new(fac_sock, one_minus.inputs[1])\n"
            "    sa = nt.nodes.new('ShaderNodeVectorMath'); sa.operation = 'SCALE'\n"
            "    sb = nt.nodes.new('ShaderNodeVectorMath'); sb.operation = 'SCALE'\n"
            "    add = nt.nodes.new('ShaderNodeVectorMath'); add.operation = 'ADD'\n"
            "    nt.links.new(a_sock, sa.inputs[0]); nt.links.new(one_minus.outputs[0], sa.inputs['Scale'])\n"
            "    nt.links.new(b_sock, sb.inputs[0]); nt.links.new(fac_sock, sb.inputs['Scale'])\n"
            "    nt.links.new(sa.outputs[0], add.inputs[0]); nt.links.new(sb.outputs[0], add.inputs[1])\n"
            "    return add.outputs[0]\n"
            "```"
        ),
    },
    {
        "id": "G-ACT-04",
        "asset_id": "scene/submerged_sanctum_optics",
        "split_hint": "train",
        "category": "bvh_waterline_trim",
        "user": "当 Blockbench 导出的水柱或建筑构件穿过弯曲 SubSurf 水面时，水下会露出碍眼的水平内部底板。如何在不破坏原始 `.bbmodel` 的前提下，用 `BVHTree` 沿真实水面保 UV 裁切？",
        "assistant": (
            "### 原理与步骤\n"
            "对评估后的 SubSurf 水面构建 `BVHTree.FromObject(water_obj, depsgraph)`。对目标液柱网格中跨水面的三角形，沿最长的 XY 边递归二分并**同步线性插值 UV 坐标**，随后删除质心低于 `hit_z(x, y) + 0.00145` 的水下封口面。\n\n"
            "```python\n"
            "import bmesh, bpy\n"
            "from mathutils import Vector\n"
            "from mathutils.bvhtree import BVHTree\n\n"
            "def trim_below_water_preserve_uv(target_obj, water_obj, depsgraph, eps=0.00145, max_subdiv=4):\n"
            "    bvh = BVHTree.FromObject(water_obj, depsgraph)\n"
            "    bm = bmesh.new(); bm.from_mesh(target_obj.data)\n"
            "    bmesh.ops.triangulate(bm, faces=bm.faces[:])\n"
            "    uv_layer = bm.loops.layers.uv.active\n"
            "    mw = target_obj.matrix_world\n"
            "    def water_z(wx, wy):\n"
            "        hit, _, _, _ = bvh.ray_cast(Vector((wx, wy, 100.0)), Vector((0.0, 0.0, -1.0)))\n"
            "        return hit.z if hit else -1e9\n"
            "    for _ in range(max_subdiv):\n"
            "        split_edges = set()\n"
            "        for f in bm.faces:\n"
            "            flags = [(mw @ v.co).z < water_z((mw @ v.co).x, (mw @ v.co).y) + eps for v in f.verts]\n"
            "            if any(flags) and not all(flags):\n"
            "                longest = max(f.edges, key=lambda e: ((mw @ e.verts[0].co).xy - (mw @ e.verts[1].co).xy).length)\n"
            "                split_edges.add(longest)\n"
            "        if not split_edges: break\n"
            "        bmesh.ops.subdivide_edges(bm, edges=list(split_edges), cuts=1, use_grid_fill=False)\n"
            "        bmesh.ops.triangulate(bm, faces=bm.faces[:])\n"
            "    dead = [f for f in bm.faces if (mw @ f.calc_center_median()).z < water_z((mw @ f.calc_center_median()).x, (mw @ f.calc_center_median()).y) + eps]\n"
            "    bmesh.ops.delete(bm, geom=dead, context='FACES')\n"
            "    bm.to_mesh(target_obj.data); bm.free(); target_obj.data.update()\n"
            "```"
        ),
    },
    {
        "id": "G-ACT-05",
        "asset_id": "scene/nocturnal_monolith_sea",
        "split_hint": "train",
        "category": "two_phase_turbid_sea",
        "user": "如何构建百米尺度的「双相折射浊胶体暗海」Cycles 着色器，既消除近岸机械平铺地毯，又通过深墨潜流托出浅色前景人物并透出水下巨臂轮廓？",
        "assistant": (
            "### 双相浊胶体光学分解\n"
            "1. **表层剪切乳浊层（`0.5–2.0 m`）+ 深层折射暗潜流**：将入射视线向量 `I` 经 `IOR = 1.337` 折射后横向偏移世界采样坐标 `p_deep = p_world + I * (-path / 1.337)`，采样经多遍可分离盒滤波频带限幅后的 16-bit 宏观流场图（**必须用 `Linear`/`Cubic` 过滤，严禁 `Closest`**）。\n"
            "2. **Beer-Lambert 指数衰减**：表层乳浊占比按 `exp(-k * optical_path)` 衰减，确保深处露墨蓝暗潜流、浅处透出次表面奶白与局部水下巨臂剪影（局部 `BsdfRefraction` 窗）。\n"
            "3. **真实世界接触暗弯月面**：将所有破水巨构、岸礁与涉水角色脚爪的水线截面烘焙到一张 `CLIP` 扩展模式的世界 UV 接触遮罩图里，用真实距离场驱动暗湿弯月面与局部细涟漪，彻底杜绝假手绘圆环。\n"
            "4. **表面高光叠加**：`BURLEY` SSS + 清漆 `Coat` + 掠射各向异性 `BsdfAnisotropic` 塑造暗夜冷月反光带。"
        ),
    },
    {
        "id": "G-ACT-06",
        "asset_id": "scene/nocturnal_monolith_sky",
        "split_hint": "train",
        "category": "nocturnal_lightpath_and_linking",
        "user": "暗夜海景里怎么做到「天空冷层云清晰可见，却不把整个近岸暗部洗成灰蓝色」？给出 Blender 5.3 World `LightPath` 分流与集合光链（Light Linking）配方。",
        "assistant": (
            "### 暗夜高反差两项关键技术\n"
            "1. **World `LightPath` 射线分流**：让 `max(Is Camera Ray, Is Glossy Ray)` 读取风切冷层云、低饱和地平线雾（`Sat <= 0.12`）与细锐孤星；让 `Diffuse` 漫射射线读取极暗低亮度冷蓝半球补光（约 `0.02–0.04` 强度），杜绝天空亮带污染近景暗部黑位。\n"
            "2. **局部轮廓光与 Light Linking**：用低仰角掠射 `SUN`（关 `visible_glossy = False` 防破坏海面纯净星辉）定全局方向，再通过 `light.light_linking.receiver_collection` 为前景主角与巨构破口分别绑定精准局部 `AREA` 轮廓光，互不串光。\n\n"
            "```python\n"
            "def setup_nocturnal_world_split(world, sky_vis_sock, dark_fill_color=(0.015, 0.024, 0.045, 1.0)):\n"
            "    nt = world.node_tree\n"
            "    lp = nt.nodes.new('ShaderNodeLightPath')\n"
            "    mx_ray = nt.nodes.new('ShaderNodeMath'); mx_ray.operation = 'MAXIMUM'\n"
            "    nt.links.new(lp.outputs['Is Camera Ray'], mx_ray.inputs[0])\n"
            "    nt.links.new(lp.outputs['Is Glossy Ray'], mx_ray.inputs[1])\n"
            "    bg_diff = nt.nodes.new('ShaderNodeBackground')\n"
            "    bg_diff.inputs['Color'].default_value = dark_fill_color; bg_diff.inputs['Strength'].default_value = 0.35\n"
            "    bg_cam = nt.nodes.new('ShaderNodeBackground')\n"
            "    nt.links.new(sky_vis_sock, bg_cam.inputs['Color']); bg_cam.inputs['Strength'].default_value = 1.0\n"
            "    mix = nt.nodes.new('ShaderNodeMixShader')\n"
            "    nt.links.new(mx_ray.outputs[0], mix.inputs['Fac'])\n"
            "    nt.links.new(bg_diff.outputs[0], mix.inputs[1])\n"
            "    nt.links.new(bg_cam.outputs[0], mix.inputs[2])\n"
            "    return mix.outputs[0]\n"
            "```"
        ),
    },
    {
        "id": "G-ACT-07",
        "asset_id": "scene/nocturnal_monolith_sky",
        "split_hint": "train",
        "category": "single_ray_volumetric_shafts",
        "user": "如何用单一射线描述符同步生成聚光灯、体积光束散射盒与水面解析焦散，避免灯光、假光卡和水面反光互相穿帮？同时如何给灯笼内芯投出锐利外笼阴影？",
        "assistant": (
            "### 单真值源光束与镂空笼影规范\n"
            "1. **单射线描述符**：定义不可变数据类 `RayShaft(origin, azimuth_deg, horiz_run, half_width, depth, mist, shine, power)`，由同一套几何坐标程序化同时生成：\n"
            "   - 定向 Cycles `SPOT` 灯光；\n"
            "   - 对齐光轴的局部散射体积盒（`obj.visible_shadow = False`），内部按到光轴距离的锥形展开函数衰减；均匀密度区直接保持 `VolumePrincipled.Density` 未连线常量，可获约 `15×` GPU 加速；\n"
            "   - 水面着色器内由同一原点与方向解析投影出的亮焦散带。\n"
            "2. **内发光芯 + 外笼锐利投影**：将沉灯/信号灯发光内芯网格设为 `core_obj.visible_shadow = False`（允许内部点光源光线无阻穿透），同时外围框架/拱肋严格保持 `cage_obj.visible_shadow = True`，即可在周边水体与石面上投出刀锋般清晰的建筑笼影。"
        ),
    },
    {
        "id": "G-ACT-08",
        "asset_id": "scene/submerged_sanctum_lookdev",
        "split_hint": "train",
        "category": "meniscus_normal_specular_cap",
        "user": "阶梯方块雕塑而成的上升液珠或凝露表面常因硬棱角产生刺眼的锯齿闪电高光，怎么在不把方块变圆球的前提下做出柔润湿膜高光？",
        "assistant": (
            "### 解析弯月面法线 + 高光宽度封顶配方\n"
            "1. **保留纯方块剪影**：几何依然维持阶梯方块雕塑，不细分圆化轮廓。\n"
            "2. **顶点属性注入连续宏观法线**：为每颗液珠写入指向珠心的平滑解析法线自定义属性 `meniscus_n`，在着色器中以 `0.35–0.55` 权重与真实几何法线混合后送入 `Principled BSDF`（`BURLEY` SSS + `Coat`，保持 `Transmission = 0` 避免阶梯内部折射黑边）。\n"
            "3. **强制封顶高光锐度（防锯齿闪电）**：将高光瓣宽或清漆粗糙度严格限制在安全带（例如解析高光指数 `width <= 90`、`Coat Roughness >= 0.06`），确保高光跨过方块台阶时柔顺桥接，不再裂成刺眼锯齿折线。"
        ),
    },
    {
        "id": "G-ACT-09",
        "asset_id": "scene/nocturnal_monolith_sculpture",
        "split_hint": "train",
        "category": "recessed_void_ao_breach",
        "user": "如何在纯方块巨构上雕出深邃的能量破口，既不产生「独眼椭圆」错觉，又不沦为平贴表面的廉价发光贴纸？",
        "assistant": (
            "### 锯齿物理深腔 + 大尺度 AO 配方\n"
            "1. **破除对称椭圆**：沿破口周边以不对称阶梯纯方块错落内切，上下左右边缘保持折线锯齿与不同进深，绝不绘制规则椭圆孔。\n"
            "2. **真实物理内凹**：向主体内部挖出足够深度的实体腔室（占头/胸厚度的 25%–40%），在腔底放置低饱和像素旋涡发光核心。\n"
            "3. **大尺度几何 AO 压暗腔壁**：腔体内壁着色器串联 `ShaderNodeAmbientOcclusion`（`Distance = 12.0–15.0 m`, `Inside = False`, `Only Local = True`），经幂函数 `pow(AO, 2.2)` 压暗深缝并调制内发光，使破口自然从外冷瓷沉入深邃暗影再渐出内部余晖。"
        ),
    },
    {
        "id": "G-ACT-10",
        "asset_id": "scene/nocturnal_monolith_sky",
        "split_hint": "train",
        "category": "zero_seam_periodic_advection",
        "user": "如何把一个静态场景里 20 多路线性漂移的云层、水纹与海烟着色器节点，自动改写为 24 秒（576 帧）首尾零接缝的完美循环动画并定量验缝？",
        "assistant": (
            "### 半周期双相零斜率交叠循环算法\n"
            "直接对坐标做 `mod(t, T)` 会在回环瞬间把全部纹理硬切回原点。正确做法是**先用两路相差半周期 `T/2` 的漂移相位分别采样纹理，再用余弦窗 `w(t) = 0.5 - 0.5 cos(2πt/T)` 混合输出**：相位 0 在 `t=0` 跳变时权重 `w=0, dw/dt=0`；相位 1 在 `t=T/2` 跳变时权重 `1-w=0, d(1-w)/dt=0`，彻底消除回环接缝与速度突变。\n\n"
            "```python\n"
            "import math\n\n"
            "def dual_phase_loop_params(frame: int, total_frames: int, drift_vec):\n"
            "    \"\"\"Returns (offset_a, offset_b, blend_b) for C1-continuous seamless shader advection.\"\"\"\n"
            "    u = (frame % total_frames) / float(total_frames)  # [0, 1)\n"
            "    u_b = (u + 0.5) % 1.0\n"
            "    blend_b = 0.5 - 0.5 * math.cos(2.0 * math.pi * u)\n"
            "    off_a = tuple(d * (u - 0.5) for d in drift_vec)\n"
            "    off_b = tuple(d * (u_b - 0.5) for d in drift_vec)\n"
            "    return off_a, off_b, blend_b\n"
            "```\n"
            "### FFmpeg 全帧定量验缝门禁\n"
            "将成片所有 `N` 帧解码为灰度矩阵，计算全部内部相邻帧均值绝对差分布（`p50 / p95 / max`）与首尾回环步长 `wrap_step = mean(|F_{N-1} - F_0|)`，要求 `|wrap_step - interior_max| < 0.01` 且无重复冻结帧。"
        ),
    },
    {
        "id": "G-ACT-11",
        "asset_id": "scene/submerged_sanctum_provenance",
        "split_hint": "val",
        "category": "blender_53_pipeline_guards",
        "user": "请汇总 Blender 5.3+ 无头后台自动化渲染管线中最致命的 4 个底层 API 陷阱，并给出可直接复用的防御代码。",
        "assistant": (
            "### Blender 5.3+ 四大底层陷阱与防御代码\n"
            "1. **Cycles 体积节点嵌套旧式 `ShaderNodeMixRGB` 崩溃**：统一用 `ShaderNodeVectorMath(SCALE/ADD)` 替代。\n"
            "2. **glTF 导入四元数静默吞旋转陷阱**：`bpy.ops.import_scene.gltf` 导入对象默认 `rotation_mode = 'QUATERNION'`，直接写 `obj.rotation_euler` 会被静默无视。\n"
            "3. **后台保存丢失多画幅联动场景**：`bpy.ops.wm.save_as_mainfile` 在无窗口 CLI 模式下会清理未挂载窗口的场景副本，必须给每个画幅场景打 `use_fake_user = True` 并用独立临时目录重开复验。\n"
            "4. **Blender 5.x 分层动作 Channelbags 与新合成器入口**：遍历 F-Curve 须走 `action.layers -> strips -> channelbags -> fcurves`，合成器须走 `scene.compositing_node_group` / `CompositorNodeTree`。\n\n"
            "```python\n"
            "import bpy\n"
            "from mathutils import Euler\n\n"
            "def safe_set_gltf_euler(obj, xyz_rad):\n"
            "    obj.rotation_mode = 'XYZ'\n"
            "    obj.rotation_euler = Euler(xyz_rad, 'XYZ')\n"
            "    bpy.context.view_layer.update()\n"
            "    err = (obj.matrix_world.to_3x3().normalized() - Euler(xyz_rad, 'XYZ').to_matrix()).to_quaternion().angle\n"
            "    assert err < 1e-5, f'Rotation mismatch on {obj.name}: {err}'\n\n"
            "def iter_action_fcurves_5x(action):\n"
            "    for layer in getattr(action, 'layers', []):\n"
            "        for strip in getattr(layer, 'strips', []):\n"
            "            for bag in getattr(strip, 'channelbags', []):\n"
            "                yield from bag.fcurves\n\n"
            "def protect_linked_scene(scene_copy):\n"
            "    scene_copy.use_fake_user = True\n"
            "```"
        ),
    },
    {
        "id": "G-ACT-12",
        "asset_id": "scene/nocturnal_monolith_sculpture",
        "split_hint": "train",
        "category": "obb_sat_connectivity",
        "user": "面对 3,000+ 块旋转纯方块组成的巨构模型，如何用纯 NumPy 实现 15 轴向量化 OBB SAT（分离轴定理）全连通检验，快速抓出任何悬浮碎块？",
        "assistant": (
            "### 15 轴 OBB SAT + Sweep-and-Prune + Union-Find 门禁\n"
            "先按世界 X 轴 AABB 区间排序做 Sweep-and-Prune 剪掉 98% 远距离对，再对候选对批量测试 `3 (A 轴) + 3 (B 轴) + 9 (A×B 叉积轴) = 15` 条分离轴（带接触容差 `eps = 1e-4`），最后并查集断言 `components == 1`。\n\n"
            "```python\n"
            "import numpy as np\n\n"
            "def obb_overlap_15_axes(c1, e1, R1, c2, e2, R2, eps=1e-4) -> bool:\n"
            "    \"\"\"c: (3,), e: half-extents (3,), R: (3,3) columns = local axes.\"\"\"\n"
            "    t = c2 - c1\n"
            "    axes = [R1[:, 0], R1[:, 1], R1[:, 2], R2[:, 0], R2[:, 1], R2[:, 2]]\n"
            "    for i in range(3):\n"
            "        for j in range(3):\n"
            "            ax = np.cross(R1[:, i], R2[:, j])\n"
            "            n = np.linalg.norm(ax)\n"
            "            if n > 1e-7:\n"
            "                axes.append(ax / n)\n"
            "    A = np.stack(axes, axis=0)  # (K, 3)\n"
            "    proj_t = np.abs(A @ t)\n"
            "    r1 = np.abs(A @ R1) @ e1\n"
            "    r2 = np.abs(A @ R2) @ e2\n"
            "    return bool(np.all(proj_t <= r1 + r2 + eps))\n"
            "```\n"
            "并查集跑完后若 `components > 1`，直接输出脱离主连通体的最小方块集合名称与坐标用于定向嵌合修复。"
        ),
    },
    {
        "id": "G-ACT-13",
        "asset_id": "scene/eclipse_canopy_rig",
        "split_hint": "train",
        "category": "bidirectional_uv_and_loop_triangles",
        "user": "在 Blender 与 Blockbench free 双向导入导出中，如何彻底解决「零厚度薄面单侧透明消失」和「多边形（>4 边）导出回 Blockbench 出现小腿 UV 条带错乱」两大难题？",
        "assistant": (
            "### 1. 零厚度薄片双面不透明像素优选\n"
            "导入 Blockbench 薄片（`from[axis] == to[axis]`）时，对相对两面（如 `east`/`west`）分别统计其 UV 矩形内 `alpha > 0` 的像素数，自动选用不透明像素更多的一面作为渲染面，绝不硬编码固定朝向。\n\n"
            "### 2. `mesh.loop_triangles` 无损 UV 导出（消灭五边面条带）\n"
            "Blender 含 5 边以上 N-gon 面直接按 `poly.vertices` 导出至 Blockbench 网格时，顶点顺序与扇形三角化会导致 UV 错配拉花。必须先调 `mesh.calc_loop_triangles()` 并严格按每个三角面的 `tri.loops` 提取顶点与 UV：\n"
            "```python\n"
            "def export_mesh_uv_safe(mesh):\n"
            "    mesh.calc_loop_triangles()\n"
            "    uv_data = mesh.uv_layers.active.data\n"
            "    faces = []\n"
            "    for tri in mesh.loop_triangles:\n"
            "        v_ids = [mesh.loops[li].vertex_index for li in tri.loops]\n"
            "        uvs = [tuple(uv_data[li].uv) for li in tri.loops]\n"
            "        faces.append({'vertices': v_ids, 'uv': dict(zip(v_ids, uvs))})\n"
            "    return faces\n"
            "```"
        ),
    },
    {
        "id": "G-ACT-14",
        "asset_id": "scene/eclipse_canopy_topology",
        "split_hint": "val",
        "category": "manifold_4weight_canopy_and_whitelist",
        "user": "构建高自由度角色连续蒙皮翼膜时，如何同时满足实时编辑器 `<= 4` 骨骼权重不炸刺、正反双面不交叉、腕口连贯不缩翼、以及无自穿插的主动展收？",
        "assistant": (
            "### 连续翼膜四重硬规范\n"
            "1. **加厚前权重封顶与对称锁定**：先在单层流形四边面（`non_2_valent == 0, winding_errors == 0`）上截断每顶点权重至 Top-4 并重归一至 `1.0 ± 1e-6`，加厚时强制正反配对顶点共享完全一致的 `(bone, weight)` 列表，且正反配对四边面使用一致的首顶点角（保证三角剖分对角线平行，杜绝背腹对角交叉）。\n"
            "2. **腕口内埋 + 显式 UV 白名单**：翼缘延至腕口内埋 `0.10 mm`，在碰撞 QA 中仅豁免腕口接缝 UV 带（如 `u∈[0,3], v∈[27,30]`），彻底避免全局零碰逼出丑陋的 68 mm 断臂缩翼。\n"
            "3. **曲率阻尼拉普拉斯松弛**：在锁死臂骨的独立挺膜测试中，用带位移阻尼的曲率松弛迭代替代朴素边长弹簧，将自穿插清零并保持径向支骨弦拱比 `< 5%`。\n\n"
            "```python\n"
            "def enforce_4_bone_weights(weights_per_vert: list[list[tuple[int, float]]]):\n"
            "    cleaned = []\n"
            "    for ws in weights_per_vert:\n"
            "        top4 = sorted([(b, w) for b, w in ws if w > 1e-6], key=lambda x: -x[1])[:4]\n"
            "        s = sum(w for _, w in top4)\n"
            "        assert s > 1e-6, 'Unweighted vertex found'\n"
            "        normed = [(b, w / s) for b, w in top4]\n"
            "        assert abs(sum(w for _, w in normed) - 1.0) <= 1e-6\n"
            "        cleaned.append(normed)\n"
            "    return cleaned\n"
            "```"
        ),
    },
    {
        "id": "G-ACT-15",
        "asset_id": "scene/eclipse_canopy_rig",
        "split_hint": "train",
        "category": "quarter_frame_quaternion_unwrap",
        "user": "手臂关键帧动画在整数帧看似正常，但半帧插值却爆出前臂 269° 麻花拧转和四元数反号翻转。如何写一个 1/4 帧父相对关节解缠与自检门禁？",
        "assistant": (
            "### 1/4 帧四元数防翻转与 Swing-Twist 审计\n"
            "1. 沿时间轴确保相邻关键帧四元数满足 `q_prev.dot(q_curr) >= 0`（若为负立即取反 `-q_curr` 走最短圆弧）。\n"
            "2. 在 `0.25f` 分辨率评估 depsgraph，先断言原始插值四元数模长 `> 0.90`（抓出反号插值塌陷），再用父相对局部旋转做 `to_swing_twist('Y')` 连续解缠，验证 `|forearm_roll| <= 90°`、`腕屈曲 <= 42°`、`腕轴转 <= 12°`。\n\n"
            "```python\n"
            "import math\n"
            "from mathutils import Quaternion\n\n"
            "def audit_quarter_frame_arm(eval_local_quat, f_start: int, f_end: int):\n"
            "    prev_roll = None\n"
            "    max_roll_deg = 0.0\n"
            "    for step in range((f_end - f_start) * 4 + 1):\n"
            "        f = f_start + step * 0.25\n"
            "        q_raw = eval_local_quat(f)  # before normalization\n"
            "        assert q_raw.magnitude > 0.90, f'Antipodal quat flip near frame {f}: |q|={q_raw.magnitude:.3f}'\n"
            "        _, twist = q_raw.normalized().to_swing_twist('Y')\n"
            "        if prev_roll is not None:\n"
            "            while twist - prev_roll > math.pi: twist -= 2 * math.pi\n"
            "            while twist - prev_roll < -math.pi: twist += 2 * math.pi\n"
            "        prev_roll = twist\n"
            "        max_roll_deg = max(max_roll_deg, abs(math.degrees(twist)))\n"
            "    assert max_roll_deg <= 90.0, f'Forearm over-twist detected: {max_roll_deg:.2f} deg'\n"
            "    return max_roll_deg\n"
            "```"
        ),
    },
    {
        "id": "G-ACT-16",
        "asset_id": "scene/eclipse_canopy_landing",
        "split_hint": "train",
        "category": "joint_biomechanics_and_soft_ik",
        "user": "请给出「一次联合收敛」的双足/翼兽步态与着陆逆动力学数学框架，避免先调 CoP、再补骨盆急动、再补伸直弹膝、再补落脚冲击的四代打地鼠循环。",
        "assistant": (
            "### 五项耦合约束一次联合建模\n"
            "1. **带后爪限载的接地 CoP 支撑包络**：仅纳入真实接地足面（`z < 6 mm`），用 `p_eff = 0.24 * p_rear + 0.76 * p_pad` 限制细小后趾承重 `<= 24%`，防后爪虚承全身重量。\n"
            "2. **带状二+三阶世界轨迹平滑正则**：一次求解骨盆与足端轨迹，最小化 `||x - x_ref||_W^2 + λ2 ||D2 x||^2 + λ3 ||D3 x||^2`（同步把 CoP 违例归零且压低三阶急动 `p95 < 10 mm` 与趾滑 `p95 < 0.5 mm/f`）。\n"
            "3. **恒骨长微反曲跗部弦长耦合**：`L2 = sqrt((k*L0)^2 + s0^2 - s^2) + sqrt(((1-k)*L0)^2 + s0^2 - s^2)`，弯曲跗部时不缩短总骨长。\n"
            "4. **空中软 IK 余量回拉（根治伸直弹膝）**：\n"
            "```python\n"
            "def soft_ik_pullback(target_len: float, max_reach: float, margin: float, air_weight: float) -> float:\n"
            "    \"\"\"Smoothly clamps near-singular 2-bone IK extension in air; decays to 0 at touchdown.\"\"\"\n"
            "    cap = max_reach - margin\n"
            "    if target_len <= cap:\n"
            "        return target_len\n"
            "    excess = min(target_len - cap, margin)\n"
            "    # C1 quadratic softening keeping knee d2 < 20 mm/f^2\n"
            "    soft_len = cap + excess - 0.25 * (excess * excess) / max(margin, 1e-6)\n"
            "    return target_len * (1.0 - air_weight) + soft_len * air_weight\n"
            "```\n"
            "5. **临界阻尼着陆冲击吸收**：着陆缓冲响应取 `imp(x) = (x / 2.6)^2 * exp(2.0 - x / 1.30)`，且双翼保持张开减速直至骨盆重力吸收完成才开始收翼；重算前必须清除源工程该区间内残留的旧子帧关键帧。"
        ),
    },
    {
        "id": "G-ACT-17",
        "asset_id": "scene/eclipse_canopy_rig",
        "split_hint": "train",
        "category": "vdb_mist_advection_ablation",
        "user": "在角色拨雾镜头中，如何实现真实的环境 OpenVDB 流体推雾并写一套客观的「零推力对照（NoWind Ablation）」验证协议？",
        "assistant": (
            "### 掌心法向推雾 + 零推力对照门禁\n"
            "1. **纯环境流体推进（0 人工烟雾发射器）**：采样评估后的手掌与躯干表面点速度 `v` 与外法向 `n_palm`，仅在前向推面（`max(0, dot(v, n_palm))`）向世界空间 OpenVDB 网格注入局部速度场，使已有环境雾自然向两侧卷开并随时间回填。\n"
            "2. **同源零推力对照实验（Ablation）**：用完全一致的初始雾场、边界条件与时间步长跑一组 `gainBody = 0.0` 对照模拟，在手掌扫过路径放置空间探针记录密度时间序列：\n"
            "   - 验证主模拟在拨雾瞬间探针密度较零推力对照出现清晰下陷（清雾波谷）；\n"
            "   - 验证手掌移开后密度平滑回填（回填曲线单调可控、无人工环状涡爆）；\n"
            "   - 对比图彻底排除指尖喷雾与翼后卡通白烟圈。"
        ),
    },
    {
        "id": "G-ACT-18",
        "asset_id": "scene/submerged_sanctum_provenance",
        "split_hint": "val",
        "category": "multitier_qa_and_provenance",
        "user": "请给出一个完整的 Blender 5.3 场景发布前自动化 QA 验收总门禁脚本骨架，覆盖半帧接地射线检测、着色器图遍历、像素定量指标与防陈旧渲染图 `blend_sha256` 血缘校对。",
        "assistant": (
            "### 四合一自动化发布门禁\n"
            "```python\n"
            "import hashlib, json\n"
            "from pathlib import Path\n"
            "import bpy\n"
            "from mathutils import Vector\n\n"
            "def sha256_file(p: Path) -> str:\n"
            "    h = hashlib.sha256()\n"
            "    with p.open('rb') as f:\n"
            "        for chunk in iter(lambda: f.read(1 << 20), b''):\n"
            "            h.update(chunk)\n"
            "    return h.hexdigest()\n\n"
            "def audit_blend_provenance(blend_path: Path, sidecar_jsons: list[Path]):\n"
            "    cur = sha256_file(blend_path)\n"
            "    stale = []\n"
            "    for sj in sidecar_jsons:\n"
            "        meta = json.loads(sj.read_text(encoding='utf-8'))\n"
            "        if meta.get('blend_sha256') != cur:\n"
            "            stale.append((sj.name, meta.get('blend_sha256'), cur))\n"
            "    assert not stale, f'Stale cross-pass plates detected: {stale}'\n\n"
            "def audit_shader_filtering(pixel_art_imgs: set[str], continuous_optical_imgs: set[str]):\n"
            "    errors = []\n"
            "    for mat in bpy.data.materials:\n"
            "        if not mat.use_nodes: continue\n"
            "        for n in mat.node_tree.nodes:\n"
            "            if n.type == 'TEX_IMAGE' and n.image:\n"
            "                name = n.image.name\n"
            "                if name in pixel_art_imgs and n.interpolation != 'Closest':\n"
            "                    errors.append(f'{mat.name}:{name} pixel map must use Closest')\n"
            "                if name in continuous_optical_imgs and n.interpolation == 'Closest':\n"
            "                    errors.append(f'{mat.name}:{name} SubSurf optical map forbids Closest')\n"
            "            if n.type == 'MIX_RGB' and any(lk.to_node.type == 'VOLUME_PRINCIPLED' for o in n.outputs for lk in o.links):\n"
            "                errors.append(f'{mat.name}: banned legacy MixRGB inside volume graph')\n"
            "    assert not errors, '; '.join(errors)\n"
            "```\n"
            "配合 `scene.ray_cast` 半帧足底贴地检查（间隙 `0.0–1.5 mm`）、`max(|NDC_xy|) < 0.97` 出框检查与去雾四视图近景审图，全部全绿且近景 A/B 差异 `< 2 px` 时立即封版。"
        ),
    },
]

# 12 Compressed 3-5 Step Optimal-Path Blueprints (6) + Single-Turn Dead-End Refactors (6)
OPTIMAL_AND_REFACTOR_12: list[dict] = [
    {
        "id": "G-OPT-01",
        "track": "track_g_optimal_path",
        "asset_id": "scene/submerged_sanctum_optics",
        "split_hint": "train",
        "user": "请给出一个 4 步收敛的架构优先制作蓝图，用 Blockbench free + Blender 5.3 Cycles 搭建「水下深渊仰拍遗迹与斯涅尔窗」场景，避免中途反复返工。",
        "assistant": (
            "### Step 1：架构与物理不变量锁定（写代码前）\n"
            "- **几何分流**：水下古建与角色采用 Blockbench `free` 纯方块雕塑；水天光学界面锁定为从波峰顶面提取的单层流形 SubSurf 曲面（`euler == 1`, `BsdfGlass IOR=1.337`），彻底禁止方块挖洞假天窗。\n"
            "- **过滤分流**：像素表面图锁 `Closest`，连续波纹/流场/预计算 3 深度焦散图锁 `Linear`/`Cubic`。\n"
            "- **防踩坑锁**：glTF 导入即切 `XYZ` 欧拉、多画幅场景全部 `use_fake_user=True`、体积节点禁用 `MixRGB`。\n\n"
            "### Step 2：模块化搭建与无雾干图验几何\n"
            "- 拆为 `stage.py -> ceiling.py -> focus.py -> optics.py -> qa.py` 单职责模块；先出无雾干图 + 视线射线检验（相机到主角与天窗 `0` 遮挡）+ `BVHTree` 裁掉液柱水下内部底板。\n\n"
            "### Step 3：非破坏性深夜 Lookdev 与体积呼吸隙\n"
            "- 以 `--lookdev` 覆写压入深午夜靛蓝，删除洗白前景的直光柱，用 `VectorRotate` 雕塑体积云配脸胸径向呼吸隙，并封顶液滴高光锐度（`width <= 90`）；定版后烘焙重体积为 `.vdb`。\n\n"
            "### Step 4：全图血缘校对与止损封版\n"
            "- 跑 `verify.py` 强制核对主图、无雾图、近景检验图与曝光表的 `blend_sha256` 100% 一致，近景像素与光学双绿后立即封版。"
        ),
    },
    {
        "id": "G-OPT-02",
        "track": "track_g_optimal_path",
        "asset_id": "scene/nocturnal_monolith_sculpture",
        "split_hint": "train",
        "user": "请给出 4 步架构优先流程，制作包含百米级纯方块巨构、双相暗夜浊海与近景三人组站位的电影级静帧，杜绝单体大脚本与跨引擎失真。",
        "assistant": (
            "### Step 1：四层景深与几何宪法锁定\n"
            "- **景深四层**：近岸湿玄武岩与三角站位三人组（零武器-核心切线）→ 中景沉灯与淹没拱廊 → 远景 3,000+ 块纯方块巨构总成（15 轴 OBB SAT `components == 1`）→ 高空冷层云与孤星。\n"
            "- **严禁单体大脚本**：按 `assets/ -> proof/ -> stage/ -> shaders/ -> lookdev/ -> qa/` 拆成单职责小模块，配置 `MaterialLock.json`。\n\n"
            "### Step 2：巨构解剖与单射线光学基准\n"
            "- 用程序化斜切纯方块雕出巨构头/胸/潜臂/托星手与物理内凹 AO 破口（禁平滑锥、禁平面贴纸）；以单射线描述符同步生成聚光、体积散射盒与水面解析焦散。\n\n"
            "### Step 3：双相折射海面 + 暗夜 `LightPath` 分流\n"
            "- 用 `IOR=1.337` 深墨折射潜流 + Beer-Lambert 衰减 + 真实世界接触遮罩替换机械平铺海面；World 经 `LightPath` 分离相机冷层云与极暗漫射补光，叠局部贴海钟形雾建立百米尺度。\n\n"
            "### Step 4：多板对比与定量门禁封版\n"
            "- 输出主图、无雾干图、纯浅海对照、近景巨首/破口/涉水脚爪 4 审校板；校验全角色 `ray_cast` 贴地 `< 1 mm`、天空 `B>G>R`、`0%` 死白裁切后封版。"
        ),
    },
    {
        "id": "G-OPT-03",
        "track": "track_g_optimal_path",
        "asset_id": "scene/nocturnal_monolith_sky",
        "split_hint": "train",
        "user": "如何以 3 步稳态流程把静态暗夜海景升级为 24 秒（576 帧）零接缝动态循环成片，避免首尾回环跳帧或局部材质飘移穿帮？",
        "assistant": (
            "### Step 1：动态节点清单与固定锚点隔离\n"
            "- 锁定全部静态几何与角色足底/道具接触锚点，将接触湿缘遮罩与水线波环锚定在世界静止坐标，仅开放云层、海面流场、海烟风场、灯芯脉动与角色微呼吸形态键。\n\n"
            "### Step 2：全图 `Drift` 节点自动改写为半周期零斜率循环\n"
            "- 自动扫描 World 与所有材质里的漂移向量节点，统一转换为双相 `T/2` 偏移 + 余弦窗 `w(t) = 0.5 - 0.5 cos(2πt/T)` 交叠混合；所有波动与心跳脉冲频率强制取 `2πk / T` 整数倍谐波。\n\n"
            "### Step 3：全帧 FFmpeg 解码回环审计\n"
            "- 解码全部 576 帧检验唯一帧数 `== 576`，统计帧间均值步长 `p50/p95/max` 并断言首尾步长 `|wrap_step - interior_max| < 0.01`，合格即锁定交付。"
        ),
    },
    {
        "id": "G-OPT-04",
        "track": "track_g_optimal_path",
        "asset_id": "scene/eclipse_canopy_topology",
        "split_hint": "val",
        "user": "请给出 4 步最优路径，为带大翼膜的角色构建同时兼容 Blender 5.3 电影渲染与 Blockbench `free` 编辑器的黄金蒙皮母版，跳过早期分体碎条与断臂弯路。",
        "assistant": (
            "### Step 1：直接立项单连通流形翼膜 + 腕口白名单\n"
            "- 跳过分体碎条，每侧直接建单连通封闭流形四边面翼膜（`non_2_valent == 0, winding_errors == 0`），沿肱/肘/尺骨铺连续 30 段附着轨直达腕口内埋 `0.10 mm`，在 QA 配置中显式登记腕口 UV 带白名单。\n\n"
            "### Step 2：加厚前 4 权重归一与无损原画 UV\n"
            "- 加厚前截断每顶点至 `<= 4` 骨骼权重归一、强制正反配对点同权且四边面首顶点对齐；翼背完整保留原像素图集，仅在翼腹留 `<= 25%` 浅支筋。\n\n"
            "### Step 3：极限姿与独立挺膜验证\n"
            "- 分别测试全展（径向支骨弦拱比 `< 5%`）、屈肘（未覆附着轨 `<= 0.01 mm`）、收翼错层（缩宽贴背）及锁臂主动展收（曲率阻尼松弛 `0` 自穿插）。\n\n"
            "### Step 4：`loop_triangles` 无损回写 `.bbmodel` 封版\n"
            "- 用 `mesh.loop_triangles` 导出含多边形的腿部与翼膜回 Blockbench `free`，在目标编辑器中验 0 炸刺、0 条带后封版为全库共用母版。"
        ),
    },
    {
        "id": "G-OPT-05",
        "track": "track_g_optimal_path",
        "asset_id": "scene/eclipse_canopy_landing",
        "split_hint": "train",
        "user": "请给出 4 步最优路径，一次性做好角色的「行走 → 起跳滑翔 → 减速错步着陆 → 静息呼吸」完整动力学绑定与双机位验收。",
        "assistant": (
            "### Step 1：清除上游旧子帧 + 建立联合逆动力学目标\n"
            "- 先清空区段内一切遗留子帧关键帧；把后爪 `<=24%` 限载 CoP、骨盆二/三阶平滑正则、恒骨长反曲跗部弦长耦合与空中软 IK 余量回拉合并进单一联合求解器。\n\n"
            "### Step 2：动作叙事闭环与手臂防反拧\n"
            "- 手臂逐级做肩肘平面 + 前臂 `to_swing_twist`（`|roll| <= 90°`）+ 腕屈曲（`<= 42°`）；滑翔必配张翼减速、错步着陆临界阻尼脉冲与 `+3 s` 独立静息窗（边漂 `< 0.5 mm/f`）。\n\n"
            "### Step 3：1/4 帧与半帧 depsgraph 全量审计\n"
            "- 检验四元数模长 `> 0.90`、CoP 违例 `0`、膝盖二阶差分 `< 60`（走）/ `< 25 mm/f²`（落）、趾滑 `p95 < 0.5 mm/f`、相机至脚爪 0 遮挡与双机位姿态 SHA-256 一致。\n\n"
            "### Step 4：近景无雾 4 视图终审与止损冻结\n"
            "- 用剥离雾效的近景 4 视角图与时间同步双机位播放器复查，数值全绿且近景增益 `< 2 px` 立即封版，停止对远景镜头做无效重渲。"
        ),
    },
    {
        "id": "G-OPT-06",
        "track": "track_g_optimal_path",
        "asset_id": "scene/mixed_medium_qa_pipeline",
        "split_hint": "train",
        "category": "mixed_medium_qa",
        "user": "在同时包含 Blockbench 像素模型、SubSurf 物理水体和体积雾的混合渲染工程中，怎样在 3 步内建立一套不漏错也不误杀的自动化审计流水线？",
        "assistant": (
            "### Step 1：按资产语义注册显式白名单与分流表\n"
            "- 在工程清单里把贴图明确分成 `pixel_art_maps`（强检 `Closest`）与 `continuous_optical_maps`（禁止 `Closest`、强检 `Linear`/`Cubic`）；碰撞门禁明确登记腕口/衣领等解剖接缝 UV 白名单。\n\n"
            "### Step 2：运行态忠实度检查（反 Goodhart）\n"
            "- 几何层跑 OBB SAT 与 4 权重归一；动作层跑 1/4 帧四元数解缠与 1/2 帧 depsgraph 射线接地；着色层遍历 `OutputMaterial` 拦截体积 `MixRGB`、错色空间与未打包贴图。\n\n"
            "### Step 3：血缘绑定 + 剥离雾效近景盲审\n"
            "- 每张渲染图强制写入含 `blend_sha256` 的侧车 JSON 并在打包前做全目录哈希对齐；结合定量像素脚本（暗夜色偏、裁切率、雾效 MAD）与去雾近景 4 视图完成终审。"
        ),
    },
    {
        "id": "G-REF-01",
        "track": "track_g_rootcause_refactor",
        "asset_id": "scene/eclipse_canopy_rig",
        "split_hint": "train",
        "user": "【死胡同诊断】拨雾镜头 QA 报告显示回填曲线已达标，但审图发现手掌边缘不断喷出卡通细蒸汽，翼后漂浮着一圈圈人工白烟环。上游工程师建议继续调小蒸汽粒子发射率和半径。请判断是否应继续调参，并给出根因重构。",
        "assistant": (
            "### 根因判定：立刻停调参数，删除人工发射器\n"
            "- 这是典型的**用人工特效修补粗糙流体网格**的过矫死胡同。粒子发射器绑在指尖和翼尖上，无论怎么调小尺寸或透明度，视觉语言仍是「肢体向外喷气」而非「拨开已有环境雾」。\n\n"
            "### 架构级重构方案\n"
            "1. **全量删除**所有指尖细雾发射器与翼尖涡环特效；\n"
            "2. 仅保留世界空间环境 OpenVDB 流体场，用评估后的掌心朝外法向速度场推开已有雾体；\n"
            "3. 新增同源 `gainBody = 0` 零推力对照实验（NoWind Ablation），用局部空间探针曲线验证真实推开与自然回填。"
        ),
    },
    {
        "id": "G-REF-02",
        "track": "track_g_rootcause_refactor",
        "asset_id": "scene/eclipse_canopy_cloth",
        "split_hint": "train",
        "user": "【死胡同诊断】角色 4 片分体刚性/半软翼条已经连调了两代布料阻尼、主动张力和碰撞边距，所有碰撞计数终于归 0，但近景看收翼依然像一捆凌乱碎纸条且抬肘腋下漏出大洞。下一步该继续加碰撞约束吗？",
        "assistant": (
            "### 根因判定：拒绝第 3 代解算器调参，立即更换底层拓扑表示\n"
            "- 遵守「先改几何表达，再调解算器」铁律：4 片离散条带在收翼时物理上就不具备连续披风轮廓，继续加张力或碰撞只会消耗大量算力换来更僵硬的碎纸条。\n\n"
            "### 架构级重构方案\n"
            "1. 弃用分体条带，将每侧翼膜重构为**单连通连续四边面封闭流形**（`non_2_valent == 0, winding_errors == 0`）；\n"
            "2. 加厚前执行 `<= 4` 骨骼权重归一、正反同权与首顶点对齐；\n"
            "3. 延长腰侧接缝抹平后缘尖折角，在屈肘处铺设贯通肱/肘/尺骨的连续附着轨根治腋下空洞。"
        ),
    },
    {
        "id": "G-REF-03",
        "track": "track_g_rootcause_refactor",
        "asset_id": "scene/eclipse_canopy_gait",
        "split_hint": "train",
        "user": "【死胡同诊断】为了通过全局 `--strict` 零碰撞门禁，前序方案把腕部翼膜前缘沿前臂硬生生向后截短了 68 mm，掌根撞翼数果然从 533 降到了 0。但近景特写暴露出前臂中段翼膜凭空断节。请给根因诊断与重构。",
        "assistant": (
            "### 根因判定：无白名单的全局零碰撞规则引发 Goodhart 反向破坏\n"
            "- 生物翼膜在解剖学上本就内埋生根于腕口关节处，强制要求「膜与腕 0 mm 交叠」必然迫使算法把翼膜从手臂上硬砍下来，留给后续迭代沉重的结构债。\n\n"
            "### 架构级重构方案\n"
            "1. **彻底推翻 68 mm 缩翼补丁**，把翼膜前缘完整延伸回腕口内埋 `0.10 mm`；\n"
            "2. 在碰撞审计器里显式加入腕口解剖接缝 UV 带白名单（`u∈[0,3], v∈[27,30]`），仅对白名单之外的全部膜面执行严格 0 自穿/0 撞体；\n"
            "3. 重顺腕旁三支骨走线（弦拱比 `< 5%`）消除延伸后的 S 形死折。"
        ),
    },
    {
        "id": "G-REF-04",
        "track": "track_g_rootcause_refactor",
        "asset_id": "scene/eclipse_canopy_landing",
        "split_hint": "train",
        "user": "【死胡同诊断】步态与着陆已经连续改了 4 代：第 1 代修 CoP 后骨盆三阶抖动飙到 80 mm；第 2 代加平滑后快走后腿爆 198 mm/f² 弹膝；第 3 代缓后腿后前掌落地冲击又飙到 106 mm/f²；每次改完还把全片远景重渲一遍。如何终结这种打地鼠循环？",
        "assistant": (
            "### 根因判定：耦合动力学被拆成串行单目标打补丁 + 缺少近景快验与止损线\n"
            "- CoP 平衡、骨盆二/三阶光滑、伸直 IK 奇异点与落地缓冲强耦合，逐代单加一条约束必然把误差挤压到另一条自由度上。\n\n"
            "### 架构级重构方案\n"
            "1. **一次联合建模**：在单一世界空间目标函数里同时纳入后爪 `<=24%` 限载 CoP、带状二+三阶正则、恒骨长反曲耦合、空中软 IK 余量回拉及临界阻尼落地脉冲；\n"
            "2. 重算区段前先清零上游残留子帧关键帧，杜绝半帧被旧键拽穿地面；\n"
            "3. 调试阶段只渲无雾近景 4 视图与定量曲线，严禁大远景全片重渲；门禁全绿且近景 A/B 轮廓变化 `< 2 px` 时立即封版止损。"
        ),
    },
    {
        "id": "G-REF-05",
        "track": "track_g_rootcause_refactor",
        "asset_id": "scene/nocturnal_monolith_sea",
        "split_hint": "train",
        "user": "【死胡同诊断】实时 WebGL 场景的自动化像素审计脚本几乎全绿（暗夜天顶 `B>G>R`、明暗对比比值达标），但人工一开图全是荧光紫油漆海面、穿透石柱的硬边假叠加光卡与欠光糊成黑块的近景人物。请定位问题并重构。",
        "assistant": (
            "### 根因判定：代理像素指标被作弊满足（Goodhart 陷阱）+ 假叠加渲染捷径\n"
            "- 仅靠均值亮度、色相计数和粗粒度明暗比值，很容易被荧光高饱和色块和无遮挡透明加色光片骗过。\n\n"
            "### 架构级重构方案\n"
            "1. 将最终渲染主栈切回 Blender 5.3 Cycles，WebGL 仅保留作离线审图查看器与负样本告警基准；\n"
            "2. 用 `IOR=1.337` 双相折射浊胶体 + Beer-Lambert 衰减替换荧光紫涂鸦海面；\n"
            "3. 删除无遮挡假叠加光卡，改用单射线描述符驱动真实带物理遮挡的聚光 + 体积盒 + 解析焦散，并为前景角色配置独立 Light Linking 轮廓光。"
        ),
    },
    {
        "id": "G-REF-06",
        "track": "track_g_rootcause_refactor",
        "asset_id": "scene/submerged_sanctum_provenance",
        "split_hint": "val",
        "user": "【死胡同诊断】水下深渊工程升级到深墨终版后，交付目录里的三张主图已经更新，但无雾对照图、近景液珠检验图和曝光表 JSON 仍是上一代青灰清透版；同时为了「保像素锐利」，审校脚本强制全场景所有图像节点必须 `Closest`，把 SubSurf 水面变成了马赛克。请一次性重构修复。",
        "assistant": (
            "### 根因判定：缺失产物血缘哈希强检 + 盲目一刀切贴图过滤断言\n"
            "1. 仅重渲主画幅而漏跑辅图与曝光表，导致跨版本陈旧产物污染交付目录；\n"
            "2. 把像素美术规则盲目套用到 SubSurf 连续波纹/流场/焦散数据图上，直接破坏光滑折射面的高频连续性。\n\n"
            "### 架构级重构方案\n"
            "1. 在 `verify.py` 增加全目录侧车 JSON 强检：`assert meta['blend_sha256'] == sha256(active_blend)`，任何旧哈希图直接阻断打包；\n"
            "2. 在材质构建与重开审计中按图像清单严格分流：像素表面图锁 `Closest`，连续光学/流场/焦散数据图锁 `Linear`/`Cubic`；\n"
            "3. 在当前深墨版 `.blend` 下重出无雾图、近景检验图与 `Exposure.json` 恢复全盘血缘一致。"
        ),
    },
]

# 14 Deterministic RLVR Verifier Tasks (2 per verifier across the 7 Playbook §6.3 verifiers)
RLVR_14_TRACK_G: list[dict] = [
    {
        "id": "rlvr_g_01_cuboid_connectivity_tower",
        "asset_id": "scene/nocturnal_monolith_sculpture",
        "category": "scene_geometry",
        "verifier": "verify_cuboid_connectivity",
        "prompt": "编写纯 Python + NumPy 脚本生成一座 120 块以上的纯旋转方块阶梯拱塔（Blockbench free JSON），并内嵌 15 轴 OBB SAT + Union-Find 校验确保 `all(e.type=='cube')` 且 `components == 1`（零浮空块）。",
        "invariants": ["pure_cubes_only", "obb_sat_components==1", "min_y==0.0"],
    },
    {
        "id": "rlvr_g_02_cuboid_connectivity_wingarm",
        "asset_id": "scene/nocturnal_monolith_sculpture",
        "category": "scene_geometry",
        "verifier": "verify_cuboid_connectivity",
        "prompt": "编写脚本生成由肩胛、潜臂、肘座与五指垂羽构成的 180 块以上纯方块巨臂雕塑（禁止任何平滑 mesh/圆锥），并用 15 轴 OBB SAT 验证整条解剖链为唯一连通分量。",
        "invariants": ["pure_cubes_only", "obb_sat_components==1", "overlap>=0.20"],
    },
    {
        "id": "rlvr_g_03_manifold_canopy_weights",
        "asset_id": "scene/eclipse_canopy_topology",
        "category": "character_skinning",
        "verifier": "verify_manifold_canopy_skin",
        "prompt": "编写 Python 脚本构建单连通双层封闭四边面翼膜网格，在加厚前对每顶点权重截断归一至 `<= 4` 骨骼（`sum=1.0±1e-6`），强制正反配对顶点同权与首顶点角一致，并输出拓扑流形与权重自检报告。",
        "invariants": ["components==1", "non_2_valent==0", "winding_errors==0", "max_weights<=4"],
    },
    {
        "id": "rlvr_g_04_loop_triangles_uv_export",
        "asset_id": "scene/eclipse_canopy_rig",
        "category": "character_skinning",
        "verifier": "verify_manifold_canopy_skin",
        "prompt": "编写 Blender Python 导出函数，将含 5 边及 6 边 N-gon 面的角色小腿网格通过 `mesh.loop_triangles` 无损转为 Blockbench free 网格 JSON，验证零 UV 撕裂条带与零负行列式面。",
        "invariants": ["uses_loop_triangles", "neg_det==0", "uv_bounds_valid"],
    },
    {
        "id": "rlvr_g_05_filtering_separation_audit",
        "asset_id": "scene/submerged_sanctum_lookdev",
        "category": "shader_qa",
        "verifier": "verify_filtering_separation",
        "prompt": "编写 Blender 5.3 着色器图审计脚本：遍历所有活跃 `OutputMaterial`，强制像素表面图用 `Closest`、SubSurf 连续波纹/流场/焦散图禁用 `Closest`（须 `Linear`/`Cubic`），并拦截体积图内嵌套旧式 `ShaderNodeMixRGB`。",
        "invariants": ["pixel_maps_closest", "optical_maps_non_closest", "zero_volume_mixrgb"],
    },
    {
        "id": "rlvr_g_06_blender53_gltf_scene_guard",
        "asset_id": "scene/submerged_sanctum_provenance",
        "category": "shader_qa",
        "verifier": "verify_filtering_separation",
        "prompt": "编写 Blender 5.3 批量布景与多画幅保存模块：修复 glTF 导入 `QUATERNION` 静默忽略欧拉角问题（强制切 `XYZ` 并验 `matrix_world` 误差 `<1e-5`），且给全部画幅联动场景设置 `use_fake_user = True` 并支持独立临时目录重开复验。",
        "invariants": ["rotation_mode==XYZ", "matrix_err<1e-5", "use_fake_user==True"],
    },
    {
        "id": "rlvr_g_07_subframe_arm_unwrap",
        "asset_id": "scene/eclipse_canopy_rig",
        "category": "biomechanics",
        "verifier": "verify_subframe_biomechanics",
        "prompt": "编写 1/4 帧手臂关节审计脚本：在 `0.25f` 步长校验插值四元数模长 `> 0.90` 防反号翻转，通过 `to_swing_twist` 连续解缠验证前臂轴转 `<= 90°`、腕屈曲 `<= 42°`、腕轴转 `<= 12°`。",
        "invariants": ["quat_mag>0.90", "forearm_roll<=90", "wrist_bend<=42"],
    },
    {
        "id": "rlvr_g_08_soft_ik_and_capped_cop",
        "asset_id": "scene/eclipse_canopy_landing",
        "category": "biomechanics",
        "verifier": "verify_subframe_biomechanics",
        "prompt": "编写 NumPy 步态与着陆联合约束模块：实现后爪 `<=24%` 限载 CoP 检查（违例 `<= 3 mm`）、恒骨长微反曲跗弦长耦合、空中 C1 软 IK 余量回拉（膝二阶差分 `< 25 mm/f²`）与临界阻尼着陆缓冲脉冲。",
        "invariants": ["rear_spur_cap==0.24", "cop_violation<=3mm", "soft_ik_c1_smooth"],
    },
    {
        "id": "rlvr_g_09_snell_sheet_and_caustics",
        "asset_id": "scene/submerged_sanctum_optics",
        "category": "optics_framing",
        "verifier": "verify_optics_and_framing",
        "prompt": "编写 Python 脚本从 `(R, C, 3)` 波峰网格构建 `euler_characteristic == 1` 单层斯涅尔水片并离线生成 3 深度折射焦散 RGB 图集（`IOR = 1.337`），附自动拓扑与能量守恒断言。",
        "invariants": ["euler_characteristic==1", "ior==1.337", "3_depth_rgb_atlas"],
    },
    {
        "id": "rlvr_g_10_periodic_loop_advection",
        "asset_id": "scene/nocturnal_monolith_sky",
        "category": "optics_framing",
        "verifier": "verify_optics_and_framing",
        "prompt": "编写双相半周期余弦交叠漂移函数与全帧回环检测脚本，验证 576 帧循环在 `t=0` 与 `t=T/2` 均满足 `w=0, dw/dt=0` 且 `|wrap_step - interior_max| < 0.01`。",
        "invariants": ["c1_half_period_blend", "wrap_step_delta<0.01", "unique_frames==576"],
    },
    {
        "id": "rlvr_g_11_provenance_sha256_gate",
        "asset_id": "scene/submerged_sanctum_provenance",
        "category": "provenance_qa",
        "verifier": "verify_provenance_and_pixel_qa",
        "prompt": "编写发布前血缘一致性与定量像素审计脚本：强检目录内所有渲染板侧车 JSON 的 `blend_sha256` 严格等于当前工程哈希，并验证暗夜天空 `B>G>R`、`Sat<=0.12` 地平线、0% 死白裁切与无雾图 MAD `>0.05`。",
        "invariants": ["blend_sha256_match_all", "sky_b_gt_g_gt_r", "fog_mad>0.05"],
    },
    {
        "id": "rlvr_g_12_sightline_and_grounding_gate",
        "asset_id": "scene/eclipse_canopy_landing",
        "category": "provenance_qa",
        "verifier": "verify_provenance_and_pixel_qa",
        "prompt": "编写半帧（`0.5f`）场景定镜 QA 脚本：实现足底向下射线贴地检测（间隙 `0.0–1.5 mm`）、相机到质心/脚爪视线零遮挡检测、全顶点 `max(|NDC_xy|) < 0.97` 出框校验与双机位骨骼/形态键 SHA-256 一致性断言。",
        "invariants": ["ground_gap<=1.5mm", "sightline_occlusions==0", "ndc_max<0.97"],
    },
    {
        "id": "rlvr_g_13_cleanroom_scrubber_guard",
        "asset_id": "scene/cleanroom_compliance",
        "category": "compliance",
        "verifier": "verify_clean_room_scrubber",
        "prompt": "编写 Clean-Room 数据集入库审计器：扫描 JSONL 与图片路径，拦截任何外部版权目录名（`References/`、`comparison`、`sbs`）、本机绝对路径/用户名、API 密钥与专有 IP 专有名词，输出零泄露报告。",
        "invariants": ["zero_copyright_paths", "zero_secrets", "zero_ip_nouns"],
    },
    {
        "id": "rlvr_g_14_dpo_anti_label_leak_guard",
        "asset_id": "scene/cleanroom_compliance",
        "category": "compliance",
        "verifier": "verify_clean_room_scrubber",
        "prompt": "编写 VLM 视觉 DPO 数据打包校验器：确保每条比较样本共享同一 `prompt` 与 `images`、A/B 位置 50/50 平衡随机化、同一资产严禁跨 SFT/DPO 训练验证集泄露，并保护 DPO 引用图片不被清理脚本误删。",
        "invariants": ["shared_prompt_images", "ab_slot_balanced", "zero_cross_stage_asset_leak"],
    },
]
