# Wildsbound｜让 AI 学会制作 Minecraft 资产

**研究手册 · 2026-12-30 · 面向美术、模组开发者与本地模型维护者**

以你提供的《自然方块手绘像素去 AI 圣经》v2.0 LOCKED 为项目基线。本文给它补上模型、空间、动画、特效与训练评估。例子采用原创的「潮汐驿站」资产组。Java 1.21.5 / NeoForge 1.21.5 仅用作版本明确的示例。没有假定你的工程使用这个加载器。

**最值得先做的实验**　让同一个模型做一只只有一侧挂铃的翼兽。先要求它写出翼根、翼尖和铃铛的位置，预测收翼后哪一视图会看不到铃。再给它真实的正交图和关节坐标，只允许修改一个父子关系或一个轴心。记录修前、修后以及没给它看的背面。如果它能解释正面，却把铃绑到了世界坐标，接下来优先补父子变换题。若结构正确却认不出头，再补剪影与用色题。

## 怎样读这份手册

| 现在要做的事 | 先读 | 先交付一件什么东西 |
|---|---|---|
| 给本地模型建立最小上下文 | 01、03、09 | 一页项目指令、一张任务卡、一份通过或失败的证据 |
| 复核自然方块 | 02、04 | 旋转接缝、材质通道和派生 ID 的独立报告 |
| 做生物、NPC 和特效 | 05、06、07 | 正侧顶三视图、关键姿态、附件点列表 |
| 比较模型、规划微调 | 08、09、10 | 同题分组得分、隐藏视图与修复记录 |
| 找教程、技能文件和论文 | 11 | 108 条带用途的来源。F02–F12 为 11 个公开 SKILL.md 直达链接 |

文中 A01 等编号对应文末资料表。**作者**代表访谈和本人教程，**格式**代表指定版本的文档，**项目**代表附件约定，**建议**代表本次提出的练习或评审方法。作品集是观察材料，视频按标题、简介及公开章节索引。Cobblemon Wiki 部分页面只能通过搜索索引读取正文片段。项目分支、工具接口和第三方实现可能变化，接入时记录具体版本。本文未复审仓库、安装插件或训练权重。

## 01　先把六种知识分开

| 来源 | 可以学习的判断 | 让模型执行的任务 | 常见误学 |
|---|---|---|---|
| JAPPA [A01、A14、A15] | 整包技法一致，低分辨率下克制抗锯齿，削减不必要的体块，颜色会暗示环境归属 | 将同一矿物画成矿脉、矿块、掉落物，遮住名称让人归类。给生物删掉一排分段，再看是否更清楚 | 把任意数字阈值署名给作者 |
| Saint11 [A04–A09] | 先大色簇后小色簇，把结构明暗和反光分开，允许功能明确的细小强调 | 给每个孤点标记「眼、亮点、粒子、噪声、待查」，移除一轮后做盲比 | 将所有斜接判为错误，删掉眼神光 |
| Slynyrd [B02–B15] | 从物质形成方式、重复节奏、动态时序决定块形 | 同色板做沉积岩与断裂岩。用同一张水网分别表现静水和有流向的水 | 把俯视二维教程的固定投影和帧数直接烘入六个面 |
| Minecraft Dungeons [C01–C06] | 同一场景在制作视角和玩法视角交叉检查。特效服务于范围和危险方向 | 在第一人称、斜俯视和多人叠加下检查入口、敌人、攻击边界 | 将 Unreal 里的粒子实现或高光效果直接当 Java 资源格式 |
| Cobblemon [D01–D10] | 可动画生物需要骨骼、姿态、外观解析与发射位置共同成立 | 从根组追到口部 locator，切换形态，转头吐息，做回退测试 | 把特定模组的 Box UV 规则扩展到所有 Java 实体 |
| Blockbench 与运行时 [A02、E01–E20] | 编辑格式、导出格式、引擎注册和相机表现是四个检查点 | 保存、重新打开、导出、目标版本加载，逐级保留证据 | 用 JSON 解析成功替代游戏里看得见 |

**执行顺序**　先指定输出版本与资产用途，再写轮廓和部件关系，验证几何后分配 UV，完成底色后再做材质、动作和效果。每次发现问题先定位原因。方向错改坐标转换，贴图被拉伸改 UV，剪影塌陷改体块，亮线抢眼再改色簇。让模型同时重写四层会失去判断改动是否有效的依据。

### 一个例子贯穿全部门类

潮汐驿站负责在雾里运送信号灯。建筑用青灰板岩和旧黄铜，生物用同一青灰的较低饱和度版本。琥珀黄只出现在可互动的灯芯、信使的铃和蓄力中的杖头。照明粒子围绕灯芯，危险预警另用收束或扩张的形状。在灰度下，即使看不出颜色，仍能通过灯笼缺口、铃形与动作区分用途。这里的配色、名称和尺寸都是练习设定。

## 02　把附件转为可检查的项目规则

### 2.1 先核对证据边界

附件第 3.1 节记载 A、B、C、D、E、F、G、H、J、K 共十包、125 张母贴图、102 个方块族及封版记录。各包变体数、方块数和母图数使用的统计单位不同。不要直接相加推断遗漏。没有原始 PNG、manifest、审计器、游戏截图或封版哈希，本文保留这些记录的原意，不重新出具通过证明。

| 附件位置 | 可复核的结果 | 用于训练时如何处理 |
|---|---|---|
| §3.2 标题、§3.1 汇总 | 标题写 35，汇总写 39。第 3.2 表逐 ID 展开为 9 + 10 + 18 = 37。第 3.1 另列 4 个 yukumo_dark_timber 派生和 1 个 oasis_palm_trunk_fence，合并去重为 **42** | 将 42 个列为待比对集合，核对 manifest、兼容别名和发布树。不可据此推断仍有 42 个现存错误或自动删除 |
| §2.2、§3.1 K 包 | 自然母图主色坡 4–5 阶，K 包有 6–7 阶封版说明 | 主坡、点缀和整图总色数单独统计。K 为已记录案例，新增资产是否放宽须看分类 |
| §2.1、§3.3 叶片 | 22%–35% 为美术目标，20% 是文中校验下限。16×16 二值图分别为 **57–89** 个透明像素与至少 **52** 个 | 52–56 个标为「过最低线、未达目标」。90 个以上也标为超目标，逐帧、逐层计算，忽略图集空白 |
| §2.1、§3.3 透光 | 一般植物给出 120–210，指定树冠给出 135–205，琥珀苔地被 140–185 | 按类别取更具体的范围。不要用透明像素的蓝通道值判定叶面散射 |
| §2.2 色相与明度 | 在不同底色上给 H 一律加正数并不都变冷。文中的亮度百分比未说明 HSV V、HSL L 或相对量 | 保留项目目标，先锁定色彩空间、单位和样图。记录偏移方向与目标锚点，红褐到紫褐需检查 0° 跨界 |
| §2.3 锁边 | 三张母图同方向外缘相同，只证明变体间对应边一致。旋转会换边，边的顺序也可能倒过来 | 检查输出 UV 所得的所有相邻组合，详见 04。12 个列表项也可能只有少数不同图样 |
| §1、§2.1 LabPBR | 焦油的 140 落入散射区，按规范 (140−65)/190 ≈ 39.5%。这与发光通道分开 [E08] | 依附件将该资产目标设为 8。排查实际发亮还需看发光、光照、反射和光影实现 |

### 2.2 十包怎样转成回归题

以只读方式建立「资产、原问题、受保护文件、目标测试、画面证据」五列。已封版的 3D 文件作为保护对象。下面给出可从原文构建的考试题，未对仓库执行变更。

| 包 | 代表练习 | 最容易漏看的证据 |
|---|---|---|
| A | 风蚀砂岩顶侧转折、干裂泥壳、雷击玻璃带电态 | 远景斜带，带电→普通帧切换，芦苇上下半接点 |
| B | 巨杉纵裂、3–7 px 苔檐与 1 px 檐影、琥珀苔薄片 | 树皮方向、含水地表重复亮点、叶洞、四方向地被 |
| C | 壁炉石、钙华、透光细窗 | 大墙上的 L 形印记，窗格透明区与实体碰撞分别检查 |
| D | 海崖地衣、叠茅草、格栅、温泉石 | 地衣的稀有度，格栅实孔，原木与木板的派生归属 |
| E | 粉白珊瑚、发光壳、覆雪墙、船壳 | 厚雪的横腰线、铆钉周期和关闭发光后的底色 |
| F | 焦油泥、干灰、六棱玄武端面、熔岩支脉 | 湿洼与干脊的光滑度差异，SSS 误码，周期间的 Z 形图案 |
| G | 流沙侧面、棕榈与金合欢、绿洲清泉 | 侧面朝向、树冠洞、流向转折、水底可见度 |
| H | 树液限低权重变体，根木与矿缝苔藓 | 与 B 相接时的色温、粗细和垂藤尖端状态 |
| J | 圆顶镶嵌、雷击琉璃、岩画、织帘 | 12×12 图案边距、连续斜纹、织物派生类型 |
| K | 泄洪湿石槽、根缚砌石、青铜蜂窝 | 根须是否每格重复，格孔在远处是否糊死，色阶统计口径 |

**类别决策**　先分松散土、泥沙、草皮，织物，带皮木／根／编枝，加工木板，砌石，树叶，薄片，流体。附件对松散土禁楼梯与半砖，织物的建筑派生仅取地毯，原木类逐 ID 按清单清理，建筑木制品转由木板承接。这是 Wildsbound 的美术与玩法选择。比如在模型上画出一层泥，不会自动把基底石材分类改为泥。复核基础材质和实际玩法后再定。

## 03　给模型一种能检查的空间表达

### 3.1 先确定坐标

本手册的内部约定为右手坐标，X 向东，Y 向上，Z 向南。单位为 1/16 格，实体脚底在 y=0，正面朝北 −Z。从北向南看，屏幕向右是 −X。内部以解剖名称或明确的正负轴命名，镜头切换时不要重命名。Java 方块常以 0…16 的局部盒子表达，实体可围绕 x=z=0 展开。不同导出器对原点、正向和旋转顺序的解释需用标记物实测。

| 观察位置 | 画面坐标（右，上） | 同一条视线谁挡谁 |
|---|---|---|
| 北侧，正面 | (−x, y) | z 小的先被看到 |
| 东侧，侧面 | (−z, y) | x 大的先被看到 |
| 上方，俯视 | (−x, z) | y 大的先被看到 |
| 南侧，背面 | (x, y) | z 大的先被看到 |

**校准件**　做一个长 5、宽 3、高 2 的盒，在 +X 边放黄签，−Z 面放红点，顶面放蓝条。导出再读回三视图。若左、右错了，在输入和导出之间定义一次轴置换或符号转换。对旋转用基变换 R′ = S R S⁻¹，不能给所有欧拉角都反号。先测单轴 90°，再测两个不交换的轴。

### 3.2 先写小规格，检查完再编译

以下是教学用内部记录，描述绑定姿态下的世界坐标。它没有冒充 .bbmodel、Java 模型或 Bedrock JSON。父骨变换会带动所有子部件。演示截取 +X 侧的一根翼梁，实际资产还要补全身体、对侧、纹理和动作。

```json
{
  "id": "tide_courier_study",
  "purpose": "study",
  "units_per_block": 16,
  "forward": "-Z",
  "space": "bind_world",
  "parts": [
    {"id":"chest","parent":null,"min":[-3,6,-3],"max":[3,12,3],"pivot":[0,9,0]},
    {"id":"wing_posx","parent":"chest","min":[3,9,-1],"max":[11,11,1],"pivot":[3,10,0]}
  ],
  "markers": [{"id":"bell","parent":"wing_posx","point":[11,10,0]}],
  "probes": [{"joint":"wing_posx","axis":"z","degrees":90,"expected_bell":[3,18,0]}]
}
```

**可复算的五步**

1. 翼尖 T=(11,10,0)，肩 P=(3,10,0)，先得向量 T−P=(8,0,0)。
2. 对 +Z 转 90°，局部向量成为 (0,8,0)，加回 P 得 **(3,18,0)**。绕世界原点误算会得到 (−10,11,0)。
3. 对称平面 x=a 上，区间 [l,h] 变 [2a−h,2a−l]。本例 a=0，负侧翼梁为 [−11,−3]。转 −90° 才同样抬高。铃为非对称识别点，不参与复制。
4. 若肩到腕偏移是 (4,0,0)，腕到铃也是 (4,0,0)，腕先绕局部 +Y 转 90°，肩再绕 +Z 转 90°，从肩原点出发得 (3,14,−4)。父子次序可用这道题验收。
5. 对绑定世界坐标的点，单关节用 P+R(T−P)。层级可依次施加各级绕绑定轴心的变换，从子到父。若改用父局部矩阵，先换成本地坐标再乘父世界矩阵。绝不能把绝对位置当偏移再加一遍。

**信息不足时**　只有正视图，躯干深度可以给两套候选。例如宽高 8×6 的盒，深 3 与深 8 轮廓相同。最便宜的下一张证据是侧视图。对带内腔的模型，三张轮廓也可能相同，需补剖面、深度或旋转视图。将缺失信息记为 unknown 能避免把猜测固化为监督标签。
## 04　材质、自然方块与建筑构件

### 4.1 从一张岩石开始

**课题**　驿站的青灰板岩，远看是安静的路面，近看有一条折断的薄层，受潮处发亮。先用中灰铺底，用两个长短不同的暗块界定岩片，再从其中一块切掉一角，把受光面压短。挑一处深缝终止在图内，另一处穿过边界后在对边继续。缩回原尺寸，一秒钟先看到的是整片岩石还是一枚符号，决定是否继续。参考 [A02、A04、A05、B04、B05、B10]。

| 阶段 | 可交给模型的动作 | 评审证据 |
|---|---|---|
| 草稿 | 只用底色、暗部、受光三值。先摆 2–3 块主结构。允许边界跨砖 | 原尺寸、8 倍最近邻和 3×3 同砖墙。早期就看平铺 |
| 分面 | 深线只放到真正压住下一层的边下。删掉围满一圈的亮边和等宽暗边 | 将全部高光关掉，仍能读出叠压方向 |
| 配色 | 以项目锚色为中点，逐阶画出更冷的暗部与较暖的亮面。避免在所有颜色上机械转相同角度 | 与同区域泥、树、怪物并排，检查地面有没有抢走主角对比 |
| 变体 | 先对 X/Y 各循环位移 8 像素修中央缝，再还原。冻结共用外缘，改变内部结构，最后加入稀有生态点 | 3×3 同砖、混砖、旋转混砖及长墙远景各一张 |
| 材质 | 对岩片、干脊和湿缝分别画语义掩码，由掩码分配光滑度、AO 和高度 | 关光影、开光影、斜光、降采样。先确认底色独立成立 |

一套**练习色板**可以从深到浅取 `#293140`、`#465565`、`#66777C`、`#88958B`、`#B4B297`。这组颜色用于展示色相变化，没有取代附件引用的《跨大陆色板圣经》。例如在 256 个不透明像素中分给五阶 20、61、120、45、10 个，约占 7.8%、23.8%、46.9%、17.6%、3.9%，合计 256。可以作为直方图的一次自检。两张图有相同直方图却能分别呈现岩片与随机雪花，不能据此给出美术通过结论。

### 4.2 为不同材质指定不同的形状

| 类别 | 先表现的物理结构 | 高光与边缘 | 失败时优先修改 |
|---|---|---|---|
| 断裂岩／层岩 | 大切面与短裂缝／横向错台与薄层 | 暗缝在压边下，亮棱到断角停止 | 若像瓷砖，打断闭合裂线并放大一片主面 |
| 泥、沙、湿地 | 圆钝团块、错开的沙脊、低处水洼 | 干处漫，湿处短而集中 | 正弦纹过齐就打破同相位，保留大块平静区 |
| 木、原木、板材 | 端面年轮，侧面纵纤维，切板断茬 | 节疤绕开纤维主流，板缝深度有主次 | 如果像锁子甲，先拔除周期性闭环，再重绘纵向裂板 |
| 草皮、苔藓、覆雪 | 顶部连续，侧边跨入基底 | 项目苔檐 3–7 px，压边下 1 px 阴影，别连续画一条腰带 | 看侧墙堆叠和顶侧交界。雪帽要有厚度变化 |
| 叶簇、格栅 | 树叶留成组天空孔，格栅留结构性通孔 | 叶面内再分亮暗，孔边颜色需抗缩小污染 | 同时在亮天、暗墙和两层重叠下看轮廓。格栅不套叶片开孔率 |
| 织物、皮革、金属 | 褶皱从悬挂点出发，皮面有受力边，金属受平面朝向控制 | 布高光宽软，皮面局部磨亮，金属明暗相邻且短促 | 同色换材质，若只靠换色才能认出，回到反光形状 |
| 玻璃、水晶、发光矿物 | 透明外形、厚边、掺杂脉或核心分层 | 玻璃保留背后可读性，晶面错开高光，发光限小面积 | 暗场和关闭光影复查，排除把透明孔画成白点 |
| 砌石、窗框、门 | 大关系是开口、梁柱和砖层，局部再加砂浆 | 避免四角重复十字，高对比钉子低频使用 | 检查内外角、台阶转折、门开合和邻接面消失 |

### 4.3 变体、权重和接缝

项目的 5∶2∶1 分配给三张母图。每张都能等概率转四次时，将每个旋转项分别赋 5、2、1，总权重 32。母图边际概率为 20/32、8/32、4/32。若三组允许的旋转数为 4、2、1，想维持同样的母图比例，每个方向应取 **5、4、4**，因为三组总权重为 20、8、4。直接复制 5、2、1 会偏到 20∶4∶1。

- Java 模型的元素角度、贴图面的 UV 旋转和 blockstate 的整体旋转是三套字段。`random_y_rotation`、`base_kind`、`material_class` 属于附件描述的编译器输入。检查生成后的 `variants`、`model`、`y`、`weight` 与 `uvlock` [E03]。如果目标是让顶面纹理跟模型一起转，先以未锁 UV 的样本验证。
- 等向地面可评估四转。年轮、树皮侧面、顺流泡沫、石砌立面、垂檐、雪线和刻字先标方向。若顶面想随机而侧面要锁朝向，可做不同顶图的独立模型并共享侧图。亮部若在世界光照下翻来覆去，压低烘焙方向性，保留局部接触影。
- 对 12 个状态做有序二元组合，分别测东邻与南邻，得到 **12×12×2=288** 个边界观测。它们不是 288 个独立随机样本。额外测四砖交角、二阶缩小和同方向长墙。
- 亮度差示例为逐行比较左砖最后一列与右砖第一列，取绝对差均值。再和砖内相邻列差的分布对比。接缝差为零仍可能有亮框，接缝差非零也可能是一条正确延续的纹理。必要时看色相、透明度、线条方向和高度导数。对于法线贴图还要核对切线空间是否随面旋转。
- **反例**　三张母图的上、下边中点都是亮，左、右边中点都是暗，四角一致。只在内部换三个色块。无旋转时相接正确，转 90° 后亮边碰暗边。附带实验页和脚本都能重现这个问题。

### 4.4 流体、植物和通道

水体以附件中 B/G/H 的三套水为样本。逐帧检查静水 16×16、16 或 32 帧，对应 16×256 或 16×512。流向图 32×32、16 帧，对应 32×512。先画亮线交织的几个不规则环，再切断少数侧边，暗线错开约 2 px。让结点错峰明灭，流向另外表现。静水与流动用同一水色家族 [B03、B10、E05、E07]。

- 项目采用 alpha 115–205、`frametime=2`、`interpolate=true`。按每秒 20 个游戏刻估算，16 帧循环约 1.6 秒，32 帧约 3.2 秒。另做关闭插值的对照，确认有没有双边、脏色和末帧跳变。
- 若每帧沿流向挪 1 px，16 次只走 16 px。一个 32 px 的周期图未必回到原处。核对图样周期、实际采样区域和末帧回首帧的位移。可在保持 16 帧的前提下重设空间周期或设计闭合相位。逐帧检查底色、法线与材质的同步。
- 贴图文件无法独立注册流体行为。核对静水、流向、可选覆盖图、染色、流体渲染器和水下视图。附件用 `_flow`，Fabric 示例命名不同，以实际注册的资源位置为准。
- 二值叶片先按附件的 cutout 验收。NeoForge 1.21.5 另有 cutout_mipped 等选择 [E03]，需对比树冠远景。叶片洞、SSS、半透明是不同的控制量。不要把水、格栅和树叶都放到同一渲染层。
- 薄片地被取数量 1…4 × 朝向 4，每款 16 状态，四款 64 状态。检查每次增加一份、转角、背面可见、同面闪烁和群系着色。垂藤检查末端，双格草检查 lower/upper 的接缝与同时移除 [E02、附件 §3.3]。

| LabPBR 1.3 [E08–E10] | 格式语义 | Wildsbound 练习或检查 |
|---|---|---|
| `_n.RG` | 切线法线 X、Y。标准中 R 从左到右，G 从上到下 | 平面先用近中性 128、128。用斜光转动测试凹凸方向 |
| `_n.B / A` | B 为 AO，255 表示无遮挡。A 为高度，255 为零凹入 | 项目缝 B=185–215，面 B=255，高度 A=118–136。检查过暗与过强视差 |
| `_s.R` | 感知光滑度。给定归一化 s，线性粗糙度为 (1−s)² | 干岩 18–55，湿石 175–225，水 238–252。避免把粗糙度直接写入 |
| `_s.G` | 0–229 为介质 F0 编码，230–255 有金属语义 | 10/255≈3.92%，是常用项目起点。武器金属查表，不能用 G=10 统一全身 |
| `_s.B` | 0–64 孔隙度，65–255 为次表面散射 | 土、木、焦油按项目分类限制。叶面单独开 SSS。不可把 140 解成孔隙度 |
| `_s.A` | 0–254 对应零到最大自发光，255 被忽略 | 项目约定 255 不发光，开灯像素另写。这里的 A 与底图透明度无关 |

部分光影仅实现规范的必选部分。基岩版 MER 的打包方式另查 [F07]。新材料第一轮只做底色和必要透明度，可辨识后再加附加通道，能减少重复修改。

## 05　方块构件、物品、武器和装备

### 5.1 做一个可放置的驿站信号灯

1. **两视图剪影**　先画底座、灯芯和缺口顶盖。示例盒以方块局部坐标给出，底座 [2,0,2]→[14,2,14]，芯 [5,2,5]→[11,12,11]，顶盖 [3,12,3]→[13,14,13]，提手可用两立柱和一横梁。三个主体沿 Y 面接触。
2. **决定哪些细节值得建模**　提手洞能看穿，需几何或支持双面显示的镂空面。锈斑、压痕、铆钉尽量画在纹理上。避免两张完全共面的可见面。用背面、斜下方与相邻实心方块查漏面。只有邻块真的应当遮住的面才考虑 cullface。
3. **核对功能**　列出熄灭／点亮、朝向、放置和拾取。如果有方向箭头，朝向和随机旋转要隔离。碰撞、选框、光照、放置规则须在目标实现中另验。
4. **版本回读**　Java 1.21.5 的方块模型元素旋转使用单轴及 −45° 至 45°、步长 22.5° 的选项 [E03]。旋转提手若需任意角度和关节动画，应评估相应实体渲染或专用运行时。编辑器能摆出的角度可能无法由该导出器表示。

### 5.2 同一物品分图标、手持和展示

**16×16 黄铜信号杖图标**　用中值沿左下到右上压出杆身。先在杖头留下能辨识的开口和一个悬铃，再加较暗的彩色轮廓，在受光一侧断开部分暗边。木柄高光宽而短，黄铜紧贴暗侧留一道短亮边，灯芯保持唯一最亮点。原尺寸下与普通棍、钥匙、锤并排辨认。避免用一圈纯黑等宽线吞掉握柄 [A02、B08、F08]。

**立体版**　先定 grip（握点）、tip（杖端）、socket（挂点）和局部朝前轴。部件按握柄、金属箍、杖头、活动铃分组。先用手掌占位盒把 grip 对齐，再调视角展示矩阵。握点离手时先查展示变换与父骨，别反复改道具长度。第一人称双手、第三人称双手、GUI、地面、物品框都要看。左手镜像需额外检查文字、刃面和单侧装饰。穿戴版再检查头转、蹲伏、肩甲与背包相交 [C03、E04、E13]。

**Java 示例**　1.21.4 引入新的客户端物品入口 [E01、E04]。以下两段按 1.21.5 组织，只展示资源引用链，假定物品已注册。第一段位于 `assets/wildsbound/items/tide_rod.json`。

```json
{"model":{"type":"minecraft:model","model":"wildsbound:item/tide_rod"}}
```

第二段位于 `assets/wildsbound/models/item/tide_rod.json`。需要提供 `assets/wildsbound/textures/item/tide_rod.png`。这是带手持展示的平面图标路径。自定义立体道具再换用含几何和展示变换的模型。

```json
{"parent":"minecraft:item/handheld","textures":{"layer0":"wildsbound:item/tide_rod"}}
```

**武器动作比较题**　同一角色拿剑、矛、锤各做一组静态关键姿势。剑用跨身弧线，矛用前伸距离，锤靠较长蓄势和回弹表现重量 [B14]。记录前摇、命中、跟随、收势四个事件。以角色动作和实际玩法判定对齐为准。只改变发光颜色很难让玩家读懂攻击范围。

## 06　生物、幻想生物与 NPC

### 6.1 从现实动物得到可动结构

让模型先交付侧面负重草图与三视尺寸表。普通四足兽先定躯干、胸、骨盆、头和四个支撑点，再决定哪些关节在目标尺寸下值得分段。待机先观察胸腹呼吸、耳朵和尾巴。行走将一个循环分成脚掌接触、承担重量、离地、摆动，按参考动物标时间，检查承重一侧肩胯的变化 [C08]。步行与奔跑应使用各自的触地顺序。

- **蹄足或爪足**　先让脚底在支撑期保持世界位置稳定。原地循环预览时脚需相对根向后走，测试应补上游戏根速度。支撑漂移量可取同一脚在接触窗口内距首个落点的最大水平距离。
- **鱼与水生兽**　身体、尾柄、尾鳍组成连续链。横摆由前向后产生滞后，胸鳍表现转向和减速。侧面看尾柄有没有断裂，顶面看推进方向。在水中透明鳍还要查反面、排序与水体重叠。
- **虫、螯与多足**　先定节段复用单元，明确每对附肢归属的胸节。用相位表区分邻足，检查足尖是否跨过相邻足。复用对称结构后再单独标损伤和颜色。
- **飞行生物**　先让上臂产生主弧，再加肘、腕与翼尖跟随。上抬阶段收窄，下压阶段张开。观察翼尖轨迹与后缘折叠 [C09]。不同飞行动物有不同的运动规律，鸟类资料只提供参考。
- **表情**　静止时保住视线方向和嘴角。用眼睛颜色、眼睑遮挡或贴图切帧做眨眼试验。若必须建眼睑，检查透明面穿头和贴面闪烁。小头像可以保留独立高光。

### 6.2 原创幻想生物「雾港信翼」

设计约束为两足、前肢即翼、方头、长平尾、左翼一枚琥珀铃。**解剖左侧在本例取 +X**，面对它时落在画面左侧。对称的是骨架，铃只在这一边。设定两足在静止时承重，飞行时向腹部收起。若设定改成四足加独立翼，先画出第二对根部怎样接入胸背，再添加额外骨链。

| 部件 | 起点与从属 | 主要任务 | 极限姿态检查 |
|---|---|---|---|
| 根与胸 | 根在脚底，胸随根 | 高度、朝向、呼吸 | 站立脚底对地，起飞前后无跳点 |
| 颈、头、下颌 | 颈从胸前上部出，头带下颌和口部定位点 | 观察、张口和吐息 | 最大偏航时不穿翼根，闭口时定位点在口缘 |
| 上翼、前翼、翼尖 | 上翼铰于肩，前翼铰于肘，翼尖随腕 | 张翼改变宽度，收翼保留头部剪影 | 收翼是否插入背甲，斜俯视能否区分远近翼 |
| 翼膜 | 按关节分成几片，膜根并入同一骨组 | 提供连续面积 | 双面、翻面、极限角露缝，近共面闪烁 |
| 负重腿、脚 | 髋、膝、踝、脚掌顺序绑定 | 蹲伏、落地缓冲 | 不悬浮，支撑期间足底不滑 |
| 尾根、中段、尾端 | 从骨盆向后，次级运动逐级减弱或延迟 | 平衡与转向提示 | 转身过墙，尾端是否误穿腿 |
| 单侧铃 | 只挂在 +X 翼的标记点 | 方向辨识与到达提示 | 镜像后数量仍为一，转肩时随动，收翼不穿头 |

**翼膜易错点**　刚性盒子或平面只追随自己的骨骼。一个覆盖整片的平面不会自动同时跟随肩、肘和腕。先按折线分片并留少量遮盖，给每片定义归属，再在展开、半折、完全折叠和中间帧查缝。若运行时没有蒙皮能力，将目标限制在可实现的刚性分段。

**简化试验**　做两版冷灰剪影。甲版只有胸、头、双翼、腿和尾，乙版再加耳鳍、护甲和铃。缩到目标游戏像素高度比较。新增部件必须至少改变轮廓、承担动作、传达信息或提供连接点。细小鳞片、磨损和大多数花纹转由纹理表达。对应 [A01、A02、A15、C04、C05、C10、C12]。

### 6.3 Cobblemon 的实际分工

按检索到的创建教程 [D01]，为自定义生物选择 **Bedrock Entity、Box UV、小写命名、整数 Size**，检查每个立方体。Position、Pivot、Rotation 等可与尺寸采用不同精度。用物种名作容纳全部部件的根组，根轴心为 [0,0,0]。头骨通常用 head，若生物没有传统头部，要把视线驱动绑定到实际存在且功能合适的骨。这里描述的是该教程的兼容方案。

| 层 | 输入和职责 | 诊断办法 |
|---|---|---|
| geometry 与贴图 [D01] | .bbmodel 维护源文件，导出 .geo.json 与底图。检查骨名、盒尺寸、轴心、UV | 先看默认姿态，回读层级与材质。全身偏移优先查根 |
| species 和外观解析 [D02、D03、D07] | Resolver 将物种和形态条件关联到模型、纹理、poser 等 | 先测默认外观，再一次只加一种 aspect。无匹配时回退 |
| 动画和姿势 [D04、D08] | 动画定义运动，poser 选择站立、行走、战斗等姿态并安排附加小动作 | 禁用所有 quirk 后测试基本姿态，再逐条恢复。官方已有实体的替换另看 D08 |
| 动态和发光层 [D05、D06] | 在匹配的 UV 上替换局部图层，可单独组织发光区域 | 灰底叠层定位越界。核对亮斑是否跟随动作，其他区域是否仍透明 |
| 动作与粒子 [D09、D10] | 口、爪、铃等 locator 决定发射器位置，动作事件决定何时触发 | 头转 30°，检查发射点跟随，发射后的粒子是否按设定留在世界 |

只想学习 Cobblemon 风格时，可借用分组和状态组织方法。若要实际加载，先记录安装的 MC、加载器、Cobblemon 与配套包版本，从同版本可运行最小样例核实路径、名称和表达式。这里没有断言任一 Cobblemon 版本兼容前文的 Java 1.21.5 示例。

### 6.4 NPC 的职业如何一眼看懂

驿站有三名身高相同的 NPC。观察者换掉所有服装颜色后，仍应能指出谁负责什么。参考 [B07、B13、C07]。

| 职业 | 主剪影与材质 | 待机／工作动作 | 必测角度 |
|---|---|---|---|
| 引航员 | 高帽，横伸的短旗，防雨布肩 | 先看船再举旗，旗尾滞后 | 斜俯视帽檐不能完全遮住指向，背面也应读出旗杆 |
| 修灯匠 | 低护目镜、单侧工具包、厚围裙 | 托灯、检查、收工具 | 弯腰后手与灯芯保持距离，工具包随髋而动 |
| 搬运员 | 低头、宽肩，背后方框架中留洞 | 下蹲、抓握、起身，重物不先于手升起 | 侧面检查受力，门洞检查背架，俯视检查姓名牌位置 |

共用一套人形关节与手部挂点。职业差异优先改一处大形状、一件道具和一个动词。换装后重跑持握、坐下、转头。若 NPC 采用现有玩家皮肤渲染器，先核对其是否支持新增几何，超出皮肤的背架需要附件或专用渲染路径。

## 07　动作和粒子怎样共享一个时间表

**原创例题**　驿站信使张翼点亮信标。下表按 20 tick/s 写成相对片段，作为设计草案。目标引擎若用秒，除以 20。实际事件要与逻辑端对齐。

| tick | 角色与道具 | 发射位置和粒子 | 失败条件 |
|---|---|---|---|
| 0–4 | 肩下沉、视线移向灯、铃收近 | 灯芯出现少量向内聚拢的小方点，局部空间 | 蓄力还未完成就出现满幅闪光 |
| 5–7 | 上翼先抬，腕随后外展 | 到达标记前只显示方向，避免遮住灯芯 | 角色转向后指示仍指旧方向 |
| 8 | 杖端与灯对齐，触发一次 | 杖端短闪，灯芯释放边界环。环中心留在触发时的世界点 | 命中提示早晚一拍，暂停恢复后重复触发 |
| 9–14 | 翼端超越后回落 | 亮片远离中心，尺寸缩小，留少量暗烟 | 发射器移动把整团已释放粒子拖走 |
| 15–22 | 收势回待机 | 停发，存量消散。中断或卸载时清掉持续发射器 | 退场后仍持续生成，叠加使地面动作不可读 |

**制作顺序**　先做一张高对比形状图，再画淡入、峰值、破碎、消失四种状态。分别控制发射率、寿命、速度、尺寸和透明度。横扫表现弧线，前刺突出方向，范围提示应匹配危险区域。Dungeons 的护盾形状是设计案例 [C02]，若玩法判定为圆，棱角变化不能误导安全距离。

**成本估算**　稳定发射的屏幕内存活数可粗估为每秒发射数 × 平均寿命 × 同屏发射器数。例如 24/s × 0.5 s × 8 ≈ 96 个，再单独计入瞬时爆发。粒子总数相同，大贴片、多层半透明和高覆盖率的开销仍可能更高。分别测一只、八只、入口前人群密集三种场景的帧时间、峰值可见数和提示可读性。降级优先收掉余烟，保留玩法预警。

| 目标 | 制作路径 | 切勿混用 |
|---|---|---|
| Java / NeoForge 1.21.5 [E06] | 粒子类型、客户端 provider、粒子描述和贴图列表。按生命周期更新帧或外观，核对生成事件 | JSON 图集列表自身不能描述所有运动 |
| Bedrock [E14–E17] | Snowstorm 做发射、运动、曲线与 billboard，实体资源声明效果，动画以定位点触发 | 编辑器预览无法证明游戏内引用、动作触发成功 |
| Cobblemon [D09、D10] | 以其支持的 Bedrock 风格效果接入动作，检查 locator 与发射空间 | 核对具体版本支持的组件和表达式 |
| GeckoLib [E18、E19] | 先按主版本确认导出方式和动画事件处理，再由目标实现生成效果 | 不要把不同主版本事件 API 与基岩版自动播放机制混装 |

## 08　从资料检索到本地模型训练

### 8.1 区分模型本身、工具增强和实际交付

找到了两类直接有用的研究。MineAnyBuild 和 Luban 研究 Minecraft 世界里的建造与验证 [G01、G02]。基础空间能力、多视图和程序化推理研究 [G04–G09] 则提供了更小的诊断单元。它们没有证明某个模型已能稳定制作 Wildsbound 的 Blockbench 实体。下述实验用于测量这个迁移过程。

**A 组，闭卷**　同一模型只读任务、轴约定和输出结构，不用工具。用于衡量提示条件下的基本空间变换、投影与不确定性判断。

**B 组，规则辅助**　加入本项目常驻说明和最多两张同类练习卡，不含本题答案。测规则调用能否改善正确率。不要把示例中的精确坐标拿来当测试题。

**C 组，工具辅助**　允许计算几何、验证 JSON、渲染多视图，并在同一修复预算下提交补丁。记录是否用了计算器、渲染器和视觉模型。这组分数衡量整条制作流程。

**D 组，实际交付**　将通过结构检查的作品放入目标游戏，由评审者盲看隐藏视图与实际动作。另设一个检查人做运行时加载、姿态、材质和碰撞验收。保留首次尝试和修复后两个结果。对没有运行过的项目填写「未测」，不可折算为通过。

| 能力 | 题目 | 机器可判 | 视觉或游戏复查 |
|---|---|---|---|
| 方向与旋转 | 单侧铃、镜像翼梁、父子挂点 | 区间、点坐标、相对距离 | 左右互换、极限姿态 |
| 遮挡与信息不足 | 正侧重建、隐藏空腔、前后遮挡 | 已知投影、可见编号、是否唯一 | 留出背面、俯视与剖面 |
| 体积与接触 | 提手、板脚、收翼、落地 | 包围盒初筛、接触点、漂移 | 转角穿模、滑足、重心 |
| UV 与材质 | 旋转 90° 的面、镜像文字、湿与干 | 尺寸、边界、Alpha、通道 | 实际纹理方向、角色与地面分离 |
| 视觉语言 | 同一套灯、道具、制服与首领 | 色板分布和重复率作提示 | 遮名识别、职业区分、系列一致性 |
| 时序和性能 | 抬杖后点灯、多人同时释放 | 触发次数、事件误差、存活量 | 危险读秒、拖影、帧时间 |

**评测细节**　静态轴对齐包围盒适合筛选疑点。转动后的长翼用包围盒可能误报，应复查有向盒、实际网格或多视图。相邻骨的少量有意交叠可按部件对记录。轮廓 IoU 只在镜头标定与目标一致时使用，分别报告各视图的交并比和最差视图。用宽松的形状代理度量开放创作时，同时保留主观偏好。

### 8.2 先采集纠错样本，再决定是否需要微调

1. **选取自有或获准样本**　把成品、草稿、失败稿和修改理由配在一起。保留来源、可用范围、版本和作者标记。公开网页先进入链接索引，训练区只收权利清楚且确实需要的内容。附件中的历史分数和模型名称不作为质量标签。
2. **采集同一资产的观察包**　固定画布和相机，保留正、侧、顶、背、两张斜视，附灰模、材质、关节编号、关键帧时间、遮挡掩码、轴约定与世界比例。UV 图另存。划分输入视图和评估保留视图，禁止通过文件名或注释泄露答案。
3. **造可逆错误**　只移动一个肩轴、交换一个 UV 角、丢掉一层透明、错误打开随机旋转、写错一个散射值或把挂点绑到父骨。记录可执行的最小反向补丁。每条先自动验证修复确实恢复目标，再请人看关键画面。
4. **按资产族分组**　先分训练／验证／盲测，再做镜像、重染和裁剪。同一骨架、同一母图、同一纹理族、同一原始模型的各视角放在同一组。建议预留完整的新体型、新材质与跨区域组合，避免只学会套原型。
5. **先检索，后比较训练收益**　若错误来自版本字段，更新检索资料和校验器。若同类结构错误在不同资产族反复出现，且有足够正反例，再训练「输入→紧凑规格」「故障与证据→局部补丁」。保留语言格式与图像判断的分项成绩，避免把工具执行提升写成权重学习。
6. **训练输入和标签隔离**　输入只含可见事实、需求、版本、约束和允许操作。监督目标只含结构或补丁。优劣对须同题、同预算，标出偏好的可见原因。训练后用冻结题集重测，报告退化项、有效样本数和每次成本。

可用于本地记录的单条样例，以下为人为构造的修复数据。字段并非任何引擎的原生格式。

```json
{"family":"wing_courier_a","split":"train","rights":"original_exercise","input":{"unit":"1/16 block","part":"wing_posx","bind_tip":[11,10,0],"socket":[3,10,0],"bad_pivot":[0,0,0],"rotation_z":90,"observed_tip":[-10,11,0]},"target":{"op":"set_pivot","part":"wing_posx","value":[3,10,0]},"private_check":{"tip_after":[3,18,0],"invariants":["uv","other_wing","bell_count"]}}
```

序列化训练请求时剥离 `target` 和 `private_check`。模型输出只学补丁。偏好评审比较两个都能运行的结果，例如正确持握且只动一处与正确持握却破坏背面纹理。涉及美术分歧时记录「无法区分」，不要硬造偏好。

### 8.3 小规模试点与效率指标

建议先做 **6 组，每组 4 个任务**。各组选一个新建、一次参考转译、一次局部修复、一次改变用途。24 个任务可检查制作流程，样本量不足以证明泛化。用同一模型、量化、上下文、硬件、版本、随机种子策略和修复预算比较 A/B/C，在 D 组做成品验收。

| 组 | 四项任务 |
|---|---|
| 自然 | 青灰板岩，潮湿变体，消除斜纹，转作立墙 |
| 建筑 | 信号灯，窗格，邻面消失修复，改成悬挂灯 |
| 动物 | 四足驮兽，水栖变种，修步态，背负货箱 |
| 幻想 | 信翼，长尾近缘种，修单侧铃，收翼过门 |
| NPC | 引航员，修灯匠，修背包穿插，改坐姿 |
| 物品和特效 | 杖图标，立体手持，修口部粒子拖尾，改多人低开销版本 |

随附的 `Wildsbound_MC_Tasks.jsonl` 一行一题。把 `input` 与题号交给执行模型，资料辅助组可另给 `references`。将 `review_only` 交给评审端，里面含检查要点和部分数值答案，不能混入盲测上下文。每组的后续练习可使用同组已保存的源稿。比较不同模型的修复能力时，给它们相同的冻结起点。24 题是开放制作任务，由人和工具共同评审，与第 10 章的自动判分数值题分开。

按任务记录首次可加载率、首次语义正确率、两轮内修复率、每件人工修订分钟、端到端中位耗时与 P95、模型输入和输出 token、工具调用与重渲染次数。**单位合格资产成本 = 全部尝试的时间合计 ÷ 最终合格件数**，分母为零时报告无合格件。把失败尝试的成本留在分子里。美术盲评用 0–2 分分别评轮廓、材质、用途、动作、系列一致性，0 为错误或读不出，1 为需解释，2 为在目标视角直接读出。不适用项独立剔除。硬性导出失败不能被平均分抵消。

## 09　模型、技能和工具怎样配合

### 9.1 本地优先的最小组合

| 任务 | 优先读 | 第一轮去做什么 |
|---|---|---|
| 原版像素图 | F08、A02、A04，对应 B 系列 | 让模型提交色板和有名称的形状修改，程序处理重复排布 |
| 纯文本生成几何 | F09 或 F10，配 F11 | 写少量有父子的盒，编码器生成文件，再独立验证 |
| 已有模型修补 | F02–F06，配 F15 或 F17 | 回读当前工程格式、骨名与 UV，仅编辑目标部件 |
| 无界面批量检查 | F16、F11 | 先拿校准件试验导出、贴图读取、结构验证和多视图是否真的可用 |
| 粒子、动作、PBR | F01 的粒子条目、F06、F07，配 D09 或 E06、E08、E14 | 先选运行时，再决定关键帧回调和通道格式 |
| 本地运行环境 | F18–F24 | 将项目规则常驻，长篇教程按任务取用，几何计算由脚本完成 |

**Oh My Pi**　随附的 AGENTS.md 是给本地项目的独立工作说明。在新试验目录使用，已有同名文件时手动合并相关段落，保留工程现有规则。把手册和附件放进同一个资料目录。每项任务先取一段项目规则、一个针对性的作者例子和一个失败反例。第三方技能先查依赖、可读写范围、许可证和外部调用，按需选择。不要把所有外部仓库的常驻指令拼接到一起。公开技能只是阅读与改造入口，本次没有安装它们。

**Blockbench**　无界面路线可参考 F16 维护者列出的 `bbmodel_edit`、`bbmodel_validate`、`bbmodel_validate_animations`、`bbmodel_contact_sheet`。桌面路线 F17 列出 `get_project_state`、`get_elements`、`capture_screenshot` 等。先列本机实际可用工具，不要把不同插件的调用名混用。用不对称校准件做一次「写入→保存→重新打开→导出→截图」。无界面渲染的材质、透明和动画可能与游戏不同。Blockbench 5.0 将组数据与 outliner 层级分离 [E11]，直接拼旧版 JSON 前先查版本。

**单模型也能启动**　能看图的本地模型可以同时做规格与看图复核，但要把第二轮输入换成实际导出结果，去掉第一轮的自我评价。纯文本模型可以读关节坐标、可见面 ID、投影尺寸、连接关系、边界统计与测试日志。没有图片输入时由人审剪影和艺术表现。含截图工具的 MCP 只负责交付画面，是否真的送入视觉模型还要验证 [F17、F22]。

**减少上下文和重绘**　把固定的大对象保存到文件，模型每轮只读变动部件及其父、子和受影响的 UV 岛。稳定 ID 配合局部补丁。改色不重算骨架，改肩轴重测子树和动作，改整体像素密度重测全图 UV。每次退回只列最有影响的三个缺陷，包括证据坐标、影响视图、期望变化和必须保留的对象。只要变更进入发布步骤，就重跑目标工程完整测试。

### 9.2 三条可直接给模型的任务

**地表**　「制作一族潮湿板岩。先输出三值布局、方向性和变体权重。保留一圈兼容边。给出同砖 3×3、混砖、旋转压力测试和最显眼的三个接缝。若无法渲染，交出可复算的边缘数据。禁止修改封版模型。」

**生物**　「设计两足翼兽，左翼挂一枚铃。先明确正向、各视图横轴和解剖左侧。提交胸、翼、头、尾的绑定盒与肩、腕、铃坐标，预测抬翼后的位置。只让左侧出现铃。把无法从参考确定的深度列成候选。回看正侧顶与一张未参与设计的背斜视。」

**修复**　「持杖 NPC 的杖头在第一人称没问题，第三人称左手滑动。先检查两种显示变换、挂点、父骨和动画叠加。返回第一处能解释现象的差异、最小补丁及右手和 GUI 的回归证据。不要改纹理或重建整个角色。」

## 10　运行随附的本地实验

使用 Python 3.9 或更新版本，脚本仅用标准库。除 `ask` 外均离线。每次新建不同目录，避免覆盖旧结果。将命令中的文件名替换成实际文件位置。在 Windows 若使用 Python 启动器，可将 `python3` 换成 `py -3`。

```bash
python3 mc_spatial.py selftest
python3 mc_spatial.py audit NATURAL_BLOCKS_DEAI_PIXEL_ART_AND_CATEGORY_BIBLE.md
python3 mc_spatial.py make run01 --each 12 --seed 314
```

`run01/questions.jsonl` 是给模型的逐行题目，`run01/key.jsonl` 仅供评估。仅向被测代理提供题目，将答案和评分器放在它无法读取的位置。推荐从外部逐题发送，单题独立上下文。更换种子只会更换数值，不会测试新题型。

若本机已有 Ollama 和已下载的本地模型，可先用下面的 Python 命令测试 4 题。请把 MODEL_NAME 换成本机模型名。该入口只请求 127.0.0.1:11434 的聊天接口，使用 JSON 模式和温度 0，不会拉取权重。请选本地模型，服务端的实际运行位置由你的部署配置决定。

```bash
python3 mc_spatial.py ask run01/questions.jsonl preview.jsonl --model MODEL_NAME --limit 4
python3 mc_spatial.py ask run01/questions.jsonl predictions.jsonl --model MODEL_NAME
python3 mc_spatial.py score run01/key.jsonl predictions.jsonl
```

非 Ollama 模型可以直接按 `{"id":"S314-00001","answer":[1,2,3,4,5]}` 的结构输出，数字仅示意。逐行 ID 须匹配，值可为整数、整数数组或字符串 `"unknown"`。评分按题精确匹配，缺失记错，重复或陌生 ID 报错。仅跑四题的输出不能当作完整成绩。自动请求另记输入、输出 token（服务有返回时）、耗时和返回结构。接口失败时保留已完成的行，新一轮换输出文件名。

| 题型 | 对应故障 |
|---|---|
| mirror | 镜像区间未交换端点，或漏移枢轴 |
| pivot | 绕原点旋转，肩膀脱开 |
| hierarchy | 父子次序颠倒，铃铛离开翼端 |
| views | 正面与侧面符号混乱，旋转后俯视位置错误 |
| occlusion | 把后面的护甲当作最前层 |
| contact | 根运动和腿运动没有同时补偿，导致滑足 |
| uv | 90° 或 270° 转向后宽高占地错误 |
| ambiguity | 面对没有深度信息的正视图仍强猜数值 |

**手工接缝测试**　把下面的三张简化标量网格保存为 `edges.json`。运行 `python3 mc_spatial.py seams edges.json`，应得到原始外缘一致、288 次检查、144 次边界差值非零。这是数学反例。脚本也接受三张同尺寸的 N×N 灰度数值矩阵，值域 0…255，不直接读取 PNG。它不会发现全部纹理重复、颜色差、切线法线或透明排序问题。

```json
[
  [[0,1,0],[2,0,2],[0,1,0]],
  [[0,1,0],[2,1,2],[0,1,0]],
  [[0,1,0],[2,2,2],[0,1,0]]
]
```

脚本自测只检验数据产生、数学恒等式和评分逻辑。此次用模拟接口核验了请求与评分，包括错误 ID 和错误答案，没有拿实际模型跑出能力分数。文本空间题也不测真实看图、像素审美或引擎性能。下一轮最有信息量的测试是同一资产的隐藏视图和游戏实机录制。

## 11　带注释的资料目录

共 108 个不同链接。每条写明读它要解决的问题，方便本地检索。离线实验页提供按编号、作者、类别和关键词筛选，以及导出当前选中范围的 JSONL 功能。导出的内容为索引与中文研读提示，网页原文、图像、模型和第三方代码仍由原站提供。研究编号用于追溯原任务，具体练习和阈值依本手册说明区分。


### A　原版风格与像素基础

| 编号 | 来源 | 阅读重点与练习 |
|---|---|---|
| A01 | [JAPPA · Try the new Minecraft Textures](https://www.minecraft.net/en-us/article/try-new-minecraft-textures) · 作者访谈 | 先读重做纹理的反馈，再读整包统一和减少碎方块的建议。用同材质三件套检查风格是否跑偏。 |
| A02 | [Blockbench · Minecraft Style Guide](https://blockbench.net/wiki/guides/minecraft-style-guide/) · 工具指南 | 从模型数量、轮廓、UV、混合像素密度一路读到物品、方块、实体的不同排色法。用作评审词典。 |
| A03 | [Blockbench · Overview & Tips](https://blockbench.net/wiki/guides/blockbench-overview-tips/) · 工具指南 | 核对坐标、枢轴、变换空间和 UV 操作。先放一个有标记的不对称立方体校正视角。 |
| A04 | [Saint11 · Cluster Sketching and Painting](https://saint11.art/pixel_art_articles/article2/) · 作者教程 | 从大色块逐步切小。对角弱连接、孤点的反例尤其适合训练审核模型区分噪声与眼神光。 |
| A05 | [Saint11 · Basic Shading](https://saint11.art/pixel_art_articles/article4/) · 作者教程 | 先标体面、投影和反光，再做低分辨率取舍。用圆枕式阴影反例审查石块与脸。 |
| A06 | [Saint11 · Pixel Art Tutorials](https://saint11.art/blog/pixel-art-tutorials/) · 作者教程 | 图解总库。按物体、材质、运动检索，制作一题一失误的练习卡。 |
| A07 | [Pedro Medeiros · Rock Formations](https://lospec.com/pixel-art-tutorials/rock-formations-by-pedro-medeiros) · 图解索引 | 对照山体、岩层和碎石的尺度，缩到方块时仅保留一种主结构。 |
| A08 | [Pedro Medeiros · Animating Water](https://lospec.com/pixel-art-tutorials/animating-water-by-pedro-medeiros) · 图解索引 | 观察水体的形变与时序。用首尾拼接检查突跳。 |
| A09 | [Pedro Medeiros · Making Tiles](https://lospec.com/pixel-art-tutorials/making-tiles-by-pedro-medeiros) · 图解索引 | 用接边和重复图案反查单砖设计。具体锁边宽度由项目决定。 |
| A10 | [Pixel Joint · cure 的 The Pixel Art Tutorial](https://pixeljoint.com/forum/forum_posts.asp?PD=0&TID=11299) · 社区教程 | 训练辨认锯齿、带状阴影、抖色过量和色簇破碎，要求给出坐标与局部修正。 |
| A11 | [Aseprite · Tiled Mode](https://aseprite.org/docs/tiled-mode/) · 工具文档 | 横向、纵向、双向平铺分别看。适合先排除明显接缝。 |
| A12 | [Faithful 32x Texturing Guidelines](https://docs.faithfulpack.net/pages/textures/f32-texturing-guidelines) · 项目指南 | 对照高分辨率重绘如何保持原物体识别点。勿把其 32× 数值照搬到 16×。 |
| A13 | [我的世界中国版 Wiki · Blockbench 建模、纹理与动画](https://mcwiki.easecation.net/wiki/guide/blockbench.html) · 中文教程 | 给中文操作者查界面术语和步骤，导出约定以目标引擎为准。 |
| A14 | [JAPPA · Caves & Cliffs Dev Q&A](https://www.minecraft.net/en-us/article/caves---cliffs--part-i--dev-q-a) · 官方访谈 | 看 Jasper 关于色彩理论和像素基础的回答。将非 MC 练习与游戏内评审配对。 |
| A15 | [Mojang · Meet the Phantom](https://www.minecraft.net/en-us/article/meet-phantom) · 官方访谈 | 研究减去分段和嘴部方案、颜色暗示世界归属的取舍。练习删件后重测轮廓。 |

### B　Slynyrd 专题

| 编号 | 来源 | 阅读重点与练习 |
|---|---|---|
| B01 | [Slynyrd · Pixelblog 全目录](https://www.slynyrd.com/pixelblog-catalogue) · 作者目录 | 从目录按素材和动作找教程。优先跟做同一物体的不同状态。 |
| B02 | [Slynyrd #2 · Texture](https://www.slynyrd.com/blog/2018/2/15/pixelblog-2-texture) · 作者教程 | 在同一轮廓里换石、木、金属，观察明暗块形状怎样改变材质识别。 |
| B03 | [Slynyrd #10 · Water in Motion](https://www.slynyrd.com/blog/2018/10/12/pixelblog-10-water-in-motion) · 作者教程 | 先设计波峰的间隔和循环，再加局部破碎与飞溅。区分侧视波形和俯视水纹。 |
| B04 | [Slynyrd #13 · Rocks](https://www.slynyrd.com/blog/2019/1/22/pixelblog-13-rocks) · 作者教程 | 先定地质、母岩和剪影，小尺寸用大块切削。对照沉积层与破裂巨石。 |
| B05 | [Slynyrd #20 · Top Down Tiles](https://www.slynyrd.com/blog/2019/8/27/pixelblog-20-top-down-tiles) · 作者教程 | 先排一张可重复的安静底砖，再加过渡与变体。测试四角交汇。 |
| B06 | [Slynyrd #21 · Top Down Objects](https://www.slynyrd.com/blog/2019/9/18/pixelblog-21-top-down-objects) · 作者教程 | 从地表中分离道具，检查上表面和投影怎样提示高度。 |
| B07 | [Slynyrd #22 · Top Down Character Sprites](https://www.slynyrd.com/blog/2019/10/21/pixelblog-22-top-down-character-sprites) · 作者教程 | 比较侧向和斜俯视下头、肩、衣摆与手中工具的可见面积。 |
| B08 | [Slynyrd #24 · Items](https://www.slynyrd.com/blog/2019/12/21/pixelblog-24-items) · 作者教程 | 提取小图标最重要的负空间和动效。练习同族道具在一格中的区分。 |
| B09 | [Slynyrd #33 · Wind Effects](https://www.slynyrd.com/blog/2021/7/16/pixelblog-33-wind-effects) · 作者教程 | 把风向交给羽屑、叶片或布带表达，观察节奏与消散。 |
| B10 | [Slynyrd #43 · Top Down Tiles Part 2](https://www.slynyrd.com/blog/2023/3/26/pixelblog-43-top-down-tiles-part-2) · 作者教程 | 分层地表、岩壁、沙纹和水网。看断开的亮线、偏移暗线及低帧数时序。 |
| B11 | [Slynyrd #44 · Top Down Trees](https://www.slynyrd.com/blog/2023/5/22/pixelblog-44-top-down-trees) · 作者教程 | 先画一团树冠再组织次级叶团，检查树冠边缘和透空。 |
| B12 | [Slynyrd #45 · Bricks, Walls, Doors, and More](https://www.slynyrd.com/blog/2023/7/21/pixelblog-45-bricks-walls-doors-and-more) · 作者教程 | 区分承重边与装饰缝。用门洞、墙角检查砌块节奏。 |
| B13 | [Slynyrd #50 · Human Walk Cycle](https://www.slynyrd.com/blog/2024/5/24/pixelblog-50-human-walk-cycle) · 作者教程 | 对照接触、过渡和重心变化，迁移到两足 NPC 时补查侧面滑足。 |
| B14 | [Slynyrd #56 · Top Down Character Attack Animation](https://www.slynyrd.com/blog/2025/5/23/pixelblog-56-top-down-character-attack-animation) · 作者教程 | 比较剑、矛、锤的预备、挥动、跟随和恢复。提取关键姿态后再定实际命中时刻。 |
| B15 | [Slynyrd #57 · Knights, Monsters, & Castles](https://www.slynyrd.com/blog/2025/7/28/pixelblog-57-knights-monsters-amp-castles) · 作者教程 | 从基础人台到装备剪影，观察骑士、怪物和建筑如何共享世界观。 |

### C　地下城、职业与生物动作

| 编号 | 来源 | 阅读重点与练习 |
|---|---|---|
| C01 | [Mojang · The Road to Dungeons](https://www.minecraft.net/en-us/article/the-road-dungeons) · 官方访谈 | 关注团队在第一人称搭建、回到斜俯视测试的过程。用墙高和拐角验证角色遮挡。 |
| C02 | [Chris Nordgren · Dungeons VFX](https://www.vfxapprentice.com/blog/mojang-vfx-of-minecraft-dungeons) · 作者访谈 | 看像素密度、爆炸、护盾形状、光晕取舍。六边形是一个案例，面积提示以玩法为先。 |
| C03 | [Mariana Salimena · Nether DLC armor and weapons](https://marianasalimena.artstation.com/projects/klOQ5A) · 作者作品 | 对照盔甲迭代、武器概念与材料来源。练习先做三个外轮廓。 |
| C04 | [Ben Exell · Hidden Depths Mobs](https://benxl.artstation.com/projects/8e49ZG) · 作者作品 | 观察水域敌人与首领在头部、附件、鳍和轮廓上的区别。 |
| C05 | [Ben Exell · Jungle Awakens Mobs](https://benxl.artstation.com/projects/YekwN6) · 作者作品 | 研究植物题材的躯干主块、伸出枝条与关节留白。 |
| C06 | [Ben Thomas · Hidden Depths 3D / 2D](https://benarthomas.artstation.com/projects/WKAWEJ) · 作者作品 | 对照二维设计和立体道具，练习图标与实物共享识别点。 |
| C07 | [Mojang · Peter Sheff 的 Goblin Chef](https://learn.microsoft.com/en-us/minecraft/creator/documents/makerseriesmakingthegoblinchef?view=minecraft-bedrock-stable) · 官方教程 | 从职业设定到体块、颜色、姿势和动画。适合做人形 NPC 全流程课。 |
| C08 | [Animation Mentor · Quadruped Walk Cycle](https://www.animationmentor.com/blog/tutorial-how-to-animate-a-quadruped-walk-cycle/) · 动画教程 | 观察支撑侧肩胯、脚点、承重与过步。只迁移动作规律。 |
| C09 | [Animation Mentor · Birds in Flight](https://www.animationmentor.com/blog/tutorial-how-to-animate-birds-in-flight/) · 动画教程 | 跟踪肩、肘、腕的折叠顺序与翼尖轨迹。为原创翼兽设计上抬和下压。 |
| C10 | [PixelCraft · Wyvern 建模、飞行和吐息](https://www.teacher-ma.de/minecraft-blockbench-wyvern.php?lang=en) · 社区教程 | 按躯干、翼根、尾部和口部发射点拆题，具体文件格式另行验证。 |
| C11 | [ArtsByKev · Mobs & Entity Textures](https://www.youtube.com/watch?v=6MshY3JGrTw) · 视频索引 | 实体上色示范的检索入口。记录 UV 展开前后的纹理方向。 |
| C12 | [Vijay Dragon Master · Dragon Wings](https://www.youtube.com/watch?v=5o_Ijoq_dGQ) · 视频索引 | 章节从建模到贴图，05:51 处理碰撞，06:37 进入动画。可用于翼膜折叠练习。 |

### D　Cobblemon 制作与接入

| 编号 | 来源 | 阅读重点与练习 |
|---|---|---|
| D01 | [Cobblemon · Creating A Model](https://wiki.cobblemon.com/index.php?title=Tutorials%2FCreating_A_Model) · 项目 Wiki | 重点读建档、Box UV、尺寸、根组原点、头部绑定与导出步骤。对照本地版本。 |
| D02 | [Cobblemon · Creating A Custom Pokemon](https://wiki.cobblemon.com/index.php?title=Tutorials%2FCreating_A_Custom_Pokemon) · 项目 Wiki | 按数据和视觉资源两条线找缺件，先让一个原创形态能被解析。 |
| D03 | [Cobblemon · Resolver](https://wiki.cobblemon.com/index.php?title=Resolver) · 项目 Wiki | 追踪 species、aspects、模型、纹理与 poser 的映射。核查默认外观和特殊变体。 |
| D04 | [Cobblemon · Poser](https://wiki.cobblemon.com/index.php?title=Poser) · 项目 Wiki | 整理姿态切换与 quirk 叠加，排查多个动画同时驱动同一骨的问题。 |
| D05 | [Cobblemon · Animated Textures](https://wiki.cobblemon.com/index.php?title=Tutorials%2FAnimated_Textures) · 项目 Wiki | 在同一 UV 上排局部动态层。区分贴图层帧序与普通方块动画。 |
| D06 | [Cobblemon · Emissive Textures](https://wiki.cobblemon.com/index.php?title=Tutorials%2FEmissive_Textures) · 项目 Wiki | 验证发光层覆盖范围和透明区，避免全身常亮。 |
| D07 | [Cobblemon · Multiple Visual Variants](https://wiki.cobblemon.com/index.php?title=Tutorials%2FMultiple_Visual_Variants) · 项目 Wiki | 用变体条件切换外观。建立普通、稀有、条件不满足的回退测试。 |
| D08 | [Cobblemon · Animation Replacement](https://wiki.cobblemon.com/index.php?title=Tutorials%2FAnimation_Replacement) · 项目 Wiki | 阅读已有生物替换的特殊情况。新增自定义生物与替换已有实现分别测试。 |
| D09 | [Cobblemon · Particle Effect](https://wiki.cobblemon.com/index.php/Particle_Effect) · 项目 Wiki | 区分定位点、发射器和已发射粒子的运动空间。验证转头时的口部绑定。 |
| D10 | [Cobblemon · Creating A Particle Effect](https://wiki.cobblemon.com/index.php/Tutorials/Creating_A_Particle_Effect) · 项目 Wiki | 从 Snowstorm 文件衔接到动作效果，检查引用和实际触发。 |
| D11 | [How to Create a Custom Cobblemon · Part Two](https://www.youtube.com/watch?v=Fwt7XTWzCws) · 视频索引 | 用视频目录跟建模操作，关键字段回到对应版本 Wiki 与样例核对。 |
| D12 | [方可梦学院 · 龙形首领作品展示](https://www.bilibili.com/video/BV17Ga3zdEKj/) · 中文作品索引 | 只作为中文造型观察入口。记录首领与普通体型的差异，区分作品演示和规范。 |

### E　模型、材质和引擎格式

| 编号 | 来源 | 阅读重点与练习 |
|---|---|---|
| E01 | [Java 1.21.4 · Item Models](https://www.minecraft.net/en-us/article/minecraft-java-edition-1-21-4) · 官方更新 | 确认新物品模型入口与旧 overrides 迁移边界。 |
| E02 | [Java 1.21.5 · Leaf Litter](https://www.minecraft.net/en-us/article/minecraft-java-edition-1-21-5) · 官方更新 | 核实数量、朝向和群系着色，区分玩法状态和外观层。 |
| E03 | [NeoForge 1.21.5 · Models](https://docs.neoforged.net/docs/1.21.5/resources/client/models/) · 版本文档 | 查 elements、面 UV、cullface、渲染层、variants、旋转、uvlock 和权重。 |
| E04 | [NeoForge 1.21.5 · Client Items](https://docs.neoforged.net/docs/1.21.5/resources/client/models/items/) · 版本文档 | 从 items 入口定位模型，按条件或展示场景选择外观。 |
| E05 | [NeoForge 1.21.5 · Textures](https://docs.neoforged.net/docs/1.21.5/resources/client/textures/) · 版本文档 | 查纹理资源路径、帧表、帧时长和插值设置。 |
| E06 | [NeoForge 1.21.5 · Particles](https://docs.neoforged.net/docs/1.21.5/resources/client/particles/) · 版本文档 | 区分粒子描述、类型、提供者和客户端更新。检查是否真正读取帧图。 |
| E07 | [Fabric Wiki · Creating a fluid](https://wiki.fabricmc.net/tutorial%3Afluids) · 社区文档 | 核对静态、流向和覆盖纹理分工。示例命名和注册方法依加载器而异。 |
| E08 | [shaderLABS · LabPBR Material Standard](https://shaderlabs.org/wiki/LabPBR_Material_Standard) · 格式规范 | 查法线方向、AO、高度、感知光滑度、反射、孔隙度、透光与发光字节范围。 |
| E09 | [shaderLABS · Implementation Requirements](https://shaderlabs.org/wiki/LabPBR_Implementation_Requirements) · 格式规范 | 检查光影包必选与可选功能，准备关闭附加通道的降级测试。 |
| E10 | [Iris · PBR Standards](https://shaders.properties/current/how-to/pbr_standards/) · 工具文档 | 核对材质文件后缀与格式差异。确认光影包采用哪种约定。 |
| E11 | [Blockbench · The .bbmodel format](https://blockbench.net/wiki/docs/bbmodel/) · 格式文档 | 核对版本迁移，尤其 5.0 的 groups 与 outliner 分离。编辑器源文件需另行导出。 |
| E12 | [Microsoft Learn · Entity Modeling and Animation](https://learn.microsoft.com/en-gb/minecraft/creator/documents/entitymodelingandanimation?view=minecraft-bedrock-stable) · 官方教程 | 学习骨骼分组、轴心、关键帧和导出，作为基岩版实体分支。 |
| E13 | [Microsoft Learn · Using Attachables](https://learn.microsoft.com/en-us/minecraft/creator/documents/attachables?view=minecraft-bedrock-stable) · 官方教程 | 按佩戴或手持场景评估随角色骨骼运动的附件。 |
| E14 | [Microsoft Learn · Snowstorm](https://learn.microsoft.com/en-us/minecraft/creator/documents/snowstormoverview?view=minecraft-bedrock-stable) · 官方教程 | 创建粒子，组织发射率、速度、寿命和外观。预览后回到引擎测。 |
| E15 | [Bedrock · particle_appearance_billboard](https://learn.microsoft.com/en-us/minecraft/creator/reference/content/particlesreference/examples/particlecomponents/particle_appearance_billboard?view=minecraft-bedrock-stable) · 官方文档 | 查面向相机的粒子贴片、尺寸和翻页序列。 |
| E16 | [Bedrock · Curves in Particle Effects](https://learn.microsoft.com/en-us/minecraft/creator/reference/content/particlesreference/particlecurves?view=minecraft-bedrock-stable) · 官方文档 | 把粒子年龄映射到尺寸或颜色。检查曲线首尾。 |
| E17 | [Blockbench · Particles and Sounds](https://blockbench.net/wiki/guides/minecraft-particles-sounds/) · 工具指南 | 把定位点、粒子关键帧与客户端实体声明连起来。 |
| E18 | [GeckoLib · Making Your Models](https://github.com/bernie-g/geckolib/wiki/Making-Your-Models-%28Blockbench%29) · 项目文档 | 核对插件格式和项目类型，先拿目标主版本的小模型做导出试验。 |
| E19 | [GeckoLib 4 · Keyframe Triggers](https://github.com/bernie-g/geckolib/wiki/Keyframe-Triggers-%28Geckolib4%29) · 版本文档 | 查看关键帧事件处理。跨 GeckoLib 主版本时查对应回调。 |
| E20 | [Blockbench · Animation Expressions](https://blockbench.net/wiki/guides/animation-expressions/) · 工具指南 | 查看按时间和变量驱动的表达式，再核对目标解释器实际支持范围。 |

### F　技能文件与本地工具

| 编号 | 来源 | 阅读重点与练习 |
|---|---|---|
| F01 | [jasonjgardner · Blockbench skills](https://github.com/jasonjgardner/blockbench-mcp-project/blob/main/skills/README.md) · 技能目录 | 按目录选任务。粒子从 blockbench-particles 条目进入，本次核到目录说明。跳过无关的外部服务与渲染依赖。 |
| F02 | [blockbench-use](https://github.com/jasonjgardner/blockbench-mcp-project/blob/main/skills/blockbench-use/SKILL.md) · SKILL.md | 先发现宿主格式和可用工具，检查可交付形式，再选下游步骤。 |
| F03 | [blockbench-mcp-overview](https://github.com/jasonjgardner/blockbench-mcp-project/blob/main/skills/blockbench-mcp-overview/SKILL.md) · SKILL.md | 核对工具分工、编辑模式、展示变换和导出流程。 |
| F04 | [blockbench-modeling](https://github.com/jasonjgardner/blockbench-mcp-project/blob/main/skills/blockbench-modeling/SKILL.md) · SKILL.md | 学习如何分组和批量建几何。排除目标不支持的自由网格操作。 |
| F05 | [blockbench-texturing](https://github.com/jasonjgardner/blockbench-mcp-project/blob/main/skills/blockbench-texturing/SKILL.md) · SKILL.md | 先读 UV 和纹理模板，再绘制或修改。实际对话框字段以当前版本为准。 |
| F06 | [blockbench-animation](https://github.com/jasonjgardner/blockbench-mcp-project/blob/main/skills/blockbench-animation/SKILL.md) · SKILL.md | 按骨骼、关键帧和片段组织动作，同时保留原有动画绑定。 |
| F07 | [blockbench-pbr-materials](https://github.com/jasonjgardner/blockbench-mcp-project/blob/main/skills/blockbench-pbr-materials/SKILL.md) · SKILL.md | 适合对照基岩版 MER 流程。Java LabPBR 通道应单独编写映射。 |
| F08 | [smile-minecraft · minecraft-pixel-art](https://github.com/smile-minecraft/mc-asset/blob/main/skills/minecraft-pixel-art/SKILL.md) · SKILL.md | 物品、方块、调色板、GUI、动画、实体和反例按需读取。项目约束优先。 |
| F09 | [Logeaddd · minecraft-ai-generate-bbmodel](https://github.com/Logeaddd/minecraft-ai-generate-bbmodel/blob/main/SKILL.md) · SKILL.md | 提取先写规格、后确定性生成和验错的思路，检查目标文件版本。 |
| F10 | [rconpilot · minecraft-model-builder](https://github.com/rconpilot/Blockbench-Models-Toolkit-/blob/main/skills/minecraft-model-builder/SKILL.md) · SKILL.md | 通过脚本从零搭建模型和纹理。保留原稿的局部修改需单独设计。 |
| F11 | [rconpilot · minecraft-model-preview](https://github.com/rconpilot/Blockbench-Models-Toolkit-/blob/main/skills/minecraft-model-preview/SKILL.md) · SKILL.md | 无编辑器多视图、姿态预览和量化检查。代理指标不能代替人工观感。 |
| F12 | [sosadly · blockbench-mcp-modeling](https://github.com/sosadly/blockbench-mcp/blob/main/skills/blockbench-mcp-modeling/SKILL.md) · SKILL.md | 研究从参考图、几何、贴图到动作的操作顺序。工具名只适用于其宿主。 |
| F13 | [wu-xiao-ya · Blockbench Model Bridge](https://github.com/wu-xiao-ya/codex-skill-blockbench-model-bridge/blob/main/README.md) · 工具说明 | 把参考图拆成精简方盒列表，适合对照不同中间表示。 |
| F14 | [smile-minecraft · mc-asset](https://github.com/smile-minecraft/mc-asset) · 工具说明 | 查可由代理驱动的像素资产工具，试验按色板索引编辑局部。 |
| F15 | [jasonjgardner · Blockbench MCP plugin](https://github.com/jasonjgardner/blockbench-mcp-plugin) · 工具说明 | 区分桌面 HTTP 和无界面 stdio，先确认工作目录与功能。 |
| F16 | [jasonjgardner · Headless README](https://github.com/jasonjgardner/blockbench-mcp-plugin/blob/main/headless/README.md) · 工具说明 | 核对批量编辑、结构验证、动画采样、单图和多视图渲染的条件。 |
| F17 | [adhi-jp · minecraft-blockbench-mcp](https://github.com/adhi-jp/minecraft-blockbench-mcp) · 工具说明 | 桌面回读几何、UV、展示变换和截图的另一条路径。检查前向轴与相机预设。 |
| F18 | [Agent Skills · Specification](https://agentskills.io/specification) · 格式规范 | 查元数据、按需加载和引用目录。把长期规则和可选流程分开。 |
| F19 | [Oh My Pi · Skills](https://github.com/can1357/oh-my-pi/blob/main/docs/skills.md) · 工具文档 | 查按需发现、同名优先级与 skill 资源读取。 |
| F20 | [Oh My Pi · Context files](https://github.com/can1357/oh-my-pi/blob/main/docs/context-files.md) · 工具文档 | 确认常驻项目指令的来源和作用域。合并前先阅读现有 AGENTS.md。 |
| F21 | [Ollama · Structured Outputs](https://docs.ollama.com/capabilities/structured-outputs) · 工具文档 | 用 JSON Schema 限定输出结构，再在本地复核数值与语义。 |
| F22 | [Ollama · Vision](https://docs.ollama.com/capabilities/vision) · 工具文档 | 为支持视觉的模型传入多视图。核实接口确实收到了图片。 |
| F23 | [Ollama · Generate a chat message](https://docs.ollama.com/api/chat) · 工具文档 | 核对本地聊天接口的 model、messages、stream 和 format，读取 message.content。 |
| F24 | [Ollama · Usage](https://docs.ollama.com/api/usage) · 工具文档 | 跟踪 prompt_eval_count、eval_count 与耗时，比较同模型的不同上下文策略。 |

### G　空间推理与验证研究

| 编号 | 来源 | 阅读重点与练习 |
|---|---|---|
| G01 | [MineAnyBuild · 2505.20148](https://arxiv.org/abs/2505.20148) · 研究论文 | 把描述转为可执行建造计划，再检查结果。原任务是世界建筑。 |
| G02 | [Luban · 2405.15414](https://arxiv.org/abs/2405.15414) · 研究论文 | 分开做视觉验证和用途验证，迁移成对照图审查与持握、碰撞测试。 |
| G03 | [Minecraft Builder Dialog · 2407.12734](https://arxiv.org/abs/2407.12734) · 研究论文 | 用合成的基础操作单独诊断薄弱环节，避免一个总分掩盖方向错误。 |
| G04 | [MultiView-Bench · 2607.08970](https://arxiv.org/abs/2607.08970) · 研究论文 | 多视角信息汇入同一世界坐标系。将留出视图用于验证。 |
| G05 | [Basic Spatial Abilities · 2502.11859](https://arxiv.org/abs/2502.11859) · 研究论文 | 按感知、关系、定向、心理旋转、空间可视化分别报告。 |
| G06 | [Cube Bench · 2512.20595](https://arxiv.org/abs/2512.20595) · 研究论文 | 将预测下一步、执行和发现错误拆开，迁移成关节旋转题。 |
| G07 | [pySpatial · 2603.00905](https://arxiv.org/abs/2603.00905) · 研究论文 | 把空间查询表达为可运行的几何计算，记录输入和中间坐标。 |
| G08 | [VoxProg · 2610.30127](https://arxiv.org/abs/2610.30127) · 研究论文 | 练习从自然语言恢复隐含的几何参照，定位附着点和可用空间。 |
| G09 | [CAD-Recode · 2412.14042](https://arxiv.org/abs/2412.14042) · 研究论文 | 比较紧凑建模程序与密集点集。借鉴合成参数题的构造方式。 |
| G10 | [Dream-Cubed · 2604.22847](https://arxiv.org/abs/2604.22847) · 研究论文 | 补充大规模 MC 方块空间生成的参照，区分场景体素与可动画实体。 |

---

**建议把第一次盲评留给信翼。** 在不看命名和纹理的情况下，先判断它有没有一枚会随翼移动的铃。再看它能否收翼通过门洞。最后打开材质和特效，检查这两个信息有没有被装饰遮住。
