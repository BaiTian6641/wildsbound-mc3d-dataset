# AAA Art Director FINAL A/B De-AI 独立验收报告 — `gilded_dungeon_chest` v4.1（`albedo_only` 512×512）
**Standards Applied**: `blockbench-sculpted-style v49.1` × `ART_STYLE_AND_DEAI_CONTRACT.md`（Dual-Mode `albedo_only`）

---

## 1. 最终评分与裁定（Final Score & Verdict）

- **v4.1 Overall Score**: **`8.9 / 10`**
  - **Delta vs v4 (`8.1 / 10`)**: **`+0.8`**（彻底清除最后 1 项 P0 开盖穿模、恢复钥匙孔、消除 3px 金带条纹并补全全局世界 Y 宏观明暗）
  - **Delta vs v3 De-AI (`7.1 / 10`)**: **`+1.8`**
  - **Delta vs v1 (`5.8 / 10`)**: **`+3.1`**
- **Sub-scores**:
  - **Closed Geometry & Silhouette（闭盖造型与结构）**: **`9.0 / 10`**
  - **Open Reveal Kinematics & Interior（开盖机关与内腔宝藏）**: **`8.9 / 10`**
  - **De-AI Pixel Craft（`albedo_only` 反 AI 像素工艺）**: **`8.8 / 10`**
- **Verdict**: **`PASS`（FINAL SEAL PASS — 0 P0 缺陷，0 P1 缺陷，全 12 视角与 512×512 贴图集无回归）**

---

## 2. 四项 v4 返修项逐一终验（Exact Verification of All 4 Fixes）

1. **`[P0 Open Clasp Kinematics]` 分体铰链锁舌防穿模 & 防悬空 — 100% PASS**
   - **视觉核实（`v4_open.png` 全 6 视角）**：上段纹章红宝石锁盾（`lock_shield_top`/`lock_gold_top`/`lock_ruby_*`）经 `lock_hinge_bridge` 牢牢锚固于 `chest_lid`；下段钥匙孔锁舌（`lock_shield_tip`/`lock_gold_tip`）绕箱盖底沿分缝 `[0, 10.12, 7.42]` 顺重力自然下垂 `+45°`。在 **`Side (+X)`**、**`Front (+Z)`**、**`3/4 Hero`**、**`3/4 Unlit`** 中，下垂锁舌完全净空位于 `lid_skirt_F` 前下方，**内腔深红丝绒侧零穿刺露头，闭盖与开盖均零悬空透光缝**。
   - **数学复核**：密集采样 `+45°` 姿态下 `lock_shield_tip`/`lock_gold_tip` 全包络体，落入 `lid_skirt_F` 的穿模采样点为 **`0`**，`Y >= 10.25` 区间最小 Z 净空实测 **`+0.090 BB`**。
2. **`[P1 Keyhole Restored]` 锁板居中钥匙孔回归修复 — 100% PASS**
   - `lock_gold_tip` 调整至 `Y=[7.55, 9.90]`（南面精确 `4×4 px`），`albedo.png` 实测中心 `2×2` 深色凹陷钥匙孔（`L=24`）四周包覆自然受光变化的古铜暗金（左上 `L=114` / 右下 `L=88`，无四边死框）。在 `v4_board.png` 与 `v4_open.png` 的 `Front (+Z)`、`3/4 Hero`、`3/4 Unlit` 中清晰醒目、对称工整。
3. **`[P1 Narrow Gold Arch Rivet Zebra Stripes Removed]` 3px 窄金拱偏心亮条清除 — 100% PASS**
   - 铆钉阈值收紧至 `w >= 4` 后，`v4_board.png`（`Front +Z` / `3/4 Unlit` / `Back -Z` / `Top-3/4 Back-Angle`）与 `albedo.png` 中 `lid_gold_slopeF/B` 上偏心斑马亮条 **100% 消除**；拱顶镀金带与下方竖向 `gold_strap_F/B` 材质语汇浑然一体，铁柱亦干净沉稳、无偏心圆点。
4. **`[P2 Global World-Y Macro Form]` 全局世界 Y 跨块宏观明暗 — 100% PASS**
   - 在 `v4_board.png` 与 `v4_open.png` 的 **`3/4 Unlit (Pure Pixel)`** 对比上一版效果立竿见影：箱体底部贴地处自然沉入深暖栗木与重油铁暗调，向上顺滑过渡到拱顶暖蜂蜜橡木与柔和铁脊，彻底打破“单块独立重置明暗”的乐高拼接感，纯平光即具备极强的雕塑立体体积感。

---

## 3. 全指标体检与极细微说明（Metrics & Minor Notes）

- **De-AI 像素与 UV 硬门禁**：`UV overlaps = 0`，`Checkers = 0`，`Orphans = 0`，`Dark 4-edge frames = 0`，`White rims = 0`；纹素密度（`dims >= 1.0 BB`）`1.43 – 2.10 px/BB`（跨部件比 **`1.47× <= 2.0×`**，符合 RFC-0016）；`X/Y/Z` 共面重叠全部为 **`0`**；深红丝绒褶皱内腔、满溢金币堆（`Y=10.85`）、双阶红宝石与双木轴丝带卷轴全 12 视角零退步。
- **Minor Non-Blocking Notes (P2)**：
  - `512×512` 图集底部尚余 ~55% 留白（无图集饥饿，结构健康，后续若有同系列变体/配件可直接复用空间）。
  - 本作已可作为 **Pilot #5 标杆范本（`8.9 / 10 FINAL SEAL PASS`）** 冻结归档入库！
