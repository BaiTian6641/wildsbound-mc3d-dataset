# 最终 A/B Art-First De-AI 封版验证报告 — `soulfire_runeblade` v4.1 (`labpbr_6ch`)

## 1. 终评与判定 (Final Score & Verdict)
- **v4.1 综合评分 / Overall Score**: **`8.9 / 10`**
  - 较 v4.0 (`8.4 / 10`)：**`+0.5`**
  - 较 v2 De-AI (`6.1 / 10`)：**`+2.8`**
  - 较 v1 初版 (`5.4 / 10`)：**`+3.5`**
- **分项得分 / Sub-Scores**:
  - **几何与构图协同 (Geometry & Silhouette W1/W2)**: **`8.5 / 10`**
  - **Art-First De-AI 6 通道工艺 (Stage T2 LabPBR Craft)**: **`9.1 / 10`**（+0.6 vs v4.0 `8.5`，+4.3 vs v2 `4.8`）
- **终判 / Verdict**: **`PASS`（Pilot Hero Seal 达标，0 项 P0、0 项 P1，可锁版入库）**

---

## 2. v4.1 两项定向修复逐一实证 (Targeted Fixes Verification)

1. **[P1 完整平衡雕刻哥特符文 — 100% VERIFIED PASS]**
   - **6 视角实测**（`3/4 Hero`、`3/4 Unlit`、`Front (+Z)`、`Back (-Z)`、`Top-3/4 Back-Angle`）：上舱 `r02..17` 完整呈现 **2 枚雕符**（`ᛉ` Algiz、`ᛟ` Othala），下舱 `r27..43` 完整呈现 **2 枚雕符**（`ᚦ` Thorn、`ᛊ` Sowilo），**2 上 2 下布局均衡舒展**，中段铁箍 `blade_mid_clamp`（覆盖 `r22.8..26.7`）背后 `r19..25` 为纯净暗铁留白（`r26` 为下舱第 3 符顶部的 1px 黑釉凹槽），**零符文被腰斩、铁箍下方零残留青色断头**！
   - **黑釉凹槽与侧壁洁净度**：所有发光像素均严密包裹在 1px 非金属极深黑釉凹槽内（`#0b0f1a`, `max_L = 14.9`, `max_M = 0`, `touches_border = False`），无任何青色侧壁溢染。

2. **[P2 钢刃单调递增阶调 & `cutting_edge` 安静区修复 — 100% VERIFIED PASS]**
   - **视觉实测**（`3/4 Unlit`、`3/4 Hero`、`Front`、`Back`）：彻底消除 v4.0 `bevel(亮) → ridge(微暗) → edge(亮)` 的倒挂条纹，呈现由内向外层层递亮的锻钢开刃层次，同时更衬托中央暗铁血槽与青色符文焦点！
   - **逐面色阶与安静区量化验证**（`south` / `north` 镜像对称）：
     - `blade_bevel_lo_L`：中腹 `[2, 3, 3, 4]`（`quiet = 71.4%` / `north 59.5%`）；`blade_bevel_hi_L`：`[2, 3, 3]` / `[3, 3, 3]`（`quiet = 100.0%`）；
     - `blade_ridge_lo_L`：`[4, 4, 5]` / `[4, 4, 4]`（`quiet = 100.0%`）；`blade_ridge_hi_L`：`[4, 4, 5]`（`quiet = 100.0%` / `north 60.3%`）；
     - `cutting_edge_lo_L` & `cutting_edge_hi_L`：`south [5, 5, 6]`、`north [6, 5, 5]`，单面安静区从 v4.0 **`33.3%` 跃升至 `100.0%`**！

3. **[6 通道卫生零回归核验 — PASS]**
   - 全 276 面未外扩 6 通道：**`0` 棋盘格、`0` 孤点**（`albedo/normal/roughness/metallic/height/emissive` 全绿）；
   - `height = 123..135`、`normal_Z = 250..255`、单位法线误差 `0.004435 <= 0.007`；
   - `oiled_iron`、`tarnished_gold`、`oxblood_leather` 与世界对称 45° 菱形矛尖均保持零回归。

---

## 3. 残余非阻塞微注 (Remaining Minor Non-Blocking Notes)
- **[P2/Tech]** UV 岛外 `pad=2` 与背景交界空隙（面外区域）仍存在 `albedo: 2 / normal: 2 / roughness: 1 / height: 10` 处图集缝棋盘格；渲染完全不可见，仅在执行全图级 `audit_deai_textures(..., atlas=...)` 严格模式时需注意。
- **[Nit]** 正交 `Front (+Z)` / `Back (-Z)` / `Side (+X)` Cycles Lit 下 `oiled_iron` 弯角护手偏深沉；`Top-3/4` 中 `blade_taper_upper` 顶面在 `blade_tip_diamond` 后有极细微台阶；`leather_grip` 90° 角缝未做逐像素相位锁合（正常视距不可察）。
