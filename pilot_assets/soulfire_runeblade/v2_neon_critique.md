# A/B 终审验证报告 — `soulfire_runeblade` v1 → v2 (AAA Art Director Audit)

## 1. 总评与判定 (Overall Score & Verdict)
- **v2 综合评分 / Score**: **`8.0 / 10`**（较 v1 `5.4 / 10` 提升 **`+2.6`**）
- **判定 / Verdict**: **`PASS`**（满足 `>= 7.8 / 10` 且 **0 项 P0 缺陷**；具备试点交付门槛，下文列出可冲刺 9.0+ 的 P1/P2 精修项）
- **分项得分 / Breakdown**:
  - 剪影与比例层次 (Silhouette & Form): `8.3 / 10`
  - 几何洁净度与穿插卫生 (Geometry Hygiene): `8.4 / 10`
  - Cycles LabPBR 材质分离与打光可读性 (Cycles PBR & Lit Read): `8.2 / 10`
  - 像素工艺与焦点叙事 (Pixel Craft & Runes): `7.4 / 10`
- **#0 第一眼直觉 / First-Impression Gut-Check**: **PASS**。v2 彻底摆脱了 v1「发黑铁皮电梯门 + 剑尖黑洞 + 死宝石」的崩坏感，在 `3/4 Hero (Cycles Lit)` 与 `Front/Back` 中立即可读为一柄修长（~51 BB）、材质层级清晰、四点魂火呼应的 MC Dungeons 经典重剑。

---

## 2. v1 P0/P1 修复项逐条 A/B 核验 (Item-by-Item Verification)

| # | 核验项 (v1 Issue → v2 Target) | 结论 | A/B 视觉与纹理实证 (Evidence across 6 views) |
|---|---|---|---|
| **P0-1** | **剑尖零 Z-fighting & 45° 矛形尖端** | **PASS** | v1 在 `Front (+Z)` / `Back (-Z)` / `Top-3/4` 剑尖中央纯黑三角 Z-fighting 空洞已 **100% 清除**。剑体拉长至英雄级重剑比例，末端收为锐利 45° 菱形矛尖（`blade_tip_diamond` + `blade_tip_apex`），摆脱 v1 钝凿头。 |
| **P0-2** | **剑首零穿模 & 4 处魂火全发光** | **PASS** | `pommel_gem` 居中完整零穿插；`ricasso_rune_slot` 真正内凹于左右铁颊之间；`pommel_gem`、`guard_soul_gem`、`ricasso_rune_slot`、`blade_core_spine` 四处均在 Cycles Lit 全视角清晰发出渐变电光青蓝光，无死灯（v1 有 3 处 `em_px=0`）。 |
| **P0-3** | **对称开刃高光 & `Side (+X)` 远端收薄** | **PASS（含 P2）** | `3/4 Unlit`、`Front (+Z)`、`Back (-Z)` 两侧内暗外亮完全镜像对称；`Side (+X)` 呈清晰阶梯远端收薄（distal taper）。 |
| **P0-4a** | **Cycles LabPBR 五类材质分离** | **PASS** | `cold_steel` 冷银蓝锻钢、深枪灰缎面 `oiled_iron`、暖金 `antique_gold`、深牛血红哑光 `leather_wrap` 与青蓝魂火分离干脆。 |
| **P0-4b** | **雕刻哥特符文替代电梯窗** | **PARTIAL (P1/P2)** | 消除惨白大白块，改为深槽窄青光带，但受 `6px` UV 宽限制，细看偏虚线能量槽，后续可扩宽至 `8-10px` 增强斜笔划。 |
| **P1-5a** | **上掠弯角哥特护手 + 45° 菱形宝托** | **PASS** | 护手收薄、45° 菱形魂火宝石成为核心锚点，双段上挑弯角与刃根保持干净负空间，下方短距厚实稳重。 |
| **P1-5b** | **椭圆斜缠握柄 & 倒锥哥特剑首** | **PASS** | `X=2.40 > Z=1.84` 真实力学椭圆握柄配牛血红斜向绑带，倒锥剑首扎实稳重。 |

---

## 3. 残余 P2 精修建议 (Zero P0 Regressions)
1. 血槽 UV 宽扩至 `8–10px` 以雕刻斜切/分叉哥特卢恩符文；
2. 调整 `blade_ridge` / `cutting_edge` 最外沿高光优先级；
3. 放宽 `rivet_iron` 窄件阈值使 `ricasso_cheek` 与 `blade_mid_clamp` 显示铆钉；
4. 优化剑尖阶梯过渡与 45° 菱形面对称明暗；
5. 补全 `pommel_gem`/`guard_soul_gem` 侧边样式及 `leather_grip` 螺旋相位衔接。
