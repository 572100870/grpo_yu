# 四大框架参数波动机理详解（Step方案1 / legacy / langgraph / autogen）

> 日期：2026-02-06  
> 目标：基于四方案统一评估，解释“为什么会波动、预期为何如此、为什么好、为什么差”，并给出可执行调参方向。

---

## 1. 对比对象与统一口径

### 1.1 四个框架（已确认）

1) **Step方案1（历史基线）**  
- `Results_20Hypo_10round_No-Evo_251026/outputs/eval_index.json`

2) **legacy**（当前单模型 Step1）  
- 3 runs 聚合（N=60）

3) **langgraph**（反思/修复图工作流）  
- 3 runs 聚合（N=60）

4) **autogen**（多代理生成-批评-编辑）  
- 3 runs 聚合（N=60）

### 1.2 统一评分口径

- 决策：`accept / weak-accept / revise / reject`
- 方向性：`passes.direction`
- 显著性：`passes.significance`
- 稳定性：`passes.stability`
- 综合分：`overall_score_0_100`
- 稳定性补充：`_refs.sign_consistency`（LOYOmean）
- 拟合补充：`_refs.r2`（R2mean）

---

## 2. 四框架基础架构：差异从哪里来

### 2.1 共同骨架（四方案都走）

都遵循：`Step1 生成 -> Step2 规划 -> Step3 回归/LOYO -> Step5 评分`

所以四方案差异主要来源于：
- Step1 的生成机制（单次/反思图/多代理）
- Step2 的计划复杂度漂移（x、confounders、expected_sign）
- Step3 样本筛选与公式复杂度
- Step5 阈值与守门机制

### 2.2 各框架特征

- **Step方案1（历史）**：变量规模小、模型结构更“保守”，稳定性基线高但上限低。  
- **legacy**：单模型输出后清洗，复杂度中等，成本低于图/多代理。  
- **langgraph**：`generate -> validate -> repair` 循环，结构合规与方向/显著性能力更强，但 run-to-run 方差更大。  
- **autogen**：多代理批评/修复更激进，常把显著性与拟合拉高，但容易牺牲跨年稳定性且耗时最大。

---

## 3. 关键参数链路（“参数 -> 指标”如何传导）

## 3.1 生成阶段参数（Step1/Step2）

- `temperature`（Step1 默认 0.2，Step2 规划 0.2）  
  - 提高后：多样性上升、复杂度漂移加大，显著性可能升，但稳定性方差也会变大。  
- `max_rounds`（langgraph/autogen 默认 3）  
  - 回合越多越容易“过结构校验”，但不一定提升跨年稳定性。  
- `seed=42`（Step2/Step3 ask_bindings）  
  - 仅局部抑制随机性；上游 Step1 与服务端推理仍会带来波动。

## 3.2 复杂度参数（Step2）

- `max_predictors`（默认 6）  
- `max_interactions`（默认 4）  
- `free_explore_ratio`（默认 0.15）  

经验传导：
- `x/confounders` 增加 -> `SigPass` 往往上升（更容易打到 p<0.05）
- 但 `StabPass / LOYO` 往往下降（跨年方向一致性更难）
- 且 `Step3` 时间显著增加

## 3.3 统计与判分参数（Step3/Step5）

- Step3：`winsorize_p=0.01`、`robust=HC3`、按年 LOYO（不足时回退 leave-one-location）  
- Step5 判分阈值：
  - 方向阈值 `min_pass_ratio=0.66`
  - 显著性阈值 `p<0.05`
  - 稳定性阈值 `loyo_min=0.8`

关键影响：
- 当 `sign_consistency` 低，稳定性分直接拉低综合分；
- 即便显著性很高，若稳定性差，`accept` 仍上不去（autogen 典型）；
- 对齐守门失败时，方向分可被直接置零，导致高 R2 也拿不到高决策。

## 3.4 样本参数（where 与有效样本 n）

- 语句中自动推断 `where` 会改变样本规模；
- 有效样本 n 下降会放大系数不稳定，导致 LOYO 波动；
- 留一验证在小样本下更容易出现稳定性失败。

---

## 4. 实证结果：波动与预期是否一致

### 4.1 质量总表（四框架）

| framework | runs | Accept% | MeanScore | Dir% | Sig% | Stab% | R2 | LOYO | sc=0% | sig_hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| step_plan1 | 1 | 25.0±0.0 | 53.33±0.00 | 45.0±0.0 | 60.0±0.0 | 50.0±0.0 | 0.526±0.000 | 0.550±0.000 | 40.0±0.0 | 0.65±0.00 |
| legacy | 3 | 38.3±15.5 | 53.56±11.31 | 50.0±8.2 | 80.0±7.1 | 41.7±17.0 | 0.846±0.049 | 0.508±0.104 | 40.4±8.2 | 1.35±0.15 |
| langgraph | 3 | 45.0±21.2 | 66.65±10.83 | 70.0±7.1 | 95.0±4.1 | 48.3±18.9 | 0.884±0.037 | 0.511±0.194 | 40.0±20.4 | 1.93±0.48 |
| autogen | 3 | 23.3±6.2 | 57.79±2.94 | 71.7±2.4 | 98.3±2.4 | 31.7±4.7 | 0.873±0.076 | 0.372±0.061 | 46.7±2.4 | 2.27±0.08 |

### 4.2 复杂度与耗时总表

| framework | plan_x | plan_conf | plan_inter_planned | plan_mod | plan_es | hypo_x | hypo_conf | hypo_inter | step3 sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| step_plan1 | 1.25±0.00 | 2.00±0.00 | 0.00±0.00 | 0.00±0.00 | 1.25±0.00 | 1.25±0.00 | 2.00±0.00 | 0.25±0.00 | - |
| legacy | 3.08±0.08 | 4.47±1.44 | 0.00±0.00 | 0.00±0.00 | 2.33±0.45 | 3.08±0.08 | 4.00±1.41 | 0.68±0.45 | 470.3±129.9 |
| langgraph | 3.50±0.39 | 4.52±1.40 | 0.00±0.00 | 0.00±0.00 | 2.63±0.76 | 3.50±0.39 | 4.00±1.41 | 1.37±0.42 | 687.5±362.1 |
| autogen | 3.78±0.24 | 5.47±1.39 | 0.00±0.00 | 0.00±0.00 | 3.30±0.27 | 3.78±0.24 | 4.98±1.44 | 1.32±0.45 | 1113.5±40.8 |

---

## 5. “为什么会波动”——参数层面的因果解释

## 5.1 复杂度提升导致“显著性↑、稳定性↓、耗时↑”

在 9 个新方案 runs 上观察到：

- corr(`x_mean`, `sig_pass`) = **+0.723**
- corr(`x_mean`, `stab_pass`) = **-0.401**
- corr(`x_mean`, `LOYO`) = **-0.528**
- corr(`x_mean`, `Step3_time`) = **+0.837**
- corr(`conf_mean`, `Step3_time`) = **+0.637**

这与统计学预期一致：
- 更复杂模型更容易“命中显著”，但更难在留一验证中保持方向一致；
- 计算复杂度和样本筛选也会显著抬高运行时间。

## 5.2 交互“从 Step1 到 Step3”存在衰减，导致机制信息丢失

现象：`hypotheses` 里交互项不少，但 `plans.interactions_planned` 在四框架聚合里几乎都接近 0。  
后果：
- 机制假设中的交互在确认性模型中未充分落地；
- 方向性/稳定性的判据更偏向主效应，增加 run-to-run 偏移。

## 5.3 稳定性是最终分数最敏感的门槛

从相关性看：
- corr(`LOYO`, `MeanScore`) = **+0.774**

解释：即使 R2 与显著性很高（autogen 典型），只要 LOYO 低于阈值，综合分和最终 accept 仍会被显著压制。

---

## 6. 好为什么好，差为什么差（逐框架）

## 6.1 Step方案1（历史）

**好**
- 低复杂度（x≈1.25, conf≈2）带来较稳的 LOYO 基线（0.55）。
- 样本规模更稳定，n 波动小。

**差**
- 特征表达力不足，`sig_hits` 低（0.65），导致 `Accept%` 和 `MeanScore` 上限偏低。

## 6.2 legacy

**好**
- 相比 Step方案1，Accept 提升（38.3% vs 25%）。
- 显著性通过率明显提升（80%）。

**差**
- 复杂度在 run 间漂移（尤其 confounders），稳定性方差大。  
- 多次出现 LOYO 缺失/回退告警，StabPass 低于 Step方案1。

## 6.3 langgraph

**好**
- 反思修复架构提升方向/显著能力，综合分最高（66.65）。
- 是当前四框架里最优的“质量-可替换性”折中。

**差**
- 方差较大（Accept 与总耗时标准差高）。  
- 某些 run 复杂度上扬时，Step3 时间和稳定性会明显恶化。

## 6.4 autogen

**好**
- 显著性最强（98.3%），`sig_hits` 最高（2.27）。
- R2 较高，说明拟合能力充足。

**差**
- 稳定性最弱（StabPass 31.7%，LOYO 0.372），`sc=0` 比例最高。  
- 计算成本最高（Step3 约 1113s），最终 accept 反而不及 Step方案1。

---

## 7. 参数优化建议（按目标拆解）

## 7.1 目标：提高 accept 且控制波动（推荐 langgraph 主线）

建议参数：
- `max_predictors`: 6 -> **4~5**
- `max_interactions`: 4 -> **2~3**
- `free_explore_ratio`: 0.15 -> **0.10**
- Step1 `temperature`: 0.2 -> **0.1~0.15**

预期：
- SigPass 小幅下降，但 StabPass 与 LOYO 上升；
- Step3 时间显著下降，Accept 的批次稳定性更好。

## 7.2 目标：保守上线（legacy 过渡）

建议参数：
- 保持 legacy 后端，但对 confounders 加硬上限（<=4）；
- 保留 Step方案1 作为稳定性回归基线。

## 7.3 目标：继续探索 autogen

建议参数：
- 重点不是继续提高显著性，而是压稳定性风险：
  - 降低 x/conf 规模
  - 强化“跨年一致性优先”提示
  - 增加对 `sign_consistency` 的前置过滤

---

## 8. 结论（一句话版）

- **LangGraph 好**：因为它在结构合规+方向/显著能力上最强，能拉高综合分。  
- **LangGraph 会波动**：因为上游生成和 Step2 复杂度漂移仍然存在。  
- **AutoGen 差在稳定性**：不是拟合不够，而是“显著但不稳”。  
- **Step方案1 好在稳、差在上限**：它是稳定性基线，不是质量上限。

---

## 9. 数据文件（可复核）

- 四方案主对比：`docs/STEP1_FOUR_WAY_COMPARISON_REPORT_20260206.md`
- 四方案结构化汇总：`eval_outputs/20260205_step1_backend_eval/repeats/four_way_with_step_plan1_20260206.json`
- 架构参数诊断：`eval_outputs/20260205_step1_backend_eval/repeats/four_way_architecture_diagnostics_20260206.json`

