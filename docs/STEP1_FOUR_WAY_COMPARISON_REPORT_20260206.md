# Step1 四方案横向对比报告（独立版）

> 日期：2026-02-06  
> 目标：把你确认的“之前 Step方案1”与当前 3 个候选方案（legacy / langgraph / autogen）放在同一口径下做横向评估。

---

参数波动机理详解：`docs/STEP1_FOUR_FRAMEWORK_PARAMETER_FLUCTUATION_ANALYSIS_20260206.md`

## 1. 对比对象（已确认）

1) **Step方案1（历史基线）**  
- `Results_20Hypo_10round_No-Evo_251026/outputs/eval_index.json`

2) **legacy（新方案）**  
- 三次运行聚合（N=60）

3) **langgraph（新方案）**  
- 三次运行聚合（N=60）

4) **autogen（新方案）**  
- 三次运行聚合（N=60）

---

## 2. 统一评估口径

- 决策通过：`accept`、`weak-accept`
- 三项通过率：
  - Direction = `passes.direction`
  - Significance = `passes.significance`
  - Stability = `passes.stability`
- 综合分：`overall_score_0_100`
- 稳定性补充：`_refs.sign_consistency`（LOYOmean）
- 拟合补充：`_refs.r2`（R2mean）

---

## 3. 四方案横向主表

| 方案 | 统计口径 | Accept% | (Accept+Weak)% | MeanScore | DirPass% | SigPass% | StabPass% | R2mean | LOYOmean | 总耗时(s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Step方案1(历史) | 单次 N=20 | 25.0 | 50.0 | 53.33 | 45.0 | 60.0 | 50.0 | 0.526 | 0.550 | - |
| legacy | 3次均值±std (N=60) | 38.3±15.5 | 43.3±12.5 | 53.56±11.31 | 50.0±8.2 | 80.0±7.1 | 41.7±17.0 | 0.846±0.049 | 0.508±0.104 | 515.1±136.3 |
| langgraph | 3次均值±std (N=60) | 45.0±21.2 | 50.0±17.8 | 66.65±10.83 | 70.0±7.1 | 95.0±4.1 | 48.3±18.9 | 0.884±0.037 | 0.511±0.194 | 759.4±362.1 |
| autogen | 3次均值±std (N=60) | 23.3±6.2 | 35.0±8.2 | 57.79±2.94 | 71.7±2.4 | 98.3±2.4 | 31.7±4.7 | 0.873±0.076 | 0.372±0.061 | 1228.1±41.6 |

---

## 4. 相对 Step方案1 的增量（最关键）

### legacy vs Step方案1
- Accept%：+13.3 个百分点
- MeanScore：+0.24（基本持平）
- DirPass%：+5.0 个百分点
- SigPass%：+20.0 个百分点
- StabPass%：-8.3 个百分点
- LOYOmean：-0.042

### langgraph vs Step方案1
- Accept%：+20.0 个百分点
- MeanScore：+13.33
- DirPass%：+25.0 个百分点
- SigPass%：+35.0 个百分点
- StabPass%：-1.7 个百分点（近似持平）
- LOYOmean：-0.039

### autogen vs Step方案1
- Accept%：-1.7 个百分点
- MeanScore：+4.47
- DirPass%：+26.7 个百分点
- SigPass%：+38.3 个百分点
- StabPass%：-18.3 个百分点
- LOYOmean：-0.178

---

## 5. 结果解读（四方案一起看）

- **综合效果最佳：langgraph**  
  Accept% 与 MeanScore 两项均领先，且稳定性仅略低于历史 Step方案1。

- **稳妥过渡方案：legacy**  
  比 Step方案1 更容易拿到 accept，但稳定性下降，需要配套稳定性约束。

- **当前不建议主线：autogen**  
  显著性和方向性很强，但稳定性短板明显，最终 accept 并未优于 Step方案1，且耗时最高。

- **Step方案1 的价值**  
  仍是稳定性对照基线，适合作为“稳态下限”来约束新方案。

---

## 6. 最终建议

1) 主线优先切换至 **langgraph**，同时加稳定性守门（复杂度上限 + 跨年一致性约束）。  
2) legacy 可做保守回退方案。  
3) autogen 继续作为探索分支，暂不作为默认 Step1。

---

## 7. 可复核数据文件

- 四方案结构化汇总：`eval_outputs/20260205_step1_backend_eval/repeats/four_way_with_step_plan1_20260206.json`
- 三后端重复实验汇总：`eval_outputs/20260205_step1_backend_eval/repeats/backend_repeat_summary_20260206.json`
- 三后端 pooled 汇总：`eval_outputs/20260205_step1_backend_eval/repeats/backend_repeat_pooled_20260206.json`

