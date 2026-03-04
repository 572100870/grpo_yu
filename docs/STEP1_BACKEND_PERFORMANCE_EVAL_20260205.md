# Step1 后端性能评估（2026-02-05）：legacy vs LangGraph vs AutoGen（对比 2025-10 历史结果）

本评估回答两个问题：

1) **今天（2026-02-05）新产出的 hypotheses / plans，相比之前（2025-10）的产出，性能有没有提升？提升在哪？**
2) **两个开源替换后端（LangGraph / AutoGen）哪个更适合替换 Step1？**

评估口径：完全复用仓库既有 Step2/3/5 流水线，只替换 Step1 生成后端，因此结果可直接解释为“Step1 输出质量”对下游统计检验与评分的影响。
补充：四方案横评（含你之前 Step方案1）见 `docs/STEP1_FOUR_WAY_EVALUATION_WITH_STEP_PLAN1_20260206.md`。
补充：参数波动机理与架构解释见 `docs/STEP1_FOUR_FRAMEWORK_PARAMETER_FLUCTUATION_ANALYSIS_20260206.md`。

---

## 1. 评估设置（保证可比性）

- 日期：**2026-02-05**
- 数据：宽表 `eval_data/wide_*.csv`（同一份原始宽表复制三份），行数 `n=7500`，时间窗 `2022-2024`
  - 自动补列 + 构造代理目标：`soil_loss_proxy`（生成 `*.enhanced.csv` 并在运行中自动切换）
- 目标列：`soil_loss_proxy`
- 假说数量：`N=20`（每个后端各 20 条）
- 评分规则（冻结且一致）：三套后端 **使用同一份 `scoring_policy.json`**
  - 与历史对齐：取自 `Results_20Hypo_10round_No-Evo_251026/outputs/scoring_policy.json`
- 流程：`Step1 -> Step2 -> Step3 -> Step5`
  - Step1：生成 hypotheses
  - Step2：把 hypotheses 变成可执行 plans
  - Step3：跑回归 + LOYO 稳定性等指标（生成 `metrics_*.json`）
  - Step5：按冻结的 policy 评分与决策（生成 `eval_*.json` / `eval_index.json`）

---

## 2. 产物位置（你问的“最新 hypotheses.json 在哪”）

三套“今天”的独立输出根目录：

- `eval_outputs/20260205_step1_backend_eval/legacy/hypotheses.json`
- `eval_outputs/20260205_step1_backend_eval/langgraph/hypotheses.json`
- `eval_outputs/20260205_step1_backend_eval/autogen/hypotheses.json`  （按 mtime 来看，这是今天最后跑完的一套）

此外，每套 Step1 也会写入按目标变量分桶的快照（epoch_ts_*）：

- `eval_outputs/20260205_step1_backend_eval/<backend>/soil_loss_proxy/epoch_ts_*/hypotheses.json`

注意：仓库根目录的 `outputs/` 当前是一个符号链接，指向：

- `eval_outputs/20260205_step1_backend_eval/langgraph`

所以你如果直接看 `outputs/hypotheses.json`，看到的是 **LangGraph** 那套结果。

---

## 3. 关键指标对比（今天 vs 之前）

说明：

- `Accept%` 只计 `accept`
- `(Accept+Weak)%` 把历史里的 `weak-accept` 也算入“通过”
- `LOYOcons(mean)` = `eval_index.json` 里的 `_refs.sign_consistency` 均值（对应 Step5 的稳定性维度）

| Run | N | Accept | Weak | Revise | Reject | Accept% | (Accept+Weak)% | MeanScore | Median | DirPass% | SigPass% | StabPass% | R2mean | LOYOcons(mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-02-05 today / step1=legacy | 20 | 12 | 0 | 1 | 7 | 60.0 | 60.0 | 68.35 | 83.50 | 60.0 | 85.0 | 65.0 | 0.822 | 0.650 |
| 2026-02-05 today / step1=langgraph | 20 | 15 | 0 | 2 | 3 | 75.0 | 75.0 | 81.95 | 100.00 | 80.0 | 90.0 | 75.0 | 0.861 | 0.783 |
| 2026-02-05 today / step1=autogen | 20 | 3 | 2 | 6 | 9 | 15.0 | 25.0 | 54.16 | 50.20 | 70.0 | 100.0 | 25.0 | 0.912 | 0.300 |
| 2025-10-26 before / 20Hypo No-Evo | 20 | 5 | 5 | 1 | 9 | 25.0 | 50.0 | 53.33 | 61.25 | 45.0 | 60.0 | 50.0 | 0.526 | 0.550 |
| 2025-10-25 before / 20Hypo No-Evo | 20 | 5 | 4 | 1 | 10 | 25.0 | 45.0 | 52.25 | 44.65 | 55.0 | 55.0 | 50.0 | 0.521 | 0.550 |
| 2025-10-26 before / 20Hypo w-Evo | 20 | 0 | 0 | 0 | 20 | 0.0 | 0.0 | 26.00 | 33.00 | 15.0 | 45.0 | 15.0 | 0.647 | 0.250 |

### 3.1 今天（LangGraph）相对 2025-10-26（No-Evo）的提升（最核心的“今天 vs 之前”）

- Accept：`75%` vs `25%`（+50 个百分点，accept 数量 +10/20）
- MeanScore：`81.95` vs `53.33`（+28.62）
- 三项通过率：
  - 方向性：`80%` vs `45%`（+35 个百分点）
  - 显著性：`90%` vs `60%`（+30 个百分点）
  - 稳定性：`75%` vs `50%`（+25 个百分点）
- R²：均值 `0.861` vs `0.526`（+0.335）
- LOYO 稳定一致性（均值）：`0.783` vs `0.550`（+0.233）

结论：在相同评分规则下，**今天 LangGraph 的 Step1 输出，把下游 accept 率从 25% 拉到 75%**，且主要提升来自 *方向性/显著性/稳定性* 三项都更容易通过。

### 3.2 今天三套 Step1 的“谁更适合替换 Step1？”

- **LangGraph**：综合最优（accept=15/20，均分最高，稳定性最好）
- **legacy**：次优（accept=12/20），但输出上限低于 LangGraph
- **AutoGen**：当前配置下不适合直接替换（accept=3/20，稳定性通过率仅 25%）
  - 现象特征：R² 很高、显著性 100% 通过，但 LOYO 稳定性很差（`sign_consistency` 均值 0.30，且 50% 为 0）
  - 工程代价：Step3 计算时间显著更高（见后文）

---

## 4. 失败模式与告警分布（解释 AutoGen 为何低分）

在 “red_flags 出现比例” 上：

- today/langgraph：`0.30`
- today/legacy：`0.40`
- today/autogen：`0.75`（接近历史 before/251026 的 `0.70`）

AutoGen 的主要短板不是显著性（它反而是 100%），而是：

- **跨年份稳定性较弱**（LOYO 一致率经常为 0）
- 次要：部分关键方向与假设不一致/缺失（会影响方向性分）

---

## 5. 速度/成本（同一台机器、同 N=20 的粗对比）

来自每套 `timings_*.json` 的实际计时（单位秒）：

- LangGraph：`298.7s`（Step1 `39.0s` / Step2 `36.3s` / Step3 `223.4s`）
  - 文件：`eval_outputs/20260205_step1_backend_eval/langgraph/timings_20260205-170914.json`
- AutoGen：`1259.8s`（Step1 `40.5s` / Step2 `51.1s` / Step3 `1168.1s`）
  - 文件：`eval_outputs/20260205_step1_backend_eval/autogen/timings_20260205-180459.json`

解读：AutoGen 这套 plans 平均 predictor/confounder 更多（尤其 confounders 显著更多），导致 Step3 回归与 LOYO 成本更高；同时它的稳定性指标更差，最终得分并未换来收益。

---

## 6. 复现实验（同口径复跑）

三套“今天”的复跑命令（会产生新的 `timings_*.json`，并写入对应 output-root）：

```bash
# legacy
python run_all.py --from 1 --to 5 --auto-yes \
  --step1-backend legacy \
  --output-root eval_outputs/20260205_step1_backend_eval/legacy \
  --data-mode wide --wide-csv eval_data/wide_legacy.csv --auto-complement \
  --target-y soil_loss_proxy --n 20

# langgraph
python run_all.py --from 1 --to 5 --auto-yes \
  --step1-backend langgraph \
  --output-root eval_outputs/20260205_step1_backend_eval/langgraph \
  --data-mode wide --wide-csv eval_data/wide_langgraph.csv --auto-complement \
  --target-y soil_loss_proxy --n 20

# autogen
python run_all.py --from 1 --to 5 --auto-yes \
  --step1-backend autogen \
  --output-root eval_outputs/20260205_step1_backend_eval/autogen \
  --data-mode wide --wide-csv eval_data/wide_autogen.csv --auto-complement \
  --target-y soil_loss_proxy --n 20
```

---

## 7. 重复实验补充（2026-02-06，按你的要求“每个方案多跑几套”）

为避免单次抽样偶然性，追加执行了每后端 2 次复跑：

- legacy：
  - `eval_outputs/20260205_step1_backend_eval/repeats/legacy/run_01`
  - `eval_outputs/20260205_step1_backend_eval/repeats/legacy/run_02`
- langgraph：
  - `eval_outputs/20260205_step1_backend_eval/repeats/langgraph/run_01`
  - `eval_outputs/20260205_step1_backend_eval/repeats/langgraph/run_02`
- autogen：
  - `eval_outputs/20260205_step1_backend_eval/repeats/autogen/run_01`
  - `eval_outputs/20260205_step1_backend_eval/repeats/autogen/run_02`

汇总产物：

- `eval_outputs/20260205_step1_backend_eval/repeats/backend_repeat_summary_20260206.json`
- `eval_outputs/20260205_step1_backend_eval/repeats/backend_repeat_summary_20260206.md`
- `eval_outputs/20260205_step1_backend_eval/repeats/backend_repeat_pooled_20260206.json`

说明：连同 2026-02-05 的首跑，共 **3 runs / backend**，总计 **9 runs、180 hypotheses**。

---

## 8. 多次复跑结果（3 runs / backend）

### 8.1 方案级均值与波动（均值±标准差）

| Backend | Runs | Accept% | MeanScore | DirPass% | SigPass% | StabPass% | R2 mean | LOYO mean | TotalTime(s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy | 3 | 38.3±15.5 | 53.56±11.31 | 50.0±8.2 | 80.0±7.1 | 41.7±17.0 | 0.846±0.049 | 0.508±0.104 | 515.1±136.3 |
| langgraph | 3 | 45.0±21.2 | 66.65±10.83 | 70.0±7.1 | 95.0±4.1 | 48.3±18.9 | 0.884±0.037 | 0.511±0.194 | 759.4±362.1 |
| autogen | 3 | 23.3±6.2 | 57.79±2.94 | 71.7±2.4 | 98.3±2.4 | 31.7±4.7 | 0.873±0.076 | 0.372±0.061 | 1228.1±41.6 |

解读（多次复跑后）：

- **LangGraph 仍是均值最优**（MeanScore、Accept% 最好），但方差较大（尤其耗时、稳定性分）。
- **legacy 更省时**，但总体分数与通过率低于 LangGraph。
- **AutoGen 在显著性/R² 上强，但稳定性短板仍明显**，导致决策结果不占优，且耗时最高。

### 8.2 与历史“之前”基线（No-Evo 2025-10-26）对比（pooled，60 vs 20）

历史基线（2025-10-26 No-Evo）：

- Accept%=25.0, (Accept+Weak)%=50.0, MeanScore=53.33
- DirPass%=45.0, SigPass%=60.0, StabPass%=50.0
- R2mean=0.526, LOYOmean=0.550

三后端 pooled（每后端 60 条）对比基线：

- legacy：
  - Accept% **38.3**（高于 25.0）
  - MeanScore **53.56**（约等于 53.33）
  - StabPass% **41.7**（低于 50.0）
- langgraph：
  - Accept% **45.0**（高于 25.0）
  - MeanScore **66.65**（显著高于 53.33）
  - StabPass% **48.3**（接近 50.0）
- autogen：
  - Accept% **23.3**（略低于 25.0）
  - MeanScore **57.79**（高于 53.33）
  - StabPass% **31.7**（明显低于 50.0）

关键修正：

- 单次实验里“LangGraph 绝对碾压”在复跑后变成“**均值领先，但稳定性仍需继续压方差**”。
- AutoGen 的问题仍主要是“**显著但不稳**”，不是“拟合不足”。

---

## 9. 方差来源与工程解释

从 9 runs 的 plans/timings 对照看，运行时与结果波动主要来自：

1) **Step1/Step2 都是 LLM 生成，未做强随机种子约束**，同配置下会产生不同结构的 hypotheses/plans。  
2) **计划复杂度漂移**（predictors_x/confounders/expected_sign 数量变化）会放大 Step3 耗时与稳定性风险。  
3) `Step3` 时长与复杂度存在明显相关（9 runs 上）：  
   - corr(`x_mean`, `Step3_seconds`) ≈ **0.837**  
   - corr(`conf_mean`, `Step3_seconds`) ≈ **0.637**

一个典型例子：`langgraph/run_01` 的 `x_mean=4.05`、`conf_mean=6.5`，`Step3` 达到 **1107s**，显著高于 `langgraph` 首跑（`223s`）。

---

## 10. 结论更新（基于“多次复跑”）

若按“可替换 Step1 并兼顾质量/成本”的综合目标：

- **首选：LangGraph**（均值最强，但建议先做控复杂度与控波动）
- **备选：legacy**（保守稳定、成本较低）
- **AutoGen：暂不建议直接切主线**（稳定性不足 + 成本高）

建议下一步（最小改动即可见效）：

- 在 `step2_make_plans.py` 中对 `predictors_x/confounders` 做更严格上限（例如 conf<=4），先压耗时和方差。  
- 在 Step1/Step2 prompt 中明确“优先低复杂度、优先可稳定复现”的硬约束，减少 run-to-run 漂移。  
- 保留每后端至少 3 次抽样评估作为准入门槛，避免被单次“好运气”误导。
