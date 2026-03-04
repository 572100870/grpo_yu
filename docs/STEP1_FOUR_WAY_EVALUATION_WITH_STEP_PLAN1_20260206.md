# Step1 四方案横向评估（含“之前 Step 方案1”）

> 生成日期：2026-02-06  
> 目标：在已有 3 个新方案（legacy / langgraph / autogen）基础上，加入你“之前 Step 方案1”形成 **四方案统一横评**，给出可执行结论。
> 参数波动机理详解：`docs/STEP1_FOUR_FRAMEWORK_PARAMETER_FLUCTUATION_ANALYSIS_20260206.md`

---

## 1. 口径说明（先统一再比较）

为保证可比性，本报告采用统一评分口径（Step5 冻结策略）读取 `eval_index.json`：

- 方向性：`passes.direction`
- 显著性：`passes.significance`
- 稳定性：`passes.stability`
- 综合分：`overall_score_0_100`
- 决策：`decision`（accept / weak-accept / revise / reject）

### 1.1 四个方案定义

1) **Step方案1（历史基线）**  
   - 映射为：`Results_20Hypo_10round_No-Evo_251026/outputs/eval_index.json`

2) **legacy（当前主线后端）**  
   - 统计口径：3 次运行均值±标准差（N=60）

3) **langgraph（开源替换A）**  
   - 统计口径：3 次运行均值±标准差（N=60）

4) **autogen（开源替换B）**  
   - 统计口径：3 次运行均值±标准差（N=60）

> 已确认：Step方案1 基线固定为 `Results_20Hypo_10round_No-Evo_251026/outputs/eval_index.json`（用户确认）。

---

## 2. 数据来源

### 2.1 Step方案1（历史）

- `Results_20Hypo_10round_No-Evo_251026/outputs/eval_index.json`

### 2.2 三个新方案（3-run 聚合）

- `eval_outputs/20260205_step1_backend_eval/legacy/eval_index.json`
- `eval_outputs/20260205_step1_backend_eval/repeats/legacy/run_01/eval_index.json`
- `eval_outputs/20260205_step1_backend_eval/repeats/legacy/run_02/eval_index.json`

- `eval_outputs/20260205_step1_backend_eval/langgraph/eval_index.json`
- `eval_outputs/20260205_step1_backend_eval/repeats/langgraph/run_01/eval_index.json`
- `eval_outputs/20260205_step1_backend_eval/repeats/langgraph/run_02/eval_index.json`

- `eval_outputs/20260205_step1_backend_eval/autogen/eval_index.json`
- `eval_outputs/20260205_step1_backend_eval/repeats/autogen/run_01/eval_index.json`
- `eval_outputs/20260205_step1_backend_eval/repeats/autogen/run_02/eval_index.json`

### 2.3 机器可复核汇总文件

- `eval_outputs/20260205_step1_backend_eval/repeats/four_way_with_step_plan1_20260206.json`
- `eval_outputs/20260205_step1_backend_eval/repeats/backend_repeat_summary_20260206.json`
- `eval_outputs/20260205_step1_backend_eval/repeats/backend_repeat_pooled_20260206.json`

---

## 3. 四方案主表（统一横评）

| 方案 | 统计口径 | Accept% | (Accept+Weak)% | MeanScore | DirPass% | SigPass% | StabPass% | R2mean | LOYOmean | 总耗时(s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Step方案1(历史) | 单次 N=20 | 25.0 | 50.0 | 53.33 | 45.0 | 60.0 | 50.0 | 0.526 | 0.550 | - |
| legacy | 3次均值±std (N=60) | 38.3±15.5 | 43.3±12.5 | 53.56±11.31 | 50.0±8.2 | 80.0±7.1 | 41.7±17.0 | 0.846±0.049 | 0.508±0.104 | 515.1±136.3 |
| langgraph | 3次均值±std (N=60) | 45.0±21.2 | 50.0±17.8 | 66.65±10.83 | 70.0±7.1 | 95.0±4.1 | 48.3±18.9 | 0.884±0.037 | 0.511±0.194 | 759.4±362.1 |
| autogen | 3次均值±std (N=60) | 23.3±6.2 | 35.0±8.2 | 57.79±2.94 | 71.7±2.4 | 98.3±2.4 | 31.7±4.7 | 0.873±0.076 | 0.372±0.061 | 1228.1±41.6 |

---

## 4. 相对 Step方案1 的增量对比（关键）

以 Step方案1（历史）为基线，比较三新方案：

### 4.1 legacy vs Step方案1

- Accept%：`+13.3` 个百分点（38.3 vs 25.0）
- MeanScore：`+0.24`（53.56 vs 53.33，基本持平）
- DirPass%：`+5.0` 个百分点
- SigPass%：`+20.0` 个百分点
- StabPass%：`-8.3` 个百分点
- LOYOmean：`-0.042`

**解释**：legacy 提升了通过率和显著性，但稳定性退步，属于“更容易过方向/显著，跨年稳定略弱”的形态。

### 4.2 langgraph vs Step方案1

- Accept%：`+20.0` 个百分点（45.0 vs 25.0）
- MeanScore：`+13.33`（66.65 vs 53.33）
- DirPass%：`+25.0` 个百分点
- SigPass%：`+35.0` 个百分点
- StabPass%：`-1.7` 个百分点（接近持平）
- LOYOmean：`-0.039`

**解释**：langgraph 在“可接受率 + 综合分 + 方向/显著”上显著优于 Step方案1，同时稳定性几乎持平，是当前综合最优替换路径。

### 4.3 autogen vs Step方案1

- Accept%：`-1.7` 个百分点（23.3 vs 25.0）
- MeanScore：`+4.47`（57.79 vs 53.33）
- DirPass%：`+26.7` 个百分点
- SigPass%：`+38.3` 个百分点
- StabPass%：`-18.3` 个百分点
- LOYOmean：`-0.178`

**解释**：autogen 是典型“显著性强但稳定性弱”，导致最终 accept 不升反降。

---

## 5. 四方案多维排名（按业务可用性）

### 5.1 质量（MeanScore + Accept%）

1. **langgraph**
2. legacy
3. autogen
4. Step方案1

### 5.2 稳定性（StabPass% + LOYOmean）

1. **Step方案1**（历史稳定性基线仍最高）
2. langgraph（接近 Step方案1）
3. legacy
4. autogen

### 5.3 统计显著能力（SigPass%）

1. autogen
2. langgraph
3. legacy
4. Step方案1

### 5.4 计算成本（总耗时）

1. **legacy**（新方案里最省时）
2. langgraph
3. autogen
4. Step方案1（历史未记录完整 timings，无法同口径）

---

## 6. 关键结论（四方案一起看）

1) 如果目标是“替换 Step方案1 后整体质量显著上升”，**langgraph 是首选**。  
2) 如果目标是“尽量低成本 + 小改动”，legacy 可作为过渡方案。  
3) autogen 当前不适合直接做主线 Step1（稳定性不足造成 accept 不升）。  
4) Step方案1 的优势仍在“稳定性基线较高”，值得把其稳定性约束迁移到 langgraph 流程中。

---

## 7. 建议的落地策略（可直接执行）

- 策略A（推荐）：**主线切 langgraph**，并加“稳定性守门”
  - Step2 限制复杂度（例如 confounders <= 4）
  - Step1/Step2 prompt 增加“跨年稳定优先”硬约束

- 策略B（保守）：legacy 继续跑 + langgraph 并行灰度
  - 每批次保留 20% langgraph 试验配额
  - 连续 3 批满足稳定性阈值后再全量切换

- 策略C（暂缓）：autogen 保留为探索分支，不作为默认 Step1

---

## 8. 复现实验命令（四方案口径）

### 8.1 三新方案（已完成 3-run）

```bash
# legacy
python run_all.py --from 1 --to 5 --auto-yes --step1-backend legacy --output-root eval_outputs/20260205_step1_backend_eval/repeats/legacy/run_01 --skip-symlink --data-mode wide --wide-csv eval_data/wide_legacy.csv --auto-complement --target-y soil_loss_proxy --n 20
python run_all.py --from 1 --to 5 --auto-yes --step1-backend legacy --output-root eval_outputs/20260205_step1_backend_eval/repeats/legacy/run_02 --skip-symlink --data-mode wide --wide-csv eval_data/wide_legacy.csv --auto-complement --target-y soil_loss_proxy --n 20

# langgraph
python run_all.py --from 1 --to 5 --auto-yes --step1-backend langgraph --output-root eval_outputs/20260205_step1_backend_eval/repeats/langgraph/run_01 --skip-symlink --data-mode wide --wide-csv eval_data/wide_langgraph.csv --auto-complement --target-y soil_loss_proxy --n 20
python run_all.py --from 1 --to 5 --auto-yes --step1-backend langgraph --output-root eval_outputs/20260205_step1_backend_eval/repeats/langgraph/run_02 --skip-symlink --data-mode wide --wide-csv eval_data/wide_langgraph.csv --auto-complement --target-y soil_loss_proxy --n 20

# autogen
python run_all.py --from 1 --to 5 --auto-yes --step1-backend autogen --output-root eval_outputs/20260205_step1_backend_eval/repeats/autogen/run_01 --skip-symlink --data-mode wide --wide-csv eval_data/wide_autogen.csv --auto-complement --target-y soil_loss_proxy --n 20
python run_all.py --from 1 --to 5 --auto-yes --step1-backend autogen --output-root eval_outputs/20260205_step1_backend_eval/repeats/autogen/run_02 --skip-symlink --data-mode wide --wide-csv eval_data/wide_autogen.csv --auto-complement --target-y soil_loss_proxy --n 20
```

### 8.2 Step方案1（历史）

- 已直接读取历史产物：`Results_20Hypo_10round_No-Evo_251026/outputs/eval_index.json`

