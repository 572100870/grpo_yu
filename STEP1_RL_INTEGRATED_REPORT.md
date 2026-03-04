# Step1 大模型强化学习融合文档（代码核对版）

> **文档版本**: v2.1 (2026-02-01 更新)
> **核对基准**: 项目代码实际实现

本文档整合项目内已有强化学习相关材料，并以代码为准做纠错与补充，目标是给出"把 Step1 做成大模型强化学习"的可落地方案。当前内容仅基于仓库内文件，外部资料未纳入；如果需要扩展外部调研，请单独追加。

> 说明：仓库中还存在 `RL_DEMO_GUIDE.md` / `STEP1_RL_DEMO.md` 等历史文档，若与本文档冲突，以本文档为准。

## 0. 目标与范围

- **目标**：将 Step1（假说生成）作为策略模型 πθ，通过 Step2/3/5 的评测环境进行强化学习优化。
- **范围**：只调整 Step1 生成策略与 RL 训练流程，不改变现有评测逻辑与评分标准。
- **约束**：项目当前 Step1/Step2/Step3 依赖 LLM API；若要完全离线/确定性，需做额外改造。
- **算法**：采用 GRPO (Group Relative Policy Optimization) 算法，基于 TRL 库实现。

## 1. 事实基线（以代码为准）

### 1.1 核心流水线与职责

| 步骤 | 脚本 | 职责 | LLM调用 |
|------|------|------|---------|
| Step1 | `step1_make_hypotheses.py` | 假说生成 | 是 (默认模型: `qwen-plus-2025-09-11`) |
| Step2 | `step2_make_plans.py` | 计划生成 | 是 (温度=0.2, 模型: `qwen3-coder-plus`) |
| Step3 | `step3_make_scripts.py` | 代码生成与执行 | 是 (温度=0.1, 模型: `qwen3-coder-plus`) |
| Step5 | `step5_policy_and_eval.py` | 确定性评分 | 否 (本地计算) |
| Step6 | `step6_llm_explain.py` | LLM解释 | 是 |
| Step7 | `step7_select_and_viz.py` | 选择与可视化 | 否 |
| Step8 | `step8_log_and_summarize.py` | 归档与台账 | 否 |
| Step9 | `step9_make_evolution_guidance.py` | 演化指导生成 | 否 |

**各步骤详细说明：**

- **Step1 假说生成**：`step1_make_hypotheses.py`
  - 通过 LLM API 生成 JSON 假说，提示中包含"至少 1 个时空变量 + 至少 1 个交互项"等硬性约束
  - 使用 `knowledge_base.json` 做 expected_sign 的补齐与纠偏（`post_enforce_with_knowledge()` 函数）
  - 支持自动选择目标变量 y（`--target-y auto`）
  - 输出：`hypotheses_raw.txt`/`hypotheses.json`/`data_requirements.json` 同步到 `<OUTPUT_ROOT>/`；`step1_evo_prompt.md`/`step1_evo_actions.md` 位于 `<OUTPUT_ROOT>/<target_y>/`（并在 `epoch_*` 快照目录中留存）

- **Step2 计划生成**：`step2_make_plans.py`
  - 通过 LLM 生成 plan，**温度=0.2**，seed=42
  - 会读取 `complexity_policy.json`（如存在）并裁剪复杂度
  - 使用 `FORBID_MAIN` 机制将代理变量（如 `rainfall_intensity`, `potential_evapotranspiration`, `drought_index`）移入 confounders

- **Step3 代码生成与执行**：`step3_make_scripts.py`
  - 通过 LLM 生成 bindings（**温度=0.1**，seed=42），写 runner 并执行统计回归
  - 产出 `metrics_*.json`、`metrics_index.json` 等指标
  - 支持 moderators 自动交互项生成

- **Step5 评分**：`step5_policy_and_eval.py`
  - 读取 `scoring_policy.json`（必须 `draft=false`）做**确定性评分**，不调用 LLM
  - 输出 `eval_index.json`、`eval_*.json`、`eval_report.md`

- **总控**：`run_all.py`
  - 使用 `--from/--to` 控制流程（范围 1-9）
  - 支持 `OUTPUT_ROOT` 隔离与 `--skip-symlink --local-fresh-run` 并行
  - 内置计时功能，输出 `timings_*.json`

### 1.2 强化学习相关脚本现状

#### 1.2.1 GRPO Demo（核心）：`demo_train_step1_grpo.py`

**版本**: v2.0 (2026-01-13 修复版)

**训练配置**（代码实际值）：
```python
GRPO_CONFIG = {
    "num_generations": 8,           # 每个 prompt 生成的候选数
    "beta": 0.04,                   # KL 散度系数，防止模式崩塌
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "generation_batch_size": 4,
    "temperature": 0.8,             # 生成温度
    "max_new_tokens": 1024,
    "learning_rate": 1e-6,
    "max_steps": 500,
    "max_grad_norm": 1.0,           # 梯度裁剪
    "warmup_steps": 50,
    "save_steps": 100,
    "save_total_limit": 3,
}
```

**训练模型**：`Qwen/Qwen2-0.5B-Instruct`

**Reward 设计**（v2.0 细粒度惩罚）：
```python
REWARD_CONFIG = {
    "gate_penalties": {
        "empty_output": -1.0,           # 完全没有输出
        "no_json_structure": -0.95,     # 没有 JSON 结构
        "json_parse_failed": -0.8,      # 有 JSON 结构但解析失败
        "wrong_array_length": -0.7,     # JSON 解析成功但数组长度错误
        "missing_required_field": -0.6, # 缺少必需字段
        "invalid_variable": -0.5,       # 变量不在可用列表中
        "invalid_sign": -0.55,          # expected_sign 格式错误
        "constraint_violation": -0.6,   # 违反复杂度/时空约束
    },
    "env_failure": -1.0,
    "direction_weight": 0.05,
    "stability_weight": 0.05,
}

DEC_BONUS = {
    "accept": 0.20,
    "weak-accept": 0.10,
    "revise": 0.0,
    "reject": -0.05,
}
```

**门禁检查**：
- JSON 解析 + 变量检查
- 当前 demo 使用 `require_spatiotemp=False`、`require_interaction=False`（放宽模式）
- 支持 `max_x=8`、`max_inter=5` 复杂度约束

**环境调用**：`run_all.py --from 2 --to 5`，每条样本独立 `OUTPUT_ROOT`

**新增特性（v2.0）**：
- 添加 `ref_model` 防止灾难性遗忘
- 添加 `GRPOMonitorCallback` 监控训练状态
- 检测模式崩塌（reward 方差过低）
- 检测 KL 散度过大

#### 1.2.2 状态构建：`prepare_rl_states.py`

- 从 `step1_evo_prompt.md` 提取 state，生成 `states.jsonl`
- 支持多源目录、多 target_y、去重
- 支持 `--simplify` 简化 prompt（适合小模型）
- 支持 `--duplicate N` 扩充训练集

#### 1.2.3 链路验证：`test_rl_pipeline.py`

测试内容：
1. 门禁检查逻辑（8 个测试用例）
2. 环境评测链路
3. Reward 函数批量调用

### 1.3 依赖与版本

**核心依赖**（`requirements.txt` 实际版本）：

| 类别 | 包名 | 版本 |
|------|------|------|
| LLM API | openai | 2.5.0 |
| 深度学习 | torch | 2.6.0 |
| Transformers | transformers | 4.57.0 |
| TRL | trl | 0.23.1 |
| PEFT | peft | 0.15.1 |
| Accelerate | accelerate | 1.6.0 |
| 数据处理 | pandas | 2.3.3 |
| 统计分析 | statsmodels | 0.14.5 |

**Python 版本**：推荐 3.10+

**CUDA 支持**：包含 nvidia-cublas-cu12、nvidia-cudnn-cu12 等 CUDA 12.4 依赖

**安装方式**：
```bash
conda create -n grpo python=3.10
conda activate grpo
pip install -r requirements.txt
```

## 2. 强化学习任务定义（结合项目现状）

### 2.1 任务映射

| RL 概念 | 项目映射 | 说明 |
|---------|----------|------|
| **State** | Step1 prompt 快照 | `step1_evo_prompt.md` 或其简化版 |
| **Policy** | 可训练 LLM | 当前 demo 为 `Qwen/Qwen2-0.5B-Instruct` |
| **Action** | 假说 JSON 数组 | 长度=1 的 JSON 数组 |
| **Environment** | Step2 → Step3 → Step5 | 下游评测流水线 |
| **Reward** | 综合评分 | `eval_index.json` 中的分数 + 决策加成 |
| **Episode** | 单步 | Contextual Bandit 设定 |

### 2.2 典型 reward 计算（当前 demo）

```python
# 基础分数（0-1 范围）
R = overall_score_0_100 / 100

# 决策加成
R += DEC_BONUS[decision]  # accept: +0.20, weak-accept: +0.10, revise: 0, reject: -0.05

# 子分数 shaping
R += 0.05 * direction / 100
R += 0.05 * stability / 100
```

**Reward 范围**：约 `[-1.0, 1.3]`
- 门禁失败：`-1.0` 到 `-0.5`（分层惩罚）
- 环境评测失败：`-1.0`
- 正常评测：`0.0` 到 `1.3`

### 2.3 变量别名系统

项目使用统一的别名工具 `alias_utils.py`，确保各环节变量名一致：

```python
ALIASES = {
    "NDVI": "NDVI_mean",
    "land_use": "landuse",
    "total_rainfall": "annual_total_precip",
    "extreme_rain_days": "extreme_rain_days_p95",
    "precip": "annual_total_precip",
    "temp": "temperature",
    # ... 更多别名
}
```

**默认可用变量集合**（fake_data 流水线）：
```python
DEFAULT_AVAILABLE_VARS = {
    "soil_loss_rate", "slope", "elevation", "soil_organic_carbon", "pH",
    "NDVI_mean", "landuse", "cropland_ratio",
    "rainfall_intensity", "annual_total_precip", "extreme_rain_days_p95", "drought_index",
    "year", "latitude", "longitude",
}
```

**时空变量**：`{"year", "latitude", "longitude"}`

## 3. 现有文档与代码不一致点（已核对纠正）

以下内容以代码为准，列出需要注意的关键点：

### 3.1 门禁约束与 Step1 prompt 不一致

| 项目 | Step1 prompt | RL Demo 门禁 | 状态 |
|------|--------------|--------------|------|
| 时空变量 | 强制"至少 1 个" | `require_spatiotemp=False` | ⚠️ 不一致 |
| 交互项 | 强制"至少 1 个" | `require_interaction=False` | ⚠️ 不一致 |

**建议**：如果希望 RL 输出与 Step1 风格一致，需收紧门禁或放宽 prompt。

### 3.2 Step1 输出后处理未纳入 RL

- Step1 在生成后会用 KB 补齐/纠偏 `expected_sign`（`post_enforce_with_knowledge()` 函数）
- RL demo 未执行该逻辑，导致 reward 可能惩罚"本可被修正"的输出
- **建议**：在评测前对 action 做同样的 KB 纠偏

### 3.3 训练模型与生产模型不一致

| 场景 | 模型 | 可训练 |
|------|------|--------|
| Step1 生产 | `qwen-plus-2025-09-11` (API) | 否 |
| RL Demo | `Qwen/Qwen2-0.5B-Instruct` (本地) | 是 |

**建议**：若目标是"替换 Step1"，需将 Step1 改为本地模型推理，或提供模型切换入口。

### 3.4 保存策略配置（已修复）

- ~~旧文档示例使用 `save_steps=0`~~
- **当前代码**：`save_strategy="steps"` + `save_steps=100`（正确）

### 3.5 环境非确定性

| 步骤 | 温度 | seed | 确定性 |
|------|------|------|--------|
| Step2 | 0.2 | 42 | 近似确定 |
| Step3 | 0.1 | 42 | 近似确定 |
| Step5 | N/A | N/A | 完全确定 |

**注意**：虽然设置了 seed，但 LLM API 的确定性仍依赖服务端实现。

### 3.6 可用变量来源不稳定

- RL demo 在 prompt 缺失时会退回 `DEFAULT_AVAILABLE_VARS`（仅适配 fake_data）
- 在 wide 模式或自定义数据时可能不匹配，导致门禁误判
- **建议**：从 state 中显式传递 `available_vars`

### 3.7 未验证 target_y 一致性

- `validate_hypothesis()` 未强制 `variables.y == target_y`
- 若模型输出 y 与 state 不一致，评测结果可能失真
- **建议**：在门禁中添加 y 一致性检查

### 3.8 多条假说的处理

- RL reward 只读取 `eval_index.json` 的第一条记录
- 必须确保 action 数组长度为 1
- **当前状态**：门禁已检查 `len(arr) != 1`

### 3.9 complexity_policy.json 未复制

- `run_environment()` 只复制 `knowledge_base.json`/`scoring_policy.json`/`data_requirements.json`
- 若基线环境存在 `complexity_policy.json`，评测行为会与基线不一致
- **建议**：在复制列表中添加 `complexity_policy.json`

## 4. 推荐融合方案（可落地流程）

### 4.1 基线环境冻结（一次性）

**步骤**：

```bash
# 1. 设置输出目录
export OUTPUT_ROOT=/tmp/grpo_step1_rl/base

# 2. 运行完整流程
python run_all.py --from 1 --to 5 \
    --data-mode multi \
    --n 1 \
    --target-y soil_loss_rate \
    --fresh-run \
    --local-fresh-run \
    --skip-symlink \
    --auto-yes

# 3. 确认 scoring_policy.json 为 draft=false
cat $OUTPUT_ROOT/scoring_policy.json | grep draft
```

**产出文件**：
- `scoring_policy.json` (draft=false)
- `knowledge_base.json`
- `data_requirements.json`
- `current_target_y.txt`（便于追踪实际 target_y）
- `<target_y>/step1_evo_prompt.md`（Step1 prompt snapshot；RL 的 state 来源，注意不在根目录）

### 4.2 构建 RL 状态数据

```bash
# 基本用法（推荐：显式指定 target_y 子目录）
python prepare_rl_states.py --sources /tmp/grpo_step1_rl/base/soil_loss_rate

# 或：从基线根目录出发，配合 --target-ys 自动进入子目录
python prepare_rl_states.py --sources /tmp/grpo_step1_rl/base --target-ys soil_loss_rate

# 简化 prompt（适合小模型）
python prepare_rl_states.py --sources /tmp/grpo_step1_rl/base --target-ys soil_loss_rate --simplify

# 多目标 y
python prepare_rl_states.py --sources /tmp/grpo_step1_rl/base --target-ys soil_loss_rate,sediment_yield

# 扩充训练集
python prepare_rl_states.py --sources /tmp/grpo_step1_rl/base --target-ys soil_loss_rate --duplicate 10
```

**输出**：`/tmp/grpo_step1_rl/states.jsonl`

### 4.3 Action 规范化（建议加入）

建议在评测前做与 Step1 一致的后处理：

```python
# 1. 变量别名统一
from alias_utils import canon_var
normalized_vars = [canon_var(v) for v in variables]

# 2. 补齐/纠偏 expected_sign（复用 Step1 逻辑）
# 参考 step1_make_hypotheses.py 中的 post_enforce_with_knowledge()

# 3. 强制 variables.y == target_y
if hyp["variables"]["y"] != target_y:
    return False, "y mismatch"

# 4. 严格限制 action 为长度=1 的 JSON 数组
if len(arr) != 1:
    return False, "must have exactly 1 hypothesis"
```

### 4.4 门禁策略对齐

根据目标取舍门禁规则：

| 目标 | require_spatiotemp | require_interaction | 说明 |
|------|-------------------|---------------------|------|
| 复现 Step1 风格 | True | True | 严格模式 |
| 降低学习难度 | False | False | 放宽模式（当前 demo） |
| 渐进式训练 | 先 False 后 True | 先 False 后 True | 分阶段收紧 |

### 4.5 环境评测隔离与一致性

**推荐复制的基线资产**：

```python
COPY_FILES = [
    "knowledge_base.json",
    "scoring_policy.json",
    "complexity_policy.json",  # 重要：当前 demo 未复制
    "data_requirements.json",
]

# 复制 alias_utils.py（runner 脚本需要）
shutil.copy2(ROOT / "alias_utils.py", tmp_dir / "alias_utils.py")
```

**环境变量设置**：

```bash
export OUTPUT_ROOT=<临时目录>
export TARGET_Y=<state.target_y>
export DATA_MODE=multi  # 或 wide
export WIDE_CSV=<宽表路径>  # 若为 wide 模式
```

### 4.6 Reward 设计建议

**当前 demo 的 reward 结构**：

```
总 Reward = 基础分 + 决策加成 + 子分数 shaping
         = (overall_score / 100) + DEC_BONUS + 0.05*(direction + stability)/100
```

**建议优化**：

1. **Reward 归一化**：clip 到 `[-1, 1.3]`
2. **分层惩罚**：已在 v2.0 实现（见 `REWARD_CONFIG`）
3. **记录详情**：保存 `eval_index.json` 以便离线分析
4. **缓存机制**：相同假说只评测一次（已实现 `_reward_cache`）

### 4.7 噪声控制（强烈建议）

当前噪声来源主要是 Step2/3 的 LLM：

| 方案 | 实现方式 | 优点 | 缺点 |
|------|----------|------|------|
| A. 降温 | 将 Step2/3 的 temperature 改为 0 | 最简单 | 可能影响生成质量 |
| B. 缓存 | 同一假说只评一次 | 已实现 | 内存占用 |
| C. 本地化 | 改为本地 deterministic 规划/脚本生成器 | 完全确定 | 开发成本高 |

**推荐**：先使用方案 B（缓存），必要时结合方案 A（降温）。

## 5. 训练策略建议（面向稳定性）

### 5.1 训练配置要点

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `num_generations` | ≥ 4（当前 8） | 降低组内方差 |
| `beta` | 0.04 | KL 约束，防止模式崩塌 |
| `max_new_tokens` | ≥ 512（当前 1024） | 避免 JSON 被截断 |
| `learning_rate` | 1e-6 | 较小学习率，更稳定 |
| `max_grad_norm` | 1.0 | 梯度裁剪 |
| `warmup_steps` | 50 | 预热步数 |
| `ref_model` | 与 model 相同 | 固定参考策略，降低灾难性遗忘 |

### 5.2 训练流程建议

```
阶段 1: 链路验证
├── 运行 test_rl_pipeline.py 验证门禁和环境
├── 确认基线环境产出正确
└── 检查 states.jsonl 格式

阶段 2: 小规模试跑
├── 使用小模型（Qwen2-0.5B）
├── max_steps=50 快速验证
├── 观察 reward 分布和门禁通过率
└── 检查是否有模式崩塌

阶段 3: 正式训练
├── 扩展到更大模型或更复杂 state
├── max_steps=500+
├── 保留门禁日志与 reward 分布
└── 定期检查 checkpoint 质量

阶段 4: 评估与部署
├── 在测试集上评估生成质量
├── 对比 RL 前后的假说质量
└── 集成到 Step1 流程
```

### 5.3 监控指标

**GRPOMonitorCallback 监控内容**：

| 指标 | 正常范围 | 异常信号 |
|------|----------|----------|
| reward_mean | 逐步上升 | 持续下降或剧烈波动 |
| reward_std | > 0.01 | < 0.01（模式崩塌） |
| kl_div | < 0.5 | > 0.5（策略偏离过大） |
| loss | 稳定下降 | NaN 或 > 1e6 |

### 5.4 常见问题与解决

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| reward 一直为负 | 门禁过严 / JSON 修复失败 | 放宽门禁 / 检查 JSON 修复逻辑 |
| reward 方差为 0 | 模式崩塌 | 增加 beta / 降低 learning_rate |
| 训练不稳定 | 梯度爆炸 | 降低 max_grad_norm / 增加 warmup |
| 内存不足 | batch_size 过大 | 减小 batch_size / 增加 gradient_accumulation |

## 6. 验证与排错清单

### 6.1 快速验证命令

```bash
# 1. 验证 RL 链路
python test_rl_pipeline.py

# 2. 检查基线环境
ls -la /tmp/grpo_step1_rl/base/
cat /tmp/grpo_step1_rl/base/scoring_policy.json | head -5

# 3. 检查状态文件
wc -l /tmp/grpo_step1_rl/states.jsonl
head -1 /tmp/grpo_step1_rl/states.jsonl | python -m json.tool

# 4. 试运行训练（快速验证）
CUDA_VISIBLE_DEVICES=0 python demo_train_step1_grpo.py
```

### 6.2 常见问题排查

| 问题 | 检查点 | 解决方案 |
|------|--------|----------|
| `eval_index.json` 缺失 | Step2/3 是否报错 | 检查 LLM API 连接、变量是否缺失 |
| reward 一直为负 | JSON 修复与门禁规则 | 检查 `try_parse_action()` 输出 |
| 奖励波动极大 | Step2/3 温度与 API 波动 | 降低温度或启用缓存 |
| 模型不生成 JSON | prompt 格式问题 | 使用 `--simplify` 简化 prompt |
| 内存溢出 | batch_size 或 num_generations | 减小相关参数 |

### 6.3 日志文件位置

| 文件 | 位置 | 内容 |
|------|------|------|
| RL 训练日志 | `./rl_demo.log` | 训练过程详细日志 |
| 计时日志 | `<OUTPUT_ROOT>/timings_*.json` | 各步骤耗时 |
| 评测结果 | `<tmp_dir>/eval_index.json` | 单次评测详情 |

## 7. 建议的下一步改造（可选）

### 7.1 短期改进（低成本）

| 改进项 | 说明 | 优先级 |
|--------|------|--------|
| 复制 complexity_policy.json | 在 `run_environment()` 中添加 | 高 |
| 添加 y 一致性检查 | 在门禁中验证 `variables.y == target_y` | 高 |
| 抽取 Step1 后处理模块 | 供 RL 直接复用 `post_enforce_with_knowledge()` | 中 |

### 7.2 中期改进（需要开发）

| 改进项 | 说明 | 优先级 |
|--------|------|--------|
| 提供本地推理模式 | HF 模型 + tokenizer，避免 API 模型不可训练 | 高 |
| 构建离线评测缓存 | 降低 RL 训练成本 | 中 |
| 分阶段训练 | 先做格式/约束对齐，再做高质量机制探索 | 中 |

### 7.3 长期改进（架构级）

| 改进项 | 说明 | 优先级 |
|--------|------|--------|
| Step2/3 本地化 | 使用规则引擎替代 LLM，实现完全确定性 | 低 |
| 多假说并行评测 | 支持 action 数组长度 > 1 | 低 |
| 在线学习模式 | 边生产边训练 | 低 |

### 7.4 v2.1 下一步落地（建议按顺序推进，RL 为主）

1. **先把链路“对齐且可复现”**  
   - 修正文档/脚本里 **state 的来源路径**：`<OUTPUT_ROOT>/<target_y>/step1_evo_prompt.md`（见 4.2）  
   - 冻结环境资产：`scoring_policy.json(draft=false)` + `knowledge_base.json` + `data_requirements.json`  
   - 建议固定一个 `states_eval.jsonl`（从 `states.jsonl` hash 切分）作为长期对比集，避免训练过程“看答案”

2. **把 Step1 的后处理纳入 RL（减少无谓惩罚）**  
   - 复用 `step1_make_hypotheses.py` 的 `post_enforce_with_knowledge()`（建议抽成独立模块供 RL 直接 import）  
   - 门禁补齐：强制 `variables.y == target_y`（避免跨目标漂移）  
   - 分阶段收紧约束：`(spatiotemp=False, interaction=False) → (True, False) → (True, True)`（先学会输出合法 JSON，再对齐生产风格）

3. **降低 Step2/3 的噪声（提升 reward 信噪比）**  
   - `demo_train_step1_grpo.py/run_environment()` 增加复制 `complexity_policy.json`（确保与基线一致）  
   - 为 `step2_make_plans.py` / `step3_make_scripts.py` 增加 temperature 的可配置入口（env 或 CLI），RL 训练时可设为 `0` 或极低

4. **建立“能量化的进步”验收标准**（建议同时记录门禁通过率）  
   - 在固定 `states_eval.jsonl` 上对比 baseline vs RL checkpoint：`reward_mean/median`、`accept+weak-accept` 比例、`overall_score_0_100` 均值、各 `subscores` 均值/方差  
   - 以“评测结果可复现 + 指标可提升”为验收门槛，再考虑把 RL 模型接入 Step1 生产路径

## 8. 关键文件清单（便于落地）

### 8.1 核心脚本

| 文件 | 路径 | 说明 |
|------|------|------|
| 入口脚本 | `run_all.py` | 总控，支持 Step1-9 |
| Step1 | `step1_make_hypotheses.py` | 假说生成 |
| Step2 | `step2_make_plans.py` | 计划生成 |
| Step3 | `step3_make_scripts.py` | 代码生成与执行 |
| Step5 | `step5_policy_and_eval.py` | 确定性评分 |
| Step6 | `step6_llm_explain.py` | LLM 解释 |
| Step7 | `step7_select_and_viz.py` | 选择与可视化 |
| Step8 | `step8_log_and_summarize.py` | 归档与台账 |
| Step9 | `step9_make_evolution_guidance.py` | 演化指导 |

### 8.2 RL 相关脚本

| 文件 | 路径 | 说明 |
|------|------|------|
| RL Demo | `demo_train_step1_grpo.py` | GRPO 训练主脚本 (v2.0) |
| 状态构建 | `prepare_rl_states.py` | 生成 states.jsonl |
| 链路测试 | `test_rl_pipeline.py` | 验证门禁和环境 |
| Qwen 训练 | `train_grpo_qwen.py` | Qwen 模型训练脚本 |

### 8.3 工具脚本

| 文件 | 路径 | 说明 |
|------|------|------|
| 别名工具 | `alias_utils.py` | 变量名规范化 |
| 补列工具 | `compute_complementary_index.py` | 宽表字段补充 |
| 分析工具 | `analyze_iterations.py` | 迭代分析 |
| 演化分析 | `analyze_evolution.py` | 演化效果分析 |

### 8.4 配置文件

| 文件 | 位置 | 说明 |
|------|------|------|
| 依赖版本 | `requirements.txt` | Python 依赖 |
| 评分规则 | `<OUTPUT_ROOT>/scoring_policy.json` | 评分策略（需 draft=false） |
| 知识库 | `<OUTPUT_ROOT>/knowledge_base.json` | 累积知识 |
| 复杂度策略 | `<OUTPUT_ROOT>/complexity_policy.json` | 复杂度约束 |
| 数据需求 | `<OUTPUT_ROOT>/data_requirements.json` | 变量清单 |

### 8.5 数据目录

| 目录 | 说明 |
|------|------|
| `fake_data/` | 多表模式测试数据 |
| `yu_data/` | 黄河区域真实数据 |
| `data/` | 原始数据目录 |
| `outputs/` | 当前轮次输出 |
| `outputs_by_y/` | 按目标变量分桶的输出 |

## 9. 快速开始指南

### 9.1 环境准备

```bash
# 1. 创建环境
conda create -n grpo python=3.10
conda activate grpo

# 2. 安装依赖
pip install -r requirements.txt

# 3. 设置 API Key（如需使用 LLM API）
export API_KEY=your_api_key
export BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

### 9.2 运行 RL 训练

```bash
# 1. 创建基线环境
export OUTPUT_ROOT=/tmp/grpo_step1_rl/base
python run_all.py --from 1 --to 5 --data-mode multi --n 1 \
    --target-y soil_loss_rate --fresh-run --local-fresh-run \
    --skip-symlink --auto-yes

# 2. 准备状态数据
python prepare_rl_states.py --sources /tmp/grpo_step1_rl/base --target-ys soil_loss_rate

# 3. 验证链路
python test_rl_pipeline.py

# 4. 开始训练
CUDA_VISIBLE_DEVICES=0 python demo_train_step1_grpo.py
```

### 9.3 训练输出

训练完成后，checkpoint 输出保存在 `./grpo_step1_demo_output/`：
- `checkpoint-*/`: 模型检查点
- 训练日志：`./rl_demo.log`

---

**文档维护说明**：
- 本文档基于代码实际实现编写，如代码更新请同步更新文档
- 最后更新：2026-02-01
- 核对脚本版本：demo_train_step1_grpo.py v2.0
