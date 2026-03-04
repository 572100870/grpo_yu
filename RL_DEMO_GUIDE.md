# Step1 强化学习 (GRPO) Demo 详细指南

## 概述

本 Demo 将假说生成模块 (Step1) 作为强化学习的策略模型 πθ，在固定的下游评测环境 (Step2/3/5) 中进行 GRPO (Group Relative Policy Optimization) 训练。目标是让模型学会生成更高质量、更容易通过统计检验的科学假说。

## 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        GRPO 训练循环                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐        │
│   │   State     │───▶│   Policy    │───▶│   Action    │        │
│   │  (Prompt)   │    │  (LLM πθ)   │    │ (Hypothesis)│        │
│   └─────────────┘    └─────────────┘    └──────┬──────┘        │
│                                                 │               │
│                                                 ▼               │
│   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐        │
│   │   Reward    │◀───│ Environment │◀───│    Gate     │        │
│   │  (Score)    │    │ (Step2-5)   │    │   Check     │        │
│   └─────────────┘    └─────────────┘    └─────────────┘        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## 核心组件

### 1. 状态 (State)

- **来源**: Step1 的 prompt 快照 (`step1_evo_prompt.md`)
- **内容**: 包含可用变量列表、目标变量、知识库摘要、数据画像等
- **格式**: JSONL 文件，每行一个 state

```json
{
  "prompt": "你是一名地表过程与水土保持领域的科研助理...",
  "target_y": "soil_loss_rate",
  "available_vars": ["slope", "NDVI_mean", "annual_total_precip", ...],
  "source_file": "/path/to/step1_evo_prompt.md"
}
```

### 2. 动作 (Action)

- **格式**: 长度为 1 的假说 JSON 数组
- **必需字段**:
  - `variables.y`: 目标变量
  - `variables.x`: 自变量列表
  - `expected_sign`: 预期方向 (`+` 或 `-`)

```json
[{
  "id": "H1",
  "statement": "坡度增加导致土壤流失增加",
  "variables": {
    "y": "soil_loss_rate",
    "x": ["slope", "annual_total_precip", "year"]
  },
  "expected_sign": {"slope": "+", "annual_total_precip": "+"},
  "scope": {"space": "黄土高原", "time": "2000-2025"}
}]
```

### 3. 门禁检查 (Gate Check)

在进入环境评测前，对 Action 进行合法性验证：

| 检查项 | 说明 | 失败惩罚 |
|--------|------|----------|
| JSON 解析 | 必须是合法 JSON | reward = -1 |
| 数组长度 | 必须恰好 1 条假说 | reward = -1 |
| 变量存在性 | x 中的变量必须在 available_vars 中 | reward = -1 |
| 符号合法性 | expected_sign 只能是 `+` 或 `-` | reward = -1 |
| 时空约束 | 至少包含 1 个时空变量 (year/lat/lon) | reward = -1 |
| 复杂度约束 | x ≤ 8 个，交互项 ≤ 5 个 | reward = -1 |

### 4. 环境评测 (Environment)

对通过门禁的 Action，运行 Step2 → Step5 流水线：

```
Step2 (Planner)     → 生成回归计划 (plans.json)
Step3 (Coder+Run)   → 生成并执行 runner 脚本，产出 metrics
Step5 (Evaluator)   → 根据 scoring_policy 评分，输出 eval_index.json
```

### 5. 奖励计算 (Reward)

```python
# 基础分数 (0-1)
R_main = overall_score_0_100 / 100

# 决策加成
DEC_BONUS = {
    "accept":      +0.20,
    "weak-accept": +0.10,
    "revise":       0.00,
    "reject":      -0.05,
}

# 子分数 shaping
R_shaping = 0.05 * (direction/100) + 0.05 * (stability/100)

# 最终奖励
reward = R_main + DEC_BONUS[decision] + R_shaping
```

**奖励范围**: 约 -1.0 ~ 1.3

## 文件说明

| 文件 | 作用 |
|------|------|
| `demo_train_step1_grpo.py` | 主训练脚本，包含门禁、环境调用、GRPO 配置 |
| `prepare_rl_states.py` | 从 prompt 快照生成训练数据 (states.jsonl) |
| `test_rl_pipeline.py` | 链路验证脚本，测试门禁和环境评测 |
| `rl_demo.log` | 训练日志文件 |

## 使用流程

### 第一步：创建基线环境

```bash
# 设置输出目录
export OUTPUT_ROOT=/tmp/grpo_step1_rl/base

# 运行完整流水线生成基线产物
python run_all.py \
    --from 1 --to 5 \
    --data-mode multi \
    --n 1 \
    --target-y soil_loss_rate \
    --fresh-run --local-fresh-run \
    --skip-symlink --auto-yes
```

**产出**:
- `step1_evo_prompt.md` — 用作 RL 的 state
- `scoring_policy.json` — 评分规则 (draft=false)
- `knowledge_base.json` — 知识库

### 第二步：准备训练数据

```bash
# 基础用法
python prepare_rl_states.py \
    --sources /tmp/grpo_step1_rl/base/soil_loss_rate

# 高级用法：多目标 y + 去重 + 采样
python prepare_rl_states.py \
    --sources /tmp/grpo_step1_rl/base \
    --target-ys soil_loss_rate,sediment_yield \
    --dedupe \
    --max-samples 100 \
    --duplicate 5
```

**参数说明**:
| 参数 | 说明 |
|------|------|
| `--sources` | 源目录列表 |
| `--target-ys` | 逗号分隔的多个目标变量 |
| `--dedupe` | 基于内容哈希去重 |
| `--max-samples` | 最大样本数 |
| `--duplicate` | 复制倍数 |

### 第三步：验证链路 (可选)

```bash
python test_rl_pipeline.py
```

**测试内容**:
1. 门禁检查 (9 个测试用例)
2. 环境评测 (单条假说)
3. Reward 函数 (批量调用)

### 第四步：运行 GRPO 训练

```bash
CUDA_VISIBLE_DEVICES=0 python demo_train_step1_grpo.py
```

**默认配置**:
```python
GRPOConfig(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    num_generations=2,        # 每个 prompt 生成 2 个候选
    max_new_tokens=1024,      # 假说 JSON 较长
    learning_rate=5e-6,
    max_steps=5,              # Demo 模式
    bf16=True,                # 混合精度
)
```

## 关键特性

### 缓存机制

相同的 (action, target_y) 组合不会重复评测：

```python
# 缓存键 = MD5(action_json + target_y)[:16]
_reward_cache[cache_key] = reward
```

### 日志落盘

所有评测日志写入 `rl_demo.log`：

```
2026-01-12 17:50:08 [INFO] [REWARD] sample 0: -0.050
2026-01-12 17:50:08 [WARNING] [GATE] Invalid action: JSON parse error
2026-01-12 17:50:20 [INFO] [CACHE HIT] a1b2c3d4e5f6g7h8
```

### 动态变量集

从 state 的 prompt 中解析 `available_vars`，而非硬编码：

```python
# 解析 "可用变量：xxx, yyy, zzz" 模式
available_vars = parse_available_vars_from_prompt(prompt)
```

## 扩展建议

### 1. 增加训练数据多样性

```bash
# 收集多个目标变量的 prompt
python prepare_rl_states.py \
    --sources /path/to/outputs_by_y/* \
    --dedupe --max-samples 500
```

### 2. 调整门禁约束

```python
# 在 reward_from_env 中修改
is_valid, err = validate_action(
    completion, available_vars,
    require_spatiotemp=True,   # 强制时空变量
    require_interaction=True,  # 强制交互项
)
```

### 3. 并发评测

每条样本使用独立 `OUTPUT_ROOT`，可并行运行多个环境：

```python
# 已实现：每次评测创建独立临时目录
tmp_dir = Path(tempfile.mkdtemp(prefix="step1_rl_"))
```

### 4. 更换基础模型

```python
# 修改 demo_train_step1_grpo.py
MODEL_NAME = "Qwen/Qwen2-7B-Instruct"  # 更大模型
```

## 常见问题

### Q: 环境评测返回 -1.0

**可能原因**:
1. 假说变量不在 `available_vars` 中
2. Step3 的 runner 脚本执行失败
3. 评测超时 (默认 180 秒)

**排查方法**:
```bash
# 查看日志
tail -f rl_demo.log

# 手动测试单条假说
python test_rl_pipeline.py
```

### Q: 训练速度慢

**原因**: 每条样本触发 Step2-5 流水线，计算开销大

**优化建议**:
1. 减小 `num_generations` (如 1-2)
2. 启用缓存 (`use_cache=True`)
3. 缩短超时 (`timeout=120`)
4. 使用更小的基础模型

### Q: 内存不足

**解决方案**:
```python
# 减小批次
per_device_train_batch_size=1
gradient_accumulation_steps=1

# 使用更小模型
MODEL_NAME = "Qwen/Qwen2-0.5B-Instruct"
```

## 参考资料

- [TRL 文档](https://huggingface.co/docs/trl)
- [GRPO 论文](https://arxiv.org/abs/2402.03300)
- [Qwen2 模型](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct)
● 训练链路完成了。让我更新 todo 并总结修复情况：

● 自动修复完成

  修复内容总结

  1. JSON 修复逻辑增强 (demo_train_step1_grpo.py)
    - 添加 extract_first_json_object() 函数：使用括号匹配提取第一个完整 JSON 对象
    - 增强 extract_and_repair_json()：处理多个 JSON 对象连续输出的情况
    - 修复代码围栏、智能引号、尾部逗号等常见问题
  2. Reward Shaping（奖励塑形）
    - 结构正确但变量错误 → -0.5（较轻惩罚）
    - 有 JSON 结构但解析失败 → -0.8
    - 完全无效 → -1.0
    - 这样模型可以从奖励差异中学习
  3. 简化 Prompt (prepare_rl_states.py)
    - 添加 --simplify 参数
    - 将 prompt 从 2000+ 字符简化到 ~450 字符
    - 关键修复：用真实变量名（如 NDVI_mean, annual_total_precip）替代占位符（变量1, 变量2），避免小模型直接复制占位符

  训练结果

  训练前: reward = -1.0, loss = 0.0, grad_norm = 0.0 (无法学习)
  训练后: reward ∈ [-0.9, -0.7], loss ∈ [0.36, 0.38], grad_norm ≈ 21 (有梯度更新)

  训练链路现在可以正常工作。虽然 Qwen2-0.5B 模型生成的 JSON 质量仍然不高（大部分被 gate check 拒绝），但：
  - 有实际的梯度更新（loss 和 grad_norm 非零）
  - reward 有方差（reward_std > 0），模型可以通过对比学习
  - 建议使用更大的模型（如 Qwen2-1.5B 或 Qwen2-7B）来获得更好的训练效果1
  ● 模型确实在生成 JSON。可以看到：

  - Sample 1: JSON 结构正确，但 expected_sign 只有一个变量
  - Sample 2: JSON 格式有问题（外层多了引号）
  - Sample 3: JSON 结构完全正确，但后面跟了额外文本

  这正是我们需要 JSON 修复逻辑的原因。现在来验证修复逻辑能否处理这些输出：

● Bash(python -c "
      import sys…)
  ⎿  === Sample 1 ===              
     Repaired JSON: [
       {
     … +17 lines (ctrl+o to expand)

● 修复逻辑能成功处理 3 个样本中的 2 个（Sample 1 和 3）。Sample 2 的格式太奇怪（双层引号）导致修复失败，但这种情况会得到 -0.8 的奖励而非 -1.0。

  现在整个链路已验证：
  1. ✅ Qwen2-0.5B 模型确实在运行和生成文本
  2. ✅ JSON 修复逻辑可以处理大部分常见问题
  3. ✅ 验证逻辑正确识别合法/非法假说
  4. ✅ 训练循环产生实际的梯度更新

  结论：RL demo 链路工作正常。0.5B 小模型的指令遵循能力较弱导致许多输出无法通过验证，但有部分可以，且 reward shaping 使模型仍能学习。建议使用更大模型（如 1.5B 或 7B）获得更好效果。