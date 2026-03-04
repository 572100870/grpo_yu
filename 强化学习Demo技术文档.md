# Step1 强化学习 (GRPO) Demo 技术文档

**文档版本**: v1.0
**编写日期**: 2026-01-13
**项目路径**: `/root/autodl-tmp/slh/grpo_yu/`

---

## 目录

1. [项目概述](#1-项目概述)
2. [核心思想与创新点](#2-核心思想与创新点)
3. [系统架构](#3-系统架构)
4. [核心组件详解](#4-核心组件详解)
5. [代码实现细节](#5-代码实现细节)
6. [运行流程](#6-运行流程)
7. [当前运行状态分析](#7-当前运行状态分析)
8. [文件清单](#8-文件清单)
9. [待解决问题与优化方向](#9-待解决问题与优化方向)

---

## 1. 项目概述

### 1.1 背景

本项目是一个创新性的尝试，将**科学假说生成**任务建模为**强化学习问题**。传统方法中，科学假说的生成依赖于研究人员的领域知识和经验。本项目探索使用强化学习来训练语言模型，使其能够生成更高质量、更容易通过统计检验的科学假说。

### 1.2 核心目标

将 Step1（假说生成模块）作为强化学习的**策略模型 πθ**，通过在固定的下游评测环境（Step2/3/5）中进行 **GRPO (Group Relative Policy Optimization)** 训练，让模型学会：

1. 生成格式正确的假说 JSON
2. 选择合适的自变量组合
3. 预测正确的变量方向关系
4. 提出能够通过统计检验的科学假说

### 1.3 应用场景

- **地表过程与水土保持领域**：研究土壤流失率（soil_loss_rate）与各环境因子的关系
- **目标变量 (y)**：`soil_loss_rate`（土壤流失率）
- **可用自变量 (x)**：坡度、海拔、土壤有机碳、NDVI、降雨量、土地利用类型等

---

## 2. 核心思想与创新点

### 2.1 将假说生成建模为 RL 问题

| RL 概念 | 本项目对应 |
|---------|-----------|
| **State (状态)** | Step1 的 prompt，包含可用变量列表、目标变量、知识库摘要等 |
| **Policy (策略)** | LLM 模型（Qwen2-0.5B-Instruct） |
| **Action (动作)** | 生成的假说 JSON 数组 |
| **Environment (环境)** | Step2→Step5 流水线（回归计划→脚本执行→统计评分） |
| **Reward (奖励)** | 基于统计检验结果的综合评分 |

### 2.2 创新点

1. **端到端的科学假说生成与验证**
   - 不仅生成假说文本，还通过实际统计检验验证假说质量
   - 形成完整的"假设-验证"闭环

2. **多维度的 Reward 设计**
   - 方向性（Direction）：变量系数方向是否符合预期
   - 显著性（Significance）：p 值是否达到显著水平
   - 稳定性（Stability）：LOYO 交叉验证的一致性

3. **门禁检查机制**
   - 在进入耗时的环境评测前，先进行格式验证
   - 快速过滤无效的 Action，节省计算资源

4. **缓存与并发优化**
   - 相同假说不重复评测
   - 每个 rollout 使用独立目录，支持并行训练

---

## 3. 系统架构

### 3.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           GRPO 训练循环                                  │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    │
│   │     State       │    │     Policy      │    │     Action      │    │
│   │   (Prompt +     │───▶│   (LLM πθ)      │───▶│  (Hypothesis    │    │
│   │  变量列表)      │    │ Qwen2-0.5B      │    │    JSON)        │    │
│   └─────────────────┘    └─────────────────┘    └────────┬────────┘    │
│                                                          │              │
│                                                          ▼              │
│   ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    │
│   │     Reward      │    │   Environment   │    │   Gate Check    │    │
│   │  (综合评分)     │◀───│   (Step2-5)     │◀───│  (格式验证)     │    │
│   │  0-1.3 分       │    │  回归+统计检验  │    │  JSON/变量/约束 │    │
│   └─────────────────┘    └─────────────────┘    └─────────────────┘    │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### 3.2 环境评测流水线

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│    Step2     │     │    Step3     │     │    Step5     │     │   Reward     │
│   Planner    │────▶│ Coder + Run  │────▶│  Evaluator   │────▶│  计算        │
│  生成回归计划 │     │ 执行回归脚本 │     │  统计评分    │     │             │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
       │                    │                    │                    │
       ▼                    ▼                    ▼                    ▼
  plans.json          metrics.json        eval_index.json         reward
```

---

## 4. 核心组件详解

### 4.1 State（状态）

**来源文件**: `step1_evo_prompt.md`

State 是输入给策略模型的 prompt，包含以下关键信息：

```json
{
  "prompt": "你是一名地表过程与水土保持领域的科研助理...",
  "target_y": "soil_loss_rate",
  "available_vars": ["slope", "NDVI_mean", "annual_total_precip", ...],
  "source_file": "/path/to/step1_evo_prompt.md"
}
```

**可用变量集合（默认）**：
- 地形因子：`slope`, `elevation`
- 土壤因子：`soil_organic_carbon`, `pH`
- 植被因子：`NDVI_mean`, `cropland_ratio`
- 气候因子：`rainfall_intensity`, `annual_total_precip`, `extreme_rain_days_p95`, `drought_index`
- 时空变量：`year`, `latitude`, `longitude`
- 土地利用：`landuse`

### 4.2 Action（动作）

**格式要求**: 长度为 1 的假说 JSON 数组

```json
[{
  "id": "H1",
  "statement": "坡度增加导致土壤流失增加",
  "variables": {
    "y": "soil_loss_rate",
    "x": ["slope", "annual_total_precip", "year"]
  },
  "expected_sign": {
    "slope": "+",
    "annual_total_precip": "+"
  },
  "scope": {
    "space": "黄土高原",
    "time": "2000-2025"
  }
}]
```

**必需字段**：
- `variables.y`: 目标变量（必须与 state 中的 target_y 一致）
- `variables.x`: 自变量列表（必须从 available_vars 中选择）
- `expected_sign`: 预期系数方向（只能是 `+` 或 `-`）

### 4.3 门禁检查（Gate Check）

在进入环境评测前，对 Action 进行合法性验证：

| 检查项 | 说明 | 失败惩罚 |
|--------|------|----------|
| JSON 解析 | 必须是合法 JSON | reward = -1.0 |
| 数组长度 | 必须恰好 1 条假说 | reward = -1.0 |
| 必需字段 | variables.y, variables.x, expected_sign | reward = -0.6 |
| 变量存在性 | x 中的变量必须在 available_vars 中 | reward = -0.5 |
| 符号合法性 | expected_sign 只能是 `+` 或 `-` | reward = -0.6 |
| 复杂度约束 | x ≤ 8 个，交互项 ≤ 5 个 | reward = -0.6 |

**JSON 修复机制**：

系统内置了智能 JSON 修复逻辑，处理以下常见问题：
1. 代码围栏（```json ... ```）
2. 智能引号（" " → " "）
3. 中文标点（，→ ,）
4. 尾部逗号（,] → ]）
5. 缺少外层方括号
6. 多个 JSON 对象连续输出

### 4.4 环境评测（Environment）

对通过门禁的 Action，运行 Step2 → Step5 流水线：

```bash
OUTPUT_ROOT=/tmp/step1_rl_xxx \
TARGET_Y=soil_loss_rate \
DATA_MODE=multi \
python run_all.py --from 2 --to 5 --skip-symlink --local-fresh-run --auto-yes
```

**各 Step 功能**：

| Step | 脚本 | 功能 | 输出 |
|------|------|------|------|
| Step2 | `step2_make_plans.py` | Planner：生成回归计划 | `plans.json` |
| Step3 | `step3_make_scripts.py` | Coder：生成并执行回归脚本 | `metrics_*.json` |
| Step5 | `step5_policy_and_eval.py` | Evaluator：统计评分 | `eval_index.json` |

### 4.5 Reward 计算

#### 4.5.1 三维评分体系

| 维度 | 权重 | 评分方法 | 通过阈值 |
|------|------|----------|----------|
| **方向性** (Direction) | 34% | 关键变量系数方向正确率 × 100 | ≥ 50% |
| **显著性** (Significance) | 33% | p < 0.05 的变量比例 × 100 | ≥ 1个变量显著 |
| **稳定性** (Stability) | 33% | LOYO 交叉验证一致率 × 100 | ≥ 70% |

#### 4.5.2 Reward 公式

```python
# 基础分数 (0-1)
R_main = overall_score_0_100 / 100

# 决策加成
DEC_BONUS = {
    "accept":      +0.20,   # 完全通过
    "weak-accept": +0.10,   # 弱通过
    "revise":       0.00,   # 需修订
    "reject":      -0.05,   # 拒绝
}

# 子分数 shaping（鼓励方向性和稳定性）
R_shaping = 0.05 * (direction/100) + 0.05 * (stability/100)

# 最终奖励
reward = R_main + DEC_BONUS[decision] + R_shaping
```

**奖励范围**: 约 -1.0 ~ +1.3

#### 4.5.3 决策规则

| 决策 | 条件 |
|------|------|
| **Accept** | overall ≥ 80 且所有维度都通过 |
| **Weak-Accept** | overall ≥ 65 |
| **Revise** | overall ≥ 50 |
| **Reject** | overall < 50 |

---

## 5. 代码实现细节

### 5.1 主要文件结构

```
grpo_yu/
├── demo_train_step1_grpo.py   # 主训练脚本（GRPO Trainer）
├── prepare_rl_states.py       # 状态数据准备
├── test_rl_pipeline.py        # 链路验证测试
├── run_all.py                 # 流水线总控
├── step2_make_plans.py        # Planner
├── step3_make_scripts.py      # Coder + Runner
├── step5_policy_and_eval.py   # Evaluator
├── alias_utils.py             # 变量别名归一化
├── rl_demo.log                # 训练日志
└── RL_DEMO_GUIDE.md           # 使用指南
```

### 5.2 核心函数说明

#### `demo_train_step1_grpo.py`

| 函数 | 功能 |
|------|------|
| `extract_and_repair_json()` | 从模型输出中提取并修复 JSON |
| `validate_hypothesis()` | 验证单条假说的合法性 |
| `validate_action()` | 验证完整 Action（JSON 数组） |
| `run_environment()` | 运行 Step2-5 环境评测 |
| `reward_from_env()` | GRPO reward 函数入口 |

#### 变量别名系统

```python
ALIASES = {
    "NDVI": "NDVI_mean",
    "land_use": "landuse",
    "total_rainfall": "annual_total_precip",
    "extreme_rain_days": "extreme_rain_days_p95",
    "precip": "annual_total_precip",
    "precipitation": "annual_total_precip",
    "temp": "temperature",
}
```

### 5.3 GRPO 配置

```python
GRPOConfig(
    output_dir="./grpo_step1_demo_output",

    # 批次设置
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,

    # GRPO 特有参数
    num_generations=2,           # 每个 prompt 生成 2 个候选
    generation_batch_size=2,

    # 生成参数
    temperature=0.7,             # 探索性生成
    max_new_tokens=1024,         # 假说 JSON 可能较长

    # 训练参数
    learning_rate=5e-6,
    max_steps=5,                 # Demo 模式

    # 精度
    bf16=True,                   # 混合精度训练
)
```

### 5.4 缓存机制

```python
# 缓存键 = MD5(action_json + target_y)[:16]
def _compute_action_hash(action_json: str, target_y: str) -> str:
    content = f"{action_json}|{target_y}"
    return hashlib.md5(content.encode()).hexdigest()[:16]

# 相同假说不重复评测
if cache_key in _reward_cache:
    return _reward_cache[cache_key]
```

---

## 6. 运行流程

### 6.1 完整运行流程

```
第一步：创建基线环境
    ↓
export OUTPUT_ROOT=/tmp/grpo_step1_rl/base
python run_all.py --from 1 --to 5 --data-mode multi --n 1 \
    --target-y soil_loss_rate --fresh-run --local-fresh-run \
    --skip-symlink --auto-yes
    ↓
第二步：准备训练数据
    ↓
python prepare_rl_states.py --sources /tmp/grpo_step1_rl/base
    ↓
第三步：验证链路（可选）
    ↓
python test_rl_pipeline.py
    ↓
第四步：运行 GRPO 训练
    ↓
CUDA_VISIBLE_DEVICES=0 python demo_train_step1_grpo.py
```

### 6.2 训练过程

```
每个训练 Step:
1. 从 states.jsonl 加载一个 prompt
2. Policy 模型生成 num_generations=2 个候选 Action
3. 对每个 Action:
   a. 尝试 JSON 修复
   b. 门禁检查
   c. 若通过，运行环境评测（Step2-5）
   d. 计算 reward
4. GRPO 根据 reward 差异更新策略参数
5. 重复直到 max_steps
```

---

## 7. 当前运行状态分析

### 7.1 日志分析（rl_demo.log）

根据 2026-01-12 的运行日志：

#### 成功案例
```
2026-01-12 17:49:15 [INFO] [REWARD] sample 2: 0.618
2026-01-12 17:50:20 [INFO] [REWARD] sample 2: 0.618
```
- 有假说成功通过环境评测
- 获得 0.618 的正向奖励

#### 主要问题

| 问题类型 | 发生次数 | 示例 |
|----------|----------|------|
| JSON 解析失败 | 多次 | `Expecting value: line 1 column 1` |
| 变量不存在 | 若干 | `variable '变量1' not in available_vars` |
| 缺少必需字段 | 若干 | `missing variables.y` |
| 依赖缺失 | 2次 | `ModuleNotFoundError: No module named 'openai'` |
| Planner 解析失败 | 1次 | Step2 输出解析错误 |

### 7.2 问题根因分析

1. **小模型能力不足**
   - Qwen2-0.5B 参数量较小，生成的 JSON 格式不稳定
   - 容易生成占位符变量（如"变量1"）而非实际变量名

2. **环境依赖问题**
   - `openai` 模块未安装，导致 Step2 无法调用 LLM API

3. **JSON 修复不完善**
   - 部分边缘情况的 JSON 格式无法修复

### 7.3 当前状态

- `grpo_step1_demo_output/` 目录为空
- 训练尚未成功完成完整流程
- 需要解决依赖和模型能力问题

---

## 8. 文件清单

### 8.1 核心代码文件

| 文件名 | 大小 | 功能 |
|--------|------|------|
| `demo_train_step1_grpo.py` | 23KB | GRPO 主训练脚本 |
| `prepare_rl_states.py` | 10KB | 状态数据准备工具 |
| `test_rl_pipeline.py` | 8KB | 链路验证测试脚本 |
| `run_all.py` | 26KB | 流水线总控脚本 |
| `step5_policy_and_eval.py` | 21KB | 确定性评分模块 |

### 8.2 文档文件

| 文件名 | 功能 |
|--------|------|
| `RL_DEMO_GUIDE.md` | 详细使用指南 |
| `STEP1_RL_DEMO.md` | 操作手册 |
| `评分机制说明.md` | 评分体系详细说明 |

### 8.3 日志和输出

| 文件/目录 | 说明 |
|-----------|------|
| `rl_demo.log` | 训练日志（8KB） |
| `grpo_step1_demo_output/` | 模型输出目录（当前为空） |
| `/tmp/grpo_step1_rl/` | 临时运行目录 |

---

## 9. 待解决问题与优化方向

### 9.1 当前问题

| 问题 | 优先级 | 解决方案 |
|------|--------|----------|
| openai 依赖缺失 | 高 | `pip install openai` |
| JSON 格式不稳定 | 高 | 使用更大模型或改进 prompt |
| 模型生成占位符 | 中 | 简化 prompt，使用具体变量示例 |
| 训练速度慢 | 低 | 减小 num_generations，启用缓存 |

### 9.2 优化方向

1. **模型升级**
   ```python
   # 使用更大的模型
   MODEL_NAME = "Qwen/Qwen2-7B-Instruct"
   ```

2. **Prompt 优化**
   - 使用简化版 prompt（`--simplify` 参数）
   - 提供更多正确格式的示例

3. **训练数据扩充**
   ```bash
   python prepare_rl_states.py \
       --sources /path/to/outputs_by_y/* \
       --dedupe --max-samples 500 --duplicate 5
   ```

4. **并发评测**
   - 使用独立 OUTPUT_ROOT
   - 多 GPU 并行训练

5. **门禁约束调整**
   ```python
   # 放宽时空变量要求
   require_spatiotemp=False
   # 放宽交互项要求
   require_interaction=False
   ```

### 9.3 下一步计划

1. 安装缺失依赖：`pip install openai`
2. 使用简化 prompt 重新生成 states.jsonl
3. 考虑使用更大的基础模型
4. 增加 JSON 格式验证的测试用例
5. 完成端到端的训练验证

---

## 附录

### A. 变量别名对照表

| 别名 | 标准名 |
|------|--------|
| NDVI | NDVI_mean |
| land_use | landuse |
| total_rainfall | annual_total_precip |
| extreme_rain_days | extreme_rain_days_p95 |
| precip / precipitation | annual_total_precip |
| temp | temperature |

### B. 评分阈值配置

```json
{
  "weights": {
    "direction": 0.34,
    "significance": 0.33,
    "stability": 0.33
  },
  "direction": { "min_pass_ratio": 0.5 },
  "significance": { "p_lt": 0.05 },
  "stability": { "loyo_min": 0.7 },
  "decision_rule": {
    "accept": { "overall_ge": 80, "require_all_pass": true },
    "weak_accept": { "overall_ge": 65 },
    "revise": { "overall_ge": 50 }
  }
}
```

### C. 参考资料

- [TRL 文档](https://huggingface.co/docs/trl)
- [GRPO 论文](https://arxiv.org/abs/2402.03300)
- [Qwen2 模型](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct)

---

**文档结束**
