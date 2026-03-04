# Step1 替换方案：LangGraph / AutoGen 无缝接入指南（保持 Step2-9 不变）

本文档目标：把本仓库的 **Step1（`step1_make_hypotheses.py`）** 从“单次 prompt 生成 JSON”升级为“可编排的生成-批判-修复-去重-排序流水线”，并且做到 **对 Step2/3/5/7/8/9 无侵入**（输出契约不变）。

你只需要选两条路线中的一条：

- 方案 A：`langchain-ai/langgraph`（推荐，工程侵入小，适合你现有 Step1 prompt 直接升级成 Reflection Loop + Validator）
- 方案 B：`microsoft/autogen`（多代理表达更自然，适合把 Step1 写成“研究团队协作”）

实测对比结果（2026-02-05）：`docs/STEP1_BACKEND_PERFORMANCE_EVAL_20260205.md`
四方案横评（含你之前 Step方案1）：`docs/STEP1_FOUR_WAY_EVALUATION_WITH_STEP_PLAN1_20260206.md`
参数波动机理详解（四框架）：`docs/STEP1_FOUR_FRAMEWORK_PARAMETER_FLUCTUATION_ANALYSIS_20260206.md`

---

## 0. 你现在的 Step1 契约（必须保持不变）

### 0.1 Step1 输入（来自环境变量/CLI）

Step1 在本仓库的“外部输入面”主要来自：

- 环境变量（`run_all.py` 会注入）：
  - `OUTPUT_ROOT`：输出根目录（默认 `./outputs`）
  - `DATA_MODE`：`wide` 或 `multi`
  - `WIDE_CSV`：宽表路径（仅 `wide`）
  - `TARGET_Y`：目标列（也可由 Step1 自动选择并写回 `outputs/current_target_y.txt`）
  - `AUTO_COMPLEMENT`：宽表缺列时是否自动补列
  - `API_KEY`、`BASE_URL`：OpenAI-compatible 端点（当前默认 Qwen 百炼兼容端点）
  - `EPOCH`：用于把每轮快照落到 `outputs/<target_y>/epoch_*`
- CLI（`run_all.py` 透传给 Step1）：
  - `--n/--target-y/--append/--auto-complement`
  - `--theme/--model/--temperature`
  - `--max-x/--max-inter/--max-conf`
  - `--forbid-main`（代理变量护栏）

### 0.2 Step1 输出（下游强依赖）

无论你用什么框架替换 Step1，**必须**仍然产出（路径与文件名不变）：

- `outputs/<target_y>/hypotheses.json`（并同步一份到 `outputs/hypotheses.json`）
- `outputs/<target_y>/hypotheses_raw.txt`
- `outputs/<target_y>/data_requirements.json`
- `outputs/current_target_y.txt`（如果 Step1 自动改写了目标变量）
- 快照目录：`outputs/<target_y>/epoch_*/hypotheses.json`、`hypotheses_all.json`、`hypotheses_raw.txt` 等

原因：Step2 直接读 `outputs/hypotheses.json` 并把它塞到 Planner prompt 里；Step8/Step9 依赖既有归档结构。

---

## 1. 两个最适合替换 Step1 的开源项目（结论）

### 1.1 LangGraph（推荐）

项目：

```text
LangGraph: https://github.com/langchain-ai/langgraph
Reflection 示例： https://github.com/langchain-ai/langgraph-reflection
```

它最适合你当前 Step1 的原因（对应你仓库里的真实痛点）：

- 你需要 **循环**：生成 -> 批判 -> 修复 -> 再验证（最多 K 次），LangGraph 天生支持循环/分支图。
- 你需要 **状态**：把 `available_vars / target_y / KB bullets / seeds / candidates / 校验错误` 作为 state 在节点间传递。
- 你需要 **观测与可审计**：每个节点的输入输出都能落日志（比“prompt 里靠自然语言解释”可控）。
- 侵入小：你几乎可以把现在 Step1 里现有的 `PROMPT_TEMPLATE + sanitize_items + post_enforce_with_knowledge` 原封不动搬过去，只是在外面加工作流壳。

### 1.2 Microsoft AutoGen（推荐）

项目：

```text
AutoGen: https://github.com/microsoft/autogen
```

它最适合你当前 Step1 的原因：

- 你现在 Step1 的目标其实是“一个研究团队式”的协作：生成者（发散）+ 挑刺者（合规/冲突）+ 编辑者（修复）+ 评审（排序）。
- AutoGen 的核心优势就是把这些“角色”工程化成可重复的对话协议，并且可以把“终止条件 = JSON 通过 validator”写死在 supervisor 里。
- 同样可以保持 Step1 输出契约不变：AutoGen 负责把候选假说打磨出来，你仍然用本仓库的 sanitization/KB enforcement 来最后落盘。

---

## 2. 推荐的“无缝接入”落地形态（统一适配层）

建议你新增一个 **Step1 入口包装器**，而不是直接重写 `step1_make_hypotheses.py`：

```text
step1_orchestrated.py               # 新入口：负责数据探测/KB/输出落盘/选择后端
step1_backends/langgraph_backend.py # 方案A：LangGraph 工作流
step1_backends/autogen_backend.py   # 方案B：AutoGen 多代理
```

然后只做一个很小的改动：让 `run_all.py` 支持选择 Step1 后端（默认保持 legacy 不变）。

这样做的好处：

- 你可以 A/B 对比：同一批 `available_vars + target_y + KB`，比较 legacy vs 新后端的输出质量。
- 出问题时可一键回退：`--step1-backend legacy`。

---

## 3. 方案 A：LangGraph 接入步骤（详细）

### 3.1 安装依赖

在你现有环境里新增：

```bash
pip install -U langgraph
```

或直接安装本仓库已整理好的可选依赖清单（一次装齐 LangGraph + AutoGen）：

```bash
pip install -r requirements_step1_backends.txt
```

说明：

- LangGraph 只负责“编排”，LLM 调用你可以继续复用你现在的 `openai` SDK（DashScope/Qwen 的 OpenAI-compatible endpoint 不需要改）。
- 如果你想直接复用官方的 Reflection 预制图（main agent + critique agent 循环），也可以额外安装：

```bash
pip install -U langgraph-reflection
```

### 3.2 工作流设计（Diverge -> Critique -> Repair -> Rank -> Emit）

建议最小闭环（B1）先跑通：

1) `generate`：一次性生成 `n * oversample` 条候选（例如 3x），prompt 仍然用你现在的 `PROMPT_TEMPLATE`
2) `validate_py`：用 Python 做硬校验（字段、可用变量白名单、复杂度上限、至少 1 时空变量、交互项格式）
3) `critique_llm`：让 LLM 按你的硬约束逐条挑刺（输出结构化 issues）
4) `repair_llm`：针对 issues 修复（只允许改动 schema 内字段，禁止引入表外变量）
5) 回到 `validate_py`，最多循环 K=2~3 次
6) `dedupe_rank`：去重 + 排序，最终选 TopN = n
7) `emit`：调用你现有的 `sanitize_items + post_enforce_with_knowledge + merge_or_overwrite + sync_global_artifacts`

### 3.3 你需要写死的“硬约束”（建议直接复用现有 Step1 逻辑）

为了保证不破坏 Step2-9，**建议不要重新发明约束**，直接复用你 Step1 里已经在跑的规则：

- 变量白名单：`available_vars`
- 代理护栏：`--forbid-main`（禁止变量作为 x 主效应，出现就移入 confounders，且删除相关交互/expected_sign）
- 复杂度上限：`--max-x/--max-inter/--max-conf`
- 输出 schema：`id/statement/variables/expected_sign/scope/confounders/notes`
- KB 强制方向：`post_enforce_with_knowledge(cleaned, kb_signs)`
- 输出分桶与同步：`set_paths_for_target(target_y)` + `sync_global_artifacts(target_y)`

这能保证“无缝”：你只是在“生成策略”上换框架，而不是改下游依赖的字段与路径。

### 3.4 建议的文件落地与最小改动点

1) 新增后端文件：`step1_backends/langgraph_backend.py`
2) 新增入口脚本：`step1_orchestrated.py`（解析 CLI，与 legacy 对齐）
3) （可选但推荐）`run_all.py` 增加参数：

```text
--step1-backend {legacy,langgraph,autogen}
```

默认 `legacy`，因此不会影响现有任何运行方式。

### 3.5 运行方式（示例）

```bash
# 1) 保持现有：legacy
python run_all.py --from 1 --to 3 --n 3

# 2) LangGraph 后端（宽表模式示例）
python run_all.py --from 1 --to 3 --step1-backend langgraph --data-mode wide --wide-csv /path/to/wide.csv --target-y soil_loss_rate --n 3
```

### 3.6 验收清单（LangGraph）

- `outputs/hypotheses.json` 存在且为 JSON 数组
- 每个元素包含：`id/statement/variables/expected_sign/scope/confounders/notes`
- `variables.x` 全部属于 `available_vars`，且长度不超过 `--max-x`
- `expected_sign` 只包含 `+/-`，交互项键格式 `a:b`
- `outputs/<target_y>/epoch_*/hypotheses_all.json` 正常写出
- 下游 Step2 能跑通（最重要的“无缝”验收）

---

## 4. 方案 B：AutoGen 接入步骤（详细）

### 4.1 安装依赖

AutoGen 从 2025 起拆成多个包（AgentChat + 扩展），推荐按官方方式安装：

```bash
pip install -U "autogen-agentchat" "autogen-ext[openai]"
```

或直接安装本仓库已整理好的可选依赖清单：

```bash
pip install -r requirements_step1_backends.txt
```

说明：

- 你可以继续用 OpenAI-compatible endpoint（DashScope/Qwen），关键是把 `base_url/api_key` 传进 AutoGen 的 OpenAI client 配置。

### 4.2 多代理角色划分（建议）

建议最少 4 个角色：

- `Generator`：负责发散生成（一次出 `n * oversample` 条）
- `Critic`：只负责挑刺（硬约束 + KB 冲突 + 去重提示）
- `Editor`：按 Critic 的结构化问题单逐条修复
- `Supervisor`：控制轮数、预算、终止条件（例如“validator 通过且数量= n”）

关键点：把终止条件工程化，而不是“靠 prompt 祈祷”：

- 终止条件 1：Python validator 通过（schema + 白名单变量 + 复杂度 + 至少 1 时空变量 + 至少 1 交互）
- 终止条件 2：去重后数量 >= n
- 终止条件 3：达到最大轮数 K（兜底直接降级为 legacy 或启发式修补）

### 4.3 “无缝落盘”方式

AutoGen 只负责把“候选假说 JSON”产出来；最后落盘仍建议复用你现成函数链路：

1) `sanitize_items(...)`
2) `post_enforce_with_knowledge(...)`
3) `merge_or_overwrite(...)`
4) 快照保存（`epoch_*`）
5) `sync_global_artifacts(target_y)`

这样可以保证：

- `append` 的续号策略不变（仍然是 `H{n}`）
- KB 的方向强制不变
- 下游看到的 `hypotheses.json` 一致

### 4.4 运行方式（示例）

```bash
python run_all.py --from 1 --to 3 --step1-backend autogen --n 3 --target-y soil_loss_rate
```

### 4.5 验收清单（AutoGen）

与 LangGraph 相同，额外关注：

- 对话轮数/成本是否受控（K 次以内收敛）
- 失败时是否能降级（最少能写出符合 schema 的 hypotheses.json）

---

## 5. 常见坑与规避

### 5.1 你以为“替换 Step1”=“随便改输出”

不行。只要 Step2 还能稳定读 `outputs/hypotheses.json`，并且 LLM Planner 能理解，你的替换才算成功。

### 5.2 变量白名单与别名归一

你仓库里已经有 `canon()` 以及 `ALIASES`。无论 LangGraph 还是 AutoGen，都建议：

- 生成阶段允许模型自由写（但 prompt 强约束）
- 落盘前统一走 `canon + available_vars` 过滤

### 5.3 宽表模式 auto-complement 的“接力”

如果 Step1 触发 `compute_complementary_index.py` 生成 `.enhanced.csv`：

- 必须把 `WIDE_CSV` 写回环境变量/或输出目录，确保 `run_all.py` 的 `maybe_switch_to_enhanced_in_env()` 能接力到 Step2/3。

### 5.4 别把“排序”全交给 LLM

建议 LLM 只做“理由解释/相对偏好”，最终排序至少混入可计算指标：

- 复杂度惩罚（变量数/交互数）
- 多样性奖励（变量集合 Jaccard）
- KB 冲突惩罚（与 `kb_signs` 冲突次数）

---

## 6. 推荐落地顺序（最省时间）

1) 先做 LangGraph 的 B1：Reflection Loop（生成->批判->修复，K<=2）
2) 加 Python Validator（硬约束全自动化）
3) 再加去重 + 排序（B2）
4) 如果你确实需要“多角色协作的可解释日志”，再上 AutoGen（B3 风格）

---

## 7. 附：Step1 输出 JSON schema（供 validator 用）

```json
[
  {
    "id": "H1",
    "statement": "中文一句话假说",
    "variables": { "y": "soil_loss_rate", "x": ["slope", "annual_total_precip", "year"] },
    "expected_sign": { "slope": "+", "annual_total_precip": "+", "slope:annual_total_precip": "+" },
    "scope": { "space": "黄土高原", "time": "2000-2025" },
    "confounders": ["NDVI_mean"],
    "notes": "可选"
  }
]
```
