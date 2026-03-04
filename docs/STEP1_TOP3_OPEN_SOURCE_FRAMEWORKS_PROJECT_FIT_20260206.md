# Step1 最新开源三项目详细优缺点（结合本项目）

> 日期：2026-02-06  
> 目标：结合本仓库 Step1→Step2→Step3→Step5 的真实约束，评估 3 个最新且可落地的开源框架：**LangGraph / AutoGen / CrewAI**。

---

## 0. 结论先行（针对你这个项目）

- **首选（当前最匹配）**：**LangGraph**
  - 原因：已经在本仓库跑通且 3-run 均值最优（质量端领先），并且工作流控制能力与当前 Step1 的“生成-校验-修复”模式高度同构。
- **次选（短期可用但中长期需路线判断）**：**AutoGen**
  - 原因：本项目已接入，显著性与方向性强；但稳定性短板明显，且官方已公告未来新增能力重心转向 Microsoft Agent Framework。
- **第三候选（值得评估但尚未接入）**：**CrewAI**
  - 原因：Flow-first 架构与“生产编排”理念很强，适合做大规模流程化自动化；但你当前仓库暂无接入与实测，迁移成本高于 LangGraph。

---

## 1. 评估口径（结合本项目真实场景）

本报告不是泛化比较，而是按你仓库的实际约束评估：

- 下游契约必须不变：仍输出 `outputs/hypotheses.json`（含 epoch 快照）给 Step2/3/5。
- 目标不是“聊天效果”，而是 **统计可检验假说质量**：
  - Accept%、MeanScore、Direction/Significance/Stability、LOYO、一致性波动、Step3耗时。
- 与你当前代码结构强绑定：
  - `step1_orchestrated.py`
  - `step1_backends/langgraph_backend.py`
  - `step1_backends/autogen_backend.py`

---

## 2. 最新状态快照（截至 2026-02-06）

## 2.1 上游项目最新发布信息

- **LangGraph**：GitHub Releases 显示 `langgraph==1.0.7`（2026-01-22）。
- **AutoGen**：GitHub Releases 显示 `python-v0.7.5`（2025-09-30）。
- **CrewAI**：GitHub Releases 显示 `1.9.3`（2026-01-30）。

## 2.2 本地环境实际安装状态（本机）

- `langgraph==1.0.7`（已安装）
- `autogen-agentchat==0.7.5`、`autogen-core==0.7.5`（已安装）
- `crewai`（未安装）

---

## 3. 三项目详细优缺点（结合本项目）

## 3.1 LangGraph（推荐主线）

### 优点（对本项目是“直接收益”）

1) **与当前 Step1 架构天然同构**
- 你现在就是“生成 -> 校验 -> 修复 -> 落盘”的循环，LangGraph 的图+状态+循环控制最贴合。
- 适合把 `validator` 与 `repair` 做成明确节点，降低 prompt 漂移带来的不可控性。

2) **稳定生产能力更强**
- 官方强调 durable execution / persistence / human-in-the-loop，适合你后续把 Step1 做成长流程可恢复任务。
- 对你这种“多轮+多文件产物”的流水线，断点恢复价值很高。

3) **在本项目已有真实优势**
- 基于你本地 3-run 聚合结果（N=60）：
  - Accept%：`45.0±21.2`（三后端最高）
  - MeanScore：`66.65±10.83`（三后端最高）
  - SigPass：`95.0±4.1`
- 说明：在你当前评分口径下，它是“质量最优”的可替换主线。

### 缺点（在本项目里的真实代价）

1) **波动仍较大**
- 你已观测到 run-to-run 方差偏高（Accept、Step3耗时标准差都不小）。
- 本质上不是框架 bug，而是上游生成与 Step2 复杂度漂移叠加。

2) **版本演进有迁移点**
- LangGraph 1.0 公告中提到 `langgraph.prebuilt` 弃用，能力迁往 `langchain.agents`，后续代码组织要跟随新范式。

3) **流程工程复杂度高于 legacy**
- 对小团队来说，图工作流可观测性很好，但也意味着节点治理、状态契约、trace 运维成本上升。

### 对本项目的适配评分

- 质量收益：`5/5`
- 接入成本：`4/5`（分高=容易）
- 长期可维护性：`4.5/5`

---

## 3.2 AutoGen（可用，但不建议继续作为长期主线）

### 优点（在本项目可直接利用）

1) **多代理角色表达自然**
- 你的“生成者/批评者/编辑者”角色分工非常适合 AutoGen Team 模式。
- 对复杂策略（如 Selector/GraphFlow）有现成抽象，快速搭出多代理实验。

2) **本项目已接入且“显著性强”**
- 你本地 3-run 聚合（N=60）里，AutoGen 在统计显著性维度很强：
  - SigPass：`98.3±2.4`（三后端最高）
  - DirPass：`71.7±2.4`（与 LangGraph 接近）

3) **AgentChat/Core 分层清晰**
- 官方文档明确 AgentChat 为高层 API，底层是 autogen-core 事件驱动模型，适合后续深改。

### 缺点（在本项目里已被实测放大）

1) **“显著但不稳”问题明显**
- 你本地 3-run 聚合结果：
  - StabPass：`31.7±4.7`（三后端最低）
  - LOYO：`0.372±0.061`（三后端最低）
  - Accept%：`23.3±6.2`（低于 LangGraph，也低于你历史 Step方案1 的 25%）
- 说明：当前配置下不适合直接做默认主线。

2) **计算成本最高**
- TotalTime：`1228.1±41.6s`（三后端最高）。
- 在你流水线里，复杂 plan 会直接把 Step3 成本抬高，且收益不成正比。

3) **路线风险（中长期）**
- 官方公告（2025-10-02）明确：AutoGen 会继续维护和安全修复，但“不会再加重大新特性”，新增能力重心转向 Microsoft Agent Framework。
- 对你项目意味着：继续深绑定 AutoGen 需评估未来迁移成本。

### 对本项目的适配评分

- 质量收益：`3/5`（亮点集中在显著性）
- 接入成本：`4/5`
- 长期可维护性：`2.5/5`（受官方路线影响）

---

## 3.3 CrewAI（值得做候选分支，不建议立刻替主线）

### 优点（对你项目的潜在价值）

1) **Flow-first 思想与生产化一致**
- 官方“Production Architecture”明确建议从 Flow 开始，强调状态管理、控制流、可观测。
- 这与本项目“多步骤固定流水线”天然契合。

2) **Crews + Flows 双层架构清晰**
- 适合你把 Step1 拆成“流程控制（Flow）+ 多角色协作（Crew）”。
- 对未来把 Step1/Step2 进一步统一编排有潜在收益。

3) **社区和版本迭代很快**
- 最新版本推进到 `1.9.3`（2026-01-30），近期持续更新。

### 缺点（在你项目当前阶段的现实问题）

1) **你仓库暂无接入与实测**
- 当前只实现了 `legacy/langgraph/autogen` 三后端；CrewAI 尚无 backend 适配层。
- 因此暂时无法像 LangGraph/AutoGen 一样给出“同口径真实分数”。

2) **迁移工程量高于 LangGraph**
- Crew 的任务编排风格与当前 `step1_orchestrated.py` 模式存在抽象差异。
- 要实现无缝替换，需要额外做：状态适配、输出契约守护、trace对齐、异常恢复策略。

3) **依赖与环境治理要求更强**
- 官方安装文档要求 `Python >=3.10 and <3.14`，并推荐 `uv` 工具链；你现有环境需要先做依赖治理与冲突验证。

### 对本项目的适配评分（基于架构推断，非实测）

- 质量收益潜力：`4/5`（推断）
- 接入成本：`2.5/5`
- 长期可维护性：`4/5`

> 注：CrewAI 评分含推断成分，需先接入并按你当前评测口径至少跑 3 次重复实验再定案。

---

## 4. 三项目横向对照（本项目视角）

| 维度 | LangGraph | AutoGen | CrewAI |
|---|---|---|---|
| 本仓库是否已接入 | 是 | 是 | 否 |
| 本仓库是否有3-run实测 | 是 | 是 | 否 |
| Step1无缝替换难度 | 低-中 | 低-中 | 中-高 |
| 质量上限（本项目） | 高（已验证） | 中（显著性强） | 中-高（待验证） |
| 稳定性风险 | 中 | 高 | 未知（待验证） |
| 计算成本风险 | 中 | 高 | 中（待验证） |
| 中长期路线确定性 | 高 | 中-低（官方重心转移） | 中-高 |
| 适合作为当前默认 | 是 | 否 | 否（先做候选） |

---

## 5. 推荐落地策略（结合你当前代码与结果）

1) **主线继续用 LangGraph**
- 先做“控复杂度+控波动”：`max_predictors`、`max_interactions`、`free_explore_ratio` 下调。

2) **AutoGen 保留为探索分支**
- 不作为默认后端；用于“高探索度候选池”，再交给 LangGraph/legacy 复核收敛。

3) **新增 CrewAI PoC 分支（不进主线）**
- 新建 `step1_backends/crewai_backend.py`，先打通输出契约，再做 3-run 对照后决定是否纳入正式后端。

---

## 6. 你可以直接复用的文档与数据

- 四方案横评：`docs/STEP1_FOUR_WAY_EVALUATION_WITH_STEP_PLAN1_20260206.md`
- 四方案独立报告：`docs/STEP1_FOUR_WAY_COMPARISON_REPORT_20260206.md`
- 参数波动机理：`docs/STEP1_FOUR_FRAMEWORK_PARAMETER_FLUCTUATION_ANALYSIS_20260206.md`
- 三后端重复实验汇总：`eval_outputs/20260205_step1_backend_eval/repeats/backend_repeat_summary_20260206.json`

---

## 7. 参考来源（最新信息）

- LangGraph Releases（latest tag 与版本）：
  - https://github.com/langchain-ai/langgraph/releases
- LangGraph 1.0 GA 公告（durable/persistence/HITL + prebuilt 弃用说明）：
  - https://changelog.langchain.com/announcements/langgraph-1-0-is-now-generally-available
- LangGraph 文档（overview/install）：
  - https://docs.langchain.com/oss/python/langgraph/overview
  - https://docs.langchain.com/oss/python/langgraph/install

- AutoGen Releases（latest python-v0.7.5）：
  - https://github.com/microsoft/autogen/releases
- AutoGen AgentChat 文档（AgentChat/Core 分层、GraphFlow 等）：
  - https://microsoft.github.io/autogen/dev/user-guide/agentchat-user-guide/index.html
  - https://microsoft.github.io/autogen/dev/user-guide/agentchat-user-guide/graph-flow.html
- AutoGen 官方路线更新（与 Semantic Kernel 合并为 Microsoft Agent Framework；AutoGen 继续维护但重大特性迁移）：
  - https://github.com/microsoft/autogen/discussions/7066

- CrewAI Releases（latest 1.9.3）：
  - https://github.com/crewAIInc/crewAI/releases
- CrewAI 安装文档（Python 版本要求）：
  - https://docs.crewai.com/en/installation
- CrewAI 架构与生产建议（Flow-first/Production Architecture）：
  - https://docs.crewai.com/introduction
  - https://docs.crewai.com/en/concepts/production-architecture
  - https://docs.crewai.com/en/concepts/flows
