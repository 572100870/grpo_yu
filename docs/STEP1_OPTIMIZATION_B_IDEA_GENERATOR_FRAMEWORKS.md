# Step1 优化方向 B：引入开源 Idea Generator / Hypothesis Generator 框架（不做强化学习）

> 方向 B 的目标不是“换一个更强模型”，而是把 Step1 从“单次 prompt 生成 JSON”升级为“可编排的生成-批判-修复-选择流水线”，用开源框架把 **发散→收敛**、**自检→修复**、**多代理协作**、**长期记忆** 等能力工程化落地。

如果你希望“**直接替换 Step1 且不破坏 Step2/3/5/7/8/9**”，并需要一份可按步骤落地的接入文档：

- `docs/STEP1_REPLACEMENT_OPEN_SOURCE_INTEGRATION.md`（两条推荐路线：LangGraph / AutoGen）
- `docs/STEP1_BACKEND_PERFORMANCE_EVAL_20260205.md`（实测性能评估：今天 vs 2025-10 历史结果，legacy vs LangGraph vs AutoGen）
- `docs/STEP1_FOUR_WAY_EVALUATION_WITH_STEP_PLAN1_20260206.md`（四方案横评：Step方案1 + legacy + LangGraph + AutoGen）
- `docs/STEP1_FOUR_FRAMEWORK_PARAMETER_FLUCTUATION_ANALYSIS_20260206.md`（四框架参数波动机理：为什么会波动、为什么好/差、如何调参）
- `docs/STEP1_TOP3_OPEN_SOURCE_FRAMEWORKS_PROJECT_FIT_20260206.md`（最新三大开源框架：结合本项目的详细优缺点与选型建议）

---

## 1. 方向 B 解决的是什么问题？（与方向 A 的边界）

方向 A（更好的 API/模型 + 结构化输出）主要解决：
- 输出可解析、结构稳定、错误率下降；
- 同一 prompt 下的“质量上限”提升。

方向 B 主要解决：
- **内容质量的上限**：更像“研究团队协作”而不是“一个模型独写”；
- **多样性与去重**：系统性地避免同质化；
- **约束合规的可控性**：把约束写进 workflow（validator/critic/repair），不只靠 prompt；
- **可解释与可审计**：每次改写/淘汰都有日志、理由；
- **跨轮次记忆**：把历史 accept/reject/冲突信息变成长期记忆（而不是仅靠 prompt 摘要）。

方向 B 的方法论核心：把 Step1 变成一个“**Diverge → Critique → Repair → Rank → Emit**”的工作流（仍不做 RL）。

---

## 2. 框架选型总览（按“你要解决的问题”分类）

下面这些都是“可直接借鉴或接入”的开源框架/项目（附官方链接），你可以按投入产出比逐步上车。

### 2.1 通用编排/多代理框架（最容易直接用于 Step1）

#### 2.1.1 LangGraph（推荐作为方向 B 的主底座）

LangGraph 是一个以“图（Graph）+ 状态（State）”为核心的编排框架，强调：
- 支持循环/分支（非常适合反思-修复循环）  
- 支持持久化与 long-running workflow  
- 支持 human-in-the-loop  
官方仓库：https://github.com/langchain-ai/langgraph

并且 LangGraph 有现成的 reflection 架构示例（main agent + critique agent 循环直到无可批评）：  
https://github.com/langchain-ai/langgraph-reflection

> 对本项目 Step1 的价值：你可以把“生成 → 校验 → 批判 → 修复 → 再校验”做成一个明确、可复用、可观测的图。

#### 2.1.2 Microsoft AutoGen（多代理生态成熟）

AutoGen 是微软的 multi-agent framework，定位为“agentic AI 编程框架”，提供多代理协作与工具生态。  
官方仓库：https://github.com/microsoft/autogen

> 适合：你希望用“对话式多代理”方式表达角色协作（地学专家/统计学家/挑刺者/编辑器），并复用其生态组件。

#### 2.1.3 CrewAI（面向生产的多代理编排）

CrewAI 是开源多代理编排框架，强调“Crews / Flows”、可控性与产线化。  
- 官方仓库：https://github.com/crewAIInc/crewAI  
- Open Source 页面：https://www.crewai.com/open-source

> 适合：你希望用“任务清单 + 角色 + 流程”形式编排 Step1，并且把产出、日志、guardrails 体系化。

#### 2.1.4 Letta（长期记忆/有状态 agent）

Letta（原 MemGPT）主打“stateful agents + long-term memory”。  
官方仓库：https://github.com/letta-ai/letta

> 适合：你想把 Step1 的 KB（knowledge_base.json）升级为“可检索、可更新、可版本化”的长期记忆，并让生成/批判/修复都共享这份记忆。

---

### 2.2 “假说生成”领域专用框架（与 Step1 高度同构）

#### 2.2.1 HypoGeniC / HypoRefine（ChicagoHAI）

ChicagoHAI 的官方仓库明确：  
- **HypoGeniC**：数据驱动（仅基于给定数据集）生成假说  
- **HypoRefine**：把 literature 与 data 融合的 agentic 假说生成/精炼框架  
官方仓库：https://github.com/ChicagoHAI/hypothesis-generation  
其论文之一（Literature Meets Data）：https://arxiv.org/abs/2410.17309

> 对本项目 Step1 的价值：你可以借鉴它们的“数据摘要 → 假说池 → 去冗余 → 精炼/合并”设计，把你现有 KB（历史结论）当成 literature 侧输入。

#### 2.2.2 HypoBench（评测基准：把“好坏”变成可量化）

HypoBench 是系统化评测 hypothesis generation 的 benchmark（多任务、多数据集、多维度评估）。  
- 官方站点：https://chicagohai.github.io/HypoBench/  
- 数据与任务页：https://chicagohai.github.io/HypoBench/datasets/  
- 论文：https://arxiv.org/abs/2504.11524

> 对本项目 Step1 的价值：即使你不复现 HypoBench，你也可以借它的评测思路建立自己的 Step1 指标体系（解释力、可检验性、多样性、泛化等）。

---

### 2.3 “AI 科研团队/AI 科学家”类系统（可借鉴 idea 生成与筛选模块）

#### 2.3.1 The AI Scientist（SakanaAI）

AI Scientist 是端到端自动科研流水线（idea → code → experiments → paper → review）。  
- 仓库：https://github.com/SakanaAI/AI-Scientist  
- 论文：https://arxiv.org/abs/2408.06292

它在仓库中明确提示：会执行 LLM 生成的代码，有安全风险，需容器化与限制权限。  
（该提醒在 README 中以 “Caution! This codebase will execute LLM-written code ...” 形式出现。）  
https://github.com/SakanaAI/AI-Scientist

> 对本项目 Step1 的价值：主要借鉴其“idea 生成 → 批判/评审 → 迭代改进 → 归档”的流程思想；不建议直接照搬其“执行 LLM 代码”的部分到你的主流水线里。

#### 2.3.2 AI co-scientist（generate / debate / evolve）

arXiv:2502.18864 提出 AI co-scientist，强调“generate, debate, evolve”的多代理假说生成思路。  
论文：https://arxiv.org/abs/2502.18864

> 对本项目 Step1 的价值：把 debate（辩论/挑刺）做成一个强约束 critic，让“看上去合理但不可检验/不严谨/与 KB 冲突”的假说被系统性淘汰或修复。

#### 2.3.3 co_ai（开源实现：Supervisor + 多 agents + 共享记忆）

co_ai 自己的文档明确：它是一个“科学假说生成/评估/精炼”的模块化 pipeline，带 supervisor + agents（generation/ranking/reflection/evolution）+ 共享记忆与日志，并且受到 arXiv:2502.18864 启发。  
文档：https://ernanhughes.github.io/co-ai/

> 对本项目 Step1 的价值：它很像你要做的“方向 B 最终形态”，可以作为参考工程架构（Supervisor、模块化 agent、日志、记忆层）。

---

### 2.4 “Idea Generator”类开源应用（可借鉴发散-收敛方法与产线工程）

#### 2.4.1 Brainstormers（结构化头脑风暴方法库）

Brainstormers 提供多种结构化 brainstorm 方法（SCAMPER、六顶帽等），并有 UI/交互实现。  
仓库：https://github.com/Azzedde/brainstormers

> 对 Step1 的价值：把“发散阶段”的 prompt 设计系统化：同一任务用不同方法生成不同视角，再统一映射到 Step1 schema。

#### 2.4.2 business-idea-multi-agent（多代理链式生成与评估）

这是一个“多代理生成并评估商业想法”的开源系统，包含多 provider 支持与 chain-of-agents 设计。  
仓库：https://github.com/rhofkens/business-idea-multi-agent

> 对 Step1 的价值：借鉴其“ideation → critic/competitor analysis → documentation”式链路，把你的 Step1 变成“生成 → 反驳/审查 → 修复 → 输出”的固定 pipeline，并且提供可视化报告与日志。

---

## 3. 推荐给本项目 Step1 的方向 B 落地架构（从轻到重）

下面给出 3 个递进版本。你可以先做 B1（最小闭环），验证收益后再扩展。

### B1（最小可行）：Reflection Loop（生成→批判→修复，最多循环 2-3 次）

用 LangGraph 的 reflection 架构最直观：  
- main agent：负责生成 Step1 候选假说（可以一次生成多条）  
- critique agent：对照硬约束与 KB 提示，逐条指出问题（缺交互、变量不在白名单、重复、机制空泛等）  
- repair agent：根据 critique 结果定向修复（补字段、替换变量、加交互、改写 statement/notes）

参考架构与实现范式：https://github.com/langchain-ai/langgraph-reflection  
底层编排能力：https://github.com/langchain-ai/langgraph

**优点**：  
- 改动小：你可以把它实现为一个 wrapper，不动现有 Step1 或仅在 Step1 内部加一个“失败即修复”的回路。  
- 收益大：显著提升合规率与可检验性，减少“靠 prompt 祈祷”。

### B2（更强）：Diverge→Validator→Deduper→Ranker→Emit（强调多样性与去重）

在 B1 基础上加两个关键模块：

1) **Validator**（硬校验器）：  
   - JSON/schema 校验  
   - 白名单变量校验（含 alias 归一）  
   - “至少 1 时空变量 / 至少 1 交互项”校验  
   - 复杂度上限校验  

2) **Deduper + Ranker**：  
   - Deduper：按变量集合/交互集合计算相似度（Jaccard 或更严格），去掉同质化  
   - Ranker：按“可检验性、机制完整度、与 KB 一致性、新颖度”打分并排序

发散阶段可以借鉴 Brainstormers 的“方法库”思路：同一任务用多种结构化思维法生成不同角度，然后再统一到同一 schema：  
https://github.com/Azzedde/brainstormers

### B3（重型）：长期记忆 + 多代理团队（Supervisor + Shared Memory）

把 Step1 变成长期演化系统（仍不做 RL）：

- Supervisor：负责任务拆解、路由、调度、预算控制  
- Memory：把 accept/weak-accept/reject 的规律、冲突、变量覆盖度等存下来，供后续轮次调用  
- Agents：Generation / Critic / Rank / Evolution / Report 等  

两条参考路线：
- Letta：更偏“状态化 agent + 长期记忆平台”。https://github.com/letta-ai/letta  
- co_ai：更偏“假说生成 pipeline + supervisor + 共享记忆/日志”的工程实现参考。https://ernanhughes.github.io/co-ai/

---

## 4. 如何把方向 B 无缝接入本仓库（不破坏现有 Step2/3/5）

无论你选 LangGraph / AutoGen / CrewAI，建议都遵守一个原则：

> **对外保持 Step1 的输出契约不变**：最终仍写出 `hypotheses.json`（数组，元素符合现有字段），从而不改动 Step2/3/5。

推荐两种集成方式：

1) **外置 wrapper**（侵入最小）  
   - 新增一个 `step1_orchestrated.py`：运行“Diverge→Critique→Repair→Rank”，最后写回 `outputs/hypotheses.json`  
   - `run_all.py` 增加一个开关：`--step1-orchestrated`，切换脚本入口  

2) **内置到 step1_make_hypotheses.py**（部署最简单）  
   - 在 Step1 内部增加一个 “如果 validator 失败→调用修复 agent→再验证（最多 K 次）” 的闭环  
   - 保持所有现有输出文件路径不变（便于下游）

> 小提示：如果你已经做了方向 A 的结构化输出（JSON Schema），方向 B 的“修复 agent”可以更轻，因为结构问题少了，主要修“语义/约束/多样性”。

---

## 5. 方向 B 的评估方式（不做 RL，也要可量化）

建议你借鉴 HypoBench 的评测意识（不用复现其数据集）：
- 先定义“好假说”的维度（可检验性、解释力、清晰性、新颖度、多样性、与 KB 一致性等）  
- 再给每个维度可计算的 proxy 指标（例如：是否包含可执行的变量组合、是否含时空/交互、重复率、notes 信息量等）  
- 最后做离线对比实验（同一批 target_y、同一批 available_vars、固定 seed/temperature，比较 B1/B2/B3 的输出质量）

参考：  
- HypoBench 站点：https://chicagohai.github.io/HypoBench/  
- HypoBench 论文：https://arxiv.org/abs/2504.11524

---

## 参考链接（方向 B）

- LangGraph（workflow/graph 编排底座）：https://github.com/langchain-ai/langgraph  
- LangGraph Reflection（main + critique 循环架构示例）：https://github.com/langchain-ai/langgraph-reflection  
- AutoGen（multi-agent framework）：https://github.com/microsoft/autogen  
- CrewAI（multi-agent orchestration）：https://github.com/crewAIInc/crewAI 、https://www.crewai.com/open-source  
- Letta（stateful agents / memory）：https://github.com/letta-ai/letta  
- HypoGeniC / HypoRefine（ChicagoHAI hypothesis generation）：https://github.com/ChicagoHAI/hypothesis-generation  
- Literature Meets Data（HypoRefine 相关论文）：https://arxiv.org/abs/2410.17309  
- HypoBench 站点与数据任务页：https://chicagohai.github.io/HypoBench/ 、https://chicagohai.github.io/HypoBench/datasets/  
- HypoBench 论文：https://arxiv.org/abs/2504.11524  
- The AI Scientist（系统与代码库）：https://github.com/SakanaAI/AI-Scientist 、https://arxiv.org/abs/2408.06292  
- AI co-scientist（generate/debate/evolve）：https://arxiv.org/abs/2502.18864  
- co_ai（Supervisor + agents + memory 的开源参考实现）：https://ernanhughes.github.io/co-ai/  
- Brainstormers（结构化头脑风暴方法库）：https://github.com/Azzedde/brainstormers  
- business-idea-multi-agent（多代理 idea 生成/评估系统）：https://github.com/rhofkens/business-idea-multi-agent  
