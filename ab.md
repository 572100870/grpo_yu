• # 方向 A：调用更好的 API / 模型（Step1 非强化学习优化）深度调研与落地方案

  ## 0. 目标与适用范围

  目标：只优化 Step1（假说生成）的“输出质量 + 稳定性 + 成本/时延”，不做强化学
  习训练；但允许做工程化的多次生成/重试/修复/重排（属于推理侧策略，不是 RL）。
  你项目的关键约束：Step1 必须稳定产出可解析 JSON，并满足“变量必须来自可用变量
  表、必须包含时空变量与交互项、expected_sign 只能 +/-、复杂度上限”等硬约束
  （你代码里既用提示词约束，也做了 sanitize）。
  Step1 优化的最大瓶颈通常不是“不会想点子”，而是：

  - JSON 不可解析 / 多余 Markdown 围栏 / schema 错误（数组长度不对、字段缺失、
    字段类型漂移）
  - 变量不在白名单（拼写、别名、模型幻觉新变量）
  - 约束违反（缺少时空变量、缺交互项、交互格式不对、复杂度超限）
  - 生成质量不稳定（同质化、机制描述空泛、expected_sign 缺失或自相矛盾）

  方向 A 的核心，就是让API 层保证结构化，并让模型选择 + 参数 + 端点更适配“强约
  束 JSON 生成”这种任务。

  ———

  ## 1. DashScope（百炼）OpenAI 兼容模式：你当前路径的“最小改动最大收益”

  你当前已经在用 DashScope 的 OpenAI-compatible 端点（/compatible-mode/v1/
  chat/completions）。官方 API 参考给了北京/新加坡/美国（弗吉尼亚）等地域的
  base_url 与 HTTP endpoint（并提示不同地域的 API Key 不同）。(help.aliyun.com
  (https://help.aliyun.com/zh/model-studio/qwen-api-reference))

  ### 1.1 把地域选对：美国环境优先用 dashscope-us

  如果你的运行环境/调用方在美国，优先切到美国地域 base_url（降低 RTT/更稳），
  对应：

  - https://dashscope-us.aliyuncs.com/compatible-mode/v1（SDK base_url）
  - POST https://dashscope-us.aliyuncs.com/compatible-mode/v1/chat/
    completions（HTTP endpoint）(help.aliyun.com (https://help.aliyun.com/zh/
    model-studio/qwen-api-reference))
    注意：官方提示新加坡/弗吉尼亚/北京地域的 API Key 不同。(alibabacloud.com
    (https://www.alibabacloud.com/help/zh/doc-detail/2712576.html))

  ### 1.2 选模型：从“能用”升级到“更适合强约束 JSON”

  官方“OpenAI 兼容模式接入与调用指南”给了 OpenAI-compatible 支持的模型家族与快
  照规则（例如 qwen3-max、qwen-plus、qwen-flash、qwen-turbo、qwen3-coder-*
  等）。(help.aliyun.com (https://help.aliyun.com/zh/model-studio/
  compatibility-of-openai-with-dashscope))
  你 Step1 这类任务的模型选择建议（经验 + 与官方能力约束对齐）：

  - 质量优先（强指令遵循 / 更强推理）：qwen3-max 或其更新快照（如果可用）
    (help.aliyun.com (https://help.aliyun.com/zh/model-studio/compatibility-
    of-openai-with-dashscope))
  - 综合均衡（性价比 + 稳定）：qwen-plus / qwen-plus-latest 或符合快照门槛的
    qwen-plus-YYYY-MM-DD(help.aliyun.com (https://help.aliyun.com/zh/model-
    studio/compatibility-of-openai-with-dashscope))
  - 成本优先（更便宜更快）：qwen-turbo / qwen-flash 系列（适合先大批量“发散生
    成”，再用强模型“收敛修复/重写”）(help.aliyun.com (https://help.aliyun.com/
    zh/model-studio/compatibility-of-openai-with-dashscope))
  - 代码类模型（不一定更会做科学假说，但更会“严格按 schema 输出”）：qwen3-
    coder-plus / qwen3-coder-flash（可用于“修复/重排/去重/结构化”阶段）
    (help.aliyun.com (https://help.aliyun.com/zh/model-studio/compatibility-
    of-openai-with-dashscope))

  ———

  ## 2. Step1 最大硬升级：用「结构化输出」把 JSON 变成“协议级保证”

  百炼官方明确提供 response_format，支持：

  - json_object：保证输出是合法 JSON，但不保证结构严格；并且 prompt 的
    messages 中必须包含“JSON”关键词，否则会报错。(help.aliyun.com (https://
    help.aliyun.com/zh/model-studio/qwen-structured-output))
  - json_schema：用 JSON Schema 强制结构，并支持 strict: true 进行严格约束；并
    且提示词不要求必须包含 JSON 关键词。(help.aliyun.com (https://
    help.aliyun.com/zh/model-studio/qwen-structured-output))

  这对你的 Step1 是质变：你现在用了“强韧解析 + repair”，但仍会遇到各种 schema
  漂移；把“结构正确”交给 API 协议层，能显著减少后处理复杂度与失败率。

  ### 2.1 什么时候用 json_schema（建议默认用它）

  你的 Step1 输出 schema 固定、字段多、约束强，属于官方说的“自动化解析/需要严
  格类型约束的复杂场景”，推荐 json_schema。(alibabacloud.com (https://
  www.alibabacloud.com/help/zh/model-studio/qwen-structured-output?
  utm_source=openai))

  关键配置点（建议）：

  - strict: true（尽量 100% 合规）(alibabacloud.com (https://
    www.alibabacloud.com/help/zh/model-studio/qwen-structured-output?
    utm_source=openai))
  - additionalProperties: false（避免模型偷偷加字段导致下游不一致）
    (alibabacloud.com (https://www.alibabacloud.com/help/zh/model-studio/qwen-
    structured-output?utm_source=openai))

  ### 2.2 支持范围与坑：哪些模型能用 json_schema？

  官方给出 json_schema 当前支持的模型范围：qwen3-max、qwen-plus、qwen-
  flash（及对应快照门槛）以及部分第三方模型。(help.aliyun.com (https://
  help.aliyun.com/zh/model-studio/qwen-structured-output))
  并且明确提示：结构化输出不支持思考模式。(help.aliyun.com (https://
  help.aliyun.com/zh/model-studio/qwen-structured-output))

  这意味着：如果你用 Qwen3 的“思考模式/混合思考模型”，要么切到非思考模式，要么
  换到支持结构化输出的非思考模型。(help.aliyun.com (https://help.aliyun.com/
  zh/model-studio/qwen-structured-output))

  ### 2.3 重要运行建议：不要用 max_tokens 截断 JSON

  百炼文档明确提醒：开启结构化输出时不要指定 max_tokens，否则 JSON 可能不完整
  导致解析失败。(alibabacloud.com (https://www.alibabacloud.com/help/zh/model-
  studio/qwen-structured-output?utm_source=openai))

  ———

  ## 3. Qwen3 的 thinking / reasoning：该不该开？怎么控？

  百炼的 Qwen API 参考（英文版）说明了 enable_thinking：适用于 Qwen3 等“可思
  考/不可思考”的混合模型；开启后推理内容会出现在 reasoning_content 字段。
  (alibabacloud.com (https://www.alibabacloud.com/help/en/model-studio/
  developer-reference/qwen-model-api-details?utm_source=openai))
  同时，百炼的通义千问 API 参考也提到 Qwen3 可以通过参数控制思考过程，并提示在
  某些情况下需要通过 extra_body 传递（OpenAI SDK 调用时）。(alibabacloud.com
  (https://www.alibabacloud.com/help/zh/doc-detail/2712576.html))

  对 Step1 的建议：

  - 如果你已经用 json_schema，通常不建议开 thinking：一方面官方写了结构化输
    出“不支持思考模式”；另一方面你要的是结构化 JSON，不要额外推理文本。
    (help.aliyun.com (https://help.aliyun.com/zh/model-studio/qwen-structured-
    output))
  - 如果你在某些阶段需要更强“科学机制推理”（例如生成“notes/机制解释”），可以
    在“生成草案”阶段开 thinking，然后在“结构化定稿”阶段用 json_schema 把结果重
    新编排成最终 JSON（两段式：推理→结构化）。(help.aliyun.com (https://
    help.aliyun.com/zh/model-studio/qwen-structured-output))

  ———

  ## 4. “多候选生成”策略：用 n 做小规模并行发散（非RL）

  百炼 Qwen API 参考说明 n 可以请求多条候选（范围 1–4），并提示：仅部分模型支
  持、传 tools 时必须 n=1。(alibabacloud.com (https://www.alibabacloud.com/
  help/en/model-studio/developer-reference/qwen-model-api-details?
  utm_source=openai))

  对 Step1 的落地方式（不做 RL 的前提下）：

  - 一次请求拿 2–4 个候选（发散），然后本地做：schema 校验 → 约束校验（时空/交
    互/变量白名单）→ 去重 → 简单打分（多样性/覆盖/KB 一致性）→ 选 TopN。
    (alibabacloud.com (https://www.alibabacloud.com/help/en/model-studio/
    developer-reference/qwen-model-api-details?utm_source=openai))
  - 如果你用 json_schema，也可以让一次请求直接返回 {"candidates":[...]}
    这样的结构，减少“多次请求 + 多次修复”的成本。(help.aliyun.com (https://
    help.aliyun.com/zh/model-studio/qwen-structured-output))

  ———

  ## 5. “更好的 API”不只等于更好的模型：多供应商切换与结构化输出能力

  当你想同时比较 Qwen / 其他厂商模型，或者希望“随时切换更强模型”，推荐引入一个
  OpenAI-compatible 网关层，这样你 Step1 的调用代码几乎不变，只改 base_url 与
  model name。

  ### 5.1 OpenRouter：托管聚合 + 结构化输出 +（可选）自动修复

  OpenRouter 文档明确：它的 /api/v1/chat/completions 与 OpenAI Chat API 类似，
  并支持 response_format 的 json_object / json_schema 两种结构化输出模式。
  (openrouter.ai (https://openrouter.ai/docs/api-reference/overview?
  utm_source=openai))
  OpenRouter 还提供插件机制，并提到 response-healing（自动 JSON 修复）等插件。
  (openrouter.ai (https://openrouter.ai/docs/api/reference/overview?
  utm_source=openai))

  这对 Step1 的价值：

  - 你可以更快做 A/B：同一套 Step1 Prompt + JSON Schema，切不同模型对比质量/成
    本。(openrouter.ai (https://openrouter.ai/docs/api-reference/overview?
    utm_source=openai))
  - 在“结构化输出偶发失败”的情况下，借助“响应修复”类能力降低工程兜底成本。
    (openrouter.ai (https://openrouter.ai/docs/api/reference/overview?
    utm_source=openai))

  ### 5.2 LiteLLM Proxy（Gateway）：自建统一网关（更可控）

  LiteLLM 文档给出：LiteLLM Proxy 是 OpenAI-compatible gateway，可统一对接多个
  provider，支持 /chat/completions 等端点。(docs.litellm.ai (https://
  docs.litellm.ai/docs/providers/litellm_proxy?utm_source=openai))
  并且提供“添加 OpenAI-compatible provider”的方式（写 provider 配置即可接入新
  的 OpenAI-like 上游）。(docs.litellm.ai (https://docs.litellm.ai/docs/
  contributing/adding_openai_compatible_providers?utm_source=openai))

  这对 Step1 的价值：

  - 你可以把“密钥管理/路由策略/重试/限流/日志/成本统计”放在网关层，而 Step1 代
    码只认 OpenAI-compatible。(docs.litellm.ai (https://docs.litellm.ai/docs/
    providers/litellm_proxy?utm_source=openai))
  - 更适合企业/内网/合规要求强的场景（数据不出你的网关）。(docs.litellm.ai
    (https://docs.litellm.ai/docs/providers/litellm_proxy?utm_source=openai))

  ### 5.3 风险提示：OpenAI-compatible 代理并不总是“完全兼容”

  Letta 文档对 OpenAI-compatible proxy endpoints 给出明显警告：不官方支持、可
  能遇到错误，并建议尽可能直接用 provider 原生接口。(docs.letta.com (https://
  docs.letta.com/guides/server/providers/openai-proxy/?utm_source=openai))
  这不否定 OpenRouter/LiteLLM，但提示你要做：参数兼容性测试、工具调用/结构化输
  出/streaming 的一致性测试。(docs.letta.com (https://docs.letta.com/guides/
  server/providers/openai-proxy/?utm_source=openai))

  ———

  ## 6. 针对你项目的“方向A落地路线图”（不做 RL）

  下面是按投入产出比排序的路线（都属于 Step1 工程优化）：

  ### Phase A1（1 天内可落地）：结构化输出 + 地域切换

  - base_url 切到美国地域（如果你的环境在美国）(help.aliyun.com (https://
    help.aliyun.com/zh/model-studio/qwen-api-reference))
  - Step1 改用 response_format=json_schema（strict）输出最终 JSON；把你现有
    的“强韧解析”降级为兜底路径。(help.aliyun.com (https://help.aliyun.com/zh/
    model-studio/qwen-structured-output))

  ### Phase A2（2–3 天）：两段式生成（发散→结构化定稿）

  - 先用便宜模型（turbo/flash）发散生成“机制要点/候选变量组合”，再用强模型
    （plus/max）在 json_schema 下定稿。(help.aliyun.com (https://
    help.aliyun.com/zh/model-studio/qwen-structured-output))
  - （可选）用 n=2..4 小并行拿候选，提高“挑到合格样本”的概率。
    (alibabacloud.com (https://www.alibabacloud.com/help/en/model-studio/
    developer-reference/qwen-model-api-details?utm_source=openai))

  ### Phase A3（1 周）：多供应商 A/B 与故障切换

  - 接入 OpenRouter 或自建 LiteLLM Proxy，让 Step1 支持“模型池 + 路由策略 +
    fallback”。(docs.litellm.ai (https://docs.litellm.ai/docs/providers/
    litellm_proxy?utm_source=openai))
  - 把“结构化输出失败、429、503”变成可观测指标：自动重试、换模型、降级
    json_object。(help.aliyun.com (https://help.aliyun.com/zh/model-studio/
    qwen-api-reference))

  ———

  # 方向 B：引入开源 Idea Generator / Hypothesis Generator 框架（Step1 非强化
  学习优化）深度调研与集成方案

  ## 0. 方向B的定义：把 Step1 从“单次 prompt”升级为“可编排的生成-批判-修复-选
  择流水线”

  你现在 Step1 的主体是“单次生成→本地清洗”。方向 B 的核心不是换模型，而是换生
  成范式：

  - “一次生成” → “多阶段/多代理/图式编排”
  - “只靠提示词约束” → “用验证器/反思器/修复器把约束落到流程里”
  - “输出一堆候选” → “发散（diverge）+ 收敛（converge）”
    这类框架最适合你的任务：强 schema、强约束、且需要多样性与机制合理性。

  ———

  ## 1. 方向B的开源框架版图（按用途分类）

  ### 1.1 通用编排/多代理框架（你最可能直接用）

  - LangGraph：把 agent workflow 建成“图”（state graph），强调长运行、可恢复、
    memory、人类介入等。(github.com (https://github.com/langchain-ai/
    langgraph?utm_source=openai))
      - 还有现成的“Reflection”风格预构建图，用于检查并改进初稿输出。
        (github.com (https://github.com/langchain-ai/langgraph-reflection?
        utm_source=openai))
  - Microsoft AutoGen：多代理应用框架，提供 agent 编排与工具机制，并有 Studio/
    Bench 等生态。(github.com (https://github.com/microsoft/autogen?
    utm_source=openai))
  - CrewAI：开源多代理编排框架，强调“定义 agent+task，框架负责 orchestrate”，
    并包含 planning/reasoning 等能力描述。(crewai.com (https://www.crewai.com/
    open-source?utm_source=openai))
  - Letta：主打“有状态 + 长期记忆”的 agent 平台（开源），适合把 Step1 的历史输
    出/选择偏好变成长期记忆。(github.com (https://github.com/letta-ai/letta?
    utm_source=openai))
  - LlamaIndex Agent Workflows：提供“一个或多个 agent + tools”的 workflow 编排
    抽象（尤其在 TypeScript 生态）。(developers.llamaindex.ai (https://
    developers.llamaindex.ai/typescript/framework/modules/agents/
    agent_workflow/?utm_source=openai))

  ### 1.2 假说生成（Hypothesis Generation）领域专用框架（与你 Step1 高度同构）

  - ChicagoHAI HypoGeniC / HypoRefine：开源仓库明确说明：HypoGeniC 是数据驱动
    的假说生成框架；HypoRefine 是把 literature 与 data 融合的 agentic 框架，并
    提供 pipeline / CLI / 示例代码。(github.com (https://github.com/
    ChicagoHAI/hypothesis-generation?utm_source=openai))
  - HypoBench：系统化评测 Hypothesis Generation 的 benchmark（多任务、多数据
    集、多维度评测），用于做“你 Step1 输出到底好不好”的标准化评估思路参考。
    (chicagohai.github.io (https://chicagohai.github.io/HypoBench/?
    utm_source=openai))

  ### 1.3 端到端“AI 科学家/共科学家”类系统（可借鉴其 idea 生成与筛选模块）

  - The AI Scientist（SakanaAI）：开源仓库与官方介绍都强调“从 idea generation
    到实验/写作/评审的端到端自动科研流水线”，并在 repo 里提醒会执行 LLM 写的代
    码、有安全风险。(github.com (https://github.com/SakanaAI/AI-Scientist?
    utm_source=openai))
  - Towards an AI co-scientist（arXiv:2502.18864）：提出多代理系统，用
    generate/debate/evolve 思路做假说生成（这类“辩论/演化”模式可迁移到你的
    Step1 做非RL的推理侧自改进）。(arxiv.org (https://arxiv.org/
    abs/2502.18864))

  ### 1.4 “头脑风暴/创意生成”类开源实现（可借鉴提示模板与发散-收敛方法）

  - Brainstormers：开源 repo，提供多种结构化头脑风暴方法（SCAMPER、六顶帽、思
    维导图等）与可交互 demo。(github.com (https://github.com/Azzedde/
    brainstormers?utm_source=openai))
  - business-idea-multi-agent：开源示例，多 agent 生成与评估商业点子，并有两阶
    段生成与评分。(github.com (https://github.com/rhofkens/business-idea-
    multi-agent?utm_source=openai))
  - co_ai：文档描述为“科学假说生成/评估/精炼”的模块化 pipeline，包含
    supervisor+agents+memory+logging，并明确受 arXiv:2502.18864 启发。
    (ernanhughes.github.io (https://ernanhughes.github.io/co-ai/?
    utm_source=openai))

  ———

  ## 2. 方向B：推荐给你项目的“最佳匹配架构”（不做 RL）

  结合你 Step1 的特点（固定 schema + 强约束 + 需要多样性 + 有 KB），我建议用
  **“图式编排 + 反思修复”**作为最小可行升级，其中 LangGraph 是最贴合的通用底
  座：它天然表达“多节点、多轮循环、可插入校验/人审”。(github.com (https://
  github.com/langchain-ai/langgraph?utm_source=openai))

  ### 2.1 参考架构（Diverge → Critique → Repair → Rank → Emit）

  把 Step1 拆成 6 个节点（每个节点都可以用同一模型或不同模型）：

  1. Context Builder：收集 available_vars、目标 y、复杂度上限、代理变量黑名
     单、KB 摘要（你已有）
  2. Divergent Generator：一次生成 K 条候选（或 n=2..4 多候选）
  3. Validator：做硬校验（JSON schema、白名单、交互与时空约束、expected_sign
     合法性、复杂度上限）
  4. Critic/Reflection：对“未通过/低质量”的候选给出结构化诊断（缺什么、哪里重
     复、哪里空泛）
  5. Repair/Rewriter：按诊断对候选做定向修复（补交互/补时空/替换变量/补
     expected_sign/改写 statement 与 notes）
  6. Ranker + Deduper：按多样性与机制质量评分，去重后选 TopN 输出

  这种模式与 LangGraph-Reflection 的“检查并改进初稿输出”思想一致；只是你会
  把“检查”具体化为 Step1 的硬约束与 KB 一致性。(github.com (https://
  github.com/langchain-ai/langgraph-reflection?utm_source=openai))

  ### 2.2 评分/排序（非RL）怎么做才有效？

  你可以不跑 Step2/3/5，也能做一个很强的“轻量评分器”，指标建议分三类：

  - 合规性（必须）：schema OK、变量白名单 OK、至少 1 时空变量、至少 1 交互、
    expected_sign 完整且仅 +/-、复杂度不超限
  - 信息量与机制性：notes 是否给出“为什么会这样”的机制链条；statement 是否可检
    验、避免结论式套话
  - 多样性与覆盖：变量组合 Jaccard 距离、交互类型多样、跨域变量覆盖（你代码里
    已经有“避免全土壤变量”倾向）

  如果你愿意更重一点（但仍不是 RL）：对 TopM 候选跑一次你现成的 Step2→Step5 环
  境评分再重排，这属于“搜索/重排”，不是训练。

  ———

  ## 3. 借鉴领域专用框架：HypoGeniC / HypoRefine 能给你什么

  ChicagoHAI 的仓库定位很清晰：

  - HypoGeniC：数据驱动假说生成（in-context）
  - HypoRefine：literature + data 的 agentic 精炼，并提供 union 方法与去冗余思
    路；repo 也提到可用 Redis 做缓存降低成本。(github.com (https://github.com/
    ChicagoHAI/hypothesis-generation?utm_source=openai))

  对应到你的项目，可迁移的“方法论组件”主要有三块：

  1. 两路来源融合：你的 KB 相当于“内部 literature/历史结论”，可以借鉴
     HypoRefine 的“共享假说池 + 多轮精炼 + 去冗余 + union”思想。(ar5iv.org
     (https://ar5iv.org/abs/2410.17309))
  2. 去冗余机制：HypoRefine 提到构建 redundancy checker；这正好解决你 Step1 常
     见的“同义改写/变量组合相同”的问题。(ar5iv.org (https://ar5iv.org/
     abs/2410.17309))
  3. 评估框架意识：HypoBench 强调多维度评估与跨任务对比，你可以借它的理念把
     Step1 输出评估做得更可量化（即使不复现其 benchmark）。(ar5iv.org
     (https://ar5iv.org/abs/2504.11524))

  ———

  ## 4. 借鉴“AI Scientist / co-scientist”类系统：把“发散-筛选-精炼”做成闭环
  （仍非RL）

  - AI co-scientist（arXiv:2502.18864）提出 generate / debate / evolve 的多代
    理模式，用“辩论”和“演化”提高假说质量。(arxiv.org (https://arxiv.org/
    abs/2502.18864))
  - AI Scientist 的系统介绍强调 idea generation、novelty 评估、迭代改进与归档
    （但 repo 也警告会执行 LLM 写的代码，存在安全风险）。(sakana.ai (https://
    sakana.ai/ai-scientist/?utm_source=openai))

  对你项目的可落地部分（不涉及跑它的危险执行链）：

  - 引入一个“Debate/Critic agent”：专门挑“不可检验/变量不合理/与 KB 冲突/定义
    含糊”等问题
  - 引入一个“Novelty agent”：对照 KB/近期 accept 记录，给每条候选打“新颖度/复
    用度”标签
  - 引入“Evolve”但不训练：只是在推理时对候选做多轮改写与淘汰，最终产出更强候选
    集

  ———

  ## 5. 针对你项目的“方向B落地路线图”（建议从 LangGraph 起步）

  ### Phase B1（最快能见效）：在 Step1 外围加一个“反思修复环”

  - 仍然用你现在的 Step1 Prompt 生成
  - 新增一个 Critic→Repair 环（失败就修复再验证，最多循环 2–3 次）
  - 最终输出仍是你现在的 hypotheses.json schema

  （这一步即使不用 LangGraph，纯 Python 也能做；但 LangGraph 能把这个流程写得
  更清晰、更可扩展。）(github.com (https://github.com/langchain-ai/langgraph?
  utm_source=openai))

  ### Phase B2（把多样性做实）：Diverge→Deduper→Ranker

  - 用 Brainstormers 这类“结构化发散方法”的 prompt 模板思想，做多种生成策略
    （同模型不同角色/不同方法），再统一到同一 schema。(github.com (https://
    github.com/Azzedde/brainstormers?utm_source=openai))
  - 引入去冗余与重排（借鉴 HypoRefine 的 redundancy/union 思路）。(ar5iv.org
    (https://ar5iv.org/abs/2410.17309))

  ### Phase B3（把 KB 变成“长期记忆”）：更像 Letta / co_ai

  - 若你希望把“记忆 + 状态”抽象成更通用形态，可参考 Letta / co_ai 的
    memory+logging+supervisor 组织方式。(github.com (https://github.com/letta-
    ai/letta?utm_source=openai))

  ———

  ## 6. 结论：A 与 B 如何组合，效果最好？

  - 先做 A（结构化输出 + 更好的模型/端点）：把“能稳定出合规 JSON”这个底座打
    牢；这是 Step1 最硬的工程收益。(help.aliyun.com (https://help.aliyun.com/
    zh/model-studio/qwen-structured-output))
  - 再做 B（编排式 idea generator）：在合规的基础上，提升“多样性、机制性、新颖
    度、与 KB 的一致性”，并把失败样本变成可修复、可观测的流程问题。(github.com
    (https://github.com/langchain-ai/langgraph?utm_source=openai))

  如果你愿意，我下一步可以按你选定的路线，把两份文档进一步“贴合你仓库的具体接
  口与文件”，例如：给出 Step1 的 JSON Schema（严格版）、建议的两段式模型组合、
  以及 LangGraph 的节点定义与状态结构（仍不做 RL）。