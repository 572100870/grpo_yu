# Step1 优化方向 A：调用更好的 API / 模型（不做强化学习）

> 面向本仓库的 Step1（`step1_make_hypotheses.py`）优化方案。重点在 **推理阶段工程化优化**：更稳定的结构化输出、更合适的模型组合、更低的失败率/成本/延迟；不涉及任何强化学习训练流程。

---

## 1. Step1 在本项目中的真实职责与痛点（你现在优化的对象）

本项目的 Step1（`step1_make_hypotheses.py`）本质是 **“强约束 JSON 生成器”**：

- 输入：目标变量 `target_y`、可用变量表 `available_vars`、复杂度上限（`max_x/max_inter/max_conf`）、代理变量黑名单（`--forbid-main`）、知识库摘要（`knowledge_base.json`）、近期 accept 提示等。
- 输出：`hypotheses.json`（一个 JSON 数组，元素是符合 schema 的假说对象），并写出 `step1_evo_prompt.md`/`step1_evo_actions.md` 便于审计。
- 后处理：本地会做变量别名归一、字段兜底、复杂度裁剪、把禁用主效应变量从 x 移到 confounders、缺少时空变量则自动补齐；最后用 `knowledge_base.json` 补齐/纠偏 `expected_sign`。

**最常见失败模式**（方向 A 主要针对这些）：

1) **LLM 输出不是严格 JSON**（带 Markdown 围栏、解释文字、半截 JSON、中文标点导致解析失败）。  
2) **schema 漂移**（字段名不对、数组长度不对、把对象输出成字符串等）。  
3) **约束违规**（缺少交互项、缺少时空变量、expected_sign 不是 `+/-`、交互不是 `a:b`）。  
4) **不在白名单的变量**（拼写漂移、模型幻觉变量）。  
5) **稳定性差**：同质化、重复、机制空泛，或“为了合规而凑交互/凑时空”的低质量产出。

方向 A 的核心是：把“结构正确”尽量下沉到 **API 协议层**（结构化输出），再用合适的模型/参数组合提升“内容质量 + 合规率 + 成本/延迟”。

---

## 2. 你当前调用路径（DashScope OpenAI 兼容）与地域选择

本仓库 Step1/2/3 使用 `openai` Python SDK 调用 “DashScope OpenAI 兼容模式”。

### 2.1 DashScope OpenAI 兼容模式的接入点（BASE_URL / Endpoint）

阿里云百炼（DashScope）在不同地域提供不同的 OpenAI 兼容接入点（base_url/endpoint）：  

- 北京：`https://dashscope.aliyuncs.com/compatible-mode/v1`  
- 新加坡：`https://dashscope-intl.aliyuncs.com/compatible-mode/v1`  
- 美国（弗吉尼亚）：`https://dashscope-us.aliyuncs.com/compatible-mode/v1`  

并且对应的 HTTP endpoint 为：`POST .../chat/completions`。官方说明见“地域与部署模式”与“OpenAI 兼容接口”文档。  
- 地域与接入点（含 us/intl/beijing）：https://www.alibabacloud.com/help/zh/model-studio/regions/  
- OpenAI 兼容接口 BASE_URL/endpoint 说明：https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope  

**对你（美国环境）建议**：优先用 `dashscope-us` 降低延迟（RTT）并提升稳定性。

### 2.2 “美国部署模式”的模型名后缀（`-us`）

百炼文档说明：在美国（弗吉尼亚）地域下，模型名是否带 `-us` 后缀会影响“部署模式”（例如 `qwen-flash` vs `qwen-flash-us`），从而影响推理发生地与相关合规策略。见：  
https://www.alibabacloud.com/help/zh/model-studio/regions/

> 实操建议：如果你需要“数据处理与推理均在美国境内”，则选择美国地域接入点 + 调用带 `-us` 后缀的模型（例如 `qwen-flash-us`）。

---

## 3. 结构化输出（Structured Outputs）：Step1 最关键的硬升级

### 3.1 为什么结构化输出对 Step1 是“质变”

Step1 是下游流水线的输入源（Step2/3/5 的环境是硬的），所以：
- 生成质量可以慢慢优化；
- 但 **解析失败/结构错误** 会直接让整条流水线崩溃或产出垃圾输入。

百炼官方提供 `response_format`，用来强制模型输出 JSON（甚至严格遵循 JSON Schema），直接解决“多余文本/半截 JSON”问题。官方文档：  
- 结构化输出（JSON Object / JSON Schema、支持模型、限制）：https://help.aliyun.com/zh/model-studio/qwen-structured-output  
- API 参考（response_format / json_schema / strict 等字段）：https://help.aliyun.com/zh/model-studio/qwen-api-reference/

### 3.2 JSON Object vs JSON Schema：选哪个？

百炼的结构化输出提供两种模式：  

1) **JSON Object**：确保输出是“有效 JSON 字符串”，但不保证结构满足你要的 schema。  
   - 使用要求：System 或 User message 中必须包含 “JSON” 关键词（大小写不敏感），否则会报错。  
   - 适用：你只需要“能被 JSON.parse / json.loads”，对结构约束弱。  
   文档：https://help.aliyun.com/zh/model-studio/qwen-structured-output

2) **JSON Schema**：确保输出严格符合你指定的 JSON Schema（并可 `strict: true`）。  
   - 提示词无需包含 JSON 关键词（仍建议明确说明）。  
   - 文档明确：**不支持思考模式**。  
   - 适用：像 Step1 这种“固定字段 + 类型 + 必填项 + 禁止多余字段”的场景。  
   文档：https://help.aliyun.com/zh/model-studio/qwen-structured-output

**对 Step1 的推荐**：优先上 `json_schema`，失败时再 fallback 到 `json_object`（或退回本地 repair）。

### 3.3 支持哪些模型？

百炼文档给出了 `json_object` 与 `json_schema` 的支持模型列表（并会随时间扩展）。例如：  
- `json_object` 支持 qwen3-max / qwen-plus / qwen-flash / qwen-turbo / qwen3-coder 等（并注明“非思考模式”要求）。  
- `json_schema` 支持 qwen3-max / qwen-plus / qwen-flash 等（并注明“不支持思考模式”）。  

参考：  
https://help.aliyun.com/zh/model-studio/qwen-structured-output

> 关键点：如果你要 `json_schema`，务必选“支持 JSON Schema 且非思考模式”的模型与快照。

---

## 4. 模型选择策略：单模型 vs 双阶段（发散生成 → 结构化定稿）

### 4.1 单模型（最简单）

直接用一个强模型生成最终结果（并启用 `json_schema`）。  
适合：你更关心“质量稳定”和“工程简单”，不差一点成本。

推荐优先级（按“指令遵循/复杂约束输出能力”直觉排序）：
1) `qwen3-max`（非思考模式）  
2) `qwen-plus`（非思考模式）  
3) `qwen-flash`（非思考模式，性价比更好，但复杂约束任务可能更容易跑偏）

具体可用模型名称与快照门槛以官方“结构化输出支持模型/模型列表”为准：  
https://help.aliyun.com/zh/model-studio/qwen-structured-output  
https://help.aliyun.com/zh/model-studio/qwen-api-reference/

### 4.2 双阶段（更推荐给“强约束 + 多样性”任务）

把 Step1 拆成两段推理（仍不是 RL）：

1) **发散生成（Diverge）**：用更便宜更快的模型生成“候选假说草案/机制要点/候选变量组合”。  
   - 目标：多样性、覆盖新变量、提出更多机制角度。  
2) **结构化定稿（Converge）**：用更强、更合规的模型，把草案“清洗/补字段/按 schema 输出最终 JSON”。  
   - 目标：100% 合规、可解析、满足硬约束、减少重复、补 expected_sign。

优势：
- 便宜模型负责“想法数量”，贵模型负责“合规定稿”，总体成本通常更可控。
- “生成/修复”分离后，你可以把定稿模型换成更擅长严格输出的 coder 模型（例如 qwen3-coder-plus）用于结构化修复（json_object/json_schema）。

---

## 5. 多候选生成：用 `n=2..4` 提升“一次命中合规样本”的概率

百炼 Qwen API 文档说明：`n` 可一次生成多条候选，范围为 `1-4`；但：
- 目前仅 `qwen-plus` 与 Qwen3（非思考模式）等部分模型支持；  
- 如果传入 `tools`，必须 `n=1`；  
- 增大 `n` 会增加输出 token 消耗，但不增加输入 token。  

参考（英文官方文档，包含 n/enable_thinking 等非标准 OpenAI 参数说明）：  
https://www.alibabacloud.com/help/en/model-studio/developer-reference/qwen-model-api-details

**对 Step1 的用法建议**：
- `n=2..4` 作为“发散阶段”的放大器；
- 本地对候选做：schema 校验 → 约束校验 → 去重/重排 → 选 Top-N 作为最终输出；
- 若你用 `json_schema`，也可以让模型一次性返回 `{"candidates":[...]}`
  并在 schema 中固定候选数量，减少多次请求。

---

## 6. 思考模式（enable_thinking）怎么用？与结构化输出的关系

百炼 Qwen API 文档说明：对 Qwen3 等混合思考模型，可以通过 `enable_thinking` 控制是否启用思考，并在响应中通过 `reasoning_content` 返回思考内容；该参数是“非标准 OpenAI 参数”，在 Python SDK 中通常放到 `extra_body`。  
参考：https://www.alibabacloud.com/help/en/model-studio/developer-reference/qwen-model-api-details

但是百炼结构化输出文档明确：**JSON Schema 不支持思考模式**。  
参考：https://help.aliyun.com/zh/model-studio/qwen-structured-output

**对 Step1 的建议**：
- 你要的是“强约束 JSON 数组”，优先 `json_schema` + **非思考模式**；
- 如果确实需要更强“机理推理”（例如生成更高质量 notes），可以在“发散草案阶段”开 thinking，然后在“结构化定稿阶段”关闭 thinking 并启用 `json_schema` 输出最终 JSON。

---

## 7. 多供应商/网关：让 Step1 “一套代码切换多家模型”

如果你希望 A/B 测试不同厂商的模型，或做故障切换（fallback），建议引入 OpenAI-compatible 网关层。两条主线：

### 7.1 OpenRouter（托管聚合）

OpenRouter 的文档明确：
- `POST /api/v1/chat/completions` 与 OpenAI Chat Completions 语义接近；  
- 支持 `response_format` 的 `json_object` / `json_schema`；  
- 提供插件机制（包含 `response-healing` 自动 JSON 修复、`web` 搜索等）。  
参考：https://openrouter.ai/docs/api-reference/overview

适合：快速对比模型、少运维、想要“插件化能力”。

### 7.2 LiteLLM Proxy（自建 Gateway）

LiteLLM 文档明确：
- LiteLLM Proxy 是 OpenAI-compatible gateway，可统一对接多家 LLM provider；  
- 支持 `/chat/completions` 等多个端点；  
- 有 CLI quickstart。  
参考：  
https://docs.litellm.ai/docs/providers/litellm_proxy  
https://docs.litellm.ai/docs/proxy/quick_start

适合：你想把密钥、路由、预算、重试、日志、限流等控制权放在自己这边。

> 注意：任何“OpenAI-compatible”网关都可能存在参数/行为差异，尤其是 tools、structured output、streaming 等；引入后需要做一轮兼容性回归测试。

---

## 8. 与本仓库的集成落地（建议直接写到 Step1 的实现里）

下面给出 **把 Step1 升级为 JSON Schema 输出** 的推荐落地方式（你可以按需改动；这部分是工程建议，不是官方要求）。

### 8.1 在 Step1 增加一个 JSON Schema（建议）

你现在的目标输出是“JSON 数组，长度= n”。JSON Schema 可以直接定义数组结构（不必改成对象包一层）。

示例（骨架，字段以你项目 schema 为准）：

```json
{
  "type": "array",
  "minItems": 1,
  "items": {
    "type": "object",
    "additionalProperties": false,
    "required": ["id", "statement", "variables", "expected_sign", "scope", "confounders", "notes"],
    "properties": {
      "id": { "type": "string" },
      "statement": { "type": "string" },
      "variables": {
        "type": "object",
        "additionalProperties": false,
        "required": ["y", "x"],
        "properties": {
          "y": { "type": "string" },
          "x": { "type": "array", "items": { "type": "string" }, "minItems": 1 }
        }
      },
      "expected_sign": {
        "type": "object",
        "additionalProperties": { "type": "string", "enum": ["+", "-"] }
      },
      "scope": {
        "type": "object",
        "additionalProperties": false,
        "required": ["space", "time"],
        "properties": {
          "space": { "type": "string" },
          "time": { "type": "string" }
        }
      },
      "confounders": { "type": "array", "items": { "type": "string" } },
      "notes": { "type": "string" }
    }
  }
}
```

然后在调用处传：

```python
resp = client.chat.completions.create(
    model=model,
    messages=[...],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "step1_hypotheses",
            "strict": True,
            "schema": <上面的 schema dict>,
        },
    },
)
```

关于 `response_format` / `json_schema` / `strict` 的字段定义，请以百炼 API 参考为准：  
https://help.aliyun.com/zh/model-studio/qwen-api-reference/  
结构化输出的用法与限制见：  
https://help.aliyun.com/zh/model-studio/qwen-structured-output

### 8.2 建议保留本地 sanitize/KB 修正（不要删）

即使上了 `json_schema`，也建议保留你现有的：
- 变量别名归一（避免 NDVI vs NDVI_mean 之类的漂移）
- 复杂度裁剪、代理变量护栏
- 缺时空变量的兜底补齐
- KB 的 expected_sign 补齐/纠偏

原因：结构化输出保证“结构正确”，但不保证“语义一定符合你的所有业务约束”。

### 8.3 “交互项至少 1 个”的硬约束建议再补一层

目前 Step1 的 prompt 强制要求交互项，但 sanitize 只会裁剪交互，不会在缺失时强制补齐。  
建议在 sanitize 后增加一条硬兜底：若 `expected_sign` 里没有任何 `a:b`，则从 `x` 中选两个变量构造一个合理的一阶交互（或触发一次“修复重写”请求）。

---

## 9. 验收指标（不做 RL 也能量化优化效果）

建议你为 Step1 建立一套离线指标（每次改动都跑一遍对比）：

- **结构成功率**：LLM 输出可解析（`json_schema` 理论上应接近 100%）。  
- **约束满足率**：白名单变量、expected_sign 合法、含时空变量、含交互项、复杂度不超限。  
- **多样性**：同轮内变量组合/交互组合的重复率（Jaccard/去重后剩余比例）。  
- **成本与延迟**：单轮平均 token 与耗时（按地域/模型对比）。  
- **下游通过率（可选）**：抽样跑 Step2→Step5 看 `accept/weak-accept` 率变化（这不是 RL，只是离线评估）。

---

## 参考链接（方向 A）

- 百炼地域与部署模式（含北京/新加坡/美国接入点、`-us` 后缀）：https://www.alibabacloud.com/help/zh/model-studio/regions/  
- OpenAI 兼容接口调用说明（BASE_URL 列表）：https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope  
- 通义千问 API 参考（OpenAI 兼容模式参数、response_format 等）：https://help.aliyun.com/zh/model-studio/qwen-api-reference/  
- 结构化输出（JSON Object/JSON Schema、支持模型、限制“不支持思考模式”）：https://help.aliyun.com/zh/model-studio/qwen-structured-output  
- Qwen API 详细参数（`n` 范围、`enable_thinking`/`reasoning_content`、tools 限制等）：https://www.alibabacloud.com/help/en/model-studio/developer-reference/qwen-model-api-details  
- OpenRouter API（`response_format`、plugins、`response-healing`）：https://openrouter.ai/docs/api-reference/overview  
- LiteLLM Proxy（OpenAI-compatible gateway）：https://docs.litellm.ai/docs/providers/litellm_proxy  
- LiteLLM Proxy Quickstart（CLI）：https://docs.litellm.ai/docs/proxy/quick_start  

