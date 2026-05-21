# Multi-Agent AIOps Platform — 项目完整文档

> 面向简历准备的项目全景文档，涵盖每个文件职责、设计亮点、重要度评级。

---

## 一、项目概述

**项目名称**：Multi-Agent AIOps 智能运维诊断平台

**核心能力**：输入一条告警或故障描述，系统自动选择诊断策略、调用知识库和实时工具、输出结构化诊断报告。

**技术栈**：FastAPI + LangGraph + DashScope/Qwen + Milvus + MCP + Redis

**一句话总结**：Skill-first + Plan-Execute-Replan 模式的多智能体诊断系统，Hybrid RAG 检索，MCP 工具协议接入，三层权限防御。

---

## 二、架构全景图

```
┌─────────────────────────────────────────────────────────────────┐
│                        API 层 (FastAPI)                         │
│   POST /aiops/diagnose (SSE)  /chat  /documents  /webhook      │
├─────────────────────────────────────────────────────────────────┤
│                       服务层 (Services)                         │
│   aiops_service.py (编排 Agent)    rag_service.py (RAG 聊天)    │
├─────────────────────────────────────────────────────────────────┤
│                  Agent 编排层 (LangGraph)                        │
│   SkillRouter → Planner → Executor → Replanner                  │
│                  ↻ (pending_reroute 循环)                        │
├───────────────────────┬─────────────────────────────────────────┤
│    RAG 检索层          │          MCP 工具层                     │
│    BM25 + Vector       │    system / network / docker            │
│    + Reranker          │    + knowledge_tool + websearch         │
├───────────────────────┴─────────────────────────────────────────┤
│                   运行时控制面 (Runtime)                         │
│   AgentHarness (prompt/模型/策略)  tool_runner (并行执行)        │
│   permissions (三层权限)  tool_filter (工具过滤)                 │
├─────────────────────────────────────────────────────────────────┤
│                    基础设施层 (Core)                             │
│   Milvus / DashScope LLM / Embedding / Redis / MCP Client       │
└─────────────────────────────────────────────────────────────────┘
```

---

## 三、核心数据流（一条请求的完整生命周期）

```
用户输入 "Redis 实例 redis-master-01 内存使用率 98%"
       │
       ▼
  ┌─────────────┐
  │ API (SSE)   │  aiops.py: 接收请求，返回事件流
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │ Service     │  aiops_service.py: 并发控制 + 图执行 + 事件转换
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │Skill Router │  skill_router.py: qwen-turbo 判断故障类型
  │             │  → 选 "memory_high_usage" Skill
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  Planner    │  planner.py: 注入 Skill Playbook → 生成 2-3 步计划
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  Executor   │  executor.py: 执行 plan[0]
  │             │  → 过滤工具 → 调 MCP + RAG → 并行执行
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │ Replanner   │  replanner.py: 评估进度
  │             │  ├─ 证据充足 → 用 qwen-max 生成报告 → END
  │             │  ├─ 方向错了 → pending_reroute → 回 Planner
  │             │  └─ 还要继续 → 更新 plan → 回 Executor
  └──────┬──────┘
         ▼
  SSE 推送诊断报告给前端
```

---

## 四、设计亮点（面试重点）

### 亮点 1：Skill-first 上下文收敛

**问题**：全量 SOP 9000+ token，直接塞给 Planner LLM 会导致 token 浪费、工具误选、步骤不可控。

**方案**：先用轻量 LLM（qwen-turbo）做 Skill 路由，只加载对应 Skill 的 Playbook + 工具白名单。

**效果**：Planner prompt tokens 从 9098 降到 575（下降 93.5%）。

**面试话术**：
> "我用 Skill-first 模式收敛上下文。先让一个快模型判断故障类型，只加载对应的 SOP 和工具白名单，避免全量 prompt 带来的 token 浪费和工具噪声。实测 Planner prompt 从 9000+ token 降到 575，下降 93.5%。"

---

### 亮点 2：Plan-Execute-Replan + Skill Reroute

**问题**：单次规划无法应对执行中发现的新信息。

**方案**：LangGraph 状态图实现 Plan-Execute-Replan 循环，Replanner 可以提议切换 Skill（Skill Reroute）。

**安全机制**：
- 最大 reroute 次数限制（默认 1 次）
- 需要积累足够步骤才允许切换（默认 2 步）
- `tried_skills` 黑名单防循环
- 代码层校验 LLM 提议的合法性

**面试话术**：
> "我实现了 Skill Reroute 机制。Replanner 发现当前方向不对时，可以提议切换到另一个 Skill。但这不是 LLM 说什么就信什么——代码层会校验 reroute 次数上限、证据门槛、黑名单防循环，确保 LLM 提议的合法性。"

---

### 亮点 3：Hybrid Search（BM25 + Vector + RRF）

**问题**：纯向量检索在精确 token 匹配（错误码、服务名）上失手。

**方案**：BM25（稀疏）+ Vector（稠密）各取 top-20，用 RRF 融合排名，再送 Reranker 精排。

**为什么用 RRF**：BM25 分数无上界，向量 cosine 是 [-1,1]，量纲不同。RRF 只用排名不看分数，天然融合。

**面试话术**：
> "我用 Hybrid Search 提升召回率。BM25 负责精确 token 匹配（错误码、服务名），Vector 负责语义泛化。两者各取 top-20，用 RRF（Reciprocal Rank Fusion）融合排名，再送 cross-encoder Reranker 精排取 top-3。RRF 只用排名不看分数，天然解决量纲不一致问题。"

---

### 亮点 4：只读工具并行执行（4.88x 加速）

**问题**：串行执行 5 个只读工具需要 5 秒。

**方案**：用 `ToolMeta.concurrency_safe` 标记工具是否可并发，相邻的 safe tools 切成一批，用 `asyncio.gather()` 并行执行。

**切批策略**：
```
[read, read, read, write, read, read]
→ [(safe, [read, read, read]), (unsafe, [write]), (safe, [read, read])]
→ 并行 gather()   → 串行执行   → 并行 gather()
```

**效果**：5 个只读工具从 1.06s 降到 0.22s（加速 4.88x）。

**面试话术**：
> "我实现了只读工具并行执行。通过 ToolMeta 标记工具的并发安全性，把相邻的只读工具切成一批用 asyncio.gather 并行，写工具自动切批串行保证顺序安全。实测 5 个只读工具从 1.06s 降到 0.22s，加速 4.88x。"

---

### 亮点 5：Replanner 快路径优化

**问题**：每步都调 Replanner LLM 做"继续/停止"决策，浪费时间和 token。

**方案**：如果剩余步骤 >= 2 且上一步没失败，跳过 Replanner LLM，直接进入下一步。

**效果**：减少 60-80% 的 Replanner 延迟。

**面试话术**：
> "我加了 Replanner 快路径。如果剩余步骤足够多且上一步没失败，就跳过 Replanner LLM 调用，直接继续执行。这避免了每步都调一次 LLM 做冗余决策，减少 60-80% 的 Replanner 延迟。"

---

### 亮点 6：三层权限防御

**问题**：Agent 可能调用危险工具（如 docker restart）。

**方案**：
```
Layer 0: Skill 白名单（硬墙）—— 不在 allowed_tools 里 → deny
Layer 1: Mode 限制 —— READ_ONLY 模式拒绝写工具
Layer 2: Guardrails 黑名单 —— 高危工具默认拦截
```

**fail-closed 设计**：未登记的工具默认不可并发、非只读、有副作用。

**面试话术**：
> "我设计了三层权限防御。第一层是 Skill 白名单硬墙，只读工具豁免；第二层是运行时 Mode 限制，READ_ONLY 模式拒绝所有写工具；第三层是 Guardrails 黑名单，高危工具默认拦截。未登记的工具按 fail-closed 原则处理。"

---

### 亮点 7：多层降级策略

| 层 | 降级条件 | 降级行为 |
|---|---|---|
| Skill Router LLM | 调用失败 | 关键词规则兜底 |
| Planner LLM | 调用失败 | 返回 fallback 计划 |
| Replanner LLM | 调用失败 | 强制生成报告 |
| RAG 检索 | Milvus 不可达 | 返回降级上下文 |
| Reranker | API 超时 | 返回原始排序 top_n |
| BM25 | 未安装 | 退化为纯向量检索 |
| LLM | DashScope 不可达 | 切换本地 Ollama |
| MCP 工具 | 服务不可用 | 返回错误信息，继续下一步 |

**面试话术**：
> "我设计了多层降级策略，确保任何单点故障都不阻塞整个诊断流程。从 LLM 调用失败到 RAG 检索异常，每一层都有兜底方案。比如 Skill Router LLM 失败会退化到关键词规则，Reranker API 超时会返回原始排序结果。"

---

### 亮点 8：结构化输出 + Pydantic 校验

**问题**：LLM 返回的 JSON 可能格式错误、字段缺失。

**方案**：用 `with_structured_output(Plan)` 强制 LLM 返回符合 Pydantic schema 的对象。

**好处**：
- 不用手动解析 JSON 字符串
- Pydantic 自动校验类型和约束
- 字段的 `description` 会注入到 LLM 的 system prompt

---

### 亮点 9：SSE 流式输出

**问题**：诊断流程耗时 10-30 秒，用户等待体验差。

**方案**：全程 SSE 事件流推送，前端可以实时展示：
- `skill_selected`：Router 选了哪个 Skill
- `plan`：Planner 生成的计划
- `step_start` / `step_complete`：Executor 每步执行
- `tool_call`：工具调用详情
- `report`：最终报告
- `usage`：token 统计

---

### 亮点 10：MCP 工具协议

**问题**：工具接入需要为每个工具写适配代码。

**方案**：用 MCP（Model Context Protocol）标准协议接入远程工具服务，新增工具只需实现 MCP Server，无需改 Agent 代码。

---

## 五、文件逐个详解（按重要度排序）

### ★★★★★ 核心文件（必须深入理解）

---

#### 1. `app/agents/graph.py` — LangGraph 图编排

**重要度**：★★★★★

**职责**：定义 4 个节点（skill_router → planner → executor → replanner）和它们之间的跳转关系。

**关键代码**：
- `build_aiops_graph()`：构建并编译状态图
- `should_end()`：Replanner 之后的三向路由（END / planner / executor）
- `route_after_skill()`：Router 之后的二向路由（END / planner）
- `pending_reroute` 检测：Replanner 发现方向不对时，路由回 Planner 重新规划

**设计要点**：
- 声明式路由：用 `conditional_edges` 而非 if-else
- 状态驱动：所有路由决策基于 state 字段
- 单例图：编译一次，所有请求复用

---

#### 2. `app/agents/state.py` — 状态定义

**重要度**：★★★★★

**职责**：定义 LangGraph 图的共享状态（PlanExecuteState）和结构化输出模型（Plan, Act）。

**关键字段**：
- `input`：用户原始输入（不变）
- `selected_skill`：Router 选中的 Skill
- `plan`：待执行步骤列表
- `past_steps`：已执行结果（`Annotated[..., operator.add]` 累加）
- `response`：最终报告（非空 → 触发 END）
- `pending_reroute`：Skill 切换标记
- `tried_skills`：已试过的 Skill 黑名单（failure memory）

**设计要点**：
- `Annotated[..., operator.add]` 表示累加而非覆盖
- `Act` 模型用 `is_finished` 做 discriminator（避免 Union 类型兼容问题）
- `TriedSkill` 记录已试过的 Skill + 被拒原因

---

#### 3. `app/agents/replanner.py` — 进度评估

**重要度**：★★★★★

**职责**：评估诊断进度，决定继续 / 收尾 / 切 Skill。

**三条出口**：
1. `is_finished=true` → 用 report_model 生成高质量报告 → END
2. `should_reroute=true` → `_validate_reroute()` 校验合法性 → 回 Planner
3. `is_finished=false` → 更新 plan → 回 Executor

**关键函数**：
- `replan_node()`：主逻辑
- `_validate_reroute()`：代码层校验 LLM 提议的 reroute 是否合法
- `_synthesize_final_report()`：用更强模型合成高质量报告
- `_force_summary()`：硬兜底，LLM 失败时用模板生成报告

**设计要点**：
- 快路径：Harness 判断剩余步骤足够 → 跳过 LLM
- 强制收敛：达到 max_steps 或检测到重复步骤 → 强制生成报告
- 模型分层：Replanner 用快模型做决策，报告用强模型写

---

#### 4. `app/agents/executor.py` — 步骤执行

**重要度**：★★★★★

**职责**：执行 `plan[0]`，调工具收集信息。

**关键流程**：
1. `filter_tools_for_skill()` 过滤工具
2. `run_parallel_agent()` 执行（并行或串行）
3. 结果追加到 `past_steps`

**设计要点**：
- 工具缓存：`(skill, tool_names, runner_mode, perm_mode) → (llm, tools)` 避免重复创建
- 防死循环：`iteration > max_steps` → 强制中止
- 双模式：parallel（默认）/ serial（排错用）

---

#### 5. `app/agents/skill_router.py` — Skill 路由器

**重要度**：★★★★★

**职责**：判断故障类型，选一个 Skill。

**流程**：
1. 检查 SkillRegistry 是否有可用 Skill
2. 调 LLM（qwen-turbo）做结构化输出 → `SkillChoice`
3. `is_oncall=false` → 生成拒绝消息 → END
4. LLM 失败 → 关键词规则兜底 → `generic_oncall`

**设计要点**：
- 双重兜底：LLM → 关键词规则 → generic_oncall
- 结构化输出：`with_structured_output(SkillChoice)` 强制返回 JSON
- 可观测：`skill_reason` 记录选择理由

---

#### 6. `app/agents/planner.py` — 计划生成

**重要度**：★★★★★

**职责**：基于 Skill Playbook 生成诊断计划。

**关键代码**：
```python
skill = registry.get_or_generic(skill_name)
messages = harness.build_planner_messages(
    user_input=user_input,
    skill_display_name=skill.display_name,
    skill_playbook=skill.playbook,  # 注入 SOP
)
plan = await ainvoke_structured(llm, Plan, messages)
```

**设计要点**：
- `temperature=0` 保证稳定性
- Skill Playbook 注入到 prompt
- LLM 失败 → 返回 fallback 计划
- `pending_reroute=False` 清除标记，避免下轮误路由

---

#### 7. `app/runtime/tool_runner.py` — 并行 ReAct 执行器

**重要度**：★★★★★

**职责**：替代 LangChain 默认串行执行器，实现只读工具并行。

**核心算法**：
- `partition_tool_calls()`：把 tool_calls 切成批
- `_safe_invoke_tool()`：异常隔离 + 结果截断
- `run_parallel_agent()`：ReAct 循环 + 并行执行

**设计要点**：
- `ToolMeta.concurrency_safe` 标记是否可并发
- 相邻 safe tools 合一批 `asyncio.gather()`
- 写工具自动切批串行
- `max_iters` 防 LLM 死循环
- `max_result_chars` 自动截断，防 context 爆炸

---

#### 8. `app/runtime/agent_harness.py` — Agent 控制面

**重要度**：★★★★★

**职责**：集中管理 prompt 模板、模型选择、快路径判断、预算检查。

**核心功能**：
- **模型分层**：Router/Planner 用快模型，Report 用强模型
- **Prompt 模块化**：所有 prompt 集中定义，修改只改一处
- **快路径判断**：`evaluate_replanner_pre_llm()` 跳过冗余 LLM 调用
- **预算控制**：token 和时间都有硬上限
- **降级策略**：`rag_fallback()` 返回降级上下文

---

#### 9. `app/core/hybrid_retriever.py` — Hybrid RAG 检索

**重要度**：★★★★★

**职责**：BM25 + Vector + RRF 融合检索。

**核心流程**：
```
query → BM25(top-20) + Vector(top-20) → RRF 融合 → top-k → Reranker → top-3
```

**设计要点**：
- `_tokenize()`：中文按字切 + 英文按 token 切
- RRF 公式：`score(d) = Σ weight_i / (60 + rank_i(d))`
- BM25 索引纯内存，进程级单例
- 降级：BM25 不可用 → 纯向量

---

#### 10. `app/runtime/permissions.py` — 三层权限防御

**重要度**：★★★★★

**职责**：工具调用的权限决策。

**三层防御**：
```
Layer 0: Skill 白名单（硬墙）—— 只读工具豁免
Layer 1: Mode 限制 —— READ_ONLY 模式拒绝写工具
Layer 2: Guardrails 黑名单 —— 高危工具默认拦截
```

**设计要点**：
- fail-closed：未登记工具默认保守处理
- `PermissionDecision` 包含 `behavior` + `reason_type`，可解释
- 只读工具豁免 Skill 白名单

---

### ★★★★ 重要文件（需要理解）

---

#### 11. `app/services/aiops_service.py` — 诊断服务编排

**重要度**：★★★★

**职责**：把 LangGraph 的 `astream` 输出包装成统一 SSE 事件。

**关键设计**：
- 模块级单例 `_graph`：图编译一次，所有请求复用
- 并发控制 `_agent_semaphore`：最多 2 个诊断同时跑
- 双通道事件：graph 节点事件 + tool_runner 的 token 事件合并
- 预算检查：结束后检查 token/时间是否超限

---

#### 12. `app/config.py` — 配置管理

**重要度**：★★★★

**职责**：所有可调参数集中管理，从 `.env` 加载。

**关键配置组**：
- LLM：`dashscope_chat_model`, `dashscope_router_model`
- Milvus：`milvus_host`, `milvus_collection`
- RAG：`rag_top_k`, `rag_hybrid_enabled`, `rag_rerank_enabled`
- MCP：`mcp_system_url`, `mcp_network_url`
- Agent：`agent_max_steps`, `agent_max_reroutes`
- 并行：`executor_parallel_enabled`, `executor_max_parallel`

**设计要点**：
- `@lru_cache(maxsize=1)` 单例
- `@field_validator` 运行时校验
- `case_sensitive=False` 大小写不敏感

---

#### 13. `app/core/llm.py` — LLM 工厂

**重要度**：★★★★

**职责**：统一创建 ChatOpenAI 实例，屏蔽 DashScope/DeepSeek/Ollama 差异。

**设计要点**：
- 自动路由：模型名以 `deepseek` 开头 → 走 DeepSeek API
- 本地降级：API Key 缺失 / 网络不可达 → 走 Ollama
- thinking 模式：Qwen3 默认开 thinking，非流式时需关闭
- 不做 lru_cache：每次返回新实例（参数不同）

---

#### 14. `app/runtime/tool_filter.py` — 工具过滤

**重要度**：★★★★

**职责**：把全量工具收窄成"当前 Skill 在当前 Mode 下能用的工具"。

**流程**：
1. Skill 白名单 + 只读工具自动纳入
2. 三层权限决策
3. allow + ask 暴露给 LLM，deny 不暴露

---

#### 15. `app/skills/registry.py` — Skill 注册表

**重要度**：★★★★

**职责**：管理所有 Skill 定义，提供查询接口。

**设计要点**：
- 进程级单例，启动时扫描 `definitions/` 目录
- 强制要求 `generic_oncall` 兜底 Skill 存在
- `to_router_menu()` 生成给 Router LLM 看的菜单

---

#### 16. `app/skills/loader.py` — SKILL.md 解析器

**重要度**：★★★★

**职责**：解析 YAML frontmatter + Markdown body 的 Skill 定义文件。

**Skill 定义格式**：
```markdown
---
name: host_resource_diagnosis
display_name: 主机资源诊断
triggers: [cpu 高, 内存高, 磁盘满]
allowed_tools: [get_local_cpu_memory, get_local_disk_usage]
risk_level: low
---
# CPU 高使用率排查
## 推荐排查步骤
1. ...
```

---

#### 17. `app/tools/meta.py` — 工具元数据注册中心

**重要度**：★★★★

**职责**：每个工具有安全语义和性能语义。

**ToolMeta 字段**：
- `read_only`：是否只读
- `concurrency_safe`：是否可并发
- `destructive`：是否破坏性
- `side_effect`：副作用类别
- `risk_level`：风险等级
- `max_result_chars`：结果截断阈值

**设计原则**：fail-closed，未登记的工具默认保守处理。

---

#### 18. `app/core/reranker.py` — Cross-encoder 精排

**重要度**：★★★★

**职责**：用 DashScope gte-rerank-v2 对候选文档精排。

**为什么需要**：向量检索（bi-encoder）把 query 和 doc 分别编码，reranker（cross-encoder）把 (query, doc) 一起送进模型，能捕捉精细语义。

**降级策略**：API Key 缺失 / 网络超时 → 返回原始排序的前 top_n 项。

---

### ★★★ 一般重要文件（了解即可）

---

#### 19. `app/api/v1/aiops.py` — 诊断 API

**重要度**：★★★

**职责**：POST `/aiops/diagnose`，返回 SSE 事件流。

**设计要点**：异常被 catch 后转成 `error` 事件，不会断开连接。

---

#### 20. `app/api/v1/chat.py` — RAG 聊天 API

**重要度**：★★★

**职责**：POST `/chat`，SSE 流式输出 RAG 聊天结果。

---

#### 21. `app/api/v1/webhook.py` — Alertmanager Webhook

**重要度**：★★★

**职责**：接收 Alertmanager 告警 webhook，触发诊断。

---

#### 22. `app/api/v1/documents.py` — 文档管理 API

**重要度**：★★★

**职责**：知识库文档的上传、删除、列表。

---

#### 23. `app/api/v1/skills.py` — Skill 列表 API

**重要度**：★★★

**职责**：返回所有已注册的 Skill 列表。

---

#### 24. `app/api/v1/health.py` — 健康检查

**重要度**：★★★

**职责**：GET `/health`，返回服务状态。

---

#### 25. `app/services/rag_service.py` — RAG 聊天服务

**重要度**：★★★

**职责**：query 改写 → 知识库检索 → LLM 流式生成 → 写入会话记忆。

**SSE 事件**：`progress` → `thinking`（推理链）→ `token` → `stats`

---

#### 26. `app/services/chat_memory.py` — 会话记忆

**重要度**：★★★

**职责**：基于 Redis 的多轮对话记忆。

**关键方法**：
- `append_message()`：追加消息
- `load_session()`：加载最近 N 轮
- `set_summary()` / `get_summary()`：长会话摘要

---

#### 27. `app/services/document_service.py` — 文档服务

**重要度**：★★★

**职责**：文档的上传、分块、embedding、存储到 Milvus。

---

#### 28. `app/agents/stream_sink.py` — SSE 流式输出辅助

**重要度**：★★★

**职责**：tool_runner 通过它把 token/工具调用事件推给 aiops_service。

**设计要点**：用 `asyncio.Queue` 实现跨协程通信。

---

#### 29. `app/runtime/transitions.py` — 节点转换记录

**重要度**：★★★

**职责**：记录每个节点的转换原因（可观测性）。

**常量**：`ROUTER_OK`, `PLANNER_OK`, `EXECUTOR_OK`, `REPLANNER_CONTINUE` 等。

---

#### 30. `app/core/milvus.py` — Milvus 连接管理

**重要度**：★★★

**职责**：Milvus 向量数据库的连接、Collection 管理。

**设计要点**：启动时 connect，关闭时 disconnect。

---

#### 31. `app/core/embedding.py` — Embedding 封装

**重要度**：★★★

**职责**：DashScope text-embedding-v4 的封装。

---

#### 32. `app/core/vector_store.py` — 向量存储抽象

**重要度**：★★★

**职责**：LangChain VectorStore 接口的 Milvus 实现。

---

#### 33. `app/core/mcp_client.py` — MCP 客户端管理

**重要度**：★★★

**职责**：管理多个 MCP Server 的连接，加载远程工具。

---

#### 34. `app/core/structured.py` — 结构化输出辅助

**重要度**：★★★

**职责**：封装 `with_structured_output()` 调用，统一错误处理。

---

#### 35. `app/core/web_search.py` — 联网搜索

**重要度**：★★★

**职责**：调用 open-webSearch 本地 daemon 做联网搜索。

---

#### 36. `app/core/llm_health.py` — LLM 健康检查

**重要度**：★★★

**职责**：TCP 探测 DashScope 是否可达，决定是否切换本地 LLM。

---

#### 37. `app/tools/knowledge_tool.py` — 知识库检索工具

**重要度**：★★★

**职责**：封装 RAG 检索为 LangChain Tool，供 Agent 调用。

---

#### 38. `app/tools/mcp_loader.py` — MCP 工具加载

**重要度**：★★★

**职责**：从 MCP Server 加载工具，转换为 LangChain Tool。

---

#### 39. `app/tools/system_tool.py` — 系统信息工具

**重要度**：★★★

**职责**：本机 CPU/内存/磁盘信息查询。

---

#### 40. `app/tools/time_tool.py` — 时间工具

**重要度**：★★★

**职责**：获取当前时间。

---

### ★★ 辅助文件（了解存在即可）

---

#### 41. `app/schemas/aiops.py` — AIOps 数据模型

**重要度**：★★

**职责**：`DiagnosisRequest` + `EventType` 定义。

---

#### 42. `app/schemas/chat.py` — Chat 数据模型

**重要度**：★★

**职责**：RAG 聊天请求/响应模型。

---

#### 43. `app/schemas/common.py` — 通用数据模型

**重要度**：★★

**职责**：`ApiResponse` 统一响应格式。

---

#### 44. `app/schemas/document.py` — 文档数据模型

**重要度**：★★

**职责**：文档上传/删除请求模型。

---

#### 45. `app/main.py` — FastAPI 入口

**重要度**：★★

**职责**：启动顺序：日志 → 校验配置 → 连 Milvus → 加载 MCP → 注册路由 → 挂载前端。

---

#### 46. `app/exceptions.py` — 自定义异常

**重要度**：★★

**职责**：`AppException` 基类 + 错误码定义。

---

#### 47. `app/logging_config.py` — 日志配置

**重要度**：★★

**职责**：loguru 日志格式、文件轮转配置。

---

#### 48. `app/api/middleware.py` — 中间件

**重要度**：★★

**职责**：CORS、请求日志、耗时统计。

---

#### 49. `app/agents/subagents/runner.py` — 子 Agent 运行器

**重要度**：★★

**职责**：子 Agent 的执行框架（预留扩展）。

---

#### 50. `app/utils/splitter.py` — 文本分块

**重要度**：★★

**职责**：按字符数分块，支持重叠。

---

#### 51. `app/services/rag/retrieval.py` — RAG 检索服务

**重要度**：★★

**职责**：封装 Hybrid Search + Reranker 的完整检索流水线。

---

#### 52. `app/services/rag/memory.py` — Query 改写

**重要度**：★★

**职责**：用 LLM 把"这个怎么处理"改写成独立检索问题。

---

#### 53. `app/services/rag/utils.py` — RAG 工具函数

**重要度**：★★

**职责**：消息格式化、上下文拼接。

---

### ★ 外围文件（知道即可）

---

#### 54-58. `mcp_servers/*.py` — MCP 工具服务

**重要度**：★

**文件**：
- `system_server.py`：本机系统信息（psutil）
- `network_server.py`：网络诊断（ping/traceroute/dns）
- `docker_server.py`：Docker 容器管理
- `websearch_server.py`：联网搜索
- `winlog_server.py`：Windows 事件日志

**职责**：独立的 MCP Server 进程，通过 HTTP 提供工具调用接口。

---

#### 59. `scripts/ingest_kb_corpus.py` — 知识库导入脚本

**重要度**：★

**职责**：读取 `data/kb_corpus/` 下的文档，分块、embedding、存入 Milvus。

---

#### 60. `scripts/mock_alert.py` — 模拟告警脚本

**重要度**：★

**职责**：模拟 Alertmanager webhook 发送告警。

---

#### 61. `scripts/convert_prometheus_alerts.py` — Prometheus 告警转换

**重要度**：★

**职责**：把 Prometheus alert rules 转成测试用例。

---

## 六、简历项目描述建议

### 项目名称
Multi-Agent AIOps 智能运维诊断平台

### 技术栈
Python, FastAPI, LangGraph, LangChain, DashScope/Qwen, Milvus, Redis, MCP, Docker

### 项目描述（简历用）

> 设计并实现了一个面向 OnCall/SRE 场景的多智能体智能运维诊断平台。用户输入告警描述，系统通过 Skill Router 识别故障类型，加载对应的排查 Playbook，用 Planner 生成诊断计划，Executor 逐步调用 MCP 工具和 RAG 知识库收集证据，Replanner 评估是否需要继续或切换诊断方向，最终生成结构化报告。

### 核心亮点（简历用）

1. **Skill-first 架构**：用轻量 LLM 做故障分类，收敛上下文，Planner prompt tokens 下降 93.5%
2. **Hybrid RAG 检索**：BM25 + Vector + RRF 融合 + Cross-encoder Reranker，召回率提升 5-15%
3. **只读工具并行执行**：基于 ToolMeta 并发安全标记的智能切批策略，4.88x 加速
4. **三层权限防御**：Skill 白名单 + Mode 限制 + Guardrails 黑名单，fail-closed 设计
5. **多层降级策略**：LLM/RAG/MCP 每一层都有兜底，单点故障不阻塞诊断流程
6. **SSE 流式输出**：全程事件流推送，前端实时展示诊断进度

### 面试准备重点

1. **Skill Reroute 机制**：Replanner 如何判断方向不对？代码层如何校验 LLM 提议的合法性？
2. **Hybrid Search 细节**：为什么用 RRF 而不是加权分数？BM25 分词策略是什么？
3. **并行执行切批算法**：如何保证写工具的顺序安全？fail-isolation 怎么做的？
4. **Replanner 快路径**：什么条件下跳过 LLM？如何检测重复步骤？
5. **降级策略分层**：每一层的降级条件和降级行为是什么？










app/ — 核心代码
入口与配置
app/main.py ★★ | 职责：FastAPI 应用入口
启动顺序：初始化日志 → 校验配置 → 连 Milvus → 加载 MCP 工具 → 注册路由 → 挂载前端静态文件。使用 lifespan 钩子管理资源生命周期，yield 之前初始化，yield 之后清理。全局异常处理器把业务异常、校验异常、未知异常统一转成 ApiResponse 格式返回。

app/config.py ★★★★ | 职责：配置管理
使用 Pydantic Settings 从 .env 加载所有配置，自动做类型校验。关键配置组：LLM 模型选择、Milvus 连接、RAG 检索策略、MCP 工具地址、Agent 流程控制、并行执行参数。@lru_cache 单例模式，mcp_servers property 把扁平字段组装成嵌套字典。field_validator 做运行时校验。

app/exceptions.py ★★ | 职责：自定义异常
定义 AppException 基类，包含 status_code、code、message、detail 字段。各业务模块抛 AppException，全局异常处理器捕获后统一返回 ApiResponse.error 格式。错误码枚举集中管理。

app/logging_config.py ★★ | 职责：日志配置
配置 loguru 日志格式、级别、文件轮转。控制台输出带颜色，文件输出按天轮转保留 14 天。setup_logging() 在 main.py 最后调用。

agents/ — Agent 编排层（核心）
app/agents/state.py ★★★★★ | 职责：状态定义
定义 LangGraph 图的共享状态 PlanExecuteState（TypedDict）。关键字段：input（用户输入）、selected_skill（选中的 Skill）、plan（待执行步骤）、past_steps（已执行结果，operator.add 累加）、response（最终报告，非空触发 END）、pending_reroute（Skill 切换标记）、tried_skills（已试过 Skill 黑名单）。Plan 和 Act 是 Pydantic 模型用于 LLM 结构化输出。

app/agents/graph.py ★★★★★ | 职责：LangGraph 图编排
定义 4 个节点（skill_router → planner → executor → replanner）和跳转关系。两个条件边：route_after_skill（Router 之后，有 response → END，否则 → Planner）、should_end（Replanner 之后，四向路由：END / planner / executor / 强制终止）。pending_reroute 检测是 Skill Reroute 机制的核心。build_aiops_graph() 编译一次，所有请求复用。

app/agents/skill_router.py ★★★★★ | 职责：Skill 路由器
用 qwen-turbo（快模型）判断故障类型，从 SkillRegistry 选一个 Skill。返回 SkillChoice 结构化输出（is_oncall / skill_name / confidence / reason）。非 OnCall 输入直接生成拒绝消息 → END。双重兜底：LLM 失败 → 关键词规则匹配 → generic_oncall。_ONCALL_KEYWORDS 和 _OUT_OF_SCOPE_KEYWORDS 做规则匹配。

app/agents/planner.py ★★★★★ | 职责：计划生成
基于选定 Skill 的 Playbook 生成 2-3 步诊断计划。注入 skill_playbook 到 prompt，temperature=0 保证稳定性。用 with_structured_output(Plan) 强制 LLM 返回结构化 steps 列表。LLM 失败 → 返回 fallback 计划。pending_reroute=False 清除标记避免下轮误路由。

app/agents/executor.py ★★★★★ | 职责：步骤执行
执行 plan[0]，调工具收集信息。filter_tools_for_skill() 过滤工具（Skill 白名单 + 权限），run_parallel_agent() 执行（并行或串行）。结果追加到 past_steps。工具缓存避免重复创建。防死循环：iteration > max_steps → 强制中止。双模式：parallel（默认）/ serial（排错用）。

app/agents/replanner.py ★★★★★ | 职责：进度评估
最复杂的节点，三条出口：is_finished=true → 用 report_model 生成高质量报告 → END；should_reroute=true → _validate_reroute() 校验合法性 → 回 Planner；is_finished=false → 更新 plan → 回 Executor。快路径：Harness 判断剩余步骤足够 → 跳过 LLM。强制收敛：达到 max_steps 或检测到重复步骤 → 强制生成报告。

app/agents/stream_sink.py ★★★ | 职责：SSE 流式输出辅助
tool_runner 通过它把 token/工具调用事件推给 aiops_service。用 asyncio.Queue 实现跨协程通信。set_sink() 设置当前 context 的队列，emit() 往队列里推事件。set_step() 记录当前步号，让 emit 自动带 iteration。

app/agents/subagents/runner.py ★★ | 职责：子 Agent 运行器
子 Agent 的执行框架（预留扩展）。目前未在主流程中使用，为未来多 Agent 协作预留接口。

core/ — 基础设施层
app/core/llm.py ★★★★ | 职责：LLM 工厂
统一创建 ChatOpenAI 实例，屏蔽 DashScope/DeepSeek/Ollama 差异。自动路由：模型名以 deepseek 开头 → 走 DeepSeek API。本地降级：API Key 缺失 / 网络不可达 → 走 Ollama。thinking 模式：Qwen3 默认开 thinking，非流式时需关闭。不做 lru_cache：每次返回新实例（参数不同）。

app/core/llm_health.py ★★★ | 职责：LLM 健康检查
TCP 探测 DashScope 是否可达（443 端口），结果缓存 30 秒。is_primary_llm_available() 被 llm.py 调用，决定是否切换本地 LLM。探测失败不抛异常，只返回 False。

app/core/embedding.py ★★★ | 职责：Embedding 封装
DashScope text-embedding-v4 的封装，1024 维向量。get_embedding_model() 返回 Embedding 实例，供 vector_store 和知识库导入使用。

app/core/milvus.py ★★★ | 职责：Milvus 连接管理
Milvus 向量数据库的连接、Collection 管理。启动时 connect()，关闭时 disconnect()。has_collection() 检查 Collection 是否存在。Collection schema：id / text / source / embedding (1024 维)。

app/core/vector_store.py ★★★ | 职责：向量存储抽象
LangChain VectorStore 接口的 Milvus 实现。similarity_search_with_score() 返回 (文档, 相似度分数)。get_vector_store() 返回单例实例。

app/core/hybrid_retriever.py ★★★★★ | 职责：Hybrid RAG 检索
BM25（稀疏）+ Vector（稠密）+ RRF 融合检索。_tokenize() 中文按字切 + 英文按 token 切。RRF 公式：score(d) = Σ weight_i / (60 + rank_i(d))。BM25 索引纯内存，进程级单例，启动时从 Milvus 拉全量构建。降级：BM25 不可用 → 纯向量。

app/core/reranker.py ★★★★ | 职责：Cross-encoder 精排
用 DashScope gte-rerank-v2 对候选文档精排。向量检索（bi-encoder）把 query 和 doc 分别编码，reranker（cross-encoder）把 (query, doc) 一起送进模型，能捕捉精细语义。降级策略：API Key 缺失 / 网络超时 → 返回原始排序的前 top_n 项。

app/core/structured.py ★★★ | 职责：结构化输出辅助
封装 with_structured_output() 调用，统一错误处理。ainvoke_structured() 是异步版本，被 planner/replanner/skill_router 调用。处理 Pydantic schema 注入、JSON 解析失败等异常。

app/core/mcp_client.py ★★★ | 职责：MCP 客户端管理
管理多个 MCP Server 的连接（system / network / docker / websearch / winlog）。connect() 从 config.mcp_servers 加载所有 Server，转为 LangChain Tool。close() 断开所有连接。fail_silently=True 时连接失败只 warning 不抛异常。

app/core/web_search.py ★★★ | 职责：联网搜索
调用 open-webSearch 本地 daemon 做联网搜索。支持 bing / baidu / duckduckgo 等搜索引擎。返回搜索结果列表，供 knowledge_tool 或 Agent 直接使用。

runtime/ — 运行时控制面
app/runtime/agent_harness.py ★★★★★ | 职责：Agent 控制面
集中管理 prompt 模板、模型选择、快路径判断、预算检查。模型分层：Router/Planner 用快模型，Report 用强模型。所有 prompt 集中定义（_SKILL_ROUTER_SYSTEM / _PLANNER_SYSTEM / _EXECUTOR_SYSTEM / _REPLANNER_SYSTEM / _REPORT_SYSTEM）。evaluate_replanner_pre_llm() 实现快路径跳过。evaluate_budget() 检查 token/时间预算。

app/runtime/tool_runner.py ★★★★★ | 职责：并行 ReAct 执行器
替代 LangChain 默认串行执行器。partition_tool_calls() 把 tool_calls 切成批：相邻 safe tools 合一批 asyncio.gather()，写工具自动切批串行。_safe_invoke_tool() 异常隔离 + 结果截断。run_parallel_agent() 是主入口，ReAct 循环 + 并行执行。max_iters 防 LLM 死循环。

app/runtime/permissions.py ★★★★★ | 职责：三层权限防御
Layer 0：Skill 白名单（硬墙），只读工具豁免。Layer 1：Mode 限制，READ_ONLY 模式拒绝写工具。Layer 2：Guardrails 黑名单，高危工具默认拦截。evaluate_permission() 返回 PermissionDecision（behavior + reason_type）。fail-closed：未登记工具默认保守处理。

app/runtime/tool_filter.py ★★★★ | 职责：工具过滤
把全量工具收窄成"当前 Skill 在当前 Mode 下能用的工具"。filter_tools_for_skill() 流程：Skill 白名单 + 只读工具自动纳入 → 三层权限决策 → allow + ask 暴露给 LLM，deny 不暴露。HIGH_RISK_TOOLS 和 NOTIFICATION_TOOLS 是静态黑名单。

app/runtime/transitions.py ★★★ | 职责：节点转换记录
记录每个节点的转换原因（可观测性）。常量：ROUTER_OK / PLANNER_OK / EXECUTOR_OK / REPLANNER_CONTINUE 等。make_transition() 生成带时间戳的转换记录，写入 state.transition_history。

tools/ — 工具层
app/tools/meta.py ★★★★ | 职责：工具元数据注册中心
每个工具有安全语义和性能语义：read_only / concurrency_safe / destructive / side_effect / risk_level / max_result_chars。TOOL_META 字典注册所有工具。get_meta() 查询工具元数据，未登记的工具返回保守默认值（fail-closed）。effective_read_only() 考虑参数动态判断。

app/tools/mcp_loader.py ★★★ | 职责：MCP 工具加载
从 MCP Server 加载工具，转换为 LangChain Tool。get_all_tools() 合并 MCP 工具 + 本地工具（knowledge_tool / system_tool / time_tool）。工具列表缓存，避免重复加载。

app/tools/knowledge_tool.py ★★★ | 职责：知识库检索工具
封装 RAG 检索为 LangChain Tool，供 Agent 调用。调用 hybrid_retriever + reranker 的完整检索流水线。返回 top-k 文档内容 + 来源引用。

app/tools/system_tool.py ★★★ | 职责：系统信息工具
本机 CPU / 内存 / 磁盘信息查询，基于 psutil。get_local_cpu_memory / get_local_disk_usage 等工具函数。只读、并发安全。

app/tools/time_tool.py ★★★ | 职责：时间工具
获取当前时间，格式化为人类可读字符串。只读、并发安全。

skills/ — Skill 体系
app/skills/models.py ★★★ | 职责：Skill 数据模型
SkillDefinition 数据类：name / display_name / description / triggers / allowed_tools / risk_level / playbook。to_router_card() 生成给 Router LLM 看的卡片文本。

app/skills/loader.py ★★★★ | 职责：SKILL.md 解析器
解析 YAML frontmatter + Markdown body 的 Skill 定义文件。_parse_frontmatter() 提取元数据，剩余部分作为 playbook。scan_definitions() 扫描 definitions/ 目录下所有 SKILL.md。

app/skills/registry.py ★★★★ | 职责：Skill 注册表
进程级单例，启动时扫描 definitions/ 目录。强制要求 generic_oncall 兜底 Skill 存在。to_router_menu() 生成给 Router LLM 看的菜单。get_or_generic() 找不到时回退到 generic_oncall。

app/skills/definitions/ ★★★★ | 职责：Skill 定义目录
每个子目录是一个 Skill，包含 SKILL.md 文件。已有 Skill：host_resource_diagnosis（主机资源）、network_diagnosis（网络）、container_diagnosis（容器）、generic_oncall（兜底）。

services/ — 业务服务层
app/services/aiops_service.py ★★★★ | 职责：诊断服务编排
把 LangGraph 的 astream 输出包装成统一 SSE 事件。模块级单例 _graph（图编译一次复用）。并发控制 _agent_semaphore（最多 2 个诊断同时跑）。双通道事件：graph 节点事件 + tool_runner 的 token 事件合并。预算检查：结束后检查 token/时间是否超限。

app/services/rag_service.py ★★★ | 职责：RAG 聊天服务
query 改写 → 知识库检索 → LLM 流式生成 → 写入会话记忆。SSE 事件：progress → thinking（推理链）→ token → stats。query 改写：用 LLM 把"这个怎么处理"改写成独立检索问题。降级：检索失败时返回降级上下文。

app/services/chat_memory.py ★★★ | 职责：会话记忆
基于 Redis 的多轮对话记忆。append_message() 追加消息，load_session() 加载最近 N 轮，set_summary() / get_summary() 长会话摘要。TTL 默认 7 天。

app/services/document_service.py ★★★ | 职责：文档服务
文档的上传、分块、embedding、存储到 Milvus。上传后可选重建 BM25 索引。删除时从 Milvus 删除对应 chunks。

app/services/rag/retrieval.py ★★ | 职责：RAG 检索服务
封装 Hybrid Search + Reranker 的完整检索流水线。advanced_search() 是主入口，被 knowledge_tool 和 rag_service 调用。

app/services/rag/memory.py ★★ | 职责：Query 改写
用 LLM 把多轮对话中的指代性问题改写成独立检索问题。rewrite_query() 被 rag_service 调用。

app/services/rag/utils.py ★★ | 职责：RAG 工具函数
消息格式化、上下文拼接、来源引用提取。

api/ — API 层
app/api/v1/aiops.py ★★★ | 职责：诊断 API
POST /aiops/diagnose，返回 SSE 事件流。接收 DiagnosisRequest（session_id + query），调 aiops_service.stream_diagnose()。异常被 catch 后转成 error 事件，不会断开连接。

app/api/v1/chat.py ★★★ | 职责：RAG 聊天 API
POST /chat，SSE 流式输出 RAG 聊天结果。接收 ChatRequest（session_id + query），调 rag_service.stream_chat()。

app/api/v1/webhook.py ★★★ | 职责：Alertmanager Webhook
POST /webhook/alertmanager，接收 Alertmanager 告警 webhook，解析后触发诊断。

app/api/v1/documents.py ★★★ | 职责：文档管理 API
POST /documents/upload（上传）、DELETE /documents/{id}（删除）、GET /documents（列表）。

app/api/v1/skills.py ★★★ | 职责：Skill 列表 API
GET /skills，返回所有已注册的 Skill 列表（name / display_name / description / triggers）。

app/api/v1/health.py ★★★ | 职责：健康检查
GET /health，返回服务状态（Milvus 连接、MCP 工具加载情况）。

app/api/middleware.py ★★ | 职责：中间件
CORS 配置、请求日志、耗时统计。setup_middlewares() 在 main.py 中调用。

schemas/ — 数据模型
app/schemas/aiops.py ★★ | 职责：AIOps 数据模型
DiagnosisRequest（session_id + query）、EventType（事件类型枚举）、DiagnosisEvent（SSE 事件 schema）。

app/schemas/chat.py ★★ | 职责：Chat 数据模型
ChatRequest（session_id + query）、ChatEvent（SSE 事件 schema）。

app/schemas/common.py ★★ | 职责：通用数据模型
ApiResponse 统一响应格式（code / message / data / detail）。success() 和 error() 工厂方法。

app/schemas/document.py ★★ | 职责：文档数据模型
DocumentUploadRequest / DocumentDeleteRequest / DocumentListResponse。

utils/ — 工具函数
app/utils/splitter.py ★★ | 职责：文本分块
按字符数分块，支持重叠。split_text() 返回分块列表。被 document_service 调用。

mcp_servers/ — MCP 工具服务
mcp_servers/system_server.py ★ | 职责：本机系统信息 MCP Server
基于 psutil 提供 CPU / 内存 / 磁盘 / 进程查询工具。独立进程运行，通过 HTTP 提供 MCP 接口。

mcp_servers/network_server.py ★ | 职责：网络诊断 MCP Server
提供 ping / traceroute / dns 查询 / 端口扫描等网络诊断工具。

mcp_servers/docker_server.py ★ | 职责：Docker 管理 MCP Server
提供容器列表 / 日志 / 重启 / 停止等 Docker 管理工具。

mcp_servers/websearch_server.py ★ | 职责：联网搜索 MCP Server
调用 open-webSearch 提供联网搜索能力。

mcp_servers/winlog_server.py ★ | 职责：Windows 事件日志 MCP Server
提供 Windows 事件日志查询工具。

scripts/ — 脚本工具
scripts/ingest_kb_corpus.py ★ | 职责：知识库导入脚本
读取 data/kb_corpus/ 下的文档，分块、embedding、存入 Milvus。--reset 参数清空重建。

scripts/mock_alert.py ★ | 职责：模拟告警脚本
模拟 Alertmanager webhook 发送告警，支持 redis / cpu / network 等场景。

scripts/convert_prometheus_alerts.py ★ | 职责：Prometheus 告警转换
把 Prometheus alert rules 转成测试用例。

frontend/ — 前端
frontend/index.html ★ | 职责：诊断监控面板
HTML + TailwindCSS + Vanilla JS 的轻量 SSE 监控面板。实时展示诊断进度、工具调用、token 统计。