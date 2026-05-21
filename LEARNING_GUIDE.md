# Multi-Agent AIOps Platform — 学习手册

> 面向 OnCall / SRE 场景的多智能体智能运维诊断平台。
> 输入一条告警或故障描述，系统自动选择诊断策略、调用知识库和实时工具、输出结构化诊断报告。

---

## 目录

- [一、项目全景](#一项目全景)
- [二、技术栈速查](#二技术栈速查)
- [三、核心架构：Skill-first + Plan-Execute-Replan](#三核心架构skill-first--plan-execute-replan)
- [四、模块逐个击破](#四模块逐个击破)
  - [4.1 入口与配置层](#41-入口与配置层)
  - [4.2 Agent 编排层（核心）](#42-agent-编排层核心)
  - [4.3 RAG 检索层](#43-rag-检索层)
  - [4.4 MCP 工具层](#44-mcp-工具层)
  - [4.5 Skill 体系](#45-skill-体系)
  - [4.6 Runtime 控制面](#46-runtime-控制面)
  - [4.7 API 与前端](#47-api-与前端)
- [五、一条请求的完整生命周期](#五一条请求的完整生命周期)
- [六、关键设计决策详解](#六关键设计决策详解)
- [七、面试问答手册](#七面试问答手册)
- [八、动手实验指南](#八动手实验指南)
- [九、项目目录结构](#九项目目录结构)

---

## 一、项目全景

```
用户输入 "Redis 实例 redis-master-01 内存使用率 98%"
        │
        ▼
   ┌─────────────┐
   │  FastAPI     │  接收请求, 返回 SSE 事件流
   └──────┬──────┘
          ▼
   ┌─────────────┐
   │Skill Router  │  LLM 语义识别 → 选择 "内存诊断" Skill
   └──────┬──────┘
          ▼
   ┌─────────────┐
   │  Planner     │  基于 Skill Playbook 生成 2-3 步诊断计划
   └──────┬──────┘
          ▼
   ┌─────────────┐
   │  Executor    │  逐步执行: 调 MCP 工具查系统状态 + 查 RAG 知识库
   └──────┬──────┘
          ▼
   ┌─────────────┐
   │  Replanner   │  评估证据是否充足 → 继续 / 收尾出报告
   └──────┬──────┘
          ▼
   ┌─────────────┐
   │  Report      │  生成 5 段式 Markdown 诊断报告
   └─────────────┘
```

**一句话总结**：先选 Skill 收敛上下文，再规划，再执行，再复盘，最后出报告。

---

## 二、技术栈速查

| 层 | 技术 | 作用 |
|---|---|---|
| Web 框架 | FastAPI + Uvicorn | 异步 HTTP + SSE 流式 |
| Agent 编排 | LangGraph + LangChain | 状态图 + 工具绑定 |
| LLM | DashScope / Qwen（兼容 DeepSeek） | 生成 + 推理 |
| Embedding | DashScope `text-embedding-v4` | 文本向量化 (1024 维) |
| 向量数据库 | Milvus | 向量存储 + ANN 检索 |
| 稀疏检索 | rank_bm25 | BM25 关键词匹配 |
| 重排序 | DashScope `gte-rerank-v2` | Cross-encoder 精排 |
| 会话记忆 | Redis（可选） | 多轮对话历史 |
| 工具协议 | MCP / FastMCP | 远程工具服务接入 |
| 前端 | HTML + TailwindCSS + Vanilla JS | 轻量 SSE 监控面板 |

---

## 三、核心架构：Skill-first + Plan-Execute-Replan

### 3.1 为什么需要 Skill-first？

**问题**：如果直接把所有 SOP、所有工具、所有告警规则一次性塞给 Planner LLM：
- prompt 太长（工具 catalog 就几千 token）
- 工具选择噪声大（20 个工具里只有 3 个相关）
- 诊断步骤不可控（LLM 可能跳步或乱序）

**解决**：先让一个轻量 LLM（Skill Router）判断故障类型，只加载该类型对应的：
- **Playbook**：标准排查 SOP（几段 Markdown）
- **工具白名单**：只暴露相关工具
- **风险等级**：决定是否需要人工确认

**效果**：Planner prompt tokens 从 9098 降到 575（下降 93.5%）。

### 3.2 Plan-Execute-Replan 模式

这是 LangGraph 社区的标准 Agent 模式，本项目做了三个增强：

```
Planner → Executor → Replanner ─┐
                ▲               │
                └───────────────┘  (循环)
                      │
                      ▼ (证据充足)
                    Report
```

| 阶段 | 做什么 | 增强点 |
|---|---|---|
| **Planner** | 基于 Playbook 生成 2-3 步计划 | 结构化输出 `Plan(steps: List[str])` |
| **Executor** | 执行 plan[0]，调工具 | 只读工具并行执行（4.88x 加速） |
| **Replanner** | 评估进度，决定下一步 | 快路径跳过 + Skill reroute + 强制收敛 |

### 3.3 Skill Reroute（高级特性）

Replanner 发现当前 Skill 方向不对时，可以提议切换到另一个 Skill：

```
Replanner: "查 CPU 正常，但发现 Redis 内存 98%"
  → should_reroute=true, new_skill="redis_diagnosis"
  → 清空旧计划，回 Planner 重新规划
```

**安全机制**：
- 最大 reroute 次数限制（默认 1 次）
- 需要积累足够步骤才允许切换（默认 2 步）
- tried_skills 黑名单防止循环
- 代码层校验 LLM 提议的合法性

---

## 四、模块逐个击破

### 4.1 入口与配置层

#### `app/main.py` — FastAPI 应用入口

启动顺序：
1. 初始化日志（loguru）
2. 校验配置（DashScope API Key 必须存在）
3. 连接 Milvus（向量数据库，启动失败则退出）
4. 加载 MCP 工具（可选，失败仅 warning）
5. 注册路由 + 挂载前端静态文件

```python
# 关键生命周期
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.validate_runtime()        # 校验 API Key
    milvus_manager.connect()           # 连 Milvus（必需）
    await mcp_client_manager.connect() # 加载 MCP 工具（可选）
    yield
    await mcp_client_manager.close()
    milvus_manager.disconnect()
```

**学习要点**：FastAPI lifespan 钩子管理资源生命周期。

#### `app/config.py` — Pydantic Settings 配置管理

所有配置通过 `.env` 文件加载，Pydantic 自动做类型校验。关键配置组：

| 配置组 | 示例字段 | 作用 |
|---|---|---|
| LLM | `dashscope_chat_model`, `dashscope_router_model` | 模型选择 |
| Milvus | `milvus_host`, `milvus_collection` | 向量库连接 |
| RAG | `rag_top_k`, `rag_hybrid_enabled`, `rag_rerank_enabled` | 检索策略 |
| MCP | `mcp_system_url`, `mcp_network_url` | 工具服务地址 |
| Agent | `agent_max_steps`, `agent_max_reroutes` | 流程控制 |

**学习要点**：
- `@lru_cache` 单例模式
- Pydantic `field_validator` 做运行时校验
- `case_sensitive=False` 让环境变量大小写不敏感

---

### 4.2 Agent 编排层（核心）

这是项目最核心的部分，理解了这层就理解了整个项目。

#### `app/agents/state.py` — 状态定义

```python
class PlanExecuteState(TypedDict, total=False):
    input: str                    # 用户原始输入（不变）
    selected_skill: str           # Router 选中的 Skill 名
    plan: List[str]               # 待执行的步骤列表
    past_steps: Annotated[List[Tuple[str, str]], operator.add]  # 已执行的 (步骤, 结果)
    response: str                 # 最终报告（非空时触发 END）
    iteration: int                # 当前已执行步数
    pending_reroute: bool         # 是否需要切换 Skill
    reroute_count: int            # 已 reroute 次数
    tried_skills: Annotated[List[TriedSkill], operator.add]  # 已试过的 Skill
    transition_history: Annotated[List[StateTransition], operator.add]  # 节点转换记录
```

**学习要点**：
- `TypedDict` 是 LangGraph 状态的标准写法
- `Annotated[..., operator.add]` 表示"累加"而非"覆盖"
- `past_steps` 用累加是因为每步都要追加，不能覆盖之前的

#### `app/agents/graph.py` — 图编排

```python
def build_aiops_graph():
    workflow = StateGraph(PlanExecuteState)

    # 4 个节点
    workflow.add_node("skill_router", skill_router_node)
    workflow.add_node("planner", plan_node)
    workflow.add_node("executor", execute_node)
    workflow.add_node("replanner", replan_node)

    # 边
    workflow.add_edge(START, "skill_router")
    workflow.add_conditional_edges("skill_router", route_after_skill, ...)  # Router → Planner 或 END
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "replanner")
    workflow.add_conditional_edges("replanner", should_end, ...)  # Replanner → Executor/Planner/END

    return workflow.compile()
```

**学习要点**：
- `StateGraph` 是 LangGraph 的核心，定义节点和边
- `conditional_edges` 实现动态路由（根据状态决定下一步去哪）
- `compile()` 生成可执行的图

#### `app/agents/skill_router.py` — Skill 路由器

工作流程：
1. 检查 SkillRegistry 是否有可用 Skill
2. 调用 LLM（qwen-turbo，快模型）做结构化输出
3. LLM 返回 `SkillChoice(is_oncall, skill_name, confidence, reason)`
4. 如果 LLM 失败，用关键词规则兜底
5. 如果判断非 OnCall，直接返回拒绝消息

**学习要点**：
- 结构化输出 `with_structured_output(SkillChoice)` 强制 LLM 返回 JSON
- 双重兜底：LLM 失败 → 关键词规则 → generic_oncall
- `_ONCALL_KEYWORDS` 和 `_OUT_OF_SCOPE_KEYWORDS` 做规则匹配

#### `app/agents/planner.py` — 计划生成

```python
async def plan_node(state: PlanExecuteState) -> PlanExecuteState:
    skill = registry.get_or_generic(state["selected_skill"])
    llm = get_chat_llm(model=harness.planner_model(), temperature=0)
    messages = harness.build_planner_messages(
        user_input=state["input"],
        skill_display_name=skill.display_name,
        skill_playbook=skill.playbook,  # 注入 Skill 的 SOP
    )
    plan = await ainvoke_structured(llm=llm, schema_cls=Plan, messages=messages)
    return {"plan": plan.steps, "iteration": 0}
```

**学习要点**：
- `temperature=0` 保证计划稳定性
- Skill 的 Playbook 注入到 prompt，让 LLM 在 SOP 基础上生成具体步骤
- `ainvoke_structured` 是封装的结构化输出调用

#### `app/agents/executor.py` — 步骤执行

```python
async def execute_node(state: PlanExecuteState) -> PlanExecuteState:
    current_step = plan[0]  # 只执行第一步
    # 过滤工具：按 Skill 白名单 + 权限模式
    tools, decisions = filter_tools_for_skill(selected_skill, get_all_tools(), mode=perm_mode)
    # 并行执行（只读工具）或串行执行（写工具）
    result = await run_parallel_agent(llm, tools, system_prompt, inputs)
    return {"past_steps": [(current_step, answer)], "iteration": iteration + 1}
```

**学习要点**：
- 每次只执行 `plan[0]`，执行完后 plan 更新（去掉已完成的步骤）
- 工具经过三层过滤：Skill 白名单 → 权限模式 → Guardrails 黑名单
- 只读工具并行执行，写工具串行执行

#### `app/agents/replanner.py` — 进度评估

Replanner 是最复杂的节点，有三个出口：

```
Replanner
  ├── is_finished=true  → 生成报告 → END
  ├── should_reroute=true → 切换 Skill → Planner
  └── is_finished=false → 继续执行 → Executor
```

**学习要点**：
- Harness 快路径：如果剩余步骤多且上一步没失败，跳过 LLM 直接继续
- 强制收敛：达到最大步数或检测到重复步骤时，强制生成报告
- `_synthesize_final_report`：用更强的模型（qwen-max）重写高质量报告

---

### 4.3 RAG 检索层

#### 检索流水线

```
用户 query
    │
    ├──▶ BM25 (稀疏)  ──┐
    │                     ├── RRF 融合 ──▶ top-20 候选
    └──▶ Vector (稠密) ──┘
                              │
                              ▼
                        Reranker (cross-encoder)
                              │
                              ▼
                         top-3 送 LLM
```

#### `app/core/hybrid_retriever.py` — BM25 + Vector + RRF

**为什么要 Hybrid Search？**

纯向量检索的两个失手场景：
1. **精确 token 匹配丢失**：`ERR_CONN_REFUSED` 这种错误码，向量编码会"揉"进语义空间，不如 BM25 精确
2. **罕见长尾词**：内部组件名 `oncall-dispatcher`，embedding 质量差，BM25 见字如面

**为什么用 RRF 而不是加权分数？**

- BM25 分数无上界（可能 5.0 也可能 50.0），向量 cosine 是 [-1, 1]，量纲不同
- RRF 只用"排名"不看绝对分数：`score = Σ 1/(k + rank_i)`，天然融合多路

**为什么中文不用 jieba 分词？**

- BM25 的核心价值是捕获英文/数字/错误码这些精确 token
- 中文语义已经由向量检索覆盖
- 省掉 jieba 依赖，启动更轻

**学习要点**：
- `_tokenize()` 中文按字切 + 英文按 token 切
- `BM25Okapi` 是纯 Python 实现，索引在内存中
- RRF 融合公式：`score = Σ 1/(k + rank_i)`，k=60 是经典值

#### `app/core/reranker.py` — Cross-encoder 精排

**为什么需要 Reranker？**

向量检索（bi-encoder）把 query 和 doc 分别编码，从未在同一个上下文中交互：
- "Redis 内存占用高" vs "Redis 内存泄漏排查" 向量很接近，但问的是不同事
- Reranker（cross-encoder）把 (query, doc) 一起送进模型，能捕捉精细语义

**降级策略**：API Key 缺失 / 网络超时 / 响应异常 → 返回原始排序的前 top_n 项

**学习要点**：
- 为什么选 DashScope gte-rerank-v2：复用已有 API Key，不引入新依赖
- 典型流水线：Hybrid top-20 → Rerank → top-3 → LLM

#### `app/core/milvus.py` — 向量数据库连接

Milvus 是开源向量数据库，本项目用它存储文档 chunks 的 embedding 向量。

**学习要点**：
- Collection schema：`id`, `text`, `source`, `embedding` (1024 维)
- `similarity_search_with_score` 返回 (文档, 相似度分数)
- 连接管理：启动时 connect，关闭时 disconnect

#### `app/services/rag_service.py` — RAG 聊天服务

简化后的流程：
```
query 改写（可选）→ 知识库检索 → LLM 流式生成 → 写入会话记忆
```

**学习要点**：
- SSE 事件流：`progress`（阶段提示）→ `token`（LLM 输出）→ `stats`（统计）
- query 改写：用 LLM 把"这个怎么处理"改写成独立检索问题
- 降级：检索失败时返回降级上下文，不阻塞用户

---

### 4.4 MCP 工具层

#### 什么是 MCP？

MCP（Model Context Protocol）是 Anthropic 提出的工具协议标准。本项目用它接入远程工具服务：

```
Agent ←── MCP Client ←── HTTP ←── MCP Server (system/winlog/network/docker)
```

#### `app/tools/meta.py` — 工具元数据注册中心

每个工具有安全语义和性能语义：

```python
class ToolMeta(BaseModel):
    read_only: bool          # 是否只读
    concurrency_safe: bool   # 是否可并发
    destructive: bool        # 是否破坏性
    side_effect: SideEffect  # 副作用类别
    risk_level: RiskLevel    # 风险等级
    max_result_chars: int    # 结果截断阈值
```

**设计原则（fail-closed）**：
- 未登记的工具默认：不可并发 + 非只读 + 有副作用
- 新增工具必须在 TOOL_META 里登记

**学习要点**：
- fail-closed 设计：未知工具默认保守处理
- `max_result_chars` 防止 20KB 日志撑爆 LLM 上下文

#### `app/runtime/tool_runner.py` — 并行 ReAct 执行器

替代 LangChain 默认的串行执行器：

```python
# 一次 LLM round 可能产生多个 tool_calls
# 用 ToolMeta.concurrency_safe 切批：
#   [read, read, read] → 并行 gather()
#   [read, write, read] → [read] 并行, [write] 串行, [read] 并行
```

**学习要点**：
- 切批策略：相邻的 `concurrency_safe=True` 合一批
- fail-isolation：同批一个工具失败不影响兄弟
- `max_iters` 防止 LLM 死循环调用工具

#### `app/runtime/permissions.py` — 三层权限防御

```
Layer 0: Skill 白名单（硬墙）—— 不在 allowed_tools 里 → deny
Layer 1: Mode 限制 —— READ_ONLY 模式拒绝写工具
Layer 2: Guardrails 黑名单 —— 高危工具默认拦截
```

**学习要点**：
- 只读工具豁免 Skill 白名单（诊断时经常漏配查询工具）
- `PermissionDecision` 包含 `behavior` + `reason_type`，可解释

#### `app/runtime/tool_filter.py` — 工具过滤

把全量工具收窄成"当前 Skill 在当前 Mode 下能用的工具"：

```python
def filter_tools_for_skill(selected_skill_name, tools, *, mode):
    # 1. Skill 白名单 + 只读工具自动纳入
    # 2. 三层权限决策
    # 3. allow + ask 暴露给 LLM, deny 不暴露
    return visible_tools, decisions
```

---

### 4.5 Skill 体系

#### Skill 定义格式

每个 Skill 是一个目录 + `SKILL.md` 文件：

```markdown
---
name: host_resource_diagnosis
display_name: 主机资源诊断 (CPU/内存/磁盘)
description: 主机/容器 CPU 高、内存高/OOM、磁盘满等资源类故障
triggers: [cpu 高, 内存高, 磁盘满, oom]
allowed_tools: [get_local_cpu_memory, get_local_disk_usage, list_top_processes]
risk_level: low
---

# CPU 高使用率排查
## 适用场景
...
## 推荐排查步骤
1. ...
```

**学习要点**：
- YAML frontmatter 定义元数据，Markdown body 是 Playbook
- `triggers` 给 Router LLM 提示，不做硬匹配
- `allowed_tools` 是工具白名单，Executor 只能调用这些工具

#### `app/skills/registry.py` — Skill 注册表

```python
@lru_cache(maxsize=1)
def get_skill_registry() -> SkillRegistry:
    skills = _scan_definitions(_DEFINITIONS_DIR)  # 启动时扫描
    return SkillRegistry(skills)
```

**学习要点**：
- 进程级单例，启动时加载一次
- 强制要求 `generic_oncall` 兜底 Skill 存在
- `to_router_menu()` 生成给 Router LLM 看的菜单

---

### 4.6 Runtime 控制面

#### `app/runtime/agent_harness.py` — AgentHarness

集中管理 prompt 模板、模型选择、快路径判断和预算检查。

**核心职责**：

| 职责 | 方法 | 说明 |
|---|---|---|
| 模型选择 | `get_model(stage)` | Router/Planner 用快模型，Report 用强模型 |
| Prompt 模块级常量 | `_PLANNER_SYSTEM` 等 | 所有 prompt 集中定义 |
| 快路径判断 | `evaluate_replanner_pre_llm()` | 步骤够多且没失败 → 跳过 Replanner LLM |
| 预算检查 | `evaluate_budget()` | token/耗时超限 → 告警或中止 |
| 降级 | `rag_fallback()` | 检索失败 → 返回降级上下文 |

**学习要点**：
- 模型分层：Router 用 qwen-turbo（快），Report 用 qwen-max（强）
- 快路径优化：避免每步都调 Replanner LLM，减少 60-80% 延迟
- 预算控制：token 和时间都有硬上限

---

### 4.7 API 与前端

#### `app/api/v1/aiops.py` — 诊断接口

```python
@router.post("/diagnose")
async def aiops_diagnose(req: DiagnosisRequest) -> EventSourceResponse:
    # 返回 SSE 事件流
    async def event_generator():
        async for sse_event in aiops_service.stream_diagnose(req.query):
            yield {"event": "message", "data": json.dumps(sse_event)}
    return EventSourceResponse(event_generator())
```

**SSE 事件类型**：
| 事件 | 含义 |
|---|---|
| `start` | 流程启动 |
| `plan` | Planner 完成，给出诊断步骤 |
| `step_start` | Executor 开始执行某步 |
| `step_complete` | Executor 完成某步，含工具调用结果 |
| `replan` | Replanner 调整计划 |
| `report` | 最终诊断报告 |
| `complete` | 流程结束 |

#### `app/api/v1/chat.py` — RAG 聊天接口

SSE 流式输出：`progress` → `thinking`（推理链）→ `token` → `stats`

#### `app/services/chat_memory.py` — 会话记忆

基于 Redis 的多轮对话记忆：
- `append_message()` 追加消息
- `load_session()` 加载最近 N 轮
- `set_summary()` / `get_summary()` 长会话摘要

---

## 五、一条请求的完整生命周期

以 "Redis 实例 redis-master-01 内存使用率 98%" 为例：

```
1. POST /api/v1/aiops/diagnose
   └─ aiops_service.stream_diagnose("Redis 实例 redis-master-01 内存使用率 98%")

2. Skill Router (qwen-turbo, ~1s)
   └─ LLM 判断: is_oncall=true, skill_name="memory_high_usage", confidence=0.95
   └─ SSE: {"type": "skill_selected", "skill": "memory_high_usage"}

3. Planner (qwen-turbo, ~2s)
   └─ 注入 memory_high_usage 的 Playbook
   └─ LLM 生成计划:
      Step 1: 查询 Redis 实例内存使用详情和连接状态
      Step 2: 查询知识库中 Redis 内存过高的处理 SOP
      Step 3: 汇总诊断结论, 输出根因 + 处置建议
   └─ SSE: {"type": "plan", "steps": [...]}

4. Executor 第 1 步 (~3s)
   └─ 工具过滤: memory_high_usage 允许的工具 + 只读工具
   └─ 并行调用: search_knowledge_base("Redis 内存过高") + get_redis_info()
   └─ SSE: {"type": "step_complete", "iteration": 1, "result": "..."}

5. Replanner (qwen-turbo, ~1s)
   └─ Harness 快路径: 剩余 2 步 >= 阈值 2, 上一步未失败 → 跳过 LLM
   └─ 直接进入下一步

6. Executor 第 2 步 (~2s)
   └─ 调用 search_knowledge_base("Redis 内存使用率过高 处理")
   └─ SSE: {"type": "step_complete", "iteration": 2}

7. Replanner (这次调 LLM, 因为剩余步数 < 阈值)
   └─ LLM 判断: is_finished=true
   └─ 用 qwen-max 合成最终报告
   └─ SSE: {"type": "report", "report": "# 故障诊断报告\n..."}

8. SSE: {"type": "complete"}
```

---

## 六、关键设计决策详解

### 6.1 为什么用 LangGraph 而不是自己写循环？

| 自己写循环 | LangGraph |
|---|---|
| 状态管理散落在各处 | 统一 `StateGraph` + `TypedDict` |
| 条件分支要手写 if-else | `conditional_edges` 声明式 |
| 循环控制容易出 bug | 图结构天然支持循环 |
| 难以可视化 | 可以导出为 Mermaid 图 |
| 不可检查点 | 支持 checkpoint（本项目未用） |

### 6.2 为什么结构化输出用 Pydantic？

```python
class Plan(BaseModel):
    steps: List[str] = Field(..., description="4-6 步计划")

# LLM 被强制返回符合 schema 的 JSON
plan = await llm.with_structured_output(Plan).ainvoke(messages)
```

**好处**：
- 不用手动解析 JSON 字符串
- Pydantic 自动校验类型和约束
- 字段的 `description` 会注入到 LLM 的 system prompt

### 6.3 为什么只读工具要并行？

```
串行: [查 CPU 1s] → [查内存 1s] → [查磁盘 1s] → [查知识库 1s] = 4s
并行: [查 CPU, 查内存, 查磁盘, 查知识库] 同时执行 = 1s
```

**安全保证**：只有 `ToolMeta.concurrency_safe=True` 的工具才会并行，写工具自动切批串行。

### 6.4 降级策略分层

| 层 | 降级条件 | 降级行为 |
|---|---|---|
| RAG 检索 | Milvus 不可达 | 返回降级上下文，LLM 用通用知识回答 |
| Reranker | DashScope API 超时 | 返回原始排序的 top_n |
| BM25 | rank_bm25 未安装 | 退化为纯向量检索 |
| LLM | DashScope 不可达 | 可选切换本地 Ollama |
| MCP 工具 | 工具服务不可用 | 返回错误信息，继续下一步 |

---

## 七、面试问答手册

### Q1: 介绍一下这个项目？

> 这是一个面向 OnCall / SRE 场景的多智能体诊断平台。用户输入告警描述，系统通过 Skill Router 识别故障类型，加载对应的排查 Playbook，然后用 Planner 生成诊断计划，Executor 逐步调用 MCP 工具和 RAG 知识库收集证据，Replanner 评估是否需要继续或切换诊断方向，最终生成结构化报告。整个过程通过 SSE 实时推送到前端。

### Q2: 为什么用 Skill-first 而不是直接把所有 SOP 塞给 LLM？

> 三个原因：
> 1. **Token 效率**：全量 SOP 有 9000+ token，Skill 收敛后 Planner prompt 只需 575 token（下降 93.5%）
> 2. **工具噪声**：20 个工具里只有 3 个相关，全量暴露会导致 LLM 误选
> 3. **可控性**：每个 Skill 的 Playbook 定义了标准排查步骤，避免 LLM 跳步

### Q3: Hybrid Search 是怎么做的？

> BM25（稀疏）和 Vector（稠密）各取 top-20 候选，用 RRF（Reciprocal Rank Fusion）融合排名，再送进 Reranker（cross-encoder）精排取 top-3。
>
> BM25 负责精确 token 匹配（错误码、服务名），Vector 负责语义泛化。RRF 只用排名不看分数，天然解决量纲不一致问题。

### Q4: 工具并行执行是怎么实现的？

> 一次 LLM 调用可能产生多个 tool_calls。我用 `ToolMeta.concurrency_safe` 标记哪些工具可以并发，然后把相邻的 safe tools 切成一批，用 `asyncio.gather()` 并行执行。写工具会自动切批，保证顺序安全。实测 5 个只读工具从 1.06s 降到 0.22s（加速 4.88x）。

### Q5: Replanner 的快路径是什么？

> 如果剩余计划步骤 >= 2 且上一步没失败，跳过 Replanner LLM 调用，直接进入下一步。这避免了每步都调一次 LLM 做"继续/停止"决策，减少 60-80% 的 Replanner 延迟。

### Q6: 如果 LLM 调用失败怎么办？

> 多层降级：
> - Skill Router LLM 失败 → 关键词规则兜底
> - Planner LLM 失败 → 返回 fallback 计划
> - Replanner LLM 失败 → 强制生成报告
> - RAG 检索失败 → 降级上下文
> - MCP 工具失败 → 返回错误信息，继续下一步
>
> 核心原则：任何单点故障都不阻塞整个诊断流程。

### Q7: 权限控制是怎么做的？

> 三层防御：
> 1. **Skill 白名单**（硬墙）：工具必须在 `allowed_tools` 里（只读工具豁免）
> 2. **Mode 限制**：`read_only` 模式拒绝所有写工具
> 3. **Guardrails 黑名单**：高危工具默认拦截
>
> 未登记的工具按 fail-closed 原则处理：不可并发、非只读、有副作用。

---

## 八、动手实验指南

### 8.1 启动项目

```powershell
# 1. 创建 Python 环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 配置环境变量
copy .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY

# 3. 启动 Milvus + Redis
docker compose up -d

# 4. 导入知识库
python scripts\ingest_kb_corpus.py --reset

# 5. 启动应用
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1
```

### 8.2 测试诊断流程

```powershell
# 本机诊断
# 打开 http://localhost:9900，输入："我电脑很卡，帮我看下是不是 CPU 或内存太高"

# Redis 告警
# 输入："Redis 实例 redis-master-01 内存使用率 98%，客户端连接被断开"

# 模拟 Alertmanager Webhook
python scripts\mock_alert.py --scenario redis
```

### 8.3 阅读代码顺序

建议按这个顺序阅读，从外到内：

```
1. app/main.py                    — 入口，了解启动流程
2. app/config.py                  — 配置，了解有哪些可调参数
3. app/api/v1/aiops.py            — API 层，了解接口定义
4. app/agents/state.py            — 状态定义，了解数据结构
5. app/agents/graph.py            — 图编排，了解流程控制
6. app/agents/skill_router.py     — Skill 路由，了解故障分类
7. app/agents/planner.py          — 计划生成，了解任务拆解
8. app/agents/executor.py         — 步骤执行，了解工具调用
9. app/agents/replanner.py        — 进度评估，了解决策逻辑
10. app/core/hybrid_retriever.py  — RAG 检索，了解 Hybrid Search
11. app/core/reranker.py          — Reranker，了解精排
12. app/tools/meta.py             — 工具元数据，了解安全治理
13. app/runtime/tool_runner.py    — 并行执行器，了解性能优化
14. app/runtime/permissions.py    — 权限控制，了解安全设计
15. app/runtime/agent_harness.py  — 控制面，了解 prompt 和策略管理
```

### 8.4 断点调试建议

在以下位置打断点，可以观察完整的诊断流程：

| 文件 | 行 | 观察点 |
|---|---|---|
| `skill_router.py` | `skill_router_node` | Router 选择了哪个 Skill |
| `planner.py` | `plan_node` | Planner 生成的计划 |
| `executor.py` | `execute_node` | 每步执行的工具和结果 |
| `replanner.py` | `replan_node` | Replanner 的决策（继续/收尾/reroute） |
| `tool_runner.py` | `run_parallel_agent` | 工具并行执行的切批逻辑 |
| `hybrid_retriever.py` | `advanced_search` | BM25 + Vector + RRF 融合过程 |

---

## 九、项目目录结构

```
mutil-rag-agent-main/
├── app/                          # 核心代码
│   ├── agents/                   # Agent 编排层
│   │   ├── graph.py              # LangGraph 图编排
│   │   ├── state.py              # 状态定义 (PlanExecuteState)
│   │   ├── skill_router.py       # Skill 路由器
│   │   ├── planner.py            # 计划生成
│   │   ├── executor.py           # 步骤执行
│   │   ├── replanner.py          # 进度评估 + 报告生成
│   │   └── stream_sink.py        # SSE 流式输出辅助
│   ├── core/                     # 基础设施层
│   │   ├── llm.py                # LLM 封装 (DashScope/DeepSeek/Ollama)
│   │   ├── embedding.py          # Embedding 封装
│   │   ├── milvus.py             # Milvus 连接管理
│   │   ├── vector_store.py       # 向量存储抽象
│   │   ├── hybrid_retriever.py   # BM25 + Vector + RRF 融合
│   │   ├── reranker.py           # Cross-encoder 精排
│   │   ├── mcp_client.py         # MCP 客户端管理
│   │   ├── structured.py         # 结构化输出辅助
│   │   └── web_search.py         # 联网搜索
│   ├── runtime/                  # 运行时控制面
│   │   ├── agent_harness.py      # Prompt/模型/策略/预算管理
│   │   ├── tool_runner.py        # 并行 ReAct 执行器
│   │   ├── tool_filter.py        # 工具过滤 + 权限决策
│   │   ├── permissions.py        # 三层权限防御
│   │   └── transitions.py        # 节点转换记录
│   ├── tools/                    # 工具层
│   │   ├── meta.py               # 工具元数据注册中心
│   │   ├── mcp_loader.py         # MCP 工具加载
│   │   ├── knowledge_tool.py     # 知识库检索工具
│   │   ├── system_tool.py        # 系统信息工具
│   │   └── time_tool.py          # 时间工具
│   ├── skills/                   # Skill 体系
│   │   ├── models.py             # Skill 数据模型
│   │   ├── loader.py             # SKILL.md 解析器
│   │   ├── registry.py           # Skill 注册表
│   │   └── definitions/          # Skill 定义目录
│   │       ├── host_resource_diagnosis/SKILL.md
│   │       ├── network_diagnosis/SKILL.md
│   │       ├── container_diagnosis/SKILL.md
│   │       └── generic_oncall/SKILL.md
│   ├── services/                 # 业务服务层
│   │   ├── aiops_service.py      # AIOps 诊断编排
│   │   ├── rag_service.py        # RAG 聊天服务
│   │   ├── chat_memory.py        # Redis 会话记忆
│   │   ├── document_service.py   # 文档管理
│   │   └── rag/                  # RAG 子模块
│   │       ├── retrieval.py      # 知识库检索
│   │       ├── memory.py         # Query 改写
│   │       └── utils.py          # 消息格式化
│   ├── api/                      # API 层
│   │   └── v1/
│   │       ├── aiops.py          # 诊断接口 (SSE)
│   │       ├── chat.py           # RAG 聊天接口
│   │       ├── documents.py      # 文档管理接口
│   │       ├── skills.py         # Skill 列表接口
│   │       ├── webhook.py        # Alertmanager Webhook
│   │       └── health.py         # 健康检查
│   ├── schemas/                  # Pydantic 数据模型
│   ├── config.py                 # 配置管理
│   ├── main.py                   # FastAPI 入口
│   └── exceptions.py             # 自定义异常
├── mcp_servers/                  # MCP 工具服务
├── frontend/                     # 前端页面
├── data/kb_corpus/               # RAG 语料
├── docs/sop/                     # 内置 SOP
├── scripts/                      # 脚本工具
├── docker-compose.yml            # Docker 编排
├── requirements.txt              # Python 依赖
├── run.ps1                       # 一键启动脚本
└── .env.example                  # 环境变量模板
```
