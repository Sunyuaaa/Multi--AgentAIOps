# Multi-Agent AIOps 平台 — 从零手写核心代码学习指南

> 本项目是一个基于 LangGraph 的 Multi-Agent AIOps（智能运维）诊断平台。
> 本文档按 7 个阶段、17 个核心文件的顺序，逐段讲解每个文件的设计思路、核心代码和关键决策。
> 总计约 3,940 行核心代码。

---

## 目录

- [项目架构总览](#项目架构总览)
- [依赖关系图](#依赖关系图)
- [阶段 1：地基层 — 配置与工具元数据](#阶段-1地基层--配置与工具元数据)
  - [第 1 步：app/config.py](#第-1-步apppconfigpy421-行)
  - [第 2 步：app/tools/meta.py](#第-2-步apptoolsmetapy348-行)
- [阶段 2：基础设施层 — LLM 工厂与结构化输出](#阶段-2基础设施层--llm-工厂与结构化输出)
  - [第 3 步：app/core/llm.py](#第-3-步appcorellmpy111-行)
  - [第 4 步：app/core/reranker.py](#第-4-步appcorererankerpy164-行)
  - [补充：app/core/structured.py](#补充appcorestructuredpy)
- [阶段 3：运行时控制面](#阶段-3运行时控制面)
  - [第 5 步：app/runtime/agent_harness.py](#第-5步appruntimeagent_harnesspy620-行)
  - [第 6 步：app/runtime/permissions.py](#第-6步appruntimepermissionspy120-行)
  - [第 7 步：app/runtime/tool_runner.py](#第-7步appruntimetool_runnerpy380-行)
  - [第 8 步：app/runtime/tool_filter.py](#第-8步appruntimetool_filterpy161-行)
- [阶段 4：Skill 体系](#阶段-4skill-体系)
  - [第 9 步：app/skills/loader.py](#第-9步appskillsloaderpy84-行)
  - [第 10 步：app/skills/registry.py](#第-10步appskillsregistrypy98-行)
  - [补充：app/skills/models.py](#补充appskillsmodelspy)
- [阶段 5：状态定义](#阶段-5状态定义)
  - [第 11 步：app/agents/state.py](#第-11步appagentsstatepy148-行)
  - [补充：app/runtime/transitions.py](#补充appruntimetransitionspy)
- [阶段 6：四个 Agent 节点](#阶段-6四个-agent-节点)
  - [第 12 步：app/agents/skill_router.py](#第-12步appagentsskill_routerpy178-行)
  - [第 13 步：app/agents/planner.py](#第-13步appagentsplannerpy100-行)
  - [第 14 步：app/agents/executor.py](#第-14步appagentsexecutorpy178-行)
  - [第 15 步：app/agents/replanner.py](#第-15步appagentsreplannerpy427-行)
- [阶段 7：图编排与服务层](#阶段-7图编排与服务层)
  - [第 16 步：app/agents/graph.py](#第-16步appagentsgraphpy128-行)
  - [第 17 步：app/services/aiops_service.py](#第-17步appservicesaiops_servicepy274-行)
- [验证与测试](#验证与测试)
- [核心设计模式总结](#核心设计模式总结)

---

## 项目架构总览

```
用户输入 → Skill Router → Planner → Executor → Replanner → 最终报告
              (选 Skill)    (拆计划)    (调工具)    (评估/继续/出报告)
                              ↑                      ↓
                              └──────── loop ────────┘
```

**核心设计模式：Plan-Execute-Replan**

1. **Skill Router**：判断故障类型，选一个 Skill（如 host_resource_diagnosis）
2. **Planner**：基于 Skill Playbook 生成 2-3 步诊断计划
3. **Executor**：执行 plan[0]，调用工具收集信息
4. **Replanner**：评估证据是否充分，决定"继续 / 出报告 / 切 Skill"

---

## 依赖关系图

```
层级 1 (叶子):  config.py, meta.py
层级 2:         llm.py, reranker.py
层级 3:         agent_harness.py, permissions.py, tool_runner.py, tool_filter.py
层级 4:         loader.py, registry.py
层级 5:         state.py
层级 6:         skill_router.py, planner.py, executor.py, replanner.py
层级 7:         graph.py, aiops_service.py
```

**原则：按依赖层级从底向上写，每写完一个文件立即验证 import。**

---

## 阶段 1：地基层 — 配置与工具元数据

> 这两个文件是叶子节点，不依赖任何项目代码，是整个系统的基石。

---

### 第 1 步：`app/config.py`（421 行）

#### 解决什么问题？

项目有 80+ 个配置项（LLM 模型名、Milvus 地址、RAG 参数等），散落在 `.env` 文件里。我们需要一个地方：
1. 统一声明所有配置项（带类型、默认值、说明）
2. 从 `.env` 自动加载
3. 类型校验（比如端口必须是 int）
4. 整个进程只创建一次（单例）

#### 为什么用 Pydantic Settings？

比手写 `os.getenv()` 好在哪：
- 自动类型转换（`.env` 里都是字符串，`int` 字段自动转）
- 字段校验（`field_validator` 可以自定义规则）
- 自动生成文档（`description` 字段）
- `case_sensitive=False` 让环境变量 `DASHSCOPE_API_KEY` 自动匹配字段 `dashscope_api_key`

#### 核心设计

**单例模式**：用 `@lru_cache(maxsize=1)` 保证 `get_settings()` 只执行一次。整个进程共享一份配置。

```python
from functools import lru_cache
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,  # DASHSCOPE_API_KEY 自动匹配 dashscope_api_key
        extra="ignore",        # .env 里有未声明的变量不报错
    )

    # 应用基础
    app_name: str = Field(default="MultiAgentAIOps")
    debug: bool = Field(default=False)
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=9900)

    # DashScope LLM
    dashscope_api_key: str = Field(default="")
    dashscope_base_url: str = Field(default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    dashscope_chat_model: str = Field(default="qwen-max")       # 强模型，写报告用
    dashscope_router_model: str = Field(default="qwen-turbo")   # 快模型，路由/规划用

    # DeepSeek (OpenAI 兼容)
    deepseek_api_key: str = Field(default="")
    deepseek_base_url: str = Field(default="https://api.deepseek.com")

    # Milvus 向量数据库
    milvus_host: str = Field(default="localhost")
    milvus_port: int = Field(default=19530)

    # RAG 基础
    rag_top_k: int = Field(default=3)          # 最终送给 LLM 的 top-k
    rag_retrieve_k: int = Field(default=20)    # 送进 Reranker 前的候选数

    # ... 更多字段省略

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

settings = get_settings()  # 全局便捷访问
```

#### 关键字段解读

**为什么有两套 LLM 配置？**
- `dashscope_chat_model`（qwen-max）用于写报告这种需要高质量的场景
- `dashscope_router_model`（qwen-turbo）用于路由/规划这种需要快的场景
- 后面 `llm.py` 会根据模型名自动路由到 DashScope 或 DeepSeek

**为什么 `rag_retrieve_k=20` 而 `rag_top_k=3`？**
检索流程是：BM25 取 20 + Vector 取 20 → RRF 融合 → Reranker 精排 → 取 top 3 送给 LLM。20 是召回阶段的候选数，3 是最终送给 LLM 的数量。

#### `field_validator` 示例

```python
@field_validator("log_level", mode="before")
@classmethod
def _upper_log_level(cls, v: str) -> str:
    return v.upper()  # .env 里写 debug → 自动转成 DEBUG
```

#### `mcp_servers` property

```python
@property
def mcp_servers(self) -> dict[str, dict]:
    """组装 MCP Server 配置字典，供 mcp_loader 使用。"""
    servers = {}
    if self.mcp_system_url:
        servers["system"] = {"transport": self.mcp_system_transport, "url": self.mcp_system_url}
    # ... 更多 server
    return servers
```

---

### 第 2 步：`app/tools/meta.py`（348 行）

#### 解决什么问题？

Agent 有 22 个工具（搜索知识库、查 CPU、ping 主机、docker 重启等），每个工具的安全属性不同：
- `get_current_time` — 只读、可并发、无副作用
- `docker_restart` — 破坏性、不可并发、有副作用

`tool_runner` 需要知道哪些工具可以并行，`permissions` 需要知道哪些工具该拦截。`meta.py` 就是这个"安全标签注册中心"。

#### 核心设计：fail-closed

如果一个新工具没有在 `TOOL_META` 里注册，默认返回"不可并发、非只读、有副作用"。宁可误杀，不可漏放。

```python
from typing import Literal, Optional, Callable
from pydantic import BaseModel, ConfigDict

SideEffect = Literal["none", "runtime", "destructive"]
RiskLevel = Literal["low", "medium", "high", "critical"]

class ToolMeta(BaseModel):
    """单个工具的安全和性能元数据."""
    model_config = ConfigDict(frozen=True)  # 不可变，防止运行时被篡改

    read_only: bool = False               # 是否只读
    concurrency_safe: bool = False         # 是否可并发（只读 ≠ 可并发）
    destructive: bool = False              # 是否破坏性操作
    side_effect: SideEffect = "runtime"    # 副作用类别
    is_notification: bool = False          # 是否通知类工具
    risk_level: RiskLevel = "medium"       # 风险等级
    max_result_chars: int = 8000           # 结果截断阈值，防 context 爆炸
    search_hint: str = ""                  # 给 LLM 看的工具用途提示
    is_read_only_for_input: Optional[Callable[[dict], bool]] = None  # 动态只读判断
```

#### 关键概念

**`read_only` 和 `concurrency_safe` 是两个独立维度**：
- 一个工具可以只读但不可并发（比如读取一个有锁的文件）
- 也可以可并发但不是只读（理论上少见但存在）

**`max_result_chars = 8000`**：工具返回结果可能很长（比如 `docker logs` 返回 10KB），截断到 8000 字符防止撑爆 LLM 上下文。

**`is_read_only_for_input`**：这是一个 `Callable`，可以根据输入参数动态判断是否只读。比如某个工具在参数 A 下是只读的，参数 B 下是写操作。简单版本可以先用 `bool`，后面需要时再升级。

#### TOOL_META 注册表

```python
TOOL_META: dict[str, ToolMeta] = {
    # 只读 + 可并发
    "search_knowledge_base": ToolMeta(
        read_only=True, concurrency_safe=True, side_effect="none",
        risk_level="low", max_result_chars=6000,
    ),
    "get_current_time": ToolMeta(
        read_only=True, concurrency_safe=True, side_effect="none", risk_level="low",
    ),
    "get_local_cpu_memory": ToolMeta(
        read_only=True, concurrency_safe=True, side_effect="none", risk_level="low",
    ),
    # ... 更多只读工具

    # 写操作 + 破坏性
    "docker_restart": ToolMeta(
        read_only=False, concurrency_safe=False, destructive=True,
        side_effect="destructive", risk_level="critical",
    ),
    "docker_stop": ToolMeta(
        read_only=False, concurrency_safe=False, destructive=True,
        side_effect="destructive", risk_level="critical",
    ),
    # ... 更多工具
}
```

#### fail-closed 的 get_meta

```python
_DEFAULT_CONSERVATIVE = ToolMeta()  # 全部默认值：不可并发、非只读、medium 风险

def get_meta(tool_name: str) -> ToolMeta:
    """获取工具元数据，未登记返回保守默认值。"""
    return TOOL_META.get(tool_name, _DEFAULT_CONSERVATIVE)
```

**为什么这样设计？** 如果有人新增了一个工具但忘记在 `TOOL_META` 注册，`get_meta()` 返回保守默认值（不可并发、非只读），工具会被串行执行且受严格权限检查。安全但不崩溃。

---

## 阶段 2：基础设施层 — LLM 工厂与结构化输出

> 为 Agent 节点提供 LLM 调用能力。

---

### 第 3 步：`app/core/llm.py`（111 行）

#### 解决什么问题？

项目里有 3 种 LLM provider：
- **DashScope**（阿里云，qwen 系列）— 主力
- **DeepSeek**（深度求索）— 备选
- **Ollama**（本地）— 降级兜底

每个 Agent 节点需要 LLM 时，不应该关心"用哪个 provider"。`llm.py` 就是统一工厂——你给我模型名，我返回一个可用的 `ChatOpenAI` 实例。

#### 核心设计

**为什么不用 `@lru_cache`？** 和 `config.py` 不同，LLM 实例不能缓存——每次调用的参数可能不同（temperature、model、streaming），所以每次返回新实例。

**为什么用 `ChatOpenAI`？** 因为 DashScope 和 DeepSeek 都提供了 OpenAI 兼容的 API，同一个 `ChatOpenAI` 类可以对接三个 provider，只需要切换 `base_url` 和 `api_key`。

```python
from langchain_openai import ChatOpenAI
from app.config import settings

def _requires_disable_thinking_for_non_streaming(model: str) -> bool:
    """Qwen3/QWQ/QVQ 在非流式模式下需要关闭 thinking.

    原因: 这些模型默认开启 thinking（推理链），但非流式调用时
    thinking 内容会混在响应里，导致解析失败。
    """
    lower = model.lower()
    return any(tag in lower for tag in ("qwen3", "qwq", "qvq"))


def get_chat_llm(
    model: str | None = None,
    temperature: float = 0.0,
    streaming: bool = True,
    timeout: float | None = None,
    max_retries: int = 2,
    **kwargs,
) -> ChatOpenAI:
    """统一创建 ChatOpenAI 实例.

    路由逻辑:
      1. 模型名以 "deepseek" 开头 → DeepSeek API
      2. 默认 → DashScope
    """
    model = model or settings.dashscope_chat_model

    # ---- 路由 1: DeepSeek ----
    if model.lower().startswith("deepseek"):
        return ChatOpenAI(
            model=model,
            base_url=settings.deepseek_base_url,
            api_key=settings.deepseek_api_key,
            temperature=temperature,
            streaming=streaming,
            timeout=timeout,
            max_retries=max_retries,
            stream_usage=True,  # 启用 token 使用量统计
            **kwargs,
        )

    # ---- 路由 2: DashScope ----
    llm = ChatOpenAI(
        model=model,
        base_url=settings.dashscope_base_url,
        api_key=settings.dashscope_api_key,
        temperature=temperature,
        streaming=streaming,
        timeout=timeout,
        max_retries=max_retries,
        stream_usage=True,
        **kwargs,
    )

    # Qwen3 非流式时关闭 thinking
    if not streaming and _requires_disable_thinking_for_non_streaming(model):
        llm = llm.bind(extra_body={"enable_thinking": False})

    return llm
```

#### 关键点

1. **`stream_usage=True`**：让 LangChain 在响应里返回 token 使用量（prompt_tokens、completion_tokens），用于预算控制和成本统计。

2. **`llm.bind(extra_body={"enable_thinking": False})`**：`bind()` 是 LangChain 的方法，给每次调用附加额外参数。这里通过 `extra_body` 传给 DashScope API，关闭 thinking 模式。

3. **为什么不缓存？** 因为每次调用可能用不同的 model/temperature/streaming 参数。如果缓存了，第一次创建的 `temperature=0` 实例会被后面 `temperature=0.7` 的调用复用，结果就是错的。

---

### 第 4 步：`app/core/reranker.py`（164 行）

#### 解决什么问题？

向量检索（bi-encoder）把 query 和 doc 分别编码，比较的是"大致语义相似"。但我们需要的是"这个文档能不能回答这个问题"，这是更精细的相关性判断。

**Cross-encoder vs Bi-encoder：**
- Bi-encoder（向量检索）：query 和 doc 各自编码成向量，算余弦相似度。快，但粗糙。
- Cross-encoder（Reranker）：把 (query, doc) 拼在一起送进模型，输出相关性分数。慢，但精准。

所以检索流程是：**先用 bi-encoder 粗召回 top-20，再用 cross-encoder 精排取 top-3**。

#### 核心设计

**为什么需要降级？** Reranker 是 DashScope 的云端 API，可能超时、限流、欠费。降级策略：API 不可用时直接返回原始排序的前 top_n 项，不阻塞诊断流程。

```python
import httpx
from app.config import settings

async def rerank_docs(
    query: str,
    docs: list[dict],
    top_n: int = 3,
    model: str | None = None,
    timeout: float | None = None,
) -> list[dict]:
    """对候选文档做 Cross-encoder 精排.

    流程:
      1. 构造 DashScope rerank API 请求
      2. 发送 (query, doc) 对，获取相关性分数
      3. 按分数降序排列，取 top_n
      4. 失败时降级返回原始排序
    """
    model = model or settings.rag_rerank_model
    timeout = timeout or settings.rag_rerank_timeout_sec

    if len(docs) <= 1:
        return docs[:top_n]

    if not settings.dashscope_api_key:
        logger.warning("DashScope API Key 缺失, Reranker 降级返回原始排序")
        return docs[:top_n]

    # 构造请求
    documents = [doc.get("page_content", "") for doc in docs]
    payload = {
        "model": model,
        "input": {"query": query, "documents": documents},
        "parameters": {"top_n": min(top_n, len(documents)), "return_documents": False},
    }
    headers = {
        "Authorization": f"Bearer {settings.dashscope_api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-reranking/text-reranking",
                json=payload, headers=headers, timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()

        results = data.get("output", {}).get("results", [])
        reranked = []
        for item in results:
            idx = item["index"]
            score = item["relevance_score"]
            doc = docs[idx].copy()
            doc["rerank_score"] = score
            reranked.append(doc)
        return reranked

    except Exception as e:
        logger.warning(f"Rerank API 调用失败, 降级返回原始排序: {e}")
        return docs[:top_n]  # 降级：原始排序的前 N 个
```

#### 关键点

1. **`results` 解析**：API 返回的 `results` 是 `[{index: 2, relevance_score: 0.95}, ...]`，`index` 是原始 docs 列表的下标。按 API 返回的顺序重建列表。

2. **降级策略**：`except Exception` 捕获所有异常，降级返回 `docs[:top_n]`。对用户透明——只是排序精度降低，不会阻塞诊断。

3. **为什么用 `httpx` 而不是 LangChain 的 rerank？** 直接调 HTTP API 更可控，不依赖 LangChain 版本，也更容易做降级处理。

---

### 补充：`app/core/structured.py`

这个文件在 Agent 节点之前必须了解，因为 `skill_router`、`planner`、`replanner` 都用它做结构化输出。

**问题**：LLM 原生返回的是自由文本，我们需要它返回符合 Pydantic schema 的 JSON。

**方案**：用 `response_format={"type": "json_object"}` 强制 LLM 输出 JSON，然后用 Pydantic 校验。

```python
from typing import Type, TypeVar
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

async def ainvoke_structured(
    llm: BaseChatModel,
    schema_cls: Type[T],
    messages: list,
    model_name: str = "",
    max_retries: int = 1,
) -> T:
    """调用 LLM 并返回结构化输出.

    流程:
      1. 用 schema 生成 JSON 示例
      2. 追加到 messages 末尾，告诉 LLM 按这个格式输出
      3. 调 LLM，解析 JSON，校验成 Pydantic 对象
      4. 失败重试 max_retries 次
    """
    # ... 具体实现省略
```

---

## 阶段 3：运行时控制面

> 这一层控制 Agent 如何选模型、写 prompt、管理权限、执行工具。

---

### 第 5 步：`app/runtime/agent_harness.py`（620 行）

#### 解决什么问题？

4 个 Agent 节点（Router/Planner/Executor/Replanner）都需要：
1. 知道用哪个模型（快模型 vs 强模型）
2. 知道 prompt 怎么写
3. 知道快路径条件（跳过 Replanner LLM）
4. 知道预算是否超限

如果每个节点自己管这些，代码会重复且难维护。`AgentHarness` 把这些"控制逻辑"集中在一个地方——所有节点只管"干活"，"指挥"的事交给 Harness。

#### 核心设计

**数据类**（轻量，不需要 JSON 序列化）：

```python
from dataclasses import dataclass, field

HarnessAction = Literal["allow_llm", "continue_fast_path", "force_report"]

@dataclass(frozen=True)
class HarnessDecision:
    """Harness 对 Replanner 的决策结果."""
    action: HarnessAction       # 要做什么
    reason: str                 # 为什么
    data: dict = field(default_factory=dict)

@dataclass(frozen=True)
class ToolRunnerPolicy:
    """Executor 内部的工具执行策略."""
    max_iters: int      # 单步内 LLM-tool 往返上限
    max_parallel: int   # 单批并行上限
```

**三种 action**：
- `allow_llm` — 正常情况，调 LLM 做决策
- `continue_fast_path` — plan 还剩很多步且上一步没失败，跳过 LLM 直接执行下一步
- `force_report` — 达到最大步数或检测到重复步骤，强制生成报告

#### Prompt 模板（最大块）

所有 prompt 都集中在这里。分 6 组：

**Router prompt**：
```python
_SKILL_ROUTER_SYSTEM = """你是 OnCall Agent 的 Skill 路由器, 只做两件事: 判断是否属于运维诊断, 并从给定菜单选择一个 skill_name。

# 路由规则
1. OnCall 范围: 告警、故障、不可用、接口异常、性能下降、日志/监控异常、发布变更事故。
2. 明显无关才拒绝: 闲聊、影视动漫、天气旅游、美食菜谱。
3. 模糊但像故障要放行: "页面打不开""网站白屏" → generic_oncall。
4. 只选菜单中存在的 skill_name, 不要编造。
5. 故障域映射:
   - 主机资源类 (CPU 高 / 内存高 / OOM / 磁盘满) → host_resource_diagnosis
   - 网络连通性 (网址打不开 / 接口超时 / dns) → network_diagnosis
   - 容器类 (docker / 容器挂了) → container_diagnosis
   - 其它无法归类 → generic_oncall
"""
```

**Planner prompt**：
```python
_PLANNER_SYSTEM = """你是一名资深 SRE, 负责把告警/运维问题拆成可执行诊断计划。

# 计划要求
1. 基于用户输入和 Skill Playbook 生成 2-3 步, 每步一句话。
2. 每步必须能用一次工具调用完成。
3. 顺序: 收集关键证据 → 汇总结论。
4. 最后一步必须是: "汇总诊断结论, 输出根因 + 处置建议"。
"""
```

**Executor prompt**：
```python
_EXECUTOR_SYSTEM = """你是一名资深 SRE 工程师, 当前正在执行运维诊断的某个具体步骤。

# 工作原则
1. 能用工具获取真实数据时, 必须优先调用工具。
2. 工具返回结果后, 用 3-5 句话总结关键信息。
3. 只完成当前步骤, 不要越界。
"""
```

**Replanner prompt**：
```python
_REPLANNER_SYSTEM = """你是一名资深 SRE 工程师, 负责评估诊断进度并决策下一步。

# 决策原则
1. 信息充足时立刻收尾: 拿到关键证据后不要继续无效排查。
2. 信息真不足时才继续: 关键证据缺失时给出剩余步骤。
3. 不要重复: 已完成的步骤不要再放进去。
4. 避免死循环: 控制在 3 步以内。
"""
```

#### 关键方法

**`evaluate_replanner_pre_llm()` — 快路径**：

```python
def evaluate_replanner_pre_llm(self, state: PlanExecuteState) -> HarnessDecision:
    """在调 Replanner LLM 之前判断能否跳过.

    快路径条件:
      - plan 还剩 >= 2 步
      - 上一步没有失败
      - iteration < max_steps - 1
    → 直接返回 continue_fast_path，不调 LLM
    """
    plan = state.get("plan", [])
    past_steps = state.get("past_steps", [])
    iteration = state.get("iteration", 0)

    # 上一步失败 → 必须调 LLM 评估
    if past_steps and _last_step_failed(past_steps):
        return HarnessDecision(action="allow_llm", reason="last_step_failed")

    # plan 还剩很多步 + 上一步成功 → 快路径
    if len(plan) >= 2 and iteration < self.max_agent_steps() - 1:
        return HarnessDecision(action="continue_fast_path", reason="plan_remaining_sufficient")

    return HarnessDecision(action="allow_llm", reason="default")
```

**这是减少 60-80% Replanner 延迟的核心**：plan 还剩 2 步且上一步成功时，直接继续执行下一步，不调 LLM。

**`evaluate_budget()` — 预算检查**：

```python
def evaluate_budget(self, stats: HarnessUsageStats) -> HarnessBudgetStatus:
    """检查是否超过 token/时间预算."""
    warnings = []
    if stats.total_tokens > self.max_total_tokens:
        warnings.append(f"total_tokens={stats.total_tokens} > limit={self.max_total_tokens}")
    if stats.total_ms > self.max_total_ms:
        warnings.append(f"total_ms={stats.total_ms} > limit={self.max_total_ms}")
    return HarnessBudgetStatus(exceeded=bool(warnings), warnings=warnings)
```

#### 单例

```python
_agent_harness: AgentHarness | None = None

def get_agent_harness() -> AgentHarness:
    global _agent_harness
    if _agent_harness is None:
        _agent_harness = AgentHarness()
    return _agent_harness
```

---

### 第 6 步：`app/runtime/permissions.py`（120 行）

#### 解决什么问题？

Agent 可能调用 `docker_restart` 这样的危险工具。我们不能信任 LLM 的判断，必须在代码层强制拦截。

#### 核心设计：三层防御

```
Layer 0: Skill 白名单（硬墙）
  → 工具不在 Skill 的 allowed_tools 里 → deny（只读工具豁免）

Layer 1: Mode 限制
  → READ_ONLY 模式下拒绝所有写工具

Layer 2: Guardrails 黑名单
  → 高危工具（docker_restart 等）默认拦截
```

**关键设计**：短路返回。Layer 0 不通过就直接 deny，不看 Layer 1/2。这样即使 Layer 2 有 bug，Layer 0 仍然能挡住。

**只读工具豁免**：`get_current_time`、`search_knowledge_base` 这些只读工具不在 Skill 白名单里也能用。因为它们无副作用，多调几次不会出问题。

```python
from enum import Enum
from pydantic import BaseModel
from app.tools.meta import get_meta

class PermissionMode(str, Enum):
    READ_ONLY = "read_only"   # 演示沙箱
    NORMAL = "normal"         # 生产模式

ReasonType = Literal[
    "skill_allowlist",   # 不在 Skill 白名单里
    "guardrail_high",    # 高危黑名单
    "guardrail_notify",  # 通知类未授权
    "mode_read_only",    # READ_ONLY 模式拒绝写工具
    "ok",                # 允许
]

class PermissionDecision(BaseModel):
    behavior: Literal["allow", "deny"]
    reason_type: ReasonType
    reason: str = ""
```

#### 延迟导入（避免循环依赖）

```python
def _get_high_risk_set() -> set[str]:
    """延迟导入 HIGH_RISK_TOOLS, 避免循环依赖.

    permissions.py 和 tool_filter.py 互相引用:
      - tool_filter 导入 permissions (evaluate_permission)
      - permissions 需要 tool_filter 的 HIGH_RISK_TOOLS

    解决方案: 延迟导入, 在函数调用时才加载.
    """
    from app.runtime.tool_filter import HIGH_RISK_TOOLS
    return HIGH_RISK_TOOLS
```

**为什么需要延迟导入？** `tool_filter.py` 会 `from app.runtime.permissions import evaluate_permission`，如果 `permissions.py` 也在顶层 `from app.runtime.tool_filter import HIGH_RISK_TOOLS`，就会形成循环引用，Python 会报 `ImportError`。延迟导入把 `import` 语句放到函数体内，调用时才执行，此时两个模块都已经加载完毕了。

#### 核心函数

```python
def evaluate_permission(
    tool_name: str,
    tool_input: dict | None = None,
    *,
    skill_allowed: set[str],
    mode: PermissionMode = PermissionMode.NORMAL,
    block_high_risk: bool = True,
    allow_notification: bool = False,
) -> PermissionDecision:
    """三层防御决策."""
    meta = get_meta(tool_name)

    # Layer 0: Skill 白名单 (硬墙) — 只读工具豁免
    if tool_name not in skill_allowed and not meta.effective_read_only(tool_input):
        return PermissionDecision(
            behavior="deny", reason_type="skill_allowlist",
            reason=f"工具 {tool_name!r} 不在当前 Skill 的 allowed_tools 中",
        )

    # Layer 1: Mode 限制
    if mode == PermissionMode.READ_ONLY and not meta.effective_read_only(tool_input):
        return PermissionDecision(
            behavior="deny", reason_type="mode_read_only",
            reason=f"READ_ONLY 模式拒绝写工具 {tool_name!r}",
        )

    # Layer 2: Guardrails 黑名单
    if block_high_risk and tool_name in _get_high_risk_set():
        return PermissionDecision(
            behavior="deny", reason_type="guardrail_high",
            reason=f"高危工具 {tool_name!r} 被默认拦截",
        )
    if not allow_notification and tool_name in _get_notification_set():
        return PermissionDecision(
            behavior="deny", reason_type="guardrail_notify",
            reason=f"通知类工具 {tool_name!r} 未授权",
        )

    return PermissionDecision(behavior="allow", reason_type="ok")
```

---

### 第 7 步：`app/runtime/tool_runner.py`（380 行）

#### 解决什么问题？

LangChain 默认的 Agent 执行器是串行的——LLM 返回 5 个 tool_calls，它一个一个调。如果每个工具要 200ms，5 个就是 1 秒。但其中 4 个是只读的（查 CPU、查内存、查磁盘、查日志），它们互不依赖，完全可以并行。

#### 核心算法：切批（partition）

```
LLM 返回: [read, read, read, write, read, read]
                    ↓ partition_tool_calls()
[(safe, [read, read, read]), (unsafe, [write]), (safe, [read, read])]
                    ↓
   asyncio.gather()   串行执行   asyncio.gather()
   (0.22s)            (0.2s)     (0.15s)
   总计: ~0.57s  vs  串行: ~1.06s  → 加速 1.88x
```

```python
def partition_tool_calls(
    tool_calls: list[dict],
    max_parallel: int = 6,
) -> list[tuple[bool, list[dict]]]:
    """把 tool_calls 切成批.

    规则:
      - 相邻 safe 工具合并到同一批, 直到 batch 达到 max_parallel
      - 遇到 unsafe 工具, 新开一批只放它自己
      - 未登记工具 → get_meta() 返回保守默认 → concurrency_safe=False, 单批
    """
    batches = []
    for tc in tool_calls:
        meta = get_meta(tc["name"])
        is_safe = meta.concurrency_safe
        if (batches and batches[-1][0] and is_safe
                and len(batches[-1][1]) < max_parallel):
            batches[-1][1].append(tc)
        else:
            batches.append((is_safe, [tc]))
    return batches
```

**图解**：
```
输入: [read_A, read_B, read_C, write_D, read_E, read_F]

第 1 轮: read_A → 新批 (True, [read_A])
第 2 轮: read_B → 上批是 safe + 当前 safe + 未满 → 合入
第 3 轮: read_C → 同上 → (True, [read_A, read_B, read_C])
第 4 轮: write_D → 当前 unsafe → 新批 → (False, [write_D])
第 5 轮: read_E → 上批是 unsafe → 新批 → (True, [read_E])
第 6 轮: read_F → 合入 → (True, [read_E, read_F])

结果: [(True, [A,B,C]), (False, [D]), (True, [E,F])]
```

**为什么 `max_parallel=6`？** cc-haha 默认 10，但 OnCall 场景更保守。并行太多可能导致 MCP Server 过载、超时增加、结果太长撑爆 context。

#### 异常隔离

```python
async def _safe_invoke_tool(tool: BaseTool, tool_call: dict) -> ToolMessage:
    """异常隔离 + 结果截断.

    - 工具抛错 → 转成 "[执行失败: ...]" 字符串, 不让 gather 整批挂掉
    - 结果超长 → 按 max_result_chars 截断
    """
    name = tool_call["name"]
    meta = get_meta(name)

    try:
        content = await _invoke_tool(tool, tool_call["args"])
    except Exception as exc:
        content = f"[执行失败: {type(exc).__name__}: {exc}]"

    # 结果截断
    if meta.max_result_chars and len(content) > meta.max_result_chars:
        content = content[:meta.max_result_chars] + f"\n[truncated]"

    return ToolMessage(content=content, tool_call_id=tool_call["id"], name=name)
```

#### 主入口：ReAct 循环

```python
async def run_parallel_agent(
    *, llm, tools, system_prompt, inputs,
    max_iters=6, max_parallel=6, decisions=None,
) -> dict:
    """带 read-only 并行的 ReAct 风格执行器."""
    tools_by_name = {t.name: t for t in tools}
    bound_llm = llm.bind_tools(list(tools))
    messages = [SystemMessage(content=system_prompt)] + inputs["messages"]

    for round_idx in range(max_iters):
        # 1. 调 LLM (流式，支持 token 旁路)
        acc = None
        async for chunk in bound_llm.astream(messages):
            acc = chunk if acc is None else (acc + chunk)
            text = getattr(chunk, "content", "")
            if text:
                await emit_stream({"type": "step_token", "content": text})
        ai_msg = acc if isinstance(acc, AIMessage) else AIMessage(content=str(acc))
        messages.append(ai_msg)

        # 2. 提取 tool_calls
        raw_calls = getattr(ai_msg, "tool_calls", None) or []
        normalized = [tc for tc in (_normalize_tool_call(c) for c in raw_calls) if tc]
        if not normalized:
            break  # 无 tool_calls, 退出

        # 3. 权限检查 (deny 工具不执行)
        valid_calls, invalid_results = _check_permissions(normalized, decisions, tools_by_name)
        messages.extend(invalid_results)

        # 4. 分批 + 执行
        batches = partition_tool_calls(valid_calls, max_parallel=max_parallel)
        for is_safe, batch in batches:
            if is_safe and len(batch) > 1:
                tool_msgs = await asyncio.gather(
                    *(_safe_invoke_tool(tools_by_name[tc["name"]], tc) for tc in batch)
                )
            else:
                tool_msgs = [await _safe_invoke_tool(tools_by_name[tc["name"]], tc) for tc in batch]
            messages.extend(tool_msgs)

    return {"messages": messages}
```

---

### 第 8 步：`app/runtime/tool_filter.py`（161 行）

#### 解决什么问题？

全量工具有 22 个，但当前 Skill 只需要其中几个。如果把 22 个全给 LLM，它会：
1. 选错工具（token 浪费）
2. 调用不该调的工具（安全风险）

`tool_filter` 做两件事：
1. **过滤**：从 22 个工具中选出当前 Skill 能用的
2. **决策**：对每个工具生成 `PermissionDecision`（allow/deny），传给 `tool_runner` 在运行时执行

#### 暴露策略

- `allow` → 给 LLM 看，也允许调用
- `deny` → **不给 LLM 看**，LLM 想都想不到去调

这比"给 LLM 看但运行时拦截"更安全——LLM 不会浪费 token 去调一个被拒绝的工具。

#### 高危工具集合（派生自 TOOL_META）

```python
HIGH_RISK_TOOLS: set[str] = {
    name for name, meta in TOOL_META.items()
    if meta.risk_level == "high" or meta.destructive
}
NOTIFICATION_TOOLS: set[str] = {
    name for name, meta in TOOL_META.items()
    if meta.is_notification
}
```

**为什么是派生集合？** 新增工具只要在 `meta.py` 里标 `destructive=True`，自动进入高危集合。不需要手动维护。

**这两个集合被 `permissions.py` 延迟导入**：就是前面讲的循环依赖解决方案。

#### 主入口

```python
def filter_tools_for_skill(
    selected_skill_name: str | None,
    tools: list[BaseTool],
    *,
    mode: PermissionMode = PermissionMode.NORMAL,
) -> tuple[list[BaseTool], dict[str, PermissionDecision]]:
    """按 Skill + PermissionMode 过滤工具集.

    返回值:
      - visible_tools: 给 LLM bind_tools 用 (allow + ask, deny 不给看)
      - decisions:     运行时 tool_runner 用
    """
    registry = get_skill_registry()
    skill = registry.get_or_generic(selected_skill_name)
    allowed = set(skill.allowed_tools)

    # Step 1: 组装候选工具 (白名单 + 只读工具自动纳入)
    skill_tools = []
    seen = set()
    for tool in tools:
        if tool.name in seen:
            continue
        # 在白名单里 → 直接加入
        if tool.name in allowed:
            skill_tools.append(tool)
            seen.add(tool.name)
            continue
        # 不在白名单, 但是只读工具 → 自动加入 (避免 Skill 漏配查询工具)
        if get_meta(tool.name).read_only:
            skill_tools.append(tool)
            seen.add(tool.name)

    # Step 2: 权限决策
    decisions = {}
    for tool in skill_tools:
        decisions[tool.name] = evaluate_permission(
            tool.name, skill_allowed=allowed, mode=mode,
            block_high_risk=settings.guardrails_block_high_risk_tools,
            allow_notification=settings.guardrails_allow_notification_tools,
        )

    # Step 3: allow + ask 暴露给 LLM, deny 不暴露
    visible_tools = [t for t in skill_tools if decisions[t.name].behavior in ("allow", "ask")]
    return visible_tools, decisions
```

---

## 阶段 4：Skill 体系

> Skill-first 架构的核心，实现上下文收敛。

---

### 第 9 步：`app/skills/loader.py`（84 行）

#### 解决什么问题？

每个 Skill 定义在一个 `SKILL.md` 文件里，用 YAML frontmatter 存元数据，Markdown body 存 Playbook（标准操作手册）。`loader.py` 负责解析这个文件格式。

#### 核心设计

```python
import re
import yaml

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)", re.DOTALL)

def _split_frontmatter(text: str) -> tuple[dict, str]:
    """分离 YAML frontmatter 和 Markdown body.

    SKILL.md 格式:
        ---
        name: host_resource_diagnosis
        display_name: 主机资源诊断
        risk_level: medium
        allowed_tools:
          - get_local_cpu_memory
          - get_local_disk_usage
        ---
        ## 推荐排查步骤
        1. 使用 get_local_cpu_memory 查看 CPU 和内存
        2. ...
    """
    m = _FRONTMATTER_RE.match(text.strip())
    if not m:
        return {}, text
    meta = yaml.safe_load(m.group(1))
    if not isinstance(meta, dict):
        raise SkillLoadError("YAML frontmatter 必须是字典")
    return meta, m.group(2).strip()


def load_skill_from_file(path: str) -> Skill:
    """从 SKILL.md 文件加载 Skill."""
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    meta, playbook = _split_frontmatter(raw)
    return Skill(
        name=meta.get("name", ""),
        display_name=meta.get("display_name", ""),
        risk_level=meta.get("risk_level", "medium"),
        allowed_tools=meta.get("allowed_tools", []),
        playbook=playbook,  # Markdown body 就是 Playbook
    )
```

---

### 第 10 步：`app/skills/registry.py`（98 行）

#### 解决什么问题？

所有 Agent 节点通过它获取 Skill 定义。进程级单例，启动时扫描 `definitions/*/SKILL.md`。

#### 核心设计

```python
from pathlib import Path

GENERIC_SKILL_NAME = "generic_oncall"

class SkillRegistry:
    """Skill 注册表 — 进程级单例."""

    def __init__(self):
        self._skills: dict[str, Skill] = {}

    def register(self, skill: Skill) -> None:
        self._skills[skill.name] = skill

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def get_or_generic(self, name: str | None) -> Skill:
        """获取 Skill，找不到时回退到 generic_oncall."""
        if name and name in self._skills:
            return self._skills[name]
        return self._skills.get(GENERIC_SKILL_NAME, Skill.generic_fallback())

    def names(self) -> list[str]:
        return list(self._skills.keys())

    def all(self) -> list[Skill]:
        return list(self._skills.values())

    def to_router_menu(self) -> str:
        """生成 Router prompt 用的 Skill 菜单."""
        lines = []
        for s in self._skills.values():
            lines.append(f"- {s.name}: {s.display_name} ({s.risk_level})")
        return "\n".join(lines)


_registry: SkillRegistry | None = None

def get_skill_registry() -> SkillRegistry:
    global _registry
    if _registry is None:
        _registry = _scan_definitions()
    return _registry


def _scan_definitions() -> SkillRegistry:
    """扫描 definitions/*/SKILL.md, 注册所有 Skill."""
    registry = SkillRegistry()
    definitions_dir = Path(__file__).parent.parent.parent / "definitions"
    for skill_dir in definitions_dir.iterdir():
        skill_file = skill_dir / "SKILL.md"
        if skill_file.exists():
            skill = load_skill_from_file(str(skill_file))
            registry.register(skill)

    # 强制保证 generic_oncall 存在
    if GENERIC_SKILL_NAME not in registry.names():
        registry.register(Skill.generic_fallback())

    return registry
```

---

### 补充：`app/skills/models.py`

Skill 的数据模型：

```python
from pydantic import BaseModel, Field

class Skill(BaseModel):
    """一个 Skill 的完整定义."""
    name: str                          # snake_case 唯一标识
    display_name: str = ""             # 中文显示名
    risk_level: str = "medium"         # low / medium / high
    allowed_tools: list[str] = Field(default_factory=list)
    playbook: str = ""                 # Markdown 格式的 SOP

    def to_router_card(self) -> str:
        """生成 Router prompt 中的 Skill 卡片."""
        return f"### {self.name}\n{self.display_name}\n风险: {self.risk_level}"

    @staticmethod
    def generic_fallback() -> "Skill":
        return Skill(
            name=GENERIC_SKILL_NAME,
            display_name="通用 OnCall 诊断",
            risk_level="low",
            allowed_tools=["search_knowledge_base", "get_current_time"],
            playbook="## 通用排查\n1. 搜索知识库\n2. 汇总结论",
        )
```

---

## 阶段 5：状态定义

> LangGraph 图的共享状态，所有节点的通信协议。

---

### 第 11 步：`app/agents/state.py`（148 行）

#### 解决什么问题？

LangGraph 的图由 4 个节点组成，它们之间需要共享数据。`state.py` 定义了这个"共享状态"的结构。

#### LangGraph 的 reducer 机制

- **普通字段**（如 `input: str`）：节点返回新值时**覆盖**旧值
- **`Annotated[List, operator.add]` 字段**（如 `past_steps`）：节点返回新值时**追加**到旧值后面

**为什么 `past_steps` 用累加？** 因为每执行一步，新结果要追加到历史里，不能覆盖之前的。

**为什么 `plan` 用覆盖？** 因为 Replanner 会生成全新的剩余步骤列表，旧的 plan 整体替换。

```python
import operator
from typing import Annotated, List, Tuple, TypedDict
from pydantic import BaseModel, Field
from app.runtime.transitions import StateTransition


class TriedSkill(TypedDict, total=False):
    """已尝试过的 Skill 记录 (failure memory)."""
    skill: str       # 已试过的 skill name
    reason: str      # 被拒原因


class PlanExecuteState(TypedDict, total=False):
    """Plan-Execute 多智能体的共享状态."""

    # 基础
    input: str                                              # 用户原始输入 (不变)
    selected_skill: str                                     # Router 选中的 Skill
    skill_reason: str                                       # Router 选择理由

    # Plan-Execute 核心
    plan: List[str]                                         # 待执行步骤 (覆盖)
    past_steps: Annotated[List[Tuple[str, str]], operator.add]  # (步骤, 结果) 累加
    response: str                                           # 最终报告 (非空 → END)
    iteration: int                                          # 已执行步数

    # 权限
    permission_mode: str                                    # read_only / normal

    # 可观测性
    transition_history: Annotated[List[StateTransition], operator.add]

    # Skill Reroute
    reroute_count: int                                      # 已 reroute 次数
    tried_skills: Annotated[List[TriedSkill], operator.add] # 已试过 Skill 黑名单
    pending_reroute: bool                                   # Replanner 决定 reroute 的标记
```

#### 关键字段解读

**`response: str`**：
- 空字符串表示流程未结束
- 非空字符串表示 Replanner 已经生成最终报告
- `graph.py` 的 `should_end()` 函数检查 `response` 是否非空来决定是否终止

**`pending_reroute: bool`**：
- Replanner 发现方向不对时，设为 `True`
- `graph.py` 检测到这个标记后，路由回 Planner 而不是 Executor
- Planner 处理完后清除这个标记（设为 `False`）

**`tried_skills`**：
- 每次 reroute 时追加一条记录
- 代码层检查 LLM 提议的 `new_skill` 是否在黑名单里

#### Plan（Planner 的结构化输出）

```python
class Plan(BaseModel):
    """诊断计划: Planner 的结构化输出."""
    steps: List[str] = Field(
        ...,
        description="按顺序执行的步骤列表, 2-3 步为宜.",
    )
```

#### Act（Replanner 的结构化输出）

```python
class Act(BaseModel):
    """Replanner 的决策结果.

    用 is_finished 做 discriminator (不用 Union, 因为通义千问对 Union 兼容差).
    """
    is_finished: bool = Field(..., description="诊断是否完成.")
    plan: List[str] = Field(default_factory=list, description="剩余步骤.")
    response: str = Field(default="", description="最终报告 Markdown.")

    # Skill Reroute
    should_reroute: bool = Field(default=False, description="是否建议切换 Skill.")
    new_skill: str = Field(default="", description="要切换到的新 Skill name.")
    reroute_reason: str = Field(default="", description="切换原因.")
```

**为什么用 `is_finished` bool 而不是 `Union[Response, Plan]`？** 因为通义千问（Qwen）对 Union 类型兼容不佳，会返回字符串 `'Plan'` 而非对象。用单一 schema + bool discriminator 更稳定。

---

### 补充：`app/runtime/transitions.py`

每个节点执行完后，用 `make_transition()` 记录一条转换记录，写入 `state.transition_history`，方便前端展示诊断时间线。

```python
from datetime import datetime
from typing import TypedDict

# Reason 枚举 (按节点分组)
ROUTER_OK = "router_ok"
ROUTER_LLM_FAILED = "router_llm_failed"
ROUTER_FALLBACK_GENERIC = "router_fallback_generic"
ROUTER_OUT_OF_SCOPE = "router_out_of_scope"

PLANNER_OK = "planner_ok"
PLANNER_LLM_FAILED = "planner_llm_failed"
PLANNER_EMPTY_STEPS = "planner_empty_steps"

EXECUTOR_OK = "executor_ok"
EXECUTOR_MAX_STEPS = "executor_max_steps"
EXECUTOR_TOOL_ERROR = "executor_tool_error"

REPLANNER_CONTINUE = "replanner_continue"
REPLANNER_FINISHED_OK = "replanner_finished_ok"
REPLANNER_REROUTE = "replanner_reroute"
REPLANNER_REROUTE_BLOCKED = "replanner_reroute_blocked"
REPLANNER_MAX_STEPS_FORCE = "replanner_max_steps_force"
# ... 更多常量

class StateTransition(TypedDict, total=False):
    node: str       # 哪个图节点
    reason: str     # Reason 常量
    detail: str     # 人话说明
    ts: str         # ISO8601 时间戳

def make_transition(node: str, reason: str, detail: str = "") -> StateTransition:
    return {
        "node": node, "reason": reason, "detail": detail,
        "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
    }
```

---

## 阶段 6：四个 Agent 节点

> 按执行顺序逐个写，每写完一个就能理解一个完整环节。

---

### 第 12 步：`app/agents/skill_router.py`（178 行）

#### 解决什么问题？

用户输入"Redis 内存 98%"，Router 需要判断：这是运维问题吗？如果是，该用哪个 Skill？

#### 核心设计：双重兜底

1. LLM 正常返回 → 用 LLM 的结果
2. LLM 失败 → 关键词规则兜底
3. 关键词也匹配不上 → `generic_oncall`

**为什么需要关键词兜底？** LLM 可能超时、限流、返回格式错误。如果 Router 挂了，整个诊断流程就断了。关键词规则虽然粗糙，但 100% 可靠。

```python
from pydantic import BaseModel, Field
from app.agents.state import PlanExecuteState
from app.core.llm import get_chat_llm
from app.core.structured import ainvoke_structured


class SkillChoice(BaseModel):
    """Router LLM 的结构化输出."""
    is_oncall: bool = Field(default=True, description="是否属于 OnCall 范围")
    skill_name: str = Field(..., description="选中的 Skill name")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = Field(default="", description="选择理由")


# 关键词规则（兜底）
_ONCALL_KEYWORDS = (
    "告警", "故障", "异常", "报错", "打不开", "宕机", "挂了", "白屏", "不可用",
    "超时", "延迟", "慢", "卡顿", "重启", "崩溃", "排查", "诊断", "日志", "监控",
    "cpu", "memory", "disk", "oom", "error", "timeout", "redis", "mysql", "nginx",
)

_OUT_OF_SCOPE_KEYWORDS = (
    "动漫", "漫画", "电影", "电视剧", "游戏", "天气", "旅游", "美食", "菜谱",
)


def _looks_like_oncall_input(text: str) -> bool:
    """三层关键词逻辑: 排除无关 → 检查模糊故障 → 通用 OnCall."""
    normalized = (text or "").lower()
    if any(kw in normalized for kw in _OUT_OF_SCOPE_KEYWORDS):
        return False
    return any(kw in normalized for kw in _ONCALL_KEYWORDS)


async def skill_router_node(state: PlanExecuteState) -> PlanExecuteState:
    """Skill Router 节点 — 诊断流程入口."""
    user_input = state.get("input", "")
    registry = get_skill_registry()

    # 没有 Skill 可用
    if not registry.names():
        return {"selected_skill": "", "skill_reason": "registry empty"}

    # 只有兜底 Skill → 直接选
    non_generic = [n for n in registry.names() if n != GENERIC_SKILL_NAME]
    if not non_generic:
        return {"selected_skill": GENERIC_SKILL_NAME, "skill_reason": "仅有兜底 Skill"}

    # 调 LLM
    harness = get_agent_harness()
    llm = get_chat_llm(model=harness.router_model(), temperature=0, timeout=30)
    messages = harness.build_skill_router_messages(
        menu=registry.to_router_menu(), user_input=user_input, generic=GENERIC_SKILL_NAME,
    )

    try:
        choice = await ainvoke_structured(llm=llm, schema_cls=SkillChoice, messages=messages)
    except Exception as e:
        # LLM 失败 → 关键词规则兜底
        logger.exception(f"[Router] LLM 失败, 使用规则兜底: {e}")
        return _build_router_fallback_result(user_input)

    # 非 OnCall → 生成拒绝消息 → END
    if not choice.is_oncall:
        return {
            "selected_skill": GENERIC_SKILL_NAME,
            "response": _build_out_of_scope_response(user_input),
        }

    # 正常返回
    return {
        "selected_skill": choice.skill_name,
        "skill_reason": choice.reason,
    }
```

---

### 第 13 步：`app/agents/planner.py`（100 行）

#### 解决什么问题？

Router 选好了 Skill（比如 `host_resource_diagnosis`），Planner 需要把用户问题拆成 2-3 步可执行的诊断计划。

#### Skill-first 的核心

Planner 不是拿到全量 SOP，而是只拿到当前 Skill 的 Playbook。比如主机资源诊断的 Playbook：

```markdown
## 推荐排查步骤
1. 使用 get_local_cpu_memory 查看 CPU 和内存使用率
2. 使用 get_local_disk_usage 查看磁盘使用情况
3. 汇总诊断结论
```

LLM 基于这个 Playbook 生成具体步骤。这就是为什么 Planner prompt tokens 从 9098 降到 575——只加载相关 SOP，不是全量。

```python
from app.agents.state import Plan, PlanExecuteState
from app.core.llm import get_chat_llm
from app.core.structured import ainvoke_structured
from app.runtime.agent_harness import get_agent_harness


async def plan_node(state: PlanExecuteState) -> PlanExecuteState:
    """Planner 节点."""
    user_input = state["input"]
    skill_name = state.get("selected_skill", "")

    skill = get_skill_registry().get_or_generic(skill_name)

    # 构建 prompt (注入 Playbook)
    harness = get_agent_harness()
    llm = get_chat_llm(model=harness.planner_model(), temperature=0, timeout=30)

    messages = harness.build_planner_messages(
        user_input=user_input,
        skill_display_name=skill.display_name,
        skill_playbook=skill.playbook,  # ← Skill-first: 只注入当前 Skill 的 SOP
    )

    # 调 LLM
    try:
        plan = await ainvoke_structured(llm=llm, schema_cls=Plan, messages=messages)
    except Exception as e:
        return {
            "plan": harness.planner_fallback_plan("llm_failed"),
            "iteration": 0,
            "pending_reroute": False,  # 清标记
            "transition_history": [make_transition("planner", PLANNER_LLM_FAILED, str(e))],
        }

    if not plan.steps:
        return {
            "plan": harness.planner_fallback_plan("empty_plan"),
            "iteration": 0,
            "pending_reroute": False,
        }

    return {
        "plan": plan.steps,
        "iteration": 0,
        "pending_reroute": False,  # 清标记！
    }
```

#### 关键点

1. **`temperature=0`**：保证同样输入生成同样计划。Planner 需要稳定性，不能每次随机。

2. **`pending_reroute=False`**：每条返回路径都清这个标记。因为 Replanner 设 `pending_reroute=True` 后路由回 Planner，Planner 处理完必须清除，否则下一轮 Replanner 会误以为又要 reroute。

3. **`harness.planner_fallback_plan("llm_failed")`**：LLM 失败时的兜底计划。返回 `["查询知识库, 寻找类似问题的处理经验", "汇总现有信息, 给出诊断结论"]`，至少能让流程继续。

---

### 第 14 步：`app/agents/executor.py`（178 行）

#### 解决什么问题？

Planner 生成了计划 `["查CPU", "查内存", "汇总结论"]`，Executor 负责执行 `plan[0]`（"查CPU"）。它需要：
1. 过滤工具（当前 Skill 能用哪些）
2. 调 LLM + 工具执行当前步骤
3. 把结果追加到 `past_steps`

#### 核心设计

**工具缓存**：Executor 每步都调一次，如果每次都重新创建 LLM 实例和工具列表，浪费时间。用 `(skill, tool_names, runner_mode, perm_mode)` 做缓存 key，相同配置复用。

**双模式**：`parallel`（默认，走 `run_parallel_agent`）和 `serial`（fallback，走 LangChain 的 `create_agent`）。

```python
from app.runtime.tool_filter import filter_tools_for_skill
from app.runtime.tool_runner import run_parallel_agent
from app.tools.mcp_loader import get_all_tools

_agent_cache: dict[tuple, any] = {}


def _get_executor(selected_skill_name, perm_mode):
    """获取 (runner_mode, executor, tools, decisions), 带缓存."""
    tools, decisions = filter_tools_for_skill(
        selected_skill_name, get_all_tools(), mode=perm_mode
    )
    tool_names = tuple(t.name for t in tools)

    harness = get_agent_harness()
    runner_mode = "parallel" if harness.executor_parallel_enabled() else "serial"
    cache_key = (selected_skill_name or "", tool_names, runner_mode, perm_mode.value)

    if cache_key not in _agent_cache:
        if runner_mode == "parallel":
            llm = get_chat_llm(model=harness.executor_model(), temperature=0, streaming=True)
            _agent_cache[cache_key] = (llm, tools)
        else:
            _agent_cache[cache_key] = create_agent(...)

    return runner_mode, _agent_cache[cache_key], tools, decisions


async def execute_node(state: PlanExecuteState) -> PlanExecuteState:
    """Executor 节点."""
    plan = state.get("plan", [])
    if not plan:
        return {}

    current_step = plan[0]
    iteration = state.get("iteration", 0) + 1

    # 防死循环
    if iteration > get_agent_harness().max_agent_steps():
        return {
            "past_steps": [(current_step, "[超过最大步数, 强制中止]")],
            "iteration": iteration,
        }

    # 执行
    runner_mode, executor, tools, decisions = _get_executor(
        state.get("selected_skill", ""), parse_permission_mode(state.get("permission_mode"))
    )

    try:
        if runner_mode == "parallel":
            llm, tools_list = executor
            result = await run_parallel_agent(
                llm=llm, tools=tools_list,
                system_prompt=get_agent_harness().executor_system_prompt(),
                inputs={"messages": [("user", task_prompt)]},
                decisions=decisions,
            )
            output = _extract_ai_content(result["messages"])
        else:
            result = await executor.ainvoke({"messages": [("user", task_prompt)]})
            output = _extract_ai_content(result["messages"])
    except Exception as e:
        output = f"[执行失败: {type(e).__name__}: {e}]"

    return {
        "past_steps": [(current_step, output)],
        "iteration": iteration,
    }
```

---

### 第 15 步：`app/agents/replanner.py`（427 行）

#### 解决什么问题？

Executor 执行完一步后，Replanner 需要评估：证据够了吗？方向对吗？然后三选一：
1. **出报告**（`is_finished=true`）→ 用强模型写高质量报告 → END
2. **继续**（`is_finished=false`）→ 更新 plan → 回 Executor
3. **切 Skill**（`should_reroute=true`）→ 校验合法性 → 回 Planner

#### 核心设计

**模型分层**：Replanner 用快模型（qwen-turbo）做三选一决策，报告用强模型（qwen-max）写。因为决策是"简单判断"，报告是"高质量生成"。

**快路径**：在调 LLM 之前，Harness 先判断能不能跳过——plan 还剩很多步且上一步没失败 → 直接继续，不调 LLM。这就是减少 60-80% Replanner 延迟的核心。

#### 五块结构

**块 1：辅助函数**

```python
def _last_step_failed(past_steps: list[tuple[str, str]]) -> bool:
    """检查最后一步是否失败."""
    if not past_steps:
        return False
    _, result = past_steps[-1]
    head = (result or "")[:50]
    return head.startswith("[执行失败") or head.startswith("[超过最大步数")
```

**块 2：报告合成（模型分层）**

```python
async def _synthesize_final_report(user_input, past_steps, current_time, draft="") -> str:
    """用 report_model 写高质量最终报告.

    模型分层: Replanner 用快模型做决策, 报告用强模型写.
    如果 report_model 和 replanner 同型号且草稿非空, 跳过二次合成省一次调用.
    """
    harness = get_agent_harness()
    report_model = harness.report_model()
    decide_model = harness.replanner_model()

    # 同模型且有草稿 → 直接用草稿, 省一次调用
    if report_model == decide_model and draft.strip():
        return draft

    llm = get_chat_llm(model=report_model, temperature=0.2, timeout=45)
    resp = await llm.ainvoke(harness.build_report_messages(...))
    return resp.content or draft
```

**块 3：Skill Reroute 校验**

```python
def _validate_reroute(state, act) -> tuple[bool, str]:
    """代码层校验 LLM 提议的 reroute 是否合法.

    6 个门槛 (任一不过都拒绝):
      1. should_reroute=true 且 new_skill 非空
      2. past_steps >= min_reroute_past_steps (至少执行了几步才能判断方向)
      3. new_skill 不在 tried_skills 黑名单里
      4. new_skill 在 SkillRegistry 里存在
      5. reroute_count < max_reroute_count
      6. new_skill != current_skill (不能切回自己)
    """
    if not act.should_reroute or not act.new_skill:
        return False, "should_reroute=false 或 new_skill 为空"

    if len(state.get("past_steps", [])) < 2:
        return False, "past_steps 不足, 无法判断方向"

    tried = {ts.get("skill") for ts in state.get("tried_skills", [])}
    if act.new_skill in tried:
        return False, f"{act.new_skill} 已在黑名单"

    registry = get_skill_registry()
    if not registry.get(act.new_skill):
        return False, f"{act.new_skill} 不存在"

    if state.get("reroute_count", 0) >= 2:
        return False, "已达 reroute 上限"

    if act.new_skill == state.get("selected_skill"):
        return False, "不能切回当前 Skill"

    return True, "校验通过"
```

**块 4：强制收尾（兜底）**

```python
def _force_summary(state, reason) -> PlanExecuteState:
    """达到上限或异常时, 用模板生成兜底报告."""
    past_steps = state.get("past_steps", [])
    evidence = "\n".join(f"- {step}: {result[:200]}" for step, result in past_steps)
    report = f"""# 故障诊断报告

**生成时间**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## 已收集证据
{evidence or "(无)"}

## 结论
诊断流程因 {reason} 被强制终止。请基于上述证据人工判断。
"""
    return {"response": report, "plan": []}
```

**块 5：主节点函数**

```python
async def replan_node(state: PlanExecuteState) -> PlanExecuteState:
    """Replanner 节点 — 三向路由."""
    harness = get_agent_harness()

    # ---- 快路径: 跳过 LLM ----
    pre = harness.evaluate_replanner_pre_llm(state)
    if pre.action == "continue_fast_path":
        plan = state.get("plan", [])
        return {
            "plan": plan[1:],  # 去掉已执行的 plan[0]
            "transition_history": [make_transition("replanner", REPLANNER_CONTINUE, "fast_path")],
        }

    # ---- 强制收尾 ----
    if state.get("iteration", 0) >= harness.max_agent_steps():
        return _force_summary(state, "达到最大步数")

    # ---- 调 LLM 做决策 ----
    llm = get_chat_llm(model=harness.replanner_model(), temperature=0, timeout=30)
    messages = harness.build_replanner_messages(...)

    try:
        act = await ainvoke_structured(llm=llm, schema_cls=Act, messages=messages)
    except Exception as e:
        return _force_summary(state, f"LLM 失败: {e}")

    # ---- 三向路由 ----

    # 1. 切 Skill
    if act.should_reroute:
        ok, reason = _validate_reroute(state, act)
        if ok:
            return {
                "pending_reroute": True,
                "reroute_count": state.get("reroute_count", 0) + 1,
                "tried_skills": [{"skill": state.get("selected_skill"), "reason": act.reroute_reason}],
                "selected_skill": act.new_skill,
                "transition_history": [make_transition("replanner", REPLANNER_REROUTE, act.reroute_reason)],
            }
        else:
            logger.warning(f"[Replanner] reroute 被拒: {reason}")

    # 2. 完成 → 出报告
    if act.is_finished:
        report = await _synthesize_final_report(
            user_input=state["input"],
            past_steps=state.get("past_steps", []),
            current_time=_current_report_time(),
            draft=act.response,
        )
        return {
            "response": _ensure_report_time(report, _current_report_time()),
            "plan": [],
            "transition_history": [make_transition("replanner", REPLANNER_FINISHED_OK)],
        }

    # 3. 继续
    if not act.plan:
        return _force_summary(state, "is_finished=false 但 plan 为空")

    return {
        "plan": act.plan,
        "transition_history": [make_transition("replanner", REPLANNER_CONTINUE, f"剩余 {len(act.plan)} 步")],
    }
```

---

## 阶段 7：图编排与服务层

> 把所有节点串起来，对外提供服务。

---

### 第 16 步：`app/agents/graph.py`（128 行）

#### 解决什么问题？

4 个节点（Router/Planner/Executor/Replanner）需要按什么顺序执行？哪些地方有条件分支？

#### 图结构

```
START → skill_router → (route_after_skill) → planner → executor → replanner → (should_end)
                                    ↓                                          ↓      ↓      ↓
                                   END                                    executor  planner  END
                                                                          (继续)  (reroute) (终止)
```

两个条件边：
1. `route_after_skill`：Router 之后 — 有 response（非 OnCall）→ END，否则 → Planner
2. `should_end`：Replanner 之后 — 有 response → END，pending_reroute → Planner，否则 → Executor

```python
from langgraph.graph import END, START, StateGraph
from app.agents.executor import execute_node
from app.agents.planner import plan_node
from app.agents.replanner import replan_node
from app.agents.skill_router import skill_router_node
from app.agents.state import PlanExecuteState


def should_end(state: PlanExecuteState) -> str:
    """Replanner 之后的条件边: 三向路由.

    优先级:
      1. response 非空 → END (诊断完成)
      2. pending_reroute=True → planner (切 Skill 重新规划)
      3. plan 为空 + 无 response → END (防死循环)
      4. 默认 → executor (继续执行下一步)
    """
    if state.get("response"):
        return END
    if state.get("pending_reroute"):
        return "planner"
    if not state.get("plan"):
        return END
    return "executor"


def route_after_skill(state: PlanExecuteState) -> str:
    """Router 之后: 有 response → END, 否则 → Planner."""
    if state.get("response"):
        return END
    return "planner"


def build_aiops_graph():
    """构建并编译 AIOps 图."""
    workflow = StateGraph(PlanExecuteState)

    # 注册 4 个节点
    workflow.add_node("skill_router", skill_router_node)
    workflow.add_node("planner", plan_node)
    workflow.add_node("executor", execute_node)
    workflow.add_node("replanner", replan_node)

    # 注册边
    workflow.add_edge(START, "skill_router")
    workflow.add_conditional_edges("skill_router", route_after_skill, {"planner": "planner", END: END})
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "replanner")
    workflow.add_conditional_edges("replanner", should_end, {
        "executor": "executor", "planner": "planner", END: END,
    })

    return workflow.compile()
```

#### 关键点

1. **`StateGraph(PlanExecuteState)`**：告诉 LangGraph 这个图的状态结构。

2. **`workflow.compile()`**：编译一次后所有请求复用。

3. **`should_end` 的四向路由**：response 非空 → END，pending_reroute → planner，plan 为空 → END，默认 → executor。

---

### 第 17 步：`app/services/aiops_service.py`（274 行）

#### 解决什么问题？

`graph.astream()` 输出的是 LangGraph 内部格式，前端需要的是统一的 SSE 事件格式。`aiops_service.py` 做这个转换。

#### 核心设计

**双通道事件**：
1. **节点事件**：graph 每完成一个节点，输出 `{node_name: node_output}`
2. **token 事件**：tool_runner 通过 `stream_sink.emit()` 推送的 token/工具调用事件

两个通道通过 `asyncio.Queue` 合并，统一 yield 给前端。

**并发控制**：`_agent_semaphore` 限制最多 2 个诊断同时跑，防止 LLM API 过载。

```python
import asyncio
from app.agents.graph import build_aiops_graph

_agent_semaphore = asyncio.Semaphore(2)  # 最多 2 个并发诊断
_compiled_graph = None

def _get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_aiops_graph()
    return _compiled_graph


async def stream_diagnose(user_input: str, *, permission_mode: str = "normal"):
    """流式诊断 — yield SSE 事件.

    双通道:
      1. graph.astream() 的节点事件
      2. stream_sink 的 token/工具事件 (通过 asyncio.Queue)
    """
    async with _agent_semaphore:
        graph = _get_graph()
        initial_state = {
            "input": user_input,
            "permission_mode": permission_mode,
        }

        # 启动 graph 流式执行
        async for event in graph.astream(initial_state, stream_mode="updates"):
            for node_name, node_output in event.items():
                sse_event = _convert_node_event(node_name, node_output)
                if sse_event:
                    yield sse_event

        # 结束事件
        yield {"type": "done"}


def _convert_node_event(node_name: str, output: dict) -> dict | None:
    """把 LangGraph 节点输出转换成 SSE 事件."""
    if node_name == "skill_router":
        return {
            "type": "skill_selected",
            "skill": output.get("selected_skill", ""),
            "reason": output.get("skill_reason", ""),
        }
    elif node_name == "planner":
        return {
            "type": "plan_generated",
            "steps": output.get("plan", []),
        }
    elif node_name == "executor":
        past = output.get("past_steps", [])
        if past:
            step, result = past[-1]
            return {"type": "step_completed", "step": step, "result": result}
    elif node_name == "replanner":
        if output.get("response"):
            return {"type": "report", "content": output["response"]}
        elif output.get("pending_reroute"):
            return {"type": "reroute", "new_skill": output.get("selected_skill", "")}
        else:
            return {"type": "replan", "remaining_steps": len(output.get("plan", []))}
    return None
```

---

## 验证与测试

### 每个阶段写完后验证

```bash
# 阶段 1
python -c "from app.config import settings; print(settings.app_name)"
python -c "from app.tools.meta import get_meta; print(get_meta('docker_restart').destructive)"

# 阶段 2
python -c "from app.core.llm import get_chat_llm; print(type(get_chat_llm()).__name__)"
python -c "from app.core.reranker import rerank_docs; print('ok')"

# 阶段 3
python -c "from app.runtime.agent_harness import get_agent_harness; print('ok')"
python -c "from app.runtime.permissions import evaluate_permission; print('ok')"
python -c "from app.runtime.tool_runner import partition_tool_calls; print('ok')"
python -c "from app.runtime.tool_filter import filter_tools_for_skill; print('ok')"

# 阶段 4
python -c "from app.skills.registry import get_skill_registry; print(get_skill_registry().names())"

# 阶段 5
python -c "from app.agents.state import PlanExecuteState; print('ok')"

# 阶段 6
python -c "from app.agents.skill_router import skill_router_node; print('ok')"
python -c "from app.agents.planner import plan_node; print('ok')"
python -c "from app.agents.executor import execute_node; print('ok')"
python -c "from app.agents.replanner import replan_node; print('ok')"

# 阶段 7
python -c "from app.agents.graph import build_aiops_graph; g = build_aiops_graph(); print(type(g).__name__)"
```

### 端到端测试

```bash
# 启动服务
python -m app.main

# 发送测试告警
python scripts/mock_alert.py --alert "Redis 内存使用率 98%，请排查"
```

---

## 核心设计模式总结

| 模式 | 位置 | 作用 |
|------|------|------|
| **fail-closed** | meta.py, permissions.py | 未登记工具默认保守处理 |
| **三层防御** | permissions.py | Skill 白名单 → Mode 限制 → Guardrails 黑名单 |
| **模型分层** | agent_harness.py, replanner.py | 快模型做决策，强模型写报告 |
| **快路径** | agent_harness.py, replanner.py | plan 充足时跳过 LLM，减少 60-80% 延迟 |
| **Skill-first** | planner.py | 只注入当前 Skill 的 Playbook，tokens 降 93.5% |
| **并行切批** | tool_runner.py | 只读工具 asyncio.gather，4.88x 加速 |
| **异常隔离** | tool_runner.py | 单工具失败不影响同批其他工具 |
| **双重兜底** | skill_router.py | LLM 失败 → 关键词规则 → generic_oncall |
| **Skill Reroute** | replanner.py | LLM 提议 + 代码校验（6 门槛） |
| **声明式路由** | graph.py | conditional_edges 替代 if-else |
| **双通道 SSE** | aiops_service.py | 节点事件 + token 事件合并推给前端 |
| **结构化输出** | structured.py | LLM 返回 JSON → Pydantic 校验 |
| **reducer 累加** | state.py | Annotated[List, operator.add] 追加不覆盖 |
| **延迟导入** | permissions.py | 避免 permissions ↔ tool_filter 循环依赖 |

---

> 本文档基于从零手写 17 个核心文件的完整学习过程整理。
> 每个文件的设计思路、核心代码和关键决策都有详细讲解。
> 建议按阶段顺序阅读，每读完一个阶段就动手写对应的代码。



RAG（Retrieval-Augmented Generation）在本项目中有两条路径：写入路径（文档入库）和读取路径（检索生成）。完整流程如下：

全景图

╔══════════════════════════════════════════════════════════════════╗
║                     写入路径 (Ingestion)                         ║
║                                                                  ║
║  上传 PDF/MD/TXT                                                 ║
║       ↓                                                          ║
║  ① dispatcher    分类文件类型 (pdf/md/txt)                       ║
║       ↓                                                          ║
║  ② pdf_parser    PDF → Markdown + 图片 (MinerU 云端 API)        ║
║       ↓                                                          ║
║  ③ image_processor 图片 → VLM 语义描述 (qwen-vl-max)            ║
║       ↓                                                          ║
║  ④ smart_splitter  Markdown → 智能分块 (标题树 + 段落切分)       ║
║       ↓                                                          ║
║  ⑤ entity_extractor LLM 提取文档主体 (item_name)                ║
║       ↓                                                          ║
║  ⑥ embedder      text → dense 向量 (text-embedding-v4)          ║
║       ↓                                                          ║
║  ⑦ milvus_store  写入 Milvus (HNSW + COSINE 索引)               ║
╚══════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════╗
║                     读取路径 (Retrieval + Generation)             ║
║                                                                  ║
║  用户提问 / Agent 调用 search_knowledge_base                     ║
║       ↓                                                          ║
║  ① embed_query   query → dense 向量                             ║
║       ↓                                                          ║
║  ② dense_search  Milvus HNSW ANN 检索 top-k                    ║
║       ↓                                                          ║
║  ③ reranker      cross-encoder 精排 (gte-rerank-v2)             ║
║       ↓                                                          ║
║  ④ build_context 拼接来源/章节/截断 → context 字符串             ║
║       ↓                                                          ║
║  ⑤ LLM 生成     注入 context + 问题 → 流式回答                  ║
╚══════════════════════════════════════════════════════════════════╝
写入路径：7 步文档入库
Step 1：dispatcher.py — 文件分类

def classify_file(filename: str) -> FileType:
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":    return "pdf"
    if ext in (".md", ".markdown"): return "markdown"
    return "text"
PDF 走 MinerU 解析，Markdown 直接读取，TXT 直接读取。

Step 2：pdf_parser.py — PDF 解析
调用 MinerU 云端 API：

上传 PDF 字节
轮询任务状态
下载结果 ZIP（包含 .md + 图片文件）
为什么用云端？ PDF 解析需要 OCR、表格识别、版面分析，本地部署 MinerU 太重。云端 API 按页计费，轻量。

Step 3：image_processor.py — 图片语义理解

图片 → 上传 MinIO → 调 DashScope VLM (qwen-vl-max) → 生成语义描述 → 替换 Markdown 中的图片链接
为什么？ 向量检索只能搜文本。如果文档里有"错误截图"、"架构图"，不处理就丢失了。VLM 把图片转成文字描述，融入文档。

Step 4：smart_splitter.py — 智能分块（最核心）
这是整个 RAG 质量的关键。不是简单按字数切，而是：


原始 Markdown:
  # Redis 故障排查
  ## 2.1 内存问题
  Redis 内存使用率超过 90% 时...
  
  ## 2.2 连接问题
  连接超时通常是...
解析标题树：


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

def _parse_sections(content: str) -> list[Section]:
    """按标题层级拆分为 Section 列表."""
    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.+)$", line)
        if m:
            # 遇到新标题, 先 flush 之前的内容
            level = len(m.group(1))
            title = m.group(2).strip()
            # 弹出同级或更低级的标题
            while level_stack and level_stack[-1] >= level:
                heading_stack.pop()
                level_stack.pop()
            heading_stack.append(title)
切分策略（三级降级）：


段落切分 (双换行 \n\n)
    ↓ 超长?
句子切分 (按句号/问号/感叹号)
    ↓ 还超长?
字符硬切 (最后手段)
标题路径前缀：每个 chunk 自动带上 【Redis 故障排查-内存问题】，让检索时上下文完整。


# 每个 chunk 的格式:
# 【Redis 故障排查-内存问题】
# Redis 内存使用率超过 90% 时, 建议先检查 maxmemory 配置...
为什么这样设计？

按段落切：保留语义完整性（一个段落通常讲一个点）
标题前缀：解决"切片后丢失上下文"的问题。单独搜"内存使用率超过 90%"可能匹配不到，但加上"Redis 故障排查-内存问题"就精准了
合并过短 chunk：避免碎片化（太短的 chunk 没有足够语义）
Step 5：entity_extractor.py — 主体识别
取文档前 1500 字符，用 LLM 提取核心主体：


"Redis 集群故障排查" → "Redis"
"iPhone 17 Pro Max 用户手册" → "iPhone 17 Pro Max"
"常见告警处理 SOP" → "通用运维文档"
为什么？ 文档切片常省略主语（如"重量为 200g"），跨文档检索时指代不明。item_name 作为全局元数据，提升检索精度。

Step 6：embedder.py — 向量化
调用 DashScope text-embedding-v4，把文本转成 1024 维向量：


def concat_for_embedding(item_name: str, content: str) -> str:
    """拼接 item_name 与 content 用于编码."""
    if not item_name or item_name in ("通用运维文档", "未知"):
        return content
    return f"{item_name}: {content}"
关键设计：embedding 时把 item_name 拼在 content 前面。这样"Redis 内存问题"的向量会更接近"Redis"的语义空间，提升检索相关性。

Step 7：milvus_store.py — Milvus 持久化

# Schema
fields = [
    FieldSchema(name="pk", dtype=INT64, is_primary=True, auto_id=True),
    FieldSchema(name="content", dtype=VARCHAR, max_length=65535),   # 分块文本
    FieldSchema(name="source", dtype=VARCHAR, max_length=512),      # 来源文件名
    FieldSchema(name="chapter", dtype=VARCHAR, max_length=1024),    # 标题路径
    FieldSchema(name="item_name", dtype=VARCHAR, max_length=256),   # 文档主体
    FieldSchema(name="chunk_index", dtype=INT64),                   # 块序号
    FieldSchema(name="h1/h2/h3", dtype=VARCHAR),                   # 各级标题
    FieldSchema(name="dense_vector", dtype=FLOAT_VECTOR, dim=1024), # 向量
]

# 索引: HNSW + COSINE
col.create_index("dense_vector", {
    "index_type": "HNSW",
    "metric_type": "COSINE",
    "params": {"M": 8, "efConstruction": 64},
})
HNSW + COSINE：HNSW（Hierarchical Navigable Small World）是一种近似最近邻算法，COSINE 是余弦相似度。比暴力搜索快 100x，精度损失 < 1%。

读取路径：检索 + 生成
场景 A：Agent 调用 search_knowledge_base 工具
Agent 在诊断过程中需要查知识库：


@tool
async def search_knowledge_base(query: str) -> str:
    """搜索运维知识库."""
    emb = await embed_query(query)           # query → 向量
    docs = await dense_search(emb.dense, k=3)  # Milvus ANN 检索 top-3
    # 格式化返回
    chunks = []
    for i, doc in enumerate(docs, 1):
        header = f"### 片段 {i} | 来源: {source} | 章节: {chapter}"
        chunks.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(chunks)
这是 Agent 模式：Agent 自己决定什么时候搜、搜什么。结果直接作为工具返回值注入 Agent 的对话上下文。

场景 B：RAG 对话（rag_service.py）
用户直接和知识库聊天，完整流水线：


用户: "Redis 内存满了怎么处理？"
         ↓
① 查询改写 (memory.py)
   "它最近怎么样？" → "Redis 内存使用率最近的趋势"
         ↓
② 知识检索 (retrieval.py)
   embed_query → dense_search → build_context
         ↓
③ Reranker 精排 (reranker.py)
   gte-rerank-v2 cross-encoder → top-3
         ↓
④ LLM 生成 (rag_service.py)
   System prompt + context + question → 流式回答
         ↓
⑤ 写入会话记忆 (chat_memory.py)
   Redis 存储消息列表 + 摘要
① 查询改写

# app/services/rag/memory.py
async def rewrite_question(question, summary, recent_messages):
    """用 LLM 把代词/省略补全."""
    # "它最近怎么样？" + 历史里在聊 Redis
    # → "Redis 内存使用率最近的趋势"
为什么？ 多轮对话中用户会说"它"、"这个"、"继续"，不改写就搜不准。

② 知识检索

# app/services/rag/retrieval.py
async def build_context(question, top_k) -> tuple[str, int, list[str], list[dict]]:
    emb = await embed_query(question)       # query → 1024 维向量
    docs = await dense_search(emb.dense, k=top_k)  # Milvus HNSW ANN

    chunks = []
    for i, doc in enumerate(docs, 1):
        header = f"## 来源 {i} | {source} | 章节: {chapter}"
        truncated = doc.page_content[:800]  # 单片段截断 800 字
        chunks.append(f"{header}\n{truncated}")

    return "\n\n".join(chunks), len(docs), sources, hits_meta
截断 800 字：单个片段太长会挤占其他片段的空间。800 字足以承载一个 SOP 章节要点。

③ Reranker 精排
向量检索（bi-encoder）是粗召回，Reranker（cross-encoder）是精排：


query + doc_1 → cross-encoder → relevance_score: 0.95
query + doc_2 → cross-encoder → relevance_score: 0.82
query + doc_3 → cross-encoder → relevance_score: 0.31
→ 按分数重排，取 top-3
降级：Reranker API 不可用时，直接用向量检索的原始排序。

④ LLM 生成

# app/services/rag_service.py
messages = [
    SystemMessage(content=harness.rag_system_prompt()),
    *history_to_messages(recent_messages),  # 会话历史
    HumanMessage(content=user_prompt),       # context + question
]

async for chunk in llm.astream(messages):
    yield {"type": "token", "content": chunk.content}
⑤ 会话记忆

# Redis 存储
session:{session_id} = {
    "messages": [
        {"role": "user", "content": "Redis 内存满了"},
        {"role": "assistant", "content": "建议检查 maxmemory..."}
    ],
    "summary": "用户在排查 Redis 内存问题",  # 早期消息的摘要
}
摘要机制：消息太多时，早期消息会被 LLM 压缩成摘要，只保留最近 N 条原文。控制 token 预算。

RAG 在 Multi-Agent 中的位置

用户告警 → Skill Router → Planner → Executor → Replanner → 报告
                                      ↓
                              search_knowledge_base(query)
                                      ↓
                              embed_query → dense_search → rerank
                                      ↓
                              返回相关 SOP 片段
                                      ↓
                              Agent 基于片段做诊断推理
两个 RAG 场景的区别：

RAG 对话 (rag_service.py)	Agent 内部 (knowledge_tool.py)
谁决定搜什么	用户直接问	Agent 自己判断
改写	有（多轮对话改写）	无（Agent 自己组织 query）
Reranker	有	无（直接 top-k）
生成	RAG 服务自己调 LLM	Agent 的 ReAct 循环里
会话记忆	Redis 持久化	Agent 的 past_steps
一句话总结
写入路径：PDF/MD → 解析 → 图片理解 → 智能分块（标题树 + 段落）→ 实体提取 → 向量化 → Milvus 入库

读取路径：query → 向量化 → HNSW ANN 检索 → Reranker 精排 → 拼接 context → LLM 生成回答