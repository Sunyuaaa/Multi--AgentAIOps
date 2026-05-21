"""RAG 知识库聊天服务 (流式编排).

流程: query 改写 → 知识库检索 → LLM 流式回答 → 写入会话记忆
"""

from __future__ import annotations

import time
from typing import AsyncIterator

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.config import settings
from app.core.llm import get_chat_llm
from app.runtime.agent_harness import HarnessUsageStats, get_agent_harness
import app.services.chat_memory as chat_memory
from app.services.rag.memory import rewrite_question
from app.services.rag.retrieval import build_context
from app.services.rag.utils import content_to_text, history_to_messages


def _retrieval_mode_label() -> str:
    """根据开关拼一个 'Hybrid BM25+RRF → Rerank' 风格的标签, 给前端展示."""
    bits = []
    if settings.rag_hybrid_enabled:
        bits.append("Hybrid BM25+RRF")
    if settings.rag_rerank_enabled:
        bits.append("Rerank")
    return " → ".join(bits) if bits else "Vector Only"


def _supports_thinking(model_name: str) -> bool:
    name = (model_name or "").lower()
    return any(tag in name for tag in ("qwen3", "qwen-plus", "qwen-max-latest", "qwq", "qvq"))


async def stream_chat(
    question: str,
    *,
    session_id: str = "default",
    top_k: int | None = None,
) -> AsyncIterator[dict]:
    """流式 RAG 聊天, yield 事件:
      - progress : 阶段提示
      - thinking : 推理链 token (qwen3 等)
      - token    : LLM 输出 token
      - error    : 异常
    """
    top_k = top_k or settings.rag_top_k
    logger.info(f"[rag] session={session_id} | question={question[:80]}... | top_k={top_k}")

    total_t0 = time.perf_counter()
    t0 = total_t0

    def progress(
        stage: str, label: str, detail: str = "",
        *, mark_start: bool = False, data: dict | None = None,
    ) -> dict:
        nonlocal t0
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        if mark_start:
            t0 = time.perf_counter()
        return {
            "type": "progress", "stage": stage, "label": label,
            "detail": detail, "elapsed_ms": elapsed_ms, "data": data or {},
        }

    session = await chat_memory.load_session(session_id)
    summary = session.get("summary") or ""
    recent_messages = session.get("recent_messages") or []

    # ---------- Stage 1: Query rewrite ----------
    need_rewrite = bool(
        settings.rag_chat_memory_enabled
        and settings.rag_chat_rewrite_enabled
        and (recent_messages or summary)
    )
    if need_rewrite:
        yield progress("rewrite", "正在改写查询", "融合历史上下文与指代补全", mark_start=True)
    rewritten_question = await rewrite_question(
        question, summary=summary, recent_messages=recent_messages,
    )
    if need_rewrite:
        rewrite_data = {"original": question, "rewritten": rewritten_question}
        label = "查询已改写" if rewritten_question != question else "查询无需改写"
        yield progress("rewrite_done", label, rewritten_question[:80], mark_start=True, data=rewrite_data)

    # ---------- Stage 2: 知识库检索 ----------
    mode_text = _retrieval_mode_label()
    yield progress(
        "retrieve", "正在检索知识库", f"top_k={top_k} · {mode_text}",
        mark_start=True, data={"top_k": top_k, "mode": mode_text},
    )

    try:
        context, hits, sources, hits_meta = await build_context(rewritten_question, top_k)
    except Exception as exc:
        logger.exception(f"[rag] 知识库检索失败, 启用降级: {exc}")
        fallback = get_agent_harness().rag_fallback(stage="retrieve", exc=exc)
        context = fallback["context"]
        hits = 0
        sources = fallback["sources"]
        hits_meta = fallback["hits_meta"]
        yield progress(
            "retrieve_degraded", "知识库检索降级", fallback["event_data"]["error_type"],
            mark_start=True, data=fallback["event_data"],
        )

    if hits:
        src_preview = ", ".join(dict.fromkeys(sources[:3])) if sources else ""
        yield progress(
            "retrieve_done", f"检索完成, 命中 {hits} 个片段", src_preview,
            mark_start=True, data={"hits": hits_meta, "top_k": top_k, "mode": mode_text},
        )
    else:
        yield progress(
            "retrieve_done", "知识库未命中相关内容", "",
            mark_start=True, data={"hits": [], "top_k": top_k, "mode": mode_text},
        )

    logger.info(
        f"[rag] 检索命中 {hits} 篇 "
        f"(hybrid={settings.rag_hybrid_enabled}, rerank={settings.rag_rerank_enabled})"
    )

    # ---------- Stage 3: LLM 流式生成 ----------
    harness = get_agent_harness()
    user_prompt = harness.build_rag_user_prompt(
        summary=summary, diagnosis_context="", context=context,
        web_context="", question=question,
    )

    yield progress(
        "llm_start", "模型正在生成回答", "", mark_start=True,
        data={"model": harness.rag_chat_model()},
    )

    llm_kwargs: dict = {"temperature": 0.3, "streaming": True}
    if _supports_thinking(harness.rag_chat_model()):
        llm_kwargs["extra_body"] = {"enable_thinking": True}
    llm = get_chat_llm(model=harness.rag_chat_model(), **llm_kwargs)

    messages = [
        SystemMessage(content=harness.rag_system_prompt()),
        *history_to_messages(recent_messages),
        HumanMessage(content=user_prompt),
    ]

    full_answer = ""
    input_tokens = output_tokens = total_tokens = 0
    llm_t0 = time.perf_counter()

    try:
        async for chunk in llm.astream(messages):
            ak = getattr(chunk, "additional_kwargs", None)
            reasoning = ak.get("reasoning_content") if isinstance(ak, dict) else None
            if reasoning:
                yield {"type": "thinking", "content": reasoning}
            content = content_to_text(chunk.content)
            if content:
                full_answer += content
                yield {"type": "token", "content": content}
            um = getattr(chunk, "usage_metadata", None)
            if um:
                input_tokens  = max(input_tokens,  int(um.get("input_tokens")  or 0))
                output_tokens = max(output_tokens, int(um.get("output_tokens") or 0))
                total_tokens  = max(total_tokens,  int(um.get("total_tokens")  or 0))
        if total_tokens == 0:
            total_tokens = input_tokens + output_tokens
    except Exception as e:
        logger.exception(f"[rag] LLM 调用失败: {e}")
        yield {"type": "error", "message": f"LLM 调用失败: {type(e).__name__}: {e}"}
        return

    # ---------- 收尾: 写 memory + 输出 stats ----------
    try:
        await chat_memory.append_message(
            session_id, role="user", content=question, rewritten_query=rewritten_question,
        )
        await chat_memory.append_message(
            session_id, role="assistant", content=full_answer, sources=sources,
        )
    except Exception as exc:
        logger.warning(f"[rag] memory 写入失败: {type(exc).__name__}: {exc}")

    llm_ms = int((time.perf_counter() - llm_t0) * 1000)
    total_ms = int((time.perf_counter() - total_t0) * 1000)
    usage_stats = HarnessUsageStats(
        input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens,
        llm_ms=llm_ms, total_ms=total_ms, answer_chars=len(full_answer),
        model=harness.rag_chat_model(), run_kind="rag_chat",
    )
    budget_event = harness.build_budget_event(harness.evaluate_budget(usage_stats))
    if budget_event:
        yield budget_event
    yield harness.build_usage_stats_event(usage_stats)
