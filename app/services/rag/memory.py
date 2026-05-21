"""RAG Chat 的会话记忆操作: query 改写."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage
from loguru import logger

from app.config import settings
from app.core.llm import get_chat_llm
from app.runtime.agent_harness import get_agent_harness
from app.services.rag.utils import content_to_text, format_history


async def rewrite_question(
    question: str,
    *,
    summary: str,
    recent_messages: list[dict[str, Any]],
) -> str:
    """用历史 + summary 改写当前问题为独立检索 query, 失败回退到原文."""
    if not settings.rag_chat_memory_enabled or not settings.rag_chat_rewrite_enabled:
        return question
    if not summary and not recent_messages:
        return question
    try:
        harness = get_agent_harness()
        prompt = harness.build_rag_rewrite_prompt(
            summary=summary or "(无)",
            history=format_history(recent_messages),
            question=question,
        )
        llm = get_chat_llm(
            model=harness.rag_rewrite_model(),
            temperature=0, streaming=False, timeout=20, max_retries=1,
        )
        resp = await llm.ainvoke([HumanMessage(content=prompt)])
        rewritten = content_to_text(resp.content).strip().strip("\"'")
        if rewritten:
            logger.info(f"[rag] query rewrite: {question[:80]} -> {rewritten[:120]}")
            return rewritten[:1000]
    except Exception as e:
        logger.warning(f"[rag] query rewrite 失败, 使用原始问题: {type(e).__name__}: {e}")
    return question
