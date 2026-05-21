"""Step 6: 向量化 — DashScope text-embedding-v4 (dense-only).

将 item_name 与 content 拼接后编码, 提升主体关联性.
支持批量处理 (每批最多 10 条, 受 DashScope API 限制).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import httpx
from loguru import logger

from app.config import settings


@dataclass
class EmbeddingResult:
    """单条文本的向量化结果."""
    dense: list[float]


async def embed_texts_batch(
    texts: List[str],
    *,
    batch_size: int = 10,
) -> List[EmbeddingResult]:
    """批量调用 DashScope embedding API, 返回 dense 向量.

    Args:
        texts: 待编码文本列表 (已拼接 item_name + content)
        batch_size: 每批条数 (DashScope 上限 10)

    Returns:
        EmbeddingResult 列表, 与 texts 一一对应
    """
    results: List[EmbeddingResult] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        batch_results = await _call_embedding_api(batch)
        results.extend(batch_results)
        logger.debug(f"[Embed] 已处理 {min(i + batch_size, len(texts))}/{len(texts)}")

    return results


async def embed_single(text: str) -> EmbeddingResult:
    """单条文本向量化."""
    results = await embed_texts_batch([text])
    return results[0]


async def embed_query(query: str) -> EmbeddingResult:
    """查询向化 (搜索时调用)."""
    return await embed_single(query)


# ============================================================
# DashScope API 调用
# ============================================================

async def _call_embedding_api(texts: List[str]) -> List[EmbeddingResult]:
    """调用 DashScope embedding API 获取 dense 向量."""
    url = f"{settings.dashscope_base_url}/embeddings"
    headers = {
        "Authorization": f"Bearer {settings.dashscope_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.bgem3_model,
        "input": {"texts": texts},
        "parameters": {
            "dimension": settings.bgem3_dense_dim,
        },
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    embeddings = data.get("data", [])
    results: List[EmbeddingResult] = []

    for item in embeddings:
        dense = item.get("dense", item.get("embedding", [0.0] * settings.bgem3_dense_dim))
        results.append(EmbeddingResult(dense=dense))

    if len(results) != len(texts):
        raise RuntimeError(
            f"Embedding API 返回 {len(results)} 条, 预期 {len(texts)} 条"
        )

    return results


def concat_for_embedding(item_name: str, content: str) -> str:
    """拼接 item_name 与 content 用于编码.

    格式: "item_name: content"
    如果 item_name 为空或默认值, 直接返回 content.
    """
    if not item_name or item_name in ("通用运维文档", "未知"):
        return content
    return f"{item_name}: {content}"
