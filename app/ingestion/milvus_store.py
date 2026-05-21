"""Step 7: Milvus 数据持久化 — 新 Schema (dense-only).

Schema:
  - pk (INT64, auto_id)          主键
  - content (VARCHAR)             分块文本
  - source (VARCHAR)              来源文件名
  - chapter (VARCHAR)             标题路径
  - item_name (VARCHAR)           文档主体标签
  - chunk_index (INT64)           块序号
  - h1 / h2 / h3 (VARCHAR)       各级标题
  - dense_vector (FLOAT_VECTOR)   text-embedding-v4 向量

索引: HNSW + COSINE
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from loguru import logger
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    MilvusClient,
    connections,
)

from app.config import settings

COLLECTION_NAME = settings.milvus_collection + "_v2"  # 新 collection, 不影响旧数据


# ============================================================
# Schema 定义
# ============================================================

def _build_schema() -> CollectionSchema:
    """构建新 Collection Schema (dense-only)."""
    fields = [
        FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="chapter", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="item_name", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="chunk_index", dtype=DataType.INT64),
        FieldSchema(name="h1", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="h2", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="h3", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=settings.bgem3_dense_dim),
    ]
    schema = CollectionSchema(fields, description="Multi-Agent KB v2 (dense-only, embedding-v4)")
    return schema


# ============================================================
# Collection 管理
# ============================================================

def ensure_collection() -> Collection:
    """确保 Collection 存在并建立索引, 返回 Collection 对象."""
    _ensure_connection()

    client = MilvusClient(alias="default")
    if not client.has_collection(COLLECTION_NAME):
        logger.info(f"[Milvus] 创建 Collection: {COLLECTION_NAME}")
        schema = _build_schema()
        client.create_collection(
            collection_name=COLLECTION_NAME,
            schema=schema,
        )
        col = Collection(COLLECTION_NAME)

        # Dense 向量索引 (HNSW + COSINE)
        col.create_index("dense_vector", {
            "index_type": "HNSW",
            "metric_type": "COSINE",
            "params": {"M": 8, "efConstruction": 64},
        })
        logger.info(f"[Milvus] 索引创建完成: dense=HNSW/COSINE")
    else:
        col = Collection(COLLECTION_NAME)

    col.load()
    return col


def _ensure_connection():
    """确保 pymilvus 连接可用."""
    try:
        connections.get_connection_addr("default")
    except Exception:
        connections.connect(
            alias="default",
            host=settings.milvus_host,
            port=settings.milvus_port,
            timeout=settings.milvus_timeout_ms / 1000,
        )


# ============================================================
# 数据写入
# ============================================================

@dataclass
class InsertData:
    """待写入 Milvus 的一条数据."""
    content: str
    source: str
    chapter: str
    item_name: str
    chunk_index: int
    h1: str
    h2: str
    h3: str
    dense_vector: list[float]


def insert_documents(data_list: List[InsertData], batch_size: int = 100) -> int:
    """批量写入文档到 Milvus.

    Returns:
        写入的总条数
    """
    col = ensure_collection()
    total = 0

    for i in range(0, len(data_list), batch_size):
        batch = data_list[i : i + batch_size]
        entities = [
            [d.content for d in batch],
            [d.source for d in batch],
            [d.chapter for d in batch],
            [d.item_name for d in batch],
            [d.chunk_index for d in batch],
            [d.h1 for d in batch],
            [d.h2 for d in batch],
            [d.h3 for d in batch],
            [d.dense_vector for d in batch],
        ]
        col.insert(entities)
        total += len(batch)
        logger.debug(f"[Milvus] 已写入 {total}/{len(data_list)}")

    col.flush()
    logger.info(f"[Milvus] 写入完成: {total} 条 → {COLLECTION_NAME}")
    return total


# ============================================================
# 向量检索 (dense ANN)
# ============================================================

async def dense_search(
    query_dense: list[float],
    *,
    k: int = 3,
    limit: int = 20,
) -> List[Document]:
    """Dense 向量检索: HNSW ANN + COSINE.

    Args:
        query_dense: 查询的 dense 向量
        k: 最终返回条数
        limit: ANN 检索候选数

    Returns:
        Document 列表, metadata 含 source/chapter/item_name 等
    """
    col = ensure_collection()

    results = col.search(
        data=[query_dense],
        anns_field="dense_vector",
        param={"metric_type": "COSINE", "params": {"ef": 32}},
        limit=k,
        output_fields=["content", "source", "chapter", "item_name", "h1", "h2", "h3", "chunk_index"],
    )

    docs: List[Document] = []
    for hits in results:
        for hit in hits:
            entity = hit.entity
            doc = Document(
                page_content=entity.get("content", ""),
                metadata={
                    "source": entity.get("source", ""),
                    "chapter": entity.get("chapter", ""),
                    "item_name": entity.get("item_name", ""),
                    "h1": entity.get("h1", ""),
                    "h2": entity.get("h2", ""),
                    "h3": entity.get("h3", ""),
                    "chunk_index": entity.get("chunk_index", 0),
                    "score": hit.score,
                },
            )
            docs.append(doc)

    return docs


# ============================================================
# 文档管理 (list / delete)
# ============================================================

def list_documents() -> list[dict[str, Any]]:
    """列出所有已索引文档 (按 source 聚合)."""
    col = ensure_collection()
    results = col.query(
        expr="pk >= 0",
        output_fields=["source", "pk"],
        limit=16384,
    )

    source_map: dict[str, int] = {}
    for row in results:
        src = row.get("source", "unknown")
        source_map[src] = source_map.get(src, 0) + 1

    return [{"source": src, "chunk_count": cnt} for src, cnt in source_map.items()]


def delete_document(source: str) -> int:
    """按 source 删除文档的所有 chunk.

    Returns:
        删除的条数
    """
    col = ensure_collection()
    expr = f'source == "{source}"'
    results = col.query(expr=expr, output_fields=["pk"], limit=16384)
    if not results:
        return 0

    pks = [r["pk"] for r in results]
    col.delete(expr=f"pk in {pks}")
    logger.info(f"[Milvus] 已删除 {len(pks)} 条, source={source}")
    return len(pks)
