"""知识库检索工具 (RAG Tool).

Agent 拿到这个工具, 可以查询运维知识库 (上传的 SOP 文档、On-Call 手册等).
返回 top-k 相关片段 + 元数据 (来源、章节).
"""

from langchain_core.tools import tool
from loguru import logger

from app.config import settings
from app.ingestion.embedder import embed_query
from app.ingestion.milvus_store import dense_search


@tool
async def search_knowledge_base(query: str) -> str:
    """搜索运维知识库 (SOP、On-Call 手册、故障处理流程等).

    在以下场景调用本工具:
    - 需要查询某种告警的标准处理流程
    - 需要参考已有的故障处理经验
    - 需要确认特定服务的架构或依赖
    - 需要查找运维规范、配置项说明

    Args:
        query: 查询关键词或问题, 例如 "CPU 100% 怎么处理" 或 "MySQL 主从同步异常"

    Returns:
        相关文档片段 (Markdown 格式), 包含来源信息. 如果没有匹配返回提示信息.
    """
    try:
        emb = await embed_query(query)
        docs = await dense_search(emb.dense, k=settings.rag_top_k)
    except Exception as e:
        logger.warning(f"[knowledge_tool] 检索异常: {e}")
        return f"知识库检索失败: {e}"

    if not docs:
        logger.info(f"[knowledge_tool] 无匹配: query={query!r}")
        return (
            f"知识库中没有找到与 '{query}' 直接相关的文档。"
            f"请尝试换个关键词搜索, 或基于已有经验给出建议。"
        )

    logger.info(f"[knowledge_tool] 命中 {len(docs)} 篇: query={query!r}")

    chunks = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        source = meta.get("source") or meta.get("file") or "未知来源"
        chapter = meta.get("chapter") or meta.get("title") or ""
        header = f"### 片段 {i} | 来源: {source}"
        if chapter:
            header += f" | 章节: {chapter}"
        chunks.append(f"{header}\n{doc.page_content.strip()}")

    return "\n\n---\n\n".join(chunks)
