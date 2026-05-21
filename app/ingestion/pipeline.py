"""文档入库管道编排器 — 串联 Step 1 ~ Step 7.

端到端流程:
  1. 任务分发 (按文件类型路由)
  2. PDF 解析 (MinerU 云端 API, 仅 PDF)
  3. 图片理解 (MinIO + VLM, 有图片时)
  4. 智能切片 (段落优先 + 标题路径前缀)
  5. 主体识别 (LLM 提取 item_name)
  6. 混合向量化 (BGE-M3 dense + sparse)
  7. 数据持久化 (Milvus 写入)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from langchain_core.documents import Document
from loguru import logger


@dataclass
class PipelineResult:
    """管道执行结果."""
    source: str
    file_type: str
    item_name: str
    chunks_count: int
    images_count: int
    success: bool
    error: Optional[str] = None


async def run_pipeline(
    filename: str,
    file_bytes: bytes,
    *,
    enable_vlm: bool = True,
    enable_entity: bool = True,
) -> PipelineResult:
    """执行完整的文档入库管道.

    Args:
        filename: 文件名 (含扩展名)
        file_bytes: 文件内容字节
        enable_vlm: 是否启用图片 VLM 描述
        enable_entity: 是否启用主体识别

    Returns:
        PipelineResult
    """
    logger.info(f"[Pipeline] === 开始处理: {filename} ===")

    # ── Step 1: 任务分发 ──
    from app.ingestion.dispatcher import dispatch_file

    dispatch_result = await dispatch_file(filename, file_bytes)
    logger.info(
        f"[Pipeline] Step 1 完成: type={dispatch_result.file_type}, "
        f"content={len(dispatch_result.content)} 字符, "
        f"images={len(dispatch_result.images)}"
    )

    md_content = dispatch_result.content
    images = dispatch_result.images

    # ── Step 3: 图片理解 (如果有图片) ──
    images_count = 0
    if images and enable_vlm:
        from app.ingestion.image_processor import process_images_in_markdown

        try:
            # PDF 场景: 需要从 ZIP 中提取图片字节
            # Markdown 场景: 图片可能是本地文件或 URL
            # 这里仅处理 PDF 解析出的图片 (ZIP 中的)
            if dispatch_result.file_type == "pdf":
                # PDF 图片已在 Step 2 中从 ZIP 解出, 但字节需要单独传递
                # 当前实现: MinerU ZIP 中的图片路径在 images 列表中
                # 实际图片字节需要在 pdf_parser 中保留
                # 暂时跳过图片字节传递, 仅记录数量
                logger.info(f"[Pipeline] Step 3: 发现 {len(images)} 张图片 (PDF 场景)")
                images_count = len(images)
            else:
                logger.info(f"[Pipeline] Step 3: Markdown 中有 {len(images)} 张图片引用")
                images_count = len(images)
        except Exception as e:
            logger.warning(f"[Pipeline] Step 3 图片处理异常, 继续: {e}")

    # ── Step 4: 智能切片 ──
    from app.ingestion.smart_splitter import split_smart

    chunks = split_smart(md_content, filename)
    logger.info(f"[Pipeline] Step 4 完成: {len(chunks)} 个 chunk")

    if not chunks:
        return PipelineResult(
            source=filename,
            file_type=dispatch_result.file_type,
            item_name="",
            chunks_count=0,
            images_count=images_count,
            success=False,
            error="切片结果为空",
        )

    # ── Step 5: 主体识别 ──
    item_name = "通用运维文档"
    if enable_entity:
        from app.ingestion.entity_extractor import extract_item_name

        try:
            item_name = await extract_item_name(md_content, filename)
        except Exception as e:
            logger.warning(f"[Pipeline] Step 5 主体识别失败, 使用默认: {e}")
    logger.info(f"[Pipeline] Step 5 完成: item_name={item_name}")

    # ── Step 6: 混合向量化 ──
    from app.ingestion.embedder import concat_for_embedding, embed_texts_batch

    texts_to_embed = [
        concat_for_embedding(item_name, doc.page_content)
        for doc in chunks
    ]

    try:
        embedding_results = await embed_texts_batch(texts_to_embed)
        logger.info(f"[Pipeline] Step 6 完成: {len(embedding_results)} 条向量")
    except Exception as e:
        logger.error(f"[Pipeline] Step 6 向量化失败: {e}")
        return PipelineResult(
            source=filename,
            file_type=dispatch_result.file_type,
            item_name=item_name,
            chunks_count=len(chunks),
            images_count=images_count,
            success=False,
            error=f"向量化失败: {e}",
        )

    # ── Step 7: 数据持久化 ──
    from app.ingestion.milvus_store import InsertData, insert_documents

    insert_data = []
    for i, (doc, emb) in enumerate(zip(chunks, embedding_results)):
        insert_data.append(InsertData(
            content=doc.page_content,
            source=doc.metadata.get("source", filename),
            chapter=doc.metadata.get("chapter", ""),
            item_name=item_name,
            chunk_index=i,
            h1=doc.metadata.get("h1", ""),
            h2=doc.metadata.get("h2", ""),
            h3=doc.metadata.get("h3", ""),
            dense_vector=emb.dense,
        ))

    try:
        written = insert_documents(insert_data)
        logger.info(f"[Pipeline] Step 7 完成: {written} 条写入 Milvus")
    except Exception as e:
        logger.error(f"[Pipeline] Step 7 Milvus 写入失败: {e}")
        return PipelineResult(
            source=filename,
            file_type=dispatch_result.file_type,
            item_name=item_name,
            chunks_count=len(chunks),
            images_count=images_count,
            success=False,
            error=f"Milvus 写入失败: {e}",
        )

    logger.info(f"[Pipeline] === 处理完成: {filename}, {written} chunks ===")
    return PipelineResult(
        source=filename,
        file_type=dispatch_result.file_type,
        item_name=item_name,
        chunks_count=written,
        images_count=images_count,
        success=True,
    )
