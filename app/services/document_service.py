"""文档管理服务: 上传 / 列表 / 删除.

使用 7-Step Pipeline (PDF/MD/TXT → MinerU → VLM → 智能切片 → embedding-v4 → Milvus v2).
"""

from typing import List

from fastapi import UploadFile
from loguru import logger

from app.exceptions import UnsupportedFileTypeError, VectorStoreError
from app.schemas.document import DocumentInfo, UploadResponse

ALLOWED_EXTENSIONS = {".md", ".markdown", ".txt", ".pdf"}


# ============================================================
# 上传
# ============================================================
async def upload_document(file: UploadFile) -> UploadResponse:
    """处理上传文件: 走 7-Step Pipeline."""
    filename = file.filename or "unknown"
    ext = _get_extension(filename)

    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"不支持的文件类型 '{ext}', 仅支持 {sorted(ALLOWED_EXTENSIONS)}"
        )

    raw = await file.read()
    if not raw:
        raise UnsupportedFileTypeError("文件为空")

    from app.ingestion.pipeline import run_pipeline

    logger.info(f"[document] 处理: {filename} ({len(raw)} bytes)")

    result = await run_pipeline(filename, raw)

    if not result.success:
        raise VectorStoreError(f"入库失败: {result.error}")

    return UploadResponse(
        source=filename,
        chunks_indexed=result.chunks_count,
        bytes=len(raw),
    )


# ============================================================
# 列表
# ============================================================
def list_documents() -> List[DocumentInfo]:
    """列出所有已索引的文档 (按 source 聚合)."""
    from app.ingestion.milvus_store import list_documents as list_new

    all_docs: dict[str, int] = {}
    try:
        for doc in list_new():
            src = doc["source"]
            all_docs[src] = all_docs.get(src, 0) + doc["chunk_count"]
    except Exception as e:
        logger.warning(f"[document] collection 查询失败: {e}")

    return sorted(
        [DocumentInfo(source=k, chunk_count=v) for k, v in all_docs.items()],
        key=lambda d: d.source,
    )


# ============================================================
# 删除
# ============================================================
def delete_document(source: str) -> int:
    """按 source 删除所有相关 chunks."""
    from app.ingestion.milvus_store import delete_document as delete_new

    try:
        deleted = delete_new(source)
    except Exception as e:
        logger.warning(f"[document] 删除失败: {e}")
        return 0

    logger.info(f"[document] 删除 {source}: {deleted} 个 chunk")
    return deleted


# ============================================================
# 辅助
# ============================================================
def _get_extension(filename: str) -> str:
    if "." not in filename:
        return ""
    return "." + filename.rsplit(".", 1)[-1].lower()
