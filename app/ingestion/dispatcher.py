"""Step 1: 任务分发器 — 按文件类型决定处理路径.

PDF  → Step 2 (MinerU 解析) → Step 3 (图片理解) → Step 4-7
MD   → Step 3 (图片处理) → Step 4-7
TXT  → 跳过图片处理 → Step 4-7
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from loguru import logger

FileType = Literal["pdf", "markdown", "text"]


@dataclass
class DispatchResult:
    file_type: FileType
    source: str
    content: str
    images: list[str]
    extra_meta: dict


def classify_file(filename: str) -> FileType:
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        return "pdf"
    if ext in (".md", ".markdown"):
        return "markdown"
    return "text"


async def dispatch_file(
    filename: str,
    file_bytes: bytes,
) -> DispatchResult:
    """入口: 接收上传文件, 按类型分发处理, 返回统一结构.

    PDF:  调用 MinerU 解析为 Markdown, 提取图片列表
    MD:   直接读取, 提取图片引用
    TXT:  直接读取, 无图片
    """
    file_type = classify_file(filename)
    logger.info(f"[Dispatcher] 文件={filename}, 类型={file_type}")

    if file_type == "pdf":
        from app.ingestion.pdf_parser import parse_pdf_bytes

        md_content, images = await parse_pdf_bytes(file_bytes, filename)
        return DispatchResult(
            file_type=file_type,
            source=filename,
            content=md_content,
            images=images,
            extra_meta={"parser": "mineru"},
        )

    # Markdown / Text
    content = file_bytes.decode("utf-8", errors="replace")
    images = _extract_image_refs(content) if file_type == "markdown" else []
    return DispatchResult(
        file_type=file_type,
        source=filename,
        content=content,
        images=images,
        extra_meta={},
    )


def _extract_image_refs(md_content: str) -> list[str]:
    """从 Markdown 中提取图片引用路径 (![...](path))."""
    import re

    pattern = r"!\[([^\]]*)\]\(([^)]+)\)"
    matches = re.findall(pattern, md_content)
    return [m[1] for m in matches if m[1].strip()]
