"""Step 4: 智能文档切片 — 段落优先 + 句子降级 + 标题路径前缀.

策略:
  1. 基于 Markdown 标题层级构建文档结构树
  2. 优先按段落 (双换行) 进行语义切分
  3. 超长段落降级为句子切分 (按句号/问号/感叹号)
  4. 每个 Chunk 前拼接标题路径 (如 【操作手册-故障排查-电源故障】)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from langchain_core.documents import Document
from loguru import logger

from app.config import settings


@dataclass
class Section:
    """文档中的一个章节."""
    heading_path: list[str]     # ["H1", "H2", "H3"]
    title_prefix: str           # "【H1-H2-H3】"
    content: str                # 章节正文 (不含标题行)
    level: int = 0              # 最深层标题级别


def split_smart(content: str, source: str) -> List[Document]:
    """智能切片入口.

    Args:
        content: Markdown 文档全文
        source: 文档来源标识 (文件名)

    Returns:
        Document 列表, 每个含 page_content + metadata
    """
    sections = _parse_sections(content)
    if not sections:
        # 无标题文档, 整体作为一个 section
        sections = [Section(heading_path=[], title_prefix="", content=content)]

    chunk_size = settings.rag_chunk_size
    chunk_overlap = settings.rag_chunk_overlap
    all_chunks: List[Document] = []
    chunk_index = 0

    for section in sections:
        raw_chunks = _split_section(section, chunk_size, chunk_overlap)

        for chunk_text in raw_chunks:
            # 拼接标题路径前缀
            if section.title_prefix:
                page_content = f"{section.title_prefix}\n{chunk_text}"
            else:
                page_content = chunk_text

            # 构建 chapter 元数据
            chapter = " / ".join(section.heading_path) if section.heading_path else ""

            doc = Document(
                page_content=page_content,
                metadata={
                    "source": source,
                    "chapter": chapter,
                    "chunk_index": chunk_index,
                    "h1": section.heading_path[0] if len(section.heading_path) > 0 else "",
                    "h2": section.heading_path[1] if len(section.heading_path) > 1 else "",
                    "h3": section.heading_path[2] if len(section.heading_path) > 2 else "",
                },
            )
            all_chunks.append(doc)
            chunk_index += 1

    logger.info(f"[SmartSplit] {source}: {len(sections)} 章节 → {len(all_chunks)} chunks")
    return all_chunks


# ============================================================
# 内部: Markdown 标题解析
# ============================================================

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def _parse_sections(content: str) -> list[Section]:
    """解析 Markdown, 按标题层级拆分为 Section 列表."""
    lines = content.split("\n")
    sections: list[Section] = []
    heading_stack: list[str] = []       # 当前标题路径栈
    level_stack: list[int] = []         # 对应级别
    content_lines: list[str] = []       # 当前章节正文累积

    def _flush():
        text = "\n".join(content_lines).strip()
        if text or heading_stack:
            prefix = _make_title_prefix(heading_stack)
            sections.append(Section(
                heading_path=list(heading_stack),
                title_prefix=prefix,
                content=text,
                level=level_stack[-1] if level_stack else 0,
            ))

    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.+)$", line)
        if m:
            # 遇到新标题, 先 flush 之前的内容
            _flush()
            content_lines = []

            level = len(m.group(1))
            title = m.group(2).strip()

            # 弹出同级或更低级的标题
            while level_stack and level_stack[-1] >= level:
                heading_stack.pop()
                level_stack.pop()

            heading_stack.append(title)
            level_stack.append(level)
        else:
            content_lines.append(line)

    # 最后一个 section
    _flush()
    return sections


def _make_title_prefix(heading_path: list[str]) -> str:
    """生成标题路径前缀: 【H1-H2-H3】."""
    if not heading_path:
        return ""
    return "【" + "-".join(heading_path) + "】"


# ============================================================
# 内部: 切分策略 (段落优先 → 句子降级)
# ============================================================

_SENTENCE_RE = re.compile(
    r"(?<=[。！？；.!?;])\s*"
    r"|(?<=\n\n)"
)


def _split_section(
    section: Section,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """对单个 Section 的内容进行切分.

    策略:
      1. 先按段落 (双换行) 切分
      2. 超长段落按句子切分
      3. 仍然超长的句子按字符硬切
    """
    content = section.content.strip()
    if not content:
        return []

    # Step 1: 按段落切分
    paragraphs = re.split(r"\n\s*\n", content)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    chunks: list[str] = []

    for para in paragraphs:
        if len(para) <= chunk_size:
            chunks.append(para)
        else:
            # Step 2: 超长段落按句子切分
            sentence_chunks = _split_by_sentences(para, chunk_size, chunk_overlap)
            chunks.extend(sentence_chunks)

    # Step 3: 合并过短的 chunk (相邻 chunk 合并直到达到 chunk_size)
    merged = _merge_short_chunks(chunks, chunk_size)
    return merged


def _split_by_sentences(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """按句子切分文本."""
    sentences = _SENTENCE_RE.split(text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks: list[str] = []
    current = ""

    for sent in sentences:
        if len(sent) > chunk_size:
            # 单句超长, 硬切
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split(sent, chunk_size))
            continue

        if current and len(current) + len(sent) + 1 > chunk_size:
            chunks.append(current)
            # overlap: 取 current 末尾
            if chunk_overlap > 0:
                current = current[-chunk_overlap:] if len(current) > chunk_overlap else current
            else:
                current = ""

        current = current + " " + sent if current else sent

    if current:
        chunks.append(current)

    return chunks


def _hard_split(text: str, chunk_size: int) -> list[str]:
    """按字符硬切 (最后手段)."""
    chunks = []
    i = 0
    while i < len(text):
        chunks.append(text[i : i + chunk_size])
        i += chunk_size
    return chunks


def _merge_short_chunks(chunks: list[str], chunk_size: int) -> list[str]:
    """合并过短的 chunk, 避免碎片化."""
    if not chunks:
        return []

    merged: list[str] = []
    current = chunks[0]

    for chunk in chunks[1:]:
        if len(current) + len(chunk) + 2 <= chunk_size:
            current = current + "\n\n" + chunk
        else:
            merged.append(current)
            current = chunk

    if current:
        merged.append(current)

    return merged
