"""Step 3: 多模态图片理解 — MinIO 存储 + VLM 描述.

流程:
  1. 从 Markdown 中提取图片引用
  2. 图片上传至 MinIO 对象存储
  3. 调用 DashScope qwen-vl-max 生成图片语义描述
  4. 替换 Markdown 中的图片链接: ![原名](路径) → ![VLM描述](MinIO URL)
"""

from __future__ import annotations

import base64
import re
from io import BytesIO
from typing import Optional

import httpx
from loguru import logger

from app.config import settings


# ============================================================
# MinIO 客户端 (延迟初始化)
# ============================================================

_minio_client = None


def _get_minio():
    global _minio_client
    if _minio_client is None:
        from minio import Minio

        _minio_client = Minio(
            settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
        )
        bucket = settings.minio_bucket
        if not _minio_client.bucket_exists(bucket):
            _minio_client.make_bucket(bucket)
            logger.info(f"[MinIO] 创建 bucket: {bucket}")
    return _minio_client


async def upload_image_to_minio(
    image_bytes: bytes,
    object_name: str,
) -> str:
    """上传图片到 MinIO, 返回 object URL."""
    import asyncio

    client = _get_minio()
    bucket = settings.minio_bucket
    await asyncio.to_thread(
        client.put_object,
        bucket,
        object_name,
        BytesIO(image_bytes),
        len(image_bytes),
        content_type=_guess_mime(object_name),
    )
    endpoint = settings.minio_endpoint
    scheme = "https" if settings.minio_secure else "http"
    url = f"{scheme}/{endpoint}/{bucket}/{object_name}"
    logger.info(f"[MinIO] 已上传: {object_name} ({len(image_bytes)} bytes)")
    return url


def _guess_mime(filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "gif": "image/gif",
        "webp": "image/webp",
        "svg": "image/svg+xml",
    }.get(ext, "application/octet-stream")


# ============================================================
# VLM 图片描述 (DashScope qwen-vl-max)
# ============================================================

_VLM_PROMPT = "请详细描述这张图片的内容, 包括图表类型、关键数据、标注文字、结构布局等技术细节。用中文输出。"


async def describe_image_vlm(
    image_bytes: bytes,
    filename: str = "image.png",
) -> str:
    """调用 DashScope VLM 生成图片语义描述."""
    if not settings.vlm_enabled:
        return f"[图片: {filename}]"

    b64 = base64.b64encode(image_bytes).decode()
    mime = _guess_mime(filename)

    resp = httpx.AsyncClient(timeout=settings.vlm_timeout_sec)
    async with resp as client:
        response = await client.post(
            f"{settings.dashscope_base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.dashscope_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.vlm_model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime};base64,{b64}",
                                },
                            },
                            {
                                "type": "text",
                                "text": _VLM_PROMPT,
                            },
                        ],
                    }
                ],
                "max_tokens": 512,
            },
        )
        response.raise_for_status()
        data = response.json()
        desc = data["choices"][0]["message"]["content"]
        logger.info(f"[VLM] {filename}: {desc[:60]}...")
        return desc


# ============================================================
# Markdown 图片替换 (入口)
# ============================================================


async def process_images_in_markdown(
    md_content: str,
    image_bytes_map: dict[str, bytes] | None = None,
    source_prefix: str = "",
) -> str:
    """处理 Markdown 中的所有图片: 上传 MinIO + VLM 描述 + 替换链接.

    Args:
        md_content: 原始 Markdown 内容
        image_bytes_map: {图片路径: 图片字节} 映射 (PDF 解析场景)
        source_prefix: MinIO 对象名前缀 (如文档名)

    Returns:
        替换后的 Markdown 内容
    """
    if not settings.vlm_enabled or not image_bytes_map:
        return md_content

    pattern = r"!\[([^\]]*)\]\(([^)]+)\)"

    async def _replace(match: re.Match) -> str:
        alt_text = match.group(1)
        img_path = match.group(2)

        # 跳过已经是 URL 的图片
        if img_path.startswith(("http://", "https://", "data:")):
            return match.group(0)

        # 查找图片字节
        img_bytes = None
        for key in (img_path, img_path.lstrip("./"), img_path.split("/")[-1]):
            if key in image_bytes_map:
                img_bytes = image_bytes_map[key]
                break

        if img_bytes is None:
            logger.warning(f"[ImageProc] 未找到图片: {img_path}")
            return match.group(0)

        # 生成 object name
        safe_name = img_path.replace("/", "_").replace("\\", "_")
        object_name = f"{source_prefix}/{safe_name}" if source_prefix else safe_name

        try:
            # 并发: 上传 MinIO + VLM 描述
            import asyncio

            minio_url, vlm_desc = await asyncio.gather(
                upload_image_to_minio(img_bytes, object_name),
                describe_image_vlm(img_bytes, safe_name),
            )
            return f"![{vlm_desc}]({minio_url})"
        except Exception as e:
            logger.error(f"[ImageProc] 图片处理失败 {img_path}: {e}")
            return match.group(0)

    # 顺序替换 (每个 match 需要 await)
    result = md_content
    for match in list(re.finditer(pattern, md_content)):
        replacement = await _replace(match)
        result = result.replace(match.group(0), replacement, 1)

    return result
