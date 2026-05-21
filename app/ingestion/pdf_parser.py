"""Step 2: PDF 结构化解析 — MinerU 云端 API.

流程:
  1. POST /file-urls/batch → 获取上传链接
  2. PUT 文件到签名 URL
  3. 轮询 /extract-results/batch/{batch_id} 直到完成
  4. 下载 ZIP, 解压读取 .md 内容 + 图片列表
"""

from __future__ import annotations

import asyncio
import io
import zipfile
from typing import Tuple

import httpx
from loguru import logger

from app.config import settings


async def parse_pdf_bytes(
    file_bytes: bytes,
    filename: str,
) -> Tuple[str, list[str]]:
    """将 PDF 字节流转为 Markdown 文本 + 图片路径列表.

    Returns:
        (markdown_content, image_paths)
    """
    if not settings.mineru_api_key:
        raise RuntimeError("MINERU_API_KEY 未配置, 无法解析 PDF")

    base_url = settings.mineru_api_url.rstrip("/")
    headers = {
        "Authorization": f"Bearer {settings.mineru_api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        # --- 1. 获取上传链接 ---
        logger.info(f"[MinerU] 获取上传链接: {filename}")
        resp = await client.post(
            f"{base_url}/file-urls/batch",
            headers=headers,
            json={
                "files": [{"name": filename}],
                "enable_ocr": True,
                "enable_table": True,
                "output_format": "markdown",
            },
        )
        resp.raise_for_status()
        data = resp.json()

        batch_id = data["data"]["batch_id"]
        file_info = data["data"]["files"][0]
        upload_url = file_info["upload_url"]
        logger.info(f"[MinerU] batch_id={batch_id}, 开始上传")

        # --- 2. 上传 PDF ---
        put_headers = {"Content-Type": "application/pdf"}
        resp = await client.put(upload_url, content=file_bytes, headers=put_headers)
        resp.raise_for_status()
        logger.info(f"[MinerU] 上传完成, 开始轮询结果")

        # --- 3. 轮询任务状态 ---
        result_url = f"{base_url}/extract-results/batch/{batch_id}"
        poll_interval = settings.mineru_poll_interval_sec
        poll_timeout = settings.mineru_poll_timeout_sec
        elapsed = 0.0

        while elapsed < poll_timeout:
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval

            resp = await client.get(result_url, headers=headers)
            resp.raise_for_status()
            result = resp.json()

            status = result.get("data", {}).get("state", "")
            if status == "done":
                logger.info(f"[MinerU] 解析完成, 耗时 {elapsed:.1f}s")
                break
            elif status in ("failed", "error"):
                err = result.get("data", {}).get("error", "未知错误")
                raise RuntimeError(f"MinerU 解析失败: {err}")
            else:
                logger.debug(f"[MinerU] 状态={status}, 已等 {elapsed:.1f}s")
        else:
            raise TimeoutError(f"MinerU 轮询超时 ({poll_timeout}s)")

        # --- 4. 下载 ZIP 并解压 ---
        zip_url = result["data"]["result"]["zip_url"]
        logger.info(f"[MinerU] 下载结果 ZIP")
        resp = await client.get(zip_url)
        resp.raise_for_status()

        md_content, images = _extract_from_zip(resp.content)
        logger.info(f"[MinerU] 提取完成: {len(md_content)} 字符, {len(images)} 张图片")
        return md_content, images


def _extract_from_zip(zip_bytes: bytes) -> Tuple[str, list[str]]:
    """从 MinerU 返回的 ZIP 中提取 Markdown 内容和图片路径."""
    md_parts = []
    images = []

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            lower = name.lower()
            if lower.endswith(".md"):
                content = zf.read(name).decode("utf-8", errors="replace")
                md_parts.append(content)
            elif any(lower.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")):
                images.append(name)

    if not md_parts:
        raise RuntimeError("MinerU ZIP 中未找到 .md 文件")

    md_content = "\n\n".join(md_parts)
    return md_content, images
