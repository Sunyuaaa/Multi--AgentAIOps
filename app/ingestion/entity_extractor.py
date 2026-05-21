"""Step 5: 主体识别与标签提取 — LLM 提取文档描述的核心对象.

背景: 文档切片常省略主语 (如 "重量为 200g"), 跨文档检索时指代不明.
方案: 提取文档头部关键信息, 用 LLM 识别主体对象 (如 "iPhone 17 Pro Max"),
将该 item_name 作为全局元数据附加至该文档的所有切片.
"""

from __future__ import annotations

import httpx
from loguru import logger

from app.config import settings

_SYSTEM_PROMPT = """你是一个文档分析助手。你的任务是从文档开头部分识别文档描述的核心主体对象。

# 规则
1. 只提取一个最核心的主体名称 (产品名、系统名、服务名、技术名等)。
2. 输出格式: 直接输出名称, 不要解释、不要标点、不要多余文字。
3. 如果文档是通用运维手册/SOP 没有特定主体, 输出 "通用运维文档"。
4. 如果无法判断, 输出 "未知"。

# 示例
- 文档开头提到 "iPhone 17 Pro Max 用户手册" → iPhone 17 Pro Max
- 文档开头提到 "Redis 集群故障排查" → Redis
- 文档开头提到 "关于 Milvus 向量数据库的部署指南" → Milvus
- 文档标题是 "常见告警处理 SOP" → 通用运维文档
"""


async def extract_item_name(content: str, source: str = "") -> str:
    """从文档内容中提取主体名称 (item_name).

    取文档前 1500 字符送给 LLM 分析, 避免 token 浪费.
    """
    if not settings.entity_extract_enabled:
        return "通用运维文档"

    # 取文档头部 (标题 + 前几段)
    head = content[:1500]

    model = settings.entity_extract_model or settings.dashscope_router_model
    logger.info(f"[EntityExtract] source={source}, model={model}")

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{settings.dashscope_base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.dashscope_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": f"文档来源: {source}\n\n文档开头:\n{head}"},
                    ],
                    "temperature": 0,
                    "max_tokens": 50,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            item_name = data["choices"][0]["message"]["content"].strip()

            # 清理 LLM 输出 (去掉引号、句号等)
            item_name = item_name.strip('"\'""''。.').strip()

            if not item_name or item_name == "未知":
                item_name = "通用运维文档"

            logger.info(f"[EntityExtract] {source} → item_name={item_name}")
            return item_name

    except Exception as e:
        logger.error(f"[EntityExtract] 失败: {e}")
        return "通用运维文档"
