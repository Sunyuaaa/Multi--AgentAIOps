"""文档入库管道 (7-Step Ingestion Pipeline).

Step 1: 任务分发 — 按文件类型路由到不同处理路径
Step 2: PDF 结构化解析 — MinerU 云端 API
Step 3: 多模态图片理解 — MinIO 存储 + qwen-vl-max 描述
Step 4: 智能文档切片 — 段落优先 + 标题路径前缀
Step 5: 主体识别与标签提取 — LLM 提取 item_name
Step 6: 混合向量化 — BGE-M3 (dense + sparse)
Step 7: 数据持久化 — Milvus 写入
"""
