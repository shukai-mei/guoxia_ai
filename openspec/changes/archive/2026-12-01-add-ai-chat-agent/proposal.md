# Proposal

## Why

现有咨询页只有静态 FAQ 与人工管家渠道，租客的看房咨询、房源推荐、预约流程与政策类问题（水电费、押金、签约流程）无法 7×24 实时得到解答。需要一个 AI 管家提供在线答疑，且要求 agentic RAG 编排完全自研（基于 LangChain 类框架、直连底层大模型 API、不借助云托管 RAG 服务），知识内容可持续由运营维护。

## What Changes

- **新增独立应用 guoxia-ai**（第三仓库，Python + FastAPI + LangGraph）：SSE 流式问答接口、意图路由、结构化查询（领域词表 + 模板化查询 + 自由 SQL 降级通道）、知识库向量检索（FAQ/看房须知/政策文档三类语料）、多轮对话记忆、安全与成本护栏。
- **guoxia_center 小改**：新增内部接口（静态 token 鉴权）供 AI 应用读取 FAQ/看房须知/政策文档与预约信息；新增 `kb.doc.*` 政策文档内容类型（管理端维护）；`t_system_config.config_value` 由 VARCHAR(5000) 扩为 TEXT；RDS 新增只读账号（SELECT 白名单表）供 AI 应用直连查询房源/楼栋。
- **guoxia_app 中改**：咨询页"即将上线 · AI 管家"预告卡片替换为聊天 UI（SSE 流式消费）；管理端新增"知识库"页面维护政策文档。
- **nginx**：新增 `/api/ai/` 反向代理（SSE 需关闭 proxy_buffering）。
- **部署后置**：远程服务器需另行申请，开发与调试先在本地完成；生产部署任务排在里程碑末尾。

## Capabilities

### New Capabilities

- `ai-chat-api`: 租客端 AI 问答的流式接口与事件协议、会话生命周期管理、模型降级策略。
- `ai-query-execution`: 意图路由与领域词表语义层、模板化结构化查询、自由 SQL 生成通道及其校验墙、只读执行防护与日志闭环。
- `ai-knowledge-sync`: 三类语料（FAQ/看房须知/政策文档）的同步与增量更新、切块与嵌入、向量存储与检索、来源标注与阈值兜底。
- `ai-conversation-memory`: 多轮对话的三层记忆模型、结构化查询参数继承、上下文预算管理、会话隐私与过期清理。
- `ai-guardrails`: 越界拒答与转人工、敏感信息脱敏、成本控制（token 预算/日配额/通道开关）、回答有据性原则。

### Modified Capabilities

（本仓库为全新仓库，无既有 capability。）

## Impact

- **代码仓库**：新建 guoxia-ai；guoxia_center（内部接口 + kb.docs + 列扩展）；guoxia_app（聊天 UI + 管理端知识库页面）。
- **接口**：新增 POST /api/ai/chat（SSE）、GET/DELETE /api/ai/chat/{session_id}；guoxia_center 新增内部 GET /api/internal/ai/knowledge、POST /api/internal/ai/sync（webhook 触发）与 kb.docs 管理端读写接口。
- **依赖**：guoxia-ai 使用 langgraph、langchain-core、langchain-openai、langchain-chroma、langgraph-checkpoint-sqlite、fastapi、uvicorn、sqlglot、aiomysql、apscheduler；guoxia_center 与 guoxia_app 无新依赖。
- **外部系统**：DashScope（qwen-plus/qwen-turbo，OpenAI 兼容端点直连）；DeepSeek（降级通道）；RDS MySQL（只读账号 + 白名单）；本地 ONNX bge-small-zh-v1.5（嵌入，模型文件脚本下载不入库）。
- **风险**：小程序 web-view 对 SSE 的兼容性需走查验证；自由 SQL 通道有注入/越权风险（以只读账号+校验墙+超时纵深防御）；语料同步失败会导致回答陈旧（以水位+告警+过期拒答缓解）。
