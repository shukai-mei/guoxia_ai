# Design

## Context

动机与范围见 proposal.md。现状约束：团队为 Java + Vue3/TS 技术栈；生产运行于阿里云 ECS + RDS MySQL；现有内容源为 guoxia_center（FAQ/看房须知存于 t_system_config 整块 JSON，行级 updated_at）；前端咨询页已有"AI 管家"预告卡片；远程服务器需另行申请，开发先在本地完成。语料规模约百级（FAQ 几十条、须知十余条、政策文档十余篇）。

## Goals / Non-Goals

**Goals:**
- 完全自研 agentic RAG 编排（基于 LangChain 类框架，直连大模型 API，不借助云托管 RAG 服务）
- 结构化问题（房源/楼栋）以确定性查询路径为主，向量检索只做非结构化知识兜底
- 语料维护留在现有管理端，guoxia-ai 只读同步，回答口径与运营内容一致
- 本地可完整开发调试，生产部署后置

**Non-Goals:**
- 不做 OWL/SHACL/SPARQL 知识工程栈（规模不匹配，词表预留升格空间，见 Decisions）
- 不做用户画像跨会话长期记忆（v1 观察真实需求后再定）
- 不做多租户后台、不做运营端会话质检界面（日志落库即可离线分析）
- 不引入 Redis、独立向量服务、消息队列等新中间件

## Decisions

### D1. 语言与框架：Python + LangGraph + FastAPI
备选：Java + LangChain4j（团队零语言成本、部署管线统一，但 agent 编排能力弱，checkpointer/中断恢复/多 agent 生态差距大）；TypeScript + LangChain.js（与前端同语言，但生态滞后、版本变动快）。
选 Python 的理由：agentic 生态最强且长期演进空间大；代价是新增一套 Python 部署管线——因是全新独立应用，风险被限制在该应用内部。编排层保持薄（图定义与 checkpointer 收敛在少量文件），保留未来迁移余地。

### D2. 模型直连：DashScope OpenAI 兼容端点 + DeepSeek 降级
主模型 qwen-plus（生成）/ qwen-turbo（意图路由与摘要），经 `https://dashscope.aliyuncs.com/compatible-mode/v1` 直连；备选 DeepSeek 官方 API。嵌入用本地 ONNX bge-small-zh-v1.5（512 维，CPU 推理，免嵌入 API 成本与网络依赖）。
备选：自部署开源模型（无 GPU、时延与效果不划算，排除）；云托管 RAG 服务（用户明确排除）。

### D3. 语义层：领域词表 YAML（ontology-lite）而非 OWL/SHACL/GraphDB
词表含 entities（表→概念）、synonyms（口语→规范条件）、query_rules（硬约束）、few_shots（示例对齐），注入路由与 SQL 生成提示词，并机械化为校验规则。
备选：完整知识工程栈（OWL 本体 + SHACL + 三元组存储 + SPARQL→SQL）。评估结论：本领域知识几乎全结构化、关系仅两三层深、schema 演进频繁，完整栈投入大一个数量级且产生第二份 schema 维护税；词表结构（entities→Class、columns→Property、rules→约束雏形）保留升格 OWL 的通路。

### D4. 查询三通道：模板化优先 + 受控自由 SQL + 检索兜底
- 模板通道：意图枚举 → 参数抽取（结构化 JSON）→ 参数化模板执行；空结果放宽一次非核心条件。LLM 不写 SQL 文本，误差面缩小到参数与模板选择。
- 自由 SQL 通道（完整版，v1 启用）：qwen-plus 生成 → 校验墙（sqlglot 解析、单语句/纯 SELECT、表列白名单、JOIN≤3 且带 ON、注入特征正则拦截、强制 LIMIT≤20）→ 失败自纠一次（注入特征命中直接拒，不自纠）→ 执行（只读账号 + 2s 超时 + 独立连接池）。
- 检索通道：阈值兜底 + 来源标注，见 D7。
- 日志闭环：全量落日志，同形态自由 SQL 达阈值且通过率高时离线标记为模板候选（模板从流量中生长，不在上线时穷举）。

### D5. 数据通道分工
房源/楼栋查询：guoxia-ai 直连 RDS 只读账号（SELECT 白名单五张表）。FAQ/须知/政策文档与预约信息：走 guoxia_center 内部 REST（静态 token）。理由：结构化查询统一走直连避免双协议；内容与身份数据必须走业务层。

### D6. 向量存储：进程内 Chroma（持久化目录）
备选：Qdrant/Milvus（独立服务，规模不匹配）；OpenSearch 向量版（云托管，排除）。原则：向量索引是内容源的缓存，可随时整体删除重建，不做备份。

### D7. 语料同步：行级水位 + 幂等 upsert + 推送触发
- 水位存"内容源返回的 updated_at"（服务端时间戳），禁止本机时钟参与比较（本机时钟偏差会误判全量过期）。
- 文档 id 稳定规则（faq:N / rule:N / doc:<id>:<sectionIdx>），upsert 幂等；水位仅写入成功后推进；内容删除按 source_key 传播。
- 触发：启动时、周期 5 分钟、内容源保存后 webhook 通知；失败指数退避，连续 15 分钟告警。
- 切块：FAQ 只嵌问题文本（答案入元数据）；文档按 `##` 标题切块，块文本前缀"《标题》· 章节"；600 字硬切带 50 字重叠；嵌入按内容哈希缓存。
- guoxia_center 侧：新增 `kb.doc.<docId>` 配置键（每篇一行，value 为 {title, content} JSON）；config_value 由 VARCHAR(5000) 扩为 TEXT。

### D8. 多轮记忆：三层模型 + 结构化参数继承
- 短期：最近 10 轮原始消息；超窗部分压缩为结构化摘要（只留事实）。
- 状态机保存 last_params（楼栋/户型/预算等），参数抽取做"继承+修改"合并——指代消解靠结构化状态而非纯文本历史。
- 工具结果与检索片段仅当前轮有效，不进下轮上下文。
- 语义缓存只对"独立完整、无指代"的提问生效；含指代提问跳过缓存。
- SQLite（langgraph-checkpoint-sqlite）持久化；7 天无活动清理；30 轮上限提示开新话题；手机号落盘前脱敏。

### D9. 接口与流式协议
POST /api/ai/chat（body: session_id 可选 + message），SSE 事件：meta / status / token / done（含 sources）/ error；GET /chat/{session_id}/history、DELETE /chat/{session_id}。nginx `/api/ai/` 反代，proxy_buffering off。

### D10. 本地优先的开发形态
uv 管理 Python 3.12 与依赖；uvicorn --reload 本地热调试；DashScope Key 走环境变量；本地 guoxia_center（DAILY）作为内容源与数据源；guoxia_app 经 Vite proxy 指向本地 AI 服务。生产部署（ECS 申请后）另行排期。

## Risks / Trade-offs

- [小程序 web-view 对 fetch 流式 SSE 的兼容性未验证] → M3 走查前置验证；兜底方案为轮询式分段返回。
- [自由 SQL 逃逸校验墙] → 纵深防御（只读账号 + 白名单 + 超时），最坏结果是查询慢或失败，不影响数据安全。
- [DashScope 服务不可用] → DeepSeek 自动降级 + 固定拒答文案。
- [语料同步失败导致政策回答陈旧] → 告警日志 + 各类型可配"过期即拒答该类型"开关。
- [直连 RDS 复刻业务规则漂移] → 词表 query_rules 即规则文档；schema 变更纳入既有评审流程。
- [Python 运维面新增] → 仅一个无状态服务，systemd + venv，deploy 脚本复用现有线上/线下拆分模式。

## Migration Plan

1. 本地开发与联调（guoxia-ai 本地起服务，连本地 guoxia_center DAILY 环境）。
2. DAILY 部署验证（服务器获批后）：nginx 路由、systemd 单元、只读账号与内部 token 配置。
3. 生产部署：先加 /api/ai/ 路由灰度（前端开关控制聊天入口），观察日志与成本指标后全量。
4. 回滚：nginx 摘除 /api/ai/ 路由 + 前端恢复预告卡片；guoxia_center 内部接口与 kb.docs 保持向后兼容，无需回滚。

## Open Questions

- 生产 ECS 是否已有/需装 Python 运行时（不影响 M0~M4 本地开发，部署期再定）。
- guoxia_center 内部 token 具体机制：新增静态 token 配置（倾向）还是复用现有 admin session 机制（部署期定）。
- kb.docs 政策文档的首批内容由运营提供；切块与阈值的最终参数以评测集调优为准。
