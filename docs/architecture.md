# guoxia-ai 详细设计文档

> 版本：基于 feature 分支 add-agent-loop-answer（2026-12-03，OpenSpec change add-ai-chat-agent 已归档 + add-agent-loop-answer 已归档 + add-ai-eval-tuning 实施中）
> 范围：本文档描述当前代码实现，非规划稿。

## 1. 概述

guoxia-ai 是「轻亭看房」的 AI 智能管家：对租客的看房/租房问题做**结构化查询优先、知识检索兜底、拒答转人工**的三通道答疑，且**最终答案一律经独立 LLM 合成角色输出**——检索/查询结果只作为证据喂给合成角色，不直接面向用户。完全自研编排（除 LLM 调用外无云托管组件）。

技术栈：

| 层 | 选型 |
|---|---|
| 语言/工程 | Python 3.12 + uv（pyproject.toml） |
| Web | FastAPI + uvicorn，SSE 流式 |
| 编排 | LangGraph（StateGraph + SQLite checkpointer 持久化） |
| LLM | OpenAI 兼容 API 直连：qwen（DashScope）/ deepseek 经 `LLM_PROVIDER` 切换；planner / synthesizer / rerank 均复用提供方模型 |
| 嵌入 | 本地 ONNX bge-small-zh-v1.5（512 维，CPU 推理，模型文件脚本下载不入库） |
| 向量库 | 进程内 Chroma（PersistentClient，cosine 空间） |
| 结构化数据 | RDS MySQL 只读账号（aiomysql 连接池 + 语句超时 kill） |
| 语料源 | guoxia_center 内部 REST（静态 token，含 FAQ/须知/政策文档） |
| 本地存储 | SQLite：checkpoints.db（会话）、app.db（预算/查询日志/语义缓存/会话元数据） |

## 2. 目录结构

```
src/guoxia_ai/
├── main.py              # FastAPI 装配：GraphBundle、调度器、生命周期
├── config.py            # 环境变量集中读取（Settings dataclass）+ config/agent.yaml 加载
├── llm/models.py        # LLM 工厂（qwen/deepseek）+ ChatModelRouter
├── agent/               # LangGraph 图与多轮记忆
│   ├── graph.py         # 7 节点主图：护栏→路由→抽取→规划循环→合成/拒答
│   ├── state.py         # ChatState 定义与归并函数、bundle_of(config)
│   ├── intent.py        # 意图路由（枚举五类 + 词表/位置问句硬分类 + 阈值兜底）
│   ├── params.py        # 参数抽取 + 词表/预算硬规则 + last_params 继承/覆盖/重置合并 + reset 确定性守卫
│   ├── loop.py          # agent loop 节点：planner LLM（bind_tools）+ 工具执行循环
│   ├── tools.py         # query_db / retrieve_kb 工具实现与证据序列化、去重合并
│   ├── synthesize.py    # 独立合成输出 LLM 角色（禁编造 + 脱敏 + 来源标注）
│   ├── guardrails.py    # 日预算/单轮 token 上限/手机号脱敏/固定拒答文案
│   └── memory.py        # SessionStore（会话元数据+语义缓存）+ MemoryManager（摘要压缩）
├── query/
│   ├── templates.py     # 参数化查询模板（房源/楼栋）+ 空结果放宽
│   ├── executor.py      # 只读执行器（连接池、2s 超时断连 kill）
│   ├── channel.py       # 自由 SQL 通道（生成→校验→自纠→执行）
│   ├── sqlgen.py        # 自由 SQL 生成（schema+规则+few-shot 注入）
│   ├── sqlguard.py      # 校验墙（sqlglot + 白名单 + 注入正则）
│   └── sqllog.py        # 查询日志 + 模板晋升标记 + 动态 few-shot 供给
├── kb/
│   ├── embedding.py     # 本地 ONNX 嵌入（CLS 池化 + L2 归一 + 哈希缓存）
│   ├── chunking.py      # 三类语料切块（FAQ 只嵌问题等）
│   ├── source.py        # 中心侧内部接口客户端
│   ├── store.py         # Chroma 存储与检索（阈值粗滤 + LLM 重排 + 来源标注）
│   ├── rerank.py        # LLM reranker：编号候选一次调用 listwise 打分（JSON 分数数组）
│   ├── sync.py          # 行级水位同步（幂等 upsert + 删除传播 + 告警）
│   └── triggers.py      # 触发编排（启动/周期 5min/webhook）
├── glossary/
│   ├── loader.py        # 词表加载 + mtime 热更新
│   └── glossary.yaml    # entities/synonyms/query_rules/few_shots/sql_few_shots
├── trace/
│   ├── collector.py     # 显式链路采集器（node/llm/tool 上下文管理器 + NULL_TRACE）
│   └── store.py         # TraceStore：traces.db 链路落库/查询 + 评测报告表
├── routes/
│   ├── chat.py          # POST /api/ai/chat（SSE + 语义缓存命中短路 + trace 落库）
│   ├── sessions.py      # GET/DELETE /api/ai/chat/{session_id}
│   ├── internal.py      # GET /api/internal/traces·sessions·evals（内部查询，token 鉴权）
│   └── kb.py            # POST /api/internal/kb/sync（webhook）
evals/                   # 三层评测（L1 检索/L2 语义/L3 金标集 + run_eval.py + mock_bundle.py）
scripts/download-embedding-model.sh   # 嵌入模型下载（hf-mirror 优先 + sha256 校验）
config/agent.yaml        # 可调优参数（轮数/召回/重排/温度），env > yaml > 默认
docs/                    # local-dev.md / deploy/README.md / 本文档
openspec/                # OpenSpec 变更管理
```

## 3. 整体流程图

### 3.1 一次对话请求全链路

> 图例：🟡 = 调用 LLM 的节点（黄色高亮）；route 仅在词表与指代继承都未命中时调用。

```mermaid
flowchart TD
    A[POST /api/ai/chat<br/>message + session_id?] --> B{语义缓存开启<br/>且非指代提问<br/>且缓存命中?}
    B -- 是 --> C[SSE 直接返回缓存答案<br/>cache: true<br/>零 LLM 调用]
    B -- 否 --> D[guard_input<br/>日预算 / 单轮 token 上限]
    D -- 超限 --> R1[refuse 固定文案]
    D -- 通过 --> E[route 意图路由<br/>指代继承 &gt; 词表 &gt; 位置问句 &gt; LLM<br/>🟡 仅前三者未命中时]
    E -- chitchat --> R1
    E -- 其余意图 --> F[extract_params<br/>参数抽取 + 词表/预算硬规则<br/>与 last_params 合并 + reset 守卫<br/>🟡 必调 LLM]
    F --> G[agent_loop 规划循环<br/>🟡 每轮 planner 一次<br/>工具 query_db / retrieve_kb<br/>证据累积，至多 agent.max_rounds 轮]
    G -- 轮内预算超限 --> R1
    G -- 有证据 --> H[synthesize 合成输出<br/>🟡 独立 LLM 角色<br/>证据 + 禁编造指令 → 最终答案]
    G -- 无证据 --> R1
    H --> L[SSE 流式输出<br/>meta/status/token/done]
    L --> M[落库：查询日志 / 预算消耗 /<br/>语义缓存写入（非指代问题）]
    R1 --> N[SSE 输出拒答文案<br/>含客服电话]

    classDef llm fill:#fff3cd,stroke:#f0ad4e,stroke-width:2px;
    class E,F,G,H llm;
```

**单轮 LLM 调用分布**（按最坏路径累计；query_db 内部自由 SQL 生成/自纠、retrieve_kb 内部 rerank 均另计）：

| 路径 | LLM 调用次数 | 说明 |
|---|---|---|
| 语义缓存命中 | 0 | 直返缓存，不构图 |
| 闲聊 / 越界 / 预算超限 | 0～1 | guard 超限为 0；闲聊经 route 可能 1 次（词表未命中时） |
| FAQ 类 → 检索无证据 → 拒答 | 2～5 | route 0～1 + extract 1 + planner 每轮 1（至多 3）+ rerank 0（空召回短路） |
| FAQ 类 → 检索命中 → 合成 | 4～7 | 上一行 + rerank 1 + synthesize 1 |
| 房源/楼栋查询（模板一轮命中） | 3～4 | route 0～1 + extract 1 + planner 1 + synthesize 1 |
| 模板空结果 → 自由 SQL（同一工具内） | +0～2 | 生成 1 + 自纠至多 1（注入特征不自纠） |
| 多轮工具/失败重试 | 每轮 +1 | planner 每轮一次，轮数受 agent.max_rounds 约束 |

### 3.2 知识库同步链路

```mermaid
flowchart LR
    S1[应用启动<br/>后台异步不阻塞] --> T[SyncService.sync_once]
    S2[周期任务 5 分钟<br/>APScheduler] --> T
    S3[webhook<br/>POST /api/internal/kb/sync] --> T
    T --> F[GET center /api/internal/ai/knowledge?since=水位<br/>X-Internal-Token]
    F --> C[chunk_item 切块<br/>FAQ 只嵌问题 / 文档按 ## 章节]
    C --> U[Chroma upsert 幂等写入]
    F --> D[deleted_keys → 删除传播]
    U --> W[水位推进到 max updated_at<br/>仅全部写入成功后]
    D --> W
    F -- 失败 --> A[指数退避 + 连续 15 分钟告警<br/>水位不动，重跑不丢不重]
```

## 4. 功能清单

| 编号 | 功能 | 说明 | 入口/模块 |
|---|---|---|---|
| F1 | 流式对话 | SSE 事件协议 meta/status/token/done(error)/error，支持 session_id 续聊 | routes/chat.py |
| F2 | 意图路由 | 五类意图：房源/楼栋/预约/FAQ/闲聊；词表硬分类 + 位置问句硬分类 + 多轮指代继承 + LLM 兜底 | agent/intent.py + graph.py |
| F3 | 房源查询 | 按楼栋/户型/租金区间/自助开门/电梯组合查询，前缀户型匹配 | query/templates.py |
| F4 | 楼栋查询 | 楼栋信息（地址/电梯/自助开门/管家），最新优先排序 | query/templates.py |
| F5 | 空结果放宽 | 房源无结果且含预算上限时放宽预算重查一次（query_db 工具内） | agent/tools.py |
| F6 | 自由 SQL 查询 | LLM 生成 SQL，校验墙（白名单/注入拦截/LIMIT）+ 失败自纠一次，可开关；由 query_db 工具在模板落空后触发 | query/channel.py + agent/tools.py |
| F7 | 知识检索 | Chroma 向量检索：k=retrieval.k 召回 → min_similarity 粗滤 → LLM rerank 取 top_n（失败回退相似度序），来源标注 | kb/store.py + kb/rerank.py |
| F8 | 拒答转人工 | 闲聊/无证据/预算超限/超长输入固定文案 + 客服电话（不经过 LLM） | agent/guardrails.py |
| F9 | 多轮记忆 | 会话持久化（checkpointer）、参数继承合并、超窗摘要压缩（未接线，见 §8） | agent/params.py + memory.py |
| F10 | 语义缓存 | 独立完整提问命中缓存直返；含指代问题跳过；答案+来源缓存 | memory.py + routes/chat.py |
| F11 | 日预算与单轮上限 | DAILY_COST_CAP / SINGLE_TURN_TOKEN_CAP，SQLite 按日累计；循环每轮复查 | agent/guardrails.py + agent/loop.py |
| F12 | 手机号脱敏 | 进模型前（chat 路由）与合成输出后（synthesize_node）双向掩码（138****8000） | agent/guardrails.py + agent/synthesize.py |
| F13 | 知识库同步 | 行级水位增量同步、幂等 upsert、删除传播、连续失败告警 | kb/sync.py |
| F14 | 同步触发 | 启动后台 + 周期 5min + webhook 即时 | kb/triggers.py + routes/kb.py |
| F15 | 本地嵌入 | ONNX bge-small-zh-v1.5 512 维，内容哈希缓存，模型缺失有明确提示 | kb/embedding.py |
| F16 | 查询日志闭环 | 全量落库（问题/意图/路径/SQL/校验/执行/时延），自由 SQL 达标标记模板候选 | query/sqllog.py |
| F17 | 会话生命周期 | 历史读取/删除接口、7 天无活动清理、30 轮上限提示 | routes/sessions.py + main.py |
| F18 | 评测回归 | 100 条金标集、mock/真实模式、缓存回归、--min-pass-rate 退出码 | evals/run_eval.py |
| F19 | 领域词表 | ontology-lite：表列白名单/口语归一/硬约束/few-shot，mtime 热更新 | glossary/ |
| F20 | Agent 循环 | planner LLM（bind_tools）多轮规划，工具失败反馈重试，轮数上限强制终结，预算每轮复查 | agent/loop.py |
| F21 | 统一合成输出 | 所有有证据回答经独立 synthesize LLM 角色生成（禁编造、证据不足固定文案、失败降级文案） | agent/synthesize.py |
| F22 | 检索重排 | 检索候选经 LLM listwise 打分排序取 top_n，失败告警回退相似度序（复用提供方主模型，无本地重排模型） | kb/rerank.py |

## 5. 模块关键逻辑

### 5.1 配置（config.py + config/agent.yaml）

`Settings` frozen dataclass 一次性读取环境变量（`load_settings`），模块级单例 `settings`。开关型走 `_as_bool`（1/true/yes/on），数值型 `_as_int/_as_float`。

可调优参数（轮数/召回/重排/温度）走 `config/agent.yaml`：优先级 **env > yaml > 默认值**；yaml 缺失/非法/越界时回退默认并告警（fail-safe）。关键项见 §7。

### 5.2 LLM 工厂（llm/models.py）

- `build_llm(settings, role)`：`LLM_PROVIDER=deepseek` 时所有角色统一 `deepseek-chat`；qwen 下 router 角色用 `qwen-turbo`，其余 `qwen-plus`。planner/synthesizer/rerank 均复用提供方模型（rerank 走 role="rerank"）。
- 直连 OpenAI 兼容端点（`ChatOpenAI`），超时 15s。
- `ChatModelRouter`（主失败切备选）**已实现但未接入任何节点**，主模型失败当前直接进入 chat 路由的 error 事件——见 §8 遗留项。

### 5.3 领域词表（glossary/）

词表是 schema 事实源，三个消费方：意图路由（synonyms 硬分类）、参数抽取（口语归一）、自由 SQL（entities 白名单 + query_rules + few_shots 注入）。

- **entities**：表→概念/描述/列清单（t_property/t_building/t_housekeeper），`column_whitelist()` 直接喂给校验墙。
- **synonyms**：口语→规范条件。kind 有 layout（值两室/三室/…，前缀匹配）、self_open、has_elevator、faq（值如 水电费/租约/停车）。
- **热更新**：按文件 mtime，内容变化后下次读取自动重载。
- **normalize**：长别名优先（按长度降序），避免子串误命中；每类只取首个最长命中。

### 5.4 意图路由（agent/intent.py + graph.route_node）

优先级：**词表硬分类 > 多轮指代继承 > LLM 模型**。

1. `IntentRouter.glossary_intent(message)`：命中 faq 词 → faq_query；命中户型词 → property_query；置信度 1.0，不花模型调用。
2. 未命中且上一轮为结构化查询（property/building）且本轮含指代词（那/别的/换成/还是/再帮/其他/另外/同样）→ 沿袭上一轮意图（anaphora）。
3. 否则 LLM 按 SYSTEM_PROMPT 输出 JSON {intent, confidence}；解析失败、意图名非法或置信度 < 阈值（默认 0.6）→ 落 faq_query 检索兜底（fallback=True）。

五类意图后续路由：chitchat → 拒答；其余 → 参数抽取 → agent loop（由 planner 决定工具选择）。

### 5.5 参数抽取与合并（agent/params.py）

- LLM 抽取 JSON：building/layout/rent_min/rent_max/self_open_only/has_elevator/reset/reset_keys；上一轮条件随提示词注入做指代消解。
- **词表硬约束**：`_apply_glossary` 用词表命中机械覆盖 LLM 值（"不带电梯"长别名优先于"电梯"）。
- **预算硬规则**：`_apply_budget_rule` 用「数字+以下/以内/之内」→ rent_max、「数字+以上/起」→ rent_min 机械覆盖 LLM 值——LLM 对「500 以下的房子」偶发漏抽会导致放宽链路失效；时间/距离/面积数字（"30分钟以内"/"60平以上"）不受影响。
- **reset 确定性守卫**：抽取结果 reset=true 且无任何新条件时强制 reset=false——「重新推荐/重新找」类请求保留上轮参数；「换个楼栋重新找」仍经 reset_keys 只清 building。带新条件的 reset=true（如「全部重来，找一室」）正常生效。
- **merge_params 三语义**：继承（未提及沿用 last_params）、覆盖（本轮非 null 值替换）、重置（reset=true 清空全部；reset_keys 如 ["building"] 清指定键）。
- 合并结果存 state.params，跨轮持久（checkpointer）。

### 5.6 Agent 循环（agent/loop.py）

`agent_loop_node`：手写 while 循环（非 ToolNode），**每轮 = 一次 planner LLM 调用**：

1. 轮数从 1 起，达到 `agent.max_rounds`（默认 3）强制终结；
2. 每轮先复查预算（BudgetTracker.check，按累计上下文估算）——超限即返回 refuse(budget)；
3. `planner.invoke(messages)`：planner = 主模型 `bind_tools([query_db, retrieve_kb])` + planner_temperature；系统提示词声明「禁止直接回答用户、只负责收集证据、最多 N 轮」；
4. 无 tool_calls → 视为证据收集完毕，退出循环；
5. 有 tool_calls → 逐个经 bundle 执行（query_db / retrieve_kb / 未知工具反馈文案），ToolMessage 回填循环上下文（含失败文案），供下一轮重试或换工具；
6. 证据跨轮累积：`query_result` 按行 id 去重、`retrieved_docs` 按 metadata.key 去重；`tool_errors` 记录失败反馈；
7. planner 调用异常 → 告警并终止循环（保留已积累证据）。

循环上下文（SystemMessage/工具消息）只存在于节点内部，不写入 state.messages；最终证据经 state 交接给 synthesize 角色。

### 5.7 工具（agent/tools.py）

`@tool` 装饰仅用于向 planner 广播 schema（名称/参数/描述），实际执行经 bundle 注入：

- **query_db**（`run_query_db`）：参数化模板查询（按意图选房源/楼栋模板）→ 空结果且含 rent_max → 放宽预算重查 → 仍空 → 自由 SQL 通道（FREE_SQL_ENABLED 开关）→ 成功回行集文案，失败/无结果回 `NO_RESULT_DB_COPY`（引导换条件或改检索）。行数超过 CONTEXT_ROW_LIMIT（10）只展示前 10 条并标注总数。
- **retrieve_kb**（`run_retrieve_kb`）：`store.retrieve(query)`（阈值粗滤 + LLM 重排 top_n）→ 无结果回 `NO_RESULT_KB_COPY`。
- 序列化：`rows_text`（房源/楼栋按意图模板化行文本）、`docs_text`（知识库条目，FAQ 块同时输出问题与 metadata.answer 答案文本，修复「只回显问题」缺陷）。

### 5.8 合成输出（agent/synthesize.py）

`synthesize_node`：**独立对外输出 LLM 角色**（synthesizer = 主模型 + synthesize_temperature）：

- 提示词 = 系统指令（口语化、先结论后细节、严格基于证据禁编造、证据不足只回复固定文案、放宽预算证据必须作答并说明放宽）+ 用户问题 + 查询条件 + 证据全文（查询行 + 知识库资料）；
- 图上无证据时（query_result 与 retrieved_docs 皆空）直接走 refuse 固定文案，**不调用合成模型**；
- **放宽预算拒答兜底**：`budget_relaxed` 时 human 消息追加强制指令；合成器仍输出固定拒答文案则追加 `RELAXED_RETRY_HINT` 重试一次（防预算差距大时保守拒答压过提示词规则）；
- **条件感知拒答文案**：结构化查询（property/building_query 且 params 非空）查无行时，合成器拒答文案替换为「暂时没有找到符合您条件的房源/相关楼栋信息」（调条件再试 + 客服电话），替代泛化的「找不到相关信息」；
- 合成调用失败 → `SERVICE_UNAVAILABLE_COPY`（服务暂不可用）降级；
- 输出经 `mask_phone` 脱敏；sources 从 retrieved_docs 按来源去重标注；回答写入 messages。

### 5.9 查询模板（query/templates.py）

- `build_property_query(params)`：`p.status='AVAILABLE' AND p.rent_status='PENDING_RENT'` 固定过滤 + 楼栋名 `b.name LIKE %name%`（部分匹配）+ 户型 `p.layout LIKE '两室%'`（前缀）+ 租金区间 + `b.self_open_supported = 1`（自助）/ `= 0 OR IS NULL`（管家带看，兼容存量 NULL）+ `b.has_elevator = %s`；`ORDER BY p.rent ASC LIMIT 20`。
- `build_building_query(params)`：LEFT JOIN t_housekeeper 带出管家名；`ORDER BY b.id DESC LIMIT 20`（最新优先）。
- 全部参数化占位符，无字符串拼接注入面。
- 放宽：`relaxable`（存在 rent_max 时）→ 重查一次去掉租金条件。

### 5.10 查询执行器（query/executor.py）

- aiomysql 连接池（maxsize 3，autocommit，utf8mb4），DSN 解析支持 URL 编码账号密码。
- **语句超时 kill**：`asyncio.wait_for` 超时（默认 2s）后同步 `conn.close()` 断开 TCP 让 MySQL 终止执行中的查询，连接不回池，抛 `QueryTimeoutError`。
- 只读账号是自由 SQL 的最终兜底防线。

### 5.11 自由 SQL 通道（query/channel.py + sqlgen.py + sqlguard.py）

**生成**：系统提示词 = 词表 entities 全量 schema + query_rules 硬规则 + 静态 `sql_few_shots` + 动态 few-shot（查询日志最近 2 条校验通过的 SQL）；只输出 JSON {sql, reasoning}；已知结构化参数（last_params）随用户消息注入。

**校验墙**（`validate_sql`，逐规则）：
1. 注入特征正则（INTO OUTFILE/LOAD_FILE/SLEEP/INFORMATION_SCHEMA/@@/PREPARE 等 17 条）——命中**直接拒，不自纠**；
2. sqlglot 解析（mysql dialect）+ 仅单语句 + 仅 SELECT；
3. 表白名单（词表 entities 派生）+ 列白名单（按表别名解析）；
4. JOIN ≤ 3 且必须带 ON；
5. 强制 LIMIT 且为整数常量且 ≤ 20。

**自纠**：非注入类校验失败 → 携带错误信息重新生成一次；再失败即降级（返回无结果文案，由 planner 决定换检索）。

**执行**：复用 QueryExecutor，2s 超时；任何异常都降级不抛给用户。通道整体受 `FREE_SQL_ENABLED` 开关控制（默认关闭，未启用直接返回无结果文案）。

### 5.12 查询日志与模板晋升（query/sqllog.py）

- `query_log` 全量落库：session/question/intent/path(template|free_sql)/SQL/validation_ok/execution_ok/result_count/latency_ms。
- `sql_shape()` 字面量归一化（'xx'/123 → ?），同形态自由 SQL 计数。
- `maybe_promote`：同形态 ≥ 阈值次数（默认 10）且校验+执行通过率 ≥ 90% → 写入 `template_candidates` 打标，供离线决定升格参数化模板（不在线自动生效）。
- `recent_free_sql_shots`：为生成器提供动态 few-shot 的取数口。

### 5.13 本地嵌入（kb/embedding.py）

- `LocalEmbeddingModel`：onnxruntime（CPUExecutionProvider）跑 Xenova bge-small-zh-v1.5 fp32 导出；tokenizers 库做 truncation(512)/padding；**CLS 池化 + L2 归一化**输出 512 维；兼容动态/静态 batch。
- 模型文件（model.onnx + tokenizer.json）gitignored，`scripts/download-embedding-model.sh` 下载（hf-mirror 优先、huggingface.co 回退、sha256 校验、已验证跳过）；缺失时抛 `EmbeddingModelNotFound` 并附修复提示。
- `EmbeddingClient`：按内容 sha256 缓存向量（同步与查询共用），避免重复推理。

### 5.14 语料切块（kb/chunking.py）

| 类型 | 切块策略 |
|---|---|
| faq | 只对**问题**文本嵌入，答案放元数据（检索命中直接带答案） |
| rule（须知） | 整条一段，文本前缀《标题》 |
| doc（政策文档） | 按 `## ` 行切章节，块文本前缀「《标题》· 章节」；长文本 600 字硬切、相邻重叠 50 字 |

块 id 稳定（faq:N / rule:N / doc:N:sectionIdx），同步 upsert 幂等；删除按 metadata.key 传播。

### 5.15 同步服务（kb/sync.py）

- **行级水位**：水位只存内容源返回的 `updated_at`（服务端时间），本机时钟不参与比较；since 包含式（>=）重复下发靠稳定 key 幂等覆盖。
- 水位**仅在本轮全部写入成功后**推进到 max(updated_at)；中断重跑不丢不重；空批次不推进（避免跳过并发写入），代价是空库反复全量拉取。
- `deleted_keys` 删除传播。
- 连续失败超 15 分钟告警日志；成功即重置。

### 5.16 存储与检索（kb/store.py）

- Chroma PersistentClient + `kb_index` 集合（cosine 空间），自定义嵌入函数实现 chroma 1.x 协议（name=get_config/build_from_config，name="guoxia-bge-v1"——嵌入实现变更后需清库重建）。
- `retrieve(query, k=retrieval.k)`：相似度 = 1 - distance，低于 `retrieval.min_similarity`（默认 0.5）的丢弃——低于阈值不硬答。
- **LLM 重排**：粗滤后经 `LLMReranker.rerank` 打分排序，取 top_n（默认 3）返回；重排失败告警并回退相似度序（fail-safe，不影响召回完整性）。
- 来源标注：doc → 《标题》· 章节；rule → 《标题》；faq → 参考常见问题；FAQ 答案随 metadata.answer 透出。

### 5.17 检索重排（kb/rerank.py）

- `LLMReranker.rerank(query, candidates)`：**复用当前提供方主模型单次调用**（无本地重排模型、无下载）：编号候选（1. 2. …）+ 指令「按相关度打 0-10 分，只输出 JSON 数组」；
- 解析：正则取首个 `[...]` 段 → json.loads → 长度必须等于候选数，否则抛 `RerankUnavailable`；调用异常同样抛出；
- 空候选短路返回空列表；store 捕获 `RerankUnavailable` 时降级相似度序并告警。
- 成本影响：每次 KB 召回非空增加 1 次 LLM 调用。

### 5.18 同步触发（kb/triggers.py + routes/kb.py）

启动时 `asyncio.create_task` 后台同步（不阻塞启动）+ APScheduler 每 5 分钟 + webhook `POST /api/internal/kb/sync`（X-Internal-Token 校验，配置为空时不校验）。所有入口经 `_run_safely` 吞异常，单次失败不影响服务。

### 5.19 会话与语义缓存（agent/memory.py）

- `session_meta`：thread_id → 轮数/活跃时间；`touch` 返回累计轮数，≥ `SESSION_MAX_ROUNDS`（30）时回答尾部追加开新话题提示。
- `semantic_cache`：question_norm（去空白小写）→ answer/sources/hits。写入条件：答案非空且**非指代提问**；命中条件：开关开启 + 非指代。命中后直返 SSE（cache: true），不再走图。
- 指代检测 `is_anaphoric`：启发式标记（那/呢/它/这/换/再/刚/也/前面/刚才/上一…）。
- 7 天无活动清理由 main 的 APScheduler 日任务驱动（cleanup 删 session_meta；checkpointer 数据另行管理）。

### 5.20 超窗压缩（agent/memory.py MemoryManager）

`MemoryManager.compact` 实现「摘要 + 最近窗口」压缩：超过 token 预算（默认 2000）且轮数超窗口（默认 10 轮）时，最早消息经 LLM 压缩为只留事实的摘要；摘要后仍超预算则只留摘要+最近一轮并截断。**注意：该能力已实现并通过单测，但当前未接入任何图节点**（见 §8 遗留项）；现状多轮上下文 = checkpointer 持久化的结构化状态（intent + params），路由与抽取只看最近一条用户消息。循环内部工具消息只存在于节点局部，不进 messages 通道；证据（query_result/retrieved_docs）存 state，随提示词注入合成角色。

### 5.21 护栏（agent/guardrails.py）

- **guard_input 节点**（先于一切模型调用）：①日预算剩余不足本轮消耗 → refuse(budget)；②近 20 条历史 + 本轮估算 token 超单轮上限（默认 4000）→ refuse(turn_too_long)。token 估算：每 2 字符 ≈ 1 token。
- **循环内复查**：agent_loop 每轮调用 `tracker.check(cumulative)`，防止多轮工具调用放大成本越过日预算。
- **预算记账**：`spend(message, answer)` 在回答完成后计入 SQLite 按日累计；`daily_cap=0` 表示不限。
- **手机号双向脱敏**：进模型前（chat 路由 mask）+ 合成输出后（synthesize_node mask），支持 13800138000 与 138-0013-8000 两种格式。
- **固定拒答文案**（产品口径，含客服电话 0755-36527999）：闲聊/无证据/预算/超长四类，不经过 LLM；其中无证据分支对带条件的房源/楼栋查询给出条件感知文案（「暂时没有找到符合您条件的房源/相关楼栋信息」）。

### 5.22 API 路由（routes/）

| 接口 | 说明 |
|---|---|
| `POST /api/ai/chat` | SSE 流；meta（session_id/model）→ 缓存命中直返 或 status→token 分块（每 4 字）→ done（sources）；异常 → error 事件；`X-Accel-Buffering: no` 适配 nginx |
| `GET /api/ai/chat/{session_id}/history` | 从 checkpointer 读消息 + session_meta 轮数；两者皆空返回 404 |
| `DELETE /api/ai/chat/{session_id}` | 删 session_meta + checkpointer thread，204 |
| `POST /api/internal/kb/sync` | 知识库同步 webhook（token 校验） |
| `GET /api/internal/traces/{trace_id}` | 单轮链路全量 JSON（见 5.24） |
| `GET /api/internal/sessions/{session_id}/traces` | 会话全部轮次链路摘要列表 |
| `GET /api/internal/evals` / `GET /api/internal/evals/{report_id}` | 评测报告列表（近 20 条分层指标）/ 报告全量 JSON |
| `GET /health` | 存活探针 |

### 5.23 应用装配（main.py）

- `_build_bundle`：组装 GraphBundle（router/extractor/planner/synthesizer/memory/tracker/logger/session_store/trace_store），按配置挂 executor（MYSQL_READONLY_DSN）、free_sql（FREE_SQL_ENABLED）、store（CENTER_BASE_URL，含 LLMReranker）。
- lifespan：建 data 目录 → KB 触发器（后台同步 + 周期）→ checkpointer → 24h 会话清理任务 → 优雅关闭。
- 所有业务对象经 `configurable.bundle` 注入图节点，测试可整体替换为 fake。

### 5.24 链路采集（trace/）

每轮对话生成一条 trace：**traceId = 一轮**，`session_id` + `turn_index` 关联多轮，实现「输入 → 路由/抽取 → 每轮 planner/工具调用 → 合成输出」完整链路回放。

- **采集方式**：显式 `TraceCollector`（collector.py）提供 `node`/`llm`/`tool` 三类上下文管理器，在节点/LLM/工具调用点手工埋点，组装事件树（父 span 挂 children，含起止时间与耗时）。经图 `configurable.trace` 注入；未启用时各调用点拿到 `NULL_TRACE` 替身，代码路径不变、零采集开销。
- **落库**：chat 路由在 `ainvoke` 返回后调用 `finish()` 取整轮 payload（path_used / loop_rounds / tool_errors / guard_flags / total_tokens / elapsed_ms / llm_calls / tool_calls / nodes 事件树），`INSERT OR REPLACE` 写入独立 `traces.db`（与 app.db 分离，可单独清理归档）；写库失败仅告警，不影响问答。
- **开关**：`TRACE_ENABLED`（默认 true）。关闭后零采集零落库，是链路问题的即时降级手段（改动不回滚代码）。
- **清理**：24h 会话清理任务同步调用 `TraceStore.cleanup_orphans`——会话已删除的链路按超龄（7 天）删除；`delete_for_sessions` 随会话删除联动清理其全部链路。

### 5.25 内部查询 API（routes/internal.py）

供 guoxia_center 代理与小二端消费的只读查询接口（trace 详情 / 会话链路列表 / 评测报告），与 kb webhook 同一鉴权模型：`X-Internal-Token` 头比对 `CENTER_INTERNAL_TOKEN`，配置了 token 时不一致一律 401（fail-closed）；未配置时为便于本地联调放行（生产必须配置）。链路/报告不存在返回 404，存储未初始化返回 503，不泄露内部细节。

### 5.26 三层评测与调优闭环（evals/）

离线回归脚本 `python -m evals.run_eval`（`--level l1|l2|l3|all`，默认 l3），mock / 真实双模式，报告统一 JSON：

```json
{
  "report_id": "uuid", "created_at": "…", "mode": "mock|real",
  "summary": {"total": 100, "passed": 98, "pass_rate": 0.98, …},
  "results": [{"case_id": "…", "passed": true, "trace_id": "…", …}],
  "levels": {"l1": {"passed": …, "total": …, "pass_rate": …}, "l2": …, "l3": …}
}
```

- **L1 检索精度**（retrieval_set.yaml 10 条 + retrieval.py）：按 `metadata.key` ∈ expect_sources 判命中（不看文本），指标 recall@k / MRR / FAQ 命中率。mock = 按 yaml 内 scripted 候选按 score 降序（rerank 降级为相似度序）；真机 = 生产语料库 `KnowledgeStore.retrieve`（含 LLM 重排）。
- **L2 语义评测**（golden_answers.yaml 8 条 + semantic.py）：反向生成法——qwen 从人工精选金标答案生成问题 → 双模式作答（裸调用 BareAnswerer：只喂语料库直接回答；完整链路 AgentAnswerer：经真实 chat HTTP 管线）→ qwen 多裁判（信息一致性/完整性/表述质量/简洁性 4 视角 × judge_count 次，10 分制，全部 ≥ judge_threshold=7 才通过，ThreadPoolExecutor 并行）。生成/裁判失败记 execution_failed，不计入通过率分母、不中断整体。mock 组件确定性：裸模式必过（语料含金标）、完整链路诚实失败（mock 管线答不了 FAQ），故 mock 全量退出码仍为 0（L2 不设门槛）。
- **L3 金标集回归**（golden_set.yaml 100 条 + 断言规则）：房源筛选 40 / 楼栋 15 / FAQ 30 / 预约 10 / 越界 5；found（期望词命中）/ refuse（固定文案）/ refuse_or_answer 确定性断言，无 LLM 裁判。多轮组经同一 session 串跑，每轮 traceId 从 `list_session_traces` 回填进结果——失败用例凭 traceId 直查 5.24/5.25 的完整链路定位原因。
- **门槛与退出码**：`--min-pass-rate`（默认 0.9），L1/L3 不达标退出码 1（CI 可挂）；L2 不设门槛（生成式指标波动大，仅供人工审阅）。
- **报告持久化**：主路径写 `--report` 文件并归档 `<报告目录>/reports/report-<ts>.json`；**真实模式**额外写入 traces.db 的 reports 表（经 5.25 内部 API 供小二端查询），mock 不落库。
- **调优闭环**：修改 config/agent.yaml 或环境变量（检索 k / 相似度阈值 / 重排 top_n / 温度 / 轮数）→ mock 全量验证管线 + 真机抽样（`--sample 10 --seed 42`，含失败用例）→ 对比 reports 表分层指标 → 达标后归档 change。mock 保证离线可复现，真机抽样控制 token 成本。

## 6. 图结构与状态

```mermaid
flowchart LR
    START --> guard_input
    guard_input -- refuse_reason --> refuse
    guard_input -- 通过 --> route
    route -- chitchat --> refuse
    route -- 其余 --> extract_params --> agent_loop
    agent_loop -- 轮内预算超限 --> refuse
    agent_loop -- 有证据 --> synthesize
    agent_loop -- 无证据 --> refuse
    synthesize --> END
    refuse --> END

    classDef llm fill:#fff3cd,stroke:#f0ad4e,stroke-width:2px;
    class route,extract_params,agent_loop,synthesize llm;
```

> 图例：黄色 = 可能调用 LLM 的节点（route 为条件调用，extract_params 必调，agent_loop 每轮一次，synthesize 有证据时一次）；guard_input / refuse 无 LLM 调用。

ChatState 字段（checkpointer 持久化）：

| 字段 | 归并方式 | 说明 |
|---|---|---|
| messages | add_messages | 用户/助手消息（模型可见的唯一通道；循环内部工具消息不写入） |
| intent | 覆盖 | 本轮意图，跨轮保留供指代继承 |
| params | 覆盖 | 结构化参数（继承+修改的产物） |
| query_result | 覆盖 | 循环累积的查询行（按 id 去重，不进消息通道） |
| retrieved_docs | 覆盖 | 循环累积的检索片段（按 metadata.key 去重，不进消息通道） |
| guard_flags | dict 合并 | 各节点打标（refuse_reason/intent_fallback/free_sql_disabled/…） |
| loop_rounds | 覆盖 | 本轮实际循环轮数 |
| tool_errors | 覆盖 | 工具失败反馈文案列表 |
| path_used / answer / sources | 覆盖 | 回答装配 |

**证据链**：query_db 模板 → 放宽 → 自由 SQL（开关）；retrieve_kb 检索 → 阈值粗滤 → LLM 重排。任一证据存在 → synthesize 合成输出；全空 → 固定拒答转人工。

## 7. 关键配置项

| 环境变量 | 默认 | 说明 |
|---|---|---|
| LLM_PROVIDER | qwen | qwen / deepseek；deepseek 时全角色 deepseek-chat |
| DASHSCOPE_API_KEY / DEEPSEEK_API_KEY | - | 凭证，不入库 |
| QWEN_PRIMARY_MODEL / QWEN_ROUTER_MODEL | qwen-plus / qwen-turbo | 主模型 / 路由模型 |
| MYSQL_READONLY_DSN | 空 | 只读库 DSN；未配置则结构化查询不可用（直接降级） |
| CENTER_BASE_URL / CENTER_INTERNAL_TOKEN | 空 | 知识库内容源；未配置则 KB 同步与检索不可用 |
| FREE_SQL_ENABLED | false | 自由 SQL 通道开关（默认关） |
| ROUTER_CONFIDENCE_THRESHOLD | 0.6 | 意图置信度兜底阈值 |
| KB_MIN_SIMILARITY | yaml retrieval.min_similarity=0.5 | 检索相似度阈值（回退 yaml） |
| KB_SYNC_INTERVAL_MINUTES | 5 | 同步周期 |
| AGENT_CONFIG_FILE | config/agent.yaml | 可调优参数 yaml 路径 |
| AGENT_MAX_ROUNDS | 3 | 循环最大轮数（env > yaml agent.max_rounds > 默认） |
| RETRIEVAL_K | 8 | KB 召回候选数 |
| RETRIEVAL_MIN_SIMILARITY | 0.5 | 检索粗滤阈值（yaml 键 retrieval.min_similarity） |
| RERANK_TOP_N | 3 | LLM 重排后保留条数 |
| SYNTHESIZE_TEMPERATURE / PLANNER_TEMPERATURE | 0.3 / 0.2 | 合成/规划角色温度 |
| DAILY_COST_CAP | 0（不限） | 日 token 预算（只计消息+答案估算 token） |
| SINGLE_TURN_TOKEN_CAP | 4000 | 单轮上下文上限 |
| HISTORY_TOKEN_BUDGET / RECENT_ROUNDS | 2000 / 10 | 摘要压缩预算与窗口 |
| SESSION_MAX_ROUNDS / SESSION_TTL_DAYS | 30 / 7 | 轮数上限提示 / 会话清理 |
| SEMANTIC_CACHE_ENABLED | false | 语义缓存开关（默认关） |
| SQL_PROMOTION_THRESHOLD_COUNT / _PASS_RATE | 10 / 0.9 | 模板晋升阈值 |
| TRACE_ENABLED | true | 链路采集开关（默认开；关闭即整体降级，见 5.24） |
| EVAL_GENERATOR_MODEL / EVAL_ANSWER_MODEL / EVAL_JUDGE_MODEL | qwen-plus / deepseek-chat / qwen-plus | L2 问题生成 / 答题 / 裁判模型（yaml 键 eval.*，env 优先） |
| EVAL_JUDGE_COUNT / EVAL_JUDGE_THRESHOLD | 2 / 7 | L2 裁判次数与通过阈值（全部裁判 ≥ 阈值才通过） |
| DATA_DIR | data | SQLite/Chroma/水位文件根目录（traces.db 亦在此） |
| EMBEDDING_MODEL_DIR | models/bge-small-zh-v1.5 | 本地嵌入模型目录 |

## 8. 已知边界与遗留项

1. **模型降级未接线**：ChatModelRouter 已实现但未接入任何节点，主模型失败直接走 chat 路由 error 事件（与 spec 1.4 的差距，文档已注明）。
2. **摘要压缩未接线**：MemoryManager.compact 已实现且有单测，但没有任何图节点调用；当前多轮上下文完全依赖 checkpointer 结构化状态（intent/params），路由与抽取只看最近一条消息。超长会话的内存上限依赖 SINGLE_TURN_TOKEN_CAP 近似兜底。
3. **中心侧接口未实现**：guoxia_center 的 `/api/internal/ai/knowledge` 与 `kb.doc.*` 配置键由中心仓库另行建设（契约见 kb/source.py docstring）；在此之前 KB 同步无数据源。
4. **模板晋升离线化**：`template_candidates` 只打标，升格为参数化模板是离线分析动作，不在线自动生效。
5. **语义缓存无 TTL**：条目不过期，房源/FAQ 变更依赖知识库或运营侧干预；命中统计（hits）已记录。
6. **自由 SQL 默认关闭**：FREE_SQL_ENABLED 默认 false，开启后面临的注入/越权风险由校验墙+只读账号+超时三重防线控制。
7. **评测 fixture 依赖共享测试库**：真实评测需 `--seed-dsn` 播种「评测楼栋·」前缀数据，`--keep-fixtures` 可保留调试。
8. **本机时钟偏移**：同步水位用服务端时间戳，但 30 轮提示/清理等本地时间敏感逻辑依赖服务器时钟准确。
9. **LLM 调用次数上升**：loop 架构下最坏路径 LLM 调用 4～7 次（旧图 3～4 次），成本由 DAILY_COST_CAP + 循环轮数上限 + 语义缓存共同控制；mock 模式不覆盖真实 rerank，重排效果以真实评测（5.26）为准。
10. **traces.db 只增不减**：链路按会话删除/超龄清理，但评测报告表不清理；`TRACE_ENABLED=false` 关闭采集即停增长。开启前确认 DATA_DIR 磁盘余量。
11. **内部查询 API 依赖中心侧令牌**：`CENTER_INTERNAL_TOKEN` 未配置时 `/api/internal/*` 放行（便于本地联调），生产必须配置；traceId 经中心代理/小二端展示的前提是中心侧契约已实现。
12. **L2 真机评测依赖外部凭证**：反向生成/裁判需 DASHSCOPE_API_KEY（qwen）、答题需 DEEPSEEK_API_KEY（deepseek），且 L1/L2 真机语料依赖生产知识库已同步；凭证缺失时用 `--mock` 验证管线。
