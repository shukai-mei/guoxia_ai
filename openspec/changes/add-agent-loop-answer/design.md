# Design

## Context

动机见 proposal.md。当前实现（`src/guoxia_ai/agent/graph.py`）是一条固定 DAG：guard_input → route（词表硬分类>指代继承>模型路由）→ extract_params（结构化参数继承合并）→ template_query（空结果放宽一次）→ free_sql_query（校验墙、自纠一次）→ retrieve（Chroma，k=4，min_similarity 过滤）→ answer（确定性 `_format_rows`/`_format_docs` 拼接，无 LLM）→ refuse（固定文案）。LLM 目前只出现在：意图路由、参数抽取、自由 SQL 生成三处；answer 节点纯字符串拼接，是本次改造的核心。

关键约束：
- 「简单优先」：rerank 复用当前提供方主模型（生产 LLM_PROVIDER=deepseek 即 DeepSeek）一次 LLM 调用完成，不下载本地重排模型、不引入云重排服务或新向量服务（用户拍板）。
- 依赖已锁：onnxruntime 1.17.1 + numpy<2（macOS x86_64 wheel 限制）、tokenizers 已有，rerank 走既有 LLM 通道，无新 pip 依赖与模型文件。
- SSE 协议、语义缓存（按最终答案）、日预算/单轮 token 护栏、query_log 结构、前端与 center 均不动。
- 测试模式：业务对象经 `configurable.bundle` 注入 fake（GraphBundle），新节点必须延续此模式。

## Goals / Non-Goals

**Goals:**
- 所有正常回答经独立合成 LLM 角色产出（用户原话：对外输出的 llm 角色）。
- planner/工具循环可多轮、可自纠、轮数受配置约束。
- rerank 经 LLM 一次调用完成、fail-safe、参数可调。
- 调优参数集中于一个配置文件（env > yaml > 默认）。

**Non-Goals:**
- 不改 SSE/前端/center；不做向量服务化；不做 rerank 热更新（重启生效）；不接 ChatModelRouter 降级（遗留问题单独立项）；不做流式 token 的逐字合成优化（合成仍整段生成后按 token 切流）。

## Decisions

### D1：图拓扑 = 前段确定性链 + 循环段 + 合成段

```
guard_input → route → extract_params → [agent_loop] → synthesize → END
                      chitchat/预算/超限 ────────────────────→ refuse → END
```

- 前段保留词表硬分类、指代继承、参数继承（确定性、低成本、已被 100 题评测验证），不纳入循环。
- 循环段（`agent_loop`）：planner LLM + 工具执行，循环条件边判断「工具调用继续 / 结束循环 / 轮数耗尽」。
- 合成段（`synthesize`）：独立输出 LLM 角色，永远不跳过（除 refuse 路径）。
- 替代方案：把整条旧 DAG 塞进一个工具（改动小但循环粒度粗、自纠能力差）；或用 LangGraph 原生 `create_react_agent`（黑盒、难注入 fake bundle、难满足「固定文案拒答」与结构化参数前置）。均不采用。
- refuse 路径保留固定文案不经过 LLM：chitchat/预算/超限是护栏行为不是检索路径，与用户确认过保留。

### D2：planner 与 synthesizer 两个 LLM 角色分工

- planner（循环内）：system prompt 说明可用工具、轮数预算、禁止直接回答用户；每轮 LLM 响应要么工具调用要么输出终结信号。绑定 `bind_tools`，ToolNode 执行。
- synthesizer（输出角色）：输入=用户问题+意图+结构化参数+循环证据（行/片段，含 FAQ 答案）+来源；输出=最终答案文本。指令要求：中文、口语化、简洁；严格基于证据、不得编造；证据不足输出固定无法回答文案+客服引导（防止合成模型自由发挥）。
- 轮数定义：每轮 = 一次 planner LLM 调用（该轮可并行多个工具调用，仍计 1 轮）。上限默认 3（用户拍板），配置 `agent.max_rounds`。
- 超限终结：轮数耗尽仍有证据 → 直接 synthesize；无证据 → refuse（不调合成模型，省一次调用）。
- 替代方案：planner 直接输出最终答案、不设独立合成节点——违反用户「对外输出 llm 角色」要求且难统一脱敏/来源/防编造约束。不采用。

### D3：工具 = query_db + retrieve_kb，复用既有通道实现

- `query_db(query, ...)`：内部按参数与意图走 template_query → 空结果放宽 → free_sql 的既有逻辑；工具返回序列化行（上限 DISPLAY_ROW_LIMIT 之外另设上下文上限，如 10 行）或明确失败文案（校验错误/执行异常/无结果），供 planner 下一轮决策。自由 SQL 生成仍经校验墙；失败信息即自纠反馈（对应 ai-query-execution 修改后的要求）。
- `retrieve_kb(query)`：Chroma 召回 k（配置 `retrieval.k`，默认 8，比现在的 4 大以给 rerank 空间）→ min_similarity 粗滤 → rerank → 保留 top_n（配置 `rerank.top_n`，默认 3）→ 返回文本+元数据（FAQ 含 answer，修复"回显问题文本"缺陷）。
- 工具经 `configurable.bundle` 注入依赖（executor/free_sql/store/reranker），测试可全 fake。

### D4：rerank = 当前提供方主模型一次 LLM 调用（listwise 打分）

- 实现：`kb/rerank.py` 的 `LLMReranker`（构造注入 `build_llm(settings, role="rerank")`，即当前提供方主模型；生产 deepseek 提供方即 DeepSeek）。候选以编号列表放入 prompt，要求模型只输出与编号一致的 JSON 分数数组（0-10，可用小数）；解析出分数后由 store 按分数降序排序、取 top_n。
- 调用时机：仅当粗滤后候选 >1 条时调用（1 条或 0 条直接跳过，省一次调用）；每次检索至多一次重排调用。
- fail-safe：调用异常或输出无法解析（含长度不符）→ 抛 RerankUnavailable，store 捕获后回退按 Chroma 相似度排序并告警，问答不中断（对应 ai-knowledge-sync 新增要求）。
- 候选方案：① 本地 ONNX bge-reranker-base（原方案，需 ~1GB 模型下载与部署体积，用户改主意取消）；② 逐对打分 N 次 LLM 调用（成本 N 倍，且无全局比较）。选 listwise 单次调用。

### D5：调优配置 = config/agent.yaml + 优先级 env > yaml > 默认

- 新增 `config/agent.yaml`（仓库根），键：
  - `agent.max_rounds: 3`（上线值）
  - `retrieval.k: 8`、`retrieval.min_similarity` 沿用 KB_MIN_SIMILARITY 默认
  - `rerank.top_n: 3`
  - `synthesize.temperature: 0.3`、`planner.temperature: 0.2`
- 加载器：启动读 AGENT_CONFIG_FILE（默认仓库 config/agent.yaml）；yaml 缺失/非法/越界 → 回退默认+告警（fail-safe）；env 变量优先级最高（对齐中心端 t_app_config 的 DB>env 哲学，此处为 env>yaml）。
- 现有 Settings dataclass 增加对应字段，`load_settings` 先读 yaml 再被 env 覆盖。

### D6：语义缓存与护栏位置不变

- 语义缓存仍按「最终回答」键命中（loop 产出确定性由缓存吸收）；命中即整段跳过，成本无增量。
- 日预算与单轮 token 护栏在 guard_input 不变；循环内每次 LLM 调用仍过 tracker.check（预算按调用累计，循环放大成本被既有护栏兜住）。

### D7：评测适配（脚本化多轮 + mock rerank）

- mock LLM 按 golden set 题号脚本化：每轮返回预设工具调用序列或终结信号，synthesizer 返回预设答案 → 离线验证循环逻辑（轮数、自纠、超限）不依赖真模型。
- rerank 在测试中用 fake reranker（按预设重排/剔除），另留集成开关用真 LLM 跑少量样例。
- 真机 DeepSeek 复跑 100 题目标 ≥90%（沿用 7.3 模式：--seed-dsn 播种「评测楼栋·/评测房源·」fixture）。

## Risks / Trade-offs

- [延迟与成本上升：最坏 3 轮 planner + 1 次合成 + 自由 SQL 生成 ≈ 5 次 LLM 调用] → 轮数上限可调（上线 3）；语义缓存吸收高频问题；单问超时沿用 SSE 整体超时；planner 用低温+短输出约束。
- [planner 循环不收敛（反复空转调工具）] → 轮数上限强制终结；工具返回必须明确"无结果"文案而非静默空串；日志记每轮工具与证据量，便于调参。
- [合成模型编造证据外信息] → 指令+低温+「依据不足输出固定文案」；输出后仍过 mask_phone；评测集含编造检测题。
- [rerank 增加一次 LLM 调用成本与延迟，且模型输出格式可能不稳定] → 候选 ≤1 条跳过重排；解析失败回退相似度排序并告警；top_n 可调小以控制提示词体积。
- [free_sql 在 loop 内重试放大校验墙压力] → 注入特征仍一次拒绝；自纠次数受剩余轮数约束（spec 已改）。
- [旧行为回归：answer 确定性格式曾保证评测 100/100] → 合成改造后重跑全量 golden set 与缓存回归（M4），以 ≥90% 为门槛。

## Migration Plan

1. 代码与模型脚本全部落在 guoxia-ai feature 分支；本地 pytest 全绿 + 真机评测 ≥90% 后再谈部署。
2. 部署批次：config/agent.yaml 随仓库分发，DAILY 先验 3 轮默认值（无新增模型下载）。
3. 回滚：agent.max_rounds=1 + synthesize 温度 0 可接近旧确定性行为；彻底回滚即 revert 提交（接口未变，前端/center 不受影响）。

## Open Questions

无。影响 spec/方案/任务拆解的决策（rerank 选型、轮数默认值、配置形态）均已由用户确认或本设计确定。
