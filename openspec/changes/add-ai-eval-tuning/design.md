# Design

## Context

现有链路以 `bundle.graph.ainvoke(...)` 运行（routes/chat.py），无 callback 注入、无 token 采集；状态由 LangGraph SQLite checkpointer 持久化（checkpoints.db），业务元数据在 app.db（sqlite3 同步驱动）；已有内部接口鉴权先例（routes/kb.py 校验 `X-Internal-Token` vs `settings.center_internal_token`）；已有 APScheduler 清理任务 `_cleanup_job` 处理会话 7 天 TTL；评测现状为 evals/ 下的 golden_set.yaml 100 条规则断言 + mock/真机双模式。动机见 proposal.md。

## Goals / Non-Goals

**Goals:**
- 采集不侵入节点实现：以可插拔 callback 完成，chat.py 主调用方式不变
- trace 与评测报告都可被 center 代理、被小二端消费：内部 API 契约稳定
- L1/L3 可在 mock 模式全量复现，L2 真机抽样可复现

**Non-Goals:**
- 不做线上实时监控大盘（仅按需查询）；不做评测任务调度平台（线下 CLI 触发）
- 不改动现有问答行为与已有 spec 的行为契约
- 不做裁判模型本身的自动校准（人工抽查）

## Decisions

### D1 采集机制：显式 TraceCollector，经 configurable 注入（替代回调方案）

原方案为 LangGraph `BaseCallbackHandler`，实施时发现三个阻断问题：planner/synthesizer/router/rerank 均为手工 `.invoke()` 且不传 config（回调事件到不了嵌套调用）；`query_db/retrieve_kb` 是手工执行的伪工具（`on_tool_start/end` 永不触发，而工具明细恰是 trace 最有价值的部分）；mock 模式假组件不发 LC 事件（评测模式采集失效）。

调整为显式 `TraceCollector`：经 graph configurable（`configurable.trace`，与 bundle 同注入方式）传入，各节点以 `collector.node(name)` 上下文包裹、LLM 调用处显式 `collector.llm(...)`、工具执行处 `collector.tool(...)`；ainvoke 返回后由 chat 路由落库。采集内容、可整体关闭、不改变问答行为的意图不变。

- 备选：astream 事件流——需改 chat.py 主链路，回归风险大。
- 备选：手动埋点至每个组件内部——mock 组件需同步感知，耦合更深。

### D2 token 采集：usage_metadata 为准，缺失降级为空

LLM 调用处（planner/synthesizer/router/rerank）记录 `usage_metadata` 真实 token；供应商不返回时记录为空并在报告中标注，绝不因 token 缺失阻断链路。各 LLM 调用处签名加可选 `trace` 参数（默认 None，无采集器时零开销）。

### D3 存储：独立 traces.db，单表 JSON payload

独立 `traces.db`（与 app.db 同 sqlite3 同步驱动），单表 `traces(trace_id PK, session_id, turn_index, created_at, payload TEXT)`，payload 为整轮链路 JSON；`session_id`、`created_at` 建索引。每轮仅一行，写完即查、无更新。写库经 `asyncio.to_thread` 在 ainvoke 返回后执行，失败仅告警。

- 为什么独立库：trace 数据量大且生命周期与业务元数据不同，独立库可单独清理/归档，不拖慢 app.db。
- 备选：复用 app.db 加表——清理与备份耦合；备选：LangGraph 自带 checkpointer 反查——工具调用消息不落 state，无法还原完整链路。

### D4 清理：并入现有 _cleanup_job

`_cleanup_job` 清理过期会话后同步删除其 traces；另加兜底按 `created_at` 超龄清理孤儿 trace（会话已被删但 trace 残留）。

### D5 内部 API：复用 kb.py 的 token 校验模式

新增 `routes/internal.py`：`GET /api/internal/traces/{traceId}`、`GET /api/internal/sessions/{sessionId}/traces`、`GET /api/internal/evals`、`GET /api/internal/evals/{reportId}`，全部走 `X-Internal-Token` 校验（未配置 fail-closed，与 kb/sync 一致）。

### D6 评测引擎：统一 runner + 三层 evaluator

evals/ 重构为：`runner.py`（参数：`--level`、`--mock`、`--sample N --seed`、`--min-pass-rate`）+ 三个 evaluator。

- L1 `retrieval.py`：检索评测集 `evals/retrieval_set.yaml`（人工精选：query、期望来源标识、类别）。指标 recall@k（期望来源进 top_k）、MRR、FAQ 命中率。mock 模式 rerank 走相似度顺序降级（复用现有 mock_bundle 思路），可全量；真机抽样。
- L2 `semantic.py`：金标回复集 `evals/golden_answers.yaml`（人工精选）。流程：生成器（qwen）反推问题 → 答题双模式（裸单次调用注入语料 / 完整 agent 链路，主模型 deepseek）→ 裁判（qwen，10 分制，多裁判并行，全部 ≥ 阈值才过，输出分数+原因）。
  - 生成器与答题模型分离（qwen 生成问题、deepseek 答题），避免同一模型自洽偏差；
  - 裁判默认 2 个视角（信息一致性、完整性），`eval.judge_count`/`eval.judge_threshold` 可配，阈值默认 7；
  - 生成或裁判失败：案例标记执行失败，不计入通过率分母，不中断评测。
- L3 `rules.py`：现有 golden_set.yaml + 确定性 check 原样纳入统一入口，作为回归门禁。

### D7 报告与钻取：JSON 落盘 + reports 表 + traceId 回写

报告 JSON 落 `evals/reports/report-<ts>.json`（兼容现有 report.json 结构并扩展分层指标与 traceId）；同时写 `reports` 表（traces.db 内）供查询 API。真机模式运行时开启采集，每条 L2/L3 案例将本次运行 traceId 写回报告。

### D8 配置：采集与评测参数集中到 config

config/agent.yaml + config.py 新增：`trace_enabled`（默认 true，可整体关闭）、`eval.generator_model`、`eval.answer_model`、`eval.judge_model`、`eval.judge_count`（默认 2）、`eval.judge_threshold`（默认 7）。采集默认开启：开销低（内存缓冲+响应后落库），收益是线上问题即时可查。

## Risks / Trade-offs

- [供应商不返回 usage_metadata] → 记录空 token 并标注，报告不因缺失失败
- [回调增加请求延迟] → 仅内存缓冲，落库在响应之后经 to_thread 执行，预期增加 <10ms
- [traces.db 无限膨胀] → 会话 TTL 联动清理 + 超龄兜底；独立库可整体归档
- [裁判分波动/偏见] → 多裁判全达标收紧门禁 + 打分原因可审计 + 人工抽查校准
- [生成问题分布偏乐观（比真实问法规整）] → L3 真实金标集规则回归保留作底座，L2 分数只作调优参考
- [真机评测读真实只读库，可能撞上数据变化] → 沿用现有真机 fixtures 种子策略（评测楼栋·/房源· 前缀）

## Migration Plan

- 部署顺序：guoxia-ai（新库自动建表，无既有数据迁移）→ guoxia_center（代理接口）→ guoxia_app（菜单页）；未完成链路时代理返回 502 友好错误。
- 回滚：guoxia-ai 设 `trace_enabled=false` 即完全关闭采集；center/app 下掉菜单与接口即可，无数据迁移回滚负担。

## Open Questions

- 裁判多视角的具体提示词维度（信息一致性/完整性/表述质量），实施时定稿并人工校准
- 金标回复集与检索评测集首批规模与类别覆盖清单，实施时与用户确认后落 yaml
- 每条金标回复生成 1 个还是多个问题（影响 L2 用例规模与成本），默认 1 个，实施时可调
