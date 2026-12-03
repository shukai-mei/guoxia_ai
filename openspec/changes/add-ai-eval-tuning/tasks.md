# Tasks

## 1. Trace 采集基础设施

- [x] 1.1 新增 traces.db 建表逻辑（`traces` 表：trace_id/session_id/turn_index/created_at/payload，session_id 与 created_at 索引）与 `TraceStore`（写入/按 traceId 查询/按 session 查询/TTL 清理），单测覆盖写入、查询与清理
- [x] 1.2 实现显式 `TraceCollector`（`collector.node(name)` 上下文管理器包节点、`collector.llm(...)` 采集模型名/prompt/completion/usage_metadata 真实 token/耗时、`collector.tool(...)` 采集工具入参与输出，含检索召回文档 score/rerank_score 与 SQL 行数；按 loop 回合分组组装事件树），单测以 mock LLM/工具调用验证事件组装完整
- [x] 1.3 集成采集到 chat 链路：经 graph configurable（`configurable.trace`）注入 collector、各节点与 LLM/工具调用处显式采集（签名加可选 `trace` 参数，默认 None 零开销）、ainvoke 返回后经 asyncio.to_thread 落库、`trace_enabled=false` 时整体不采集；验证现有 chat 相关测试不回归且 mock 会话跑一轮后 traces.db 出现完整 trace
- [x] 1.4 扩展 `_cleanup_job`：会话清理后联动删除其 traces，另加 created_at 超龄兜底清理孤儿 trace；单测覆盖两种清理路径

## 2. 内部查询 API

- [x] 2.1 新增 routes/internal.py：`GET /api/internal/traces/{traceId}`、`GET /api/internal/sessions/{sessionId}/traces`、`GET /api/internal/evals`、`GET /api/internal/evals/{reportId}`，复用 kb.py 的 `X-Internal-Token` 校验（未配置 fail-closed）；单测覆盖 401/404/正常返回

## 3. L1 检索评测

- [x] 3.1 新增 `evals/retrieval_set.yaml` 评测集骨架与 loader（query、期望来源标识、类别；首批人工精选内容与用户确认后落库），结构校验单测
- [x] 3.2 实现 retrieval evaluator：调用 `KnowledgeStore.retrieve()` 计算 recall@k、MRR、FAQ 命中率，mock 模式 rerank 按相似度顺序降级；单测保证 mock 全量结果确定性
- [x] 3.3 runner 接入 `--level l1`，报告输出 L1 分层指标；验证 mock 全量跑通

## 4. L2 语义评测

- [x] 4.1 新增 `evals/golden_answers.yaml` 金标回复集骨架与 loader（人工精选内容与用户确认后落库），结构校验单测
- [x] 4.2 实现问题生成器（qwen 由金标回复反推问题，与答题模型分离），单测覆盖生成失败标记；真机抽样 smoke 验证问题可用（真机 smoke 并入 8.2 执行）
- [x] 4.3 实现双模式答题：裸单次调用（注入金标语料后单次调用）与完整 agent 链路；mock 模式可跑通，真机主模型为 deepseek
- [x] 4.4 实现裁判：qwen 多视角裁判（默认 2 个视角，judge_count 可配）、10 分制、全部裁判 ≥ 阈值（默认 7）才判定通过、输出各裁判分数与原因；判定逻辑单测 + 真机抽样校准（真机校准并入 8.2 执行）
- [x] 4.5 runner 接入 `--level l2` 与 `--sample N --seed` 抽样参数，报告输出 L2 分层指标与案例明细

## 5. L3 规则回归统一入口

- [x] 5.1 现有 golden_set.yaml 与确定性 check 纳入统一 runner（`--level l3` / `--level all`），min-pass-rate 门禁与非零退出码保持；验证 mock 全量 100/100 与既有报告结构兼容

## 6. 报告与钻取

- [x] 6.1 报告结构扩展（分层指标、案例分数/原因/traceId 字段）、JSON 落盘与 `reports` 表写入（traces.db 内）；单测覆盖报告落盘与查询
- [x] 6.2 真机模式运行 L2/L3 时开启采集并将案例 traceId 回写报告；真机抽样跑通后验证报告经内部 API 可查且失败案例带 traceId（真机抽样验证并入 8.2 执行）

## 7. 配置与文档

- [x] 7.1 config/agent.yaml 与 config.py 新增 `trace_enabled`（默认 true）与 `eval.generator_model`/`eval.answer_model`/`eval.judge_model`/`eval.judge_count`/`eval.judge_threshold` 配置键，单测覆盖默认值
- [x] 7.2 更新 docs/architecture.md：链路采集、内部查询 API、三层评测与调优闭环章节

## 8. 集成验证

- [x] 8.1 mock 模式全量三层评测跑通：L1 确定性可复现、L3 保持 100/100、报告分层指标齐全
- [ ] 8.2 真机抽样（默认 10 条）三层评测跑通：报告可经内部 API 查询、失败案例带 traceId 且能查得完整链路

## Workflow follow-up

- 部署顺序：guoxia-ai（traces.db 自动建表，无既有数据迁移）→ guoxia_center（代理接口）→ guoxia_app（菜单页）；链路未完成时代理返回 502 友好错误
- 回滚：guoxia-ai 设 `trace_enabled=false` 即整体关闭采集；center/app 下掉菜单与接口，无数据迁移回滚负担
- 生产开启前确认 DATA_DIR 磁盘余量；真机评测沿用抽样策略控制 token 成本
