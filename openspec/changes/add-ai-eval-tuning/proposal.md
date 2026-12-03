# Proposal

## Why

调优 agent 目前全靠报告数字猜：现有评测（golden_set 100 条规则断言）只给端到端通过率，失败案例无法定位是检索、单次调用还是合成环节出错；线上链路零可观测性——无 traceId、无真实 token 统计、无工具调用记录。本 change 落地链路采集与三层评测引擎，使调优闭环可运行：跑评测 → 钻取失败 trace → 定位环节 → 调参重跑。

## What Changes

- 链路采集：注入 LangGraph callback，采集节点 span（guard_input/route/extract_params/loop 回合/synthesize/refuse）、LLM 调用明细（prompt/completion/真实 token/耗时）、工具调用明细（retrieve_kb 的 query/召回文档/score/rerank_score、SQL 与结果行数）、汇总指标（loop_rounds/tool_errors/budget_relaxed/总 token/总耗时）；每次用户消息生成一条 trace（traceId），同一会话多轮以 session_id 关联。
- 链路存储与查询：独立 `traces.db`（SQLite，DATA_DIR 下），按会话 7 天 TTL 清理；内部查询 API `GET /api/internal/traces/{traceId}`（单轮全链路）、`GET /api/internal/sessions/{sessionId}/traces`（多轮关联），复用 internal-token 鉴权模式。
- L1 检索评测：对 `KnowledgeStore.retrieve()` 独立打分——recall@k、MRR、FAQ 命中率（期望来源是否进入 top_n）；检索评测集人工精选（query + 期望来源标识）。
- L2 语义评测（反向生成法）：人工精选金标回复集 → 生成器 LLM（qwen）由金标回复反推问题 → 双模式答题（裸单次调用注入语料 / 完整 agent 链路，主模型 deepseek）→ qwen 裁判 10 分制、多裁判并行全部达标才算过，输出打分与打分原因。
- L3 规则回归：现有 golden_set.yaml 100 条确定性断言（found/refuse/refuse_or_answer）纳入统一评测入口，作为回归门禁保留。
- 评测执行与报告：线下 CLI，mock 模式全量 + 真机抽样（沿用既定策略）；真机跑 L2/L3 时每条案例落 traceId 进报告，供小二端从失败案例钻取链路；报告 JSON 落盘并提供查询接口。

## Capabilities

### New Capabilities

- `ai-trace-observability`: 对话链路的采集（callback 事件、token/耗时/工具明细）与按 traceId/session 的查询，含独立存储与 TTL 清理。
- `ai-eval-engine`: 三层离线评测（L1 检索/L2 语义裁判/L3 规则断言）、人工精选评测集加载、报告持久化与查询、案例与 traceId 的关联。

### Modified Capabilities

（无）

## Impact

- 代码：新增 trace 采集模块（callback + traces.db + 内部 API）、评测引擎扩展（evals 目录重构为统一入口 + 三层评测器）、配置项（采集开关、生成器/裁判模型与裁判数量配置）。
- 依赖：无新第三方依赖，使用现有 LangChain/LangGraph 的 usage_metadata 与 callback 机制；qwen/deepseek 凭证复用现有配置。
- 配套：guoxia_center 同名 change（小二端查询代理接口）；guoxia_app 同名 change（小二端 AI 评测控制台页面）。
- 运维：真机评测消耗 deepseek/qwen token，沿用抽样策略控制成本；traces.db 落 DATA_DIR，随会话 TTL 清理；生产开启采集前确认 traces.db 磁盘余量。
