# Proposal

## Why

当前 agent 是固定 DAG（护栏→意图→模板→自由 SQL→检索→确定性格式化输出），检索/查询结果被直接拼接成答案原文，存在两点硬伤：检索命中 FAQ 时只回显问题文本（答案在元数据里被丢弃），且答案措辞生硬、无法按用户问法组织语言。用户已明确要求：最终回答必须经 LLM 处理后输出、流程必须是支持多轮循环与工具调用的 agent loop、检索资料进入 LLM 前必须经过 rerank 排序精简——即把"检索式问答"升级为"生成式 agentic RAG"。

## What Changes

- **统一 LLM 合成输出**：模板查询、自由 SQL、知识检索三条路径的中间结果只作为 LLM 提示词，最终答案由对外输出 LLM 角色（synthesize 节点）生成；LLM 不可用时按降级要求返回失败文案，绝不回显检索原文。
- **Agent loop 编排**：新增 ReAct 式循环节点（planner LLM + 工具调用），工具为 `query_db`（模板→放宽→自由 SQL，错误信息回传自纠）与 `retrieve_kb`（检索+rerank）；轮数上限可配置，上线默认 3 轮，超限强制终结进入合成或拒答。
- **LLM 重排（rerank）**：检索召回候选在进入 LLM 前经当前提供方主模型一次调用（生产 LLM_PROVIDER=deepseek 即 DeepSeek）打分排序/剔除精简，不引入本地重排模型；重排调用失败或输出无法解析时回退原始相似度排序并告警（fail-safe）。
- **调优参数集中配置**：新增配置文件（YAML），集中 loop 轮数、重排保留数、检索召回数、合成温度等调优参数，优先级 env > 配置文件 > 默认值，配置非法回退默认并告警。
- **保留不变**：SSE 事件协议与事件序列、语义缓存（按最终答案命中）、日预算/单轮 token 护栏、chitchat/预算/超限/无依据的固定拒答文案、手机号脱敏、来源标注；对外接口与前端/center 无改动。
- **附带修复**：「重新推荐下」等无新条件的重推被误判为参数重置（丢户型条件），加确定性守卫：无新条件时不清空已有参数。
- **附带修复**：FAQ 检索命中时答案文本随块元数据进入合成提示词（修复"回显问题文本"缺陷）。
- **评测适配**：golden set 评测脚本支持脚本化多轮工具调用与 mock reranker，真机 DeepSeek 复跑目标 ≥90%。

## Capabilities

### New Capabilities

- `ai-agent-loop`: 多轮循环编排能力——工具定义与调用（数据库查询/知识库检索）、工具失败反馈自纠、轮数上限与超限终结、循环证据交接给输出角色。
- `ai-runtime-config`: 调优参数集中配置能力——关键行为参数集中在一个配置文件、具备默认值、非法配置 fail-safe 回退。

### Modified Capabilities

以下 capability 由 in-flight change `add-ai-chat-agent` 首次声明、尚未 sync 至主 specs；本 change 的 delta 以其 delta 中声明的路径为基准，归档顺序上需先归档/同步 `add-ai-chat-agent`。

- `ai-chat-api`: 新增「统一 LLM 合成输出」要求；「模型服务降级」补充场景——已有查询/检索结果但 LLM 不可用时不得回显原始资料。
- `ai-guardrails`: 修改「回答有据性」——合成输出同样受约束：提示词依据不足时输出无法回答文案，不得编造。
- `ai-query-execution`: 修改「自由 SQL 通道」——校验失败自纠从「不超过一次」改为受 loop 轮数上限约束（错误反馈进入循环）。
- `ai-knowledge-sync`: 新增「检索结果重排」要求——检索候选进入 LLM 前经 LLM 重排打分排序/剔除，参数可配置，重排不可用回退原始排序。
- `ai-conversation-memory`: 修改「结构化参数继承」——无新条件的「重新推荐」不清空既有参数。

## Impact

- **代码**：`src/guoxia_ai/agent/graph.py`（图重构：DAG 链改造为 loop+合成）、新增 `agent/loop.py`、`agent/synthesize.py`、`agent/tools.py`、`kb/rerank.py`、`config/agent.yaml` 加载器；`config.py` 增配置键。
- **依赖**：无新增 pip 依赖、无新增模型文件（rerank 复用既有 LLM 通道）。
- **接口**：SSE 协议、HTTP 路由、日志表结构均不变；`query_log` 的 path 取值不变。
- **成本**：单问最多约 3 次 planner + 1 次合成 + 1 次重排 LLM 调用（自由 SQL 生成另计），延迟与 token 成本上升；语义缓存命中时零增量。
- **评测**：`tests/test_golden_set.py`、评测脚本需适配多轮与 rerank。
- **部署**：配置文件随部署分发；无新增模型下载。
