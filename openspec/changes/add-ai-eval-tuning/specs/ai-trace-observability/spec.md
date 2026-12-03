# Spec Delta

## Purpose

对话链路的可观测能力：采集每次用户消息从输入到最终回答的完整执行链（节点、LLM 调用、工具调用与汇总指标），提供按 traceId 与 session 的查询，支持多轮会话关联与定期清理。

## ADDED Requirements

### Requirement: 链路采集

系统 SHALL 为每次用户消息的 agent 运行生成一条链路记录（trace），traceId SHALL 全局唯一且与 session_id 关联。链路记录 SHALL 包含：节点级执行段（guard_input/route/extract_params/loop 各回合/synthesize/refuse，含起止时间）、每次 LLM 调用明细（模型名、prompt、completion、真实 token 用量、耗时）、每次工具调用明细（retrieve_kb 的查询文本、召回文档及 score/rerank_score、SQL 查询语句与结果行数、错误信息）、汇总指标（loop_rounds、tool_errors、budget_relaxed、总 token、总耗时）。采集 SHALL 不改变问答行为与输出结果；采集或落库失败 SHALL 只记录告警，不得影响正常问答。

#### Scenario: 正常问答生成完整链路

- **WHEN** 用户发送一条消息且 agent 经 guard/route/extract/loop/synthesize 完成回答
- **THEN** 系统生成一条含全部节点段、LLM 调用与工具调用明细的 trace，token 用量与耗时非空且与真实调用一致

#### Scenario: 拒答链路同样采集

- **WHEN** 用户消息触发 guard 或 route 拒答
- **THEN** 系统仍生成 trace，包含已执行的节点段与拒答原因相关字段，不因提前终止而缺失

#### Scenario: 采集故障不影响问答

- **WHEN** 链路采集或落库过程发生异常
- **THEN** 问答按原逻辑正常返回，系统仅记录采集告警日志

### Requirement: 多轮会话关联

每条 trace SHALL 携带其所属 session_id；同一会话的多条 trace SHALL 可通过 session_id 关联并按轮次顺序排列。系统 SHALL 支持从单个 traceId 查询到其所在会话的全部轮次。

#### Scenario: 多轮会话链路关联

- **WHEN** 同一会话中用户连续提问多轮
- **THEN** 每轮各生成一条 trace，且按轮次顺序可查得该会话全部 trace

#### Scenario: 从单条链路查看整个会话

- **WHEN** 查询某条 trace 并请求其会话信息
- **THEN** 系统返回该 trace 所属 session 的全部轮次列表及当前 trace 所在位置

### Requirement: 内部链路查询接口

系统 SHALL 提供内部接口 `GET /api/internal/traces/{traceId}` 返回单轮完整链路（节点段、LLM 调用、工具调用与汇总指标），以及 `GET /api/internal/sessions/{sessionId}/traces` 返回该会话全部轮次的摘要列表（traceId、轮次序号、时间、loop 回合数、token、耗时）。接口 SHALL 校验 `X-Internal-Token`，与既有内部接口鉴权一致（token 未配置一律拒绝）；traceId 或 sessionId 不存在时 SHALL 返回 404。

#### Scenario: 查询单轮链路

- **WHEN** 带合法内部 token 请求存在的 traceId
- **THEN** 系统返回该轮完整链路明细

#### Scenario: 查询会话轮次列表

- **WHEN** 带合法内部 token 请求存在的 sessionId
- **THEN** 系统按时间顺序返回该会话全部轮次摘要

#### Scenario: 鉴权失败或不存在

- **WHEN** 请求缺失/错误 token，或 traceId/sessionId 不存在
- **THEN** 系统分别返回 401 或 404，不泄露任何内部细节

### Requirement: 链路存储与清理

链路数据 SHALL 持久化于独立存储（与业务库分离），不随进程重启丢失。系统 SHALL 定期清理所属会话已过期（超过 7 天无活动）或已被清理的 trace 数据，防止无限增长。

#### Scenario: 链路数据持久化

- **WHEN** 服务重启后查询重启前生成的 traceId
- **THEN** 链路数据仍可完整查询

#### Scenario: 过期链路清理

- **WHEN** 某 trace 所属会话超过 7 天无活动
- **THEN** 定时任务清理该会话的 trace 数据，后续查询返回 404
