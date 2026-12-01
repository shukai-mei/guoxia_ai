# Spec Delta

## MODIFIED Requirements

### Requirement: 自由 SQL 通道
当无模板可覆盖时，系统 SHALL 允许大模型生成 SQL 查询；生成的 SQL MUST 通过校验墙（单语句、仅 SELECT、表列白名单、强制 LIMIT、JOIN 条件完整、无注入特征）方可执行；校验失败时 SHALL 携带错误信息要求模型自纠，自纠次数 SHALL 受 agent loop 轮数上限约束，不再限于一次。

#### Scenario: 自由 SQL 通过校验执行
- **WHEN** 模板未覆盖且生成的 SQL 通过全部校验规则
- **THEN** 系统执行该查询并将结果用于回答

#### Scenario: 校验失败自纠一次
- **WHEN** 生成的 SQL 未通过校验
- **THEN** 系统将校验错误反馈循环 LLM 重生成，重试次数不超过循环剩余轮数；仍失败则放弃本通道转入知识检索兜底

#### Scenario: 注入特征直接拒绝
- **WHEN** 生成的 SQL 含注入特征（如写出文件、延时函数、信息架构表访问）
- **THEN** 系统直接拒绝执行且不进入自纠流程
