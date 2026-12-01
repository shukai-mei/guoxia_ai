# ai-chat-api Specification

## Purpose
为租客端提供 7×24 小时的 AI 在线答疑：以 SSE 流式接口承载问答，管理会话生命周期，并在模型服务异常时提供可预期的降级行为。

## Requirements

### Requirement: 流式问答接口
系统 SHALL 提供租客端问答接口 POST /api/ai/chat，接收消息并返回 SSE 事件流；事件流 SHALL 依次包含 meta（会话与模型信息）、status（进度提示）、token（答案片段）、done（来源标注）事件，失败时 SHALL 返回 error 事件并给出可展示的错误文案。

#### Scenario: 正常问答流式返回
- **WHEN** 租客发送房源咨询消息且处理成功
- **THEN** 系统依次推送 meta、status、多个 token、done 事件，done 携带本次回答引用的来源列表

#### Scenario: 处理失败返回错误事件
- **WHEN** 问答处理过程发生不可恢复错误
- **THEN** 系统推送 error 事件，文案对用户友好且不含内部错误细节

### Requirement: 会话生命周期管理
系统 SHALL 支持会话的创建、历史读取与清除：请求未携带 session_id 时服务端 SHALL 生成新会话标识并在 meta 事件中返回；系统 SHALL 提供会话历史读取与清除接口。

#### Scenario: 无会话标识自动创建
- **WHEN** 租客首次提问未携带 session_id
- **THEN** 系统生成会话标识并通过 meta 事件返回，后续对话与该会话关联

#### Scenario: 清除会话
- **WHEN** 租客请求清除指定会话
- **THEN** 该会话的多轮记忆与历史被移除，再次提问视为新会话

### Requirement: 模型服务降级
当主模型服务不可用或超时时，系统 SHALL 自动切换至备选模型继续提供服务；备选模型亦不可用时 SHALL 返回明确的失败文案，不得编造答案。

#### Scenario: 主模型故障自动切换
- **WHEN** 主模型连续调用失败
- **THEN** 后续本轮请求使用备选模型完成，回答正常返回

#### Scenario: 全部模型不可用
- **WHEN** 主备模型均不可用
- **THEN** 系统返回"服务暂不可用，请稍后再试"类文案，不输出任何臆造内容

### Requirement: 会话过期清理
系统 SHALL 定期清理超过 7 天无活动的会话及其存储数据，防止数据无限增长。

#### Scenario: 过期会话被清理
- **WHEN** 某会话超过 7 天无任何交互
- **THEN** 定时任务将其历史与记忆数据删除，该会话标识失效
