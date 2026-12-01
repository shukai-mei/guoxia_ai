# Tasks

## 1. M0 调优参数配置（config/agent.yaml）

- [x] 1.1 新增 `config/agent.yaml` 与加载器（AGENT_CONFIG_FILE 指向、env > yaml > 默认、缺失/非法/越界回退默认并告警），验证：pytest 覆盖默认值、env 覆盖、损坏文件回退告警三组用例
- [x] 1.2 Settings 增加 agent.max_rounds（默认 3）、retrieval.k（默认 8）、rerank.top_n（默认 3）、synthesize/planner temperature 等字段并接入 load_settings，验证：pytest 既有 config 相关测试不回归
- [x] 1.3 文档同步：local-dev.md 与 deploy/README.md 增补配置文件说明与新环境变量表，验证：文档中的示例命令与键名可照抄运行

## 2. M1 检索重排（DeepSeek LLM rerank，无本地模型）

- [x] 2.1 配置去模型化：config/agent.yaml 移除 rerank.model_dir、Settings 移除 rerank_model_dir（重排复用当前提供方主模型，无模型下载），验证：pytest 配置测试更新后通过
- [x] 2.2 实现 `kb/rerank.py`：编号候选一次 LLM 调用 + JSON 分数数组解析（listwise 打分），调用失败/输出无法解析抛 RerankUnavailable，验证：pytest 用 fake LLM 断言分数解析、非法输出与调用异常、空候选短路
- [x] 2.3 检索管道接入重排：retrieve 召回 k=retrieval.k 候选 → min_similarity 粗滤 → LLM rerank 排序取 top_n；重排失败回退相似度排序并告警，验证：pytest 用 fake reranker 断言排序/剔除与 fail-safe 回退路径
- [x] 2.4 保留检索来源标注与 FAQ 答案元数据随 top_n 结果透出，验证：pytest 断言 rerank 后结果仍带 source 与 metadata.answer

## 3. M2 agent loop 与统一合成输出

- [x] 3.1 ChatState 扩展循环字段（loop_rounds、tool_errors；证据累积复用 query_result/retrieved_docs），验证：pytest 既有 state 测试不回归
- [x] 3.2 实现 `agent/tools.py`：query_db（template→空结果放宽→自由 SQL 通道，失败/无结果返回明确文案）、retrieve_kb（检索+rerank+top_n），依赖经 bundle 注入，验证：pytest 用 fake bundle 断言各返回形态（行集/校验失败文案/无结果文案）
- [x] 3.3 实现 `agent/loop.py`：planner LLM（bind_tools）+ 工具执行循环，轮数受 agent.max_rounds 约束、超限强制终结，验证：pytest 脚本化 mock LLM 断言多轮工具调用、超限终结、工具错误反馈后下一轮重试
- [x] 3.4 实现 `agent/synthesize.py`：独立输出 LLM 角色——提示词组装（问题+意图+参数+证据+来源）、禁编造指令、证据不足输出固定无法回答文案、输出后 mask_phone，验证：pytest 断言合成被调用、脱敏生效、无证据时不调合成模型直接拒答
- [x] 3.5 图重连：guard→route→extract→loop→synthesize/refuse；chitchat/预算/超限固定文案路径保留，验证：test_graph_flow 全量更新后通过（含 refuse 不经过 LLM 的断言）
- [x] 3.6 FAQ 命中修复闭环：合成提示词包含 FAQ 答案文本（metadata.answer）而非仅问题，验证：pytest 断言 FAQ 检索命中时提示词含答案文本

## 4. M3 「重新推荐」参数守卫

- [x] 4.1 extract_params 增加确定性守卫：抽取结果 reset=true 且无任何新条件时强制 reset=false（保留上轮参数），验证：pytest 覆盖「重新推荐下」保留户型/楼栋条件、「换个楼栋重新找」仍清空
- [x] 4.2 抽取 prompt 同步「仅明确新条件或重新寻找才 reset」表述，验证：真机评测中「重新推荐」类题目通过

## 5. M4 评测与回归

- [x] 5.1 评测脚本适配多轮与 rerank：mock LLM 按路由意图与工具反馈脚本化多轮工具序列、synthesizer 按证据确定性回显（不触达真实 LLM/rerank），found 断言改「非拒答+期望词命中」适配 LLM 合成答案，验证：mock 模式 100 题全量可复跑
- [x] 5.2 golden set mock 回归 + 语义缓存/预算回归，验证：pytest 全量绿且缓存二次命中答案一致
- [x] 5.3 真机 DeepSeek + --seed-dsn 播种复跑 100 题，验证：通过率 ≥90% 且无编造检测题失败
- [x] 5.4 docs/architecture.md 更新循环/合成/重排架构说明，验证：文档与代码拓扑一致
- [x] 5.5 全量 pytest + openspec validate 通过后提交 feature 分支，验证：git 提交包含本 change 全部代码与工件

## Workflow follow-up

- 归档顺序：先归档/同步 `add-ai-chat-agent`，再归档本 change（本 change 的 MODIFIED delta 以其声明的 capability 为基准）。
- 部署批次与生产验证后，连同 `add-ai-chat-agent`、center/app 的 `add-ai-chat-integration` 一起归档。
