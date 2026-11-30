# Tasks

> 任务按依赖排序；1~8 组均为 guoxia-ai 仓库内工作。guoxia_center / guoxia_app / nginx 的配套改动在各仓库另建 change，见文末 Workflow follow-up。

## 1. 项目骨架（M0）

- [x] 1.1 用 uv 初始化项目（pyproject.toml、src/guoxia_ai 布局、config.py 环境变量读取：APP_ENV/DASHSCOPE_API_KEY/只读 DSN/内容源地址与 token），验证：`uv sync` 与空 pytest 通过
- [x] 1.2 实现 FastAPI 入口与 /health 接口，验证：uvicorn 启动后 curl /health 返回 200
- [x] 1.3 搭建 LangGraph 空图（state + 节点骨架）与 SSE 事件协议（meta/status/token/done/error），mock LLM 回固定文本，验证：curl POST /api/ai/chat 收到完整事件序列
- [x] 1.4 实现 LLM 工厂（qwen-turbo/plus 经 OpenAI 兼容端点、DeepSeek 降级通道）及降级切换逻辑，验证：单测覆盖主模型失败自动切备选、双失败返回明确错误

## 2. 词表与模板查询（M1）

- [x] 2.1 编写 glossary.yaml 初版（entities/synonyms/query_rules/few_shots，基于 t_property/t_building/t_housekeeper 真实列）与加载/热更新，验证：单测同义词归一（两室一厅→户型前缀、自助看房→self_open_supported=1）
- [x] 2.2 实现意图路由节点（枚举分类 + 低置信度落检索兜底），验证：单测以 mock LLM 覆盖各类意图与低置信度路径
- [x] 2.3 实现参数抽取节点与 last_params 结构化合并（继承/覆盖/重置语义），验证：单测覆盖"那 2000 以内的呢""换成三室""换个楼栋"三类合并
- [x] 2.4 实现参数化查询模板（按楼栋户型/预算区间/自助楼栋等）与空结果放宽一次，验证：集成测试连 DAILY 只读库跑真实查询断言结果
- [x] 2.5 实现查询执行器（只读连接池、语句超时 kill），验证：单测构造慢查询确认超时终止且不阻塞其他请求

## 3. 知识库同步与检索（M1）

- [x] 3.1 实现同步器（行级水位/服务端时间戳、幂等 upsert、删除传播、连续失败告警），验证：单测水位推进、中断重跑幂等、删除传播
- [x] 3.2 实现三类语料切块与嵌入（FAQ 只嵌问题、文档按标题切块带前缀、内容哈希缓存），验证：单测切块边界（600 字硬切+重叠）与缓存命中不重复调嵌入
- [x] 3.3 实现 Chroma 持久化存储与检索（type 过滤、阈值兜底、来源标注），验证：单测低于阈值不硬答、文档回答带标题章节来源
- [x] 3.4 实现同步触发（启动不阻塞 + 周期 5 分钟 + webhook 通知接口），验证：集成测试 mock 内容源不可达时服务正常启动且后台重试

## 4. 自由 SQL 通道（M2）

- [x] 4.1 实现自由 SQL 生成（全量 schema+词表规则注入、动态 few-shot、结构化输出），验证：集成测试生成可被 sqlglot 解析的 SQL
- [x] 4.2 实现校验墙（单语句/仅 SELECT/表列白名单/JOIN≤3 带 ON/注入特征拦截/强制 LIMIT≤20），验证：单测逐规则断言 + 注入用例（OUTFILE/SLEEP/信息架构表）全部拦截
- [x] 4.3 实现自纠重试一次与降级链（校验失败→重试→再失败→检索兜底→拒答转人工），验证：集成测试断言重试次数上限与最终降级路径
- [x] 4.4 实现查询日志落库（问题/意图/SQL/校验结果/执行结果/路径）与模板晋升标记，验证：单测日志字段完整、阈值触发晋升标记

## 5. 护栏与多轮记忆（M2）

- [x] 5.1 实现 guardrail 节点（越界拒答转人工、手机号出入双向脱敏、单轮 token 与日预算、FREE_SQL_ENABLED 开关），验证：单测越界文案固定、输出二次脱敏、预算耗尽与开关生效
- [x] 5.2 实现会话状态持久化（SQLite checkpointer）与超窗摘要压缩（只留事实），验证：单测重启恢复会话、超窗后历史被摘要替换且不超预算
- [x] 5.3 实现语义缓存与指代规避（含指代或依赖上轮的问题跳过缓存），验证：单测独立问题命中缓存、含"那/呢"问题跳过
- [x] 5.4 实现会话生命周期接口（history 读取、删除、7 天清理、30 轮上限提示），验证：集成测试三个接口行为与清理任务

## 6. 联调与稳定性（M3）

- [ ] 6.1 编写本地联调说明（启动顺序：guoxia_center DAILY → guoxia-ai → guoxia_app Vite proxy 指向本地服务），验证：按文档从零启动三步可复现
- [ ] 6.2 流式接口压力与长连接测试（并发 SSE、客户端中断、慢模型模拟），验证：集成测试并发 20 无泄漏、中断后资源正确释放
- [ ] 6.3 记录开放问题落地：确认生产 ECS Python 运行时方案与内部 token 机制选型，验证：结论写入 deploy/README 备忘

## 7. 评测与调优（M4）

- [ ] 7.1 构造 golden set 100 条（房源筛选 40/楼栋 15/FAQ 30/预约 10/越界 5，含多轮用例），验证：评测集文件齐全且覆盖五类意图
- [ ] 7.2 编写评测回归脚本（mock LLM 或真实模型可切换、输出失败 diff），验证：脚本可重复执行并生成报告
- [ ] 7.3 按评测结果调优阈值/词表/提示词，验证：评测集通过率 ≥ 90%
- [ ] 7.4 开启语义缓存与日配额并回归，验证：缓存命中路径在评测中不引起答案错误

## Workflow follow-up

- 在 guoxia_center 仓库建 change：新增 kb.doc.* 政策文档类型（管理端读写接口 + config_value 扩 TEXT 升级脚本）、内部接口（GET /api/internal/ai/knowledge、POST /api/internal/ai/sync 通知）与静态 token 鉴权、RDS 只读账号脚本。
- 在 guoxia_app 仓库建 change：咨询页聊天 UI（SSE 消费、状态事件渲染、来源展示）、管理端知识库页面（政策文档编辑器）、小程序 web-view SSE 兼容走查。
- nginx 配置：/api/ai/ 反代 + proxy_buffering off（生产部署批次执行）。
- 生产部署（远程服务器获批后）：systemd 单元、deploy-ai.sh（线上/线下拆分，参照 guoxia_center 部署脚本模式）、灰度开关与回滚预案。
- 本 change 归档：项目评审通过后执行归档，将 delta 同步为主 spec。
