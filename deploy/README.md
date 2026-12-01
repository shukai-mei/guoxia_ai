# 部署备忘

> 生产部署批次在远程服务器获批后执行；本文件记录已确认的选型结论与执行清单。

## 已确认选型（2026-11-30）

### 生产 Python 运行时：systemd + uv venv

- **结论**：生产 ECS 以 systemd 托管 uvicorn 单进程，依赖由 uv 管理 venv，不引入 Docker。
- **理由**：与 guoxia_center 现有部署模式（构建脚本 + systemd 单元）一致，同机部署风格统一；本应用无状态、依赖面小，Docker 的隔离收益不抵新增运维面。
- **前置**：ECS 一次性安装 Python 3.12 + uv（初始化脚本参照 guoxia_center `deploy/ecs-deploy.sh` 模式）。

### guoxia_center 内部接口 token：静态 token 配置

- **结论**：guoxia_center 新增的内部接口（`GET /api/internal/ai/knowledge`、`POST /api/internal/ai/sync`）以固定静态 token 鉴权，token 存 `t_system_config`；guoxia-ai 侧以环境变量 `CENTER_INTERNAL_TOKEN` 注入。
- **理由**：实现简单、可随时轮换；复用 admin session 需 AI 侧维护登录态与续签，HMAC 签名对内部只读接口排障成本高于收益。

## 部署形态

- 与 guoxia_center 同机（或独立实例）：uvicorn 单进程、端口 8000、无状态；数据目录（chroma/checkpoints.db/app.db）落持久盘，可通过 `DATA_DIR` 指定。注意嵌入函数名已随本地化改为 `guoxia-bge-v1`（原 `guoxia-dashscope-v1`）：若旧 chroma 集合存在，首次启动前清空 `DATA_DIR` 下的 chroma 目录，全量同步会重建索引。
- systemd 单元要点：`WorkingDirectory`=部署目录；`ExecStart`=`<venv>/bin/uvicorn guoxia_ai.main:app --host 127.0.0.1 --port 8000`；`Restart=on-failure`；凭证走 `EnvironmentFile`，禁止写入单元文件与仓库。
- nginx（生产批次执行）：
  ```nginx
  location /api/ai/ {
      proxy_pass http://127.0.0.1:8000;
      proxy_buffering off;   # SSE 必须关闭缓冲
  }
  ```

## 部署脚本（生产批次实现）

参照 guoxia_center 线上/线下拆分模式：

- `deploy-ai.sh`（线上）：远端执行，构建产物不夹带凭证；凭证由服务器 `EnvironmentFile` 与 `t_app_config`（PRD 行）提供。首次执行前先跑 `scripts/download-embedding-model.sh`（嵌入模型，约 90MB，不入库；重排走 LLM 无模型文件）；`config/agent.yaml` 随仓库分发（缺失时服务按默认值运行并告警）。
- `deploy-ai-daily.sh`（线下）：本机 DAILY 联调自动化，对应 `docs/local-dev.md` 第 2 步。

## 生产环境变量清单

| 变量 | 说明 | 生产取值 |
| --- | --- | --- |
| `APP_ENV` | 环境标识 | `PRD` |
| `LLM_PROVIDER` | 模型提供方（`deepseek`/`qwen`，默认 `qwen`） | `deepseek` |
| `DEEPSEEK_API_KEY` | deepseek 提供方凭证（`LLM_PROVIDER=deepseek` 时为主模型凭证） | DeepSeek 控制台 |
| `DASHSCOPE_API_KEY` | qwen 提供方凭证（仅 `LLM_PROVIDER=qwen` 时使用；嵌入已本地化，不再走百炼） | DashScope 控制台 |
| `EMBEDDING_MODEL_DIR` | 本地嵌入模型目录（bge-small-zh-v1.5 的 model.onnx + tokenizer.json） | 默认 `<部署目录>/models/bge-small-zh-v1.5` |
| `AGENT_CONFIG_FILE` | 调优参数配置文件路径 | 默认 `<部署目录>/config/agent.yaml` |
| `AGENT_MAX_ROUNDS` | planner 循环最大轮数 | 默认 3（`config/agent.yaml` 同键可调） |
| `RETRIEVAL_K` | 检索召回候选数 | 默认 8 |
| `RERANK_TOP_N` | 重排后进入 LLM 提示词的条数（重排为 LLM 一次调用，无本地模型） | 默认 3 |
| `SYNTHESIZE_TEMPERATURE` | 答案合成温度 | 默认 0.3 |
| `PLANNER_TEMPERATURE` | planner 温度 | 默认 0.2 |
| `MYSQL_READONLY_DSN` | RDS 只读账号（SELECT 白名单五张表） | `mysql://ai_ro:…@…/lease_center` |
| `CENTER_BASE_URL` | guoxia_center 地址 | 生产域名或内网地址 |
| `CENTER_INTERNAL_TOKEN` | 与 guoxia_center 内部接口约定的静态 token | `t_system_config` 同值 |
| `FREE_SQL_ENABLED` | 自由 SQL 通道 | 默认 `false`，评测达标后开 |
| `SEMANTIC_CACHE_ENABLED` | 语义缓存 | 默认 `false`，评测达标后开 |
| `DAILY_COST_CAP` | 日 token 预算上限 | 上线初期建议设置，观察后调整 |
| `DATA_DIR` | 数据目录 | 持久盘路径 |

## 上线顺序（灰度）

1. nginx 加 `/api/ai/` 路由（前端不接入聊天入口）。
2. systemd 起服务 → `/health` 健康检查 → 观察日志与同步告警。
3. 前端开关打开聊天入口灰度 → 观察预算、错误率、日志。
4. 回滚：nginx 摘除路由 + 前端恢复预告卡片；guoxia_center 内部接口与 kb.docs 保持向后兼容，无需回滚。
