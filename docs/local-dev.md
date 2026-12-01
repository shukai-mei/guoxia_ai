# 本地联调指南

三步启动：guoxia_center（DAILY）→ guoxia-ai → guoxia_app（Vite proxy 指向本地两个服务）。

## 前置条件

- JDK 17：`~/dev/tools/jdk-17.0.21+9`（脚本自动探测，无需配 PATH）
- Maven：`~/dev/tools/apache-maven-3.9.16`
- uv + Python 3.12（`uv run` 自动使用仓库 `.python-version`）
- Node.js（guoxia_app 前端）
- 本地嵌入模型（首次联调执行一次）：`./scripts/download-embedding-model.sh`（约 90MB，下载到 `models/bge-small-zh-v1.5`，不入库）
- 凭据一律来自本地 `~/Desktop/guoxia_file/secret.txt`，**禁止写入仓库或提交**

## 第 1 步：guoxia_center DAILY（端口 8080）

```bash
cd ~/IdeaProjects/guoxia_center
MYSQL_HOST=rm-bp1wsnoz8829b3h760o.mysql.rds.aliyuncs.com \
MYSQL_PASSWORD=<secret.txt 中的数据库密码> \
./deploy/deploy-daily.sh
```

- 脚本做两件事：`mvn -q -pl lease-center-start -am clean package -DskipTests`（必须 clean，增量 repackage 会夹带旧模块 jar），然后前台 `java -jar` 启动。
- 端口默认 8080，可用 `SERVER_PORT` 覆盖；`Ctrl+C` 停止。
- 短信/OSS/微信等业务配置以测试库 `t_app_config` 的 DAILY 行为准（DB > 环境变量），无需本地逐项注入。
- 验证：`curl -s localhost:8080/<一个公开接口>` 返回业务 JSON 即就绪（首次构建约 2-5 分钟）。

## 第 2 步：guoxia-ai（端口 8000）

```bash
cd ~/IdeaProjects/guoxia-ai
export LLM_PROVIDER=deepseek            # 对话模型提供方：deepseek 或 qwen（默认）
export DEEPSEEK_API_KEY=<DeepSeek 控制台的 key>   # LLM_PROVIDER=deepseek 时必填
# export DASHSCOPE_API_KEY=<DashScope 控制台的 key>  # 仅 LLM_PROVIDER=qwen 时需要
export MYSQL_READONLY_DSN='mysql://guoxia_db:<密码>@rm-bp1wsnoz8829b3h760o.mysql.rds.aliyuncs.com:3306/lease_center_test'
export CENTER_BASE_URL=http://localhost:8080
export CENTER_INTERNAL_TOKEN=<联调期可留空，guoxia_center 内部接口落地后填入>
uv run uvicorn guoxia_ai.main:app --port 8000 --reload
```

- 可选开关：`FREE_SQL_ENABLED=true`（默认关）、`SEMANTIC_CACHE_ENABLED=true`（默认关）、`DAILY_COST_CAP`（默认 0 不限额）。全部环境变量见 `src/guoxia_ai/config.py`。
- 调优参数集中配置在 `config/agent.yaml`（loop 轮数、检索召回数、重排保留数、温度等），优先级 环境变量 > 配置文件 > 默认值，修改后重启生效，文件缺失/非法自动回退默认并告警；对应环境变量见文件内注释。
- 检索重排由当前提供方主模型一次 LLM 调用完成（生产 `LLM_PROVIDER=deepseek` 即 DeepSeek，无需本地模型）；重排失败自动回退相似度排序并告警，问答不中断。
- 数据目录默认 `./data`（chroma/checkpoints.db/app.db），可用 `DATA_DIR` 覆盖；清空目录即重置知识库与会话。
- 知识库同步启动即后台执行，guoxia_center 未就绪或 token 缺失时仅告警重试，不阻塞服务。嵌入为本地 ONNX 模型（bge-small-zh-v1.5），与对话模型提供方无关；模型文件缺失时报错提示先跑下载脚本。
- 验证：
  ```bash
  curl -s localhost:8000/health                       # {"status":"ok"}
  curl -N -X POST localhost:8000/api/ai/chat \
    -H 'Content-Type: application/json' \
    -d '{"message":"两室一厅多少钱"}'
  ```
  事件序列应为 meta → status → token… → done；缺对话模型 key 时返回 error 事件「服务暂不可用」。

## 第 3 步：guoxia_app（端口 5173）

```bash
cd ~/IdeaProjects/guoxia_app
npm run dev
```

- Vite proxy 规则（`vite.config.ts`）：
  - `/api/ai` → `VITE_AI_PROXY_TARGET`（默认 `http://localhost:8000`，AI 服务）
  - `/api`、`/admin/api` → `VITE_DEV_PROXY_TARGET`（默认 `http://localhost:8080`，guoxia_center）
- 验证：浏览器打开 `http://localhost:5173`，咨询页发消息；或 `curl -N -X POST http://localhost:5173/api/ai/chat -H 'Content-Type: application/json' -d '{"message":"你好"}'` 直验代理链路。

## 常见坑

- **聊天返回「服务暂不可用」**：`LLM_PROVIDER` 对应的模型 key 未设置/失效——deepseek 提供方只认 `DEEPSEEK_API_KEY`，qwen 提供方只认 `DASHSCOPE_API_KEY`。key 为空时模型调用直接抛错，路由层捕获后统一返回 error 事件。
- **知识库报「嵌入模型文件缺失」**：未下载本地模型，执行 `./scripts/download-embedding-model.sh`（可用 `EMBEDDING_MODEL_DIR` 指定其他目录）。
- **日志出现「agent 配置文件不存在/解析失败」**：`config/agent.yaml` 缺失或损坏，服务按默认值运行；确认部署包包含该文件，或检查 `AGENT_CONFIG_FILE` 指向。
- **端口 8000 已被占**：改 `--port`，并把 `VITE_AI_PROXY_TARGET` 指过去。
- **测试库连不上**：旧 `rwlb` 域名已失效，必须用 `rm-bp1wsnoz8829b3h760o.mysql.rds.aliyuncs.com`。
- **改了 glossary.yaml 不生效**：加 `--reload` 才热载；生产不带 reload。
- **回答陈旧**：知识库同步按 5 分钟周期 + webhook 触发，本地刚改 FAQ 等一个周期或调 `POST /api/internal/kb/sync`。
