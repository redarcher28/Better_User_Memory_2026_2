# Memory Agent
单用户、单进程的长期记忆演示服务。每个 `thread_id` 有独立的近期对话；有效 JCards 和可检索原文由同一用户的所有会话共享。

## 启动
使用 Python 3.11+，在项目根目录执行：

```powershell
python -m pip install -r requirements.txt
python main.py --llm-base-url https://api.deepseek.com --llm-model deepseek-flash --llm-api-key <你的 DeepSeek API key>
```

默认模型为 `deepseek-flash`。聊天端点需支持 OpenAI 兼容的工具调用和流式响应；密钥也可用环境变量 `MEMORY_AGENT_LLM_API_KEY`。其余参数见 `python main.py --help`。也可用 `uvicorn main:app` 采用默认值。首次非空向量检索或写入时才加载嵌入、重排所需的模型；可用 `--embedding-model`、`--reranker-model` 指定本地模型路径。

## 一次问答
`POST /agent/invoke` 和 `POST /agent/stream` 接收相同的 JSON 请求体：

```json
{"thread_id":"tokyo-trip","question":"我上次提到的护照什么时候到期？"}
```

普通接口返回 `{"thread_id":"tokyo-trip","answer":"..."}`。流式接口返回 `text/event-stream`，每个 `data` 是 JSON：

- `token`：`text` 是模型输出的文本增量，不包含工具参数。
- `event`：`kind` 区分 `node` 和 `tool`，`name`、`id`、`phase` 标识这次执行及其开始、结束或失败。
- `answer`：本轮的完整 `answer` 和 `thread_id`，只发送一次，且在所需归档成功之后发送。它是完整答复，不应再次拼到 token 后。
- `error`：请求在流打开后失败；不会再发送 `answer`。

`GET /health` 只检查进程存活；`GET /chat` 和 `GET /agent` 返回服务名，均不调用模型。

## 压缩与持久化
默认在当前上下文达到 **5 个已完成的用户轮次** 时压缩：前 4 轮写入向量库，从中抽取新增或更正的核心事实写入 SQL；只保留第 5 轮的一问一答。再完成 4 轮就会再次触发。工具消息不计轮数，也不作为原文归档。`--turn-limit` 可调整阈值。

两个存储均成功写入才移除当前上下文的旧消息。失败后可用同一 `thread_id` 和问题重试；已提交的写入按来源去重。存储暂时不可用时复用已抽取的事实；更正目标已失效时重新核对有效卡片。SQLite 仍保留历史检查点，压缩不是物理删除。`data/` 默认存放 JCards、向量和检查点，应在重启时保留。

迁移旧数据时可用 `--legacy-jcards <旧版JSON路径>` 导入卡片；重复导入不会覆盖当前状态。把旧向量目录的完整副本作为 `--vector-dir`，并选择与旧库相同的嵌入模型。服务不依赖旧仓库的 Python 模块。

## 离线验证
安装 `pytest` 和 `httpx` 后，运行 `python -m pytest -q tests`。验证使用临时数据库、固定聊天回复和数值向量，不请求外部服务、不加载模型权重。
