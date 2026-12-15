"""服务的启动参数。先用字段默认值，非空环境变量覆盖默认值，命令行显式传入再覆盖环境变量。"""

import os
from argparse import SUPPRESS, ArgumentParser
from pathlib import Path

from pydantic import BaseModel, Field, SecretStr


# 与旧库使用的向量空间及重排模型一致；改嵌入模型需要重建历史向量。
DEFAULT_EMBEDDING_MODEL = "shibing624/text2vec-base-chinese"
DEFAULT_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class Settings(BaseModel):
    """一个服务实例的配置；会话共享长期记忆，使用不同的检查点。

    环境变量名为 MEMORY_AGENT_ 加字段名大写，例如 MEMORY_AGENT_PORT。未设置或空串时保留默认值。这些值在导入本模块时读取。
    """

    # HTTP 监听地址和端口。
    host: str = os.getenv("MEMORY_AGENT_HOST") or "127.0.0.1"
    port: int = Field(
        default=int(os.getenv("MEMORY_AGENT_PORT") or "8000"), ge=1, le=65535
    )
    # 默认走 DeepSeek OpenAI 兼容接口；正式调用须设置 MEMORY_AGENT_LLM_API_KEY。
    llm_base_url: str = (
        os.getenv("MEMORY_AGENT_LLM_BASE_URL") or "https://api.deepseek.com"
    )
    llm_model: str = os.getenv("MEMORY_AGENT_LLM_MODEL") or "deepseek-flash"
    llm_api_key: SecretStr = SecretStr(
        os.getenv("MEMORY_AGENT_LLM_API_KEY") or "local"
    )
    temperature: float = float(os.getenv("MEMORY_AGENT_TEMPERATURE") or "0.0")
    # 结构化事实库；旧 JSON 仅在明确指定时导入。
    sql_url: str = os.getenv("MEMORY_AGENT_SQL_URL") or "sqlite:///data/jcards.sqlite3"
    legacy_jcards: Path | None = (
        Path(os.environ["MEMORY_AGENT_LEGACY_JCARDS"])
        if os.getenv("MEMORY_AGENT_LEGACY_JCARDS")
        else None
    )
    # 向量片段及其匹配的编码器、重排器，可填写本地模型路径。
    vector_dir: Path = Path(os.getenv("MEMORY_AGENT_VECTOR_DIR") or "data/vectors")
    embedding_model: str = (
        os.getenv("MEMORY_AGENT_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    )
    reranker_model: str = (
        os.getenv("MEMORY_AGENT_RERANKER_MODEL") or DEFAULT_RERANKER_MODEL
    )
    # 短期对话独立于两种长期记忆；最后一次推理用于回答。
    checkpoint_path: Path = Path(
        os.getenv("MEMORY_AGENT_CHECKPOINT_PATH") or "data/checkpoints.sqlite3"
    )
    max_steps: int = Field(
        default=int(os.getenv("MEMORY_AGENT_MAX_STEPS") or "5"), ge=1
    )
    # 一轮是一问一答；压缩后保留其中最新的一轮。
    turn_limit: int = Field(
        default=int(os.getenv("MEMORY_AGENT_TURN_LIMIT") or "5"), ge=2
    )

    @classmethod
    def from_args(cls, arguments: list[str] | None = None) -> "Settings":
        """解析启动参数。未出现在命令行上的字段沿用导入时已确定的环境变量或默认值。"""
        parser = ArgumentParser(description=__doc__, argument_default=SUPPRESS)
        parser.add_argument("--host", help="HTTP 监听地址")
        parser.add_argument("--port", type=int, help="HTTP 监听端口")
        parser.add_argument("--llm-base-url", help="OpenAI 兼容接口地址")
        parser.add_argument("--llm-model", help="支持原生工具调用的聊天模型")
        parser.add_argument("--llm-api-key", help="聊天模型的 API 密钥")
        parser.add_argument("--temperature", type=float, help="聊天温度")
        parser.add_argument("--sql-url", help="JCards SQLAlchemy 连接串")
        parser.add_argument(
            "--legacy-jcards", type=Path, help="导入旧版 .jcards_store.json"
        )
        parser.add_argument(
            "--vector-dir", type=Path, help="包含 vector_store.sqlite3 的目录"
        )
        parser.add_argument(
            "--embedding-model", help="与已有向量匹配的嵌入模型名称或路径"
        )
        parser.add_argument("--reranker-model", help="重排模型名称或路径")
        parser.add_argument(
            "--checkpoint-path", type=Path, help="会话检查点 SQLite 文件"
        )
        parser.add_argument(
            "--max-steps", type=int, help="每个用户问题最多推理次数（默认 5）"
        )
        parser.add_argument("--turn-limit", type=int, help="达到多少轮后压缩（默认 5）")
        return cls(**vars(parser.parse_args(arguments)))
