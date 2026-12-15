"""装配记忆服务。用 python main.py 传启动参数，或用 uvicorn main:app 采用演示默认值。"""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

import uvicorn
from fastapi import FastAPI
from langgraph.checkpoint.sqlite import SqliteSaver

from app.api.router import create_router
from app.client.llm import LLMClient
from app.client.sql import SQLClient
from app.client.vector import VectorClient
from app.core.settings import Settings
from app.service.agent import AgentService
from app.service.graph.compile import compile_memory_agent_graph
from app.service.graph.tools import build_memory_tools
from app.service.session_memory_compactor import SessionMemoryCompactor


class OverallService:
    """一个 ASGI 应用共用一张图；仅在服务运行期间持有数据库连接。"""

    # 启动配置也决定了当前实例服务哪一个记忆库。
    settings: Settings
    # 可交给 ASGI 服务器的入口；单纯导入不会创建数据库或加载模型。
    app: FastAPI

    def __init__(self, settings: Settings | None = None) -> None:
        """注册 HTTP 接口，把依赖的生存期绑定到应用启停。"""
        self.settings = settings or Settings()
        self.app = FastAPI(
            title="Memory Agent",
            summary="HTTP service for long-term user memory.",
            lifespan=self._lifespan,
        )
        self.app.include_router(create_router())

    def run(self, host: str, port: int) -> None:
        """监听指定地址，直到服务器停止。"""
        uvicorn.run(self.app, host=host, port=port)

    @asynccontextmanager
    async def _lifespan(self, application: FastAPI) -> AsyncIterator[None]:
        """为这一段服务期创建客户端、图和压缩器；关闭时归还其连接。"""
        settings = self.settings
        settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        async with AsyncExitStack() as resources:
            llm = LLMClient(settings, lifespan=resources)
            sql = SQLClient(settings.sql_url, legacy_jcards=settings.legacy_jcards)
            resources.callback(sql.engine.dispose)
            vector = VectorClient(
                settings.vector_dir,
                embedding_model=settings.embedding_model,
                reranker_model=settings.reranker_model,
            )
            tools = build_memory_tools(sql, vector)
            saver = resources.enter_context(
                SqliteSaver.from_conn_string(str(settings.checkpoint_path))
            )
            graph = compile_memory_agent_graph(
                llm.chat_model,
                tools,
                read_jcards=sql.jcards_as_prompt_text,
                max_steps=settings.max_steps,
                checkpointer=saver,
            )
            compactor = SessionMemoryCompactor(llm.chat_model, sql, vector)
            application.state.agent_service = AgentService(
                graph, compactor, turn_limit=settings.turn_limit
            )
            yield


if __name__ == "__main__":
    settings = Settings.from_args()
    overall_service = OverallService(settings)
    overall_service.run(host=settings.host, port=settings.port)
else:
    app = OverallService().app
