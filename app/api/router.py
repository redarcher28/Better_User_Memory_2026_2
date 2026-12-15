"""HTTP 问答和 SSE 入口。路由只使用已装配的服务，不接触图状态和记忆库。"""

import asyncio
import logging
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from app.service.agent import AgentService


class AgentRequest(BaseModel):
    """一个用户问题；重复使用同一个 thread_id 才能续接同一会话。"""

    # 会话标识，不作用户身份验证之用。
    thread_id: str = Field(min_length=1, pattern=r"\S")
    # 原文保留空格和换行，不接受仅由空白组成的问题。
    question: str = Field(min_length=1, pattern=r"\S")


def create_router(service: AgentService | None = None) -> APIRouter:
    """绑定显式传入的服务，或使用本次 ASGI 启动时装配的服务。"""
    router = APIRouter()

    @router.get("/health")
    def _read_service_health() -> dict[str, str]:
        """报告进程存活，不触发下游模型请求。"""
        return {"status": "ok"}

    @router.get("/agent")
    @router.get("/chat")
    def _read_main_service(request: Request) -> dict[str, str]:
        """标识处理记忆请求的服务；保留原来的 /chat 路径。"""
        agent = service or request.app.state.agent_service
        return {"service_name": agent.service_name}

    @router.post("/agent/invoke")
    def _invoke_agent(body: AgentRequest, request: Request) -> dict[str, str]:
        """等待整轮完成，返回会话标识和最终答复。"""
        agent = service or request.app.state.agent_service
        return {
            "thread_id": body.thread_id,
            "answer": agent.invoke(body.question, body.thread_id),
        }

    @router.post("/agent/stream", response_class=EventSourceResponse)
    async def _stream_agent(
        body: AgentRequest, request: Request
    ) -> AsyncIterator[ServerSentEvent]:
        """逐条发送模型文本和进度；answer 表示本轮已提交，error 表示未完成。"""
        agent = service or request.app.state.agent_service
        events = agent.stream(body.question, body.thread_id)
        # 同步 SQLite 图的迭代与关闭须在同一线程执行，网络等待不阻塞 ASGI 事件循环。
        worker = ThreadPoolExecutor(max_workers=1)
        loop = asyncio.get_running_loop()
        try:
            while (
                event := await loop.run_in_executor(worker, next, events, None)
            ) is not None:
                yield ServerSentEvent(**event)
        except Exception:
            logging.getLogger(__name__).exception("会话流未完成")
            yield ServerSentEvent(
                event="error",
                data={"thread_id": body.thread_id, "message": "本轮未完成"},
            )
        finally:
            worker.submit(events.close)
            worker.shutdown(wait=False)

    return router
