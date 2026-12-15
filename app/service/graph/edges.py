"""图的条件路由；无工具请求的助手答复终止本轮。"""

from typing import Literal

from app.service.graph.states import MemoryAgentState


def route_after_reason(state: MemoryAgentState) -> Literal["tools", "__end__"]:
    """未得到最终答复表示本步请求了工具；收到答复后不再执行副作用。"""
    return "tools" if state.final_answer is None else "__end__"
