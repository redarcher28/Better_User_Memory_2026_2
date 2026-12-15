"""图与检查点共享的会话状态。数据库连接和模型不属于会话数据。"""

from typing import Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class MemoryAgentState(BaseModel):
    """一个线程的工作上下文；每个新问题重新开始计步，不重新开始会话。"""

    # 按消息 ID 追加、替换或删除；工具调用及其结果在推理时必须成对出现。
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    # 本轮的原始问题，供推理判断风险与冲突。
    question: str
    # 每次推理之前从事实库刷新的常驻上下文。
    jcards_text: str = ""
    # 只统计当前问题的推理次数，不是会话轮数。
    step_count: int = 0
    # 只在本轮推理结束后有值，不把工具请求当作回答。
    final_answer: str | None = None
    # 已抽取、尚未完成双库归档的事实；空列表也是一次有效的抽取结果。
    pending_facts: list[dict] | None = None
