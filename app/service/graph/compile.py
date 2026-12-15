"""拼装原生工具调用图。每个服务只编译一次，检查点由调用方按会话选择。"""

from collections.abc import Callable
from functools import partial

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, ToolException
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from app.service.graph.edges import route_after_reason
from app.service.graph.nodes import load_jcards_node, reason_node
from app.service.graph.states import MemoryAgentState


def compile_memory_agent_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
    *,
    read_jcards: Callable[[], str],
    max_steps: int,
    checkpointer: BaseCheckpointSaver,
) -> CompiledStateGraph:
    """绑定推理和工具；每次执行工具后重读事实。图不需要知道卡片存在哪里。"""
    graph = StateGraph(MemoryAgentState)
    graph.add_node("load_jcards", partial(load_jcards_node, read_jcards=read_jcards))
    graph.add_node(
        "reason",
        partial(
            reason_node,
            tool_model=llm.bind_tools(tools),
            answer_model=llm,
            max_steps=max_steps,
        ),
    )
    graph.add_node(
        "tools",
        ToolNode(tools, handle_tool_errors=(ValueError, ToolException)),
        input_schema=MemoryAgentState,
    )
    graph.add_edge(START, "load_jcards")
    graph.add_edge("load_jcards", "reason")
    graph.add_conditional_edges(
        "reason", route_after_reason, {"tools": "tools", END: END}
    )
    graph.add_edge("tools", "load_jcards")
    return graph.compile(checkpointer=checkpointer).with_config(
        recursion_limit=3 * max_steps + 1
    )
