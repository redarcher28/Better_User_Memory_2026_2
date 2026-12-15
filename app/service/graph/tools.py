"""模型可见的记忆操作。会话和操作来源取自运行时，不要求模型猜 ID。"""

from typing import Literal

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime

from app.client.sql import JCardFact, SQLClient
from app.client.vector import VectorClient
from app.service.graph.states import MemoryAgentState


def build_memory_tools(sql: SQLClient, vector: VectorClient) -> list[BaseTool]:
    """把三个工具绑定到同一份用户记忆；返回值同时用于模型声明及图内执行。"""

    @tool("GetRAGHistory")
    def _get_rag_history(query: str) -> str:
        """按问题检索历史对话，返回带上下文和 chunk_id 的证据，可跨会话检索。"""
        return vector.search(query)

    @tool("UpdateRAG")
    def _update_rag(
        action: Literal["Add", "Correct"],
        content: str,
        runtime: ToolRuntime[None, MemoryAgentState],
        chunk_ids: list[str] | None = None,
        correct_behavior: Literal["replace", "overwrite"] = "replace",
    ) -> list[str]:
        """添加对话片段或纠正检索命中的片段。Correct 必须给出旧 chunk_ids；默认以新版本替代。"""
        question = next(
            message
            for message in reversed(runtime.state.messages)
            if message.type == "human"
        )
        return vector.apply_rag_ops(
            action,
            content=content,
            chunk_ids=chunk_ids,
            correct_behavior=correct_behavior,
            thread_id=runtime.config["configurable"]["thread_id"],
            source_id=f"{runtime.state.messages[-1].id}:{runtime.tool_call_id}",
            turn_id=question.additional_kwargs.get("turn_id"),
            timestamp=question.additional_kwargs.get("timestamp"),
        )

    @tool("UpdateJcards")
    def _update_jcards(
        action: Literal["Add", "Correct", "Delete"],
        runtime: ToolRuntime[None, MemoryAgentState],
        card: JCardFact | None = None,
        card_ids: list[str] | None = None,
    ) -> list[str]:
        """维护长期事实。Add/Correct 需要 card；Correct/Delete 必须引用常驻上下文里的 card_ids。"""
        return sql.apply_jcard_ops(
            action,
            card=card,
            card_ids=card_ids,
            thread_id=runtime.config["configurable"]["thread_id"],
            source_id=f"{runtime.state.messages[-1].id}:{runtime.tool_call_id}",
        )

    return [_get_rag_history, _update_rag, _update_jcards]
