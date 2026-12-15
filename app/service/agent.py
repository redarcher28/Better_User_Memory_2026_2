"""记忆智能体的调用边界：同一会话顺序写入，普通请求和流式请求具有相同的记忆语义。"""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import Lock
from weakref import WeakValueDictionary

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from app.service.session_memory_compactor import SessionMemoryCompactor


class AgentService:
    """运行同一张已编译的图；thread_id 标识会话，并不标识不同用户。"""

    # 供服务标识路由显示的名称。
    service_name: str = "memory-agent"
    # 共享图和会话结束时使用的归档策略。
    _graph: CompiledStateGraph
    _compactor: SessionMemoryCompactor
    _turn_limit: int
    # 仅活跃会话持有锁；一个进程内的其他会话可以独立推进。
    _thread_locks: WeakValueDictionary[str, Lock]
    _registry_lock: Lock

    def __init__(
        self,
        graph: CompiledStateGraph,
        compactor: SessionMemoryCompactor,
        *,
        turn_limit: int = 5,
    ) -> None:
        """接管已装配的图和压缩器，不在请求间共享可变的对话内容。"""
        self._graph = graph
        self._compactor = compactor
        self._turn_limit = turn_limit
        self._thread_locks = WeakValueDictionary()
        self._registry_lock = Lock()

    def invoke(self, question: str, thread_id: str) -> str:
        """完成一次问答；所需的长期记忆归档成功后返回最终答复。"""
        with self._turn(question, thread_id) as (config, graph_input, recovered_answer):
            if recovered_answer is not None:
                return recovered_answer
            result = self._graph.invoke(graph_input, config)
            return result["final_answer"]

    def stream(self, question: str, thread_id: str) -> Generator[dict, None, None]:
        """在同一工作线程消费迭代器；token 是增量，answer 是完成归档后的完整答复。"""
        with self._turn(question, thread_id) as (config, graph_input, recovered_answer):
            answer = recovered_answer
            if answer is None:
                tool_names = {}
                for part in self._graph.stream(
                    graph_input,
                    config,
                    stream_mode=["messages", "tasks", "tools"],
                    version="v2",
                ):
                    payload = part["data"]
                    if part["type"] == "messages":
                        message, metadata = payload
                        if (
                            metadata.get("langgraph_node") == "reason"
                            and isinstance(message, AIMessage)
                            and message.text
                        ):
                            yield {"event": "token", "data": {"text": message.text}}
                    elif part["type"] == "tasks":
                        phase = (
                            "start"
                            if "input" in payload
                            else ("error" if payload["error"] else "end")
                        )
                        yield {
                            "event": "event",
                            "data": {
                                "kind": "node",
                                "name": payload["name"],
                                "phase": phase,
                                "id": payload["id"],
                            },
                        }
                    elif (
                        part["type"] == "tools"
                        and payload["event"] != "tool-output-delta"
                    ):
                        call_id = payload["tool_call_id"]
                        if payload["event"] == "tool-started":
                            name = tool_names[call_id] = payload["tool_name"]
                            phase = "start"
                        else:
                            name = tool_names.pop(call_id)
                            phase = (
                                "end"
                                if payload["event"] == "tool-finished"
                                else "error"
                            )
                        yield {
                            "event": "event",
                            "data": {
                                "kind": "tool",
                                "name": name,
                                "phase": phase,
                                "id": call_id,
                            },
                        }
                answer = self._graph.get_state(config).values["final_answer"]
        yield {"event": "answer", "data": {"answer": answer, "thread_id": thread_id}}

    @contextmanager
    def _turn(
        self, question: str, thread_id: str
    ) -> Iterator[tuple[RunnableConfig, dict | None, str | None]]:
        """串行提交一次会话变更；重试未完成的同一问题时接续检查点，不重复添加用户消息。"""
        if not question.strip() or not thread_id.strip():
            raise ValueError("question 和 thread_id 不能为空")
        with self._registry_lock:
            thread_lock = self._thread_locks.setdefault(thread_id, Lock())
        with thread_lock:
            config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
            snapshot = self._graph.get_state(config)
            same_question = snapshot.values.get("question") == question
            if snapshot.values and not snapshot.next:
                # 上次可能已答完，但在归档或向调用方返回前中断。
                recovered = self._compactor.maybe_compact(
                    self._graph, config, turn_limit=self._turn_limit
                )
                if recovered and same_question:
                    yield config, None, snapshot.values["final_answer"]
                    return
            graph_input = None
            if not (snapshot.next and same_question):
                history = snapshot.values.get("messages", [])
                previous_questions = [
                    message for message in history if isinstance(message, HumanMessage)
                ]
                discarded = []
                if snapshot.next and previous_questions:
                    # 换题时不把中断轮的孤立工具调用送给模型；已完成的长期写入仍然有效。
                    cutoff = history.index(previous_questions.pop())
                    discarded = [
                        RemoveMessage(id=message.id) for message in history[cutoff:]
                    ]
                previous_turn = (
                    previous_questions[-1].additional_kwargs.get(
                        "turn_id", len(previous_questions)
                    )
                    if previous_questions
                    else 0
                )
                user_message = HumanMessage(
                    content=question,
                    additional_kwargs={
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "turn_id": previous_turn + 1,
                    },
                )
                graph_input = {
                    "messages": [*discarded, user_message],
                    "question": question,
                    "step_count": 0,
                    "final_answer": None,
                }
            yield config, graph_input, None
            self._compactor.maybe_compact(
                self._graph, config, turn_limit=self._turn_limit
            )
