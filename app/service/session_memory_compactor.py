"""把已完成的旧对话转成长期记忆；双库写入完成才缩短当前会话的工作上下文。"""

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from app.client.sql import JCardFact, SQLClient
from app.client.vector import VectorClient


class ArchivedFact(BaseModel):
    """从一轮原文得到的事实；只有明确更正既有事实时才替代指定卡片。"""

    # 本次归档包内的证据轮次，从 1 起算，不包括最新保留轮。
    source_turn: int = Field(ge=1)
    # 可独立使用的结构化事实。
    card: JCardFact
    # 被原文明确更正的有效卡片；空列表表示新增。
    replaces: list[str] = Field(default_factory=list)


class FactArchive(BaseModel):
    """一次归档的全部事实；无值得长期保留的事实时返回空列表。"""

    # 按证据出现的顺序排列，仅包含新增或明确更正的事实。
    facts: list[ArchivedFact]


class SessionMemoryCompactor:
    """管理从会话到双层记忆的交接。同一线程的压缩和对话写入必须串行。"""

    # 独立于对话工具的结构化抽取器，其输出不进入聊天历史或 SSE。
    _extractor: Runnable
    # 存放有效核心事实的记忆库。
    _sql: SQLClient
    # 存放可检索原文证据的记忆库。
    _vector: VectorClient

    def __init__(
        self, llm: BaseChatModel, sql: SQLClient, vector: VectorClient
    ) -> None:
        """绑定已有的模型和长期存储，构造时不执行抽取。"""
        self._extractor = llm.with_structured_output(
            FactArchive, method="function_calling"
        )
        self._sql = sql
        self._vector = vector

    def maybe_compact(
        self,
        graph: CompiledStateGraph,
        config: RunnableConfig,
        *,
        turn_limit: int = 5,
    ) -> bool:
        """达到阈值时归档除最新一轮外的原文，成功返回 True；失败保留消息供原地重试。"""
        snapshot = graph.get_state(config)
        messages = snapshot.values.get("messages", [])
        questions = [
            message for message in messages if isinstance(message, HumanMessage)
        ]
        if snapshot.next or len(questions) < turn_limit:
            return False
        answers = [
            message
            for message in messages
            if isinstance(message, AIMessage) and not message.tool_calls
        ]
        turns = list(zip(questions, answers, strict=True))
        thread_id = config["configurable"]["thread_id"]
        transcripts = [
            f"用户：{question.text}\n助手：{answer.text}" for question, answer in turns
        ]
        pending_facts = snapshot.values.get("pending_facts")
        if pending_facts is None:
            evidence = [
                {
                    "source_turn": source_turn,
                    "time": question.additional_kwargs.get("timestamp"),
                    "text": text,
                }
                for source_turn, ((question, _), text) in enumerate(
                    zip(turns[:-1], transcripts[:-1]), 1
                )
            ]
            archive = self._extractor.invoke(
                [
                    SystemMessage(
                        content=(
                            "从待归档的对话原文中抽取用户确认的持久事实。不要把助手猜测当事实。"
                            "只保留最终有效、现有卡片尚未包含的内容；明确更正现有事实时在 replaces 中填真实 card_id。"
                            "最新一轮仅供核对，不从中抽取，也不恢复已被其否定或删除的事实。"
                            "每条事实引用待归档原文的 source_turn。没有新增或更正时返回空 facts。"
                        )
                    ),
                    HumanMessage(
                        content=json.dumps(
                            {
                                "现有卡片": self._sql.jcards_as_prompt_text(),
                                "待归档": evidence,
                                "最新一轮": transcripts[-1],
                            },
                            ensure_ascii=False,
                        )
                    ),
                ]
            )
            pending_facts = []
            for fact in archive.facts:
                if fact.source_turn > len(evidence):
                    raise ValueError("抽取的事实未引用待归档的原文轮次")
                pending_facts.append(fact.model_dump(mode="json"))
            # 抽取结果先落检查点。中途退出后不二次猜测事实，重复写入使用相同来源。
            graph.update_state(config, {"pending_facts": pending_facts})

        for (question, _), transcript in zip(turns[:-1], transcripts[:-1], strict=True):
            self._vector.apply_rag_ops(
                "Add",
                content=transcript,
                thread_id=thread_id,
                source_id=f"turn:{question.id}",
                timestamp=question.additional_kwargs.get("timestamp"),
                turn_id=question.additional_kwargs.get("turn_id"),
            )
        try:
            for fact_data in pending_facts:
                fact = ArchivedFact.model_validate(fact_data)
                question = questions[fact.source_turn - 1]
                self._sql.apply_jcard_ops(
                    "Correct" if fact.replaces else "Add",
                    thread_id=thread_id,
                    source_id=f"turn:{question.id}",
                    card=fact.card,
                    card_ids=fact.replaces,
                )
        except ValueError:
            # 另一会话可能已替代目标卡；原文仍在，下次应按最新事实重新抽取，而非重放无效更正。
            graph.update_state(config, {"pending_facts": None})
            raise
        keep_ids = {questions[-1].id, answers[-1].id}
        graph.update_state(
            config,
            {
                "messages": [
                    RemoveMessage(id=message.id)
                    for message in messages
                    if message.id not in keep_ids
                ],
                "pending_facts": None,
                "jcards_text": "",
            },
        )
        return True
