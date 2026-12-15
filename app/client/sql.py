"""保存单用户的长期事实，供不同会话读取，并按来源重放卡片操作。"""

import json
from contextlib import AbstractContextManager, nullcontext
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import (
    JSON,
    Column,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    literal,
    select,
)
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import StaticPool


_metadata = MetaData()
_jcards = Table(
    "jcards",
    _metadata,
    Column("card_id", String(512), primary_key=True),
    Column("thread_id", Text, nullable=False),
    Column("source_id", Text, nullable=False),
    Column("fact", JSON, nullable=False),
    Column("status", String(16), nullable=False, index=True),
    Column("superseded_by", String(512)),
    # 旧卡的任意业务键值、置信度、时间和版本等均可从原始记录还原。
    Column("legacy_record", JSON(none_as_null=True)),
)
_jcard_operations = Table(
    "jcard_operations",
    _metadata,
    Column("operation_key", String(64), primary_key=True),
    Column("thread_id", Text, nullable=False),
    Column("source_id", Text, nullable=False),
    Column("action", String(16), nullable=False),
    Column("target_ids", JSON, nullable=False),
    Column("result_ids", JSON, nullable=False),
)

_NonblankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class JCardFact(BaseModel):
    """可新增或用于更正的事实；标题和正文去除首尾空白后均不能为空。"""

    title: _NonblankText = Field(description="事实的简短标题。")
    body: _NonblankText = Field(description="事实的完整陈述。")
    person: str = Field(default="用户", description="事实描述的人物。")
    relationship: str = Field(default="", description="该人物与用户的关系。")
    backstory: str = Field(default="", description="理解这条事实所需的背景。")
    tags: list[str] = Field(default_factory=list, description="事实的分类标签。")
    fact_key: str | None = Field(default=None, description="事实键；未指定时采用标题。")


class SQLClient:
    """管理跨会话的 JCard；线程标识用于追溯来源，不是读取隔离边界。"""

    # 由组合根在服务结束时释放的同步数据库引擎。
    engine: Engine
    # 仅共享 SQLite 内存连接时需要串行访问，避免线程间混用同一事务。
    _connection_guard: AbstractContextManager

    def __init__(self, database_url: str, *, legacy_jcards: Path | None = None) -> None:
        """建表；若指定旧 JSON 文件，仅从其 cards 数组补入缺少的 ID，不改写旧文件。"""
        legacy_cards = []
        if legacy_jcards is not None:
            with legacy_jcards.open(encoding="utf-8") as legacy_file:
                legacy_store = json.load(legacy_file)
            if not isinstance(legacy_store, dict) or not isinstance(
                legacy_store.get("cards"), list
            ):
                raise ValueError('旧 JCards 文件必须是含有 "cards" 数组的 JSON 对象')
            legacy_cards = legacy_store["cards"]

        engine_url = make_url(database_url)
        if engine_url.get_backend_name() == "sqlite" and engine_url.database in (
            None,
            "",
            ":memory:",
        ):
            self.engine = create_engine(
                engine_url,
                poolclass=StaticPool,
                connect_args={"check_same_thread": False},
            )
            self._connection_guard = Lock()
        else:
            if engine_url.get_backend_name() == "sqlite" and engine_url.database:
                Path(engine_url.database).parent.mkdir(parents=True, exist_ok=True)
            self.engine = create_engine(engine_url)
            self._connection_guard = nullcontext()

        with self.engine.begin() as connection:
            _metadata.create_all(connection)
            for legacy_card in legacy_cards:
                card_id = legacy_card["card_id"]
                legacy_value = legacy_card["value"]
                source_ref = legacy_card["source_ref"]
                title = legacy_value.get("title") or legacy_card["fact_key"]
                fact = {
                    "title": title,
                    "body": (
                        legacy_value.get("body")
                        or legacy_card.get("content")
                        or json.dumps(legacy_value, ensure_ascii=False)
                    ),
                    "person": legacy_card.get("person", "用户"),
                    "relationship": legacy_card.get("relationship", ""),
                    "backstory": legacy_card.get("backstory", ""),
                    "tags": legacy_value.get("tags") or [],
                    "fact_key": legacy_card.get("fact_key") or title,
                    "source_ref": source_ref,
                }
                # 旧卡也可用任意业务键记录事实，而非只用 title/body。
                structured_value = {
                    field_name: field_value
                    for field_name, field_value in legacy_value.items()
                    if field_name not in {"title", "body", "tags", "metadata"}
                }
                if structured_value:
                    fact["value"] = structured_value
                stored_card = {
                    "card_id": card_id,
                    "thread_id": source_ref["conversation_id"],
                    "source_id": legacy_card.get("event_id")
                    or str(source_ref["turn_id"]),
                    "fact": fact,
                    "status": "deleted"
                    if legacy_card.get("deleted")
                    else legacy_card["status"],
                    "superseded_by": legacy_card.get("superseded_by"),
                    "legacy_record": legacy_card,
                }
                existing_card = (
                    select(_jcards.c.card_id)
                    .where(_jcards.c.card_id == card_id)
                    .exists()
                )
                incoming_values = select(
                    *(
                        literal(column_value, type_=_jcards.c[column_name].type)
                        for column_name, column_value in stored_card.items()
                    )
                ).where(~existing_card)
                connection.execute(
                    _jcards.insert().from_select(list(stored_card), incoming_values)
                )

    def jcards_as_prompt_text(self) -> str:
        """按卡片 ID 返回全部有效事实的 JSON 行，含卡片 ID、来源线程和事件；无卡时返回空串。"""
        active_cards = (
            select(
                _jcards.c.card_id,
                _jcards.c.thread_id,
                _jcards.c.source_id,
                _jcards.c.fact,
            )
            .where(_jcards.c.status == "active")
            .order_by(_jcards.c.card_id)
        )
        with self._connection_guard, self.engine.connect() as connection:
            return "\n".join(
                json.dumps(
                    {
                        "card_id": card_id,
                        "thread_id": thread_id,
                        "source_id": source_id,
                        **fact,
                    },
                    ensure_ascii=False,
                )
                for card_id, thread_id, source_id, fact in connection.execute(
                    active_cards
                )
            )

    def apply_jcard_ops(
        self,
        action: Literal["Add", "Correct", "Delete"],
        *,
        thread_id: str,
        source_id: str,
        card: JCardFact | None = None,
        card_ids: list[str] | None = None,
    ) -> list[str]:
        """新增或更正返回一张新卡的 ID，软删除返回首次请求顺序的去重目标 ID。

        同一线程和来源内，新增按人物及事实键识别，更正和删除按操作及目标集合识别。
        同一操作即使正文变了也返回首次结果，不改现状；独立写入应使用新来源。
        参数不合法、目标未知或更正已删除、已替代的卡均抛出 ValueError，整次不生效。
        """
        if action not in ("Add", "Correct", "Delete"):
            raise ValueError("JCard 操作必须是 Add、Correct 或 Delete")
        if not thread_id.strip() or not source_id.strip():
            raise ValueError("thread_id 和 source_id 均不能为空")
        target_ids = list(dict.fromkeys(card_ids or []))
        if action == "Add" and target_ids:
            raise ValueError("Add 不接受目标卡片 ID")
        if action != "Add" and not target_ids:
            raise ValueError(f"{action} 需要至少一个目标卡片 ID")
        if action == "Delete" and card is not None:
            raise ValueError("Delete 不接受新卡内容")
        if action != "Delete" and card is None:
            raise ValueError(f"{action} 需要新卡内容")

        fact = {}
        if card is not None:
            fact = card.model_dump(mode="json")
            fact["fact_key"] = card.fact_key or card.title
        operation_subject = (
            [fact["person"], fact["fact_key"]]
            if action == "Add"
            else sorted(target_ids)
        )
        operation_identity = json.dumps(
            [thread_id, source_id, action, operation_subject],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        operation_key = sha256(operation_identity.encode("utf-8")).hexdigest()
        result_ids = target_ids if action == "Delete" else [f"card_{operation_key}"]

        with self._connection_guard:
            try:
                with self.engine.begin() as connection:
                    # 先登记重放结果；只有卡片变更一起提交时，其他调用才能读到它。
                    connection.execute(
                        _jcard_operations.insert().values(
                            operation_key=operation_key,
                            thread_id=thread_id,
                            source_id=source_id,
                            action=action,
                            target_ids=target_ids,
                            result_ids=result_ids,
                        )
                    )
                    if target_ids:
                        target_filter = _jcards.c.card_id.in_(target_ids)
                        eligible_ids = select(_jcards.c.card_id).where(target_filter)
                        target_changes = {"status": "deleted"}
                        if action == "Correct":
                            eligible_ids = eligible_ids.where(
                                _jcards.c.status.in_(("active", "uncertain"))
                            )
                            target_changes = {
                                "status": "superseded",
                                "superseded_by": result_ids[0],
                            }
                        locked_ids = set(
                            connection.scalars(
                                eligible_ids.order_by(
                                    _jcards.c.card_id
                                ).with_for_update()
                            )
                        )
                        invalid_ids = [
                            card_id
                            for card_id in target_ids
                            if card_id not in locked_ids
                        ]
                        if invalid_ids:
                            raise ValueError(
                                f"{action} 的目标不存在或不可操作：{', '.join(invalid_ids)}"
                            )
                        connection.execute(
                            _jcards.update()
                            .where(target_filter)
                            .values(**target_changes)
                        )
                    if action != "Delete":
                        connection.execute(
                            _jcards.insert().values(
                                card_id=result_ids[0],
                                thread_id=thread_id,
                                source_id=source_id,
                                fact=fact,
                                status="active",
                            )
                        )
            except IntegrityError:
                with self.engine.connect() as connection:
                    prior_ids = connection.scalar(
                        select(_jcard_operations.c.result_ids).where(
                            _jcard_operations.c.operation_key == operation_key
                        )
                    )
                if prior_ids is None:
                    raise
                return prior_ids
        return result_ids
