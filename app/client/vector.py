"""保存单用户的向量记忆，供不同会话检索和修正同一份可追溯的历史。"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from app.core.settings import DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANKER_MODEL

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder, SentenceTransformer


# 主题按旧库的优先级匹配，同一条原文只选一个主题。
_TOPIC_KEYWORDS = {
    "document_check": ("护照", "签证", "证件", "过期", "续签"),
    "travel_plan": ("东京", "出国", "机票", "航班", "酒店", "行程", "旅行", "旅游"),
    "payment_instruction": ("转账", "汇款", "付款", "账单", "还款"),
    "profile_update": ("地址", "住址", "电话", "邮箱"),
}
_SPEAKER_NAMES = {
    "user": "user",
    "human": "user",
    "humanmessage": "user",
    "用户": "user",
    "assistant": "assistant",
    "ai": "assistant",
    "aimessage": "assistant",
    "助手": "assistant",
}


class VectorClient:
    """管理一个用户的 SQLite 向量库；会话是来源，不是检索或修正的隔离边界。"""

    _database_path: Path
    """旧版与当前实现共用的向量库文件。"""
    _embedding_model_name: str
    """建库与查询共用的向量模型标识或本地目录。"""
    _reranker_model_name: str
    """为查询与候选原文配对评分的重排模型标识或本地目录。"""
    _embedder: SentenceTransformer | None
    """首次向量化时加载；离线测试可注入提供 encode 的对象。"""
    _reranker: CrossEncoder | None
    """首次检索到候选时加载；离线测试可注入提供 predict 的对象。"""
    _model_lock: Lock
    """仅协调本实例的首次模型加载，不占用数据库事务。"""

    def __init__(
        self,
        persist_dir: Path,
        *,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
    ) -> None:
        """打开或建立本地库，不导入模型包、不加载权重，也不保留 SQLite 连接。"""
        persist_dir = Path(persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._database_path = persist_dir / "vector_store.sqlite3"
        self._embedding_model_name = embedding_model
        self._reranker_model_name = reranker_model
        self._embedder = None
        self._reranker = None
        self._model_lock = Lock()

        with closing(sqlite3.connect(self._database_path)) as connection:
            connection.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY, text TEXT NOT NULL, embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL, metadata_json TEXT NOT NULL,
                    conversation_id TEXT NOT NULL, turn_start INTEGER NOT NULL,
                    turn_end INTEGER NOT NULL, deleted INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_conv_deleted ON chunks(conversation_id, deleted);
                CREATE INDEX IF NOT EXISTS idx_chunks_deleted ON chunks(deleted);
                CREATE TABLE IF NOT EXISTS rag_operations (operation_id TEXT PRIMARY KEY NOT NULL);
            """)

    def search(self, query: str) -> str:
        """跨会话按余弦召回五条有效记忆，再按重排分取前三条；空库返回空串。

        每条命中包含可直接交给 Correct 的 chunk_id、来源和带上下文的原文。
        余弦同分按 ID 排列，重排同分保留召回次序。
        """
        if not query.strip():
            raise ValueError("检索词不能为空")
        with closing(sqlite3.connect(self._database_path)) as connection:
            connection.row_factory = sqlite3.Row
            active_chunks = connection.execute("""
                SELECT chunk_id, text, embedding, embedding_dim, metadata_json, conversation_id
                FROM chunks WHERE deleted = 0 ORDER BY chunk_id
            """).fetchall()
        if not active_chunks:
            return ""

        with self._model_lock:
            if self._embedder is None:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(self._embedding_model_name)
        query_vector = np.asarray(
            self._embedder.encode(
                [query], normalize_embeddings=True, show_progress_bar=False
            ),
            dtype=np.float32,
        )[0]
        if any(chunk["embedding_dim"] != query_vector.size for chunk in active_chunks):
            raise ValueError("查询向量与库内维度不一致，请使用建库时的向量模型")
        stored_vectors = np.stack(
            [
                np.frombuffer(
                    chunk["embedding"], dtype=np.float32, count=chunk["embedding_dim"]
                )
                for chunk in active_chunks
            ]
        )
        unit_query = query_vector / (np.linalg.norm(query_vector) + 1e-12)
        cosine_scores = (stored_vectors @ unit_query) / (
            np.linalg.norm(stored_vectors, axis=1) + 1e-12
        )
        candidates = [
            active_chunks[index]
            for index in np.argsort(-cosine_scores, kind="stable")[:5]
        ]

        with self._model_lock:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder

                self._reranker = CrossEncoder(self._reranker_model_name)
        relevance_scores = np.asarray(
            self._reranker.predict([(query, chunk["text"]) for chunk in candidates])
        ).reshape(len(candidates))
        hits: list[str] = []
        for index in np.argsort(-relevance_scores, kind="stable")[:3]:
            chunk = candidates[index]
            metadata = json.loads(chunk["metadata_json"])
            source_id = metadata.get("source_id") or metadata.get("source") or "未记录"
            header = f"[chunk_id={chunk['chunk_id']} conversation_id={chunk['conversation_id']} source_id={source_id}]"
            text = chunk["text"]
            if not text.startswith("[上下文："):
                # 老库允许直接写入没有前缀的原文；仅为显示补全，不改历史向量。
                timestamp = metadata.get("timestamp_start") or "未记录"
                participants = "、".join(metadata.get("participants") or []) or "未记录"
                topic = metadata.get("intent_tag") or "general"
                text = f"[上下文：时间:{timestamp} 参与者:{participants} 主题:{topic}] {text}"
            hits.append(f"{header}\n{text}")
        return "\n\n".join(hits)

    def apply_rag_ops(
        self,
        action: Literal["Add", "Correct"],
        *,
        content: str,
        thread_id: str,
        source_id: str,
        chunk_ids: list[str] | None = None,
        correct_behavior: Literal["replace", "overwrite"] = "replace",
        turn_id: int | None = None,
        timestamp: str | None = None,
    ) -> list[str]:
        """原样保存带来源的文本，返回与目标顺序对应的片段 ID。

        同一会话、同一来源的 Add 只写一次；修改原文应使用 Correct。replace
        为每个目标产生新 ID，overwrite 保留 ID。不同会话可以修正同一用户的历史。
        有原始发言时间和轮号时保留它们，否则仅标明归档时间；不会整理原文空白或换行。
        一批修正全部成功才可见；目标未知、已退役或并发变动时整批不写。
        已提交操作重放只返回当时的 ID，即使这些 ID 后来已经退役。
        """
        if action not in ("Add", "Correct") or correct_behavior not in (
            "replace",
            "overwrite",
        ):
            raise ValueError(
                "操作须为 Add 或 Correct，修正方式须为 replace 或 overwrite"
            )
        if not content.strip() or not thread_id.strip() or not source_id.strip():
            raise ValueError("记忆原文、会话和来源都不能为空")
        target_ids = list(dict.fromkeys(chunk_ids or []))
        if (action == "Add" and target_ids) or (action == "Correct" and not target_ids):
            raise ValueError("Add 不接收目标片段，Correct 必须指定目标片段")

        # 来源标识一次归档；修正还区分目标集合、方式和正文，允许同一来源的后续修订。
        identity: list[Any] = [action, thread_id, source_id]
        if action == "Correct":
            identity.extend((correct_behavior, sorted(target_ids), content))
        operation_id = hashlib.sha256(
            json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        if action == "Add":
            result_ids = [f"sum_{operation_id}"]
        elif correct_behavior == "overwrite":
            result_ids = target_ids
        else:
            result_ids = [
                ("sum_" if target_id.startswith("sum_") else "chk_")
                + hashlib.sha256(
                    f"{operation_id}:{target_id}".encode("utf-8")
                ).hexdigest()
                for target_id in target_ids
            ]

        with closing(sqlite3.connect(self._database_path)) as connection:
            connection.row_factory = sqlite3.Row
            with connection:
                # 回执与待修正版本取自同一快照；慢速编码期间不持有读锁或写锁。
                connection.execute("BEGIN")
                receipt = connection.execute(
                    "SELECT 1 FROM rag_operations WHERE operation_id = ?",
                    (operation_id,),
                ).fetchone()
                if receipt is not None:
                    return result_ids
                previous_chunks: dict[str, sqlite3.Row] = {}
                if target_ids:
                    placeholders = ",".join(["?"] * len(target_ids))
                    previous_chunks = {
                        row["chunk_id"]: row
                        for row in connection.execute(
                            f"""SELECT chunk_id, metadata_json, conversation_id, turn_start, turn_end
                                FROM chunks WHERE deleted = 0 AND chunk_id IN ({placeholders})""",
                            target_ids,
                        )
                    }
                    missing_ids = [
                        target_id
                        for target_id in target_ids
                        if target_id not in previous_chunks
                    ]
                    if missing_ids:
                        raise ValueError(f"目标片段不存在或已退役：{missing_ids}")

            written_at = datetime.now(timezone.utc).isoformat()
            topic = next(
                (
                    tag
                    for tag, keywords in _TOPIC_KEYWORDS.items()
                    if any(word in content for word in keywords)
                ),
                "general",
            )
            speaker_labels = re.findall(
                rf"^[ \t]*[\[【]?({'|'.join(_SPEAKER_NAMES)})[ \t]*[\]】:：]",
                content,
                flags=re.MULTILINE | re.IGNORECASE | re.ASCII,
            )
            transcript_participants = list(
                dict.fromkeys(_SPEAKER_NAMES[label.lower()] for label in speaker_labels)
            )
            pending_chunks: list[dict[str, Any]] = []
            for position, result_id in enumerate(result_ids):
                previous = previous_chunks[target_ids[position]] if target_ids else None
                metadata = (
                    json.loads(previous["metadata_json"])
                    if previous is not None
                    else {}
                )
                conversation_id = (
                    previous["conversation_id"] if previous is not None else thread_id
                )
                turn_start = (
                    previous["turn_start"] if previous is not None else (turn_id or 0)
                )
                turn_end = previous["turn_end"] if previous is not None else turn_start
                source_time = metadata.get("timestamp_start") or timestamp or written_at
                time_label = metadata.get("time_label") or (
                    "时间"
                    if metadata.get("timestamp_start") or timestamp
                    else "归档时间"
                )
                participants = (
                    transcript_participants or metadata.get("participants") or ["user"]
                )
                original_source = metadata.get(
                    "origin_source_id",
                    metadata.get("source_id") or metadata.get("source"),
                )
                if previous is None:
                    original_source = source_id
                provenance = f"会话:{conversation_id} 来源:{source_id}"
                if thread_id != conversation_id:
                    provenance += f" 来源会话:{thread_id}"
                if original_source and original_source != source_id:
                    provenance += f" 原始来源:{original_source}"
                prefix = f"[上下文：{time_label}:{source_time} 参与者:{'、'.join(participants)} 主题:{topic} {provenance}] "
                retired_metadata = json.dumps(
                    {**metadata, "deleted": True}, ensure_ascii=False
                )
                version = metadata.get("chunk_version", 1) + int(
                    action == "Correct" and correct_behavior == "replace"
                )
                metadata.update(
                    conversation_id=conversation_id,
                    turn_start=turn_start,
                    turn_end=turn_end,
                    timestamp_start=source_time,
                    timestamp_end=metadata.get("timestamp_end") or source_time,
                    time_label=time_label,
                    participants=participants,
                    intent_tag=topic,
                    source=source_id,
                    source_id=source_id,
                    origin_source_id=original_source,
                    source_thread_id=thread_id,
                    updated_at=written_at,
                    chunk_version=version,
                    operation_id=operation_id,
                    deleted=False,
                )
                pending_chunks.append(
                    {
                        "chunk_id": result_id,
                        "text": prefix + content,
                        "conversation_id": conversation_id,
                        "turn_start": turn_start,
                        "turn_end": turn_end,
                        "metadata_json": json.dumps(metadata, ensure_ascii=False),
                        "target_id": previous["chunk_id"]
                        if previous is not None
                        else None,
                        "previous_metadata": previous["metadata_json"]
                        if previous is not None
                        else None,
                        "retired_metadata": retired_metadata,
                    }
                )

            with self._model_lock:
                if self._embedder is None:
                    from sentence_transformers import SentenceTransformer

                    self._embedder = SentenceTransformer(self._embedding_model_name)
            embeddings = np.asarray(
                self._embedder.encode(
                    [chunk["text"] for chunk in pending_chunks],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
            if (
                embeddings.ndim != 2
                or embeddings.shape[0] != len(pending_chunks)
                or not embeddings.shape[1]
                or not np.isfinite(embeddings).all()
            ):
                raise ValueError("每个待写片段须对应一个非空且数值有限的向量")

            with connection:
                connection.execute("BEGIN IMMEDIATE")
                new_receipt = connection.execute(
                    "INSERT INTO rag_operations(operation_id) VALUES (?) ON CONFLICT(operation_id) DO NOTHING",
                    (operation_id,),
                )
                if not new_receipt.rowcount:
                    return result_ids
                stored_dimension = connection.execute(
                    "SELECT embedding_dim FROM chunks WHERE deleted = 0 LIMIT 1"
                ).fetchone()
                if (
                    stored_dimension is not None
                    and stored_dimension["embedding_dim"] != embeddings.shape[1]
                ):
                    raise ValueError("新向量与库内维度不一致，请使用建库时的向量模型")
                for chunk, embedding in zip(pending_chunks, embeddings, strict=True):
                    chunk.update(
                        embedding=embedding.tobytes(), embedding_dim=embedding.size
                    )
                    if action == "Add" or correct_behavior == "replace":
                        connection.execute(
                            """
                            INSERT INTO chunks (chunk_id, text, embedding, embedding_dim, metadata_json,
                                                conversation_id, turn_start, turn_end, deleted)
                            VALUES (:chunk_id, :text, :embedding, :embedding_dim, :metadata_json,
                                    :conversation_id, :turn_start, :turn_end, 0)
                        """,
                            chunk,
                        )
                    if action == "Correct":
                        if correct_behavior == "replace":
                            changed = connection.execute(
                                """
                                UPDATE chunks SET deleted = 1, metadata_json = :retired_metadata
                                WHERE chunk_id = :target_id AND deleted = 0 AND metadata_json = :previous_metadata
                            """,
                                chunk,
                            )
                        else:
                            changed = connection.execute(
                                """
                                UPDATE chunks SET text = :text, embedding = :embedding,
                                                  embedding_dim = :embedding_dim, metadata_json = :metadata_json
                                WHERE chunk_id = :target_id AND deleted = 0 AND metadata_json = :previous_metadata
                            """,
                                chunk,
                            )
                        if changed.rowcount != 1:
                            raise ValueError(
                                f"片段已被并发修正，请重新检索：{chunk['target_id']}"
                            )
        return result_ids
