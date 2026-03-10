"""
向量库服务模块（构建 + 维护 + 检索接口）

默认实现：SQLite（本地磁盘持久化）+ Numpy（余弦相似度 TopK）

说明（为什么不用 Chroma）：
- Windows + Python 3.13 常见缺少 chroma-hnswlib 预编译轮子，pip 会要求本机 MSVC 编译工具。
- 为了“开箱即用”，这里选用零编译依赖的 SQLite 方案；后续要切换到 Chroma/Milvus 只需替换这一层。

对外能力：
  - upsert_records：写入/更新 chunk（embedding 由上游提供）
  - similarity_search：RAG 检索连接点（query_embedding + filters -> hits）
  - logical_delete：按 chunk_id 或 conversation_id 逻辑删除（deleted=true）
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    conversation_id: str
    turn_start: int
    turn_end: int
    timestamp_start: str | None = None
    timestamp_end: str | None = None
    participants: list[str] = Field(default_factory=list)
    intent_tag: str | None = None
    source: str | None = None
    chunk_version: int = 1
    deleted: bool = False


class ChunkRecord(BaseModel):
    chunk_id: str
    text: str
    metadata: ChunkMetadata


class SearchHit(BaseModel):
    chunk_id: str
    score: float
    text: str
    metadata: Dict[str, Any]


def deterministic_chunk_id(
    conversation_id: str, turn_start: int, turn_end: int, chunk_version: int
) -> str:
    raw = f"{conversation_id}|{turn_start}|{turn_end}|v{chunk_version}".encode("utf-8")
    return "chk_" + hashlib.sha1(raw).hexdigest()  # short enough, deterministic


def _default_persist_dir() -> str:
    root = Path(__file__).resolve().parents[1]
    return str(root / ".vector_store")


DEFAULT_VECTOR_STORE_DIR = _default_persist_dir()


@dataclass
class VectorStoreConfig:
    persist_dir: str = field(default_factory=_default_persist_dir)
    db_file: str = "vector_store.sqlite3"


class SQLiteVectorStoreService:
    def __init__(self, config: VectorStoreConfig):
        self.config = config
        persist = Path(self.config.persist_dir)
        persist.mkdir(parents=True, exist_ok=True)
        self._db_path = persist / self.config.db_file

        # route: 6-1 
        # connect()返回一个sqlite3.Connection 实例
        self._conn = sqlite3.connect(str(self._db_path))
        # WAL：写前日志，支持读写并发，提高写入性能
        self._conn.execute("PRAGMA journal_mode=WAL;")
        # synchronous=NORMAL：在保证数据安全的前提下，减少磁盘同步次数，提升性能
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
              chunk_id TEXT PRIMARY KEY,
              text TEXT NOT NULL,
              embedding BLOB NOT NULL,
              embedding_dim INTEGER NOT NULL,
              metadata_json TEXT NOT NULL,
              conversation_id TEXT NOT NULL,
              turn_start INTEGER NOT NULL,
              turn_end INTEGER NOT NULL,
              deleted INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_conv_deleted ON chunks(conversation_id, deleted);"
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_deleted ON chunks(deleted);")
        self._conn.commit()

    # route: 3-1-1-3 将 ChunkRecord 与 embedding 写入 SQLite chunks 表（INSERT OR REPLACE）
    def upsert_records(
        self,
        records: List[ChunkRecord],
        embeddings: Optional[List[List[float]]] = None,
    ) -> Dict[str, Any]:
        if embeddings is None:
            raise ValueError("SQLiteVectorStoreService requires embeddings to upsert_records")
        if len(embeddings) != len(records):
            raise ValueError("embeddings length must match records length")

        cur = self._conn.cursor()
        for r, e in zip(records, embeddings):
            vec = np.asarray(e, dtype=np.float32)
            meta = r.metadata.model_dump()
            deleted = 1 if meta.get("deleted") else 0
            cur.execute(
                """
                INSERT OR REPLACE INTO chunks
                (chunk_id, text, embedding, embedding_dim, metadata_json, conversation_id, turn_start, turn_end, deleted)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    r.chunk_id,
                    r.text,
                    vec.tobytes(),
                    int(vec.shape[0]),
                    json.dumps(meta, ensure_ascii=False),
                    meta["conversation_id"],
                    int(meta["turn_start"]),
                    int(meta["turn_end"]),
                    deleted,
                ),
            )
        self._conn.commit()
        return {"upserted": len(records), "errors": []}
    # route: 6 RAG 检索的余弦相似度比对环节：
    # 按 query_embedding 做余弦相似度 TopK 检索，支持 deleted/conversation_id 过滤
    def similarity_search(
        self,
        query_text: str,
        top_k: int = 6,
        filters: Optional[Dict[str, Any]] = None,
        query_embedding: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """
        向量相似度检索（余弦相似度 TopK）

        从 chunks 表中按 query_embedding 与已存 embedding 计算余弦相似度，
        返回得分最高的 top_k 条记录。query_embedding 需与入库时使用的 embedding 模型一致。

        参数:
            query_text: 原始查询文本（透传，便于上层日志/调试）
            top_k: 返回的最大命中数，默认 6

            filters: 过滤条件，支持 deleted、conversation_id
                "deleted":
                    deleted=False（默认）：WHERE deleted = 0 → 只返回未删除的 chunk（正常检索）
                    deleted=True：WHERE deleted = 1 → 只返回已删除的 chunk（如审计、恢复）
                "conversation_id":
                    未传：不追加 conversation_id 条件 → 在所有会话中检索
                    传入：WHERE ... AND conversation_id = ? → 只在指定会话中检索

            query_embedding: 查询向量（由上游 embed_chunk 等提供，需与入库模型一致）

        返回:
            Dict: 含 query_text、top_k、filters、hits（SearchHit 列表的 model_dump）

        示例:
            >>> hits = svc.similarity_search("护照过期", top_k=3, query_embedding=vec)
            >>> hits["hits"][0]["score"]  # 余弦相似度，[-1, 1]
        """
        # 解析 filters，决定是否只查已删除记录及会话范围
        where = filters or {}
        deleted = bool(where.get("deleted", False))
        conversation_id = where.get("conversation_id")

        if query_embedding is None:
            raise ValueError("similarity_search requires query_embedding in this implementation")

        # 查询向量归一化（余弦相似度 = 归一化向量的点积）
        q = np.asarray(query_embedding, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-12)

        # 构建 SQL，按 deleted/conversation_id 过滤
        # 说明：本实现中 SQLite 即向量库，embedding 存于 chunks.embedding(BLOB)。
        # 查 SQL = 查向量库：先取数据+过滤，后续由 NumPy 做余弦相似度计算。
        sql = "SELECT chunk_id, text, embedding, embedding_dim, metadata_json FROM chunks WHERE deleted = ?"
        # params 是参数化查询里传给 SQL 的占位符值列表，会按顺序替换 SQL 中的 ?。
        # 占位符和参数一一对应
        # SQL 里 ? 的顺序必须和 params 中元素的顺序一致：
            # SQL 片段	                   占位符	     对应参数
            # WHERE deleted = ?	          第 1 个 ?	    params[0] = 1 if deleted else 0
            # AND conversation_id = ?	  第 2 个 ?	    params[1] = conversation_id
        # 所以先初始化 params = [1 if deleted else 0]，再在有 conversation_id 时 params.append(conversation_id)，保证顺序正确。
        params: List[Any] = [1 if deleted else 0]
        if conversation_id:
            sql += " AND conversation_id = ?"
            params.append(conversation_id)

        # route: 6-1  参数引用，_conn 是 SQLite 数据库连接对象，用来和 SQLite 数据库交互。
       # 执行带参数的 SQL 查询，并把所有结果行一次性取回，存到 rows 里。
        rows = self._conn.execute(sql, params).fetchall()
        if not rows:
            return {"query_text": query_text, "top_k": top_k, "filters": where, "hits": []}

    
        # rows = [
        #     (chunk_id, text, embedding_blob, embedding_dim, metadata_json),  # 第 1 行
        #     (chunk_id, text, embedding_blob, embedding_dim, metadata_json),  # 第 2 行
        #     ...
        # ]
        # rows[0]       # 第一行：(chunk_id, text, blob, dim, meta_json)
        # rows[0][0]    # chunk_id，如 "chk_abc123"
        # rows[0][1]    # text，如 "我护照2026年过期"
        # rows[0][2]    # embedding BLOB（bytes）
        # rows[0][3]    # embedding_dim，如 512
        # rows[0][4]    # metadata_json，如 '{"conversation_id":"conv1",...}'

        # 判断查询向量q是否跟向量库中的向量维数一致
        expected_dim = int(rows[0][3])  # embedding_dim
        if int(q.shape[0]) != expected_dim:
            raise ValueError(
                f"query_embedding dim mismatch: got {int(q.shape[0])}, expected {expected_dim}. "
                "Use the same embedding model as ingestion."
            )

        # 从 BLOB 反序列化 embedding，逐条 L2 归一化

        # BLOB 是数据库里用来存二进制数据的一种列类型，不解析为文本，而是按原始字节保存。
        # 入库：vec.tobytes() 把 float32 向量转成 bytes，存进 embedding 列
        # 出库：np.frombuffer(blob, dtype=np.float32) 把 bytes 还原成向量

        # 反序列化：将二进制 BLOB 还原为 NumPy 向量。入库时 vec.tobytes() 序列化，此处 np.frombuffer 按 float32 解析。
        # L2 归一化：v / ||v||，使向量模长为 1，落在单位超球面上。目的：余弦相似度 = 归一化向量的点积，便于后续 M @ q 直接得相似度。

        # 将用过滤命令从数据库中筛选出的向量集从rows中解包放入一堆列表中
        ids: List[str] = []           # chunk 唯一标识，与 rows 标识一致
        texts: List[str] = []          # chunk 文本内容
        metas: List[Dict[str, Any]] = []  # chunk 元数据（conversation_id、turn_start 等）
        vecs: List[np.ndarray] = []    # chunk 的 embedding 向量集（已 L2 归一化），用于 M @ q 求相似度

        # 每个chunk字符串对应一个v
        for chunk_id, text, blob, dim, meta_json in rows:
            v = np.frombuffer(blob, dtype=np.float32, count=int(dim))  # 将二进制 BLOB 还原为 NumPy 向量
            # 余弦相似度仅就方向而言进行比较而忽略模长
            v = v / (np.linalg.norm(v) + 1e-12)  # L2 归一化，1e-12 防除零
            ids.append(chunk_id)
            texts.append(text)
            metas.append(json.loads(meta_json))
            vecs.append(v)


        # 使用已经归一化的query向量q与chunk对应的向量集去求解余弦相似度并得出前 k 结果：
        # 1) np.stack(vecs, axis=0)：将 N 个向量沿 axis=0 堆叠成矩阵 M，形状 (N, dim)
        # 2) M @ q：矩阵乘向量，M 每行与 q 做点积，得到 N 个相似度 scores。因 M、q 已 L2 归一化，点积即余弦相似度 cosθ
        # 3) np.argsort(-scores)：按 scores 降序排列，返回索引。取 [:top_k] 即前 k 个最相似 chunk 的下标
            # 显然， 余弦相似度越小向量越相似，所以要降序排列
        M = np.stack(vecs, axis=0)  # (N, dim)
        scores = M @ q  # (N,), 内容为余弦相似度
        top_idx = np.argsort(-scores)[:top_k]

        hits: List[SearchHit] = []
        for i in top_idx:
            ii = int(i)
            hits.append(
                # REVIEW: SearchHit， 一个基于pydantic的数据类，总体为RAG搜索得到的各种结果
                SearchHit(
                    chunk_id=ids[ii],
                    score=float(scores[ii]),
                    text=texts[ii],
                    metadata=metas[ii],
                )
            )

        return {
            "query_text": query_text,
            "top_k": top_k,
            "filters": where,
            "hits": [h.model_dump() for h in hits],
        }

    # route: 3-1-1-4 按 chunk_ids 从 chunks 表查询 ChunkRecord 列表（Correct 时定位待修改 chunk）
    def fetch_records_by_chunk_ids(self, chunk_ids: List[str]) -> List[ChunkRecord]:
        if not chunk_ids:
            return []
        placeholders = ",".join(["?"] * len(chunk_ids))
        sql = (
            "SELECT chunk_id, text, metadata_json FROM chunks "
            f"WHERE chunk_id IN ({placeholders})"
        )
        rows = self._conn.execute(sql, chunk_ids).fetchall()
        records: List[ChunkRecord] = []
        for chunk_id, text, meta_json in rows:
            meta = json.loads(meta_json)
            records.append(ChunkRecord(chunk_id=chunk_id, text=text, metadata=ChunkMetadata(**meta)))
        return records

    # route: 3-1-1-5 按 chunk_ids 逻辑删除（SET deleted=1，Correct replace 时删旧写新）
    def logical_delete_by_chunk_ids(self, chunk_ids: List[str]) -> Dict[str, Any]:
        if not chunk_ids:
            return {"deleted": 0, "errors": []}
        cur = self._conn.cursor()
        cur.executemany(
            "UPDATE chunks SET deleted = 1 WHERE chunk_id = ?",
            [(cid,) for cid in chunk_ids],
        )
        self._conn.commit()
        return {"deleted": len(chunk_ids), "errors": []}

    def logical_delete_by_conversation_id(self, conversation_id: str) -> Dict[str, Any]:
        cur = self._conn.cursor()
        cur.execute("UPDATE chunks SET deleted = 1 WHERE conversation_id = ?", (conversation_id,))
        self._conn.commit()
        return {"deleted": cur.rowcount if cur.rowcount != -1 else 0, "errors": []}


def _demo() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    svc = SQLiteVectorStoreService(VectorStoreConfig(persist_dir=".vector_store_demo"))
    record = ChunkRecord(
        chunk_id=deterministic_chunk_id("conv1", 1, 1, 1),
        text="[上下文：demo] 我护照 2026-10-10 过期。",
        metadata=ChunkMetadata(
            conversation_id="conv1",
            turn_start=1,
            turn_end=1,
            participants=["用户"],
            intent_tag="profile_update",
            chunk_version=1,
            deleted=False,
        ),
    )
    svc.upsert_records([record], embeddings=[[0.0, 1.0, 0.0]])  # demo only
    print(json.dumps({"ok": True}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _demo()

