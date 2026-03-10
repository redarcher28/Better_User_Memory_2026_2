"""
增量入库：解析/归一化 -> 切分 Chunk -> 上下文前缀摘要 -> Embedding -> 入库（Chroma）

定位：
- 这是“写入侧”的 RAG 向量库构建脚本/模块。
- 读取对话事件（JSONL/JSON）后，生成 ChunkRecord 并 upsert 到向量库服务模块。

默认选型（可替换）：
- embedding: sentence-transformers (shibing624/text2vec-base-chinese)
- vector store: Chroma persistent (see rag_vector_store.py)
"""

from __future__ import annotations

import hashlib
import re
import sys
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from dateutil import parser as dtparser
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from .rag_vector_store import (
    SQLiteVectorStoreService,
    ChunkMetadata,
    ChunkRecord,
    VectorStoreConfig,
    deterministic_chunk_id,
    DEFAULT_VECTOR_STORE_DIR,
)


class MemoryEvent(BaseModel):
    event_id: str
    conversation_id: str
    turn_id: int
    speaker: str  # "user" / "assistant" / etc.
    text: str
    timestamp: str | None = None
    participants: list[str] = Field(default_factory=list)
    locale: str | None = "zh-CN"


class RAGUpdateResult(BaseModel):
    upserted_ids: List[str] = Field(default_factory=list)
    updated_ids: List[str] = Field(default_factory=list)
    deleted_ids: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


@dataclass
class ChunkingConfig:
    max_chars: int = 600
    overlap_chars: int = 80
    chunk_version: int = 1


def normalize_text(text: str) -> str:
    text = text.strip()
    # collapse whitespace
    text = re.sub(r"\s+", " ", text)
    # normalize common punctuation spacing (lightweight)
    text = text.replace(" ,", ",").replace(" .", ".")
    return text


def parse_time(ts: str | None) -> str | None:
    if not ts:
        return None
    try:
        dt = dtparser.parse(ts)
        # ISO format with offset if present
        return dt.isoformat()
    except Exception:
        return ts


def detect_intent_tag(text: str) -> str:
    """
    超轻量意图归类（写入侧用于上下文前缀摘要）：
    后续如果你们有更强的抽取器，可替换为上游传入 intent_tag。
    """
    t = text.lower()
    if any(k in t for k in ["护照", "签证", "证件", "过期", "续签"]):
        return "document_check"
    if any(k in t for k in ["东京", "出国", "机票", "航班", "酒店", "行程", "旅行", "旅游"]):
        return "travel_plan"
    if any(k in t for k in ["转账", "汇款", "付款", "账单", "还款"]):
        return "payment_instruction"
    if any(k in t for k in ["地址", "住址", "电话", "邮箱"]):
        return "profile_update"
    return "general"


def build_context_prefix(
    timestamp_start: str | None,
    participants: list[str],
    intent_tag: str | None,
) -> str:
    parts = []
    if timestamp_start:
        # keep only date for brevity if parseable
        try:
            dt = dtparser.parse(timestamp_start)
            parts.append(dt.strftime("%Y-%m-%d"))
        except Exception:
            parts.append(timestamp_start)
    if participants:
        parts.append("、".join(participants[:3]))
    if intent_tag:
        parts.append(f"主题:{intent_tag}")
    ctx = " ".join([p for p in parts if p])
    if not ctx:
        ctx = "unknown"
    return f"[上下文：{ctx}] "


def group_events_by_conversation(events: Iterable[MemoryEvent]) -> Dict[str, List[MemoryEvent]]:
    grouped: Dict[str, List[MemoryEvent]] = defaultdict(list)
    for e in events:
        grouped[e.conversation_id].append(e)
    for cid in grouped:
        grouped[cid].sort(key=lambda x: x.turn_id)
    return grouped


def chunk_conversation_events(
    events: List[MemoryEvent],
    cfg: ChunkingConfig,
) -> List[Tuple[int, int, str, str | None, str | None, list[str], str]]:
    """
    以 turn 为基本单位拼接，满足 max_chars 时切 chunk。
    返回：turn_start, turn_end, chunk_text, ts_start, ts_end, participants, intent_tag
    """
    chunks: List[Tuple[int, int, str, str | None, str | None, list[str], str]] = []

    # buffer stored as event-aligned lines so overlap won't break turn_range explainability
    buf_lines: List[Tuple[int, str]] = []  # (turn_id, line)
    buf_chars = 0
    ts_start: str | None = None
    last_ts: str | None = None
    participants: list[str] = []
    intent_tags: List[str] = []

    def current_turn_start() -> int:
        return buf_lines[0][0] if buf_lines else (events[0].turn_id if events else 0)

    def current_turn_end() -> int:
        return buf_lines[-1][0] if buf_lines else (events[0].turn_id if events else 0)

    def make_overlap_lines() -> List[Tuple[int, str]]:
        """Keep last lines whose char sum <= overlap_chars."""
        if cfg.overlap_chars <= 0 or not buf_lines:
            return []
        kept: List[Tuple[int, str]] = []
        total = 0
        for turn_id, line in reversed(buf_lines):
            if total + len(line) > cfg.overlap_chars and kept:
                break
            kept.append((turn_id, line))
            total += len(line)
            if total >= cfg.overlap_chars:
                break
        return list(reversed(kept))

    def flush() -> None:
        nonlocal buf_lines, buf_chars, ts_start, participants, intent_tags
        if not buf_lines:
            return
        turn_start = current_turn_start()
        turn_end = current_turn_end()

        raw_text = "\n".join([line for _, line in buf_lines])
        raw_text = normalize_text(raw_text)
        intent = intent_tags[-1] if intent_tags else detect_intent_tag(raw_text)
        chunks.append((turn_start, turn_end, raw_text, ts_start, last_ts, participants, intent))

        # event-aligned overlap
        overlap_lines = make_overlap_lines()
        buf_lines = overlap_lines
        buf_chars = sum(len(line) for _, line in buf_lines)
        intent_tags = []
        participants = []
        # ts_start becomes timestamp of first overlapped line's event; approximate with last_ts if unknown
        # We'll set ts_start on next incoming event if buffer empty; if overlap kept, keep previous ts_start.
        if not buf_lines:
            ts_start = None

    for e in events:
        last_ts = parse_time(e.timestamp)
        if ts_start is None:
            ts_start = last_ts
        if e.participants:
            participants = e.participants
        intent_tags.append(detect_intent_tag(e.text))
        line = f"{e.speaker}: {normalize_text(e.text)}"
        buf_lines.append((e.turn_id, line))
        buf_chars += len(line)
        if buf_chars >= cfg.max_chars:
            flush()

    flush()
    return chunks


def build_chunk_records(
    events: Iterable[MemoryEvent],
    chunk_cfg: ChunkingConfig,
) -> List[ChunkRecord]:
    grouped = group_events_by_conversation(events)
    records: List[ChunkRecord] = []

    for conv_id, conv_events in grouped.items():
        if not conv_events:
            continue
        chunks = chunk_conversation_events(conv_events, cfg=chunk_cfg)
        for turn_start, turn_end, raw_text, ts_start, ts_end, participants, intent_tag in chunks:
            prefix = build_context_prefix(ts_start, participants, intent_tag)
            doc = prefix + raw_text
            cid = deterministic_chunk_id(
                conversation_id=conv_id,
                turn_start=turn_start,
                turn_end=turn_end,
                chunk_version=chunk_cfg.chunk_version,
            )
            meta = ChunkMetadata(
                conversation_id=conv_id,
                turn_start=turn_start,
                turn_end=turn_end,
                timestamp_start=ts_start,
                timestamp_end=ts_end,
                participants=participants,
                intent_tag=intent_tag,
                chunk_version=chunk_cfg.chunk_version,
                deleted=False,
            )
            records.append(ChunkRecord(chunk_id=cid, text=doc, metadata=meta))

    return records


def deterministic_summary_chunk_id(
    conversation_id: str, turn_start: int, turn_end: int, chunk_version: int, source: str = "summary"
) -> str:
    raw = f"{conversation_id}|{turn_start}|{turn_end}|v{chunk_version}|{source}".encode("utf-8")
    return "sum_" + hashlib.sha1(raw).hexdigest()


class EmbeddingService:
    """
    向量化服务：管理embedding模型，提供查询向量化接口
    
    用途：
    - 供记忆查询层调用，将用户查询转换为向量
    - 单例模式，避免重复加载模型
    """
    
    _instance: Optional['EmbeddingService'] = None
    _model: Optional[SentenceTransformer] = None
    _model_name: str = "shibing624/text2vec-base-chinese"
    
    def __init__(self, model_name: str = "shibing624/text2vec-base-chinese"):
        """
        初始化向量化服务
        
        参数:
            model_name: SentenceTransformer模型名称（默认: shibing624/text2vec-base-chinese）
        """
        self.model_name = model_name
        self._load_model()
    
    def _load_model(self) -> None:
        """加载 embedding 模型（懒加载）。支持 HF 镜像与本地路径。"""
        if self._model is None or self._model_name != self.model_name:
            # 若无法直连 Hugging Face，可设置 USE_HF_MIRROR=1 或 HF_ENDPOINT=https://mirrors.tuna.tsinghua.edu.cn/hugging-face
            if os.environ.get("USE_HF_MIRROR", "").lower() in ("1", "true", "yes"):
                os.environ.setdefault("HF_ENDPOINT", "https://mirrors.tuna.tsinghua.edu.cn/hugging-face")
            # 优先使用本地路径，避免联网
            model_path = os.environ.get("EMBED_MODEL_PATH", self.model_name)
            print(f"Loading embedding model: {model_path}...", file=sys.stderr)
            self._model = SentenceTransformer(model_path)
            self._model_name = model_path
            print("Model loaded successfully.", file=sys.stderr)
    

    # 这里用 @classmethod 是为了在不先创建实例的情况下，通过类直接调用 get_instance() 获取单例。
    #      单例的效果
    #   # 第一次调用：创建实例并加载模型
    # service1 = EmbeddingService.get_instance()  # 加载模型
    # # 后续调用：直接返回已有实例，不再加载
    # service2 = EmbeddingService.get_instance()  # 复用 service1
    # assert service1 is service2  # 是同一个对象

    # route: 3-1-1-1 获取单例实例
    @classmethod 
    def get_instance(cls, model_name: str = "shibing624/text2vec-base-chinese") -> 'EmbeddingService':
        """
        获取单例实例（避免重复加载模型）
        
        参数:
            model_name: 模型名称
        
        返回:
            EmbeddingService实例
        """
        if cls._instance is None or cls._instance.model_name != model_name:
            cls._instance = cls(model_name)
        return cls._instance
    
    # route: 5-1 将单个查询字符串向量化的实际实现（供记忆查询层调用）
    def embed_chunk(self, query: str) -> List[float]:
        """
        将单个查询字符串向量化（供记忆查询层调用）
        
        参数:
            query: 用户提示词/查询内容
        
        返回:
            List[float]: 向量表示（已归一化，适合余弦相似度）
        
        示例:
            >>> service = EmbeddingService.get_instance()
            >>> vector = service.embed_chunk("我护照什么时候过期？")
            >>> print(len(vector))  # 512 (shibing624/text2vec-base-chinese的维度)
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        # 使用model.encode进行向量化, 返回embedding: ndarray[_AnyShape, dtype[Any]]
        # 形状（_AnyShape）
        #     输入为 单个句子（如 [query]）：返回形状 (embedding_dim,)，即一维数组
        #     输入为 多个句子：返回形状 (num_sentences, embedding_dim)，即二维数组
        # 数据类型（dtype[Any]）
        #     实际通常是 float32
        #     使用 dtype[Any] 表示类型检查器不假定具体 dtype，保持通用性

        # route: 5-1-1 参数引用， _model为sentence_transformer类
        # embedding 形状为 (1, 512)，即 2D
        embedding = self._model.encode(
            [query],  # encode需要列表输入
            batch_size=1,
            normalize_embeddings=True,  # 归一化（余弦相似度空间）
            show_progress_bar=False
        )
        
        # 返回单个向量（List[float]格式）
        # embedding[0] 得到形状 (512,) 的一维向量, 再转为 List[float] 供后续使用
        # np.asarray() 会把输入转成 NumPy 数组，并可以指定 dtype。
        # 为什么要用 np.asarray？
        #     统一 dtype：encode 可能返回 float32 或 float64，用 dtype=np.float32 保证类型一致。
        #     兼容性：如果 embedding[0] 不是 NumPy 数组（例如是 PyTorch tensor），np.asarray 会先转成 NumPy 数组，再调用 .tolist() 才不会出错。
        #     内存：float32 比 float64 更省内存，对向量检索足够用。
        return np.asarray(embedding[0], dtype=np.float32).tolist()
    
    # route: 3-1-1-2 将记忆内容进行批量向量化（供 write_memory_events、update_rag_vector_store 入库时调用；_model.encode 批处理，归一化后转 List）
    def embed_batch(self, queries: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        批量向量化（性能优化）
        
        参数:
            queries: 查询列表
            batch_size: 批处理大小
        
        返回:
            List[List[float]]: 向量列表
        """
        if not queries:
            return []
        
        embeddings = self._model.encode(
            queries,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(queries) > 64
        )
        
        return np.asarray(embeddings, dtype=np.float32).tolist()

# route: 5 将单个查询字符串向量化（模块级便捷函数，供外部如 RAG_query 调用）
def embed_chunk(query: str) -> List[float]:
    """
    将单个查询字符串向量化（模块级便捷函数，供外部如 RAG_query 调用）。

    参数:
        query: 用户提示词/查询内容

    返回:
        List[float]: 向量表示（已归一化，适合余弦相似度）
    """
    # route: 5-1 
    return EmbeddingService.get_instance().embed_chunk(query)


def _build_summary_record(
    concluded_content: str,
    *,
    conversation_id: str,
    turn_id: int,
    speaker: str,
    timestamp: str,
    chunk_version: int,
    source: str | None,
) -> ChunkRecord:
    normalized = normalize_text(concluded_content)
    participants = [speaker] if speaker else []
    intent = detect_intent_tag(normalized)
    prefix = build_context_prefix(timestamp, participants, intent)
    text = prefix + normalized

    if source == "summary":
        chunk_id = deterministic_summary_chunk_id(
            conversation_id=conversation_id,
            turn_start=turn_id,
            turn_end=turn_id,
            chunk_version=chunk_version,
            source=source,
        )
    else:
        chunk_id = deterministic_chunk_id(
            conversation_id=conversation_id,
            turn_start=turn_id,
            turn_end=turn_id,
            chunk_version=chunk_version,
        )

    meta = ChunkMetadata(
        conversation_id=conversation_id,
        turn_start=turn_id,
        turn_end=turn_id,
        timestamp_start=parse_time(timestamp),
        timestamp_end=parse_time(timestamp),
        participants=participants,
        intent_tag=intent,
        source=source,
        chunk_version=chunk_version,
        deleted=False,
    )
    return ChunkRecord(chunk_id=chunk_id, text=text, metadata=meta)


def write_memory_events(
    events: Iterable[MemoryEvent | Dict[str, Any]],
    *,
    persist_dir: str = DEFAULT_VECTOR_STORE_DIR,
    embed_model: str = "shibing624/text2vec-base-chinese",
    chunk_cfg: Optional[ChunkingConfig] = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Tool入口：将 MemoryEvent 列表增量写入向量库。

    - 输入：MemoryEvent 或 dict（会自动转换）
    - 输出：写入结果（records/upserted/errors）
    """
    normalized: List[MemoryEvent] = []
    for e in events:
        if isinstance(e, MemoryEvent):
            normalized.append(e)
        elif isinstance(e, dict):
            normalized.append(MemoryEvent(**e))
        else:
            raise TypeError(f"Unsupported event type: {type(e)}")

    if not normalized:
        return {"records": 0, "upserted": 0, "errors": []}

    cfg = chunk_cfg or ChunkingConfig()
    records = build_chunk_records(normalized, chunk_cfg=cfg)

    service = EmbeddingService.get_instance(embed_model)
    embeddings = service.embed_batch([r.text for r in records], batch_size=batch_size)

    svc = SQLiteVectorStoreService(VectorStoreConfig(persist_dir=persist_dir))
    res = svc.upsert_records(records, embeddings=embeddings)
    return {"records": len(records), **res}

# route: 3-1-1 将总结后的对话内容存入RAG向量库(不存储ReAct的思考过程)
def update_rag_vector_store(
    action: str,
    concluded_content: str,
    *,
    chunk_ids: List[str] | None = None,
    conversation_id: str | None = None,
    turn_id: int | None = None,
    speaker: str | None = None,
    timestamp: str | None = None,
    correct_behavior: str = "replace",
    source: str | None = None,
    persist_dir: str = DEFAULT_VECTOR_STORE_DIR,
    embed_model: str = "shibing624/text2vec-base-chinese",
) -> RAGUpdateResult:
    """
    Tool入口：新增/修正 RAG 向量库中的 summary chunk。
    """
    result = RAGUpdateResult()
    action = action.strip()
    if action not in {"Add", "Correct"}:
        raise ValueError("action must be 'Add' or 'Correct'")

    if not concluded_content or not concluded_content.strip():
        raise ValueError("concluded_content cannot be empty")

    svc = SQLiteVectorStoreService(VectorStoreConfig(persist_dir=persist_dir))
    # route: 3-1-1-1
    embed_service = EmbeddingService.get_instance(embed_model)

    if action == "Add":
        if chunk_ids is not None:
            raise ValueError("chunk_ids must be None when action is 'Add'")
        if conversation_id is None or turn_id is None or speaker is None or timestamp is None:
            raise ValueError("Add requires conversation_id, turn_id, speaker, timestamp")

        # record：将 concluded_content 转为 ChunkRecord（含上下文前缀、metadata、chunk_id），供后续入库
        record = _build_summary_record(
            concluded_content,
            conversation_id=conversation_id,
            turn_id=int(turn_id),
            speaker=speaker,
            timestamp=timestamp,
            chunk_version=1,
            source=source or "summary",
        )
        # route: 3-1-1-2
        embeddings = embed_service.embed_batch([record.text], batch_size=1)
        # route: 3-1-1-3
        res = svc.upsert_records([record], embeddings=embeddings)


        if res.get("errors"):
            result.errors.extend([str(e) for e in res.get("errors", [])])
        else:
            result.upserted_ids.append(record.chunk_id)
        return result

    # Correct
    if not chunk_ids:
        raise ValueError("Correct requires chunk_ids")
    if correct_behavior not in {"overwrite", "replace"}:
        raise ValueError("correct_behavior must be 'overwrite' or 'replace'")

    # route: 3-1-1-4
    existing = svc.fetch_records_by_chunk_ids(chunk_ids)
    existing_map = {r.chunk_id: r for r in existing}

    missing = [cid for cid in chunk_ids if cid not in existing_map]
    if missing:
        result.errors.append(f"chunk_ids not found: {missing}")

    updated_records: List[ChunkRecord] = []
    new_records: List[ChunkRecord] = []
    delete_ids: List[str] = []

    for cid in chunk_ids:
        record = existing_map.get(cid)
        if record is None:
            continue
        meta = record.metadata
        normalized = normalize_text(concluded_content)
        participants = [speaker] if speaker else meta.participants
        intent = detect_intent_tag(normalized)
        prefix = build_context_prefix(timestamp or meta.timestamp_start, participants, intent)
        text = prefix + normalized

        if correct_behavior == "overwrite":
            meta.timestamp_start = parse_time(timestamp) if timestamp else meta.timestamp_start
            meta.timestamp_end = parse_time(timestamp) if timestamp else meta.timestamp_end
            meta.participants = participants
            meta.intent_tag = intent
            if source is not None:
                meta.source = source
            meta.deleted = False
            updated_records.append(ChunkRecord(chunk_id=cid, text=text, metadata=meta))
        else:
            delete_ids.append(cid)
            new_version = int(meta.chunk_version) + 1
            new_source = source if source is not None else meta.source
            if new_source == "summary":
                new_chunk_id = deterministic_summary_chunk_id(
                    conversation_id=meta.conversation_id,
                    turn_start=meta.turn_start,
                    turn_end=meta.turn_end,
                    chunk_version=new_version,
                    source=new_source,
                )
            else:
                new_chunk_id = deterministic_chunk_id(
                    conversation_id=meta.conversation_id,
                    turn_start=meta.turn_start,
                    turn_end=meta.turn_end,
                    chunk_version=new_version,
                )
            new_meta = ChunkMetadata(
                conversation_id=meta.conversation_id,
                turn_start=meta.turn_start,
                turn_end=meta.turn_end,
                timestamp_start=parse_time(timestamp) if timestamp else meta.timestamp_start,
                timestamp_end=parse_time(timestamp) if timestamp else meta.timestamp_end,
                participants=participants,
                intent_tag=intent,
                source=new_source,
                chunk_version=new_version,
                deleted=False,
            )
            new_records.append(ChunkRecord(chunk_id=new_chunk_id, text=text, metadata=new_meta))

    if delete_ids:
        # route: 3-1-1-5
        svc.logical_delete_by_chunk_ids(delete_ids)
        result.deleted_ids.extend(delete_ids)

    if updated_records:
        # route: 3-1-1-2
        embeddings = embed_service.embed_batch([r.text for r in updated_records])
        # route: 3-1-1-3
        res = svc.upsert_records(updated_records, embeddings=embeddings)
        if res.get("errors"):
            result.errors.extend([str(e) for e in res.get("errors", [])])
        else:
            result.updated_ids.extend([r.chunk_id for r in updated_records])

    if new_records:
        # route: 3-1-1-2
        embeddings = embed_service.embed_batch([r.text for r in new_records])
        # route: 3-1-1-3
        res = svc.upsert_records(new_records, embeddings=embeddings)
        if res.get("errors"):
            result.errors.extend([str(e) for e in res.get("errors", [])])
        else:
            result.upserted_ids.extend([r.chunk_id for r in new_records])

    return result


