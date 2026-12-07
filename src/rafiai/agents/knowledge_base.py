"""
Local Knowledge Base & Hybrid Retriever (Level 3: TF-IDF + Local Ollama Embeddings + ML Reranker).

100% Free ($0) and 100% Local:
- Documents stored as local files in `data/knowledge/` (including recursive subfolders, .txt/.md/.pdf/.csv/.json)
- Extracted chunks + float32 embedding vectors stored in SQLite (`data/knowledge.db`)
- Hybrid retrieval combines:
    1. Keyword similarity (scikit-learn TF-IDF cosine similarity)
    2. Semantic similarity (Ollama `nomic-embed-text` embeddings + numpy cosine similarity)
    3. Optional trained local `scikit-learn` ML Reranker learned from 👍/👎 user feedback!
- Gracefully falls back to keyword-only TF-IDF if embeddings are disabled or unavailable.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rafiai.agents.extractor import (
    SUPPORTED_EXTENSIONS,
    TextExtractorAgent,
    read_file_text,
)
from rafiai.agents.local_llm import (
    DEFAULT_EMBED_MODEL,
    LocalEmbeddingBackend,
    LocalLLMError,
    OllamaClient,
)
from rafiai.agents.schemas import ExtractedContext, RetrievedChunk


class RerankerProtocol(Protocol):
    def is_trained(self) -> bool:
        ...

    def score_chunks(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> list[float]:
        ...


def get_default_project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def get_default_knowledge_dir() -> Path:
    knowledge_dir = get_default_project_root() / "data" / "knowledge"
    knowledge_dir.mkdir(parents=True, exist_ok=True)
    return knowledge_dir


def get_default_knowledge_db_path() -> Path:
    data_dir = get_default_project_root() / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "knowledge.db"


def _compute_hash(text: str, embed_model: str) -> str:
    digest = hashlib.sha256()
    digest.update(embed_model.encode("utf-8"))
    digest.update(b"::")
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def _vector_to_blob(vector: list[float]) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def _blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def _sanitize_filename(name: str) -> str:
    # Support optional safe subfolder like "notes/python.md" while preventing traversal
    raw_parts = [p for p in Path(name.replace("\\", "/")).parts if p not in {"", ".", "..", "/"}]
    if not raw_parts:
        return f"note_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.txt"

    filename = raw_parts[-1]
    stem = Path(filename).stem.strip()
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-")
    if not safe_stem:
        safe_stem = f"note_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS or suffix == ".pdf":
        suffix = ".txt"

    safe_dirs = [
        re.sub(r"[^a-zA-Z0-9._-]+", "_", part).strip("._-")
        for part in raw_parts[:-1]
    ]
    safe_dirs = [d for d in safe_dirs if d]
    return "/".join([*safe_dirs, f"{safe_stem}{suffix}"])


class LocalKnowledgeBase:
    """
    Persistent local knowledge store with Hybrid (TF-IDF + Semantic Embeddings + ML Reranker) search.
    """

    def __init__(
        self,
        db_path: Path | str | None = None,
        knowledge_dir: Path | str | None = None,
        extractor: TextExtractorAgent | None = None,
        embedding_client: LocalEmbeddingBackend | None = None,
        use_embeddings: bool = True,
        reranker: RerankerProtocol | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else get_default_knowledge_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.knowledge_dir = (
            Path(knowledge_dir)
            if knowledge_dir is not None
            else get_default_knowledge_dir()
        )
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)

        self.extractor = extractor or TextExtractorAgent()
        self.use_embeddings = use_embeddings
        self.embedding_client: LocalEmbeddingBackend | None = (
            embedding_client
            if embedding_client is not None
            else (OllamaClient(embed_model=DEFAULT_EMBED_MODEL) if use_embeddings else None)
        )
        self.reranker = reranker

        self.initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize_database(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT UNIQUE NOT NULL,
                    content_hash TEXT NOT NULL,
                    cleaned_text TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT UNIQUE NOT NULL,
                    source TEXT NOT NULL,
                    section_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    quote TEXT NOT NULL,
                    facts_json TEXT NOT NULL,
                    embedding_blob BLOB,
                    embed_model TEXT,
                    FOREIGN KEY (source) REFERENCES documents(source) ON DELETE CASCADE
                )
                """
            )

    def _try_embed(self, texts: list[str]) -> tuple[list[list[float]] | None, str | None]:
        if not self.use_embeddings or self.embedding_client is None or not texts:
            return None, None
        try:
            vectors = self.embedding_client.embed(texts)
            if len(vectors) == len(texts):
                return vectors, getattr(self.embedding_client, "embed_model", DEFAULT_EMBED_MODEL)
        except (LocalLLMError, OSError, ValueError):
            return None, None
        return None, None

    def ingest_text(
        self,
        source: str,
        raw_text: str,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        Extracts, embeds (if available), and stores a document in SQLite.
        Skips re-indexing unchanged documents automatically unless `force=True`.
        """
        source_name = source.strip()
        if not source_name:
            raise ValueError("Document source name must not be empty.")

        embed_tag = (
            getattr(self.embedding_client, "embed_model", DEFAULT_EMBED_MODEL)
            if self.use_embeddings and self.embedding_client is not None
            else "none"
        )
        content_hash = _compute_hash(raw_text, embed_tag)

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT content_hash, chunk_count FROM documents WHERE source = ?",
                (source_name,),
            ).fetchone()

            if existing is not None and not force and existing["content_hash"] == content_hash:
                missing_embeddings = 0
                if self.use_embeddings and self.embedding_client is not None:
                    row = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM chunks WHERE source = ? AND embedding_blob IS NULL",
                        (source_name,),
                    ).fetchone()
                    missing_embeddings = int(row["cnt"]) if row else 0

                if missing_embeddings == 0:
                    return {
                        "source": source_name,
                        "status": "unchanged",
                        "chunk_count": int(existing["chunk_count"]),
                        "embeddings_generated": False,
                    }

        extracted = self.extractor.extract(raw_text, source=source_name)
        if not extracted.sections:
            return {
                "source": source_name,
                "status": "skipped_empty",
                "chunk_count": 0,
                "embeddings_generated": False,
            }

        embed_inputs = [
            f"{sec.topic}: {sec.quote}" if sec.topic else sec.quote
            for sec in extracted.sections
        ]
        vectors, used_embed_model = self._try_embed(embed_inputs)

        updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE source = ?", (source_name,))
            conn.execute("DELETE FROM documents WHERE source = ?", (source_name,))
            conn.execute(
                """
                INSERT INTO documents (source, content_hash, cleaned_text, chunk_count, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    source_name,
                    content_hash,
                    extracted.cleaned_text,
                    len(extracted.sections),
                    updated_at,
                ),
            )

            for index, section in enumerate(extracted.sections, start=1):
                section_short = f"S{index}"
                chunk_id = section.id
                blob = _vector_to_blob(vectors[index - 1]) if vectors is not None else None
                conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, source, section_id, topic, quote,
                        facts_json, embedding_blob, embed_model
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        source_name,
                        section_short,
                        section.topic,
                        section.quote,
                        json.dumps(section.facts, ensure_ascii=False),
                        blob,
                        used_embed_model,
                    ),
                )

        return {
            "source": source_name,
            "status": "ingested",
            "chunk_count": len(extracted.sections),
            "embeddings_generated": vectors is not None,
        }

    def save_document_file(self, filename: str, raw_text: str) -> dict[str, Any]:
        """Saves a text snippet as a file inside `data/knowledge/` and ingests it."""
        safe_rel_path = _sanitize_filename(filename)
        target_path = self.knowledge_dir / Path(safe_rel_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(raw_text, encoding="utf-8")
        result = self.ingest_text(safe_rel_path, raw_text, force=True)
        result["file_path"] = str(target_path)
        return result

    def ingest_directory(
        self,
        directory: Path | str | None = None,
        prune_missing: bool = False,
    ) -> dict[str, Any]:
        """
        Recursively syncs all supported files (.txt, .md, .csv, .json, .pdf)
        from `data/knowledge/` (including subfolders) into SQLite.
        """
        target_dir = Path(directory) if directory is not None else self.knowledge_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        files = sorted(
            path
            for path in target_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        ingested: list[str] = []
        unchanged: list[str] = []
        skipped: list[str] = []
        embeddings_used = False

        disk_sources: set[str] = set()
        for file_path in files:
            rel_source = file_path.relative_to(target_dir).as_posix()
            disk_sources.add(rel_source)
            try:
                raw_content = read_file_text(file_path)
            except (OSError, ValueError, ImportError):
                skipped.append(rel_source)
                continue

            res = self.ingest_text(rel_source, raw_content)
            if res["status"] == "ingested":
                ingested.append(rel_source)
                if res["embeddings_generated"]:
                    embeddings_used = True
            elif res["status"] == "unchanged":
                unchanged.append(rel_source)
            else:
                skipped.append(rel_source)

        pruned: list[str] = []
        if prune_missing:
            with self._connect() as conn:
                existing_sources = [
                    row["source"]
                    for row in conn.execute("SELECT source FROM documents").fetchall()
                ]
                for source in existing_sources:
                    if source not in disk_sources:
                        conn.execute("DELETE FROM documents WHERE source = ?", (source,))
                        pruned.append(source)

        stats = self.get_stats()
        return {
            "ingested": ingested,
            "unchanged": unchanged,
            "skipped": skipped,
            "pruned": pruned,
            "embeddings_used": embeddings_used or stats["embedded_chunks"] > 0,
            "total_documents": stats["total_documents"],
            "total_chunks": stats["total_chunks"],
        }

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.source, d.chunk_count, d.updated_at,
                       SUM(CASE WHEN c.embedding_blob IS NOT NULL THEN 1 ELSE 0 END) AS embedded_chunks
                FROM documents d
                LEFT JOIN chunks c ON c.source = d.source
                GROUP BY d.source, d.chunk_count, d.updated_at
                ORDER BY d.source
                """
            ).fetchall()
        return [
            {
                "source": row["source"],
                "chunk_count": int(row["chunk_count"]),
                "embedded_chunks": int(row["embedded_chunks"] or 0),
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def delete_document(self, source: str, delete_file: bool = False) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM documents WHERE source = ?", (source,))
            deleted = cursor.rowcount > 0

        if delete_file:
            candidate = (self.knowledge_dir / Path(source)).resolve()
            root = self.knowledge_dir.resolve()
            if root in candidate.parents and candidate.exists() and candidate.is_file():
                candidate.unlink()

        return deleted

    def get_stats(self) -> dict[str, int]:
        with self._connect() as conn:
            doc_count = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            chunk_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            embedded_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE embedding_blob IS NOT NULL"
                ).fetchone()[0]
            )
        return {
            "total_documents": doc_count,
            "total_chunks": chunk_count,
            "embedded_chunks": embedded_count,
        }

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        semantic_weight: float = 0.65,
        min_score: float = 0.05,
        reranker_weight: float = 0.35,
    ) -> list[RetrievedChunk]:
        """
        Hybrid Retrieval combining:
        - TF-IDF keyword cosine similarity (unigrams + bigrams)
        - Dense semantic cosine similarity (local Ollama `nomic-embed-text` + numpy)
        - Optional trained local `scikit-learn` ML Reranker learned from user feedback

        Falls back automatically to TF-IDF-only if embeddings are unavailable.
        """
        clean_question = question.strip()
        if not clean_question:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, source, section_id, topic, quote, facts_json, embedding_blob
                FROM chunks
                ORDER BY id
                """
            ).fetchall()

        if not rows:
            return []

        corpus = [
            f"{row['topic']} {row['quote']}".strip()
            for row in rows
        ]

        # 1. Keyword TF-IDF scores
        try:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                lowercase=True,
                token_pattern=r"(?u)\b\w+\b",
            )
            corpus_matrix = vectorizer.fit_transform(corpus)
            query_vector = vectorizer.transform([clean_question])
            keyword_scores = cosine_similarity(query_vector, corpus_matrix).flatten()
        except ValueError:
            keyword_scores = np.zeros(len(rows), dtype=np.float32)

        # 2. Semantic embedding scores (local Ollama + numpy)
        semantic_scores = np.zeros(len(rows), dtype=np.float32)
        has_semantic = False

        embedded_indices = [
            idx for idx, row in enumerate(rows) if row["embedding_blob"] is not None
        ]
        if embedded_indices and self.use_embeddings and self.embedding_client is not None:
            q_vectors, _ = self._try_embed([clean_question])
            if q_vectors is not None and len(q_vectors) == 1:
                q_vec = np.asarray(q_vectors[0], dtype=np.float32)
                q_norm = float(np.linalg.norm(q_vec))
                if q_norm > 0.0:
                    q_unit = q_vec / q_norm
                    for idx in embedded_indices:
                        c_vec = _blob_to_vector(rows[idx]["embedding_blob"])
                        if c_vec.shape != q_unit.shape:
                            continue
                        c_norm = float(np.linalg.norm(c_vec))
                        if c_norm > 0.0:
                            sim = float(np.dot(c_vec / c_norm, q_unit))
                            semantic_scores[idx] = max(0.0, min(1.0, sim))
                            has_semantic = True

        # 3. Combine keyword + semantic scores
        candidates: list[RetrievedChunk] = []
        for idx, row in enumerate(rows):
            kw = float(keyword_scores[idx])
            sem = float(semantic_scores[idx])

            if has_semantic and row["embedding_blob"] is not None:
                hybrid = (semantic_weight * sem) + ((1.0 - semantic_weight) * kw)
            else:
                hybrid = kw

            if hybrid < min_score:
                continue

            try:
                facts = json.loads(row["facts_json"])
                if not isinstance(facts, list):
                    facts = [row["quote"]]
            except json.JSONDecodeError:
                facts = [row["quote"]]

            candidates.append(
                RetrievedChunk(
                    chunk_id=row["chunk_id"],
                    source=row["source"],
                    section_id=row["section_id"],
                    quote=row["quote"],
                    facts=[str(f) for f in facts],
                    topic=row["topic"],
                    keyword_score=round(kw, 4),
                    semantic_score=round(sem, 4),
                    hybrid_score=round(hybrid, 4),
                )
            )

        candidates.sort(key=lambda item: item.hybrid_score, reverse=True)

        # 4. Optional ML Reranker learned from 👍/👎 user feedback
        if (
            candidates
            and self.reranker is not None
            and self.reranker.is_trained()
        ):
            pool = candidates[: max(top_k * 3, 12)]
            ml_probs = self.reranker.score_chunks(clean_question, pool)
            reranked: list[RetrievedChunk] = []
            for chunk, prob in zip(pool, ml_probs):
                blended = ((1.0 - reranker_weight) * chunk.hybrid_score) + (reranker_weight * float(prob))
                reranked.append(
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        source=chunk.source,
                        section_id=chunk.section_id,
                        quote=chunk.quote,
                        facts=chunk.facts,
                        topic=chunk.topic,
                        keyword_score=chunk.keyword_score,
                        semantic_score=chunk.semantic_score,
                        hybrid_score=round(blended, 4),
                    )
                )
            reranked.sort(key=lambda item: item.hybrid_score, reverse=True)
            return reranked[: max(1, top_k)]

        return candidates[: max(1, top_k)]

    def build_context(
        self,
        question: str,
        top_k: int = 5,
        semantic_weight: float = 0.65,
        min_score: float = 0.05,
    ) -> tuple[ExtractedContext, list[RetrievedChunk]]:
        """
        Retrieves the top-K hybrid chunks and wraps them into an ExtractedContext
        consumable directly by the Closed-Context Responder and Judge agents.
        """
        chunks = self.retrieve(
            question=question,
            top_k=top_k,
            semantic_weight=semantic_weight,
            min_score=min_score,
        )
        sections = [chunk.to_context_section() for chunk in chunks]
        cleaned_text = "\n".join(section.quote for section in sections)

        has_reranker = self.reranker is not None and self.reranker.is_trained()
        base_mode = (
            "hybrid_tfidf_embeddings"
            if any(chunk.semantic_score > 0 for chunk in chunks)
            else "keyword_tfidf"
        )
        retrieval_mode = f"{base_mode}+ml_reranker" if has_reranker else base_mode

        context = ExtractedContext(
            cleaned_text=cleaned_text,
            sections=sections,
            metadata={
                "section_count": len(sections),
                "retrieval_mode": retrieval_mode,
                "sources": sorted({chunk.source for chunk in chunks}),
                "warnings": [] if sections else ["No matching chunks found in knowledge base."],
            },
        )
        return context, chunks
