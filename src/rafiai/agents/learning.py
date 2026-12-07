"""
Local Machine Learning Feedback Loop & Knowledge Growth (100% Free & Local).

Provides:
1. QALearningStore (`data/qa_feedback.db`):
   - Logs Q&A interactions and 👍/👎 user feedback
   - Automatically tracks unanswered questions in `knowledge_gaps`
   - Lets users teach new verified facts directly into `data/knowledge/learned_knowledge.md`
     with instant re-indexing & local embeddings
   - Exports approved Q&A pairs as local JSONL for future fine-tuning
2. RetrievalReranker (`models/reranker_model.joblib`):
   - Real local `scikit-learn` Logistic Regression model trained on retrieval features
     collected from 👍/👎 user feedback to continuously improve Hybrid Search ranking!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rafiai.agents.knowledge_base import LocalKnowledgeBase, get_default_project_root
from rafiai.agents.schemas import RetrievedChunk, WorkflowState


LEARNED_KNOWLEDGE_FILENAME = "learned_knowledge.md"


def get_default_qa_feedback_db_path() -> Path:
    data_dir = get_default_project_root() / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "qa_feedback.db"


def get_default_reranker_model_path() -> Path:
    models_dir = get_default_project_root() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir / "reranker_model.joblib"


def _content_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) >= 3}


def extract_chunk_features(question: str, chunk: RetrievedChunk) -> list[float]:
    """
    Extracts 5 interpretable ML features for a (question, chunk) pair:
    [semantic_score, keyword_score, word_overlap, topic_overlap, norm_length]
    """
    q_tokens = _content_tokens(question)
    quote_tokens = _content_tokens(chunk.quote)
    topic_tokens = _content_tokens(chunk.topic)

    if q_tokens:
        word_overlap = len(q_tokens & quote_tokens) / len(q_tokens)
        topic_overlap = len(q_tokens & topic_tokens) / len(q_tokens)
    else:
        word_overlap = 0.0
        topic_overlap = 0.0

    norm_length = min(len(chunk.quote) / 400.0, 1.0)

    return [
        float(chunk.semantic_score),
        float(chunk.keyword_score),
        round(float(word_overlap), 4),
        round(float(topic_overlap), 4),
        round(float(norm_length), 4),
    ]


class RetrievalReranker:
    """
    Local `scikit-learn` ML Reranker trained from user 👍/👎 Q&A feedback.
    100% free, runs in milliseconds on CPU, persisted locally via joblib.
    """

    def __init__(self, model_path: Path | str | None = None) -> None:
        self.model_path = (
            Path(model_path) if model_path is not None else get_default_reranker_model_path()
        )
        self.pipeline: Pipeline | None = None
        self.metadata: dict[str, Any] = {}
        self.load()

    def is_trained(self) -> bool:
        return self.pipeline is not None

    def load(self) -> bool:
        if not self.model_path.exists():
            self.pipeline = None
            self.metadata = {}
            return False
        payload = joblib.load(self.model_path)
        self.pipeline = payload.get("pipeline")
        self.metadata = payload.get("metadata", {})
        return self.pipeline is not None

    def save(self) -> None:
        if self.pipeline is None:
            raise ValueError("Cannot save an untrained RetrievalReranker.")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "metadata": self.metadata,
            },
            self.model_path,
        )

    def train(self, feature_rows: list[list[float]], labels: list[int]) -> dict[str, Any]:
        """
        Trains a local Logistic Regression reranker from labeled retrieval rows.
        Requires at least 6 examples containing both positive (1) and negative (0) classes.
        """
        if len(feature_rows) < 6 or len(set(labels)) < 2:
            return {
                "trained": False,
                "sample_count": len(feature_rows),
                "positive_count": sum(1 for y in labels if y == 1),
                "negative_count": sum(1 for y in labels if y == 0),
                "message": (
                    "Need at least 6 labeled retrieval examples containing both helpful (1) "
                    "and non-helpful (0) chunks. Give 👍/👎 feedback on a few answers first."
                ),
            }

        X = np.asarray(feature_rows, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])

        cv_f1: float | None = None
        pos_count = int(np.sum(y == 1))
        neg_count = int(np.sum(y == 0))
        min_class = min(pos_count, neg_count)
        if min_class >= 3:
            cv = StratifiedKFold(n_splits=min(5, min_class), shuffle=True, random_state=42)
            scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")
            cv_f1 = round(float(np.mean(scores)), 4)

        pipeline.fit(X, y)
        train_acc = round(float(accuracy_score(y, pipeline.predict(X))), 4)

        self.pipeline = pipeline
        self.metadata = {
            "sample_count": int(len(y)),
            "positive_count": pos_count,
            "negative_count": neg_count,
            "training_accuracy": train_acc,
            "cv_f1": cv_f1,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.save()

        return {
            "trained": True,
            **self.metadata,
            "message": "Local ML Reranker trained and saved successfully.",
        }

    def score_chunks(self, question: str, chunks: list[RetrievedChunk]) -> list[float]:
        """Returns P(relevant=1) for each chunk using the trained local ML model."""
        if self.pipeline is None or not chunks:
            return [chunk.hybrid_score for chunk in chunks]

        X = np.asarray(
            [extract_chunk_features(question, chunk) for chunk in chunks],
            dtype=np.float64,
        )
        classes = list(self.pipeline.classes_)
        pos_idx = classes.index(1) if 1 in classes else -1
        probs = self.pipeline.predict_proba(X)[:, pos_idx]
        return [round(float(p), 4) for p in probs]


class QALearningStore:
    """
    SQLite-backed learning store tracking Q&A interactions, user 👍/👎 feedback,
    knowledge gaps (unanswered questions), taught facts, and ML reranker training data.
    """

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else get_default_qa_feedback_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def initialize_database(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS qa_interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    rewritten_question TEXT,
                    answer TEXT NOT NULL,
                    answered INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    judge_verdict TEXT,
                    citations_json TEXT NOT NULL,
                    rating INTEGER,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS retrieval_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    interaction_id INTEGER NOT NULL,
                    chunk_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    quote TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    semantic_score REAL NOT NULL,
                    keyword_score REAL NOT NULL,
                    word_overlap REAL NOT NULL,
                    topic_overlap REAL NOT NULL,
                    norm_length REAL NOT NULL,
                    was_cited INTEGER NOT NULL,
                    label INTEGER,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (interaction_id) REFERENCES qa_interactions(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS knowledge_gaps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    resolved_fact TEXT,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                )
                """
            )

    def record_interaction(
        self,
        state: WorkflowState,
        rewritten_question: str | None = None,
    ) -> int:
        """
        Records a completed workflow run and logs unanswered questions into `knowledge_gaps`.
        Returns the new interaction_id so the user can rate it with 👍/👎.
        """
        final = state.final_output
        answer = final.answer if final else ""
        answered = int(bool(final and final.answered))
        citations = [c.to_dict() for c in final.citations] if final else []
        cited_ids = {c.section_id for c in final.citations} if final else set()
        verdict = state.judge_result.verdict if state.judge_result else None
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        query_for_features = (rewritten_question or state.question).strip()

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO qa_interactions (
                    question, rewritten_question, answer, answered, status,
                    judge_verdict, citations_json, rating, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    state.question,
                    rewritten_question,
                    answer,
                    answered,
                    state.status,
                    verdict,
                    json.dumps(citations, ensure_ascii=False),
                    now,
                ),
            )
            interaction_id = int(cursor.lastrowid)

            for chunk in state.retrieved_chunks:
                feats = extract_chunk_features(query_for_features, chunk)
                was_cited = int(chunk.chunk_id in cited_ids)
                conn.execute(
                    """
                    INSERT INTO retrieval_feedback (
                        interaction_id, chunk_id, source, quote, topic,
                        semantic_score, keyword_score, word_overlap, topic_overlap,
                        norm_length, was_cited, label, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        interaction_id,
                        chunk.chunk_id,
                        chunk.source,
                        chunk.quote,
                        chunk.topic,
                        feats[0],
                        feats[1],
                        feats[2],
                        feats[3],
                        feats[4],
                        was_cited,
                        now,
                    ),
                )

            # Log unanswered question as an open knowledge gap (avoiding duplicates)
            if not answered and state.question.strip():
                existing_gap = conn.execute(
                    """
                    SELECT id FROM knowledge_gaps
                    WHERE LOWER(TRIM(question)) = LOWER(TRIM(?)) AND status = 'open'
                    """,
                    (state.question,),
                ).fetchone()
                if existing_gap is None:
                    conn.execute(
                        """
                        INSERT INTO knowledge_gaps (question, status, created_at)
                        VALUES (?, 'open', ?)
                        """,
                        (state.question.strip(), now),
                    )

        return interaction_id

    def submit_feedback(self, interaction_id: int, is_helpful: bool) -> dict[str, Any]:
        """
        Records 👍 (is_helpful=True) or 👎 (is_helpful=False) for an interaction and
        labels its retrieval_feedback feature rows for local ML Reranker training.
        """
        rating = 1 if is_helpful else 0
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, answered FROM qa_interactions WHERE id = ?",
                (interaction_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Interaction {interaction_id} not found.")

            conn.execute(
                "UPDATE qa_interactions SET rating = ? WHERE id = ?",
                (rating, interaction_id),
            )

            if is_helpful:
                # Cited chunks are positive examples (1); uncited retrieved distractors are negative (0)
                conn.execute(
                    """
                    UPDATE retrieval_feedback
                    SET label = CASE WHEN was_cited = 1 THEN 1 ELSE 0 END
                    WHERE interaction_id = ?
                    """,
                    (interaction_id,),
                )
            else:
                # Unhelpful answer -> mark retrieved chunks as negative (0)
                conn.execute(
                    """
                    UPDATE retrieval_feedback
                    SET label = 0
                    WHERE interaction_id = ?
                    """,
                    (interaction_id,),
                )

            labeled_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM retrieval_feedback WHERE label IS NOT NULL"
                ).fetchone()[0]
            )

        return {
            "interaction_id": interaction_id,
            "rating": rating,
            "total_labeled_ml_rows": labeled_count,
        }

    def teach_fact(
        self,
        topic_or_question: str,
        fact_text: str,
        knowledge_base: LocalKnowledgeBase,
        gap_id: int | None = None,
    ) -> dict[str, Any]:
        """
        Teaches RafiAI a new verified fact:
        1. Appends it cleanly to `data/knowledge/learned_knowledge.md`
        2. Immediately re-indexes & embeds it into `data/knowledge.db`
        3. Marks matching open knowledge gaps as resolved
        """
        heading = re.sub(r"\s+", " ", topic_or_question).strip().lstrip("#").strip()
        body = fact_text.strip()
        if not heading or not body:
            raise ValueError("Both a topic/question and a factual answer are required.")

        learned_path = knowledge_base.knowledge_dir / LEARNED_KNOWLEDGE_FILENAME
        if learned_path.exists():
            existing_content = learned_path.read_text(encoding="utf-8").rstrip()
        else:
            existing_content = "# Learned Knowledge (Taught by User)"

        new_block = f"\n\n## {heading}\n{body}\n"
        updated_content = existing_content + new_block
        learned_path.write_text(updated_content, encoding="utf-8")

        ingest_result = knowledge_base.ingest_text(
            LEARNED_KNOWLEDGE_FILENAME,
            updated_content,
            force=True,
        )

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            if gap_id is not None:
                conn.execute(
                    """
                    UPDATE knowledge_gaps
                    SET status = 'resolved', resolved_fact = ?, resolved_at = ?
                    WHERE id = ?
                    """,
                    (body, now, gap_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE knowledge_gaps
                    SET status = 'resolved', resolved_fact = ?, resolved_at = ?
                    WHERE LOWER(TRIM(question)) = LOWER(TRIM(?)) AND status = 'open'
                    """,
                    (body, now, heading),
                )

        return {
            "source": LEARNED_KNOWLEDGE_FILENAME,
            "heading": heading,
            "chunk_count": ingest_result["chunk_count"],
            "embeddings_generated": ingest_result["embeddings_generated"],
            "file_path": str(learned_path),
        }

    def list_knowledge_gaps(self, status: str = "open") -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, question, status, resolved_fact, created_at, resolved_at
                FROM knowledge_gaps
                WHERE status = ?
                ORDER BY id DESC
                """,
                (status,),
            ).fetchall()
        return [dict(row) for row in rows]

    def train_reranker(self, reranker: RetrievalReranker) -> dict[str, Any]:
        """Pulls all labeled retrieval rows from SQLite and trains the local scikit-learn reranker."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT semantic_score, keyword_score, word_overlap, topic_overlap, norm_length, label
                FROM retrieval_feedback
                WHERE label IS NOT NULL
                ORDER BY id
                """
            ).fetchall()

        features = [
            [
                float(r["semantic_score"]),
                float(r["keyword_score"]),
                float(r["word_overlap"]),
                float(r["topic_overlap"]),
                float(r["norm_length"]),
            ]
            for r in rows
        ]
        labels = [int(r["label"]) for r in rows]
        return reranker.train(features, labels)

    def get_learning_stats(self, reranker: RetrievalReranker | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            total_interactions = int(
                conn.execute("SELECT COUNT(*) FROM qa_interactions").fetchone()[0]
            )
            helpful_count = int(
                conn.execute("SELECT COUNT(*) FROM qa_interactions WHERE rating = 1").fetchone()[0]
            )
            wrong_count = int(
                conn.execute("SELECT COUNT(*) FROM qa_interactions WHERE rating = 0").fetchone()[0]
            )
            open_gaps = int(
                conn.execute("SELECT COUNT(*) FROM knowledge_gaps WHERE status = 'open'").fetchone()[0]
            )
            resolved_gaps = int(
                conn.execute("SELECT COUNT(*) FROM knowledge_gaps WHERE status = 'resolved'").fetchone()[0]
            )
            labeled_ml_rows = int(
                conn.execute("SELECT COUNT(*) FROM retrieval_feedback WHERE label IS NOT NULL").fetchone()[0]
            )

        return {
            "total_interactions": total_interactions,
            "helpful_count": helpful_count,
            "wrong_count": wrong_count,
            "open_knowledge_gaps": open_gaps,
            "resolved_knowledge_gaps": resolved_gaps,
            "labeled_ml_rows": labeled_ml_rows,
            "reranker_trained": bool(reranker and reranker.is_trained()),
            "reranker_metadata": dict(reranker.metadata) if reranker and reranker.is_trained() else {},
        }

    def export_approved_jsonl(self, output_path: Path | str) -> dict[str, Any]:
        """Exports 👍 approved Q&A interactions as local JSONL for future fine-tuning."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT question, rewritten_question, answer, citations_json, created_at
                FROM qa_interactions
                WHERE rating = 1 AND answered = 1
                ORDER BY id
                """
            ).fetchall()

        count = 0
        with target.open("w", encoding="utf-8") as file:
            for row in rows:
                record = {
                    "question": row["question"],
                    "rewritten_question": row["rewritten_question"],
                    "answer": row["answer"],
                    "citations": json.loads(row["citations_json"]),
                    "created_at": row["created_at"],
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1

        return {
            "exported_count": count,
            "file_path": str(target),
        }
