"""
Tests for LocalKnowledgeBase & Level 3 Hybrid Retrieval (TF-IDF + Local Embeddings).
Includes offline deterministic tests and live Ollama `nomic-embed-text` semantic tests.
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest

from rafiai.agents.knowledge_base import LocalKnowledgeBase
from rafiai.agents.local_llm import DEFAULT_EMBED_MODEL, OllamaClient


class FakeEmbeddingClient:
    """Deterministic fake embedding backend for fast offline testing."""

    embed_model = "fake-embed"

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            words = set(re.findall(r"\w+", text.lower()))
            # Simple 3D semantic space: [remote/home, library/books, coffee/food]
            v0 = 1.0 if words & {"remote", "remotely", "home", "monday", "mondays", "friday", "office"} else 0.0
            v1 = 1.0 if words & {"library", "book", "books", "borrow", "late", "fee"} else 0.0
            v2 = 1.0 if words & {"coffee", "tea", "lunch", "drink"} else 0.0
            if v0 == v1 == v2 == 0.0:
                v0 = 0.01
            vectors.append([v0, v1, v2])
        return vectors


def test_knowledge_base_ingest_persistence_and_incremental_skip(tmp_path: Path):
    kb = LocalKnowledgeBase(
        db_path=tmp_path / "knowledge.db",
        knowledge_dir=tmp_path / "knowledge",
        embedding_client=FakeEmbeddingClient(),
        use_embeddings=True,
    )

    first = kb.save_document_file(
        "office.txt",
        "Employees can work remotely on Mondays.\nThe office provides free coffee and tea.",
    )
    assert first["status"] == "ingested"
    assert first["chunk_count"] == 2
    assert first["embeddings_generated"] is True

    # Re-ingesting identical text skips re-embedding automatically
    second = kb.ingest_text(
        "office.txt",
        "Employees can work remotely on Mondays.\nThe office provides free coffee and tea.",
    )
    assert second["status"] == "unchanged"

    docs = kb.list_documents()
    assert len(docs) == 1
    assert docs[0]["source"] == "office.txt"
    assert docs[0]["embedded_chunks"] == 2


def test_knowledge_base_hybrid_retrieval_matches_paraphrase_with_embeddings(tmp_path: Path):
    kb = LocalKnowledgeBase(
        db_path=tmp_path / "knowledge.db",
        knowledge_dir=tmp_path / "knowledge",
        embedding_client=FakeEmbeddingClient(),
        use_embeddings=True,
    )
    kb.ingest_text(
        "handbook.txt",
        "Employees can work remotely on Mondays.\nMembers may borrow up to 5 books.",
    )

    # Notice: "work from home" has zero overlap with "remotely", so embeddings drive semantic match!
    chunks = kb.retrieve("Can I stay home instead of commuting?", top_k=2)
    assert len(chunks) >= 1
    assert "work remotely" in chunks[0].quote
    assert chunks[0].semantic_score > 0.9


def test_knowledge_base_falls_back_to_tfidf_when_embeddings_disabled(tmp_path: Path):
    kb = LocalKnowledgeBase(
        db_path=tmp_path / "knowledge.db",
        knowledge_dir=tmp_path / "knowledge",
        use_embeddings=False,
    )
    kb.ingest_text(
        "library.txt",
        "Members may borrow up to 5 books.\nLate returns incur a fee of $0.50 per day.",
    )

    context, chunks = kb.build_context("What is the late fee for books?", top_k=2)
    assert len(chunks) >= 1
    assert context.metadata["retrieval_mode"] == "keyword_tfidf"
    assert any("0.50" in c.quote for c in chunks)


def test_knowledge_base_directory_sync_and_delete(tmp_path: Path):
    kdir = tmp_path / "knowledge"
    kdir.mkdir()
    (kdir / "doc1.txt").write_text("NovaTech was founded in 2019.", encoding="utf-8")
    (kdir / "doc2.md").write_text("# Drinks\nFree tea is available.", encoding="utf-8")

    kb = LocalKnowledgeBase(
        db_path=tmp_path / "knowledge.db",
        knowledge_dir=kdir,
        use_embeddings=False,
    )
    summary = kb.ingest_directory()
    assert summary["total_documents"] == 2
    assert summary["total_chunks"] == 2

    assert kb.delete_document("doc1.txt", delete_file=True) is True
    assert kb.get_stats()["total_documents"] == 1
    assert not (kdir / "doc1.txt").exists()


# ---------------------------------------------------------------------------
# Live Local Ollama Embedding Test (`nomic-embed-text:latest`)
# ---------------------------------------------------------------------------


def _local_embed_ready() -> bool:
    return OllamaClient(embed_model=DEFAULT_EMBED_MODEL).has_model(DEFAULT_EMBED_MODEL)


requires_local_embeddings = pytest.mark.skipif(
    not _local_embed_ready(),
    reason=f"Local Ollama embedding model '{DEFAULT_EMBED_MODEL}' is not available.",
)


@requires_local_embeddings
def test_live_hybrid_semantic_search_matches_paraphrase(tmp_path: Path):
    """
    Proves Level 3 local embeddings (`nomic-embed-text`) match semantic meaning:
    query 'Can I work from home on Mondays?' retrieves 'work remotely on Mondays'
    ahead of unrelated library/drink chunks!
    """
    kb = LocalKnowledgeBase(
        db_path=tmp_path / "live_kb.db",
        knowledge_dir=tmp_path / "live_knowledge",
        embedding_client=OllamaClient(embed_model=DEFAULT_EMBED_MODEL),
        use_embeddings=True,
    )
    kb.ingest_text(
        "novatech.txt",
        (
            "The NovaTech office is located in Lisbon and has 45 employees.\n"
            "Employees can work remotely on Mondays and Fridays, and must come to the office from Tuesday to Thursday.\n"
            "The lunch break lasts 1 hour, and the office provides free coffee and tea."
        ),
    )
    kb.ingest_text(
        "library.txt",
        "Late returns incur a fee of $0.50 per day.",
    )

    chunks = kb.retrieve("Can I work from home on Mondays?", top_k=3)
    assert len(chunks) >= 1
    assert "work remotely" in chunks[0].quote
    assert chunks[0].semantic_score > 0.5
    assert chunks[0].source == "novatech.txt"
