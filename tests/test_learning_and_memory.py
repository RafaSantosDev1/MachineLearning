"""
Tests for Multi-Turn Conversation Memory, Query Rewriting, Recursive/PDF Ingestion,
Overlapping Chunks, Local ML Learning Loop (Knowledge Gaps, Teach Fact, scikit-learn Reranker),
and new Flask Web learning endpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pypdf import PdfWriter
import pytest

from rafiai.agents.extractor import TextExtractorAgent
from rafiai.agents.judge import JudgeValidatorAgent
from rafiai.agents.knowledge_base import LocalKnowledgeBase
from rafiai.agents.learning import QALearningStore, RetrievalReranker
from rafiai.agents.local_llm import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_MODEL,
    OllamaClient,
)
from rafiai.agents.memory import ConversationMemory, QueryRewriter
from rafiai.agents.orchestrator import MultiAgentOrchestrator
from rafiai.agents.responder import ClosedContextResponder
from rafiai.agents.schemas import Citation, ResponderResponse, RetrievedChunk, WorkflowState
from rafiai.web.app import app


class SequenceFakeLLM:
    model = "fake-local"

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = list(payloads)
        self.prompts: list[str] = []

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | str | None = None,
        temperature: float = 0.0,
    ) -> str:
        self.prompts.append(user_prompt)
        return json.dumps(self._payloads.pop(0))


def test_extractor_overlapping_chunks_on_long_document():
    sentences = [f"Fact number {i} describes an important system property clearly." for i in range(1, 11)]
    long_text = " ".join(sentences)

    extractor = TextExtractorAgent(max_section_chars=180, overlap_sentences=1)
    ctx = extractor.extract(long_text, source="long.txt")

    assert len(ctx.sections) >= 3
    # Adjacent chunks share an overlapping sentence for context continuity
    first_facts = set(ctx.sections[0].facts)
    second_facts = set(ctx.sections[1].facts)
    assert len(first_facts & second_facts) >= 1


def test_recursive_subfolder_and_pdf_ingestion(tmp_path: Path):
    kdir = tmp_path / "knowledge"
    sub = kdir / "guides"
    sub.mkdir(parents=True)

    (sub / "ml.md").write_text("# ML\nOverfitting happens when a model memorizes training data.", encoding="utf-8")

    # Create a real blank-page PDF with pypdf to confirm PDF pipeline handles valid PDFs cleanly
    pdf_path = sub / "empty_sample.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with pdf_path.open("wb") as handle:
        writer.write(handle)

    kb = LocalKnowledgeBase(
        db_path=tmp_path / "kb.db",
        knowledge_dir=kdir,
        use_embeddings=False,
    )
    summary = kb.ingest_directory()
    assert summary["total_documents"] == 1
    docs = kb.list_documents()
    assert docs[0]["source"] == "guides/ml.md"
    assert "guides/empty_sample.pdf" in summary["skipped"]


def test_query_rewriter_resolves_followup_using_memory():
    memory = ConversationMemory(max_turns=4)
    memory.add_turn("Who founded NovaTech?", "NovaTech was founded in 2019 by Ana Silva.")

    fake_llm = SequenceFakeLLM([{"rewritten_question": "How many employees does NovaTech have?"}])
    rewriter = QueryRewriter(llm_client=fake_llm)

    assert rewriter.needs_rewrite("And how many employees does it have?", memory) is True
    assert rewriter.needs_rewrite("What is the late fee for library books?", memory) is False

    rewritten = rewriter.rewrite("And how many employees does it have?", memory)
    assert "NovaTech" in rewritten


def test_learning_store_gaps_teach_reranker_and_export(tmp_path: Path):
    kb = LocalKnowledgeBase(
        db_path=tmp_path / "kb.db",
        knowledge_dir=tmp_path / "knowledge",
        use_embeddings=False,
    )
    kb.ingest_text(
        "handbook.txt",
        "NovaTech is located in Lisbon.\nEmployees can work remotely on Mondays.\nFree coffee and tea are provided.",
    )

    store = QALearningStore(db_path=tmp_path / "qa_feedback.db")
    reranker = RetrievalReranker(model_path=tmp_path / "reranker.joblib")

    # 1) Unanswered question logs automatically into knowledge_gaps
    unanswered_state = WorkflowState(
        raw_text="",
        question="What is NovaTech's office Wi-Fi password?",
        status="APPROVED",
        final_output=ResponderResponse(
            answer="The provided text does not contain enough information to answer this question.",
            answered=False,
            citations=[],
        ),
    )
    store.record_interaction(unanswered_state)
    gaps = store.list_knowledge_gaps(status="open")
    assert len(gaps) == 1
    assert "Wi-Fi" in gaps[0]["question"]

    # 2) Teaching a fact saves learned_knowledge.md, indexes it, and resolves the gap!
    taught = store.teach_fact(
        gaps[0]["question"],
        "The NovaTech guest Wi-Fi password is provided at reception upon check-in.",
        kb,
        gap_id=gaps[0]["id"],
    )
    assert taught["source"] == "learned_knowledge.md"
    assert store.list_knowledge_gaps(status="open") == []

    # Newly taught fact is immediately retrievable!
    chunks = kb.retrieve("What is NovaTech's office Wi-Fi password?", top_k=3)
    assert any("reception" in c.quote for c in chunks)

    # 3) Collect 👍/👎 feedback across several interactions to train local scikit-learn Reranker
    for idx in range(4):
        good_chunk = RetrievedChunk(
            chunk_id=f"handbook.txt:S1",
            source="handbook.txt",
            section_id="S1",
            quote="NovaTech is located in Lisbon.",
            topic="Location",
            keyword_score=0.85,
            semantic_score=0.90,
            hybrid_score=0.88,
        )
        distractor_chunk = RetrievedChunk(
            chunk_id=f"handbook.txt:S3",
            source="handbook.txt",
            section_id="S3",
            quote="Free coffee and tea are provided.",
            topic="Drinks",
            keyword_score=0.05,
            semantic_score=0.15,
            hybrid_score=0.11,
        )
        state = WorkflowState(
            raw_text="NovaTech is located in Lisbon.",
            question=f"Where is NovaTech located? ({idx})",
            retrieved_chunks=[good_chunk, distractor_chunk],
            status="APPROVED",
            final_output=ResponderResponse(
                answer="NovaTech is located in Lisbon [handbook.txt:S1].",
                answered=True,
                citations=[Citation(section_id="handbook.txt:S1", quote="NovaTech is located in Lisbon.")],
            ),
        )
        interaction_id = store.record_interaction(state)
        store.submit_feedback(interaction_id, is_helpful=True)

    report = store.train_reranker(reranker)
    assert report["trained"] is True
    assert report["sample_count"] == 8
    assert reranker.is_trained() is True

    # Reload reranker from disk and verify it plugs cleanly into LocalKnowledgeBase
    reloaded = RetrievalReranker(model_path=tmp_path / "reranker.joblib")
    assert reloaded.is_trained() is True
    kb.reranker = reloaded
    ctx, ranked = kb.build_context("Where is NovaTech located?", top_k=2)
    assert "+ml_reranker" in ctx.metadata["retrieval_mode"]
    assert len(ranked) >= 1

    # 4) Export approved interactions to local JSONL
    export_res = store.export_approved_jsonl(tmp_path / "approved.jsonl")
    assert export_res["exported_count"] == 4
    lines = (tmp_path / "approved.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4


def test_web_learning_endpoints(tmp_path: Path):
    reranker = RetrievalReranker(model_path=tmp_path / "web_reranker.joblib")
    kb = LocalKnowledgeBase(
        db_path=tmp_path / "web_kb.db",
        knowledge_dir=tmp_path / "web_knowledge",
        use_embeddings=False,
        reranker=reranker,
    )
    kb.ingest_text("guide.txt", "Pytest discovers files starting with test_.")
    store = QALearningStore(db_path=tmp_path / "web_feedback.db")
    memory = ConversationMemory(max_turns=4)
    orchestrator = MultiAgentOrchestrator(
        responder=ClosedContextResponder(
            llm_client=SequenceFakeLLM([
                {
                    "answered": True,
                    "citations": [{"section_id": "guide.txt:S1", "quote": "Pytest discovers files starting with test_."}],
                    "uncertainty_note": None,
                    "answer": "Pytest discovers files starting with test_ [guide.txt:S1].",
                }
            ])
        ),
        judge=JudgeValidatorAgent(use_llm=False),
    )

    app.config["TESTING"] = True
    app.config["RERANKER"] = reranker
    app.config["KNOWLEDGE_BASE"] = kb
    app.config["LEARNING_STORE"] = store
    app.config["CONVERSATION_MEMORY"] = memory
    app.config["ORCHESTRATOR"] = orchestrator

    try:
        client = app.test_client()

        ask = client.post("/knowledge/ask", json={"question": "How does pytest discover test files?"})
        assert ask.status_code == 200
        ask_data = ask.get_json()
        assert ask_data["interaction_id"] is not None

        fb = client.post(
            "/knowledge/feedback",
            json={"interaction_id": ask_data["interaction_id"], "is_helpful": True},
        )
        assert fb.status_code == 200
        assert fb.get_json()["learning_stats"]["helpful_count"] == 1

        teach = client.post(
            "/knowledge/teach",
            json={"topic": "RafiAI creator", "fact": "RafiAI is a local learning project built in Python."},
        )
        assert teach.status_code == 200
        assert teach.get_json()["result"]["source"] == "learned_knowledge.md"

        gaps = client.get("/knowledge/gaps")
        assert gaps.status_code == 200
        assert "learning_stats" in gaps.get_json()

        train = client.post("/knowledge/train-reranker")
        assert train.status_code == 200
        assert "report" in train.get_json()

        reset = client.post("/knowledge/reset-chat")
        assert reset.status_code == 200
        assert memory.is_empty() is True
    finally:
        for key in ("RERANKER", "KNOWLEDGE_BASE", "LEARNING_STORE", "CONVERSATION_MEMORY", "ORCHESTRATOR"):
            app.config.pop(key, None)


# ---------------------------------------------------------------------------
# Live Local Ollama Multi-Turn Follow-up Test
# ---------------------------------------------------------------------------


def _live_stack_ready() -> bool:
    client = OllamaClient(model=DEFAULT_OLLAMA_MODEL, embed_model=DEFAULT_EMBED_MODEL)
    return client.has_model(DEFAULT_OLLAMA_MODEL) and client.has_model(DEFAULT_EMBED_MODEL)


@pytest.mark.skipif(
    not _live_stack_ready(),
    reason="Local Ollama models (llama3.2 + nomic-embed-text) are not both available.",
)
def test_live_multiturn_conversation_followup_rewrite(tmp_path: Path):
    """
    Live multi-turn test:
    Turn 1: 'Who founded NovaTech?'
    Turn 2: 'And how many employees does it have?' (uses pronoun 'it' -> rewritten to 'NovaTech'!)
    """
    kb = LocalKnowledgeBase(
        db_path=tmp_path / "mt_kb.db",
        knowledge_dir=tmp_path / "mt_knowledge",
        embedding_client=OllamaClient(embed_model=DEFAULT_EMBED_MODEL),
        use_embeddings=True,
    )
    kb.ingest_text(
        "novatech.txt",
        (
            "The NovaTech office is located in Lisbon and has 45 employees.\n"
            "The company was founded in 2019 by Ana Silva."
        ),
    )

    memory = ConversationMemory(max_turns=4)
    orchestrator = MultiAgentOrchestrator(max_iterations=3)

    turn1 = orchestrator.run_on_knowledge_base("Who founded NovaTech?", kb, memory=memory)
    assert turn1.final_output is not None
    assert turn1.final_output.answered is True
    assert "ana silva" in turn1.final_output.answer.lower()

    turn2 = orchestrator.run_on_knowledge_base(
        "And how many employees does it have?",
        kb,
        memory=memory,
    )
    assert turn2.rewritten_question is not None
    assert "novatech" in turn2.rewritten_question.lower()
    assert turn2.final_output is not None
    assert turn2.final_output.answered is True
    assert "45" in turn2.final_output.answer
