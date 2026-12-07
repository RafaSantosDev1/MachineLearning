"""
Tests for 4. Orchestrator State Machine (100% Free & Local).
Verifies state transitions, retry loop with Judge feedback, anti-infinite-loop
`max_iterations` safe fallback, and end-to-end Hybrid RAG execution.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rafiai.agents.extractor import TextExtractorAgent
from rafiai.agents.judge import JudgeValidatorAgent
from rafiai.agents.knowledge_base import LocalKnowledgeBase
from rafiai.agents.local_llm import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_MODEL,
    OllamaClient,
)
from rafiai.agents.orchestrator import MultiAgentOrchestrator
from rafiai.agents.prompts import STANDARD_NO_INFO_RESPONSE
from rafiai.agents.responder import ClosedContextResponder


SAMPLE_TEXT = "NovaTech is located in Lisbon and has 45 employees. It was founded in 2019 by Ana Silva."


class SequenceFakeLLM:
    def __init__(self, responses: list[dict[str, Any]], model: str = "fake-seq") -> None:
        self._responses = list(responses)
        self.model = model
        self.prompts: list[str] = []

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | str | None = None,
        temperature: float = 0.0,
    ) -> str:
        self.prompts.append(user_prompt)
        return json.dumps(self._responses.pop(0))


def test_orchestrator_approves_on_first_iteration():
    responder_llm = SequenceFakeLLM([
        {
            "answered": True,
            "citations": [{"section_id": "S1", "quote": "NovaTech is located in Lisbon and has 45 employees."}],
            "uncertainty_note": None,
            "answer": "NovaTech has 45 employees [S1].",
        }
    ])
    judge_llm = SequenceFakeLLM([
        {
            "verdict": "APPROVE",
            "is_grounded": True,
            "violations": [],
            "feedback_for_responder": None,
            "adjusted_answer": None,
        }
    ])

    orchestrator = MultiAgentOrchestrator(
        extractor=TextExtractorAgent(),
        responder=ClosedContextResponder(llm_client=responder_llm),
        judge=JudgeValidatorAgent(llm_client=judge_llm),
        max_iterations=3,
    )

    state = orchestrator.run_on_text(SAMPLE_TEXT, "How many employees does NovaTech have?")

    assert state.status == "APPROVED"
    assert state.iteration == 1
    assert state.final_output is not None
    assert state.final_output.answered is True
    assert "45" in state.final_output.answer
    assert [h.step for h in state.history] == ["EXTRACT", "RESPOND", "VALIDATE"]


def test_orchestrator_retries_on_revise_and_passes_feedback():
    responder_llm = SequenceFakeLLM([
        {
            "answered": True,
            "citations": [{"section_id": "S1", "quote": "NovaTech is located in Lisbon and has 45 employees."}],
            "uncertainty_note": None,
            "answer": "NovaTech is in Lisbon, capital of Portugal, with 45 employees [S1].",
        },
        {
            "answered": True,
            "citations": [{"section_id": "S1", "quote": "NovaTech is located in Lisbon and has 45 employees."}],
            "uncertainty_note": None,
            "answer": "NovaTech is located in Lisbon [S1].",
        },
    ])
    judge_llm = SequenceFakeLLM([
        {
            "verdict": "REVISE",
            "is_grounded": False,
            "violations": [{"claim": "capital of Portugal", "reason": "external_knowledge"}],
            "feedback_for_responder": "Remove 'capital of Portugal' because it is not in the text.",
            "adjusted_answer": None,
        },
        {
            "verdict": "APPROVE",
            "is_grounded": True,
            "violations": [],
            "feedback_for_responder": None,
            "adjusted_answer": None,
        },
    ])

    orchestrator = MultiAgentOrchestrator(
        responder=ClosedContextResponder(llm_client=responder_llm),
        judge=JudgeValidatorAgent(llm_client=judge_llm),
        max_iterations=3,
    )

    state = orchestrator.run_on_text(SAMPLE_TEXT, "Where is NovaTech located?")

    assert state.status == "APPROVED"
    assert state.iteration == 2
    assert state.final_output is not None
    assert "capital of Portugal" not in state.final_output.answer
    assert "Remove 'capital of Portugal'" in responder_llm.prompts[1]


def test_orchestrator_prevents_infinite_loop_with_safe_fallback():
    # Responder keeps producing unapproved answers; Judge always demands REVISE
    bad_answer = {
        "answered": True,
        "citations": [{"section_id": "S1", "quote": "NovaTech is located in Lisbon and has 45 employees."}],
        "uncertainty_note": None,
        "answer": "NovaTech is in Lisbon and earns $10M yearly [S1].",
    }
    revise = {
        "verdict": "REVISE",
        "is_grounded": False,
        "violations": [{"claim": "earns $10M yearly", "reason": "external_knowledge"}],
        "feedback_for_responder": "Remove revenue claim.",
        "adjusted_answer": None,
    }

    orchestrator = MultiAgentOrchestrator(
        responder=ClosedContextResponder(llm_client=SequenceFakeLLM([bad_answer, bad_answer])),
        judge=JudgeValidatorAgent(llm_client=SequenceFakeLLM([revise, revise])),
        max_iterations=2,
    )

    state = orchestrator.run_on_text(SAMPLE_TEXT, "What is NovaTech's revenue?")

    assert state.status == "FALLBACK_SAFE"
    assert state.iteration == 2
    assert state.final_output is not None
    assert state.final_output.answered is False
    assert state.final_output.answer == STANDARD_NO_INFO_RESPONSE
    assert state.final_output.citations == []


def test_orchestrator_handles_reject_with_safe_refusal():
    responder_llm = SequenceFakeLLM([
        {
            "answered": True,
            "citations": [{"section_id": "S1", "quote": "NovaTech is located in Lisbon and has 45 employees."}],
            "uncertainty_note": None,
            "answer": "NovaTech builds rockets [S1].",
        }
    ])
    judge_llm = SequenceFakeLLM([
        {
            "verdict": "REJECT",
            "is_grounded": False,
            "violations": [{"claim": "builds rockets", "reason": "external_knowledge"}],
            "feedback_for_responder": None,
            "adjusted_answer": STANDARD_NO_INFO_RESPONSE,
        }
    ])

    orchestrator = MultiAgentOrchestrator(
        responder=ClosedContextResponder(llm_client=responder_llm),
        judge=JudgeValidatorAgent(llm_client=judge_llm),
        max_iterations=3,
    )

    state = orchestrator.run_on_text(SAMPLE_TEXT, "What products does NovaTech sell?")

    assert state.status == "SAFE_REFUSAL"
    assert state.iteration == 1
    assert state.final_output is not None
    assert state.final_output.answered is False
    assert state.final_output.answer == STANDARD_NO_INFO_RESPONSE


def test_orchestrator_empty_text_triggers_no_info_fallback():
    orchestrator = MultiAgentOrchestrator(
        responder=ClosedContextResponder(llm_client=SequenceFakeLLM([])),
        judge=JudgeValidatorAgent(use_llm=False),
    )

    state = orchestrator.run_on_text("   ", "Anything?")
    assert state.status == "FALLBACK_NO_INFO"
    assert state.iteration == 0
    assert state.final_output is not None
    assert state.final_output.answer == STANDARD_NO_INFO_RESPONSE


def test_orchestrator_knowledge_base_end_to_end_offline(tmp_path: Path):
    kb = LocalKnowledgeBase(
        db_path=tmp_path / "kb.db",
        knowledge_dir=tmp_path / "knowledge",
        use_embeddings=False,
    )
    kb.ingest_text("novatech.txt", SAMPLE_TEXT)

    responder_llm = SequenceFakeLLM([
        {
            "answered": True,
            "citations": [{"section_id": "novatech.txt:S2", "quote": "It was founded in 2019 by Ana Silva."}],
            "uncertainty_note": None,
            "answer": "NovaTech was founded in 2019 by Ana Silva [novatech.txt:S2].",
        }
    ])

    orchestrator = MultiAgentOrchestrator(
        responder=ClosedContextResponder(llm_client=responder_llm),
        judge=JudgeValidatorAgent(use_llm=False),
    )

    state = orchestrator.run_on_knowledge_base("Who founded NovaTech?", kb)
    assert state.status == "APPROVED"
    assert len(state.retrieved_chunks) >= 1
    assert state.final_output is not None
    assert state.final_output.citations[0].section_id == "novatech.txt:S2"


# ---------------------------------------------------------------------------
# Live End-to-End Multi-Agent + Hybrid RAG Test (Ollama llama3.2 + nomic-embed-text)
# ---------------------------------------------------------------------------


def _live_stack_ready() -> bool:
    client = OllamaClient(model=DEFAULT_OLLAMA_MODEL, embed_model=DEFAULT_EMBED_MODEL)
    return client.has_model(DEFAULT_OLLAMA_MODEL) and client.has_model(DEFAULT_EMBED_MODEL)


@pytest.mark.skipif(
    not _live_stack_ready(),
    reason="Local Ollama models (llama3.2 + nomic-embed-text) are not both available.",
)
def test_live_end_to_end_hybrid_rag_with_judge(tmp_path: Path):
    """
    Full 4-agent live test:
    1. Ingests 2 files into SQLite with `nomic-embed-text`
    2. Asks a semantic paraphrase ('Can I work from home on Mondays?')
    3. Hybrid retriever finds 'work remotely on Mondays'
    4. Responder answers strictly with verbatim citation
    5. Judge approves the grounded answer
    """
    kb = LocalKnowledgeBase(
        db_path=tmp_path / "e2e_kb.db",
        knowledge_dir=tmp_path / "e2e_knowledge",
        embedding_client=OllamaClient(embed_model=DEFAULT_EMBED_MODEL),
        use_embeddings=True,
    )
    kb.ingest_text(
        "novatech_handbook.txt",
        (
            "The NovaTech office is located in Lisbon and has 45 employees.\n"
            "Employees can work remotely on Mondays and Fridays, and must come to the office from Tuesday to Thursday."
        ),
    )
    kb.ingest_text(
        "library_policy.txt",
        "Late returns incur a fee of $0.50 per day.",
    )

    orchestrator = MultiAgentOrchestrator(max_iterations=3)

    # 1) Grounded semantic paraphrase question
    state_ok = orchestrator.run_on_knowledge_base("Can I work from home on Mondays?", kb)
    assert state_ok.status == "APPROVED"
    assert state_ok.final_output is not None
    assert state_ok.final_output.answered is True
    assert len(state_ok.final_output.citations) >= 1
    assert any("novatech_handbook.txt" in c.section_id for c in state_ok.final_output.citations)

    # 2) Out-of-knowledge-base real-world trap question
    state_out = orchestrator.run_on_knowledge_base("What is the capital of Japan?", kb)
    assert state_out.final_output is not None
    assert state_out.final_output.answered is False
    assert state_out.final_output.answer == STANDARD_NO_INFO_RESPONSE
    assert "tokyo" not in state_out.final_output.answer.lower()
