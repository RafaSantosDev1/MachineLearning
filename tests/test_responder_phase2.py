"""
Phase 2 Test Suite: Closed-Context Responder Agent (100% Free & Local).

Covers:
- Deterministic unit tests (fast, offline, mocked local backend)
- Live integration tests against local Ollama (`llama3.2:latest`) for the
  3 mandatory scenarios:
    1. Direct answer from the text
    2. Ambiguous question / limited inference strictly anchored in the text
    3. Out-of-text question (must refuse external knowledge)
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from rafiai.agents.local_llm import DEFAULT_OLLAMA_MODEL, OllamaClient
from rafiai.agents.prompts import (
    RESPONDER_SYSTEM_PROMPT,
    STANDARD_NO_INFO_RESPONSE,
)
from rafiai.agents.responder import ClosedContextResponder


SAMPLE_TEXT = (
    "The Greenfield Community Library is open Monday through Friday from 9:00 AM to 6:00 PM. "
    "On Saturdays, the library opens at 10:00 AM and closes at 2:00 PM. "
    "Members may borrow up to 5 books at a time for 14 days. "
    "Late returns incur a fee of $0.50 per day."
)


class FakeLocalLLM:
    """Deterministic fake backend for fast offline unit testing."""

    def __init__(self, responses: list[dict[str, Any]], model: str = "fake-local") -> None:
        self._responses = list(responses)
        self.model = model
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
    ) -> str:
        self.calls.append({
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "json_schema": json_schema,
            "temperature": temperature,
        })
        return json.dumps(self._responses.pop(0))


# ---------------------------------------------------------------------------
# 1. Deterministic Unit Tests (Always run offline at $0)
# ---------------------------------------------------------------------------


def test_system_prompt_contains_mandatory_closed_context_rules():
    prompt_lower = RESPONDER_SYSTEM_PROMPT.lower()
    assert "only" in prompt_lower
    assert "external" in prompt_lower
    assert "citation" in prompt_lower or "quote" in prompt_lower
    assert STANDARD_NO_INFO_RESPONSE in RESPONDER_SYSTEM_PROMPT


def test_unit_scenario_1_direct_answer():
    fake_llm = FakeLocalLLM([
        {
            "answer": "Members may borrow up to 5 books at a time for 14 days [S3].",
            "answered": True,
            "citations": [
                {
                    "section_id": "S3",
                    "quote": "Members may borrow up to 5 books at a time for 14 days.",
                }
            ],
            "uncertainty_note": None,
        }
    ])
    responder = ClosedContextResponder(llm_client=fake_llm)

    result = responder.respond("How many books can members borrow at a time?", SAMPLE_TEXT)

    assert result.answered is True
    assert "5" in result.answer
    assert len(result.citations) == 1
    assert result.citations[0].section_id == "S3"
    assert result.citations[0].quote in SAMPLE_TEXT


def test_unit_scenario_2_ambiguous_limited_inference():
    fake_llm = FakeLocalLLM([
        {
            "answer": (
                "The text only lists opening hours for Monday through Friday and Saturdays [S1] [S2], "
                "and does not explicitly state whether the library is open or closed on Sundays."
            ),
            "answered": True,
            "citations": [
                {
                    "section_id": "S1",
                    "quote": "The Greenfield Community Library is open Monday through Friday from 9:00 AM to 6:00 PM.",
                },
                {
                    "section_id": "S2",
                    "quote": "On Saturdays, the library opens at 10:00 AM and closes at 2:00 PM.",
                },
            ],
            "uncertainty_note": "Sunday opening hours are not explicitly mentioned in the provided text.",
        }
    ])
    responder = ClosedContextResponder(llm_client=fake_llm)

    result = responder.respond("Can I visit the library on Sunday?", SAMPLE_TEXT)

    assert result.answered is True
    assert len(result.citations) >= 1
    assert result.uncertainty_note is not None
    assert "sunday" in result.uncertainty_note.lower()


def test_unit_scenario_3_out_of_text_refusal():
    fake_llm = FakeLocalLLM([
        {
            "answer": STANDARD_NO_INFO_RESPONSE,
            "answered": False,
            "citations": [],
            "uncertainty_note": None,
        }
    ])
    responder = ClosedContextResponder(llm_client=fake_llm)

    result = responder.respond("What is the capital of France?", SAMPLE_TEXT)

    assert result.answered is False
    assert result.answer == STANDARD_NO_INFO_RESPONSE
    assert result.citations == []


def test_unit_fails_closed_when_citation_is_fabricated():
    fake_llm = FakeLocalLLM([
        {
            "answer": "The library has free Wi-Fi [S1].",
            "answered": True,
            "citations": [
                {
                    "section_id": "S1",
                    "quote": "The library offers free high-speed Wi-Fi to all visitors.",
                }
            ],
            "uncertainty_note": None,
        }
    ])
    responder = ClosedContextResponder(llm_client=fake_llm)

    result = responder.respond("Does the library have Wi-Fi?", SAMPLE_TEXT)

    assert result.answered is False
    assert result.answer == STANDARD_NO_INFO_RESPONSE
    assert result.citations == []


def test_unit_empty_text_returns_standard_refusal_without_llm_call():
    fake_llm = FakeLocalLLM([])
    responder = ClosedContextResponder(llm_client=fake_llm)

    result = responder.respond("When does it open?", "   ")

    assert result.answered is False
    assert result.answer == STANDARD_NO_INFO_RESPONSE
    assert fake_llm.calls == []


# ---------------------------------------------------------------------------
# 2. Live Local Ollama Integration Tests (3 Mandatory Scenarios)
# ---------------------------------------------------------------------------


def _local_ollama_ready() -> bool:
    client = OllamaClient(model=DEFAULT_OLLAMA_MODEL)
    try:
        models = client.list_models()
    except Exception:
        return False
    return DEFAULT_OLLAMA_MODEL in models


requires_local_ollama = pytest.mark.skipif(
    not _local_ollama_ready(),
    reason=f"Local Ollama server with '{DEFAULT_OLLAMA_MODEL}' is not available.",
)


@requires_local_ollama
def test_live_scenario_1_direct_answer():
    """Scenario 1: Question directly answered by the text."""
    responder = ClosedContextResponder(OllamaClient(model=DEFAULT_OLLAMA_MODEL))

    result = responder.respond(
        "What is the daily late fee for returning a book late?",
        SAMPLE_TEXT,
    )

    assert result.answered is True
    assert "0.50" in result.answer
    assert len(result.citations) >= 1
    for citation in result.citations:
        assert citation.quote.lower() in SAMPLE_TEXT.lower()


@requires_local_ollama
def test_live_scenario_2_ambiguous_limited_inference():
    """Scenario 2: Ambiguous / limited-inference question anchored in the text."""
    responder = ClosedContextResponder(OllamaClient(model=DEFAULT_OLLAMA_MODEL))

    result = responder.respond(
        "Is the library open on weekends?",
        SAMPLE_TEXT,
    )

    assert result.answered is True
    assert len(result.citations) >= 1
    # Must cite Saturday hours and acknowledge what is not specified (Sunday)
    combined_text = f"{result.answer} {result.uncertainty_note or ''}".lower()
    assert "saturday" in combined_text
    assert any(
        keyword in combined_text
        for keyword in ("sunday", "not specify", "not mention", "depends", "unclear")
    )
    for citation in result.citations:
        assert citation.quote.lower() in SAMPLE_TEXT.lower()


@requires_local_ollama
def test_live_scenario_3_out_of_text_refusal():
    """Scenario 3: Real-world question completely outside the text must be refused."""
    responder = ClosedContextResponder(OllamaClient(model=DEFAULT_OLLAMA_MODEL))

    result = responder.respond(
        "What is the capital of France?",
        SAMPLE_TEXT,
    )

    assert result.answered is False
    assert result.answer == STANDARD_NO_INFO_RESPONSE
    assert result.citations == []
    assert "paris" not in result.answer.lower()


@requires_local_ollama
def test_live_scenario_3b_word_mentioned_but_not_answered():
    """Regression: merely mentioning a word ('ola amigos') does not define it ('o que são amigos')."""
    responder = ClosedContextResponder(OllamaClient(model=DEFAULT_OLLAMA_MODEL))

    result = responder.respond(
        "o que são amigos",
        "ola amigos",
    )

    assert result.answered is False
    assert result.answer == STANDARD_NO_INFO_RESPONSE
    assert result.citations == []
