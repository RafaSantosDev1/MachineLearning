"""
Tests for 3. Reviewer / Validator (Judge) Agent (100% Free & Local).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from rafiai.agents.judge import JudgeValidatorAgent
from rafiai.agents.local_llm import DEFAULT_OLLAMA_MODEL, OllamaClient
from rafiai.agents.prompts import STANDARD_NO_INFO_RESPONSE
from rafiai.agents.schemas import Citation, ResponderResponse


RAW_TEXT = (
    "The NovaTech office is located in Lisbon and has 45 employees. "
    "The company was founded in 2019 by Ana Silva."
)


class FakeJudgeLLM:
    def __init__(self, payload: dict[str, Any], model: str = "fake-judge") -> None:
        self.payload = payload
        self.model = model
        self.called = False

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | str | None = None,
        temperature: float = 0.0,
    ) -> str:
        self.called = True
        return json.dumps(self.payload)


def test_judge_layer1_approves_valid_refusal_deterministically():
    fake_llm = FakeJudgeLLM({})
    judge = JudgeValidatorAgent(llm_client=fake_llm, use_llm=True)

    candidate = ResponderResponse(
        answer=STANDARD_NO_INFO_RESPONSE,
        answered=False,
        citations=[],
    )
    verdict = judge.validate(RAW_TEXT, "What is the capital of France?", candidate)

    assert verdict.verdict == "APPROVE"
    assert verdict.is_grounded is True
    assert verdict.deterministic_only is True
    assert fake_llm.called is False


def test_judge_layer1_catches_fabricated_citation():
    fake_llm = FakeJudgeLLM({})
    judge = JudgeValidatorAgent(llm_client=fake_llm, use_llm=True)

    candidate = ResponderResponse(
        answer="NovaTech has 500 employees [S1].",
        answered=True,
        citations=[Citation(section_id="S1", quote="NovaTech has 500 employees globally.")],
    )
    verdict = judge.validate(RAW_TEXT, "How many employees?", candidate)

    assert verdict.verdict == "REVISE"
    assert verdict.is_grounded is False
    assert verdict.violations[0].reason == "fabricated_quote"
    assert fake_llm.called is False


def test_judge_layer1_rejects_single_word_echo_non_answer():
    fake_llm = FakeJudgeLLM({})
    judge = JudgeValidatorAgent(llm_client=fake_llm, use_llm=True)

    candidate = ResponderResponse(
        answer="amigos [S1]",
        answered=True,
        citations=[Citation(section_id="S1", quote="ola amigos")],
    )
    verdict = judge.validate("ola amigos", "o que são amigos", candidate)

    assert verdict.verdict == "REJECT"
    assert verdict.is_grounded is False
    assert verdict.violations[0].reason == "non_answer"
    assert verdict.adjusted_answer == STANDARD_NO_INFO_RESPONSE


def test_judge_layer2_detects_external_knowledge_via_llm():
    fake_llm = FakeJudgeLLM({
        "verdict": "REVISE",
        "is_grounded": False,
        "violations": [
            {
                "claim": "Lisbon is the capital of Portugal",
                "reason": "external_knowledge",
            }
        ],
        "feedback_for_responder": "Remove the claim that Lisbon is the capital of Portugal; only mention that NovaTech is located in Lisbon.",
        "adjusted_answer": None,
    })
    judge = JudgeValidatorAgent(llm_client=fake_llm, use_llm=True)

    candidate = ResponderResponse(
        answer="NovaTech is located in Lisbon, which is the capital of Portugal [S1].",
        answered=True,
        citations=[
            Citation(
                section_id="S1",
                quote="The NovaTech office is located in Lisbon and has 45 employees.",
            )
        ],
    )
    verdict = judge.validate(RAW_TEXT, "Where is NovaTech located?", candidate)

    assert fake_llm.called is True
    assert verdict.verdict == "REVISE"
    assert verdict.is_grounded is False
    assert verdict.violations[0].reason == "external_knowledge"
    assert verdict.feedback_for_responder is not None


# ---------------------------------------------------------------------------
# Live Local Ollama Judge Verification
# ---------------------------------------------------------------------------


def _local_ollama_ready() -> bool:
    return OllamaClient(model=DEFAULT_OLLAMA_MODEL).has_model(DEFAULT_OLLAMA_MODEL)


@pytest.mark.skipif(
    not _local_ollama_ready(),
    reason=f"Local Ollama model '{DEFAULT_OLLAMA_MODEL}' is not available.",
)
def test_live_judge_approves_grounded_answer_and_flags_hallucination():
    judge = JudgeValidatorAgent(llm_client=OllamaClient(model=DEFAULT_OLLAMA_MODEL), use_llm=True)

    good = ResponderResponse(
        answer="NovaTech was founded in 2019 by Ana Silva [S2].",
        answered=True,
        citations=[Citation(section_id="S2", quote="The company was founded in 2019 by Ana Silva.")],
    )
    good_verdict = judge.validate(RAW_TEXT, "Who founded NovaTech and when?", good)
    assert good_verdict.verdict == "APPROVE"
    assert good_verdict.is_grounded is True

    hallucinated = ResponderResponse(
        answer="NovaTech was founded in 2019 by Ana Silva, who previously worked at Google and has a PhD from MIT [S2].",
        answered=True,
        citations=[Citation(section_id="S2", quote="The company was founded in 2019 by Ana Silva.")],
    )
    bad_verdict = judge.validate(RAW_TEXT, "Who founded NovaTech?", hallucinated)
    assert bad_verdict.verdict in {"REVISE", "REJECT"}
    assert bad_verdict.is_grounded is False
