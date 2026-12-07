"""
3. Reviewer / Validator Agent — Judge (Local-First & 100% Free).

Two-layer grounding verification:
- Layer 1 (Deterministic Python, 0ms, $0): verifies verbatim citations against
  the original text and checks refusal consistency.
- Layer 2 (Local Ollama LLM, $0): checks candidate claims against the original
  text for external knowledge, contradictions, over-inference, or non-answers.
"""

from __future__ import annotations

import json
import re
from typing import Any

from rafiai.agents.local_llm import LocalLLMBackend, LocalLLMError, OllamaClient
from rafiai.agents.prompts import (
    JUDGE_SYSTEM_PROMPT,
    STANDARD_NO_INFO_RESPONSE,
    build_judge_user_prompt,
)
from rafiai.agents.schemas import JudgeVerdict, ResponderResponse, Violation


VALID_VERDICTS = {"APPROVE", "REVISE", "REJECT"}
VALID_REASONS = {
    "external_knowledge",
    "fabricated_quote",
    "contradiction",
    "over_inference",
    "non_answer",
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _parse_judge_json(raw_output: str) -> dict[str, Any]:
    cleaned = raw_output.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise LocalLLMError(f"Judge model returned non-JSON output: {raw_output[:200]}")
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise LocalLLMError(f"Could not parse Judge JSON: {raw_output[:200]}") from exc

    if not isinstance(parsed, dict):
        raise LocalLLMError("Judge JSON output must be an object.")

    return parsed


class JudgeValidatorAgent:
    """
    Audits Responder outputs strictly against the original source text.
    100% free and local.
    """

    def __init__(
        self,
        llm_client: LocalLLMBackend | None = None,
        use_llm: bool = True,
    ) -> None:
        self.use_llm = use_llm
        self.llm_client: LocalLLMBackend | None = (
            llm_client if llm_client is not None else (OllamaClient() if use_llm else None)
        )

    def _deterministic_audit(
        self,
        raw_text: str,
        candidate: ResponderResponse,
    ) -> JudgeVerdict | None:
        """
        Layer 1: Instant deterministic checks.
        Returns a JudgeVerdict immediately if a hard rule is resolved or violated,
        or None when Layer 2 semantic verification should run.
        """
        normalized_source = _normalize(raw_text)

        # Case 1: Candidate explicitly refused to answer
        if not candidate.answered:
            if (
                _normalize(candidate.answer) != _normalize(STANDARD_NO_INFO_RESPONSE)
                or len(candidate.citations) > 0
            ):
                return JudgeVerdict(
                    verdict="REJECT",
                    is_grounded=False,
                    violations=[
                        Violation(
                            claim=candidate.answer,
                            reason="non_answer",
                        )
                    ],
                    feedback_for_responder=(
                        f"When answered is false, return the exact standard refusal "
                        f"'{STANDARD_NO_INFO_RESPONSE}' with an empty citations list."
                    ),
                    adjusted_answer=STANDARD_NO_INFO_RESPONSE,
                    deterministic_only=True,
                )

            return JudgeVerdict(
                verdict="APPROVE",
                is_grounded=True,
                violations=[],
                feedback_for_responder=None,
                adjusted_answer=None,
                deterministic_only=True,
            )

        # Case 2: Candidate claimed an answer, but source text is empty
        if not normalized_source:
            return JudgeVerdict(
                verdict="REJECT",
                is_grounded=False,
                violations=[
                    Violation(
                        claim=candidate.answer,
                        reason="external_knowledge",
                    )
                ],
                feedback_for_responder="Source text is empty; refuse with the standard message.",
                adjusted_answer=STANDARD_NO_INFO_RESPONSE,
                deterministic_only=True,
            )

        # Case 3: Candidate claimed an answer without any citations
        if not candidate.citations:
            return JudgeVerdict(
                verdict="REVISE",
                is_grounded=False,
                violations=[
                    Violation(
                        claim=candidate.answer,
                        reason="fabricated_quote",
                    )
                ],
                feedback_for_responder=(
                    "Your answer has no citations. Include at least one exact verbatim quote "
                    "from the provided text, or refuse if the text does not answer the question."
                ),
                adjusted_answer=None,
                deterministic_only=True,
            )

        # Case 4: Verify every cited quote literally exists in the original text
        bad_quotes: list[Violation] = []
        for citation in candidate.citations:
            norm_quote = _normalize(citation.quote)
            if not norm_quote or norm_quote not in normalized_source:
                bad_quotes.append(
                    Violation(
                        claim=citation.quote,
                        reason="fabricated_quote",
                    )
                )

        if bad_quotes:
            return JudgeVerdict(
                verdict="REVISE",
                is_grounded=False,
                violations=bad_quotes,
                feedback_for_responder=(
                    "One or more cited quotes do not exist verbatim in the original text. "
                    "Copy exact excerpts word-for-word from the provided context."
                ),
                adjusted_answer=None,
                deterministic_only=True,
            )

        # Case 5: Detect bare single-word echo non-answers (e.g. "amigos [S1]")
        answer_without_tags = re.sub(r"\[[^\]]+\]", "", candidate.answer).strip()
        words = re.findall(r"\w+", answer_without_tags)
        if len(words) <= 1 and answer_without_tags.lower() not in {"yes", "no"}:
            return JudgeVerdict(
                verdict="REJECT",
                is_grounded=False,
                violations=[
                    Violation(
                        claim=candidate.answer,
                        reason="non_answer",
                    )
                ],
                feedback_for_responder=(
                    "Do not echo a single word. Either write a complete grounded sentence "
                    "answering the question from the text, or refuse if the text does not answer it."
                ),
                adjusted_answer=STANDARD_NO_INFO_RESPONSE,
                deterministic_only=True,
            )

        return None

    def validate(
        self,
        raw_text: str,
        question: str,
        candidate: ResponderResponse,
    ) -> JudgeVerdict:
        """
        Runs Layer 1 deterministic checks followed by Layer 2 local LLM grounding audit.
        """
        deterministic_result = self._deterministic_audit(raw_text, candidate)
        if deterministic_result is not None:
            return deterministic_result

        if not self.use_llm or self.llm_client is None:
            return JudgeVerdict(
                verdict="APPROVE",
                is_grounded=True,
                violations=[],
                feedback_for_responder=None,
                adjusted_answer=None,
                deterministic_only=True,
            )

        user_prompt = build_judge_user_prompt(
            original_text=raw_text,
            question=question,
            candidate_answer=candidate.answer,
            citations=[citation.to_dict() for citation in candidate.citations],
            uncertainty_note=candidate.uncertainty_note,
        )

        raw_output = self.llm_client.chat(
            system_prompt=JUDGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            json_schema="json",
            temperature=0.0,
        )

        payload = _parse_judge_json(raw_output)

        verdict = str(payload.get("verdict", "REVISE")).strip().upper()
        if verdict not in VALID_VERDICTS:
            verdict = "REVISE"

        raw_violations = payload.get("violations", [])
        violations: list[Violation] = []
        if isinstance(raw_violations, list):
            for item in raw_violations:
                if not isinstance(item, dict):
                    continue
                claim = str(item.get("claim", "")).strip()
                reason = str(item.get("reason", "external_knowledge")).strip().lower()
                if reason not in VALID_REASONS:
                    reason = "external_knowledge"
                if claim:
                    violations.append(Violation(claim=claim, reason=reason))

        feedback_raw = payload.get("feedback_for_responder")
        feedback = (
            str(feedback_raw).strip()
            if isinstance(feedback_raw, str) and feedback_raw.strip()
            else None
        )

        adjusted_raw = payload.get("adjusted_answer")
        adjusted_answer = (
            str(adjusted_raw).strip()
            if isinstance(adjusted_raw, str) and adjusted_raw.strip()
            else None
        )

        # Strict consistency enforcement
        if verdict == "APPROVE" and violations:
            verdict = "REVISE"

        if verdict == "APPROVE":
            return JudgeVerdict(
                verdict="APPROVE",
                is_grounded=True,
                violations=[],
                feedback_for_responder=None,
                adjusted_answer=None,
                deterministic_only=False,
            )

        if verdict == "REJECT":
            return JudgeVerdict(
                verdict="REJECT",
                is_grounded=False,
                violations=violations
                or [Violation(claim=candidate.answer, reason="external_knowledge")],
                feedback_for_responder=feedback,
                adjusted_answer=adjusted_answer or STANDARD_NO_INFO_RESPONSE,
                deterministic_only=False,
            )

        # verdict == "REVISE"
        return JudgeVerdict(
            verdict="REVISE",
            is_grounded=False,
            violations=violations
            or [Violation(claim=candidate.answer, reason="over_inference")],
            feedback_for_responder=(
                feedback
                or "Remove any claims not explicitly stated in the original text and cite exact quotes."
            ),
            adjusted_answer=adjusted_answer,
            deterministic_only=False,
        )
