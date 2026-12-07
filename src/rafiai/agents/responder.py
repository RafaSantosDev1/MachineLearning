"""
Phase 2: Closed-Context Responder Agent (Strict Grounding).
Answers strictly from the provided text using a 100% free local LLM (Ollama).
"""

from __future__ import annotations

import json
import re
from typing import Any

from rafiai.agents.local_llm import LocalLLMBackend, LocalLLMError, OllamaClient
from rafiai.agents.prompts import (
    RESPONDER_SYSTEM_PROMPT,
    STANDARD_NO_INFO_RESPONSE,
    build_responder_user_prompt,
)
from rafiai.agents.schemas import Citation, ExtractedContext, ResponderResponse


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _extract_json_object(raw_output: str) -> dict[str, Any]:
    """Parses JSON returned by the local LLM, tolerating markdown code fences."""
    cleaned = raw_output.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise LocalLLMError(
                f"Responder model did not return valid JSON: {raw_output[:200]}"
            )
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise LocalLLMError(
                f"Could not parse JSON from responder model: {raw_output[:200]}"
            ) from exc

    if not isinstance(parsed, dict):
        raise LocalLLMError("Responder JSON output must be an object.")

    return parsed


def _verify_citations(
    raw_citations: Any,
    context: ExtractedContext,
) -> list[Citation]:
    """
    Deterministic grounding check: keeps only citations whose quote actually
    appears in the provided context (or matches a valid section's excerpt).
    """
    if not isinstance(raw_citations, list):
        return []

    sections_by_upper_id = {section.id.upper(): section for section in context.sections}
    normalized_full_text = _normalize_whitespace(context.cleaned_text)

    verified: list[Citation] = []
    seen: set[tuple[str, str]] = set()

    for item in raw_citations:
        if not isinstance(item, dict):
            continue

        raw_section_id = str(item.get("section_id", "")).strip()
        quote = str(item.get("quote", "")).strip()

        if not quote:
            continue

        normalized_quote = _normalize_whitespace(quote)
        if not normalized_quote:
            continue

        # Verify quote literally appears in the provided text
        if normalized_quote not in normalized_full_text:
            continue

        # Preserve original section ID casing (e.g., "novatech_handbook.txt:S2")
        if raw_section_id.upper() in sections_by_upper_id:
            section_id = sections_by_upper_id[raw_section_id.upper()].id
        else:
            matched_id = ""
            for section in context.sections:
                if normalized_quote in _normalize_whitespace(section.quote):
                    matched_id = section.id
                    break
            section_id = matched_id or (context.sections[0].id if context.sections else "S1")

        key = (section_id, normalized_quote)
        if key not in seen:
            seen.add(key)
            verified.append(Citation(section_id=section_id, quote=quote))

    return verified


class ClosedContextResponder:
    """
    Responder Agent enforcing the Closed-Context rule:
    - No external knowledge
    - Verbatim citations verified against the provided text
    - Fixed standard response when information is absent
    """

    def __init__(self, llm_client: LocalLLMBackend | None = None) -> None:
        self.llm_client: LocalLLMBackend = llm_client or OllamaClient()

    def respond(
        self,
        question: str,
        context: str | ExtractedContext,
        revision_feedback: str | None = None,
    ) -> ResponderResponse:
        """
        Generates a grounded answer strictly from `context`.
        Accepts either raw text (Phase 2 standalone) or an ExtractedContext.
        """
        extracted = (
            context
            if isinstance(context, ExtractedContext)
            else ExtractedContext.from_raw_text(context)
        )

        clean_question = question.strip()
        if not clean_question or not extracted.sections:
            return ResponderResponse(
                answer=STANDARD_NO_INFO_RESPONSE,
                answered=False,
                citations=[],
                uncertainty_note=None,
                model=self.llm_client.model,
            )

        user_prompt = build_responder_user_prompt(
            question=clean_question,
            context=extracted,
            revision_feedback=revision_feedback,
        )

        raw_output = self.llm_client.chat(
            system_prompt=RESPONDER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            json_schema="json",
            temperature=0.0,
        )

        payload = _extract_json_object(raw_output)

        answered = bool(payload.get("answered", False))
        answer = str(payload.get("answer", "")).strip()
        uncertainty_raw = payload.get("uncertainty_note")
        uncertainty_note = (
            str(uncertainty_raw).strip()
            if isinstance(uncertainty_raw, str) and uncertainty_raw.strip()
            else None
        )

        # Enforce fixed refusal when the model reports missing information
        if not answered or not answer or (
            _normalize_whitespace(answer)
            == _normalize_whitespace(STANDARD_NO_INFO_RESPONSE)
        ):
            return ResponderResponse(
                answer=STANDARD_NO_INFO_RESPONSE,
                answered=False,
                citations=[],
                uncertainty_note=None,
                model=self.llm_client.model,
            )

        verified_citations = _verify_citations(
            payload.get("citations", []),
            extracted,
        )

        # Fail closed if the model claimed an answer without any valid verbatim quote
        if not verified_citations:
            return ResponderResponse(
                answer=STANDARD_NO_INFO_RESPONSE,
                answered=False,
                citations=[],
                uncertainty_note=None,
                model=self.llm_client.model,
            )

        return ResponderResponse(
            answer=answer,
            answered=True,
            citations=verified_citations,
            uncertainty_note=uncertainty_note,
            model=self.llm_client.model,
        )


def run_closed_context_cli() -> None:
    """Interactive CLI demo for Phase 2: Closed-Context Responder Agent."""
    print("\n===========================================")
    print("  RafiAI - Closed-Context Q&A (Phase 2)")
    print("===========================================")
    print("Paste your reference text below. Enter an empty line twice to finish:\n")

    lines: list[str] = []
    empty_streak = 0
    while True:
        line = input()
        if not line.strip():
            empty_streak += 1
            if empty_streak >= 1 and lines:
                break
        else:
            empty_streak = 0
            lines.append(line)

    raw_text = "\n".join(lines).strip()
    if not raw_text:
        print("No text provided. Returning to menu.")
        return

    responder = ClosedContextResponder()
    context = ExtractedContext.from_raw_text(raw_text)
    print(f"\nLoaded {len(context.sections)} section(s). Using local model: {responder.llm_client.model}")

    while True:
        question = input("\nAsk a question (or 'exit' to quit): ").strip()
        if question.lower() == "exit":
            print("Closed-Context Q&A closed.")
            break
        if not question:
            print("Please enter a question.")
            continue

        try:
            response = responder.respond(question, context)
        except LocalLLMError as error:
            print(f"\n[Local LLM Error] {error}")
            break

        print(f"\nAnswer: {response.answer}")
        if response.uncertainty_note:
            print(f"Uncertainty note: {response.uncertainty_note}")
        if response.citations:
            print("Citations:")
            for citation in response.citations:
                print(f'  - [{citation.section_id}] "{citation.quote}"')


if __name__ == "__main__":
    run_closed_context_cli()
