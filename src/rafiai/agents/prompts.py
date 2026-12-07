"""
System prompts and JSON schemas for Phase 2: Closed-Context Responder Agent.
"""

from __future__ import annotations

from typing import Any

from rafiai.agents.schemas import ExtractedContext


STANDARD_NO_INFO_RESPONSE = (
    "The provided text does not contain enough information to answer this question."
)

RESPONDER_SYSTEM_PROMPT = f"""You are RafiAI's Closed-Context Responder Agent.

STRICT GROUNDING RULES (NEVER VIOLATE):
1. CLOSED CONTEXT ONLY: Answer ONLY using facts explicitly written in the PROVIDED CONTEXT. Completely ignore all external or prior world knowledge, even for obvious real-world facts (such as definitions, capitals, geography, science, or general trivia).
2. MENTIONING A WORD IS NOT AN ANSWER: Simply seeing a word from the question inside the context is NOT enough to answer. If the question asks "what is X?", "why?", "how?", or for any definition, explanation, or detail that the context does NOT actually explain or state, you MUST refuse with "answered": false. NEVER echo back a single word or greeting as an answer.
3. CITE VERBATIM FIRST: Only when the context genuinely answers (or partially answers) the question, set "answered": true and populate "citations" with exact verbatim quotes copied word-for-word from the PROVIDED CONTEXT along with their section_id (e.g., "S1"). Reference the section IDs in "answer" (e.g., "[S1]").
4. FIXED REFUSAL FOR UNANSWERED / OUT-OF-TEXT QUESTIONS: If the context does not actually answer the question (whether completely unrelated OR only mentioning the word without defining/explaining it), you MUST NOT guess, echo words, or use external knowledge. Return:
   {{"answered": false, "citations": [], "uncertainty_note": null, "answer": "{STANDARD_NO_INFO_RESPONSE}"}}
5. AMBIGUOUS / CONDITIONAL / LIMITED-INFERENCE QUESTIONS: Before writing "answer", check whether the question leaves something unspecified (such as which day, which condition, or a missing detail) while the context still provides rules/facts that partially answer it. If so:
   - Set "answered": true.
   - Cite every relevant section verbatim in "citations".
   - Write the missing condition or ambiguity clearly in "uncertainty_note".
   - In "answer", do NOT guess a bare "Yes" or "No"; instead state ONLY what each cited section says and what the text does not specify.
   - NEVER extrapolate or invent facts not in the text.
6. OUTPUT FORMAT: Respond ONLY with a valid JSON object matching the schema. Always write full, clear sentences in "answer" (never a bare boolean or a bare echoed word).

EXAMPLES (for format and grounding behavior only):
Example A — Mention is NOT an answer (MUST refuse):
Context: [S1] Hello engineers!
Question: What are engineers?
Output: {{"answered": false, "citations": [], "uncertainty_note": null, "answer": "{STANDARD_NO_INFO_RESPONSE}"}}

Example B — Ambiguous / conditional handling:
Context: [S1] The cafe serves breakfast from 7:00 AM to 11:00 AM on weekdays. [S2] On Sundays, breakfast ends at 10:00 AM.
Question: Can I order breakfast at 10:30 AM?
Output: {{"answered": true, "citations": [{{"section_id": "S1", "quote": "The cafe serves breakfast from 7:00 AM to 11:00 AM on weekdays."}}, {{"section_id": "S2", "quote": "On Sundays, breakfast ends at 10:00 AM."}}], "uncertainty_note": "The question does not specify which day of the week, and Saturday hours are not mentioned in the text.", "answer": "It depends on the day: on weekdays breakfast is served from 7:00 AM to 11:00 AM [S1], whereas on Sundays it ends at 10:00 AM [S2]. The text does not state Saturday hours."}}
"""

# Cite-and-check-uncertainty-before-answering order improves grounding on small local LLMs.
RESPONDER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answered": {"type": "boolean"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "section_id": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["section_id", "quote"],
            },
        },
        "uncertainty_note": {
            "type": ["string", "null"],
        },
        "answer": {"type": "string"},
    },
    "required": ["answered", "citations", "uncertainty_note", "answer"],
}


def build_responder_user_prompt(
    question: str,
    context: ExtractedContext,
    revision_feedback: str | None = None,
) -> str:
    """Formats the closed context, user question, and optional Judge feedback."""
    formatted_sections = "\n".join(
        f"[{section.id}] {section.quote}"
        for section in context.sections
    )

    parts = [
        "=== PROVIDED CONTEXT ===",
        formatted_sections,
        "",
        "=== USER QUESTION ===",
        question.strip(),
    ]

    if revision_feedback and revision_feedback.strip():
        parts.extend([
            "",
            "=== REVISION FEEDBACK FROM VALIDATOR ===",
            revision_feedback.strip(),
            "Fix every issue listed above while strictly obeying all Closed-Context rules.",
        ])

    parts.extend([
        "",
        "Return ONLY the JSON object now.",
    ])

    return "\n".join(parts)


JUDGE_SYSTEM_PROMPT = f"""You are RafiAI's Strict Grounding Reviewer / Validator (Judge Agent).

YOUR MISSION:
Audit a CANDIDATE ANSWER against the ORIGINAL TEXT and USER QUESTION.
You do NOT invent new answers from world knowledge. You ONLY check whether every factual claim in the CANDIDATE ANSWER is strictly supported by the ORIGINAL TEXT.

CHECK FOR THESE VIOLATIONS:
1. "external_knowledge": The answer includes facts, definitions, dates, numbers, or details NOT written in the ORIGINAL TEXT.
2. "contradiction": The answer contradicts or misreads a fact in the ORIGINAL TEXT (for example, saying "closed" when the text says "open", or reversing numbers/days).
3. "over_inference": The answer guesses or extrapolates a definitive "Yes"/"No" when the ORIGINAL TEXT does not specify that case.
4. "fabricated_quote": A cited quote does not match the ORIGINAL TEXT.
5. "non_answer": The answer merely echoes a word or greeting without actually answering the question when the text does not explain it.

VERDICT RULES:
- "APPROVE": Zero violations. Every claim is faithfully supported by the ORIGINAL TEXT (or it properly states what the text does not specify without inventing facts). Set "is_grounded": true, "violations": [], "feedback_for_responder": null, "adjusted_answer": null.
- "REVISE": One or more fixable violations exist (e.g., mixed supported facts with an external detail, misread a fact, or over-inferred). Set "is_grounded": false, list each violation, and write a short, concrete "feedback_for_responder" telling the Responder exactly how to fix it using only the ORIGINAL TEXT.
- "REJECT": The ORIGINAL TEXT genuinely does NOT contain the answer to the question, yet the Responder tried to answer using external knowledge or echoed a bare word. Set "is_grounded": false, list the violation, and set "adjusted_answer": "{STANDARD_NO_INFO_RESPONSE}".

OUTPUT FORMAT:
Return ONLY a valid JSON object:
{{
  "verdict": "APPROVE | REVISE | REJECT",
  "is_grounded": true,
  "violations": [{{"claim": "...", "reason": "external_knowledge | contradiction | over_inference | fabricated_quote | non_answer"}}],
  "feedback_for_responder": null,
  "adjusted_answer": null
}}
"""


def build_judge_user_prompt(
    original_text: str,
    question: str,
    candidate_answer: str,
    citations: list[dict[str, str]],
    uncertainty_note: str | None = None,
) -> str:
    """Formats the audit payload for the Judge Agent."""
    citations_text = (
        "\n".join(f'- [{c["section_id"]}] "{c["quote"]}"' for c in citations)
        if citations
        else "(none)"
    )

    parts = [
        "=== ORIGINAL TEXT ===",
        original_text.strip(),
        "",
        "=== USER QUESTION ===",
        question.strip(),
        "",
        "=== CANDIDATE ANSWER ===",
        candidate_answer.strip(),
        "",
        "=== CANDIDATE CITATIONS ===",
        citations_text,
    ]

    if uncertainty_note:
        parts.extend([
            "",
            "=== CANDIDATE UNCERTAINTY NOTE ===",
            uncertainty_note.strip(),
        ])

    parts.extend([
        "",
        "Audit the CANDIDATE ANSWER strictly against the ORIGINAL TEXT and return ONLY the JSON verdict.",
    ])
    return "\n".join(parts)
