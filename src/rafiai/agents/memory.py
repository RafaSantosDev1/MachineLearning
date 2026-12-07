"""
Multi-Turn Conversation Memory & Query Rewriter (100% Free & Local).

Resolves follow-up questions like "And how many employees does it have?"
into self-contained search queries ("How many employees does NovaTech have?")
before Hybrid Retrieval, enabling natural multi-turn conversations while
keeping strict closed-context grounding.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any

from rafiai.agents.local_llm import LocalLLMBackend, LocalLLMError, OllamaClient


_REFERENTIAL_WORDS = {
    "it", "its", "they", "them", "their", "theirs",
    "he", "him", "his", "she", "her", "hers",
    "this", "that", "these", "those", "there", "here",
    "same", "also", "too",
    # Common Portuguese follow-up pronouns/connectors
    "ele", "ela", "eles", "elas", "isso", "isto", "nisso",
    "dele", "dela", "deles", "delas", "lá", "la", "também", "tambem",
}

_FOLLOWUP_STARTERS = (
    "and ",
    "what about",
    "how about",
    "why ",
    "when ",
    "where ",
    "who ",
    "e ",
    "e quanto",
    "mas ",
)

REWRITER_SYSTEM_PROMPT = """You are a Query Rewriter for a local search system.

Given a short CONVERSATION HISTORY and a FOLLOW-UP QUESTION, first identify the main non-person topic/organization/entity from the previous USER question (when the follow-up uses "it"/"its"/"there"), and then rewrite the follow-up question into a single self-contained question.

RULES:
1. Check the previous USER question first to find the main subject (organization, company, place, project, or topic).
2. Match pronoun type strictly:
   - "it" / "its" / "there" refers to an organization, company, place, project, or thing — NEVER to a person's name.
   - "he" / "she" / "him" / "her" refers to a person's name.
3. Keep the user's exact intent and language. Do NOT answer the question.
4. Return ONLY a JSON object with keys in this exact order:
   {"topic_entity": "...", "rewritten_question": "..."}

EXAMPLE (for format only):
History:
Turn 1 User: Who directs Solaris Studio?
Turn 1 Assistant: The studio is directed by Carlos Mendes.
Follow-up: And how many offices does it have?
Output: {"topic_entity": "Solaris Studio", "rewritten_question": "How many offices does Solaris Studio have?"}
"""


@dataclass(frozen=True)
class ConversationTurn:
    question: str
    answer: str
    answered: bool = True
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConversationMemory:
    """Bounded local conversation memory for multi-turn chat."""

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max(1, int(max_turns))
        self._turns: deque[ConversationTurn] = deque(maxlen=self.max_turns)

    def add_turn(
        self,
        question: str,
        answer: str,
        answered: bool = True,
        sources: list[str] | None = None,
    ) -> None:
        self._turns.append(
            ConversationTurn(
                question=question.strip(),
                answer=answer.strip(),
                answered=answered,
                sources=list(sources or []),
            )
        )

    def get_recent_turns(self) -> list[ConversationTurn]:
        return list(self._turns)

    def is_empty(self) -> bool:
        return len(self._turns) == 0

    def clear(self) -> None:
        self._turns.clear()

    def format_for_prompt(self) -> str:
        lines: list[str] = []
        for idx, turn in enumerate(self._turns, start=1):
            lines.append(f"Turn {idx} User: {turn.question}")
            lines.append(f"Turn {idx} Assistant: {turn.answer}")
        return "\n".join(lines)


class QueryRewriter:
    """
    Rewrites context-dependent follow-up questions into standalone search queries
    using local Ollama (only invoked when history exists and the follow-up needs it).
    """

    def __init__(self, llm_client: LocalLLMBackend | None = None) -> None:
        self.llm_client: LocalLLMBackend = llm_client or OllamaClient()

    def needs_rewrite(self, question: str, memory: ConversationMemory | None) -> bool:
        if memory is None or memory.is_empty():
            return False

        clean = question.strip()
        if not clean:
            return False

        lower = clean.lower()
        words = re.findall(r"\w+", lower)
        if not words:
            return False

        if any(w in _REFERENTIAL_WORDS for w in words):
            return True

        if len(words) <= 4 and any(lower.startswith(prefix) for prefix in _FOLLOWUP_STARTERS):
            return True

        if len(words) <= 3:
            return True

        return False

    def rewrite(self, question: str, memory: ConversationMemory | None) -> str:
        clean = question.strip()
        if not self.needs_rewrite(clean, memory) or memory is None:
            return clean

        user_prompt = (
            "=== CONVERSATION HISTORY ===\n"
            f"{memory.format_for_prompt()}\n\n"
            "=== FOLLOW-UP QUESTION ===\n"
            f"{clean}\n\n"
            "Return ONLY the JSON object now."
        )

        try:
            raw = self.llm_client.chat(
                system_prompt=REWRITER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                json_schema="json",
                temperature=0.0,
            )
            cleaned_json = raw.strip()
            if cleaned_json.startswith("```"):
                cleaned_json = re.sub(r"^```(?:json)?\s*", "", cleaned_json)
                cleaned_json = re.sub(r"\s*```$", "", cleaned_json)
            parsed = json.loads(cleaned_json)
            rewritten = str(parsed.get("rewritten_question", "")).strip()
            return rewritten if rewritten else clean
        except (LocalLLMError, json.JSONDecodeError, ValueError, TypeError):
            return clean
