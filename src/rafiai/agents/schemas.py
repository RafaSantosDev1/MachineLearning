"""
Shared data schemas for RafiAI's local multi-agent & hybrid RAG architecture.
Uses only Python standard library dataclasses (100% free, zero extra dependencies).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any


@dataclass(frozen=True)
class Citation:
    """Reference to a verbatim excerpt supporting a claim."""

    section_id: str
    quote: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class ContextSection:
    """A structured unit of information extracted from source text."""

    id: str
    quote: str
    facts: list[str] = field(default_factory=list)
    topic: str = ""
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExtractedContext:
    """Structured representation of source text passed to the Responder."""

    cleaned_text: str
    sections: list[ContextSection]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cleaned_text": self.cleaned_text,
            "sections": [section.to_dict() for section in self.sections],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_raw_text(cls, raw_text: str, source: str = "") -> "ExtractedContext":
        """
        Lightweight deterministic segmentation for standalone text usage.
        Splits raw text into numbered sections (S1, S2, ...) while preserving
        exact verbatim excerpts.
        """
        cleaned = re.sub(r"\r\n?", "\n", raw_text).strip()
        if not cleaned:
            return cls(
                cleaned_text="",
                sections=[],
                metadata={
                    "section_count": 0,
                    "source": source,
                    "warnings": ["Input text is empty."],
                },
            )

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
        chunks: list[str] = []
        for paragraph in paragraphs:
            if len(paragraphs) == 1:
                sentences = [
                    s.strip()
                    for s in re.split(r"(?<=[.!?])\s+", paragraph)
                    if s.strip()
                ]
                chunks.extend(sentences if sentences else [paragraph])
            else:
                chunks.append(paragraph)

        prefix = f"{source}:" if source else ""
        sections = [
            ContextSection(
                id=f"{prefix}S{index}",
                quote=chunk,
                facts=[chunk],
                source=source,
            )
            for index, chunk in enumerate(chunks, start=1)
        ]

        return cls(
            cleaned_text=cleaned,
            sections=sections,
            metadata={
                "section_count": len(sections),
                "source": source,
                "warnings": [],
            },
        )


@dataclass(frozen=True)
class RetrievedChunk:
    """A knowledge-base chunk ranked by hybrid (keyword + semantic) search."""

    chunk_id: str
    source: str
    section_id: str
    quote: str
    facts: list[str] = field(default_factory=list)
    topic: str = ""
    keyword_score: float = 0.0
    semantic_score: float = 0.0
    hybrid_score: float = 0.0

    def to_context_section(self) -> ContextSection:
        return ContextSection(
            id=self.chunk_id,
            quote=self.quote,
            facts=list(self.facts) if self.facts else [self.quote],
            topic=self.topic,
            source=self.source,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResponderResponse:
    """Structured output returned by the Closed-Context Responder Agent."""

    answer: str
    answered: bool
    citations: list[Citation] = field(default_factory=list)
    uncertainty_note: str | None = None
    model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "answered": self.answered,
            "citations": [citation.to_dict() for citation in self.citations],
            "uncertainty_note": self.uncertainty_note,
            "model": self.model,
        }


@dataclass(frozen=True)
class Violation:
    """A grounding violation detected by the Judge Agent."""

    claim: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class JudgeVerdict:
    """Structured audit result returned by the Reviewer / Validator (Judge) Agent."""

    verdict: str  # "APPROVE" | "REVISE" | "REJECT"
    is_grounded: bool
    violations: list[Violation] = field(default_factory=list)
    feedback_for_responder: str | None = None
    adjusted_answer: str | None = None
    deterministic_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "is_grounded": self.is_grounded,
            "violations": [violation.to_dict() for violation in self.violations],
            "feedback_for_responder": self.feedback_for_responder,
            "adjusted_answer": self.adjusted_answer,
            "deterministic_only": self.deterministic_only,
        }


@dataclass(frozen=True)
class HistoryEntry:
    """Single step audit record in the Orchestrator execution trace."""

    step: str
    iteration: int
    status: str
    elapsed_ms: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorkflowState:
    """Full traceable state managed by the Multi-Agent Orchestrator."""

    raw_text: str
    question: str
    rewritten_question: str | None = None
    interaction_id: int | None = None
    extracted_context: ExtractedContext | None = None
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    candidate_response: ResponderResponse | None = None
    judge_result: JudgeVerdict | None = None
    iteration: int = 0
    max_iterations: int = 3
    status: str = "INIT"
    history: list[HistoryEntry] = field(default_factory=list)
    final_output: ResponderResponse | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "rewritten_question": self.rewritten_question,
            "interaction_id": self.interaction_id,
            "status": self.status,
            "iteration": self.iteration,
            "max_iterations": self.max_iterations,
            "extracted_context": (
                self.extracted_context.to_dict()
                if self.extracted_context is not None
                else None
            ),
            "retrieved_chunks": [chunk.to_dict() for chunk in self.retrieved_chunks],
            "candidate_response": (
                self.candidate_response.to_dict()
                if self.candidate_response is not None
                else None
            ),
            "judge_result": (
                self.judge_result.to_dict()
                if self.judge_result is not None
                else None
            ),
            "history": [entry.to_dict() for entry in self.history],
            "final_output": (
                self.final_output.to_dict()
                if self.final_output is not None
                else None
            ),
        }
