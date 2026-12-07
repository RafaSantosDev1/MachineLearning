"""
4. Orchestrator — Local-First State Machine / Graph (100% Free).

Coordinates:
- Single-text flow:
    EXTRACT -> RESPOND -> VALIDATE -> (REVISE retry up to max_iterations | APPROVE | REJECT | FALLBACK_SAFE)
- Multi-Turn Hybrid RAG + Learning flow:
    [REWRITE (if follow-up)] -> RETRIEVE (TF-IDF + Local Embeddings + ML Reranker)
    -> RESPOND -> VALIDATE -> (REVISE | APPROVE | REJECT | FALLBACK_SAFE)
    -> [MEMORY + LEARNING STORE LOG]

Guarantees:
- Explicit `max_iterations` cap to prevent infinite loops
- Deterministic safe fallback (never leaks ungrounded answers)
- Complete local step-by-step execution history for observability & learning
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from rafiai.agents.extractor import TextExtractorAgent
from rafiai.agents.judge import JudgeValidatorAgent
from rafiai.agents.knowledge_base import LocalKnowledgeBase
from rafiai.agents.memory import ConversationMemory, QueryRewriter
from rafiai.agents.prompts import STANDARD_NO_INFO_RESPONSE
from rafiai.agents.responder import ClosedContextResponder
from rafiai.agents.schemas import (
    ExtractedContext,
    HistoryEntry,
    ResponderResponse,
    WorkflowState,
)

if TYPE_CHECKING:
    from rafiai.agents.learning import QALearningStore


class MultiAgentOrchestrator:
    """
    Explicit pure-Python State Machine coordinating all RafiAI agents,
    multi-turn conversation memory, and local learning feedback logging.
    """

    def __init__(
        self,
        extractor: TextExtractorAgent | None = None,
        responder: ClosedContextResponder | None = None,
        judge: JudgeValidatorAgent | None = None,
        query_rewriter: QueryRewriter | None = None,
        max_iterations: int = 3,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        self.extractor = extractor or TextExtractorAgent()
        self.responder = responder or ClosedContextResponder()
        self.judge = judge or JudgeValidatorAgent()
        self.query_rewriter = query_rewriter
        self.max_iterations = max_iterations

    def _safe_refusal(self, uncertainty_note: str | None = None) -> ResponderResponse:
        return ResponderResponse(
            answer=STANDARD_NO_INFO_RESPONSE,
            answered=False,
            citations=[],
            uncertainty_note=uncertainty_note,
            model=self.responder.llm_client.model,
        )

    def _run_respond_validate_loop(
        self,
        state: WorkflowState,
        context: ExtractedContext,
        audit_text: str,
        effective_question: str,
    ) -> WorkflowState:
        revision_feedback: str | None = None

        while state.iteration < state.max_iterations:
            state.iteration += 1

            # --- RESPOND ---
            t0 = time.perf_counter()
            candidate = self.responder.respond(
                question=effective_question,
                context=context,
                revision_feedback=revision_feedback,
            )
            respond_ms = round((time.perf_counter() - t0) * 1000, 2)

            state.candidate_response = candidate
            state.status = "RESPONDED"
            state.history.append(
                HistoryEntry(
                    step="RESPOND",
                    iteration=state.iteration,
                    status="ANSWERED" if candidate.answered else "REFUSED",
                    elapsed_ms=respond_ms,
                    details={
                        "citation_count": len(candidate.citations),
                        "used_feedback": revision_feedback is not None,
                    },
                )
            )

            # --- VALIDATE (Judge) ---
            t1 = time.perf_counter()
            verdict = self.judge.validate(
                raw_text=audit_text,
                question=effective_question,
                candidate=candidate,
            )
            judge_ms = round((time.perf_counter() - t1) * 1000, 2)

            state.judge_result = verdict
            state.history.append(
                HistoryEntry(
                    step="VALIDATE",
                    iteration=state.iteration,
                    status=verdict.verdict,
                    elapsed_ms=judge_ms,
                    details={
                        "is_grounded": verdict.is_grounded,
                        "violation_count": len(verdict.violations),
                        "deterministic_only": verdict.deterministic_only,
                    },
                )
            )

            if verdict.verdict == "APPROVE":
                state.status = "APPROVED"
                state.final_output = candidate
                return state

            if verdict.verdict == "REJECT":
                state.status = "SAFE_REFUSAL"
                state.final_output = self._safe_refusal()
                return state

            # verdict == "REVISE"
            state.status = "REVISED"
            revision_feedback = verdict.feedback_for_responder or (
                "Fix grounding violations and rely strictly on verbatim facts from the text."
            )

        # Max iterations exhausted without APPROVE -> deterministic safe fallback
        state.status = "FALLBACK_SAFE"
        state.final_output = self._safe_refusal(
            uncertainty_note=(
                f"Reached max_iterations ({state.max_iterations}) without Judge approval; "
                "returned safe fallback response."
            )
        )
        state.history.append(
            HistoryEntry(
                step="FALLBACK_SAFE",
                iteration=state.iteration,
                status="FALLBACK_SAFE",
                elapsed_ms=0.0,
                details={"reason": "max_iterations_exhausted"},
            )
        )
        return state

    def run_on_text(
        self,
        raw_text: str,
        question: str,
        source: str = "",
    ) -> WorkflowState:
        """
        Full 4-agent workflow on a single user-provided text:
        EXTRACT -> RESPOND -> VALIDATE -> (RETRY | FINISH | FALLBACK)
        """
        state = WorkflowState(
            raw_text=raw_text,
            question=question.strip(),
            max_iterations=self.max_iterations,
            status="INIT",
        )

        # --- EXTRACT ---
        t0 = time.perf_counter()
        extracted = self.extractor.extract(raw_text, source=source, question=state.question)
        extract_ms = round((time.perf_counter() - t0) * 1000, 2)

        state.extracted_context = extracted
        state.history.append(
            HistoryEntry(
                step="EXTRACT",
                iteration=0,
                status="EXTRACTED" if extracted.sections else "EMPTY",
                elapsed_ms=extract_ms,
                details={
                    "section_count": len(extracted.sections),
                    "warnings": extracted.metadata.get("warnings", []),
                },
            )
        )

        if not extracted.sections or not state.question:
            state.status = "FALLBACK_NO_INFO"
            state.final_output = self._safe_refusal()
            return state

        state.status = "EXTRACTED"
        return self._run_respond_validate_loop(
            state=state,
            context=extracted,
            audit_text=extracted.cleaned_text,
            effective_question=state.question,
        )

    def run_on_knowledge_base(
        self,
        question: str,
        knowledge_base: LocalKnowledgeBase,
        top_k: int = 5,
        semantic_weight: float = 0.65,
        memory: ConversationMemory | None = None,
        learning_store: QALearningStore | None = None,
    ) -> WorkflowState:
        """
        Full Multi-Agent Hybrid RAG workflow over persistent local knowledge:
        [REWRITE] -> RETRIEVE -> RESPOND -> VALIDATE -> [MEMORY + LEARNING LOG]
        """
        state = WorkflowState(
            raw_text="",
            question=question.strip(),
            max_iterations=self.max_iterations,
            status="INIT",
        )

        effective_question = state.question

        # --- OPTIONAL MULTI-TURN QUERY REWRITE ---
        if memory is not None and not memory.is_empty() and state.question:
            rewriter = self.query_rewriter or QueryRewriter(llm_client=self.responder.llm_client)
            if rewriter.needs_rewrite(state.question, memory):
                t_rw = time.perf_counter()
                rewritten = rewriter.rewrite(state.question, memory)
                rw_ms = round((time.perf_counter() - t_rw) * 1000, 2)
                if rewritten and rewritten.strip().lower() != state.question.lower():
                    effective_question = rewritten.strip()
                    state.rewritten_question = effective_question
                    state.history.append(
                        HistoryEntry(
                            step="REWRITE",
                            iteration=0,
                            status="REWRITTEN",
                            elapsed_ms=rw_ms,
                            details={
                                "original": state.question,
                                "rewritten": effective_question,
                            },
                        )
                    )

        # --- RETRIEVE ---
        t0 = time.perf_counter()
        context, chunks = knowledge_base.build_context(
            question=effective_question,
            top_k=top_k,
            semantic_weight=semantic_weight,
        )
        retrieve_ms = round((time.perf_counter() - t0) * 1000, 2)

        state.extracted_context = context
        state.retrieved_chunks = chunks
        state.raw_text = context.cleaned_text
        state.history.append(
            HistoryEntry(
                step="RETRIEVE",
                iteration=0,
                status="RETRIEVED" if chunks else "EMPTY",
                elapsed_ms=retrieve_ms,
                details={
                    "chunk_count": len(chunks),
                    "retrieval_mode": context.metadata.get("retrieval_mode"),
                    "sources": context.metadata.get("sources", []),
                },
            )
        )

        if not context.sections or not effective_question:
            state.status = "FALLBACK_NO_INFO"
            state.final_output = self._safe_refusal()
        else:
            state.status = "RETRIEVED"
            state = self._run_respond_validate_loop(
                state=state,
                context=context,
                audit_text=context.cleaned_text,
                effective_question=effective_question,
            )

        # --- UPDATE CONVERSATION MEMORY ---
        if memory is not None and state.final_output is not None and state.question:
            memory.add_turn(
                question=state.rewritten_question or state.question,
                answer=state.final_output.answer,
                answered=state.final_output.answered,
                sources=context.metadata.get("sources", []),
            )

        # --- RECORD INTERACTION & KNOWLEDGE GAP IN LEARNING STORE ---
        if learning_store is not None and state.question:
            state.interaction_id = learning_store.record_interaction(
                state=state,
                rewritten_question=state.rewritten_question,
            )

        return state
