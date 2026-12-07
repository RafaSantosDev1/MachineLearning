"""
Interactive CLI for RafiAI's Local Multi-Agent Conversational Knowledge Q&A + ML Learning Loop.
100% Free ($0) & Local-First (Ollama llama3.2 + nomic-embed-text + SQLite + TF-IDF + scikit-learn Reranker).
"""

from __future__ import annotations

from pathlib import Path

from rafiai.agents.knowledge_base import LocalKnowledgeBase, get_default_project_root
from rafiai.agents.learning import QALearningStore, RetrievalReranker
from rafiai.agents.local_llm import LocalLLMError
from rafiai.agents.memory import ConversationMemory
from rafiai.agents.orchestrator import MultiAgentOrchestrator
from rafiai.agents.schemas import WorkflowState


def _print_workflow_result(state: WorkflowState) -> None:
    if state.rewritten_question:
        print(f"\n[Understood follow-up as: \"{state.rewritten_question}\"]")

    final = state.final_output
    if final is None:
        print("\nNo answer produced.")
        return

    print(f"\nAnswer: {final.answer}")
    if final.uncertainty_note:
        print(f"Uncertainty note: {final.uncertainty_note}")

    if final.citations:
        print("\nVerified citations:")
        for citation in final.citations:
            print(f'  - [{citation.section_id}] "{citation.quote}"')

    verdict_label = state.judge_result.verdict if state.judge_result else "N/A"
    retrieval_mode = (
        state.extracted_context.metadata.get("retrieval_mode", "single_text")
        if state.extracted_context
        else "none"
    )
    print(
        f"\n[Status: {state.status} | Judge: {verdict_label} | "
        f"Iterations: {state.iteration}/{state.max_iterations} | Mode: {retrieval_mode}]"
    )

    if state.retrieved_chunks:
        print("Top retrieved chunks:")
        for chunk in state.retrieved_chunks[:3]:
            print(
                f"  - {chunk.chunk_id} "
                f"(score={chunk.hybrid_score:.2f}, sem={chunk.semantic_score:.2f}, kw={chunk.keyword_score:.2f})"
            )


def _prompt_quick_feedback(
    state: WorkflowState,
    learning_store: QALearningStore,
    kb: LocalKnowledgeBase,
) -> None:
    if state.interaction_id is None:
        return

    choice = input("\nFeedback [y=Helpful / n=Wrong / t=Teach correct fact / Enter=Skip]: ").strip().lower()
    if not choice:
        return

    if choice in {"y", "yes", "1"}:
        res = learning_store.submit_feedback(state.interaction_id, is_helpful=True)
        print(f"Saved 👍 feedback! Labeled ML training rows: {res['total_labeled_ml_rows']}")
    elif choice in {"n", "no", "2"}:
        res = learning_store.submit_feedback(state.interaction_id, is_helpful=False)
        print(f"Saved 👎 feedback! Labeled ML training rows: {res['total_labeled_ml_rows']}")
        teach_now = input("Want to teach the right fact now? (y/N): ").strip().lower()
        if teach_now in {"y", "yes"}:
            fact = input("Enter the verified fact to remember: ").strip()
            if fact:
                taught = learning_store.teach_fact(state.rewritten_question or state.question, fact, kb)
                print(f"Learned! Saved into {taught['source']} ({taught['chunk_count']} total learned chunks).")
    elif choice in {"t", "teach", "3"}:
        fact = input("Enter the verified fact to remember: ").strip()
        if fact:
            taught = learning_store.teach_fact(state.rewritten_question or state.question, fact, kb)
            print(f"Learned! Saved into {taught['source']} ({taught['chunk_count']} total learned chunks).")


def _add_knowledge_snippet(kb: LocalKnowledgeBase) -> None:
    name = input("\nDocument name (e.g. notes/my_notes.md): ").strip()
    if not name:
        print("Cancelled: document name cannot be empty.")
        return

    print("Paste the text content below. Press Enter on an empty line to save:\n")
    lines: list[str] = []
    while True:
        line = input()
        if not line.strip():
            if lines:
                break
            continue
        lines.append(line)

    raw_text = "\n".join(lines).strip()
    if not raw_text:
        print("Cancelled: text was empty.")
        return

    result = kb.save_document_file(name, raw_text)
    print(
        f"\nSaved '{result['source']}' ({result['chunk_count']} chunk(s), "
        f"embeddings={'yes' if result['embeddings_generated'] else 'keyword-only'})."
    )


def _teach_interactive(learning_store: QALearningStore, kb: LocalKnowledgeBase) -> None:
    topic = input("\nTopic or question to teach: ").strip()
    if not topic:
        print("Cancelled.")
        return
    fact = input("Verified fact / answer to save: ").strip()
    if not fact:
        print("Cancelled.")
        return

    result = learning_store.teach_fact(topic, fact, kb)
    print(
        f"Learned and indexed into '{result['source']}' "
        f"({result['chunk_count']} chunks, embeddings={'yes' if result['embeddings_generated'] else 'no'})."
    )


def _run_single_text_qa(orchestrator: MultiAgentOrchestrator) -> None:
    print("\nPaste your reference text below. Press Enter on an empty line to finish:\n")
    lines: list[str] = []
    while True:
        line = input()
        if not line.strip():
            if lines:
                break
            continue
        lines.append(line)

    raw_text = "\n".join(lines).strip()
    if not raw_text:
        print("No text provided.")
        return

    while True:
        question = input("\nAsk a question (or 'back' to return): ").strip()
        if question.lower() in {"back", "exit"}:
            break
        if not question:
            continue
        try:
            state = orchestrator.run_on_text(raw_text, question)
            _print_workflow_result(state)
        except LocalLLMError as error:
            print(f"\n[Local LLM Error] {error}")
            break


def run_knowledge_qa_cli() -> None:
    """
    Main CLI entrypoint for Option 4: Multi-Turn Local Knowledge Q&A + ML Learning Loop.
    """
    print("\n===========================================================")
    print("  RafiAI - Multi-Turn Local Knowledge Q&A & ML Learning")
    print("===========================================================")

    reranker = RetrievalReranker()
    kb = LocalKnowledgeBase(reranker=reranker)
    learning_store = QALearningStore()
    memory = ConversationMemory(max_turns=6)

    print(f"Syncing local knowledge folder (recursive, including PDFs): {kb.knowledge_dir}")
    sync_summary = kb.ingest_directory()
    print(
        f"Knowledge ready: {sync_summary['total_documents']} document(s), "
        f"{sync_summary['total_chunks']} chunk(s) | "
        f"Search: {'Hybrid TF-IDF + Local Embeddings' if sync_summary['embeddings_used'] else 'TF-IDF'} | "
        f"ML Reranker: {'ACTIVE' if reranker.is_trained() else 'not trained yet'}"
    )

    orchestrator = MultiAgentOrchestrator()

    print("\nCommands: ask any question (follow-ups are remembered!), or:")
    print("  /docs            - list indexed documents")
    print("  /add             - save a new document to data/knowledge/")
    print("  /sync            - re-scan data/knowledge/ (including subfolders & PDFs)")
    print("  /teach           - teach RafiAI a new verified fact immediately")
    print("  /gaps            - view unanswered questions (knowledge gaps)")
    print("  /train-reranker  - train local scikit-learn Reranker from 👍/👎 feedback")
    print("  /stats           - view learning & ML stats")
    print("  /export          - export approved Q&A pairs as local JSONL")
    print("  /clear           - reset multi-turn conversation memory")
    print("  /paste           - one-off single-text Q&A (without saving)")
    print("  exit             - return to main menu")

    while True:
        user_input = input("\nQuestion or command: ").strip()
        if not user_input:
            continue

        lower = user_input.lower()
        if lower == "exit":
            print("Returning to RafiAI main menu.")
            break

        if lower == "/docs":
            docs = kb.list_documents()
            if not docs:
                print("No documents indexed yet. Use /add or drop files in data/knowledge/.")
            else:
                print("\nIndexed local documents:")
                for doc in docs:
                    print(
                        f"  - {doc['source']} ({doc['chunk_count']} chunks, "
                        f"{doc['embedded_chunks']} embedded, updated {doc['updated_at']})"
                    )
            continue

        if lower == "/add":
            _add_knowledge_snippet(kb)
            continue

        if lower == "/sync":
            summary = kb.ingest_directory(prune_missing=True)
            print(
                f"Synced! Ingested: {len(summary['ingested'])}, "
                f"Unchanged: {len(summary['unchanged'])}, "
                f"Total docs: {summary['total_documents']} ({summary['total_chunks']} chunks)."
            )
            continue

        if lower == "/teach":
            _teach_interactive(learning_store, kb)
            continue

        if lower == "/gaps":
            gaps = learning_store.list_knowledge_gaps(status="open")
            if not gaps:
                print("No open knowledge gaps right now!")
            else:
                print("\nOpen knowledge gaps (questions RafiAI could not answer yet):")
                for gap in gaps:
                    print(f"  #{gap['id']}: {gap['question']} ({gap['created_at']})")
            continue

        if lower == "/train-reranker":
            report = learning_store.train_reranker(reranker)
            print(f"\nReranker training: {report['message']}")
            if report.get("trained"):
                print(
                    f"  Samples: {report['sample_count']} "
                    f"(+{report['positive_count']} / -{report['negative_count']}) | "
                    f"Train Acc: {report['training_accuracy']:.2%}"
                    + (f" | CV F1: {report['cv_f1']:.2%}" if report.get("cv_f1") is not None else "")
                )
            continue

        if lower == "/stats":
            stats = learning_store.get_learning_stats(reranker)
            print("\nLocal Learning Stats:")
            print(f"  Total Q&A interactions:  {stats['total_interactions']}")
            print(f"  Helpful (👍) / Wrong (👎): {stats['helpful_count']} / {stats['wrong_count']}")
            print(f"  Open knowledge gaps:     {stats['open_knowledge_gaps']}")
            print(f"  Resolved gaps:           {stats['resolved_knowledge_gaps']}")
            print(f"  Labeled ML chunk rows:   {stats['labeled_ml_rows']}")
            print(f"  ML Reranker trained:     {stats['reranker_trained']}")
            continue

        if lower == "/export":
            out_path = Path(get_default_project_root()) / "data" / "approved_qa_dataset.jsonl"
            res = learning_store.export_approved_jsonl(out_path)
            print(f"Exported {res['exported_count']} approved Q&A pair(s) to {res['file_path']}.")
            continue

        if lower == "/clear":
            memory.clear()
            print("Conversation memory cleared.")
            continue

        if lower == "/paste":
            _run_single_text_qa(orchestrator)
            continue

        try:
            state = orchestrator.run_on_knowledge_base(
                user_input,
                kb,
                memory=memory,
                learning_store=learning_store,
            )
            _print_workflow_result(state)
            _prompt_quick_feedback(state, learning_store, kb)
        except LocalLLMError as error:
            print(f"\n[Local LLM Error] {error}")


if __name__ == "__main__":
    run_knowledge_qa_cli()
