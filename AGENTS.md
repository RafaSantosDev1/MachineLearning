---
description: Global project rules for RafiAI's Local-First and 100% Free multi-agent architecture.
---

# RafiAI — Global Project Rules (Local-First & 100% Free)

## 1. Non-Negotiable Rule: 100% Free & Local-First

Everything designed, recommended, installed, or implemented in this project **MUST be 100% free ($0 / €0)** and run **locally** on the user's machine:

- **FORBIDDEN**:
  - Paid APIs or any service requiring a credit card/billing (e.g., OpenAI API, Anthropic API, paid Cohere, etc.).
  - Proprietary cloud services, subscriptions, paid tiers, or dependencies with restrictive commercial licenses.
  - Sending user data to paid external servers.
- **ALLOWED (100% free, open-source, and local)**:
  - Local models via **Ollama** (e.g., `llama3.2`, `qwen2.5`, `mistral`, `gemma2`, `phi3`), **llama.cpp / llama-cpp-python**, or **Hugging Face `transformers` / `sentence-transformers`** with free open-weights models.
  - Open-source Python libraries: `scikit-learn`, `nltk`, `pandas`, `numpy`, `Flask`, `pydantic`, `sqlite3`, `pytest`, `langgraph` (local open-source), or a pure-Python state machine.
  - Offline/local execution with zero recurring costs.

Before suggesting any library, model, or tool, every agent must verify and guarantee that it is **100% free** and runnable locally.

---

## 2. Proposed Multi-Agent Architecture (Local-First)

The system for answering user questions strictly based on user-provided text is split into **4 agents with strict responsibilities**:

1. **Extractor / Structurer Agent** (`extractor-architect`)
   - Receives raw text submitted by the user.
   - Cleans irrelevant noise without altering or inventing facts.
   - Segments the text into key sections/facts and returns structured JSON with IDs and verbatim quotes.
2. **Responder Agent — Strict Grounding** (`grounding-responder`)
   - Receives the user's question and **only** the extracted context.
   - Answers strictly based on that context and cites the supporting excerpt(s).
   - If the information does not exist in the text, explicitly returns the standard missing-information response.
3. **Reviewer / Validator Agent — Judge** (`judge-validator`)
   - Compares the generated answer against the original text and extracted quotes.
   - Detects hallucinations or claims external to the text.
   - Returns a structured verdict (`APPROVE`, `REVISE`, or `REJECT`), a list of violations, and corrective instructions (or a safe adjusted answer).
4. **Orchestrator — State Machine / Graph** (`workflow-orchestrator`)
   - Controls state transitions (`EXTRACT → RESPOND → VALIDATE → RETRY/FINISH`), conversation state, and a maximum iteration limit (`max_iterations`) to prevent infinite loops.
   - Produces an auditable final output and a deterministic safe fallback if the retry limit is reached.

---

## 3. Initial Focus — Phase 2: Responder Agent ("Closed Context")

The first implementation milestone focuses on the **Responder Agent** with a **Closed-Context** rule:

- **Mandatory System Prompt Rules**:
  1. Strictly forbid any external knowledge outside the provided text.
  2. Require explicit reference to the text excerpt/citation supporting the answer.
  3. Define a fixed standard response when the information is missing from the text (e.g., `"The provided text does not contain enough information to answer this question."`).
- **3 Mandatory Test Scenarios**:
  1. **Direct answer**: a question explicitly answered by the text.
  2. **Ambiguous / limited inference**: a question requiring caution or minimal inference strictly anchored in the text, without extrapolation.
  3. **Out of text**: a question whose answer exists in the real world but is **not** in the text (must refuse to answer using external knowledge).

---

## 4. Available Workspace Skills & Agents

- **Skills** (`.agents/skills/`):
  - `free-local-only` — Mandatory 100% free and local-first policy.
  - `text-extractor-agent` — Specification and contract for the Extractor Agent.
  - `closed-context-responder` — Phase 2 specification and Strict Grounding rules.
  - `grounding-judge-agent` — Fidelity auditing and hallucination validation specification.
  - `multi-agent-orchestrator` — State machine/graph and iteration-control specification.
- **Agents** (`.agents/agents/`):
  - `extractor-architect.md`
  - `grounding-responder.md`
  - `judge-validator.md`
  - `workflow-orchestrator.md`
