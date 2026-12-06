---
name: multi-agent-orchestrator
description: >-
  Guide and technical contract for the RafiAI Orchestrator (State Machine / Graph). Use when
  designing or implementing the flow across Extractor, Responder, and Judge, state management,
  anti-infinite-loop iteration caps, and safe fallback handling (100% free and local).
---

# Skill: Orchestrator (Local-First State Machine / Graph)

## Mandatory Rule: 100% Free (Local-First)

- All orchestration **MUST be 100% free ($0 / €0)** and run **locally**.
- Prefer an **explicit pure-Python state machine** (zero paid dependencies, maximum transparency for learning and debugging) or open-source `langgraph` executed 100% locally.
- **Never** rely on paid cloud orchestration or paid observability services (e.g., paid LangSmith or paid cloud APIs).

## Agent Mission

Coordinate the sequential and conditional execution of agents, maintain traceable state across steps, enforce strict iteration limits to **prevent infinite loops**, and always guarantee a safe, auditable final output.

## State Machine (Graph)

```text
[START]
   │
   ▼
[EXTRACT] ──(empty / invalid text)──► [FALLBACK_NO_INFO] ──► [END]
   │
   ▼
[RESPOND] (iteration += 1)
   │
   ▼
[VALIDATE (Judge)]
   ├── verdict == APPROVE ──────────────────────────────► [FINISH] ──► [END]
   ├── verdict == REJECT  ──────────────────────────────► [SAFE_REFUSAL] ──► [END]
   └── verdict == REVISE:
         ├── iteration < max_iterations ──► [RESPOND] (with feedback_for_responder)
         └── iteration >= max_iterations ─► [FALLBACK_SAFE] ──► [END]
```

## Conversation State Structure (`WorkflowState`)

```json
{
  "raw_text": "Raw user text",
  "question": "Current question",
  "extracted_context": null,
  "candidate_response": null,
  "judge_result": null,
  "iteration": 0,
  "max_iterations": 3,
  "status": "INIT | EXTRACTED | RESPONDED | APPROVED | REVISED | FALLBACK | ERROR",
  "history": [],
  "final_output": null
}
```

## Mandatory Safeguards

1. **Infinite-loop protection**: Explicit `max_iterations` cap (recommended default: `2` or `3`), checked before every transition back to `RESPOND`.
2. **Safe fallback**: If `max_iterations` is exhausted without Judge approval, **never** return an ungrounded answer; return the safe standard missing-information/uncertainty response or the Judge's validated `adjusted_answer`.
3. **Local observability**: Record each state transition in `history` (agent name, iteration, verdict, elapsed time in ms) to support learning, debugging, and inspection via the CLI or Flask Web UI.
4. **Guaranteed zero cost**: Every node in the graph invokes exclusively free local components.
