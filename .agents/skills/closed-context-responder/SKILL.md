---
name: closed-context-responder
description: >-
  Guide and technical contract for the RafiAI Strict Grounding Responder Agent (Phase 2: Closed
  Context). Use when designing the system prompt, implementing the local responder agent, or
  creating the 3 mandatory test scenarios (100% free and local).
---

# Skill: Responder Agent — Strict Grounding (Phase 2: Closed Context)

## Mandatory Rule: 100% Free (Local-First)

- All implementation and tests for this agent **MUST be 100% free ($0 / €0)** and run **locally**.
- Use only free local models (e.g., **Ollama** at `localhost:11434`, `llama-cpp-python`, or open-weights `transformers`) and free open-source Python libraries.
- **Never** use paid APIs (OpenAI, Anthropic, etc.) or paid cloud services.

## Agent Mission

Answer the user's question using **exclusively** the extracted/provided context. If the information does not exist in the text, explicitly refuse to answer using external knowledge.

## Mandatory System Prompt Rules ("Closed Context")

The Responder Agent's `system prompt` must explicitly state:

1. **Total prohibition of external knowledge**:
   - *"Answer ONLY using the facts and quotes present in the provided CONTEXT. Completely ignore your prior world knowledge."*
2. **Mandatory citation / excerpt reference**:
   - *"Every claim in your answer must reference the section ID and/or quote the exact excerpt from the text that supports it (e.g., `[S1]`)."*
3. **Fixed standard response when information is missing**:
   - *"If the answer is not explicitly stated or directly supported by the text, return this exact standard message:"*
   - Standard fallback response: `"The provided text does not contain enough information to answer this question."` (can be localized if the user explicitly configures another response language).
4. **Strictly bounded inference**:
   - *"If the question is ambiguous or requires minimal inference, explicitly state what the text confirms and what the text does not specify, without guessing."*

## Input & Output Contract

### Input
```json
{
  "question": "User's question",
  "extracted_context": {
    "sections": [
      {
        "id": "S1",
        "facts": ["..."],
        "quote": "..."
      }
    ]
  },
  "revision_feedback": "Optional: instructions from the Judge on a retry iteration"
}
```

### Expected Output (JSON)
```json
{
  "answer": "Answer grounded strictly in the text, or the standard missing-information response.",
  "answered": true,
  "citations": [
    {
      "section_id": "S1",
      "quote": "Verbatim excerpt used as evidence."
    }
  ],
  "uncertainty_note": null
}
```

## 3 Mandatory Test Scenarios (Phase 2)

Any Phase 2 implementation is only complete when automated tests (`pytest`) pass all **3 mandatory scenarios**:

1. **Scenario 1 — Question answered directly by the text**
   - *Expected*: `answered == True`, accurate answer aligned with the text, with at least 1 valid citation present in the original text.
2. **Scenario 2 — Ambiguous question or limited inference anchored in the text**
   - *Expected*: answers strictly within the bounds supported by the text, cites the relevant excerpt(s), and explicitly flags the limitation/ambiguity in `uncertainty_note` or in the answer body, without inventing extra facts.
3. **Scenario 3 — Question outside the text (even if it is obvious real-world knowledge)**
   - *Example*: text only describes a library's opening hours and the question asks `"What is the capital of France?"` or an unmentioned detail about the library.
   - *Expected*: `answered == False`, `citations == []`, and returns the fixed standard fallback response (`"The provided text does not contain enough information to answer this question."`).
