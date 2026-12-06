---
name: text-extractor-agent
description: >-
  Guide and technical contract for the RafiAI Extractor / Structurer Agent. Use when designing,
  implementing, or testing raw text cleaning, segmentation into key facts, and structured JSON
  context generation with verbatim quotes (100% free and local).
---

# Skill: Extractor / Structurer Agent

## Mandatory Rule: 100% Free (Local-First)

- The entire implementation of this agent **MUST be 100% free ($0 / €0)** and run **locally**.
- Use only standard Python (`re`, `json`, `dataclasses`), free open-source libraries (`nltk`, `scikit-learn`, `pydantic`), and, if an LLM is needed, only free local models (e.g., Ollama / `llama.cpp`).
- **Never** use paid APIs or external paid services.

## Agent Mission

Receive raw text submitted by the user, remove noise without losing or distorting meaning, split the content into key sections/facts, and return **structured JSON** containing traceable IDs and verbatim quotes.

## Responsibility Boundaries

- **DOES**:
  - Normalize whitespace, excessive line breaks, control characters, and repetitive boilerplate/noise.
  - Split clean text into blocks/sections or atomic facts with unique identifiers (`S1`, `S2`, ...).
  - Preserve **verbatim quotes** (`quote`) exactly as they appear in the original text (for downstream auditing by the Judge).
  - Return valid, structured JSON output.
- **DOES NOT**:
  - Answer the user's question.
  - Add external knowledge or "fill in" missing information.
  - Paraphrase in a way that alters numbers, dates, names, or negations.

## Input & Output Contract

### Input
```json
{
  "raw_text": "Raw text submitted by the user...",
  "question": "Optional question to prioritize relevant excerpts"
}
```

### Expected Output (JSON)
```json
{
  "cleaned_text": "Cleaned text without technical noise.",
  "sections": [
    {
      "id": "S1",
      "topic": "Short summary of the section topic",
      "facts": [
        "Fact extracted faithfully from the excerpt."
      ],
      "quote": "Verbatim excerpt taken from the original text."
    }
  ],
  "metadata": {
    "section_count": 1,
    "language": "en",
    "warnings": []
  }
}
```

## Verification Criteria

1. Every returned `quote` exists verbatim (or after trivial whitespace normalization) in `raw_text`.
2. No fact contains details absent from `raw_text`.
3. Empty or noise-only inputs return `sections: []` and an explicit warning in `metadata.warnings`, without crashing.
4. Everything runs locally at **$0 cost**.
