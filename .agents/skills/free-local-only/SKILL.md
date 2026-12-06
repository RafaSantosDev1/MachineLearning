---
name: free-local-only
description: >-
  Mandatory zero-cost (100% free) and Local-First policy for all agents in the RafiAI project.
  Always apply this skill before choosing models, libraries, frameworks, databases, or testing tools.
---

# Mandatory Policy: 100% Free & Local-First

## Fundamental Rule

**Everything designed, configured, installed, or executed in this project MUST be 100% free ($0 / €0), with no paid APIs, no subscriptions, and no credit card required.**

## STRICTLY FORBIDDEN

- Paid APIs or pay-per-token services (OpenAI, Anthropic, paid Google Gemini API, Cohere, paid Mistral API, etc.).
- Cloud services with paid plans, credit limits, or vendor lock-in (paid Pinecone, paid cloud vector databases, paid SaaS platforms).
- Libraries or models with commercial licenses requiring payment for local use or learning.
- Any code or setup requiring `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or other paid API keys.

## Recommended 100% Free & Local Stack

1. **Local Inference / LLMs ($0)**:
   - **Ollama** (local execution over HTTP at `http://localhost:11434`, free open-weights models such as `qwen2.5:3b`, `llama3.2:3b`, `gemma2:2b`, `phi3:mini`, `mistral`).
   - **llama.cpp / `llama-cpp-python`** with free GGUF models from Hugging Face.
   - **Hugging Face `transformers`** (open-source models running on local CPU/GPU).
2. **NLP / Retrieval / Preprocessing ($0)**:
   - Pure Python, `re`, `json`, `nltk`, `scikit-learn` (TF-IDF / cosine similarity), `sentence-transformers` (local open-source, optional).
3. **Orchestration & Schema Validation ($0)**:
   - Explicit pure-Python state machine (`dataclasses` / `TypedDict` / `enum`) or `pydantic` / `langgraph` (local open-source).
4. **Storage, Web & Testing ($0)**:
   - `sqlite3`, local CSV/JSON files, `Flask`, `pytest`.

## Mandatory Verification Checklist

Before finishing any task or recommendation, confirm:
- [ ] Total execution cost = **$0 / €0** (100% free)?
- [ ] Runs **100% locally** without relying on paid API keys?
- [ ] All Python dependencies are free and open-source?
- [ ] Automated tests (`pytest`) can run offline/locally at zero cost?
