# RafiAI Local Multi-Agent and Hybrid RAG Guide

## Core Local-First Policy
RafiAI runs 100% locally and 100% free ($0), without paid APIs, cloud subscriptions, or external billing.
Local chat generation uses Ollama with llama3.2:latest, and local semantic embeddings use Ollama with nomic-embed-text:latest.

## The Four Specialized Agents
The Extractor Agent cleans raw noise from documents (.txt, .md, .pdf, .csv, .json) and splits them into traceable sections with verbatim quotes without inventing facts.
The Responder Agent uses a Closed-Context rule: it answers strictly from retrieved excerpts, requires verbatim citations, and refuses with a fixed standard message when the information is missing.
The Judge Agent audits candidate answers in two layers: a deterministic Python check for verbatim quotes and a local LLM check for external knowledge, contradictions, or over-inference.
The Orchestrator Agent runs a pure-Python state machine with a strict max_iterations limit to prevent infinite loops and guarantees a safe fallback if retries fail.

## Hybrid Search and ML Reranking
Hybrid retrieval combines TF-IDF keyword matching (exact names, numbers, and terms) with dense semantic embeddings (meaning and paraphrases such as "work from home" matching "work remotely").
When users give thumbs-up or thumbs-down feedback on answers, RafiAI stores retrieval features in SQLite and trains a local scikit-learn Logistic Regression reranker to improve chunk ranking over time.
Users can also teach RafiAI new verified facts directly, which are appended to learned_knowledge.md and indexed immediately for future questions.
