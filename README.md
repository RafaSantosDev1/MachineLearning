# RafiAI — Local-First AI, Multi-Agent & Machine Learning Project

> **Core Policy:** Everything in this project is **100% free ($0)** and runs **100% locally** on your machine (no paid APIs, no cloud subscriptions).

## Quick Start

```powershell
.\.venv\Scripts\Activate.ps1

python -m rafiai.main
```

From the menu, you can choose:
1. **Development Mode** — Train, tune, and evaluate the classic ML sentiment model.
2. **Usage Mode** — Run sentiment predictions in the terminal and save feedback.
3. **Web Interface** — Start the local Flask web app at `http://127.0.0.1:5000` (includes **Multi-Turn Knowledge Q&A**, **Knowledge Base Manager**, **Learning & Knowledge Gaps / ML Reranker**, Sentiment Training, and Admin panel).
4. **Local Multi-Agent Knowledge Q&A (Hybrid RAG + Learning)** — Have multi-turn conversations over your saved files in `data/knowledge/` (supports `.txt`, `.md`, `.pdf`, `.csv`, `.json` across subfolders), teach new facts, and train your local ML Reranker from 👍/👎 feedback!

---

## Project Structure (Simple Overview)

```text
MachineLearning/
├── AGENTS.md                        # Global rules (100% Free & Local-First + Multi-Agent design)
├── README.md                        # Project guide & quick commands
├── pyproject.toml                   # Python package configuration & dependencies
├── requirements.txt                 # Web dependency (Flask)
│
├── .agents/                         # Workspace agent blueprints & skills
│   ├── agents/                      # Role definitions for each specialized agent
│   │   ├── extractor-architect.md   # 1. Extractor / Structurer Agent
│   │   ├── grounding-responder.md   # 2. Strict Grounding Responder Agent
│   │   ├── judge-validator.md       # 3. Reviewer / Validator (Judge) Agent
│   │   └── workflow-orchestrator.md # 4. State Machine / Graph Orchestrator
│   └── skills/                      # Rules & contracts followed by the agents
│       ├── free-local-only/         # Mandatory 100% free ($0) & local-only policy
│       ├── text-extractor-agent/    # Raw text cleaning & JSON extraction contract
│       ├── closed-context-responder/# Closed-context prompt & 3-scenario test rules
│       ├── grounding-judge-agent/   # Hallucination check & verdict contract
│       └── multi-agent-orchestrator/# State machine & anti-infinite-loop safeguards
│
├── src/rafiai/                      # Main Python application
│   ├── main.py                      # Main CLI menu (all 4 modes)
│   │
│   ├── agents/                      # Local Multi-Agent, Hybrid RAG & Learning System (100% Free)
│   │   ├── schemas.py               # Shared dataclasses (Citation, ExtractedContext, JudgeVerdict, WorkflowState...)
│   │   ├── local_llm.py             # Local Ollama client for chat + embeddings (stdlib only)
│   │   ├── prompts.py               # Closed-Context Responder & Judge system prompts
│   │   ├── extractor.py             # 1. Extractor Agent (.txt/.md/.pdf/.csv/.json + overlap chunking)
│   │   ├── knowledge_base.py        # Recursive SQLite store + Hybrid Search (TF-IDF + Embeddings + ML Reranker)
│   │   ├── memory.py                # Multi-turn ConversationMemory & follow-up QueryRewriter
│   │   ├── learning.py              # QALearningStore (👍/👎, knowledge gaps, Teach Fact, JSONL) + scikit-learn Reranker
│   │   ├── responder.py             # 2. Closed-Context Responder Agent (strict verbatim citations)
│   │   ├── judge.py                 # 3. Judge / Validator Agent (deterministic + local LLM audit)
│   │   ├── orchestrator.py          # 4. State Machine Orchestrator (retries + safe fallback + memory + logging)
│   │   └── cli.py                   # Interactive Multi-Turn CLI (/docs, /add, /sync, /teach, /gaps, /train-reranker...)
│   │
│   ├── data_loader.py               # Loads CSV datasets for classic ML sentiment model
│   ├── preprocessing.py             # Text cleaning, negation tags, lemmatization & TF-IDF
│   ├── train.py                     # Naive Bayes & Logistic Regression model builders
│   ├── evaluation.py                # Cross-validation, GridSearchCV & error analysis
│   ├── development.py               # End-to-end training & evaluation pipeline
│   ├── predict.py                   # Sentiment prediction with probabilities
│   ├── model_storage.py             # Save/load trained joblib model
│   ├── feedback_storage.py          # SQLite storage for sentiment feedback
│   └── web/                         # Flask local web interface (app.py, templates, CSS)
│
├── data/
│   ├── knowledge/                   # Drop .txt/.md/.pdf/.csv/.json files here (subfolders supported!)
│   │   ├── novatech_handbook.txt    # Starter sample document
│   │   ├── library_policy.txt       # Starter sample document
│   │   ├── learned_knowledge.md     # Auto-created when you teach RafiAI new verified facts
│   │   └── guides/                  # Starter local study guides (ML, Python, Multi-Agent RAG)
│   ├── knowledge.db                 # Local SQLite store with extracted chunks & float32 embeddings
│   ├── qa_feedback.db               # Local SQLite store for 👍/👎 feedback, ML features & knowledge gaps
│   ├── training.csv / testing.csv / validation.csv
│   └── feedback.db                  # Local SQLite sentiment feedback store
│
├── models/
│   ├── rafiai_model.joblib          # Trained classic ML sentiment model
│   └── reranker_model.joblib        # Trained local scikit-learn Retrieval Reranker (created after feedback)
├── documentation/                   # Personal ML study notes
└── tests/                           # Automated pytest suite (unit + live local Ollama tests)
```

---

## Multi-Agent, Multi-Turn & Local ML Learning Architecture

```text
[One-time Ingestion — Recursive folder + PDFs + Taught Facts]
data/knowledge/**/*.{txt,md,pdf,csv,json} ──► 1. Extractor Agent ──► SQLite (data/knowledge.db)
                                              (overlap chunking)     (chunks + nomic-embed-text vectors)

[Multi-Turn Conversation & Grounded Answering]
Conversation History + User Question
        │
        ▼
[0. Query Rewriter]          → Resolves follow-ups ("it / they / that") for natural chat
        │
        ▼
[1. Hybrid Retriever + Local ML Reranker]
        │  Combines TF-IDF + local embeddings + your trained scikit-learn Reranker!
        ▼
[2. Responder Agent] ──► [3. Judge Agent] ──► [4. Orchestrator (retries + safe fallback)]
        │
        ▼
[Local Learning Loop (`data/qa_feedback.db`)]
   ├── 👍 / 👎 Feedback  ──► Labels chunk features ──► Train local `scikit-learn` Reranker
   ├── Unanswered Qs     ──► Logged automatically in `knowledge_gaps` queue
   └── ✏️ Teach Fact      ──► Saved into `learned_knowledge.md` & embedded immediately
```

---

## Local Ollama Models Required (100% Free)

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

---

## Running Tests & Interactive Modes

```powershell
# Run the full test suite (classic ML + all 4 agents + Hybrid RAG + Memory + Learning + Web UI)
pytest -v

# Launch the interactive Multi-Turn Knowledge Q&A + Learning CLI directly
python -m rafiai.agents.cli

# Or launch the full menu (including Web UI at http://127.0.0.1:5000)
python -m rafiai.main
```
