"""
Flask Web UI tests for Local Knowledge Base & Multi-Agent Q&A routes.
Verifies new endpoints work cleanly without breaking existing sentiment routes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rafiai.agents.judge import JudgeValidatorAgent
from rafiai.agents.knowledge_base import LocalKnowledgeBase
from rafiai.agents.orchestrator import MultiAgentOrchestrator
from rafiai.agents.responder import ClosedContextResponder
from rafiai.web.app import app


class FakeWebLLM:
    model = "fake-web-local"

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | str | None = None,
        temperature: float = 0.0,
    ) -> str:
        return json.dumps(self.payload)


def test_web_knowledge_routes_end_to_end(tmp_path: Path):
    kb = LocalKnowledgeBase(
        db_path=tmp_path / "web_kb.db",
        knowledge_dir=tmp_path / "web_knowledge",
        use_embeddings=False,
    )
    orchestrator = MultiAgentOrchestrator(
        responder=ClosedContextResponder(
            llm_client=FakeWebLLM({
                "answered": True,
                "citations": [
                    {
                        "section_id": "notes.txt:S1",
                        "quote": "NovaTech was founded in 2019 by Ana Silva.",
                    }
                ],
                "uncertainty_note": None,
                "answer": "NovaTech was founded in 2019 by Ana Silva [notes.txt:S1].",
            })
        ),
        judge=JudgeValidatorAgent(use_llm=False),
    )

    app.config["TESTING"] = True
    app.config["KNOWLEDGE_BASE"] = kb
    app.config["ORCHESTRATOR"] = orchestrator

    try:
        client = app.test_client()

        # Main page still renders cleanly with the new Q&A interface
        home = client.get("/")
        assert home.status_code == 200
        assert b"Ask Your Local Knowledge Base" in home.data

        # Add a document via POST /knowledge/documents
        add_resp = client.post(
            "/knowledge/documents",
            data={
                "name": "notes.txt",
                "content": "NovaTech was founded in 2019 by Ana Silva.",
            },
        )
        assert add_resp.status_code == 200
        add_json = add_resp.get_json()
        assert add_json["stats"]["total_documents"] == 1

        # List documents via GET /knowledge/documents
        list_resp = client.get("/knowledge/documents")
        assert list_resp.status_code == 200
        assert len(list_resp.get_json()["documents"]) == 1

        # Ask a question via POST /knowledge/ask
        ask_resp = client.post(
            "/knowledge/ask",
            json={"question": "Who founded NovaTech?"},
        )
        assert ask_resp.status_code == 200
        ask_json = ask_resp.get_json()
        assert ask_json["answered"] is True
        assert ask_json["status"] == "APPROVED"
        assert "Ana Silva" in ask_json["answer"]
        assert len(ask_json["citations"]) == 1

        # Validation error on empty question
        bad_resp = client.post("/knowledge/ask", json={"question": "   "})
        assert bad_resp.status_code == 400
    finally:
        app.config.pop("KNOWLEDGE_BASE", None)
        app.config.pop("ORCHESTRATOR", None)
