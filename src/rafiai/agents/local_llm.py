"""
100% Free, Local-First LLM & Embedding client powered by Ollama (http://127.0.0.1:11434).
Uses only Python's standard library (urllib + json) — zero paid APIs, zero external costs.
"""

from __future__ import annotations

import json
from typing import Any, Protocol
import urllib.error
import urllib.request


DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2:latest"
DEFAULT_EMBED_MODEL = "nomic-embed-text:latest"


class LocalLLMError(RuntimeError):
    """Raised when the local LLM engine cannot be reached or returns invalid output."""


class LocalLLMBackend(Protocol):
    """Minimal interface for local LLM backends (enables easy mocking in unit tests)."""

    model: str

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | str | None = None,
        temperature: float = 0.0,
    ) -> str:
        ...


class LocalEmbeddingBackend(Protocol):
    """Minimal interface for local embedding backends (enables offline unit tests)."""

    embed_model: str

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        ...


def _normalize_model_name(name: str) -> str:
    clean = name.strip().lower()
    return clean if ":" in clean else f"{clean}:latest"


class OllamaClient:
    """
    HTTP client for a local Ollama server (chat + local embeddings).
    Strictly restricted to local execution (100% free).
    """

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        embed_model: str = DEFAULT_EMBED_MODEL,
        host: str = DEFAULT_OLLAMA_HOST,
        timeout: int = 120,
    ) -> None:
        self.model = model
        self.embed_model = embed_model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def is_available(self) -> bool:
        """Returns True if the local Ollama server responds on /api/tags."""
        try:
            self.list_models()
            return True
        except LocalLLMError:
            return False

    def list_models(self) -> list[str]:
        """Lists locally installed Ollama models."""
        url = f"{self.host}/api/tags"
        request = urllib.request.Request(url, method="GET")

        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LocalLLMError(
                f"Could not connect to local Ollama server at {self.host}. "
                "Make sure Ollama is running locally (e.g., `ollama serve`)."
            ) from exc

        return [item["name"] for item in payload.get("models", []) if "name" in item]

    def has_model(self, model_name: str) -> bool:
        """Returns True if `model_name` is installed in the local Ollama instance."""
        try:
            installed = {_normalize_model_name(name) for name in self.list_models()}
        except LocalLLMError:
            return False
        return _normalize_model_name(model_name) in installed

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | str | None = None,
        temperature: float = 0.0,
    ) -> str:
        """
        Sends a chat completion request to the local Ollama instance.
        Uses stream=False and optional JSON / JSON Schema enforcement.
        """
        url = f"{self.host}/api/chat"
        body: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": temperature,
            },
        }

        if json_schema is not None:
            body["format"] = json_schema

        data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise LocalLLMError(
                f"Local Ollama returned HTTP {exc.code} for model '{self.model}': {details}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LocalLLMError(
                f"Failed to query local Ollama at {self.host}. "
                f"Check that Ollama is running and model '{self.model}' is installed "
                f"(`ollama pull {self.model}`)."
            ) from exc

        message = payload.get("message", {})
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LocalLLMError("Local Ollama returned an empty response.")

        return content.strip()

    def embed(
        self,
        texts: list[str],
        model: str | None = None,
    ) -> list[list[float]]:
        """
        Generates local dense vector embeddings via Ollama's /api/embed endpoint.
        100% free and local (default: nomic-embed-text:latest).
        """
        if not texts:
            return []

        target_model = model or self.embed_model
        url = f"{self.host}/api/embed"
        body = {
            "model": target_model,
            "input": texts,
        }

        data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise LocalLLMError(
                f"Local Ollama embedding error HTTP {exc.code} for model '{target_model}': {details}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LocalLLMError(
                f"Failed to generate local embeddings via Ollama at {self.host}. "
                f"Make sure Ollama is running and run `ollama pull {target_model}`."
            ) from exc

        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise LocalLLMError(
                f"Unexpected embedding response from Ollama for model '{target_model}'."
            )

        return [[float(val) for val in vector] for vector in embeddings]
