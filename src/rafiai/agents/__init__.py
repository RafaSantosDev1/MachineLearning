"""
Local-First, 100% Free Multi-Agent, Hybrid RAG, Memory & ML Learning modules for RafiAI.
"""

from rafiai.agents.extractor import TextExtractorAgent, clean_raw_text, read_file_text
from rafiai.agents.judge import JudgeValidatorAgent
from rafiai.agents.knowledge_base import LocalKnowledgeBase
from rafiai.agents.learning import (
    LEARNED_KNOWLEDGE_FILENAME,
    QALearningStore,
    RetrievalReranker,
    extract_chunk_features,
)
from rafiai.agents.local_llm import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    LocalLLMError,
    OllamaClient,
)
from rafiai.agents.memory import ConversationMemory, ConversationTurn, QueryRewriter
from rafiai.agents.orchestrator import MultiAgentOrchestrator
from rafiai.agents.prompts import (
    JUDGE_SYSTEM_PROMPT,
    RESPONDER_SYSTEM_PROMPT,
    STANDARD_NO_INFO_RESPONSE,
)
from rafiai.agents.responder import ClosedContextResponder
from rafiai.agents.schemas import (
    Citation,
    ContextSection,
    ExtractedContext,
    HistoryEntry,
    JudgeVerdict,
    ResponderResponse,
    RetrievedChunk,
    Violation,
    WorkflowState,
)

__all__ = [
    "Citation",
    "ClosedContextResponder",
    "ContextSection",
    "ConversationMemory",
    "ConversationTurn",
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_OLLAMA_HOST",
    "DEFAULT_OLLAMA_MODEL",
    "ExtractedContext",
    "HistoryEntry",
    "JUDGE_SYSTEM_PROMPT",
    "JudgeValidatorAgent",
    "JudgeVerdict",
    "LEARNED_KNOWLEDGE_FILENAME",
    "LocalKnowledgeBase",
    "LocalLLMError",
    "MultiAgentOrchestrator",
    "OllamaClient",
    "QALearningStore",
    "QueryRewriter",
    "RESPONDER_SYSTEM_PROMPT",
    "ResponderResponse",
    "RetrievalReranker",
    "RetrievedChunk",
    "STANDARD_NO_INFO_RESPONSE",
    "TextExtractorAgent",
    "Violation",
    "WorkflowState",
    "clean_raw_text",
    "extract_chunk_features",
    "read_file_text",
]
