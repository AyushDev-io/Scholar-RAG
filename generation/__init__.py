"""Generation components: LLM interfaces, Ollama provider, and RAG answer generators."""
from .llm_interface import LLMInterface, LLMResponse
from .ollama_provider import OllamaProvider
from .answer_generator import BaselineAnswerGenerator, GeneratedAnswer
from .citation_validator import CitationValidator, CitationRecord, CitationSummary
from .grounded_answer_generator import (
    GroundedAnswerGenerator,
    GroundedAnswerRecord,
    ContextBudgetInfo,
    INSUFFICIENT_EVIDENCE_REFUSAL,
    GROUNDED_SYSTEM_PROMPT,
)

__all__ = [
    "LLMInterface",
    "LLMResponse",
    "OllamaProvider",
    "BaselineAnswerGenerator",
    "GeneratedAnswer",
    "CitationValidator",
    "CitationRecord",
    "CitationSummary",
    "GroundedAnswerGenerator",
    "GroundedAnswerRecord",
    "ContextBudgetInfo",
    "INSUFFICIENT_EVIDENCE_REFUSAL",
    "GROUNDED_SYSTEM_PROMPT",
]


