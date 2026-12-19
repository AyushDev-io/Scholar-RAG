"""Generation components: LLM interfaces, Ollama provider, and RAG answer generators."""
from .llm_interface import LLMInterface, LLMResponse
from .ollama_provider import OllamaProvider
from .openai_compatible_provider import OpenAICompatibleProvider, create_llm_provider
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
    "CitationValidator",
    "CitationRecord",
    "CitationSummary",
    "GroundedAnswerGenerator",
    "GroundedAnswerRecord",
    "ContextBudgetInfo",
    "INSUFFICIENT_EVIDENCE_REFUSAL",
    "GROUNDED_SYSTEM_PROMPT",
]


