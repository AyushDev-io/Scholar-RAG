"""Abstract, provider-independent LLM interface."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class LLMMessage(BaseModel):
    """Represents a chat message with role and text content."""
    role: str  # "system", "user", "assistant"
    content: str


class LLMResponse(BaseModel):
    """Encapsulates response text, token usage, latency, and model metadata."""
    content: str
    model: str
    latency_seconds: float
    raw_response: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None


class LLMInterface(ABC):
    """Abstract interface defining the contract for LLM inference providers."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> LLMResponse:
        """Generates completion for a given prompt."""
        pass

    @abstractmethod
    def chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> LLMResponse:
        """Conducts a chat exchange given conversation history."""
        pass

    @abstractmethod
    def check_health(self) -> bool:
        """Verifies that the provider is reachable and responsive."""
        pass

    @abstractmethod
    def is_model_available(self, model_name: str) -> bool:
        """Checks whether the requested model is downloaded and ready."""
        pass

