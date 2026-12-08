"""Ollama LLM provider connecting to local Ollama instance."""
import time
from typing import Any, Dict, List, Optional
import requests
from requests.exceptions import ConnectionError, Timeout, RequestException

from configs.config import get_settings
from configs.logger import setup_logger, OperationTimer
from generation.llm_interface import LLMInterface, LLMMessage, LLMResponse

logger = setup_logger("ollama_provider")


class OllamaProvider(LLMInterface):
    """Local Ollama client implementing LLMInterface."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout_seconds: Optional[int] = None,
        context_window: Optional[int] = None
    ):
        settings = get_settings()
        self.base_url = (base_url or settings.llm.base_url).rstrip("/")
        self.model = model or settings.llm.model
        self.default_temperature = (
            temperature if temperature is not None else settings.llm.temperature
        )
        self.default_max_tokens = max_tokens or settings.llm.max_tokens
        self.timeout_seconds = timeout_seconds or settings.llm.timeout_seconds
        self.context_window = context_window or getattr(settings.llm, "context_window", 4096)

        # Check connectivity and model availability
        if not self.check_health():
            logger.warning(
                f"Could not connect to Ollama at {self.base_url}. Ensure Ollama is running (`ollama serve`)."
            )
        elif not self.is_model_available(self.model):
            logger.warning(
                f"Model '{self.model}' not found in local Ollama repository. Run `ollama pull {self.model}`."
            )
        else:
            logger.info(f"Ollama provider ready with model '{self.model}' at {self.base_url}")

    def check_health(self) -> bool:
        """Pings Ollama /api/tags endpoint to check if daemon is running."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def is_model_available(self, model_name: str) -> bool:
        """Queries local models in Ollama to verify availability."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                models_data = resp.json().get("models", [])
                for m in models_data:
                    name = m.get("name", "")
                    if name == model_name or name.startswith(f"{model_name}:"):
                        return True
            return False
        except Exception as e:
            logger.warning(f"Error checking model availability: {e}")
            return False

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> LLMResponse:
        """Sends a text completion request to Ollama /api/generate."""
        temp = temperature if temperature is not None else self.default_temperature
        tokens_limit = max_tokens or self.default_max_tokens

        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temp,
                "num_predict": tokens_limit,
                "num_ctx": self.context_window,
                "num_thread": 8,
            }
        }
        if system_prompt:
            payload["system"] = system_prompt

        start_time = time.perf_counter()
        try:
            with OperationTimer(logger, "ollama_generate"):
                resp = requests.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                    timeout=self.timeout_seconds
                )

            if resp.status_code != 200:
                raise RuntimeError(
                    f"Ollama API error {resp.status_code}: {resp.text}"
                )

            data = resp.json()
            latency = time.perf_counter() - start_time
            response_text = data.get("response", "").strip()

            return LLMResponse(
                content=response_text,
                model=self.model,
                latency_seconds=round(latency, 4),
                raw_response=data,
                finish_reason="stop" if data.get("done") else "unknown"
            )

        except ConnectionError as e:
            logger.error(f"Cannot connect to Ollama at {self.base_url}: {e}")
            raise ConnectionError(f"Failed to connect to Ollama at {self.base_url}: {e}") from e
        except Timeout as e:
            logger.error(f"Ollama generation timed out after {self.timeout_seconds}s: {e}")
            raise Timeout(f"Ollama generation timed out: {e}") from e
        except Exception as e:
            logger.error(f"Ollama generation failed: {e}", exc_info=True)
            raise

    def chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> LLMResponse:
        """Sends a multi-turn chat request to Ollama /api/chat."""
        temp = temperature if temperature is not None else self.default_temperature
        tokens_limit = max_tokens or self.default_max_tokens

        formatted_messages = [
            {"role": m.role, "content": m.content}
            for m in messages
        ]

        payload = {
            "model": self.model,
            "messages": formatted_messages,
            "stream": False,
            "options": {
                "temperature": temp,
                "num_predict": tokens_limit,
                "num_ctx": self.context_window,
                "num_thread": 8,
            }
        }

        start_time = time.perf_counter()
        try:
            with OperationTimer(logger, "ollama_chat"):
                resp = requests.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=self.timeout_seconds
                )

            if resp.status_code != 200:
                raise RuntimeError(f"Ollama chat error {resp.status_code}: {resp.text}")

            data = resp.json()
            latency = time.perf_counter() - start_time
            content = data.get("message", {}).get("content", "").strip()

            return LLMResponse(
                content=content,
                model=self.model,
                latency_seconds=round(latency, 4),
                raw_response=data,
                finish_reason="stop" if data.get("done") else "unknown"
            )

        except Exception as e:
            logger.error(f"Ollama chat request failed: {e}", exc_info=True)
            raise

