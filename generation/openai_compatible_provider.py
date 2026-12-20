"""OpenAI-compatible REST LLM provider (Groq, Gemini OpenAI endpoint, OpenRouter, etc.) and factory."""
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import requests
from requests.exceptions import ConnectionError, Timeout

from configs.config import Settings, get_settings
from configs.logger import OperationTimer, setup_logger
from generation.llm_interface import LLMInterface, LLMMessage, LLMResponse
from generation.ollama_provider import OllamaProvider

logger = setup_logger("openai_compatible_provider")

_OLLAMA_DEFAULT_URL = "http://localhost:11434"
_OLLAMA_DEFAULT_MODEL = "qwen2.5:3b"
_REASONING_MODEL_MARKERS = ("gpt-oss", "qwen3", "deepseek-r1", "o1", "o3", "o4")


def _is_reasoning_model(model_name: str) -> bool:
    """Returns True when model_name is a reasoning model whose CoT counts toward max_tokens."""
    lower = (model_name or "").strip().lower()
    return any(marker in lower for marker in _REASONING_MODEL_MARKERS)


@dataclass(frozen=True)
class ProviderPreset:
    """Default endpoint, model, and fallback API key env var for a provider."""
    display_name: str
    default_base_url: str
    default_model: str
    env_key_names: tuple[str, ...]


PROVIDER_PRESETS: Dict[str, ProviderPreset] = {
    "groq": ProviderPreset(
        display_name="Groq",
        default_base_url="https://api.groq.com/openai/v1",
        default_model="openai/gpt-oss-20b",
        env_key_names=("GROQ_API_KEY",),
    ),
    "gemini": ProviderPreset(
        display_name="Gemini",
        default_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        default_model="gemini-2.5-flash",
        env_key_names=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    ),
    "openai_compatible": ProviderPreset(
        display_name="OpenAI-Compatible API",
        default_base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        env_key_names=("OPENAI_API_KEY",),
    ),
}


@dataclass(frozen=True)
class ResolvedLLMConfig:
    """Resolved runtime LLM settings after applying provider-specific defaults."""
    provider: str
    display_name: str
    base_url: str
    model: str
    api_key: Optional[str]
    temperature: float
    max_tokens: int
    context_window: int
    timeout_seconds: int


def resolve_llm_config(settings: Optional[Settings] = None) -> ResolvedLLMConfig:
    """Resolves effective LLM provider settings without leaking or mutating global defaults."""
    cfg = (settings or get_settings()).llm
    provider = (cfg.provider or "ollama").strip().lower()

    if provider == "ollama":
        return ResolvedLLMConfig(
            provider="ollama",
            display_name="Ollama",
            base_url=cfg.base_url.rstrip("/"),
            model=cfg.model,
            api_key=None,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            context_window=cfg.context_window,
            timeout_seconds=cfg.timeout_seconds,
        )

    preset = PROVIDER_PRESETS.get(provider)
    if preset is None:
        raise ValueError(
            f"Unsupported LLM provider '{cfg.provider}'. "
            f"Expected 'ollama' or one of: {', '.join(sorted(PROVIDER_PRESETS))}."
        )

    raw_base_url = (cfg.base_url or "").strip().rstrip("/")
    base_url = (
        preset.default_base_url
        if not raw_base_url or raw_base_url == _OLLAMA_DEFAULT_URL
        else raw_base_url
    )

    raw_model = (cfg.model or "").strip()
    model = (
        preset.default_model
        if not raw_model or raw_model == _OLLAMA_DEFAULT_MODEL
        else raw_model
    )

    api_key = (cfg.api_key or "").strip() or None
    if not api_key:
        for env_name in preset.env_key_names:
            candidate = os.getenv(env_name, "").strip()
            if candidate:
                api_key = candidate
                break

    return ResolvedLLMConfig(
        provider=provider,
        display_name=preset.display_name,
        base_url=base_url,
        model=model,
        api_key=api_key,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        context_window=cfg.context_window,
        timeout_seconds=cfg.timeout_seconds,
    )


class OpenAICompatibleProvider(LLMInterface):
    """REST client for OpenAI-compatible Chat Completions APIs (Groq, Gemini, OpenRouter, etc.)."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout_seconds: Optional[int] = None,
        provider_label: Optional[str] = None,
    ):
        resolved = resolve_llm_config()
        self.base_url = (base_url or resolved.base_url).rstrip("/")
        self.model = model or resolved.model
        self.api_key = (api_key if api_key is not None else resolved.api_key) or ""
        self.default_temperature = (
            temperature if temperature is not None else resolved.temperature
        )
        self.default_max_tokens = max_tokens or resolved.max_tokens
        self.timeout_seconds = timeout_seconds or resolved.timeout_seconds
        self.provider_label = provider_label or resolved.display_name

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _fetch_models(self, timeout: float = 4.0) -> Optional[List[str]]:
        if not self.api_key:
            return None
        try:
            resp = requests.get(
                f"{self.base_url}/models",
                headers=self._headers(),
                timeout=timeout,
            )
            if resp.status_code != 200:
                logger.warning(f"{self.provider_label} /models returned HTTP {resp.status_code}")
                return None
            data = resp.json().get("data", [])
            return [str(item.get("id", "")) for item in data if item.get("id")]
        except Exception as exc:
            logger.warning(f"Error querying {self.provider_label} /models: {exc}")
            return None

    def check_health(self) -> bool:
        """Verifies API key presence and endpoint reachability."""
        return self._fetch_models() is not None

    def is_model_available(self, model_name: str) -> bool:
        """Checks whether model_name is listed by the provider's /models endpoint."""
        models = self._fetch_models()
        if not models:
            return False
        target = model_name.strip()
        return any(
            m == target or m.endswith(f"/{target}") or m.startswith(f"{target}:")
            for m in models
        )

    def _build_chat_payload(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float],
        token_limit: int,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature if temperature is not None else self.default_temperature,
            "max_tokens": token_limit,
            "stream": False,
        }
        # Reasoning models spend max_tokens on internal reasoning before emitting content;
        # keep reasoning_effort low so citations and full answers are never starved.
        if _is_reasoning_model(self.model):
            payload["reasoning_effort"] = "low"
        return payload

    def _post_chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            json=payload,
            timeout=self.timeout_seconds,
        )
        if (
            resp.status_code == 400
            and "reasoning_effort" in payload
            and "reasoning_effort" in resp.text.lower()
        ):
            fallback_payload = {k: v for k, v in payload.items() if k != "reasoning_effort"}
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=fallback_payload,
                timeout=self.timeout_seconds,
            )
        if resp.status_code != 200:
            raise RuntimeError(
                f"{self.provider_label} API error {resp.status_code}: {resp.text[:400]}"
            )
        return resp.json()

    @staticmethod
    def _extract_visible_content(choice: Dict[str, Any]) -> str:
        raw = str(choice.get("message", {}).get("content") or "")
        # Strip inline <think>...</think> blocks if a reasoning provider uses raw format
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
        return cleaned.strip()

    def chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Sends a chat completion request to {base_url}/chat/completions."""
        if not self.api_key:
            raise RuntimeError(
                f"{self.provider_label} API key is not configured. "
                "Set LLM__API_KEY or the provider API key environment variable."
            )

        requested_tokens = max_tokens or self.default_max_tokens
        effective_tokens = (
            max(requested_tokens, 2048) if _is_reasoning_model(self.model) else requested_tokens
        )
        payload = self._build_chat_payload(messages, temperature, effective_tokens)

        start_time = time.perf_counter()
        try:
            with OperationTimer(logger, f"{self.provider_label.lower()}_chat"):
                data = self._post_chat(payload)

            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"{self.provider_label} returned no completion choices.")

            first = choices[0]
            content = self._extract_visible_content(first)
            finish_reason = first.get("finish_reason") or "stop"

            # Retry once with a higher token ceiling if reasoning/length starved visible content
            if not content:
                retry_tokens = max(effective_tokens * 2, 3072)
                logger.warning(
                    f"{self.provider_label} returned empty content (finish_reason={finish_reason}); "
                    f"retrying once with max_tokens={retry_tokens}."
                )
                retry_payload = self._build_chat_payload(messages, temperature, retry_tokens)
                data = self._post_chat(retry_payload)
                choices = data.get("choices") or []
                if choices:
                    first = choices[0]
                    content = self._extract_visible_content(first)
                    finish_reason = first.get("finish_reason") or "stop"

            if not content:
                raise RuntimeError(
                    f"{self.provider_label} returned an empty response (finish_reason={finish_reason})."
                )

            latency = time.perf_counter() - start_time
            return LLMResponse(
                content=content,
                model=self.model,
                latency_seconds=round(latency, 4),
                raw_response=data,
                finish_reason=finish_reason,
            )
        except ConnectionError as exc:
            logger.error(f"Cannot connect to {self.provider_label} at {self.base_url}: {exc}")
            raise ConnectionError(
                f"Failed to connect to {self.provider_label} at {self.base_url}: {exc}"
            ) from exc
        except Timeout as exc:
            logger.error(
                f"{self.provider_label} generation timed out after {self.timeout_seconds}s: {exc}"
            )
            raise Timeout(f"{self.provider_label} generation timed out: {exc}") from exc

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Executes single-turn generation over the chat completions endpoint."""
        messages: List[LLMMessage] = []
        if system_prompt:
            messages.append(LLMMessage(role="system", content=system_prompt))
        messages.append(LLMMessage(role="user", content=prompt))
        return self.chat(messages=messages, temperature=temperature, max_tokens=max_tokens)


def create_llm_provider(settings: Optional[Settings] = None) -> LLMInterface:
    """Instantiates the configured LLM provider (local Ollama by default)."""
    resolved = resolve_llm_config(settings)
    if resolved.provider == "ollama":
        return OllamaProvider(
            base_url=resolved.base_url,
            model=resolved.model,
            temperature=resolved.temperature,
            max_tokens=resolved.max_tokens,
            timeout_seconds=resolved.timeout_seconds,
            context_window=resolved.context_window,
        )

    return OpenAICompatibleProvider(
        base_url=resolved.base_url,
        model=resolved.model,
        api_key=resolved.api_key,
        temperature=resolved.temperature,
        max_tokens=resolved.max_tokens,
        timeout_seconds=resolved.timeout_seconds,
        provider_label=resolved.display_name,
    )
