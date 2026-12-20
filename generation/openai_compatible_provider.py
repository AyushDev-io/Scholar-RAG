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
_GROQ_FALLBACK_CANDIDATES = (
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "qwen/qwen3-32b",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
)


class UpstreamLLMError(RuntimeError):
    """Structured upstream REST API error preserving HTTP status and error code."""

    def __init__(self, message: str, status_code: int = 500, code: str = "generation_failure"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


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
        model_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        target_model = model_override or self.model
        payload: Dict[str, Any] = {
            "model": target_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature if temperature is not None else self.default_temperature,
            "max_tokens": token_limit,
            "stream": False,
        }
        # Reasoning models spend max_tokens on internal reasoning before emitting content;
        # keep reasoning_effort low so citations and full answers are never starved.
        if _is_reasoning_model(target_model):
            payload["reasoning_effort"] = "low"
        return payload

    def _send_chat_request(self, payload: Dict[str, Any]) -> requests.Response:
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
        return resp

    def _get_groq_fallback_models(self) -> List[str]:
        if self.provider_label.lower() != "groq":
            return []
        installed = self._fetch_models(timeout=3.0) or []
        installed_set = set(installed)
        candidates: List[str] = []
        for candidate in _GROQ_FALLBACK_CANDIDATES:
            if candidate != self.model and (not installed_set or candidate in installed_set):
                candidates.append(candidate)
        return candidates

    @staticmethod
    def _shrink_messages_for_budget(
        messages: List[LLMMessage], keep_ratio: float = 0.65
    ) -> List[LLMMessage]:
        """Trims lower-ranked context blocks from the user prompt to fit strict TPM caps."""
        shrunk: List[LLMMessage] = []
        for idx, msg in enumerate(messages):
            if idx != len(messages) - 1 or msg.role != "user":
                shrunk.append(msg)
                continue

            text = msg.content
            sep = "\n\n--------------------\n\n"
            q_marker = "\n\nQuestion:"
            if sep in text and q_marker in text:
                context_part, question_part = text.split(q_marker, 1)
                blocks = context_part.split(sep)
                if len(blocks) > 2:
                    # Keep the earlier (higher-ranked) blocks and drop trailing blocks
                    keep_count = max(2, int((len(blocks) - 1) * keep_ratio))
                    trimmed = sep.join(blocks[:keep_count]) + sep + "Question: " + question_part.lstrip()
                    shrunk.append(LLMMessage(role=msg.role, content=trimmed))
                    continue

            max_chars = max(1200, int(len(text) * keep_ratio))
            if len(text) > max_chars:
                head = text[: int(max_chars * 0.65)]
                tail = text[-int(max_chars * 0.35) :]
                shrunk.append(LLMMessage(role=msg.role, content=f"{head}\n...\n{tail}"))
            else:
                shrunk.append(msg)
        return shrunk

    @staticmethod
    def _estimate_request_tokens(messages: List[LLMMessage], token_limit: int) -> int:
        # Scientific text with citations/numbers averages ~3 chars/token conservatively
        total_chars = sum(len(m.content) for m in messages)
        return (total_chars // 3) + token_limit + 120

    def _raise_for_status_error(self, resp: requests.Response) -> None:
        detail = resp.text[:400]
        if resp.status_code in (413, 429):
            raise UpstreamLLMError(
                f"{self.provider_label} token/rate limit reached. Please wait a few seconds or lower context size and retry.",
                status_code=429,
                code="rate_limited",
            )
        if resp.status_code in (401, 403):
            raise UpstreamLLMError(
                f"{self.provider_label} API authentication failed ({resp.status_code}).",
                status_code=503,
                code="generation_failure",
            )
        raise UpstreamLLMError(
            f"{self.provider_label} API error {resp.status_code}: {detail}",
            status_code=503 if resp.status_code >= 500 else 500,
            code="generation_failure",
        )

    def _post_chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float],
        token_limit: int,
    ) -> tuple[Dict[str, Any], str]:
        active_messages = messages
        active_limit = token_limit

        # Proactively stay under Groq free-tier 8,000 TPM ceiling before sending
        if self.provider_label.lower() == "groq":
            est = self._estimate_request_tokens(active_messages, active_limit)
            if est > 7200 and active_limit > 1024:
                active_limit = 1024
                est = self._estimate_request_tokens(active_messages, active_limit)
            if est > 7200:
                active_messages = self._shrink_messages_for_budget(active_messages, keep_ratio=0.70)

        payload = self._build_chat_payload(active_messages, temperature, active_limit)
        resp = self._send_chat_request(payload)
        if resp.status_code == 200:
            return resp.json(), self.model

        # Handle payload-size / TPM rejections (413), rate limits (429), and upstream 5xx
        if resp.status_code in (413, 429) or resp.status_code >= 500:
            logger.warning(
                f"{self.provider_label} returned HTTP {resp.status_code} for model '{self.model}': {resp.text[:200]}"
            )
            # 1. Shrink prompt context + cap completion tokens on 413 or size-triggered 429
            is_size_429 = resp.status_code == 429 and "too large" in resp.text.lower()
            if resp.status_code == 413 or is_size_429:
                for ratio, cap in ((0.65, 900), (0.45, 768)):
                    shrunk_msgs = self._shrink_messages_for_budget(active_messages, keep_ratio=ratio)
                    shrunk_payload = self._build_chat_payload(shrunk_msgs, temperature, min(active_limit, cap))
                    shrunk_resp = self._send_chat_request(shrunk_payload)
                    if shrunk_resp.status_code == 200:
                        return shrunk_resp.json(), self.model
                    resp = shrunk_resp
                    if resp.status_code not in (413, 429):
                        break

            # 2. On Groq free tier, each model has an independent TPM bucket; try sibling models
            for alt_model in self._get_groq_fallback_models():
                alt_msgs = (
                    self._shrink_messages_for_budget(active_messages, keep_ratio=0.65)
                    if resp.status_code == 413
                    else active_messages
                )
                alt_limit = min(active_limit, 900) if resp.status_code == 413 else active_limit
                alt_payload = self._build_chat_payload(
                    alt_msgs, temperature, alt_limit, model_override=alt_model
                )
                alt_resp = self._send_chat_request(alt_payload)
                if alt_resp.status_code == 200:
                    logger.info(f"Groq fallback model '{alt_model}' succeeded after HTTP {resp.status_code}.")
                    return alt_resp.json(), alt_model

            # 3. Short backoff retry on the primary model if Retry-After is small (not for pure 413)
            if resp.status_code != 413:
                retry_after_raw = resp.headers.get("retry-after", "")
                try:
                    retry_delay = float(retry_after_raw) if retry_after_raw else 2.0
                except ValueError:
                    retry_delay = 2.0
                if retry_delay <= 6.0:
                    time.sleep(max(0.5, min(retry_delay, 5.0)))
                    retry_resp = self._send_chat_request(payload)
                    if retry_resp.status_code == 200:
                        return retry_resp.json(), self.model
                    resp = retry_resp

        self._raise_for_status_error(resp)
        raise AssertionError("Unreachable")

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
            raise UpstreamLLMError(
                f"{self.provider_label} API key is not configured. "
                "Set LLM__API_KEY or the provider API key environment variable.",
                status_code=503,
                code="ollama_offline",
            )

        requested_tokens = max_tokens or self.default_max_tokens
        effective_tokens = (
            max(requested_tokens, 1280) if _is_reasoning_model(self.model) else requested_tokens
        )

        start_time = time.perf_counter()
        try:
            with OperationTimer(logger, f"{self.provider_label.lower()}_chat"):
                data, used_model = self._post_chat(messages, temperature, effective_tokens)

            choices = data.get("choices") or []
            if not choices:
                raise UpstreamLLMError(f"{self.provider_label} returned no completion choices.")

            first = choices[0]
            content = self._extract_visible_content(first)
            finish_reason = first.get("finish_reason") or "stop"

            # Retry once with a higher token ceiling if reasoning/length starved visible content
            if not content:
                retry_tokens = max(effective_tokens * 2, 2560)
                logger.warning(
                    f"{self.provider_label} returned empty content (finish_reason={finish_reason}); "
                    f"retrying once with max_tokens={retry_tokens}."
                )
                data, used_model = self._post_chat(messages, temperature, retry_tokens)
                choices = data.get("choices") or []
                if choices:
                    first = choices[0]
                    content = self._extract_visible_content(first)
                    finish_reason = first.get("finish_reason") or "stop"

            if not content:
                raise UpstreamLLMError(
                    f"{self.provider_label} returned an empty response (finish_reason={finish_reason})."
                )

            latency = time.perf_counter() - start_time
            return LLMResponse(
                content=content,
                model=used_model,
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
