"""Unit and API tests for OpenAICompatibleProvider and provider factory."""
from unittest.mock import MagicMock, patch

from starlette.testclient import TestClient

from api.schemas import QdrantStatusResponse
from api.server import app
from configs.config import Settings
from generation.ollama_provider import OllamaProvider
from generation.openai_compatible_provider import (
    OpenAICompatibleProvider,
    create_llm_provider,
    resolve_llm_config,
)


client = TestClient(app)


class TestProviderResolution:
    def test_defaults_to_ollama(self):
        settings = Settings()
        resolved = resolve_llm_config(settings)
        assert resolved.provider == "ollama"
        assert resolved.model == "qwen2.5:3b"
        assert resolved.api_key is None

    def test_groq_preset_applies_base_url_model_and_env_key(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk_test_123")
        settings = Settings(llm={"provider": "groq"})
        resolved = resolve_llm_config(settings)
        assert resolved.provider == "groq"
        assert resolved.base_url == "https://api.groq.com/openai/v1"
        assert resolved.model == "openai/gpt-oss-20b"
        assert resolved.api_key == "gsk_test_123"

    def test_gemini_preset_respects_explicit_model_override(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "gm_test_456")
        settings = Settings(llm={"provider": "gemini", "model": "gemini-2.0-flash"})
        resolved = resolve_llm_config(settings)
        assert resolved.provider == "gemini"
        assert resolved.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"
        assert resolved.model == "gemini-2.0-flash"
        assert resolved.api_key == "gm_test_456"

    def test_factory_returns_expected_provider_class(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk_test_123")
        with patch.object(OllamaProvider, "check_health", return_value=False):
            local_provider = create_llm_provider(Settings())
            assert isinstance(local_provider, OllamaProvider)

        remote_provider = create_llm_provider(Settings(llm={"provider": "groq"}))
        assert isinstance(remote_provider, OpenAICompatibleProvider)


class TestOpenAICompatibleProvider:
    def test_generate_posts_chat_completions(self):
        provider = OpenAICompatibleProvider(
            base_url="https://api.groq.com/openai/v1",
            model="openai/gpt-oss-20b",
            api_key="gsk_test_123",
            provider_label="Groq",
        )
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [
                {
                    "message": {"content": "LoRA freezes weights [Doc 1 | ID: 2611.14397#c1]."},
                    "finish_reason": "stop",
                }
            ]
        }

        with patch("generation.openai_compatible_provider.requests.post", return_value=mock_resp) as post_mock:
            res = provider.generate("What is LoRA?", system_prompt="Cite carefully.")

        assert "LoRA freezes weights" in res.content
        assert res.model == "openai/gpt-oss-20b"
        assert res.finish_reason == "stop"
        call_kwargs = post_mock.call_args.kwargs
        assert call_kwargs["headers"]["Authorization"] == "Bearer gsk_test_123"
        assert call_kwargs["json"]["messages"][0]["role"] == "system"
        assert call_kwargs["json"]["messages"][1]["role"] == "user"
        assert call_kwargs["json"]["reasoning_effort"] == "low"
        assert call_kwargs["json"]["max_tokens"] >= 1280

    def test_empty_content_retries_once_with_higher_max_tokens(self):
        provider = OpenAICompatibleProvider(
            base_url="https://api.groq.com/openai/v1",
            model="openai/gpt-oss-20b",
            api_key="gsk_test_123",
            max_tokens=512,
            provider_label="Groq",
        )
        empty_resp = MagicMock()
        empty_resp.status_code = 200
        empty_resp.json.return_value = {
            "choices": [{"message": {"content": ""}, "finish_reason": "length"}]
        }
        ok_resp = MagicMock()
        ok_resp.status_code = 200
        ok_resp.json.return_value = {
            "choices": [
                {
                    "message": {"content": "Grounded answer [Doc 1 | ID: 2611.14397#c1]."},
                    "finish_reason": "stop",
                }
            ]
        }

        with patch(
            "generation.openai_compatible_provider.requests.post",
            side_effect=[empty_resp, ok_resp],
        ) as post_mock:
            res = provider.generate("What is LoRA?")

        assert "Grounded answer" in res.content
        assert post_mock.call_count == 2
        assert post_mock.call_args_list[1].kwargs["json"]["max_tokens"] > (
            post_mock.call_args_list[0].kwargs["json"]["max_tokens"]
        )

    def test_strips_think_tags_and_falls_back_if_reasoning_effort_rejected(self):
        provider = OpenAICompatibleProvider(
            base_url="https://api.example.com/v1",
            model="deepseek-r1-distill-llama-70b",
            api_key="test_key",
            provider_label="Custom",
        )
        bad_resp = MagicMock()
        bad_resp.status_code = 400
        bad_resp.text = "Unrecognized request argument: reasoning_effort"
        ok_resp = MagicMock()
        ok_resp.status_code = 200
        ok_resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "<think>checking context</think>\nLoRA works [Doc 1 | ID: 2611.14397#c1]."
                    },
                    "finish_reason": "stop",
                }
            ]
        }

        with patch(
            "generation.openai_compatible_provider.requests.post",
            side_effect=[bad_resp, ok_resp],
        ) as post_mock:
            res = provider.generate("What is LoRA?")

        assert res.content == "LoRA works [Doc 1 | ID: 2611.14397#c1]."
        assert "reasoning_effort" in post_mock.call_args_list[0].kwargs["json"]
        assert "reasoning_effort" not in post_mock.call_args_list[1].kwargs["json"]

    def test_groq_429_falls_back_to_sibling_model(self):
        provider = OpenAICompatibleProvider(
            base_url="https://api.groq.com/openai/v1",
            model="openai/gpt-oss-20b",
            api_key="gsk_test_123",
            provider_label="Groq",
        )
        rate_limited = MagicMock()
        rate_limited.status_code = 429
        rate_limited.headers = {}
        rate_limited.text = "Rate limit reached for openai/gpt-oss-20b"

        models_resp = MagicMock()
        models_resp.status_code = 200
        models_resp.json.return_value = {
            "data": [{"id": "openai/gpt-oss-20b"}, {"id": "openai/gpt-oss-120b"}]
        }

        fallback_ok = MagicMock()
        fallback_ok.status_code = 200
        fallback_ok.json.return_value = {
            "choices": [
                {
                    "message": {"content": "Recovered via sibling model [Doc 1 | ID: 2611.14397#c1]."},
                    "finish_reason": "stop",
                }
            ]
        }

        with patch("generation.openai_compatible_provider.requests.get", return_value=models_resp), patch(
            "generation.openai_compatible_provider.requests.post",
            side_effect=[rate_limited, fallback_ok],
        ):
            res = provider.generate("What is LoRA?")

        assert "Recovered via sibling model" in res.content
        assert res.model == "openai/gpt-oss-120b"

    def test_persistent_429_raises_upstream_rate_limit_error(self):
        import pytest
        from generation.openai_compatible_provider import UpstreamLLMError

        provider = OpenAICompatibleProvider(
            base_url="https://api.groq.com/openai/v1",
            model="openai/gpt-oss-20b",
            api_key="gsk_test_123",
            max_tokens=800,
            provider_label="Groq",
        )
        rate_limited = MagicMock()
        rate_limited.status_code = 429
        rate_limited.headers = {"retry-after": "10"}
        rate_limited.text = "Rate limit reached"

        with patch("generation.openai_compatible_provider.requests.get", return_value=MagicMock(status_code=500)), patch(
            "generation.openai_compatible_provider.requests.post",
            return_value=rate_limited,
        ):
            with pytest.raises(UpstreamLLMError) as exc_info:
                provider.generate("What is LoRA?")

        assert exc_info.value.status_code == 429
        assert exc_info.value.code == "rate_limited"

    def test_groq_413_shrinks_prompt_context_and_recovers(self):
        provider = OpenAICompatibleProvider(
            base_url="https://api.groq.com/openai/v1",
            model="openai/gpt-oss-20b",
            api_key="gsk_test_123",
            provider_label="Groq",
        )
        blocks = "\n\n--------------------\n\n".join(
            f"[Doc {i} | ID: 2611.14397#c{i}]\n" + ("Detailed passage text. " * 40)
            for i in range(1, 7)
        )
        prompt = f"Context from retrieved papers:\n\n{blocks}\n\n--------------------\n\nQuestion: What is LoRA?"

        too_large = MagicMock()
        too_large.status_code = 413
        too_large.headers = {}
        too_large.text = '{"error":{"code":"rate_limit_exceeded","message":"Request too large"}}'

        ok_resp = MagicMock()
        ok_resp.status_code = 200
        ok_resp.json.return_value = {
            "choices": [
                {
                    "message": {"content": "LoRA freezes base weights [Doc 1 | ID: 2611.14397#c1]."},
                    "finish_reason": "stop",
                }
            ]
        }

        with patch(
            "generation.openai_compatible_provider.requests.post",
            side_effect=[too_large, ok_resp],
        ) as post_mock:
            res = provider.generate(prompt, system_prompt="Cite carefully.")

        assert "LoRA freezes base weights" in res.content
        assert post_mock.call_count == 2
        retried_prompt = post_mock.call_args_list[1].kwargs["json"]["messages"][1]["content"]
        assert "Question: What is LoRA?" in retried_prompt
        assert len(retried_prompt) < len(prompt)

    def test_health_and_settings_endpoints_for_remote_provider(self, monkeypatch):
        monkeypatch.setenv("LLM__PROVIDER", "groq")
        monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value")
        from configs.config import get_settings

        get_settings(reload=True)
        try:
            mock_models = MagicMock()
            mock_models.status_code = 200
            mock_models.json.return_value = {"data": [{"id": "openai/gpt-oss-20b"}]}

            with patch("api.server.requests.get", return_value=mock_models), patch(
                "api.server.check_qdrant_status",
                return_value=QdrantStatusResponse(
                    available=True,
                    points_count=1924,
                    collection_name="scholar_papers",
                    message="Qdrant online (1,924 chunks indexed)",
                ),
            ):
                health_resp = client.get("/api/health")
                assert health_resp.status_code == 200
                health_data = health_resp.json()
                assert health_data["status"] == "ok"
                assert health_data["ollama"]["available"] is True
                assert health_data["ollama"]["model_name"] == "openai/gpt-oss-20b"
                assert "Groq online" in health_data["ollama"]["message"]

                settings_resp = client.get("/api/settings")
                assert settings_resp.status_code == 200
                settings_data = settings_resp.json()
                assert settings_data["llm"]["provider"] == "groq"
                assert settings_data["llm"]["model"] == "openai/gpt-oss-20b"
                assert "api_key" not in settings_data["llm"]
        finally:
            monkeypatch.delenv("LLM__PROVIDER", raising=False)
            monkeypatch.delenv("GROQ_API_KEY", raising=False)
            get_settings(reload=True)
