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
        assert resolved.model == "llama-3.1-8b-instant"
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
            model="llama-3.1-8b-instant",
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
        assert res.model == "llama-3.1-8b-instant"
        assert res.finish_reason == "stop"
        call_kwargs = post_mock.call_args.kwargs
        assert call_kwargs["headers"]["Authorization"] == "Bearer gsk_test_123"
        assert call_kwargs["json"]["messages"][0]["role"] == "system"
        assert call_kwargs["json"]["messages"][1]["role"] == "user"

    def test_health_and_settings_endpoints_for_remote_provider(self, monkeypatch):
        monkeypatch.setenv("LLM__PROVIDER", "groq")
        monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value")
        from configs.config import get_settings

        get_settings(reload=True)
        try:
            mock_models = MagicMock()
            mock_models.status_code = 200
            mock_models.json.return_value = {"data": [{"id": "llama-3.1-8b-instant"}]}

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
                assert health_data["ollama"]["model_name"] == "llama-3.1-8b-instant"
                assert "Groq online" in health_data["ollama"]["message"]

                settings_resp = client.get("/api/settings")
                assert settings_resp.status_code == 200
                settings_data = settings_resp.json()
                assert settings_data["llm"]["provider"] == "groq"
                assert settings_data["llm"]["model"] == "llama-3.1-8b-instant"
                assert "api_key" not in settings_data["llm"]
        finally:
            monkeypatch.delenv("LLM__PROVIDER", raising=False)
            monkeypatch.delenv("GROQ_API_KEY", raising=False)
            get_settings(reload=True)
