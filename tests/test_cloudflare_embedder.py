"""Unit tests for CloudflareBGEEmbedder and slim cloud mode guards."""
import math
from unittest.mock import MagicMock, patch

import pytest
from starlette.testclient import TestClient

from api.server import app
from configs.config import get_settings
from retrieval.embedder import CloudflareBGEEmbedder, get_embedder


client = TestClient(app)


class TestCloudflareBGEEmbedder:
    def test_embed_query_calls_cloudflare_and_normalizes(self):
        raw_vec = [3.0] + [0.0] * 766 + [4.0]
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "success": True,
            "result": {"shape": [1, 768], "data": [raw_vec]},
        }

        embedder = CloudflareBGEEmbedder(
            account_id="acc_123",
            api_token="cf_tok_456",
            normalize_embeddings=True,
        )

        with patch("retrieval.embedder.requests.post", return_value=mock_resp) as post_mock:
            vec = embedder.embed_query("What is LoRA?")

        assert len(vec) == 768
        assert math.isclose(vec[0], 0.6, rel_tol=1e-6)
        assert math.isclose(vec[-1], 0.8, rel_tol=1e-6)
        norm = math.sqrt(sum(v * v for v in vec))
        assert math.isclose(norm, 1.0, rel_tol=1e-6)
        assert post_mock.call_args.args[0].endswith("/accounts/acc_123/ai/run/@cf/baai/bge-base-en-v1.5")
        assert post_mock.call_args.kwargs["headers"]["Authorization"] == "Bearer cf_tok_456"

    def test_missing_credentials_raises_clear_error(self, monkeypatch):
        monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
        monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
        with pytest.raises(RuntimeError, match="CLOUDFLARE_ACCOUNT_ID"):
            CloudflareBGEEmbedder(account_id="", api_token="")

    def test_get_embedder_selects_cloudflare_and_settings_hides_secrets(self, monkeypatch):
        monkeypatch.setenv("EMBEDDING__PROVIDER", "cloudflare")
        monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc_secret")
        monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok_secret")
        get_settings(reload=True)
        try:
            emb = get_embedder(reload=True)
            assert isinstance(emb, CloudflareBGEEmbedder)

            resp = client.get("/api/settings")
            assert resp.status_code == 200
            emb_cfg = resp.json()["embedding"]
            assert emb_cfg["provider"] == "cloudflare"
            assert emb_cfg["model_name"] == "@cf/baai/bge-base-en-v1.5"
            assert "api_token" not in emb_cfg
            assert "account_id" not in emb_cfg
        finally:
            monkeypatch.delenv("EMBEDDING__PROVIDER", raising=False)
            monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
            monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
            get_settings(reload=True)
            import retrieval.embedder as emb_mod
            emb_mod._embedder_instance = None
