"""Unit tests for platform auto-detection, local encrypted key storage, and model recording."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import provider_service as ps  # noqa: E402


@pytest.mark.parametrize(
    "sample_key,expected_id",
    [
        ("sk-ant-api03-abcdef1234567890", "anthropic"),
        ("sk-or-v1-abcdef1234567890", "openrouter"),
        ("sk-proj-abcdef1234567890", "openai"),
        ("sk-svcacct-abcdef1234567890", "openai"),
        ("sk-abcdef1234567890", "openai"),
        ("AIzaSyDummyGoogleGeminiKey123456", "gemini"),
        ("gsk_abcdef1234567890", "groq"),
        ("hf_abcdef1234567890", "huggingface"),
        ("xai-abcdef1234567890", "xai"),
        ("pplx-abcdef1234567890", "perplexity"),
        ("csk-abcdef1234567890", "cerebras"),
        ("nvapi-abcdef1234567890", "nvidia"),
        ("tgp_v1_abcdef1234567890", "together"),
    ],
)
def test_detect_platform_across_all_supported_prefixes(sample_key: str, expected_id: str) -> None:
    spec = ps.detect_platform_from_key(sample_key)
    assert spec is not None
    assert spec.id == expected_id


def test_supported_platforms_count_at_least_10() -> None:
    platforms = ps.ProviderManager.list_supported_platforms()
    assert len(platforms) >= 10


def test_encrypt_decrypt_roundtrip_and_no_plaintext() -> None:
    secret = "gsk_super_secret_key_987654321"
    encrypted, encoding = ps.encrypt_secret(secret)
    assert secret not in encrypted
    assert ps.decrypt_secret(encrypted, encoding) == secret


def test_save_api_key_hides_key_and_records_models(tmp_path: Path) -> None:
    state_file = tmp_path / "provider_config.json"
    manager = ps.ProviderManager(state_file=state_file)
    secret = "gsk_live_secret_token_1234567890abcd"

    def fake_http_json(url: str, **kwargs):
        assert "api.groq.com" in url
        return 200, {
            "data": [
                {"id": "llama-3.1-8b-instant"},
                {"id": "llama-3.3-70b-versatile"},
                {"id": "whisper-large-v3"},
            ]
        }

    with patch.object(ps, "_http_json", side_effect=fake_http_json):
        status = manager.save_api_key(secret)

    # Mode switches to api, platform & models are auto-recorded
    assert status["mode"] == "api"
    assert status["api"]["has_key"] is True
    assert status["api"]["provider"] == "groq"
    assert status["api"]["provider_name"] == "Groq"
    assert "llama-3.3-70b-versatile" in status["api"]["recorded_models"]
    assert "whisper-large-v3" not in status["api"]["recorded_models"]

    # Raw key must NEVER appear in public status or in the file on disk
    public_json = json.dumps(status)
    disk_text = state_file.read_text(encoding="utf-8")
    assert secret not in public_json
    assert secret not in disk_text
    assert status["api"]["masked_key"].endswith("abcd")
    assert "•" in status["api"]["masked_key"]

    # Decryption still works internally when invoking the LLM
    mode, model, spec, decrypted = manager.get_active_credentials()
    assert mode == "api"
    assert model == "llama-3.3-70b-versatile"
    assert spec is not None and spec.id == "groq"
    assert decrypted == secret


def test_sk_key_falls_back_to_deepseek_when_openai_returns_401(tmp_path: Path) -> None:
    manager = ps.ProviderManager(state_file=tmp_path / "provider_config.json")
    secret = "sk-0123456789abcdef0123456789abcdef"

    def fake_http_json(url: str, **kwargs):
        if "api.openai.com" in url:
            return 401, {"error": {"message": "Incorrect API key provided"}}
        if "api.deepseek.com" in url:
            return 200, {"data": [{"id": "deepseek-chat"}, {"id": "deepseek-reasoner"}]}
        raise AssertionError(f"Unexpected URL: {url}")

    with patch.object(ps, "_http_json", side_effect=fake_http_json):
        status = manager.save_api_key(secret)

    assert status["api"]["provider"] == "deepseek"
    assert status["api"]["model"] == "deepseek-chat"
    assert status["api"]["recorded_models"] == ["deepseek-chat", "deepseek-reasoner"]


def test_invalid_api_key_rejected_and_not_saved(tmp_path: Path) -> None:
    state_file = tmp_path / "provider_config.json"
    manager = ps.ProviderManager(state_file=state_file)

    with patch.object(
        ps,
        "_http_json",
        return_value=(401, {"error": {"message": "Invalid API Key"}}),
    ):
        with pytest.raises(ps.ProviderError, match="rejected the API key"):
            manager.save_api_key("AIzaSyInvalidKeyTest123456")

    assert not state_file.exists()
    assert manager.get_public_status()["mode"] == "ollama"


def test_mode_switching_and_key_deletion(tmp_path: Path) -> None:
    manager = ps.ProviderManager(state_file=tmp_path / "provider_config.json")

    with patch.object(
        ps,
        "_http_json",
        return_value=(200, {"models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]}),
    ):
        manager.save_api_key("AIzaSyValidTestKey123456789")

    # Switch back to Ollama without deleting the saved API key
    status_ollama = manager.update_selection(mode="ollama", ollama_model="llama3.2:3b")
    assert status_ollama["mode"] == "ollama"
    assert status_ollama["api"]["has_key"] is True

    # Switch back to API mode and pick model
    status_api = manager.update_selection(mode="api", api_model="gemini-2.5-flash")
    assert status_api["mode"] == "api"
    assert status_api["api"]["model"] == "gemini-2.5-flash"

    # Delete API key reverts to Ollama
    status_deleted = manager.delete_api_key()
    assert status_deleted["mode"] == "ollama"
    assert status_deleted["api"]["has_key"] is False


def test_invoke_platform_chat_formats_openai_anthropic_and_gemini() -> None:
    with patch.object(
        ps,
        "_http_json",
        return_value=(200, {"choices": [{"message": {"content": "OpenAI answer"}}], "usage": {"completion_tokens": 12}}),
    ):
        text, tokens = ps.invoke_platform_chat(
            ps.PLATFORM_BY_ID["openai"], "sk-test", "gpt-4o-mini", "sys", "user"
        )
        assert text == "OpenAI answer"
        assert tokens == 12

    with patch.object(
        ps,
        "_http_json",
        return_value=(200, {"content": [{"type": "text", "text": "Claude answer"}], "usage": {"output_tokens": 19}}),
    ):
        text, tokens = ps.invoke_platform_chat(
            ps.PLATFORM_BY_ID["anthropic"], "sk-ant-test", "claude-sonnet-4-20250514", "sys", "user"
        )
        assert text == "Claude answer"
        assert tokens == 19

    with patch.object(
        ps,
        "_http_json",
        return_value=(200, {"candidates": [{"content": {"parts": [{"text": "Gemini answer"}]}}], "usageMetadata": {"candidatesTokenCount": 8}}),
    ):
        text, tokens = ps.invoke_platform_chat(
            ps.PLATFORM_BY_ID["gemini"], "AIzaTest", "gemini-2.5-flash", "sys", "user"
        )
        assert text == "Gemini answer"
        assert tokens == 8
