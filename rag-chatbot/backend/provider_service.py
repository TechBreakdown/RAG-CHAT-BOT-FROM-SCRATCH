"""Provider detection, local encrypted API key storage, model discovery, and LLM invocation."""

from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config


class ProviderError(Exception):
    """Raised when provider detection, key validation, or API invocation fails."""


@dataclass(frozen=True)
class PlatformSpec:
    """Definition of a supported LLM API platform."""

    id: str
    name: str
    prefixes: tuple[str, ...]
    auth_style: str  # "openai_bearer" | "anthropic" | "gemini"
    base_url: str
    models_url: str
    chat_url: str
    default_models: tuple[str, ...]
    preferred_models: tuple[str, ...]


# 11 supported platforms (10+ distinct key-prefix / platform identities)
PLATFORMS: tuple[PlatformSpec, ...] = (
    PlatformSpec(
        id="anthropic",
        name="Anthropic",
        prefixes=("sk-ant-",),
        auth_style="anthropic",
        base_url="https://api.anthropic.com/v1",
        models_url="https://api.anthropic.com/v1/models",
        chat_url="https://api.anthropic.com/v1/messages",
        default_models=(
            "claude-sonnet-4-20250514",
            "claude-3-7-sonnet-20250219",
            "claude-3-5-haiku-20241022",
        ),
        preferred_models=(
            "claude-sonnet-4-20250514",
            "claude-3-7-sonnet-20250219",
            "claude-3-5-sonnet-20241022",
            "claude-3-5-haiku-20241022",
        ),
    ),
    PlatformSpec(
        id="openrouter",
        name="OpenRouter",
        prefixes=("sk-or-v1-", "sk-or-"),
        auth_style="openai_bearer",
        base_url="https://openrouter.ai/api/v1",
        models_url="https://openrouter.ai/api/v1/models",
        chat_url="https://openrouter.ai/api/v1/chat/completions",
        default_models=(
            "openai/gpt-4o-mini",
            "anthropic/claude-3.5-sonnet",
            "google/gemini-2.0-flash-001",
        ),
        preferred_models=(
            "openai/gpt-4o-mini",
            "google/gemini-2.0-flash-001",
            "anthropic/claude-3.5-sonnet",
        ),
    ),
    PlatformSpec(
        id="openai",
        name="OpenAI",
        prefixes=("sk-proj-", "sk-svcacct-", "sk-"),
        auth_style="openai_bearer",
        base_url="https://api.openai.com/v1",
        models_url="https://api.openai.com/v1/models",
        chat_url="https://api.openai.com/v1/chat/completions",
        default_models=("gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"),
        preferred_models=("gpt-4o-mini", "gpt-4.1-mini", "gpt-4o", "gpt-4.1"),
    ),
    PlatformSpec(
        id="gemini",
        name="Google Gemini",
        prefixes=("AIza",),
        auth_style="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        models_url="https://generativelanguage.googleapis.com/v1beta/models",
        chat_url="https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        default_models=("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"),
        preferred_models=("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"),
    ),
    PlatformSpec(
        id="groq",
        name="Groq",
        prefixes=("gsk_",),
        auth_style="openai_bearer",
        base_url="https://api.groq.com/openai/v1",
        models_url="https://api.groq.com/openai/v1/models",
        chat_url="https://api.groq.com/openai/v1/chat/completions",
        default_models=(
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
        ),
        preferred_models=(
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "gemma2-9b-it",
        ),
    ),
    PlatformSpec(
        id="huggingface",
        name="Hugging Face",
        prefixes=("hf_",),
        auth_style="openai_bearer",
        base_url="https://router.huggingface.co/v1",
        models_url="https://router.huggingface.co/v1/models",
        chat_url="https://router.huggingface.co/v1/chat/completions",
        default_models=(
            "meta-llama/Llama-3.1-8B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
        ),
        preferred_models=(
            "meta-llama/Llama-3.1-8B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
        ),
    ),
    PlatformSpec(
        id="xai",
        name="xAI (Grok)",
        prefixes=("xai-",),
        auth_style="openai_bearer",
        base_url="https://api.x.ai/v1",
        models_url="https://api.x.ai/v1/models",
        chat_url="https://api.x.ai/v1/chat/completions",
        default_models=("grok-3-mini", "grok-3", "grok-2-latest"),
        preferred_models=("grok-3-mini", "grok-3", "grok-2-latest"),
    ),
    PlatformSpec(
        id="perplexity",
        name="Perplexity",
        prefixes=("pplx-",),
        auth_style="openai_bearer",
        base_url="https://api.perplexity.ai",
        models_url="https://api.perplexity.ai/models",
        chat_url="https://api.perplexity.ai/chat/completions",
        default_models=(
            "sonar",
            "sonar-pro",
            "sonar-reasoning-pro",
            "sonar-deep-research",
        ),
        preferred_models=("sonar", "sonar-pro"),
    ),
    PlatformSpec(
        id="cerebras",
        name="Cerebras",
        prefixes=("csk-",),
        auth_style="openai_bearer",
        base_url="https://api.cerebras.ai/v1",
        models_url="https://api.cerebras.ai/v1/models",
        chat_url="https://api.cerebras.ai/v1/chat/completions",
        default_models=("llama-3.3-70b", "llama3.1-8b"),
        preferred_models=("llama-3.3-70b", "llama3.1-8b"),
    ),
    PlatformSpec(
        id="nvidia",
        name="NVIDIA NIM",
        prefixes=("nvapi-",),
        auth_style="openai_bearer",
        base_url="https://integrate.api.nvidia.com/v1",
        models_url="https://integrate.api.nvidia.com/v1/models",
        chat_url="https://integrate.api.nvidia.com/v1/chat/completions",
        default_models=(
            "meta/llama-3.3-70b-instruct",
            "meta/llama-3.1-8b-instruct",
        ),
        preferred_models=(
            "meta/llama-3.3-70b-instruct",
            "meta/llama-3.1-8b-instruct",
        ),
    ),
    PlatformSpec(
        id="together",
        name="Together AI",
        prefixes=("tgp_v1_",),
        auth_style="openai_bearer",
        base_url="https://api.together.xyz/v1",
        models_url="https://api.together.xyz/v1/models",
        chat_url="https://api.together.xyz/v1/chat/completions",
        default_models=(
            "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        ),
        preferred_models=(
            "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        ),
    ),
    PlatformSpec(
        id="deepseek",
        name="DeepSeek",
        prefixes=(),  # Probed as fallback when sk- fails OpenAI auth
        auth_style="openai_bearer",
        base_url="https://api.deepseek.com/v1",
        models_url="https://api.deepseek.com/v1/models",
        chat_url="https://api.deepseek.com/v1/chat/completions",
        default_models=("deepseek-chat", "deepseek-reasoner"),
        preferred_models=("deepseek-chat", "deepseek-reasoner"),
    ),
)

PLATFORM_BY_ID: dict[str, PlatformSpec] = {p.id: p for p in PLATFORMS}


def mask_api_key(raw_key: str) -> str:
    """Return a non-reversible masked representation of an API key."""
    key = raw_key.strip()
    if len(key) <= 8:
        return "••••••••"
    prefix_len = 4 if len(key) >= 12 else 2
    return f"{key[:prefix_len]}{'•' * 8}{key[-4:]}"


def detect_platform_from_key(raw_key: str) -> PlatformSpec | None:
    """Detect the AI platform from the API key prefix (longest prefix wins)."""
    key = raw_key.strip()
    if not key:
        return None

    best_match: tuple[int, PlatformSpec] | None = None
    for spec in PLATFORMS:
        for prefix in spec.prefixes:
            if key.startswith(prefix):
                if best_match is None or len(prefix) > best_match[0]:
                    best_match = (len(prefix), spec)
    return best_match[1] if best_match else None


# ---------------------------------------------------------------------------
# Local Secret Encryption (Windows DPAPI with safe fallback)
# ---------------------------------------------------------------------------


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_byte)),
    ]


def _dpapi_protect(plaintext: bytes) -> str:
    """Encrypt bytes using the current Windows user's DPAPI credentials."""
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(plaintext, len(plaintext))
    blob_in = _DATA_BLOB(len(plaintext), ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte)))
    blob_out = _DATA_BLOB()

    if not crypt32.CryptProtectData(
        ctypes.byref(blob_in),
        None,
        None,
        None,
        None,
        0,
        ctypes.byref(blob_out),
    ):
        raise OSError("Windows DPAPI CryptProtectData failed.")

    try:
        encrypted = ctypes.string_at(blob_out.pbData, blob_out.cbData)
        return base64.b64encode(encrypted).decode("ascii")
    finally:
        kernel32.LocalFree(blob_out.pbData)


def _dpapi_unprotect(encoded: str) -> bytes:
    """Decrypt a base64 DPAPI blob for the current Windows user."""
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    raw = base64.b64decode(encoded.encode("ascii"))
    buf = ctypes.create_string_buffer(raw, len(raw))
    blob_in = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte)))
    blob_out = _DATA_BLOB()

    if not crypt32.CryptUnprotectData(
        ctypes.byref(blob_in),
        None,
        None,
        None,
        None,
        0,
        ctypes.byref(blob_out),
    ):
        raise OSError("Windows DPAPI CryptUnprotectData failed.")

    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


def encrypt_secret(plaintext: str) -> tuple[str, str]:
    """Encrypt an API key locally so it is never stored in plaintext."""
    raw_bytes = plaintext.encode("utf-8")
    if sys.platform == "win32":
        try:
            return _dpapi_protect(raw_bytes), "dpapi"
        except Exception:
            pass
    # Non-Windows fallback: base64-encoded XOR with local machine/user salt
    salt = f"{os.name}:{Path.home()}".encode("utf-8")
    obfuscated = bytes(b ^ salt[i % len(salt)] for i, b in enumerate(raw_bytes))
    return base64.b64encode(obfuscated).decode("ascii"), "local_obf"


def decrypt_secret(encoded: str, encoding: str) -> str:
    """Decrypt a locally stored API key."""
    if encoding == "dpapi" and sys.platform == "win32":
        return _dpapi_unprotect(encoded).decode("utf-8")
    if encoding == "local_obf":
        raw = base64.b64decode(encoded.encode("ascii"))
        salt = f"{os.name}:{Path.home()}".encode("utf-8")
        plain = bytes(b ^ salt[i % len(salt)] for i, b in enumerate(raw))
        return plain.decode("utf-8")
    raise ProviderError("Unsupported local key encoding or wrong platform.")


# ---------------------------------------------------------------------------
# HTTP Helpers & Model Discovery
# ---------------------------------------------------------------------------


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: int = 20,
) -> tuple[int, dict[str, Any]]:
    """Perform an HTTP request returning (status_code, parsed_json)."""
    req_headers = {"Accept": "application/json", "User-Agent": "RAG-Chatbot/1.0"}
    if headers:
        req_headers.update(headers)

    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body) if body else {}
        except json.JSONDecodeError:
            parsed = {"error": {"message": body or str(exc)}}
        return exc.code, parsed
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ProviderError(f"Network error contacting provider: {exc}") from exc


def _extract_error_message(payload: dict[str, Any], status: int) -> str:
    err = payload.get("error")
    if isinstance(err, dict):
        msg = err.get("message") or err.get("status")
        if msg:
            return str(msg)
    elif isinstance(err, str) and err:
        return err
    if payload.get("message"):
        return str(payload["message"])
    return f"Provider returned HTTP {status}."


def _filter_chat_models(spec: PlatformSpec, raw_ids: list[str]) -> list[str]:
    """Filter and order model IDs so chat-capable models appear cleanly."""
    unique: list[str] = []
    seen: set[str] = set()
    for m in raw_ids:
        if not m or m in seen:
            continue
        lower = m.lower()
        # Skip obvious non-chat models (embeddings, TTS, image, moderation, whisper)
        if any(
            skip in lower
            for skip in (
                "embedding",
                "whisper",
                "tts",
                "dall-e",
                "moderation",
                "imagen",
                "veo",
                "aqa",
                "babbage",
                "davinci",
                "omni-moderation",
            )
        ):
            continue
        seen.add(m)
        unique.append(m)

    if spec.id == "openai":
        chat_first = [
            m
            for m in unique
            if m.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-"))
        ]
        if chat_first:
            unique = chat_first

    # Put preferred models at the top if present
    preferred_set = list(spec.preferred_models)
    ordered = [m for m in preferred_set if m in seen]
    rest = sorted(m for m in unique if m not in preferred_set)
    combined = ordered + rest
    return combined[:60]


def fetch_platform_models(spec: PlatformSpec, api_key: str) -> tuple[list[str], str | None]:
    """Fetch available models for a platform. Returns (models, warning_message)."""
    try:
        if spec.auth_style == "anthropic":
            status, data = _http_json(
                spec.models_url,
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                timeout=12,
            )
            if status in (401, 403):
                raise ProviderError(
                    f"{spec.name} rejected the API key: {_extract_error_message(data, status)}"
                )
            if status >= 400:
                return list(spec.default_models), (
                    f"Saved key, but model listing returned HTTP {status}; using default {spec.name} models."
                )
            raw_ids = [str(item.get("id", "")) for item in data.get("data", []) if isinstance(item, dict)]

        elif spec.auth_style == "gemini":
            url = f"{spec.models_url}?key={urllib.parse.quote(api_key)}"
            status, data = _http_json(url, timeout=12)
            if status in (400, 401, 403):
                raise ProviderError(
                    f"{spec.name} rejected the API key: {_extract_error_message(data, status)}"
                )
            if status >= 400:
                return list(spec.default_models), (
                    f"Saved key, but model listing returned HTTP {status}; using default {spec.name} models."
                )
            raw_ids = []
            for item in data.get("models", []):
                if not isinstance(item, dict):
                    continue
                methods = item.get("supportedGenerationMethods") or []
                if "generateContent" in methods:
                    name = str(item.get("name", ""))
                    raw_ids.append(name.removeprefix("models/"))

        else:
            # openai_bearer
            status, data = _http_json(
                spec.models_url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=12,
            )
            if status in (401, 403):
                raise ProviderError(
                    f"{spec.name} rejected the API key: {_extract_error_message(data, status)}"
                )
            if status >= 400:
                return list(spec.default_models), (
                    f"Saved key, but model listing returned HTTP {status}; using default {spec.name} models."
                )
            items = data.get("data") if isinstance(data.get("data"), list) else data
            if isinstance(items, list):
                raw_ids = [
                    str(item.get("id", ""))
                    for item in items
                    if isinstance(item, dict) and item.get("id")
                ]
            else:
                raw_ids = []

        filtered = _filter_chat_models(spec, raw_ids)
        if not filtered:
            return list(spec.default_models), (
                f"No chat models returned by {spec.name}; loaded default model list."
            )
        return filtered, None

    except ProviderError as exc:
        # Distinguish auth errors from network errors
        if "rejected the API key" in str(exc):
            raise
        return list(spec.default_models), (
            f"Could not reach {spec.name} to list models ({exc}); recorded default models."
        )


def invoke_platform_chat(
    spec: PlatformSpec,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
) -> tuple[str, int | None]:
    """Send a grounded RAG prompt to the configured external platform."""
    if spec.auth_style == "anthropic":
        status, data = _http_json(
            spec.chat_url,
            method="POST",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            payload={
                "model": model,
                "max_tokens": 2048,
                "temperature": temperature,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout=60,
        )
        if status >= 400:
            raise ProviderError(f"{spec.name} error: {_extract_error_message(data, status)}")
        blocks = data.get("content") or []
        text = "".join(
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ).strip()
        usage = data.get("usage") or {}
        tokens = usage.get("output_tokens")
        return text, int(tokens) if isinstance(tokens, int) else None

    if spec.auth_style == "gemini":
        url = spec.chat_url.format(model=urllib.parse.quote(model))
        url = f"{url}?key={urllib.parse.quote(api_key)}"
        status, data = _http_json(
            url,
            method="POST",
            payload={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": temperature},
            },
            timeout=60,
        )
        if status >= 400:
            raise ProviderError(f"{spec.name} error: {_extract_error_message(data, status)}")
        candidates = data.get("candidates") or []
        text = ""
        if candidates and isinstance(candidates[0], dict):
            parts = ((candidates[0].get("content") or {}).get("parts")) or []
            text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
        usage = data.get("usageMetadata") or {}
        tokens = usage.get("candidatesTokenCount")
        return text, int(tokens) if isinstance(tokens, int) else None

    # OpenAI-compatible chat/completions
    status, data = _http_json(
        spec.chat_url,
        method="POST",
        headers={"Authorization": f"Bearer {api_key}"},
        payload={
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=60,
    )
    if status >= 400:
        raise ProviderError(f"{spec.name} error: {_extract_error_message(data, status)}")
    choices = data.get("choices") or []
    text = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        text = str(msg.get("content", "")).strip()
    usage = data.get("usage") or {}
    tokens = usage.get("completion_tokens")
    return text, int(tokens) if isinstance(tokens, int) else None


# ---------------------------------------------------------------------------
# Local Provider State Manager
# ---------------------------------------------------------------------------


class ProviderManager:
    """Manages local dual-mode provider config (Ollama vs encrypted API key)."""

    def __init__(self, state_file: Path | None = None) -> None:
        self._state_file = state_file or config.PROVIDER_CONFIG_FILE

    def _default_state(self) -> dict[str, Any]:
        return {
            "mode": "ollama",
            "ollama_model": config.OLLAMA_MODEL,
            "api": None,
        }

    def _read_raw(self) -> dict[str, Any]:
        if not self._state_file.exists():
            return self._default_state()
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return self._default_state()
            return {
                "mode": data.get("mode", "ollama") if data.get("mode") in ("ollama", "api") else "ollama",
                "ollama_model": str(data.get("ollama_model") or config.OLLAMA_MODEL),
                "api": data.get("api") if isinstance(data.get("api"), dict) else None,
            }
        except (json.JSONDecodeError, OSError):
            return self._default_state()

    def _write_raw(self, data: dict[str, Any]) -> None:
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        self._state_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        try:
            if os.name != "nt":
                os.chmod(self._state_file, 0o600)
        except OSError:
            pass

    @staticmethod
    def list_supported_platforms() -> list[dict[str, Any]]:
        """Return metadata for all supported platforms (no secrets)."""
        return [
            {
                "id": p.id,
                "name": p.name,
                "prefixes": list(p.prefixes),
            }
            for p in PLATFORMS
        ]

    def get_public_status(self) -> dict[str, Any]:
        """Return safe provider state for the UI (never exposes the raw or encrypted key)."""
        raw = self._read_raw()
        api_raw = raw.get("api")
        api_public: dict[str, Any] | None = None
        if isinstance(api_raw, dict) and api_raw.get("encrypted_key"):
            api_public = {
                "has_key": True,
                "provider": api_raw.get("provider"),
                "provider_name": api_raw.get("provider_name"),
                "model": api_raw.get("model"),
                "recorded_models": api_raw.get("recorded_models") or [],
                "masked_key": api_raw.get("masked_key") or "••••••••",
                "updated_at": api_raw.get("updated_at"),
            }
        else:
            api_public = {
                "has_key": False,
                "provider": None,
                "provider_name": None,
                "model": None,
                "recorded_models": [],
                "masked_key": None,
                "updated_at": None,
            }

        # If mode is api but no key exists, fall back safely to ollama
        mode = raw["mode"] if (raw["mode"] == "ollama" or api_public["has_key"]) else "ollama"
        return {
            "mode": mode,
            "ollama_model": raw["ollama_model"],
            "api": api_public,
            "supported_platforms": self.list_supported_platforms(),
        }

    def save_api_key(
        self,
        raw_key: str,
        *,
        provider_override: str | None = None,
        model_override: str | None = None,
        activate: bool = True,
    ) -> dict[str, Any]:
        """Detect platform, auto-record models, encrypt key locally, and return public status."""
        cleaned_key = raw_key.strip()
        if not cleaned_key:
            raise ProviderError("Please enter a valid API key.")

        spec: PlatformSpec | None = None
        if provider_override and provider_override != "auto":
            spec = PLATFORM_BY_ID.get(provider_override)
            if spec is None:
                raise ProviderError(f"Unsupported platform '{provider_override}'.")
        else:
            spec = detect_platform_from_key(cleaned_key)

        if spec is None:
            raise ProviderError(
                "Could not auto-detect the platform from this API key. "
                "Please select the platform manually."
            )

        # Fetch & record models; if generic sk- fails OpenAI auth, probe DeepSeek
        warning: str | None = None
        try:
            models, warning = fetch_platform_models(spec, cleaned_key)
        except ProviderError as exc:
            if (
                not provider_override or provider_override == "auto"
            ) and spec.id == "openai" and cleaned_key.startswith("sk-") and not cleaned_key.startswith(("sk-proj-", "sk-svcacct-")):
                deepseek_spec = PLATFORM_BY_ID["deepseek"]
                try:
                    models, warning = fetch_platform_models(deepseek_spec, cleaned_key)
                    spec = deepseek_spec
                except ProviderError:
                    raise exc
            else:
                raise

        selected_model = (
            model_override.strip()
            if model_override and model_override.strip()
            else (models[0] if models else spec.default_models[0])
        )
        if selected_model not in models:
            models = [selected_model] + models

        encrypted_key, key_encoding = encrypt_secret(cleaned_key)
        masked = mask_api_key(cleaned_key)

        state = self._read_raw()
        state["api"] = {
            "provider": spec.id,
            "provider_name": spec.name,
            "model": selected_model,
            "recorded_models": models,
            "masked_key": masked,
            "encrypted_key": encrypted_key,
            "key_encoding": key_encoding,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if activate:
            state["mode"] = "api"
        self._write_raw(state)

        result = self.get_public_status()
        result["warning"] = warning
        return result

    def update_selection(
        self,
        *,
        mode: str | None = None,
        ollama_model: str | None = None,
        api_model: str | None = None,
    ) -> dict[str, Any]:
        """Switch active mode (ollama/api) or active model without exposing the key."""
        state = self._read_raw()
        if mode is not None:
            if mode not in ("ollama", "api"):
                raise ProviderError("Mode must be 'ollama' or 'api'.")
            if mode == "api" and not (
                isinstance(state.get("api"), dict) and state["api"].get("encrypted_key")
            ):
                raise ProviderError("Save an API key before switching to API mode.")
            state["mode"] = mode

        if ollama_model is not None and ollama_model.strip():
            state["ollama_model"] = ollama_model.strip()

        if api_model is not None and api_model.strip():
            if not isinstance(state.get("api"), dict) or not state["api"].get("encrypted_key"):
                raise ProviderError("No API key is saved.")
            chosen = api_model.strip()
            state["api"]["model"] = chosen
            recorded = state["api"].get("recorded_models") or []
            if chosen not in recorded:
                state["api"]["recorded_models"] = [chosen] + recorded

        self._write_raw(state)
        return self.get_public_status()

    def refresh_saved_models(self) -> dict[str, Any]:
        """Re-fetch models for the currently stored API key without returning the key."""
        state = self._read_raw()
        api_raw = state.get("api")
        if not isinstance(api_raw, dict) or not api_raw.get("encrypted_key"):
            raise ProviderError("No API key is stored.")
        spec = PLATFORM_BY_ID.get(str(api_raw.get("provider")))
        if spec is None:
            raise ProviderError("Stored provider is unknown.")

        plain_key = decrypt_secret(
            str(api_raw["encrypted_key"]),
            str(api_raw.get("key_encoding", "local_obf")),
        )
        models, warning = fetch_platform_models(spec, plain_key)
        current_model = str(api_raw.get("model") or "")
        if current_model and current_model not in models:
            models = [current_model] + models
        elif not current_model and models:
            api_raw["model"] = models[0]

        api_raw["recorded_models"] = models
        api_raw["updated_at"] = datetime.now(timezone.utc).isoformat()
        state["api"] = api_raw
        self._write_raw(state)

        result = self.get_public_status()
        result["warning"] = warning
        return result

    def delete_api_key(self) -> dict[str, Any]:
        """Delete the stored API key and revert to local Ollama mode."""
        state = self._read_raw()
        state["api"] = None
        state["mode"] = "ollama"
        self._write_raw(state)
        return self.get_public_status()

    def get_active_credentials(self) -> tuple[str, str, PlatformSpec | None, str | None]:
        """Return (mode, model, platform_spec_or_none, decrypted_api_key_or_none)."""
        state = self._read_raw()
        mode = state.get("mode", "ollama")
        api_raw = state.get("api")
        if mode == "api" and isinstance(api_raw, dict) and api_raw.get("encrypted_key"):
            spec = PLATFORM_BY_ID.get(str(api_raw.get("provider")))
            if spec is None:
                raise ProviderError("Configured API platform is unsupported.")
            plain_key = decrypt_secret(
                str(api_raw["encrypted_key"]),
                str(api_raw.get("key_encoding", "local_obf")),
            )
            model = str(api_raw.get("model") or spec.default_models[0])
            return "api", model, spec, plain_key

        return "ollama", str(state.get("ollama_model") or config.OLLAMA_MODEL), None, None
