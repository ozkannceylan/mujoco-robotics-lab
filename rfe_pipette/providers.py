"""Swappable protocol compilers. Temperature is fixed at 0.

Default provider is DeepSeek through Ollama Cloud. With no ``OLLAMA_API_KEY``
the planner uses :class:`MockProvider` and the on-disk cache, so the demo
runs offline. A Gemini provider is available when ``RFE_PLAN_PROVIDER=gemini``.
Keys are read from the environment and are never written to the cache.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path

from rfe_pipette.protocol import load_protocol_text, reference_plan
from rfe_pipette.schema import PlanValidationError, validate_plan

CACHE_DIR = Path(__file__).resolve().parent / "cache"
TEMPERATURE = 0.0
DEFAULT_OLLAMA_HOST = "https://ollama.com"
DEFAULT_OLLAMA_BASE_URL = "https://ollama.com/v1"
DEFAULT_OLLAMA_MODEL = "deepseek-v3.1:671b"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"

SYSTEM_PROMPT = """You compile a liquid-handling protocol into a JSON plan.
Return one JSON object and nothing else.
schema_version is "1.0".
protocol_id is a short snake_case id.
steps is a list of objects. Each object is one of:
- {"op":"pick_tip","tip_id":"T1"} with tip_id in T1..T8
- {"op":"drop_tip"}
- {"op":"move_to","target":"<id>"} where id is reservoir, drop, T1..T8, or a well A1..H12
- {"op":"aspirate","source":"reservoir"|well,"volume_ul":number}
- {"op":"dispense","destination":well,"volume_ul":number}
volume_ul is in microlitres, greater than 0 and at most 1000.
Use only labware named in the protocol. Do not invent steps that the protocol
does not ask for. Do not include comments or markdown fences.
"""


def cache_key(protocol_text: str) -> str:
    blob = "schema=1.0\ntemperature=0\n" + protocol_text
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def parse_model_json(text: str) -> dict:
    body = text.strip()
    if body.startswith("```"):
        body = re.sub(r"^```(?:json)?\s*", "", body)
        body = re.sub(r"\s*```$", "", body)
    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise PlanValidationError(["model output was not a JSON object"])
    return parsed


class PlanProvider(ABC):
    name: str
    temperature: float = TEMPERATURE

    @abstractmethod
    def generate(self, protocol_text: str) -> dict:
        """Return a plan dict. Must not include credentials in the result."""


class MockProvider(PlanProvider):
    """Offline compiler for the shipped serial-dilution text."""

    name = "mock"

    def generate(self, protocol_text: str) -> dict:
        shipped = load_protocol_text().strip()
        if protocol_text.strip() != shipped:
            raise PlanValidationError(
                [
                    "MockProvider only compiles the shipped serial-dilution protocol. "
                    "Set OLLAMA_API_KEY (or GEMINI_API_KEY with RFE_PLAN_PROVIDER=gemini) "
                    "to compile a different text."
                ]
            )
        return reference_plan()


class OllamaProvider(PlanProvider):
    """DeepSeek on Ollama Cloud. Host, model, and key come from the environment."""

    name = "ollama"

    def __init__(
        self,
        api_key: str | None = None,
        host: str | None = None,
        model: str | None = None,
    ):
        self.api_key = api_key if api_key is not None else os.environ.get("OLLAMA_API_KEY", "")
        self.host = (host if host is not None else os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)).rstrip("/")
        self.model = model if model is not None else os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        self.base_url = _ollama_base_url(self.host)

    @property
    def is_local(self) -> bool:
        """True for a localhost server (for example ``ollama serve`` signed in to cloud)."""
        return _is_local_url(self.base_url)

    @property
    def configured(self) -> bool:
        """A key is set, or the endpoint is local and needs none."""
        return bool(self.api_key) or self.is_local

    def request(self, protocol_text: str) -> tuple[str, dict]:
        """Return ``(url, body)`` for a temperature-0 JSON chat call."""
        url = f"{self.host}/api/chat"
        body = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": TEMPERATURE},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": protocol_text},
            ],
        }
        return url, body

    def openai_request(self, protocol_text: str) -> tuple[str, dict]:
        """OpenAI-compatible chat call. ``OLLAMA_BASE_URL`` selects the host.

        The key is not part of the URL or the body. Callers send it as a
        bearer token.
        """
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model,
            "temperature": TEMPERATURE,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": protocol_text},
            ],
        }
        return url, body

    def generate(self, protocol_text: str) -> dict:
        if not self.configured:
            raise PlanValidationError(["OLLAMA_API_KEY is not set"])
        url, body = self.openai_request(protocol_text)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        raw = _post_json(url, body, headers=headers)
        try:
            content = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise PlanValidationError(["Ollama response did not contain a message"]) from exc
        return parse_model_json(content)


class GeminiProvider(PlanProvider):
    """Gemini JSON generation. Used when RFE_PLAN_PROVIDER=gemini."""

    name = "gemini"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.model = model if model is not None else os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    def request(self, protocol_text: str) -> tuple[str, dict]:
        # The key travels in the x-goog-api-key header, not the URL.
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": SYSTEM_PROMPT + "\n\nPROTOCOL:\n" + protocol_text}],
                }
            ],
            "generationConfig": {
                "temperature": TEMPERATURE,
                "responseMimeType": "application/json",
            },
        }
        return url, body

    def generate(self, protocol_text: str) -> dict:
        if not self.api_key:
            raise PlanValidationError(["GEMINI_API_KEY is not set"])
        url, body = self.request(protocol_text)
        raw = _post_json(
            url,
            body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
        )
        try:
            parts = raw["candidates"][0]["content"]["parts"]
            content = "".join(
                part["text"] for part in parts if "text" in part and not part.get("thought")
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise PlanValidationError(["Gemini response did not contain JSON text"]) from exc
        return parse_model_json(content)


def _is_local_url(url: str) -> bool:
    from urllib.parse import urlparse

    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _ollama_base_url(native_host: str) -> str:
    """Prefer ``OLLAMA_BASE_URL``. Otherwise derive an OpenAI base from the native host."""
    explicit = os.environ.get("OLLAMA_BASE_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    host = native_host.rstrip("/")
    if host.endswith("/v1"):
        return host
    return f"{host}/v1"


class ScriptedProvider(PlanProvider):
    """Returns plans in order. Tests and the offline demo use this to show a reject then a pass.

    ``name`` stays ``scripted`` so logs cannot be mistaken for a live model.
    """

    name = "scripted"

    def __init__(self, plans: list[dict]):
        self._plans = [copy.deepcopy(plan) for plan in plans]
        self.prompts: list[str] = []

    def generate(self, protocol_text: str) -> dict:
        self.prompts.append(protocol_text)
        if not self._plans:
            raise PlanValidationError(["scripted provider has no further plans"])
        return self._plans.pop(0)


def select_provider() -> PlanProvider:
    """Pick a provider. Ollama is the default; missing keys fall back to mock."""
    choice = os.environ.get("RFE_PLAN_PROVIDER", "ollama").strip().lower()
    if choice == "mock":
        return MockProvider()
    if choice == "gemini":
        if not os.environ.get("GEMINI_API_KEY"):
            return MockProvider()
        return GeminiProvider()
    if choice == "ollama":
        provider = OllamaProvider()
        if not provider.configured:
            return MockProvider()
        return provider
    raise RuntimeError(
        f"Unknown RFE_PLAN_PROVIDER={choice!r}. Use ollama, gemini, or mock."
    )


def compile_plan(
    protocol_text: str | None = None,
    provider: PlanProvider | None = None,
    cache_dir: Path | None = None,
) -> dict:
    """Return the plan for ``protocol_text``, using the disk cache when present.

    The cache key covers the protocol text, schema version, and temperature,
    so the same protocol always resolves to the same stored plan.
    """
    text = load_protocol_text() if protocol_text is None else protocol_text
    directory = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    key = cache_key(text)
    path = directory / f"{key}.json"
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        return validate_plan(payload["plan"])
    chosen = provider if provider is not None else select_provider()
    plan = validate_plan(chosen.generate(text))
    payload = {
        "cache_key": key,
        "provider": chosen.name,
        "model": getattr(chosen, "model", "committed-reference"),
        "temperature": TEMPERATURE,
        "plan": plan,
    }
    _atomic_write(path, payload)
    return plan


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _post_json(url: str, body: dict, headers: dict) -> dict:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Do not include the request, the URL query, or the body: both can carry the key.
        raise PlanValidationError([f"model HTTP {exc.code}"]) from exc
    except urllib.error.URLError as exc:
        raise PlanValidationError([f"model request failed: {exc.reason}"]) from exc
    except (TimeoutError, OSError) as exc:  # read timeout, connection reset
        raise PlanValidationError([f"model request failed: {type(exc).__name__}"]) from exc
