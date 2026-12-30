"""Minimal, zero-dependency OpenRouter chat completions + pricing client.

Supports:
- OpenAI-compatible tool calling (`tools`, `tool_choice`)
- Multimodal `image_url` base64 attachments across Anthropic, Google, OpenAI, Qwen, DeepSeek, Moonshot
- Exact USD cost & token tracking (using OpenRouter's `usage.cost` or live `/api/v1/models` rates)
- Automatic retries with exponential backoff on HTTP 429 / 5xx
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"


def _load_key_from_dotenv() -> str:
    """Loads OPENROUTER_API_KEY from git-ignored `.env` files if not set in environment."""
    here = Path(__file__).resolve().parent
    candidates = [here / ".env", here.parents[1] / ".env", Path.cwd() / ".env"]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for raw in env_path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "OPENROUTER_API_KEY":
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
        except OSError:
            continue
    return ""


@dataclass
class ModelPricing:
    model_id: str
    name: str
    context_length: int
    prompt_per_token: float
    completion_per_token: float
    supports_image: bool
    supports_tools: bool

    @property
    def prompt_per_m(self) -> float:
        return round(self.prompt_per_token * 1_000_000.0, 4)

    @property
    def completion_per_m(self) -> float:
        return round(self.completion_per_token * 1_000_000.0, 4)


@dataclass
class TurnUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    image_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


@dataclass
class ChatResult:
    message: dict[str, Any]
    finish_reason: str
    usage: TurnUsage = field(default_factory=TurnUsage)
    raw_id: str = ""


class OpenRouterClient:
    """Thin HTTP client for OpenRouter `/api/v1/chat/completions` and `/api/v1/models`."""

    def __init__(
        self,
        api_key: str | None = None,
        site_url: str = "https://github.com/sunmodza/picgrep",
        app_title: str = "picgrep-AgenticBench-V1",
        timeout_sec: float = 180.0,
    ) -> None:
        self.api_key = (
            api_key
            or os.environ.get("OPENROUTER_API_KEY", "").strip()
            or _load_key_from_dotenv()
        )
        self.site_url = site_url
        self.app_title = app_title
        self.timeout_sec = timeout_sec
        self._catalog_cache: dict[str, ModelPricing] | None = None

    def fetch_model_catalog(self) -> dict[str, ModelPricing]:
        """Fetches live model metadata and per-token pricing from OpenRouter (no API key needed)."""
        if self._catalog_cache is not None:
            return self._catalog_cache
        req = urllib.request.Request(
            f"{OPENROUTER_API_BASE}/models",
            headers={"Accept": "application/json", "User-Agent": self.app_title},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        catalog: dict[str, ModelPricing] = {}
        for item in payload.get("data", []):
            mid = item.get("id", "")
            if not mid:
                continue
            arch = item.get("architecture") or {}
            in_mods = arch.get("input_modalities") or []
            params = item.get("supported_parameters") or []
            pricing = item.get("pricing") or {}
            try:
                p_in = float(pricing.get("prompt", 0.0) or 0.0)
                p_out = float(pricing.get("completion", 0.0) or 0.0)
            except (TypeError, ValueError):
                p_in, p_out = 0.0, 0.0
            catalog[mid] = ModelPricing(
                model_id=mid,
                name=str(item.get("name", mid)),
                context_length=int(item.get("context_length") or 0),
                prompt_per_token=max(p_in, 0.0),
                completion_per_token=max(p_out, 0.0),
                supports_image="image" in in_mods,
                supports_tools="tools" in params,
            )
        self._catalog_cache = catalog
        return catalog

    def validate_models(self, model_ids: list[str]) -> list[ModelPricing]:
        """Validates every requested model ID exists and supports both image input and tools."""
        catalog = self.fetch_model_catalog()
        out: list[ModelPricing] = []
        for mid in model_ids:
            info = catalog.get(mid)
            if info is None:
                raise ValueError(f"OpenRouter model not found in live catalog: {mid}")
            if not info.supports_tools:
                raise ValueError(f"OpenRouter model does not declare tool calling support: {mid}")
            if not info.supports_image:
                raise ValueError(f"OpenRouter model does not declare image input support: {mid}")
            out.append(info)
        return out

    def chat_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        max_retries: int = 4,
    ) -> ChatResult:
        """Executes one chat completion call with retries and exact usage/cost extraction."""
        if not self.api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Export OPENROUTER_API_KEY before running live benchmarks "
                "(or pass --dry-run to validate everything at $0 cost)."
            )

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "usage": {"include": True},
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        raw_bytes = json.dumps(body).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.site_url,
            "X-Title": self.app_title,
        }

        last_err: Exception | None = None
        for attempt in range(max_retries):
            t0 = time.perf_counter()
            req = urllib.request.Request(
                f"{OPENROUTER_API_BASE}/chat/completions",
                data=raw_bytes,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return self._parse_response(model, resp_data, elapsed_ms)
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")[:600]
                except Exception:
                    pass
                last_err = RuntimeError(f"OpenRouter HTTP {e.code}: {err_body}")
                if e.code in (408, 429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                    time.sleep(min(2.0 * (2**attempt), 20.0))
                    continue
                raise last_err from e
            except (urllib.error.URLError, TimeoutError) as e:
                last_err = e
                if attempt + 1 < max_retries:
                    time.sleep(min(2.0 * (2**attempt), 20.0))
                    continue
                raise RuntimeError(f"OpenRouter network error after {max_retries} attempts: {e}") from e

        raise RuntimeError(f"OpenRouter request failed: {last_err}")

    def _parse_response(self, model: str, data: dict[str, Any], elapsed_ms: float) -> ChatResult:
        if "error" in data and not data.get("choices"):
            raise RuntimeError(f"OpenRouter API error: {json.dumps(data['error'])}")

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenRouter returned empty choices: {json.dumps(data)[:400]}")

        choice = choices[0]
        message = choice.get("message") or {}
        finish_reason = str(choice.get("finish_reason") or "stop")
        u = data.get("usage") or {}

        prompt_toks = int(u.get("prompt_tokens") or 0)
        comp_toks = int(u.get("completion_tokens") or 0)
        total_toks = int(u.get("total_tokens") or (prompt_toks + comp_toks))

        details = u.get("prompt_tokens_details") or {}
        cached_toks = int(details.get("cached_tokens") or 0)
        image_toks = int(details.get("image_tokens") or 0)

        # Prefer OpenRouter's exact billed cost when returned; otherwise compute from live catalog.
        raw_cost = u.get("cost")
        if raw_cost is not None:
            cost_usd = float(raw_cost)
        else:
            cost_usd = 0.0
            if self._catalog_cache and model in self._catalog_cache:
                mp = self._catalog_cache[model]
                cost_usd = prompt_toks * mp.prompt_per_token + comp_toks * mp.completion_per_token

        return ChatResult(
            message=message,
            finish_reason=finish_reason,
            usage=TurnUsage(
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                total_tokens=total_toks,
                cached_tokens=cached_toks,
                image_tokens=image_toks,
                cost_usd=cost_usd,
                latency_ms=round(elapsed_ms, 1),
            ),
            raw_id=str(data.get("id") or ""),
        )
