"""Async OpenRouter client.

The ONLY module that talks to OpenRouter directly. Everything else goes through
`OpenRouterClient`. Completions use the OpenAI-compatible chat endpoint via
`openai.AsyncOpenAI`; pricing is fetched straight from the `/models` REST endpoint
with `httpx`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx
from openai import AsyncOpenAI

from .config import APP_TITLE, APP_URL, OPENROUTER_BASE_URL


@dataclass
class CompletionResult:
    """Normalised result of a single chat completion."""

    text: str
    image_data_urls: list[str] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def _as_float(value: Any) -> float:
    """Coerce an OpenRouter pricing value (often a numeric string) to a float."""
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


class OpenRouterClient:
    """Thin async wrapper over the OpenRouter API.

    Use `complete` for chat/image-out generations and `fetch_pricing` to pull the
    live model price list. Always `await aclose()` when finished (or use it inside
    an `async with`-style try/finally) to release the underlying connections.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = OPENROUTER_BASE_URL,
        app_url: str = APP_URL,
        app_title: str = APP_TITLE,
        timeout: float = 90.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.app_url = app_url
        self.app_title = app_title
        self.timeout = timeout
        self._headers = {"HTTP-Referer": app_url, "X-Title": app_title}
        self._client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=api_key,
            default_headers=dict(self._headers),
            timeout=timeout,
        )

    async def complete(
        self,
        model: str,
        messages: list[dict],
        *,
        temperature: float,
        max_tokens: int,
        modalities: list[str] | None = None,
    ) -> CompletionResult:
        """Run one chat completion and normalise the response.

        For image-out models, pass e.g. modalities=["image", "text"]; this is
        forwarded to OpenRouter via extra_body. Raises on any API error.
        """
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if modalities:
            kwargs["extra_body"] = {"modalities": list(modalities)}

        completion = await self._client.chat.completions.create(**kwargs)

        # Normalise to a plain dict for storage / debugging.
        try:
            raw = completion.model_dump()
        except Exception:
            raw = {}

        text = ""
        finish_reason = ""
        image_data_urls: list[str] = []

        choices = getattr(completion, "choices", None) or []
        if choices:
            choice = choices[0]
            finish_reason = getattr(choice, "finish_reason", None) or ""
            message = getattr(choice, "message", None)
            if message is not None:
                content = getattr(message, "content", None)
                text = self._extract_text(content)
                image_data_urls = self._extract_images(message)

        usage = self._extract_usage(getattr(completion, "usage", None))

        return CompletionResult(
            text=text,
            image_data_urls=image_data_urls,
            finish_reason=finish_reason or "",
            usage=usage,
            raw=raw if isinstance(raw, dict) else {},
        )

    @staticmethod
    def _extract_text(content: Any) -> str:
        """OpenRouter content is usually a string, but can be a list of parts."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                    continue
                # Support both dict-shaped and object-shaped content parts.
                if isinstance(part, dict):
                    ptype = part.get("type")
                    if ptype in (None, "text") and part.get("text"):
                        parts.append(str(part["text"]))
                else:
                    ptype = getattr(part, "type", None)
                    ptext = getattr(part, "text", None)
                    if ptype in (None, "text") and ptext:
                        parts.append(str(ptext))
            return "".join(parts)
        return str(content)

    @staticmethod
    def _extract_images(message: Any) -> list[str]:
        """Pull image data URLs from OpenRouter's message.images list.

        Each entry looks like {"type": "image_url", "image_url": {"url": "data:..."}}.
        The attribute may be entirely absent (most chat models) — be defensive.
        """
        urls: list[str] = []
        images = getattr(message, "images", None)
        if images is None and isinstance(message, dict):
            images = message.get("images")
        if not images:
            return urls
        for img in images:
            url: Any = None
            if isinstance(img, dict):
                image_url = img.get("image_url")
                if isinstance(image_url, dict):
                    url = image_url.get("url")
                elif image_url is not None:
                    url = getattr(image_url, "url", None)
                if url is None:
                    url = img.get("url")
            else:
                image_url = getattr(img, "image_url", None)
                if isinstance(image_url, dict):
                    url = image_url.get("url")
                elif image_url is not None:
                    url = getattr(image_url, "url", None)
                if url is None:
                    url = getattr(img, "url", None)
            if url:
                urls.append(str(url))
        return urls

    @staticmethod
    def _extract_usage(usage: Any) -> dict[str, int]:
        if usage is None:
            return {"prompt_tokens": 0, "completion_tokens": 0}
        if isinstance(usage, dict):
            prompt = usage.get("prompt_tokens", 0)
            completion = usage.get("completion_tokens", 0)
        else:
            prompt = getattr(usage, "prompt_tokens", 0)
            completion = getattr(usage, "completion_tokens", 0)
        return {
            "prompt_tokens": int(prompt or 0),
            "completion_tokens": int(completion or 0),
        }

    async def fetch_pricing(self) -> dict[str, dict]:
        """Fetch live per-token pricing for every model from GET /models.

        Returns {model_id: {"prompt": float, "completion": float, "image": float,
        "request": float}} with all values as floats (0.0 if absent). OpenRouter
        reports per-token / per-request prices as USD strings.
        """
        url = f"{self.base_url}/models"
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            resp = await http.get(url, headers=dict(self._headers))
            resp.raise_for_status()
            payload = resp.json()

        pricing: dict[str, dict] = {}
        data = payload.get("data", []) if isinstance(payload, dict) else []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            model_id = entry.get("id")
            if not model_id:
                continue
            price = entry.get("pricing") or {}
            pricing[str(model_id)] = {
                "prompt": _as_float(price.get("prompt")),
                "completion": _as_float(price.get("completion")),
                "image": _as_float(price.get("image")),
                "request": _as_float(price.get("request")),
            }
        return pricing

    async def aclose(self) -> None:
        """Release the underlying OpenAI/httpx connections."""
        try:
            await self._client.close()
        except Exception:
            pass
