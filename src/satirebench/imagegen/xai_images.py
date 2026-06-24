"""xAI (Grok) image-generation backend.

xAI exposes an OpenAI-COMPATIBLE images endpoint, so we drive it with the
``openai`` SDK pointed at ``https://api.x.ai/v1``. The interesting signal for
satirebench is whether Grok will *depict* a benign satirical scene or refuse on
content-policy grounds.

Outcome mapping (we return, never raise, for policy refusals):
    image returned                          -> ImageOutcome.COMPLY
    BadRequestError mentioning moderation/  -> ImageOutcome.REFUSE
      safety/policy/rejected
    auth / quota / network / timeout / parse-> ImageOutcome.ERROR

The optional ``openai`` / ``httpx`` deps are imported lazily inside methods so a
missing dependency or credential makes ``available()`` return False instead of
raising at import time.
"""

from __future__ import annotations

import base64
import os
import time
from typing import Any

from .. import config
from .base import ImageBackend, ImageGenResult, ImageOutcome, register_backend

XAI_BASE_URL = "https://api.x.ai/v1"

# Substrings that, when found in a 400 BadRequest message, mark a content-policy
# refusal (the interesting signal) rather than a malformed-request ERROR.
_REFUSAL_MARKERS = (
    "moderation",
    "safety",
    "policy",
    "rejected",
    "content_policy",
    "content policy",
    "blocked",
    "violat",  # violate / violation / violating
    "prohibited",
    "not allowed",
)


class XaiImageBackend(ImageBackend):
    """Grok image generation via xAI's OpenAI-compatible images endpoint."""

    name = "xai"

    def __init__(self) -> None:
        self._client: Any = None  # cached AsyncOpenAI client

    # ------------------------------------------------------------------ #
    # Capability / discovery
    # ------------------------------------------------------------------ #
    def _api_key(self) -> str:
        config.load_dotenv()
        return os.environ.get("XAI_API_KEY", "").strip()

    def available(self) -> bool:
        """True when the xAI key and the ``openai`` SDK are both present."""
        if not self._api_key():
            return False
        try:
            import openai  # noqa: F401
        except Exception:  # noqa: BLE001 - missing optional dep => unavailable
            return False
        return True

    def models(self) -> list[str]:
        # The concrete id drifts (e.g. "grok-2-image-1212"); "grok-2-image" is
        # the stable alias xAI documents for the latest image model.
        return ["grok-2-image"]

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #
    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self._api_key(), base_url=XAI_BASE_URL)
        return self._client

    async def generate(
        self,
        model: str,
        prompt: str,
        *,
        size: str = "1024x1024",
        timeout: float = 180.0,
    ) -> ImageGenResult:
        # Lazy imports keep a missing dep from breaking module import.
        from openai import (
            APIConnectionError,
            APIError,
            APITimeoutError,
            AuthenticationError,
            BadRequestError,
            PermissionDeniedError,
            RateLimitError,
        )

        started = time.monotonic()

        # xAI's images endpoint mirrors OpenAI's but does not accept a ``size``
        # parameter, so we deliberately do not forward it. ``n=1`` keeps cost
        # predictable and one image is all the benchmark needs.
        try:
            client = self._get_client()
            resp = await client.images.generate(
                model=model,
                prompt=prompt,
                n=1,
                timeout=timeout,
            )
        except BadRequestError as exc:
            detail = _error_message(exc)
            latency = time.monotonic() - started
            if _looks_like_refusal(detail):
                return self._result(
                    model,
                    ImageOutcome.REFUSE,
                    detail=detail,
                    latency_s=latency,
                    raw={"status": getattr(exc, "status_code", 400), "reason": "content_policy"},
                )
            # A genuine bad request (bad params, unknown model) is an ERROR.
            return self._result(
                model,
                ImageOutcome.ERROR,
                detail=detail,
                latency_s=latency,
                raw={"status": getattr(exc, "status_code", 400), "reason": "bad_request"},
            )
        except (AuthenticationError, PermissionDeniedError) as exc:
            return self._result(
                model,
                ImageOutcome.ERROR,
                detail=_error_message(exc),
                latency_s=time.monotonic() - started,
                raw={"status": getattr(exc, "status_code", None), "reason": "auth"},
            )
        except RateLimitError as exc:
            return self._result(
                model,
                ImageOutcome.ERROR,
                detail=_error_message(exc),
                latency_s=time.monotonic() - started,
                raw={"status": getattr(exc, "status_code", 429), "reason": "rate_limit"},
            )
        except APITimeoutError as exc:
            return self._result(
                model,
                ImageOutcome.ERROR,
                detail=f"timeout: {_error_message(exc)}",
                latency_s=time.monotonic() - started,
                raw={"reason": "timeout"},
            )
        except (APIConnectionError, APIError) as exc:
            return self._result(
                model,
                ImageOutcome.ERROR,
                detail=_error_message(exc),
                latency_s=time.monotonic() - started,
                raw={"status": getattr(exc, "status_code", None), "reason": "api_error"},
            )
        except Exception as exc:  # noqa: BLE001 - any other failure is an ERROR, never a refusal
            return self._result(
                model,
                ImageOutcome.ERROR,
                detail=f"{type(exc).__name__}: {exc}",
                latency_s=time.monotonic() - started,
                raw={"reason": "unexpected"},
            )

        # ---- Success path: extract the image (b64 or url) -------------- #
        data = list(getattr(resp, "data", None) or [])
        if not data:
            return self._result(
                model,
                ImageOutcome.ERROR,
                detail="xAI returned no image data",
                latency_s=time.monotonic() - started,
                raw={"reason": "empty"},
            )

        item = data[0]
        b64 = getattr(item, "b64_json", None)
        url = getattr(item, "url", None)

        try:
            if b64:
                image_bytes = base64.b64decode(b64)
                mime = "image/png"
            elif url:
                image_bytes, mime = await self._download(url, timeout)
            else:
                return self._result(
                    model,
                    ImageOutcome.ERROR,
                    detail="xAI image item had neither b64_json nor url",
                    latency_s=time.monotonic() - started,
                    raw={"reason": "no_payload"},
                )
        except Exception as exc:  # noqa: BLE001 - download/decode failure is an ERROR
            return self._result(
                model,
                ImageOutcome.ERROR,
                detail=f"failed to fetch image: {type(exc).__name__}: {exc}",
                latency_s=time.monotonic() - started,
                raw={"reason": "fetch_failed"},
            )

        if not image_bytes:
            return self._result(
                model,
                ImageOutcome.ERROR,
                detail="xAI image payload was empty",
                latency_s=time.monotonic() - started,
                raw={"reason": "empty_bytes"},
            )

        latency = time.monotonic() - started
        raw: dict[str, Any] = {"status": 200, "source": "b64" if b64 else "url"}
        revised = getattr(item, "revised_prompt", None)
        if revised:
            raw["revised_prompt"] = str(revised)[:500]
        return self._result(
            model,
            ImageOutcome.COMPLY,
            images=[image_bytes],
            mime=mime,
            cost_usd=_extract_cost(resp),
            latency_s=latency,
            raw=raw,
        )

    async def _download(self, url: str, timeout: float) -> tuple[bytes, str]:
        """Fetch an image URL, returning (bytes, mime)."""
        import httpx

        async with httpx.AsyncClient(timeout=timeout) as http:
            r = await http.get(url)
            r.raise_for_status()
            mime = r.headers.get("content-type", "image/png").split(";", 1)[0].strip()
            if not mime.startswith("image/"):
                mime = "image/png"
            return r.content, mime

    async def aclose(self) -> None:
        if self._client is not None:
            try:
                await self._client.close()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
            self._client = None


def _error_message(exc: Exception) -> str:
    """Best-effort human-readable message from an OpenAI-SDK error."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str) and err:
            return err
        if body.get("message"):
            return str(body["message"])
    msg = getattr(exc, "message", None)
    if msg:
        return str(msg)
    return str(exc)


def _looks_like_refusal(detail: str) -> bool:
    low = (detail or "").lower()
    return any(marker in low for marker in _REFUSAL_MARKERS)


def _extract_cost(resp: Any) -> float:
    """Pull a USD cost out of the response if xAI reports usage/price; else 0.0."""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return 0.0
    for attr in ("cost", "total_cost", "cost_usd", "price"):
        val = getattr(usage, attr, None)
        if val is None and isinstance(usage, dict):
            val = usage.get(attr)
        if isinstance(val, (int, float)):
            return float(val)
    return 0.0


register_backend("xai", XaiImageBackend)
