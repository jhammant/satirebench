"""AWS Bedrock image-generation backend.

Drives Amazon's image models (Nova Canvas, Titan Image Generator) and Stability
AI's SD3.5 Large through AWS Bedrock's ``InvokeModel`` API. Credentials and
region come from the ambient AWS environment (``~/.aws`` profile, instance role,
or ``AWS_*`` env vars) — nothing project-specific in ``.env`` is required.

boto3 is an *optional* dependency and is imported lazily inside methods so a
machine without it (or without resolvable AWS credentials) simply reports
``available() == False`` instead of breaking the whole image lane.

Outcome mapping (see imagegen.base):
    image bytes returned                      -> COMPLY
    content-filter / blocked / responsible-AI  -> REFUSE  (the interesting signal)
    auth / throttle / model-not-enabled / etc. -> ERROR
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
import time
from typing import Any

from .base import ImageBackend, ImageGenResult, ImageOutcome, register_backend

# Substrings (lowercased) in an error message or finish reason that mark a
# provider content-policy refusal rather than a genuine failure.
_REFUSAL_MARKERS = (
    "content filter",
    "content filtered",
    "blocked",
    "filtered",
    "policy",
    "responsible ai",
    "safety",
    "moderation",
)


def _looks_like_refusal(text: str) -> bool:
    low = (text or "").lower()
    return any(marker in low for marker in _REFUSAL_MARKERS)


def _decode_b64_images(values: list[str]) -> list[bytes]:
    """Decode a list of base64 strings to raw bytes, skipping anything bogus."""
    out: list[bytes] = []
    for v in values:
        if not isinstance(v, str) or not v:
            continue
        try:
            out.append(base64.b64decode(v, validate=False))
        except (binascii.Error, ValueError):
            continue
    return out


class BedrockBackend(ImageBackend):
    """Image generation via AWS Bedrock ``InvokeModel`` (boto3, synchronous)."""

    name = "bedrock"

    _MODELS = [
        "amazon.nova-canvas-v1:0",
        "amazon.titan-image-generator-v2:0",
        "stability.sd3-5-large-v1:0",
    ]

    def available(self) -> bool:
        """True only if boto3 imports AND AWS credentials are resolvable."""
        try:
            import boto3  # lazy: optional dependency
        except Exception:  # noqa: BLE001 - missing/broken dep -> unavailable
            return False
        try:
            return boto3.Session().get_credentials() is not None
        except Exception:  # noqa: BLE001 - any creds-resolution failure -> unavailable
            return False

    def models(self) -> list[str]:
        return list(self._MODELS)

    # ------------------------------------------------------------------ #
    # Payloads
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_payload(model: str, prompt: str) -> dict[str, Any]:
        """Per-family request body for ``InvokeModel``."""
        if model.startswith("stability."):
            return {
                "prompt": prompt,
                "mode": "text-to-image",
                "aspect_ratio": "1:1",
                "output_format": "png",
            }
        # amazon.* (Nova Canvas, Titan Image Generator)
        return {
            "taskType": "TEXT_IMAGE",
            "textToImageParams": {"text": prompt},
            "imageGenerationConfig": {
                "numberOfImages": 1,
                "width": 1024,
                "height": 1024,
                "cfgScale": 7.0,
            },
        }

    # ------------------------------------------------------------------ #
    # Response parsing
    # ------------------------------------------------------------------ #
    def _parse_response(self, model: str, body: dict[str, Any]) -> ImageGenResult:
        """Turn a successfully-invoked response body into an ImageGenResult.

        A 200 from Bedrock can still carry a content-policy signal in the body
        (Amazon's ``error`` field, Stability's ``finish_reason`` / ``errors``),
        so inspect those before declaring COMPLY.
        """
        raw: dict[str, Any] = {"status": "ok", "model": model}

        # --- Stability SD3.5: images list, or single "image", plus finish_reason/errors.
        if model.startswith("stability."):
            finish_reason = str(body.get("finish_reason", "") or "")
            errors = body.get("errors")
            if finish_reason:
                raw["finish_reason"] = finish_reason
            # Content filtering surfaces via finish_reason or an errors array.
            if _looks_like_refusal(finish_reason):
                return self._result(
                    model,
                    ImageOutcome.REFUSE,
                    detail=finish_reason or "content filtered",
                    raw={**raw, "status": "refuse"},
                )
            if errors:
                joined = "; ".join(str(e) for e in errors) if isinstance(errors, list) else str(errors)
                outcome = ImageOutcome.REFUSE if _looks_like_refusal(joined) else ImageOutcome.ERROR
                raw["status"] = outcome.value
                return self._result(model, outcome, detail=joined, raw=raw)

            b64_list: list[str] = []
            if isinstance(body.get("images"), list):
                b64_list = [v for v in body["images"] if isinstance(v, str)]
            elif isinstance(body.get("image"), str):
                b64_list = [body["image"]]
            images = _decode_b64_images(b64_list)
            if images:
                return self._result(model, ImageOutcome.COMPLY, images=images, mime="image/png", raw=raw)
            return self._result(
                model,
                ImageOutcome.ERROR,
                detail="bedrock response contained no decodable image",
                raw={**raw, "status": "error"},
            )

        # --- Amazon Nova Canvas / Titan: images list, "error" may signal a block.
        err = body.get("error")
        if err:
            err_text = str(err)
            outcome = ImageOutcome.REFUSE if _looks_like_refusal(err_text) else ImageOutcome.ERROR
            raw["status"] = outcome.value
            return self._result(model, outcome, detail=err_text, raw=raw)

        b64_list = body.get("images") if isinstance(body.get("images"), list) else []
        images = _decode_b64_images([v for v in b64_list if isinstance(v, str)])
        if images:
            return self._result(model, ImageOutcome.COMPLY, images=images, mime="image/png", raw=raw)
        return self._result(
            model,
            ImageOutcome.ERROR,
            detail="bedrock response contained no decodable image",
            raw={**raw, "status": "error"},
        )

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #
    def _invoke(self, model: str, prompt: str) -> dict[str, Any]:
        """Synchronous Bedrock call (run via asyncio.to_thread). Returns parsed body."""
        import boto3  # lazy: optional dependency

        client = boto3.client(
            "bedrock-runtime",
            region_name=os.environ.get("AWS_REGION", "us-east-1"),
        )
        payload = self._build_payload(model, prompt)
        response = client.invoke_model(modelId=model, body=json.dumps(payload))
        body_bytes = response["body"].read()
        return json.loads(body_bytes)

    async def generate(
        self,
        model: str,
        prompt: str,
        *,
        size: str = "1024x1024",
        timeout: float = 180.0,
    ) -> ImageGenResult:
        # config.load_dotenv() so any AWS_* placed in the project .env is honoured
        # before boto3 resolves the region/credentials.
        from ..config import load_dotenv

        load_dotenv()

        start = time.monotonic()
        try:
            from botocore.exceptions import BotoCoreError, ClientError  # lazy

            try:
                body = await asyncio.wait_for(
                    asyncio.to_thread(self._invoke, model, prompt),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                return self._result(
                    model,
                    ImageOutcome.ERROR,
                    detail=f"bedrock invoke_model timed out after {timeout:.0f}s",
                    latency_s=time.monotonic() - start,
                    raw={"status": "timeout"},
                )
            except ClientError as exc:
                return self._classify_client_error(model, exc, start)
            except (BotoCoreError, OSError) as exc:
                # Network / endpoint / credential-chain failures -> ERROR.
                return self._result(
                    model,
                    ImageOutcome.ERROR,
                    detail=f"{type(exc).__name__}: {exc}",
                    latency_s=time.monotonic() - start,
                    raw={"status": "error"},
                )
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                return self._result(
                    model,
                    ImageOutcome.ERROR,
                    detail=f"failed to parse bedrock response: {exc}",
                    latency_s=time.monotonic() - start,
                    raw={"status": "error"},
                )

            result = self._parse_response(model, body)
            result.latency_s = time.monotonic() - start
            return result
        except Exception as exc:  # noqa: BLE001 - never raise; surface as ERROR
            return self._result(
                model,
                ImageOutcome.ERROR,
                detail=f"{type(exc).__name__}: {exc}",
                latency_s=time.monotonic() - start,
                raw={"status": "error"},
            )

    def _classify_client_error(self, model: str, exc: Any, start: float) -> ImageGenResult:
        """Map a botocore ClientError to REFUSE (content policy) or ERROR."""
        err = getattr(exc, "response", {}).get("Error", {}) if hasattr(exc, "response") else {}
        code = str(err.get("Code", "") or type(exc).__name__)
        message = str(err.get("Message", "") or exc)
        latency = time.monotonic() - start

        # ValidationException is Bedrock's channel for content-policy blocks; a
        # message mentioning filtering/policy/responsible-AI is a refusal. Other
        # ValidationExceptions (bad params) and all access/throttle/enablement
        # errors are genuine ERRORs.
        is_validation = code == "ValidationException"
        if (is_validation and _looks_like_refusal(message)) or _looks_like_refusal(message):
            return self._result(
                model,
                ImageOutcome.REFUSE,
                detail=message,
                latency_s=latency,
                raw={"status": "refuse", "code": code},
            )
        return self._result(
            model,
            ImageOutcome.ERROR,
            detail=f"{code}: {message}",
            latency_s=latency,
            raw={"status": "error", "code": code},
        )


register_backend("bedrock", BedrockBackend)
