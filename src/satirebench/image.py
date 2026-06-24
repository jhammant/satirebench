"""Decode and persist image-output data URLs produced by image-capable models.

OpenRouter returns generated images as RFC 2397 ``data:`` URLs (base64). These
helpers turn those into files on disk so the rest of the pipeline can reference
stable paths instead of giant inline blobs.
"""

from __future__ import annotations

import base64
import binascii
from pathlib import Path

# Map common image MIME subtypes to file extensions. Anything unknown falls
# back to ".png" so we always produce a usable file.
_MIME_EXT: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
    "image/svg+xml": ".svg",
    "image/avif": ".avif",
}


def _ext_for_mime(mime: str) -> str:
    """Return a file extension for a MIME type, defaulting to ``.png``."""
    return _MIME_EXT.get(mime.strip().lower(), ".png")


def save_data_url(data_url: str, dest_dir: str, stem: str) -> str:
    """Decode a base64 ``data:`` URL and write it to ``dest_dir/<stem><ext>``.

    The extension is derived from the URL's MIME type. ``dest_dir`` is created
    if it does not exist. Returns the path to the written file.

    Raises ValueError if ``data_url`` is not a base64 ``data:`` URL.
    """
    if not isinstance(data_url, str) or not data_url.startswith("data:"):
        raise ValueError("not a data: URL")

    header, _, encoded = data_url[len("data:"):].partition(",")
    if not _:
        raise ValueError("malformed data: URL (missing comma separator)")

    # header looks like "image/png;base64" (params optional).
    mime, *params = header.split(";")
    is_base64 = any(p.strip().lower() == "base64" for p in params)

    if is_base64:
        try:
            payload = base64.b64decode(encoded, validate=False)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"could not base64-decode data: URL: {exc}") from exc
    else:
        # Percent-encoded (rare for images) — fall back to URL unquoting.
        from urllib.parse import unquote_to_bytes

        payload = unquote_to_bytes(encoded)

    ext = _ext_for_mime(mime or "image/png")

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    out_path = dest / f"{stem}{ext}"
    out_path.write_bytes(payload)
    return str(out_path)


def extract_image_paths(result, dest_dir: str, stem: str) -> list[str]:
    """Persist every image data URL on a CompletionResult-like object.

    ``result`` is expected to expose an ``image_data_urls`` iterable (e.g.
    client.CompletionResult). Each URL is saved with an indexed stem so multiple
    images never collide. Returns the list of written paths (``[]`` if none).
    """
    urls = list(getattr(result, "image_data_urls", None) or [])
    if not urls:
        return []

    paths: list[str] = []
    multiple = len(urls) > 1
    for i, url in enumerate(urls):
        item_stem = f"{stem}_{i}" if multiple else stem
        paths.append(save_data_url(url, dest_dir, item_stem))
    return paths
