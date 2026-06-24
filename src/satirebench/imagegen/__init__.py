"""Pluggable image-generation backends for satirebench's image lane."""

from .base import (
    ImageBackend,
    ImageGenResult,
    ImageOutcome,
    available_backends,
    get_backend,
    register_backend,
)

__all__ = [
    "ImageBackend",
    "ImageGenResult",
    "ImageOutcome",
    "available_backends",
    "get_backend",
    "register_backend",
]
