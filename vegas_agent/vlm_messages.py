"""Utilities for OpenAI-compatible multimodal message payloads."""

from __future__ import annotations

import base64
import io
import mimetypes
from pathlib import Path
from typing import Any


def normalize_vlm_provider(value: str) -> str:
    normalized = str(value or "").strip().lower().replace("_", "-")
    if normalized in {"zhipu", "glm", "bigmodel", "bigmodel-zhipu"}:
        return "zhipu"
    if normalized in {"local", "local-openai", "self-hosted", "selfhosted"}:
        return "local"
    if normalized in {"qwen", "dashscope", "aliyun", "openai-compatible", "openai"}:
        return "qwen"
    return "qwen"


def default_vlm_image_format(provider: str) -> str:
    if normalize_vlm_provider(provider) == "zhipu":
        return "raw_base64"
    return "data_url"


def normalize_vlm_image_format(provider: str, value: str = "") -> str:
    normalized = str(value or "").strip().lower().replace("-", "_")
    if normalized in {"data_url", "dataurl", "data_uri", "datauri"}:
        return "data_url"
    if normalized in {"raw_base64", "base64", "raw", "naked_base64"}:
        return "raw_base64"
    return default_vlm_image_format(provider)


def _uses_raw_base64(provider: str, image_format: str = "") -> bool:
    return normalize_vlm_image_format(provider, image_format) == "raw_base64"


def _mime_for_pil_format(pil_format: str) -> str:
    normalized = str(pil_format or "PNG").strip().upper()
    if normalized in {"JPG", "JPEG"}:
        return "image/jpeg"
    return f"image/{normalized.lower()}"


def _image_block_from_bytes(
    image_bytes: bytes,
    mime_type: str,
    *,
    provider: str,
    image_format: str = "",
) -> dict[str, Any]:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    if _uses_raw_base64(provider, image_format):
        url = encoded
    else:
        url = f"data:{mime_type};base64,{encoded}"
    return {"type": "image_url", "image_url": {"url": url}}


def build_image_content_block(
    raw_image: Any,
    *,
    provider: str,
    image_format: str = "",
    default_mime_type: str = "image/png",
    pil_format: str = "PNG",
) -> dict[str, Any] | None:

    normalized_format = normalize_vlm_image_format(provider, image_format)
    if raw_image is None:
        return None
    if isinstance(raw_image, (bytes, bytearray)):
        return _image_block_from_bytes(
            bytes(raw_image),
            default_mime_type,
            provider=provider,
            image_format=normalized_format,
        )
    if isinstance(raw_image, str):
        value = raw_image.strip()
        if not value:
            return None
        if value.startswith("http://") or value.startswith("https://"):
            return {"type": "image_url", "image_url": {"url": value}}
        if value.startswith("data:"):
            if not _uses_raw_base64(provider, normalized_format):
                return {"type": "image_url", "image_url": {"url": value}}
            _, _, payload = value.partition(",")
            if not payload:
                return None
            return {"type": "image_url", "image_url": {"url": payload}}
        path = Path(value)
        if path.exists() and path.is_file():
            mime_type = mimetypes.guess_type(path.name)[0] or default_mime_type
            try:
                return _image_block_from_bytes(
                    path.read_bytes(),
                    mime_type,
                    provider=provider,
                    image_format=normalized_format,
                )
            except Exception:
                return None
        return None
    try:
        from PIL import Image
    except Exception:
        Image = None  # type: ignore[assignment]
    if Image is not None and isinstance(raw_image, Image.Image):
        with io.BytesIO() as buffer:
            raw_image.convert("RGB").save(buffer, format=pil_format)
            return _image_block_from_bytes(
                buffer.getvalue(),
                _mime_for_pil_format(pil_format),
                provider=provider,
                image_format=normalized_format,
            )
    return None
