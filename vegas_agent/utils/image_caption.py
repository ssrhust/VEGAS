"""Image caption lookup from image_url_caption.json.

Configure via IMAGE_CAPTION_PATH environment variable, or place the file at
``data/image_url_caption.json`` relative to the project root.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


_CAPTION_CACHE: dict[str, dict[str, dict[str, str]]] | None = None


def _caption_path() -> Path:
    import os
    env = os.getenv("IMAGE_CAPTION_PATH", "")
    if env:
        return Path(env)
    # Default: look relative to the project root (3 levels up from this file)
    return Path(__file__).resolve().parents[3] / "data" / "image_url_caption.json"


def _load_captions() -> dict[str, dict[str, dict[str, str]]]:
    global _CAPTION_CACHE
    if _CAPTION_CACHE is not None:
        return _CAPTION_CACHE
    path = _caption_path()
    if not path.exists():
        _CAPTION_CACHE = {}
        return _CAPTION_CACHE
    with path.open("r", encoding="utf-8") as f:
        _CAPTION_CACHE = json.load(f)
    return _CAPTION_CACHE


def get_image_caption(raw_image: Any) -> str:
    """Find a caption from the raw image path; return an empty string if absent."""
    if not raw_image:
        return ""
    image_name = Path(str(raw_image)).name  # e.g. doc123_1.jpg
    stem = image_name.replace(".jpg", "").replace(".png", "").replace(".jpeg", "")
    # The document ID is before the final underscore; the image index follows it.
    parts = stem.rsplit("_", 1)
    if len(parts) != 2:
        return ""
    doc_id, img_idx = parts
    captions = _load_captions()
    doc = captions.get(doc_id, {})
    if isinstance(doc, dict):
        entry = doc.get(img_idx, {})
        if isinstance(entry, dict):
            return str(entry.get("caption", "") or "").strip()
    return ""

