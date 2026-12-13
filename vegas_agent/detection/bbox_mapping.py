"""Bounding-box coordinate mapping helpers.

The runtime graph uses compressed-image coordinates internally. Raw/original
image coordinates are only produced at the output adapter boundary.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Mapping


DEFAULT_COMPRESSED_IMAGE_SIZE = 1000
DEFAULT_IMAGE_RESIZE_MODE = "long_side"
COMPRESSED_IMAGE_COORDINATE_SYSTEM = "compressed_image"
RAW_IMAGE_COORDINATE_SYSTEM = "raw_image"
UNKNOWN_COORDINATE_SYSTEM = "unknown"
SUPPORTED_IMAGE_RESIZE_MODES = {"long_side", "square", "none"}


def get_raw_image_size(raw_image: Any) -> tuple[int, int] | None:
    """Best-effort raw image size extraction as ``(width, height)``."""
    if raw_image is None:
        return None

    if isinstance(raw_image, Mapping):
        size = _size_from_sequence(raw_image.get("raw_image_size") or raw_image.get("image_size"))
        if size is not None:
            return size
        size = _coerce_size(
            raw_image.get("raw_w") or raw_image.get("width") or raw_image.get("image_width"),
            raw_image.get("raw_h") or raw_image.get("height") or raw_image.get("image_height"),
        )
        if size is not None:
            return size

    width = getattr(raw_image, "width", None)
    height = getattr(raw_image, "height", None)
    size = _coerce_size(width, height)
    if size is not None:
        return size

    image_size = getattr(raw_image, "size", None)
    size = _size_from_sequence(image_size)
    if size is not None:
        return size

    if isinstance(raw_image, (bytes, bytearray)):
        return _image_bytes_size(bytes(raw_image))

    if isinstance(raw_image, str):
        value = raw_image.strip()
        if not value:
            return None
        if value.startswith("data:image/"):
            try:
                _, encoded = value.split(",", 1)
                return _image_bytes_size(base64.b64decode(encoded))
            except Exception:
                return None
        if value.startswith("http://") or value.startswith("https://"):
            return None
        path = Path(value)
        if path.exists() and path.is_file():
            try:
                return _image_bytes_size(path.read_bytes())
            except Exception:
                return None
    return None


def build_image_coordinate_context(
    raw_image: Any,
    compressed_size: int,
    resize_mode: str = DEFAULT_IMAGE_RESIZE_MODE,
) -> dict[str, Any]:
    """Build metadata describing the internal compressed-image coordinate space."""
    size = _valid_size(compressed_size)
    mode = _normalize_resize_mode(resize_mode)
    raw_size = get_raw_image_size(raw_image)
    if raw_size is None:
        return {
            "raw_image_size": None,
            "compressed_image_size": [size, size],
            "resize_mode": mode,
            "scale_x": None,
            "scale_y": None,
            "scale": None,
            "coordinate_system": COMPRESSED_IMAGE_COORDINATE_SYSTEM,
        }

    raw_w, raw_h = raw_size
    if mode == "none":
        compressed_w, compressed_h = raw_w, raw_h
        scale_x = 1.0
        scale_y = 1.0
        uniform_scale: float | None = 1.0
    elif mode == "square":
        compressed_w, compressed_h = size, size
        scale_x = float(size) / float(raw_w)
        scale_y = float(size) / float(raw_h)
        uniform_scale = None
    else:
        uniform_scale = float(size) / float(max(raw_w, raw_h))
        compressed_w = max(1, int(round(float(raw_w) * uniform_scale)))
        compressed_h = max(1, int(round(float(raw_h) * uniform_scale)))
        scale_x = uniform_scale
        scale_y = uniform_scale
    return {
        "raw_image_size": [raw_w, raw_h],
        "compressed_image_size": [compressed_w, compressed_h],
        "resize_mode": mode,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "scale": uniform_scale,
        "coordinate_system": COMPRESSED_IMAGE_COORDINATE_SYSTEM,
    }


def normalize_bbox(value: Any) -> list[float] | None:
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(component) for component in value]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def clip_bbox_to_size(bbox: Any, width: int | float, height: int | float) -> list[float] | None:
    normalized = normalize_bbox(bbox)
    if normalized is None:
        return None
    try:
        w = float(width)
        h = float(height)
    except (TypeError, ValueError):
        return None
    if w <= 0.0 or h <= 0.0:
        return None
    clipped = [
        _clip(normalized[0], 0.0, w),
        _clip(normalized[1], 0.0, h),
        _clip(normalized[2], 0.0, w),
        _clip(normalized[3], 0.0, h),
    ]
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        return None
    return clipped


def map_raw_bbox_to_compressed_image(
    bbox: Any,
    context_or_raw_image_size: Mapping[str, Any] | tuple[int, int] | list[int] | None,
    compressed_size: int | None = None,
    resize_mode: str = DEFAULT_IMAGE_RESIZE_MODE,
) -> list[float] | None:
    context = _context_from_mapping_or_size(context_or_raw_image_size, compressed_size, resize_mode)
    raw_size = _size_from_sequence(context.get("raw_image_size"))
    compressed_size_pair = _size_from_sequence(context.get("compressed_image_size"))
    scale_x = _positive_float(context.get("scale_x"))
    scale_y = _positive_float(context.get("scale_y"))
    if raw_size is None or compressed_size_pair is None or scale_x is None or scale_y is None:
        return None
    raw_w, raw_h = raw_size
    clipped = clip_bbox_to_size(bbox, raw_w, raw_h)
    if clipped is None:
        return None
    return clip_bbox_to_size(
        [
            clipped[0] * scale_x,
            clipped[1] * scale_y,
            clipped[2] * scale_x,
            clipped[3] * scale_y,
        ],
        compressed_size_pair[0],
        compressed_size_pair[1],
    )


def map_compressed_bbox_to_raw_image(
    bbox: Any,
    context_or_raw_image_size: Mapping[str, Any] | tuple[int, int] | list[int] | None,
    compressed_size: int | None = None,
    resize_mode: str = DEFAULT_IMAGE_RESIZE_MODE,
) -> list[float] | None:
    context = _context_from_mapping_or_size(context_or_raw_image_size, compressed_size, resize_mode)
    raw_size = _size_from_sequence(context.get("raw_image_size"))
    compressed_size_pair = _size_from_sequence(context.get("compressed_image_size"))
    scale_x = _positive_float(context.get("scale_x"))
    scale_y = _positive_float(context.get("scale_y"))
    if raw_size is None or compressed_size_pair is None or scale_x is None or scale_y is None:
        return None
    raw_w, raw_h = raw_size
    clipped = clip_bbox_to_size(bbox, compressed_size_pair[0], compressed_size_pair[1])
    if clipped is None:
        return None
    return clip_bbox_to_size(
        [
            clipped[0] / scale_x,
            clipped[1] / scale_y,
            clipped[2] / scale_x,
            clipped[3] / scale_y,
        ],
        raw_w,
        raw_h,
    )


def size_to_list(size: tuple[int, int] | list[int] | None) -> list[int] | None:
    normalized = _size_from_sequence(size)
    return [normalized[0], normalized[1]] if normalized is not None else None


def _valid_size(value: Any) -> int:
    try:
        size = int(value)
    except (TypeError, ValueError):
        return DEFAULT_COMPRESSED_IMAGE_SIZE
    return size if size > 0 else DEFAULT_COMPRESSED_IMAGE_SIZE


def _normalize_resize_mode(value: Any) -> str:
    mode = str(value or DEFAULT_IMAGE_RESIZE_MODE).strip().lower()
    return mode if mode in SUPPORTED_IMAGE_RESIZE_MODES else DEFAULT_IMAGE_RESIZE_MODE


def _context_from_mapping_or_size(
    context_or_raw_image_size: Mapping[str, Any] | tuple[int, int] | list[int] | None,
    compressed_size: int | None,
    resize_mode: str,
) -> dict[str, Any]:
    if isinstance(context_or_raw_image_size, Mapping) and (
        "raw_image_size" in context_or_raw_image_size or "compressed_image_size" in context_or_raw_image_size
    ):
        context = dict(context_or_raw_image_size)
        raw_size = _size_from_sequence(context.get("raw_image_size"))
        compressed_size_pair = _size_from_sequence(context.get("compressed_image_size"))
        scale_x = _positive_float(context.get("scale_x"))
        scale_y = _positive_float(context.get("scale_y"))
        if raw_size is not None and compressed_size_pair is not None and (scale_x is None or scale_y is None):
            context["scale_x"] = float(compressed_size_pair[0]) / float(raw_size[0])
            context["scale_y"] = float(compressed_size_pair[1]) / float(raw_size[1])
        return context
    size = _valid_size(compressed_size if compressed_size is not None else DEFAULT_COMPRESSED_IMAGE_SIZE)
    return build_image_coordinate_context(
        {"raw_image_size": context_or_raw_image_size},
        size,
        resize_mode=resize_mode,
    )


def _positive_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0.0 else None


def _coerce_size(width: Any, height: Any) -> tuple[int, int] | None:
    try:
        w = int(width)
        h = int(height)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return w, h


def _size_from_sequence(value: Any) -> tuple[int, int] | None:
    if isinstance(value, Mapping):
        return _coerce_size(value.get("width") or value.get("w"), value.get("height") or value.get("h"))
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return _coerce_size(value[0], value[1])
    return None


def _image_bytes_size(image_bytes: bytes) -> tuple[int, int] | None:
    try:
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(image_bytes)) as image:
            return _coerce_size(image.width, image.height)
    except Exception:
        return None


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))
