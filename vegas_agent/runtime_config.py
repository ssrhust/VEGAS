"""Runtime configuration for the online VEGAS extraction pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import os

from vegas_agent.vlm_messages import normalize_vlm_image_format, normalize_vlm_provider


def _str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _flag(name: str, default: bool = False) -> bool:
    return _str(name, "true" if default else "false").lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(_str(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_str(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    log_level: str
    vlm_provider: str
    vlm_image_format: str
    extraction_model_name: str
    extraction_api_base: str
    extraction_api_key: str
    extraction_timeout_seconds: float
    extraction_streaming: bool
    extraction_stage_a_use_raw_image: bool
    compressed_image_size: int
    image_resize_mode: str
    output_bbox_coordinate_system: str
    sam3_endpoint: str
    sam3_threshold: float
    sam3_timeout: float
    collective_anchor_union: bool
    detection_union_threshold: int
    box_area_min_frac: float


def load_settings() -> Settings:
    provider = normalize_vlm_provider(_str("MM_EVENT_VLM_PROVIDER", "qwen") or "qwen")
    image_format = normalize_vlm_image_format(provider, _str("MM_EVENT_VLM_IMAGE_FORMAT"))
    default_model = _str("OPENAI_MODEL", "qwen2.5vl-7B" if provider == "local" else "gpt-4o-mini")
    bbox_system = _str("MM_EVENT_OUTPUT_BBOX_COORDINATE_SYSTEM", "raw_image")
    if bbox_system not in {"raw_image", "compressed_image", "both"}:
        bbox_system = "raw_image"
    resize_mode = _str("MM_EVENT_IMAGE_RESIZE_MODE", "long_side")
    if resize_mode not in {"long_side", "square", "none"}:
        resize_mode = "long_side"
    return Settings(
        log_level=_str("MM_AGENT_LOG_LEVEL", "INFO"),
        vlm_provider=provider,
        vlm_image_format=image_format,
        extraction_model_name=_str("MM_EVENT_EXTRACTION_MODEL_NAME", default_model) or default_model,
        extraction_api_base=_str("MM_EVENT_EXTRACTION_API_BASE", _str("OPENAI_BASE_URL")),
        extraction_api_key=_str("MM_EVENT_EXTRACTION_API_KEY", _str("OPENAI_API_KEY")),
        extraction_timeout_seconds=_float("MM_EVENT_EXTRACTION_TIMEOUT_SECONDS", _float("OPENAI_TIMEOUT_SECONDS", 240.0)),
        extraction_streaming=_flag("MM_EVENT_EXTRACTION_STREAMING"),
        extraction_stage_a_use_raw_image=_flag("MM_EVENT_EXTRACTION_STAGE_A_USE_RAW_IMAGE"),
        compressed_image_size=max(1, _int("MM_EVENT_COMPRESSED_IMAGE_SIZE", 1000)),
        image_resize_mode=resize_mode,
        output_bbox_coordinate_system=bbox_system,
        sam3_endpoint=_str("MM_EVENT_SAM3_ENDPOINT", ""),
        sam3_threshold=max(0.0, min(1.0, _float("MM_EVENT_SAM3_THRESHOLD", 0.3))),
        sam3_timeout=max(1.0, _float("MM_EVENT_SAM3_TIMEOUT", 180.0)),
        collective_anchor_union=True,
        detection_union_threshold=_int("MM_EVENT_DETECTION_UNION_THRESHOLD", 15),
        box_area_min_frac=max(0.0, _float("MM_EVENT_BOX_AREA_MIN_FRAC", 0.0035)),
    )


settings = load_settings()
