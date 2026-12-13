"""Helpers for adapting M2E2-style samples to and from the agent contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from vegas_agent.detection.bbox_mapping import (
    COMPRESSED_IMAGE_COORDINATE_SYSTEM,
    DEFAULT_IMAGE_RESIZE_MODE,
    RAW_IMAGE_COORDINATE_SYSTEM,
    UNKNOWN_COORDINATE_SYSTEM,
    build_image_coordinate_context,
    get_raw_image_size,
    map_compressed_bbox_to_raw_image,
    map_raw_bbox_to_compressed_image,
    size_to_list,
)
from vegas_agent.runtime_config import settings
from vegas_agent.schemas import (
    align_text_grounded_event,
    empty_event,
    empty_fusion_context,
    find_text_span,
    normalize_text_span,
)

M2E2_AGENT_INPUT_TEXT_KEYS = ("text",)
M2E2_AGENT_INPUT_WORD_KEYS = ("words",)
M2E2_AGENT_INPUT_IMAGE_KEYS = ("image",)


def get_m2e2_sample_id(sample: Mapping[str, Any]) -> str:
    for key in ("id", "sample_id", "sentence_id", "sent_id", "doc_id"):
        value = sample.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def extract_m2e2_model_input(sample: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "text": _extract_first_string(sample, M2E2_AGENT_INPUT_TEXT_KEYS),
        "words": _extract_first_string_list(sample, M2E2_AGENT_INPUT_WORD_KEYS),
        "image": _extract_first_string(sample, M2E2_AGENT_INPUT_IMAGE_KEYS),
    }


def m2e2_sample_to_agent_state(
    sample: Mapping[str, Any],
    image_root: str | Path,
) -> dict[str, Any]:
    model_input = extract_m2e2_model_input(sample)
    raw_text = model_input["text"]
    words = model_input["words"]
    image_value = model_input["image"]
    image_path = Path(image_value)
    if image_value and not image_path.is_absolute():
        image_path = Path(image_root) / image_value

    return {
        "text": raw_text,
        "words": words,
        "raw_image": str(image_path) if image_value else None,
        "event_type_mode": "closed_set",
        "evidence": [],
        "fusion_context": {
            **empty_fusion_context(),
            "raw_text": raw_text,
        },
        "event": empty_event(),
        "grounding_results": [],
        "stage_outputs": {},
    }


def extract_m2e2_gold_annotations(sample: Mapping[str, Any]) -> dict[str, Any]:
    """Return gold/annotation fields for offline comparison only."""
    event_mentions = _extract_first_list(sample, ("gold_event_mentions", "event_mentions", "events", "gold_events"))
    text_event_mentions = _extract_first_list(sample, ("text_event_mentions",))
    text_arguments_flat = _extract_first_list(sample, ("text_arguments_flat",))
    image_event = sample.get("image_event")
    image_arguments_flat = _extract_first_list(sample, ("image_arguments_flat",))
    ground_truth = sample.get("ground_truth")
    labels = sample.get("labels")
    annotations = sample.get("annotations")
    first_event = event_mentions[0] if event_mentions and isinstance(event_mentions[0], Mapping) else None
    trigger = first_event.get("trigger") if isinstance(first_event, Mapping) else None
    arguments = first_event.get("arguments") if isinstance(first_event, Mapping) and isinstance(first_event.get("arguments"), list) else []
    if not arguments and isinstance(first_event, Mapping) and isinstance(first_event.get("args"), list):
        arguments = first_event.get("args")

    return {
        "sample_id": get_m2e2_sample_id(sample),
        "event_type": (
            first_event.get("event_type") or first_event.get("type")
            if isinstance(first_event, Mapping)
            else sample.get("event_type")
        ),
        "trigger": trigger,
        "arguments": arguments,
        "text_event_mentions": text_event_mentions,
        "text_arguments_flat": text_arguments_flat,
        "image_event": image_event,
        "image_arguments_flat": image_arguments_flat,
        "ground_truth": ground_truth,
        "labels": labels,
        "annotations": annotations,
    }


def extract_m2e2_gold_record(sample: Mapping[str, Any]) -> dict[str, Any]:
    """Return evaluation-only gold fields for offline comparison."""
    return extract_m2e2_gold_annotations(sample)


def agent_output_to_m2e2_prediction(
    sample: Mapping[str, Any],
    agent_output: Mapping[str, Any],
    *,
    raw_image: Any = None,
    output_bbox_coordinate_system: str | None = None,
) -> dict[str, Any]:
    model_input = extract_m2e2_model_input(sample)
    raw_text = model_input["text"]
    words = model_input["words"]
    raw_event = agent_output.get("event")
    if isinstance(raw_event, dict) and raw_event.get("event_type"):
        aligned_event, _, _ = align_text_grounded_event(raw_event, raw_text, token_sequence=words)
    else:
        aligned_event = empty_event()

    output_coordinate_system = _normalize_output_bbox_coordinate_system(output_bbox_coordinate_system)
    image_coordinate_context = _resolve_image_coordinate_context(sample, agent_output, raw_image)
    prediction = {
        "event_type": aligned_event["event_type"],
        "trigger": _normalize_trigger(aligned_event.get("trigger"), raw_text, words),
        "text_arguments": _normalize_text_arguments(aligned_event.get("text_arguments"), raw_text, words),
        "image_arguments": _normalize_image_arguments(
            aligned_event.get("image_arguments"),
            agent_output.get("grounding_results"),
            output_bbox_coordinate_system=output_coordinate_system,
            image_coordinate_context=image_coordinate_context,
        ),
    }
    return {
        "id": get_m2e2_sample_id(sample),
        "prediction": prediction,
    }


def _extract_first_string(sample: Mapping[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = sample.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _extract_first_string_list(sample: Mapping[str, Any], keys: tuple[str, ...]) -> list[str]:
    for key in keys:
        value = sample.get(key)
        if isinstance(value, list):
            normalized = [str(item) for item in value if str(item)]
            if normalized:
                return normalized
    return []


def _extract_first_list(sample: Mapping[str, Any], keys: tuple[str, ...]) -> list[Any]:
    for key in keys:
        value = sample.get(key)
        if isinstance(value, list):
            return list(value)
    return []


def _normalize_trigger(trigger: Any, raw_text: str, words: list[str]) -> dict[str, Any] | None:
    if not isinstance(trigger, Mapping):
        return None
    text = str(trigger.get("text") or "").strip()
    if not text:
        return None
    span = normalize_text_span(trigger.get("span"))
    if span is None:
        span = find_text_span(raw_text, text, token_sequence=words)
    if span is None:
        return {"text": text, "start": None, "end": None}
    return {"text": text, "start": span["start"], "end": span["end"]}


def _normalize_text_arguments(arguments: Any, raw_text: str, words: list[str]) -> list[dict[str, Any]]:
    if not isinstance(arguments, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in arguments:
        if not isinstance(item, Mapping):
            continue
        text = str(item.get("text") or "").strip()
        role = str(item.get("role") or "").strip()
        if not text or not role:
            continue
        span = normalize_text_span(item.get("span"))
        if span is None:
            span = find_text_span(raw_text, text, token_sequence=words)
        normalized.append(
            {
                "role": role,
                "text": text,
                "start": span["start"] if span is not None else None,
                "end": span["end"] if span is not None else None,
            }
        )
    return normalized


def _normalize_image_arguments(
    arguments: Any,
    grounding_results: Any,
    *,
    output_bbox_coordinate_system: str = RAW_IMAGE_COORDINATE_SYSTEM,
    image_coordinate_context: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not isinstance(arguments, list):
        return []
    grounded_lookup = _build_grounded_bbox_lookup(grounding_results)
    normalized: list[dict[str, Any]] = []
    for item in arguments:
        if not isinstance(item, Mapping):
            continue
        role = str(item.get("role") or "").strip()
        label = str(item.get("label") or "").strip()
        if not role or not label:
            continue
        bbox = _normalize_bbox(item.get("bbox"))
        bbox_source = item
        bbox_from_grounding = False
        if bbox is None:
            bbox = grounded_lookup.get((role, label))
            bbox_from_grounding = bbox is not None
            if bbox_from_grounding:
                bbox_source = {}
        grounding_status = str(item.get("grounding_status") or "").strip() or "unresolved"
        is_grounded = grounding_status in {"grounded", "llm_grounded"} or bbox_from_grounding

        if bbox is None:
            normalized.append({"role": role, "bbox": None, "grounding_status": "unresolved"})
            continue

        if not is_grounded:
            continue

        normalized.append(
            _format_prediction_image_argument(
                role=role,
                bbox=bbox,
                source=bbox_source,
                output_bbox_coordinate_system=output_bbox_coordinate_system,
                image_coordinate_context=image_coordinate_context,
            )
        )
    return normalized


def _format_prediction_image_argument(
    *,
    role: str,
    bbox: list[float],
    source: Mapping[str, Any],
    output_bbox_coordinate_system: str,
    image_coordinate_context: Mapping[str, Any] | None,
) -> dict[str, Any]:
    context = dict(image_coordinate_context or {})
    raw_image_size = _size_from_any(source.get("raw_image_size")) or _size_from_any(context.get("raw_image_size"))
    compressed_image_size = (
        _size_from_any(source.get("compressed_image_size"))
        or _size_from_any(context.get("compressed_image_size"))
        or (int(getattr(settings, "compressed_image_size", 1000)), int(getattr(settings, "compressed_image_size", 1000)))
    )
    image_resize_mode = (
        str(source.get("image_resize_mode") or context.get("resize_mode") or getattr(settings, "image_resize_mode", DEFAULT_IMAGE_RESIZE_MODE) or "")
        .strip()
        or DEFAULT_IMAGE_RESIZE_MODE
    )
    mapping_context = _bbox_mapping_context(
        raw_image_size=raw_image_size,
        compressed_image_size=compressed_image_size,
        image_resize_mode=image_resize_mode,
        base_context=context,
    )
    source_system = str(source.get("bbox_coordinate_system") or "").strip()

    raw_bbox: list[float] | None = None
    compressed_bbox: list[float] | None = None
    warning = ""
    if source_system == COMPRESSED_IMAGE_COORDINATE_SYSTEM:
        compressed_bbox = bbox
        raw_bbox = map_compressed_bbox_to_raw_image(bbox, mapping_context)
        if raw_bbox is None:
            warning = "raw_image_size_unavailable_for_bbox_mapping"
    elif source_system == RAW_IMAGE_COORDINATE_SYSTEM:
        raw_bbox = bbox
        compressed_bbox = map_raw_bbox_to_compressed_image(bbox, mapping_context)
        if compressed_bbox is None:
            warning = "raw_image_size_unavailable_for_bbox_mapping"
    else:
        # Legacy records did not carry bbox coordinate metadata; keep their bbox
        # unchanged to preserve compatibility.
        raw_bbox = bbox
        compressed_bbox = bbox

    if output_bbox_coordinate_system == COMPRESSED_IMAGE_COORDINATE_SYSTEM:
        record = {
            "role": role,
            "bbox": _round_bbox(compressed_bbox if compressed_bbox is not None else bbox),
            "bbox_coordinate_system": COMPRESSED_IMAGE_COORDINATE_SYSTEM
            if compressed_bbox is not None
            else UNKNOWN_COORDINATE_SYSTEM,
        }
        if raw_image_size is not None:
            record["raw_image_size"] = [raw_image_size[0], raw_image_size[1]]
        if warning:
            record["bbox_mapping_warning"] = warning
        return record

    if output_bbox_coordinate_system == "both":
        record = {
            "role": role,
            "bbox": _round_bbox(raw_bbox if raw_bbox is not None else bbox),
            "compressed_bbox": _round_bbox(compressed_bbox if compressed_bbox is not None else bbox),
            "bbox_coordinate_system": RAW_IMAGE_COORDINATE_SYSTEM if raw_bbox is not None else source_system or UNKNOWN_COORDINATE_SYSTEM,
            "bbox_mapped_from_compressed": source_system == COMPRESSED_IMAGE_COORDINATE_SYSTEM and raw_bbox is not None,
        }
        if raw_image_size is not None:
            record["raw_image_size"] = [raw_image_size[0], raw_image_size[1]]
        if warning:
            record["bbox_mapping_warning"] = warning
        return record

    record = {"role": role, "bbox": _round_bbox(raw_bbox if raw_bbox is not None else bbox)}
    if source_system == COMPRESSED_IMAGE_COORDINATE_SYSTEM:
        if raw_bbox is not None:
            record["bbox_coordinate_system"] = RAW_IMAGE_COORDINATE_SYSTEM
            record["bbox_mapped_from_compressed"] = True
        else:
            record["bbox_coordinate_system"] = COMPRESSED_IMAGE_COORDINATE_SYSTEM
            record["bbox_mapping_warning"] = warning or "bbox_not_mapped_to_raw_image"
        if raw_image_size is not None:
            record["raw_image_size"] = [raw_image_size[0], raw_image_size[1]]
    return record


def _normalize_output_bbox_coordinate_system(value: str | None) -> str:
    normalized = str(value or getattr(settings, "output_bbox_coordinate_system", RAW_IMAGE_COORDINATE_SYSTEM) or "").strip()
    if normalized in {RAW_IMAGE_COORDINATE_SYSTEM, COMPRESSED_IMAGE_COORDINATE_SYSTEM, "both"}:
        return normalized
    return RAW_IMAGE_COORDINATE_SYSTEM


def _round_bbox(bbox: Any) -> list[float] | None:
    normalized = _normalize_bbox(bbox)
    if normalized is None:
        return None
    return [round(float(value), 2) for value in normalized]


def _resolve_image_coordinate_context(
    sample: Mapping[str, Any],
    agent_output: Mapping[str, Any],
    raw_image: Any,
) -> dict[str, Any]:
    compressed_size = int(getattr(settings, "compressed_image_size", 1000) or 1000)
    resize_mode = str(getattr(settings, "image_resize_mode", DEFAULT_IMAGE_RESIZE_MODE) or DEFAULT_IMAGE_RESIZE_MODE)
    stage_context = _stage_image_coordinate_context(agent_output)
    raw_size = (
        _size_from_any(stage_context.get("raw_image_size"))
        or get_raw_image_size(raw_image)
        or get_raw_image_size(agent_output.get("raw_image"))
        or get_raw_image_size(sample)
    )
    context = build_image_coordinate_context(
        {"raw_image_size": raw_size} if raw_size else raw_image,
        compressed_size,
        resize_mode,
    )
    if stage_context:
        context.update({key: value for key, value in stage_context.items() if value is not None})
    if raw_size is not None:
        context["raw_image_size"] = [raw_size[0], raw_size[1]]
    return context


def _stage_image_coordinate_context(agent_output: Mapping[str, Any]) -> dict[str, Any]:
    stage_outputs = agent_output.get("stage_outputs")
    if not isinstance(stage_outputs, Mapping):
        return {}
    value = stage_outputs.get("image_argument_extraction")
    if isinstance(value, Mapping) and isinstance(value.get("image_coordinate_context"), Mapping):
        return dict(value["image_coordinate_context"])
    return {}


def _bbox_mapping_context(
    *,
    raw_image_size: tuple[int, int] | None,
    compressed_image_size: tuple[int, int],
    image_resize_mode: str,
    base_context: Mapping[str, Any],
) -> dict[str, Any]:
    context = dict(base_context)
    if raw_image_size is not None:
        context["raw_image_size"] = [raw_image_size[0], raw_image_size[1]]
    context["compressed_image_size"] = [compressed_image_size[0], compressed_image_size[1]]
    context["resize_mode"] = image_resize_mode
    if raw_image_size is None:
        return context

    expected = build_image_coordinate_context(
        {"raw_image_size": raw_image_size},
        max(compressed_image_size),
        image_resize_mode,
    )
    if expected.get("compressed_image_size") == [compressed_image_size[0], compressed_image_size[1]]:
        context.update(expected)
    elif context.get("scale_x") is None or context.get("scale_y") is None:
        context["scale_x"] = float(compressed_image_size[0]) / float(raw_image_size[0])
        context["scale_y"] = float(compressed_image_size[1]) / float(raw_image_size[1])
        context["scale"] = context["scale_x"] if context["scale_x"] == context["scale_y"] else None
    context["compressed_image_size"] = [compressed_image_size[0], compressed_image_size[1]]
    return context


def _size_from_any(value: Any) -> tuple[int, int] | None:
    size = size_to_list(value)
    if size is None:
        return None
    return int(size[0]), int(size[1])


def _build_grounded_bbox_lookup(grounding_results: Any) -> dict[tuple[str, str], list[float]]:
    lookup: dict[tuple[str, str], list[float]] = {}
    if not isinstance(grounding_results, list):
        return lookup
    for item in grounding_results:
        if not isinstance(item, Mapping):
            continue
        role = str(item.get("role") or "").strip()
        label = str(item.get("label") or "").strip()
        bbox = _normalize_bbox(item.get("bbox"))
        if role and label and bbox is not None:
            lookup[(role, label)] = bbox
    return lookup


def _normalize_bbox(bbox: Any) -> list[float] | None:
    if bbox is None:
        return None
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    normalized: list[float] = []
    for value in bbox:
        try:
            normalized.append(float(value))
        except (TypeError, ValueError):
            return None
    return normalized
