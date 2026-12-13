"""Typed data contracts and validation helpers."""

from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from vegas_agent.ontology import (
    get_allowed_image_roles,
    get_allowed_text_roles,
    is_supported_event_type,
)


class ValidationError(ValueError):
    """Raised when a payload does not match the expected schema."""


class TextSpan(TypedDict):
    start: int
    end: int


class Trigger(TypedDict):
    text: str
    modality: str
    span: TextSpan | None


class _TextArgumentRequired(TypedDict):
    role: str
    text: str
    span: TextSpan | None


class TextArgument(_TextArgumentRequired, total=False):
    support_ids: list[str]


class _ImageArgumentRequired(TypedDict):
    role: str
    label: str
    bbox: list[float] | None
    grounding_status: str


class ImageArgument(_ImageArgumentRequired, total=False):
    region_id: str
    confidence: float
    support_ids: list[str]
    detection_target: str
    detector_label: str
    detector_score: float
    detection_status: str
    annotation_id: int
    annotated_image_path: str
    bbox_coordinate_system: str
    compressed_image_size: list[int]
    image_resize_mode: str
    raw_image_size: list[int]
    bbox_mapped_to_raw: bool
    bbox_mapped_to_compressed: bool
    bbox_original: list[float]
    bbox_original_coordinate_system: str
    compressed_bbox: list[float]
    # Visual grounding plan fields (added 2026-05-31)
    visual_referent: str
    visible_evidence: list[str]
    grounding_type: str
    proxy_for: str | None
    target_count_mode: str
    prompt_plan: dict
    used_visual_grounding_plan: bool
    visual_plan_source: str
    scene_entity_id: str | None


class GroundingResult(TypedDict):
    role: str
    label: str
    grounding_query: str
    bbox: list[float] | None
    score: float | None
    grounding_status: str


class _DetectionResultRequired(TypedDict):
    role: str
    label: str
    detector_label: str
    bbox: list[float] | None
    score: float | None
    detection_status: str
    source_image_argument_index: int


class DetectionResult(_DetectionResultRequired, total=False):
    backend: str
    error: str
    annotation_id: int
    annotated_image_path: str
    bbox_coordinate_system: str
    compressed_image_size: list[int]
    image_resize_mode: str
    raw_image_size: list[int]
    bbox_mapped_to_raw: bool
    bbox_mapped_to_compressed: bool
    bbox_original: list[float] | None
    bbox_original_coordinate_system: str


class _EventRequired(TypedDict):
    event_type: str
    trigger: Trigger | None
    text_arguments: list[TextArgument]
    image_arguments: list[ImageArgument]


class Event(_EventRequired, total=False):
    field_supports: list[FieldSupport]


class EvidenceItem(TypedDict):
    title: str
    snippet: str
    url: str
    source_type: str
    published_at: str | None
    score: float


class TextPrimitiveToken(TypedDict):
    id: int
    text: str
    char_start: int
    char_end: int
    lemma: str | None
    pos: str | None
    tag: str | None
    dep: str | None
    head: int | None


class DependencyEdge(TypedDict):
    source: int
    target: int
    relation: str
    source_text: str
    target_text: str


class HeadModifier(TypedDict):
    token_id: int
    text: str
    relation: str
    modifier_type: str | None


class HeadModifierGroup(TypedDict):
    group_id: str
    head_token_id: int
    head_text: str
    phrase_text: str
    token_span: TextSpan
    char_span: TextSpan
    modifiers: list[HeadModifier]


class PrimitiveMention(TypedDict):
    mention_id: str
    text: str
    head_text: str
    head_token_id: int | None
    token_span: TextSpan
    char_span: TextSpan
    modifiers: list[dict[str, Any]]
    mention_type: str
    confidence: float


class TextPrimitive(TypedDict):
    tokens: list[TextPrimitiveToken]
    dependency_edges: list[DependencyEdge]
    head_modifier_groups: list[HeadModifierGroup]
    mentions: list[PrimitiveMention]


class CandidateEventType(TypedDict):
    label: str
    source: str
    score: float
    status: str
    support_ids: list[str]


class FieldSupport(TypedDict):
    field_path: str
    support_ids: list[str]
    contradiction_ids: list[str]
    confidence: float


class VerificationDiagnostic(TypedDict):
    field_path: str
    issue_type: str
    suggested_action: str


class FusionContext(TypedDict):
    raw_text: str
    evidence: list[EvidenceItem]


def empty_event() -> Event:
    return {
        "event_type": "",
        "trigger": None,
        "text_arguments": [],
        "image_arguments": [],
    }


def empty_fusion_context() -> FusionContext:
    """Create the current fusion context.

    Raw text and the original image remain separate primary inputs in the
    graph state; this context stores only derived text and evidence fields.
    """
    return {
        "raw_text": "",
        "evidence": [],
    }


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\w\s]", re.UNICODE)
_DETERMINER_TOKENS = {
    "a",
    "an",
    "the",
    "this",
    "that",
    "these",
    "those",
}
_PERSON_LIKE_ROLES = {
    "agent",
    "person",
    "participant",
    "attacker",
    "victim",
    "recipient",
    "giver",
    "entity",
    "police",
}
_PERSON_NAME_PREFIX_TOKENS = {
    "the",
    "a",
    "an",
    "president",
    "prime",
    "minister",
    "former",
    "ex",
    "outgoing",
    "french",
    "us",
    "u",
    "mr",
    "mrs",
    "ms",
    "dr",
}
_PERSON_NAME_NOMINAL_PREFIX_TOKENS = {
    "president",
    "prime",
    "minister",
    "former",
    "ex",
    "outgoing",
    "french",
    "us",
    "u",
    "mr",
    "mrs",
    "ms",
    "dr",
}
_PERSON_NAME_CONNECTOR_TOKENS = {"de", "del", "van", "von", "bin", "al", "da", "di", "la", "le", "du"}
_QUANTITY_TOKENS = {
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "several",
    "many",
    "few",
    "multiple",
    "single",
    "dozens",
    "dozen",
    "hundreds",
    "thousands",
}


def tokenize_text(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(str(text or ""))


def resolve_text_token_sequence(raw_text: str, token_sequence: Any = None) -> list[str]:
    if isinstance(token_sequence, list):
        normalized = [
            str(item.get("text")) if isinstance(item, dict) and item.get("text") is not None else str(item)
            for item in token_sequence
            if (
                (isinstance(item, dict) and item.get("text") is not None and str(item.get("text")))
                or (not isinstance(item, dict) and str(item))
            )
        ]
        if normalized:
            return normalized
    return tokenize_text(raw_text)


def extract_json_object(text: str) -> dict[str, Any] | None:
    payload = text.strip()
    payload = re.sub(r"^```(?:json)?\s*|\s*```$", "", payload, flags=re.IGNORECASE | re.DOTALL).strip()

    def _try_parse(s: str) -> dict[str, Any] | None:
        try:
            data = json.loads(s)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    result = _try_parse(payload)
    if result is not None:
        return result

    # Fallback: extract the outermost {...} block
    start, end = payload.find("{"), payload.rfind("}")
    if start >= 0 and end > start:
        result = _try_parse(payload[start : end + 1])
        if result is not None:
            return result

    # Last resort: strip "evidence" fields that LLMs often render with unescaped
    # inner quotes, then retry parsing.
    cleaned = re.sub(r',\s*"evidence"\s*:\s*"(?:[^"\\]|\\.)*"', "", payload)
    result = _try_parse(cleaned)
    if result is not None:
        return result
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        return _try_parse(cleaned[start : end + 1])

    return None


def validate_event(data: Any) -> Event:
    if not isinstance(data, dict):
        raise ValidationError("event must be a JSON object")

    event_type = data.get("event_type")
    trigger = data.get("trigger")
    text_arguments = data.get("text_arguments")
    image_arguments = data.get("image_arguments")

    if not isinstance(event_type, str):
        raise ValidationError("event.event_type must be a string")
    if not is_supported_event_type(event_type.strip()):
        raise ValidationError("event.event_type must be in the supported ontology")
    if trigger is not None and not isinstance(trigger, dict):
        raise ValidationError("event.trigger must be an object or null")
    if not isinstance(text_arguments, list):
        raise ValidationError("event.text_arguments must be a list")
    if not isinstance(image_arguments, list):
        raise ValidationError("event.image_arguments must be a list")

    normalized_event_type = event_type.strip()
    normalized_trigger = _validate_trigger(trigger)
    normalized_text_arguments = [
        _validate_text_argument(item, normalized_event_type) for item in text_arguments
    ]
    normalized_image_arguments = [
        _validate_image_argument(item, normalized_event_type) for item in image_arguments
    ]

    return {
        "event_type": normalized_event_type,
        "trigger": normalized_trigger,
        "text_arguments": normalized_text_arguments,
        "image_arguments": normalized_image_arguments,
        **(
            {"field_supports": _validate_field_supports(data.get("field_supports"))}
            if "field_supports" in data
            else {}
        ),
    }


def parse_event_json(text: str) -> Event:
    data = extract_json_object(text)
    if data is None:
        raise ValidationError("event output is not valid JSON")
    return validate_event(data)


def _is_matching_span(span: TextSpan | None, source_tokens: list[str], value: str) -> bool:
    normalized_span = normalize_text_span(span)
    if normalized_span is None:
        return False
    start = normalized_span["start"]
    end = normalized_span["end"]
    if start < 0 or end < start or end > len(source_tokens):
        return False
    return source_tokens[start:end] == tokenize_text(value)


def _unique_exact_span(source_tokens: list[str], value: str) -> TextSpan | None:
    occurrences = find_all_text_occurrences(source_tokens, value)
    if len(occurrences) == 1:
        return occurrences[0]
    return None


def _is_punctuation_token(token: str) -> bool:
    return bool(token) and bool(re.fullmatch(r"[^\w\s]+", token))


def _is_quantity_token(token: str) -> bool:
    normalized = str(token or "").strip().lower()
    if not normalized:
        return False
    if normalized in _QUANTITY_TOKENS:
        return True
    return normalized.isdigit()


def _normalize_boundary_token(token: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(token or "").strip().lower())


def _is_place_like_role(role: str) -> bool:
    return _normalize_boundary_token(role) in {"place", "origin", "destination"}


def _strip_prefix_tokens(tokens: list[str]) -> tuple[int, int]:
    """Only strip leading punctuation, determiners, and quantity words.

    Does NOT apply head-word heuristics — the LLM handles semantic head selection.
    Used as a minimal fallback when LLM normalization is unavailable.
    """
    if not tokens:
        return 0, 0
    start = 0
    end = len(tokens)

    while start < end and _is_punctuation_token(tokens[start]):
        start += 1
    while end > start and _is_punctuation_token(tokens[end - 1]):
        end -= 1
    while start < end and (
        tokens[start].lower() in _DETERMINER_TOKENS
        or _is_quantity_token(tokens[start])
    ):
        start += 1

    if start >= end:
        return 0, len(tokens)
    return start, end


_PLACE_PREPOSITION_TOKENS = {
    "in", "at", "on", "from", "near", "outside", "inside",
    "by", "within", "around", "across", "along", "into", "onto",
    "toward", "towards", "off", "over", "under", "through",
    "beside", "between", "behind", "beyond",
}


def normalize_text_argument_fallback(
    text: str,
    span: TextSpan | None,
    source_tokens: list[str],
    *,
    role: str = "",
) -> tuple[str, TextSpan | None]:
    """Strip determiners, quantities, and prepositions (for Place roles)."""
    normalized_span = normalize_text_span(span)
    if normalized_span is None:
        return str(text or "").strip(), None
    start = normalized_span["start"]
    end = normalized_span["end"]
    if start < 0 or end > len(source_tokens) or end <= start:
        return str(text or "").strip(), normalized_span
    mention_tokens = source_tokens[start:end]

    offset = 0

    # Place roles: strip leading prepositions
    if _is_place_like_role(role):
        offset = _strip_place_prepositions(mention_tokens, 0, len(mention_tokens))
        mention_tokens = mention_tokens[offset:]

    slice_start, slice_end = _strip_prefix_tokens(mention_tokens)
    slice_start += offset
    slice_end += offset

    mention_tokens = source_tokens[start:end]
    shrunk_tokens = mention_tokens[slice_start:slice_end]
    if not shrunk_tokens:
        shrunk_tokens = mention_tokens
        slice_start = 0
        slice_end = len(mention_tokens)
    return (
        " ".join(shrunk_tokens),
        {"start": start + slice_start, "end": start + slice_end},
    )


def _strip_place_prepositions(tokens: list[str], start: int, end: int) -> int:
    """Strip leading prepositions. Returns new start index."""
    while start < end and tokens[start].lower() in _PLACE_PREPOSITION_TOKENS:
        start += 1
    return start


def align_text_grounded_event(
    event: Event,
    raw_text: str,
    token_sequence: Any = None,
) -> tuple[Event, list[str], list[VerificationDiagnostic]]:
    issues: list[str] = []
    diagnostics: list[VerificationDiagnostic] = []
    source_tokens = resolve_text_token_sequence(raw_text, token_sequence)

    trigger = event["trigger"]
    aligned_trigger: Trigger | None = None
    if trigger is not None:
        trigger_text = str(trigger.get("text") or "")
        trigger_span = normalize_text_span(trigger.get("span"))
        if _is_matching_span(trigger_span, source_tokens, trigger_text):
            aligned_trigger = {
                "text": trigger_text,
                "modality": "text",
                "span": normalize_text_span(trigger_span),
            }
        else:
            realigned = _unique_exact_span(source_tokens, trigger_text)
            if realigned is not None:
                aligned_trigger = {
                    "text": trigger_text,
                    "modality": "text",
                    "span": realigned,
                }
            else:
                issue_type = "span_mismatch" if trigger_span is not None else "missing_span_alignment"
                issues.append("trigger dropped during strict text alignment")
                diagnostics.append(
                    {
                        "field_path": "trigger.span",
                        "issue_type": issue_type,
                        "suggested_action": "realign_or_drop",
                    }
                )

    aligned_text_arguments: list[TextArgument] = []
    for index, item in enumerate(event["text_arguments"]):
        text = str(item.get("text") or "")
        span = normalize_text_span(item.get("span"))
        if _is_matching_span(span, source_tokens, text):
            normalized_text, normalized_span = normalize_text_argument_fallback(
                text, span, source_tokens, role=item["role"]
            )
            aligned_text_arguments.append(
                {
                    "role": item["role"],
                    "text": normalized_text,
                    "span": normalized_span,
                    **({"support_ids": list(item.get("support_ids", []))} if isinstance(item.get("support_ids"), list) else {}),
                }
            )
            continue
        realigned = _unique_exact_span(source_tokens, text)
        if realigned is not None:
            aligned_text_arguments.append(
                {
                    "role": item["role"],
                    "text": text,
                    "span": realigned,
                    **({"support_ids": list(item.get("support_ids", []))} if isinstance(item.get("support_ids"), list) else {}),
                }
            )
            continue
        issue_type = "span_mismatch" if span is not None else "missing_span_alignment"
        issues.append(f"text argument dropped during strict text alignment at index {index}")
        diagnostics.append(
            {
                "field_path": f"text_arguments[{index}].span",
                "issue_type": issue_type,
                "suggested_action": "realign_or_drop",
            }
        )

    return (
        {
            "event_type": event["event_type"],
            "trigger": aligned_trigger,
            "text_arguments": aligned_text_arguments,
            "image_arguments": event["image_arguments"],
            **({"field_supports": list(event.get("field_supports", []))} if isinstance(event.get("field_supports"), list) else {}),
        },
        issues,
        diagnostics,
    )


def _validate_trigger(data: Any) -> Trigger | None:
    if data is None:
        return None
    text = data.get("text")
    modality = data.get("modality")
    span = data.get("span")
    if not isinstance(text, str):
        raise ValidationError("event.trigger.text must be a string")
    if modality != "text":
        raise ValidationError('event.trigger.modality must be "text"')
    return {
        "text": text,
        "modality": "text",
        "span": _validate_span(span),
    }


def _validate_text_argument(data: Any, event_type: str) -> TextArgument:
    if not isinstance(data, dict):
        raise ValidationError("event.text_arguments items must be objects")
    role = data.get("role")
    text = data.get("text")
    span = data.get("span")
    if not isinstance(role, str) or not role.strip():
        raise ValidationError("text argument role must be a non-empty string")
    if not isinstance(text, str) or not text.strip():
        raise ValidationError("text argument text must be a non-empty string")
    normalized_role = role.strip()
    if normalized_role not in get_allowed_text_roles(event_type):
        raise ValidationError(f'text argument role "{normalized_role}" is not allowed for event.event_type')
    normalized: TextArgument = {
        "role": normalized_role,
        "text": text,
        "span": _validate_span(span),
    }
    support_ids = data.get("support_ids")
    if isinstance(support_ids, list):
        normalized["support_ids"] = [str(item) for item in support_ids if str(item)]
    return normalized


def _validate_image_argument(data: Any, event_type: str) -> ImageArgument:
    if not isinstance(data, dict):
        raise ValidationError("event.image_arguments items must be objects")
    role = data.get("role")
    label = data.get("label")
    bbox = data.get("bbox")
    grounding_status = data.get("grounding_status")
    region_id = data.get("region_id")
    confidence = data.get("confidence")
    support_ids = data.get("support_ids")
    if not isinstance(role, str) or not role.strip():
        raise ValidationError("image argument role must be a non-empty string")
    if not isinstance(label, str) or not label.strip():
        raise ValidationError("image argument label must be a non-empty string")
    if not isinstance(grounding_status, str) or not grounding_status.strip():
        raise ValidationError("image argument grounding_status must be a non-empty string")
    normalized_role = role.strip()
    if normalized_role not in get_allowed_image_roles(event_type):
        raise ValidationError(f'image argument role "{normalized_role}" is not allowed for event.event_type')

    norm_bbox: list[float] | None
    if bbox is None:
        if grounding_status != "unresolved":
            raise ValidationError("image argument without bbox must be marked unresolved")
        norm_bbox = None
    else:
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValidationError("image argument bbox must be a list of four numbers or null")
        norm_bbox = []
        for value in bbox:
            try:
                norm_bbox.append(float(value))
            except (TypeError, ValueError) as exc:
                raise ValidationError("image argument bbox values must be numeric") from exc
    normalized: ImageArgument = {
        "role": normalized_role,
        "label": label.strip(),
        "bbox": norm_bbox,
        "grounding_status": grounding_status.strip(),
    }
    if isinstance(region_id, str) and region_id.strip():
        normalized["region_id"] = region_id.strip()
    if confidence is not None:
        try:
            normalized["confidence"] = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError) as exc:
            raise ValidationError("image argument confidence must be numeric") from exc
    if isinstance(support_ids, list):
        normalized["support_ids"] = [str(item) for item in support_ids if str(item)]
    bbox_coordinate_system = data.get("bbox_coordinate_system")
    if isinstance(bbox_coordinate_system, str) and bbox_coordinate_system.strip():
        normalized["bbox_coordinate_system"] = bbox_coordinate_system.strip()
    compressed_image_size = _validate_size_list(data.get("compressed_image_size"))
    if compressed_image_size is not None:
        normalized["compressed_image_size"] = compressed_image_size
    image_resize_mode = data.get("image_resize_mode")
    if isinstance(image_resize_mode, str) and image_resize_mode.strip():
        normalized["image_resize_mode"] = image_resize_mode.strip()
    raw_image_size = _validate_size_list(data.get("raw_image_size"))
    if raw_image_size is not None:
        normalized["raw_image_size"] = raw_image_size
    for key in ("bbox_mapped_to_raw", "bbox_mapped_to_compressed"):
        if isinstance(data.get(key), bool):
            normalized[key] = bool(data[key])  # type: ignore[literal-required]
    bbox_original = _validate_optional_bbox(data.get("bbox_original"))
    if bbox_original is not None:
        normalized["bbox_original"] = bbox_original
    bbox_original_coordinate_system = data.get("bbox_original_coordinate_system")
    if isinstance(bbox_original_coordinate_system, str) and bbox_original_coordinate_system.strip():
        normalized["bbox_original_coordinate_system"] = bbox_original_coordinate_system.strip()
    compressed_bbox = _validate_optional_bbox(data.get("compressed_bbox"))
    if compressed_bbox is not None:
        normalized["compressed_bbox"] = compressed_bbox
    for key in ("detection_target", "detector_label", "detection_status", "annotated_image_path"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            normalized[key] = value.strip()  # type: ignore[literal-required]
    detector_score = data.get("detector_score")
    if detector_score is not None:
        try:
            normalized["detector_score"] = max(0.0, min(1.0, float(detector_score)))
        except (TypeError, ValueError) as exc:
            raise ValidationError("image argument detector_score must be numeric") from exc
    annotation_id = data.get("annotation_id")
    if annotation_id is not None:
        try:
            normalized["annotation_id"] = int(annotation_id)
        except (TypeError, ValueError) as exc:
            raise ValidationError("image argument annotation_id must be an integer") from exc
    return normalized


def _validate_size_list(value: Any) -> list[int] | None:
    if not isinstance(value, list) or len(value) != 2:
        return None
    try:
        width = int(value[0])
        height = int(value[1])
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return [width, height]


def _validate_optional_bbox(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    normalized: list[float] = []
    for item in value:
        try:
            normalized.append(float(item))
        except (TypeError, ValueError):
            return None
    return normalized


def _validate_field_supports(data: Any) -> list[FieldSupport]:
    if not isinstance(data, list):
        raise ValidationError("event.field_supports must be a list")
    normalized: list[FieldSupport] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValidationError("event.field_supports items must be objects")
        field_path = str(item.get("field_path") or "").strip()
        if not field_path:
            raise ValidationError("event.field_supports.field_path must be a non-empty string")
        raw_confidence = item.get("confidence", 0.0)
        try:
            confidence = max(0.0, min(1.0, float(raw_confidence)))
        except (TypeError, ValueError) as exc:
            raise ValidationError("event.field_supports.confidence must be numeric") from exc
        support_ids = item.get("support_ids")
        contradiction_ids = item.get("contradiction_ids")
        normalized.append(
            {
                "field_path": field_path,
                "support_ids": [str(value) for value in support_ids] if isinstance(support_ids, list) else [],
                "contradiction_ids": [str(value) for value in contradiction_ids] if isinstance(contradiction_ids, list) else [],
                "confidence": confidence,
            }
        )
    return normalized


def _validate_span(span: Any) -> TextSpan | None:
    normalized_span = normalize_text_span(span)
    if normalized_span is None:
        if span is None:
            return None
        raise ValidationError('span must be null, {"start": int, "end": int}, or [start, end]')
    if normalized_span["start"] < 0 or normalized_span["end"] < normalized_span["start"]:
        raise ValidationError("span values must be valid non-negative integers")
    return normalized_span


def normalize_text_span(span: Any) -> TextSpan | None:
    if span is None:
        return None
    if isinstance(span, dict):
        start = span.get("start")
        end = span.get("end")
    elif isinstance(span, list) and len(span) == 2:
        start, end = span
    else:
        return None
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    return {"start": start, "end": end}


def find_all_text_occurrences(source_text: Any, value: str) -> list[TextSpan]:
    source_tokens = (
        [str(item) for item in source_text]
        if isinstance(source_text, list)
        else resolve_text_token_sequence(str(source_text or ""))
    )
    target_tokens = tokenize_text(value)
    if not source_tokens or not target_tokens:
        return []

    matches: list[TextSpan] = []
    target_len = len(target_tokens)
    max_start = len(source_tokens) - target_len
    for start in range(max_start + 1):
        if source_tokens[start : start + target_len] == target_tokens:
            matches.append({"start": start, "end": start + target_len})
    return matches


def choose_best_span(
    occurrences: list[TextSpan],
    anchor_spans: list[TextSpan] | None = None,
) -> TextSpan | None:
    if not occurrences:
        return None
    if len(occurrences) == 1:
        return occurrences[0]

    anchors = [
        span
        for span in (anchor_spans or [])
        if isinstance(span, dict)
        and isinstance(span.get("start"), int)
        and isinstance(span.get("end"), int)
    ]
    if not anchors:
        return None

    scored: list[tuple[float, TextSpan]] = []
    for occurrence in occurrences:
        occ_mid = (occurrence["start"] + occurrence["end"]) / 2.0
        min_distance = min(
            abs(occ_mid - ((anchor["start"] + anchor["end"]) / 2.0))
            for anchor in anchors
        )
        scored.append((min_distance, occurrence))

    scored.sort(key=lambda item: item[0])
    if len(scored) >= 2 and scored[0][0] == scored[1][0]:
        return None
    return scored[0][1]


def find_text_span(
    source_text: str,
    value: str,
    token_sequence: Any = None,
    anchor_spans: list[TextSpan] | None = None,
) -> TextSpan | None:
    occurrences = find_all_text_occurrences(resolve_text_token_sequence(source_text, token_sequence), value)
    return choose_best_span(occurrences, anchor_spans=anchor_spans)
