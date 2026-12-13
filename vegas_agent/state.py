"""LangGraph global state definition."""

from __future__ import annotations

from typing import Any, TypedDict

try:
    from typing import NotRequired
except ImportError:  # pragma: no cover - Python < 3.11 compatibility
    from typing_extensions import NotRequired

from vegas_agent.schemas import (
    CandidateEventType,
    DetectionResult,
    Event,
    EvidenceItem,
    FieldSupport,
    FusionContext,
    GroundingResult,
    TextPrimitive,
)


class AgentState(TypedDict):
    """State for the multimodal event extraction agent.

    The user-facing input contract is raw text plus raw image.
    In the graph state, state["text"] stores the raw text input and
    state["raw_image"] stores the primary image input object.
    The image stage consumes raw_image and produces image_arguments directly.
    Keep data fields and control fields separate across nodes.
    """

    # Data fields: business input, intermediate context, and final output.
    # Raw user text input.
    text: str
    words: list[str]
    # Primary raw user image input used by visual planning and SAM3 grounding.
    raw_image: Any
    # Stage A uses the closed event ontology.
    event_type_mode: str
    evidence: list[EvidenceItem]
    fusion_context: FusionContext
    event: Event
    grounding_results: list[GroundingResult]
    stage_outputs: dict[str, Any]

    # Future-facing evidence and control fields. Keep them optional so older
    # callers and current graph nodes do not need to populate them yet.
    text_primitives: NotRequired[TextPrimitive]
    candidate_event_types: NotRequired[list[CandidateEventType]]
    selected_event_type: NotRequired[str]
    trigger: NotRequired[Any]
    text_arguments: NotRequired[list[dict[str, Any]]]
    partial_event_text: NotRequired[dict[str, Any]]
    image_arguments: NotRequired[list[dict[str, Any]]]
    detection_results: NotRequired[list[DetectionResult]]
    image_argument_extraction_mode: NotRequired[str]
    field_supports: NotRequired[list[FieldSupport]]
    stage_decisions: NotRequired[dict[str, Any]]
    entity_mentions: NotRequired[list[dict[str, Any]]]
    argument_candidates: NotRequired[list[dict[str, Any]]]
