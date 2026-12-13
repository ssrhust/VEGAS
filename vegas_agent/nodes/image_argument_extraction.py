"""VEGAS Role-Grounding Program Construction and visual argument extraction.

This stage turns each event role into a target specification and prompt plan,
then delegates visual localization to the per-role interactive SAM3 session.
"""

from __future__ import annotations

import io
import json
import time
from typing import Any, Mapping


from langchain_core.messages import HumanMessage

from ..observability import log_node_event
from ..utils.image_caption import get_image_caption
from ..ontology import (
    format_image_event_schema_for_prompt,
    get_allowed_image_roles,
    is_supported_event_type,
)
from ..schemas import (
    empty_event,
    empty_fusion_context,
    extract_json_object,
)
from ..runtime_config import settings
from ..state import AgentState
from ..trace_utils import merge_stage_outputs
from ..vlm_messages import build_image_content_block
from . import llm as _llm_module

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------



def _get_llm():
    return _llm_module.get_llm()


_phase_a_llm = None


def _get_phase_a_llm():
    """Phase A planning client at temperature=0.2.

    Separate from the shared extraction client (temp 0.2) so text-argument
    extraction is unaffected; only image-argument Phase A planning uses this.
    """
    global _phase_a_llm
    if _phase_a_llm is None:
        from langchain_openai import ChatOpenAI
        kwargs: dict[str, Any] = {
            "model": settings.extraction_model_name,
            "temperature": 0.2,
            "timeout": settings.extraction_timeout_seconds,
        }
        if settings.extraction_api_key:
            kwargs["api_key"] = settings.extraction_api_key
        if settings.extraction_api_base:
            kwargs["base_url"] = settings.extraction_api_base
        if bool(getattr(settings, "extraction_streaming", False)):
            kwargs["streaming"] = True
        _phase_a_llm = ChatOpenAI(**kwargs)
    return _phase_a_llm


def _msg_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def _event_type_from_state(state: AgentState) -> str:
    value = state.get("selected_event_type") or state.get("event_type") or ""
    if not value and isinstance(state.get("event"), Mapping):
        value = state["event"].get("event_type") or ""
    return str(value)


def _text_arguments_from_state(state: AgentState) -> list[dict[str, Any]]:
    partial = state.get("partial_event_text")
    if isinstance(partial, Mapping) and isinstance(partial.get("text_arguments"), list):
        return [arg for arg in partial["text_arguments"] if isinstance(arg, Mapping)]
    if isinstance(state.get("text_arguments"), list):
        return [arg for arg in state["text_arguments"] if isinstance(arg, Mapping)]
    event = state.get("event")
    if isinstance(event, Mapping) and isinstance(event.get("text_arguments"), list):
        return [arg for arg in event["text_arguments"] if isinstance(arg, Mapping)]
    return []


def _trigger_from_state(state: AgentState) -> dict[str, Any] | None:
    partial = state.get("partial_event_text")
    if isinstance(partial, Mapping) and isinstance(partial.get("trigger"), Mapping):
        return dict(partial["trigger"])
    if isinstance(state.get("trigger"), Mapping):
        return dict(state["trigger"])
    event = state.get("event")
    if isinstance(event, Mapping) and isinstance(event.get("trigger"), Mapping):
        return dict(event["trigger"])
    return None


def _field_supports_from_state(state: AgentState) -> list[dict[str, Any]]:
    partial = state.get("partial_event_text")
    if isinstance(partial, Mapping) and isinstance(partial.get("field_supports"), list):
        return [dict(item) for item in partial["field_supports"] if isinstance(item, Mapping)]
    if isinstance(state.get("field_supports"), list):
        return [dict(item) for item in state["field_supports"] if isinstance(item, Mapping)]
    event = state.get("event")
    if isinstance(event, Mapping) and isinstance(event.get("field_supports"), list):
        return [dict(item) for item in event["field_supports"] if isinstance(item, Mapping)]
    return []


def _load_image_content_block(raw_image: Any) -> tuple[dict[str, Any] | None, int, int]:
    """Load an image and return (content_block, width, height).

    With image_resize_mode="none", send the original image without resizing.
    """
    from PIL import Image

    resize_mode = str(getattr(settings, "image_resize_mode", "long_side") or "long_side")

    try:
        if isinstance(raw_image, str):
            img = Image.open(raw_image).convert("RGB")
        elif isinstance(raw_image, Image.Image):
            img = raw_image.convert("RGB")
        elif isinstance(raw_image, (bytes, bytearray)):
            img = Image.open(io.BytesIO(bytes(raw_image))).convert("RGB")
        else:
            block = build_image_content_block(
                raw_image, provider=settings.vlm_provider,
                image_format=settings.vlm_image_format,
                default_mime_type="image/jpeg", pil_format="JPEG",
            )
            return block, 0, 0
    except Exception:
        return None, 0, 0

    orig_w, orig_h = img.size

    if resize_mode != "none":
        size = _compressed_image_size()
        scale = size / max(orig_w, orig_h)
        new_w, new_h = round(orig_w * scale), round(orig_h * scale)
        if scale < 1.0:
            img = img.resize((new_w, new_h), Image.LANCZOS)
    else:
        new_w, new_h = orig_w, orig_h

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    block = build_image_content_block(
        buf.getvalue(), provider=settings.vlm_provider,
        image_format=settings.vlm_image_format,
        default_mime_type="image/jpeg", pil_format="JPEG",
    )
    return block, new_w, new_h


def _compressed_image_size() -> int:
    try:
        return int(getattr(settings, "compressed_image_size", 1000))
    except (TypeError, ValueError):
        return 1000


# ---------------------------------------------------------------------------
# Phase A: LLM outputs arguments with visual labels for detection
# ---------------------------------------------------------------------------

def _union_instance_enabled() -> bool:
    """Use visual separability for group targets."""
    return True


# --- Union/Instance representation block (shared by both Phase A prompts) ---

_UI_BLOCK_COUNT = """========================================
UNION / INSTANCE REPRESENTATION
========================================

Both instance boxes and union boxes are valid for same-role groups.
Choose the representation visually stable for SAM3.
The scorer handles union-vs-instance compatibility."""

_UI_BLOCK_UNION_INSTANCE = """========================================
UNION / INSTANCE BOUNDING BOXES
========================================

When a single role is filled by several people/objects, the annotation defines TWO
equally valid box representations:
  - UNION box      = ONE minimal box covering ALL constituent objects of the
                     role together (the whole group/crowd/pile as one region).
                     -> target_count_mode="collective_region", target_count=1.
  - INSTANCE boxes = ONE minimal box per individual participant of the role.
                     -> target_count_mode="multiple_instances", target_count=N.

Decide by VISUAL SEPARABILITY, not by how many there are:
  - Each participant individually distinguishable and separable (clearly
    bounded, not heavily overlapping) -> INSTANCE boxes.
  - Participants form a dense / overlapping / spread-out group that cannot be
    cleanly separated into individuals (packed crowd, pile of cargo, merged
    line of troops) -> UNION box; semantic_label names the GROUP.
  - Exactly one participant -> "single".

The number of participants is only a weak hint, never the deciding rule:
3 clearly separated people -> INSTANCE; 3 people fused in a tight cluster ->
UNION; 40 separable cars may still be INSTANCE. Both may be semantically
defensible; the output policy follows the configured representation policy."""


# --- target_count_mode guidance block (shared by both Phase A prompts) ---

_TCM_BLOCK_COUNT = """--- target_count_mode ---

  "single"             - ONE detection box: either one individual OR one collective
                         group treated as a single visual unit (a crowd, a convoy,
                         a cargo load). Use when only ONE box is needed.
  "multiple_instances" - N separate detection boxes for N distinguishable instances
                         (target_count=N, each gets its own box).
  "collective_region"  - ONE large box covering a spread-out group/crowd/pile/load
                         as a region (target_count=1). Use when the group spans a
                         large area and needs region-level detection.

Count guide:
  1 target (individual OR collective unit) -> single
  2-20 distinguishable separate targets    -> multiple_instances
  >20 OR spread-out group-as-region        -> collective_region

Collective triggers (use collective_region regardless of exact count):
  - semantic_label contains crowd/group words: "protesters", "demonstrators",
    "soldiers", "troops", "fighters", "militants", "civilians", "refugees",
    "crowd", "group", "mass", "mob", "forces", "cargo", "goods", "supplies"
  - caption or context describes a mass of people/objects acting as a unit
  - the target is a collective of cargo/goods (pile, load, stack)
  For collective_region: semantic_label should describe the group type
    ("crowd of protesters", "group of soldiers", "stack of boxes"),
    NOT the individual ("protester", "soldier", "box")."""

_TCM_BLOCK_UNION_INSTANCE = """--- target_count_mode and SAM3 prompt strategy ---

Handle each role independently. For each role, ask two questions:

QUESTION 1 — How many entities fill this role?
  Exactly one entity                              → "single"
  Multiple entities, each with clear boundaries  → "multiple_instances"
  A dense / overlapping / indistinct group       → "collective_region"

QUESTION 2 — What SAM3 primary_prompt to use?

  "single" — one entity, one box:
    Is this entity the ONLY instance of its visual class in the image?
      YES → simple class label:  "person"  "car"  "banknote"
      NO  → descriptive label:   "person in red jacket at center-left"

  "collective_region" — ONE box covers the whole group:
    For people groups: use "crowd".
    For a dense field of MANY same-class objects (cargo / containers / pipes /
    vehicles in a yard or stockpile): name the SCENE or PLACE that contains them,
    NOT the object class. The object-class noun ("shipping container", "pipe",
    "box") makes SAM3 segment every single
    item into dozens-to-hundreds of boxes whose union still misses the region; a
    scene / place noun is grounded as ONE region box covering the whole spread:
      containers          → "container yard" / "shipping port"  (NOT "shipping container")
      pipes/steel/lumber  → "warehouse of pipes" / "lumber yard" / "stockpile"
      parked vehicles     → "vehicle depot" / "parking lot";   grain → "grain silo"
    Loose ground piles with no natural place noun stay hard: fall back to the
    tightest "<colour> <material> pile".
    target_count = 1.
    Use collective_region when EITHER of the following holds:
      (A) DENSE: individuals are physically packed / overlapping / shoulder-to-shoulder
          and individual separation is impossible — e.g. dense street protest, people
          packed on a vehicle, crowd filling a plaza.
      (B) INDISTINCT / AMBIGUOUS: the group is large enough (≥18 entities) that
          individual boundaries are unclear or practically undetectable by SAM3,
          even if the scene is not tightly packed — e.g. a long row of seated officials
          filling the background, a crowd of spectators filling a stand.
    DO NOT use for small groups (< 18) where each person has their own visible outline
    (meeting table with a handful of participants, line of a few officials with clear gaps).

  "multiple_instances" — separable individuals, one box each:
    Each person/object can have a clean bounding box of its own.
    Use this when the group is BOTH clearly separable AND fewer than 18 entities —
    e.g. 3 witnesses at a table, 5 officials in a row, 10 soldiers with visible gaps.
    Are the target individuals the ONLY ones of their visual class in the image?
      YES → simple class label: "person"  "car"
            SAM3 returns one box per instance. Set target_count = N.
      NO  → Can ONE shared descriptive label distinguish all targets at once?
              YES → use that label once, target_count = N
                    e.g. "person in dark uniform" (if only police wear dark uniforms)
              NO  → SPLIT: create a separate image_argument for each individual
                    (or visually distinct subgroup), each with its own prompt
                    e.g. "person in dark uniform at bottom-left"  (individual A)
                         "person in dark uniform at top-right"    (individual B)"""




def _tcm_guidance_block() -> str:
    return _TCM_BLOCK_UNION_INSTANCE if _union_instance_enabled() else _TCM_BLOCK_COUNT


# --- Trained-skill general-rule injection (opt-in, reversible) ----------------
# Pulls the GENERAL sections (shared.*, cardinality.*) of the evolved SAM3
# prompting skill and injects them at the TOP of the Phase A prompt, so general
def _load_skill_general_rules() -> str:
    """Return a formatted general-rules block, or '' if disabled/unavailable."""
    from vegas_agent.grounding.sam3_skill import format_skill_block, load_skill_sections
    return format_skill_block(
        "TRAINED GENERAL RULES (validated SAM3-usage skill — apply to EVERY prompt below)",
        load_skill_sections(prefixes=("shared.", "cardinality.")),
    )






def _dedup_bboxes(args: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate bboxes. Same exact bbox cannot belong to multiple arguments.
    Keep the higher-confidence one, mark the other unresolved."""
    grounded = [(i, a) for i, a in enumerate(args)
                if a.get("bbox") and a.get("grounding_status") == "grounded"]
    if len(grounded) < 2:
        return args

    result = list(args)
    for i in range(len(grounded)):
        for j in range(i + 1, len(grounded)):
            ai, aa = grounded[i]
            aj, ab = grounded[j]
            if aa.get("grounding_status") == "unresolved" or ab.get("grounding_status") == "unresolved":
                continue
            ba, bb = aa["bbox"], ab["bbox"]
            if len(ba) == 4 and len(bb) == 4 and all(abs(ba[i] - bb[i]) <= 2 for i in range(4)):
                score_a = float(aa.get("confidence") or aa.get("detector_score") or 0)
                score_b = float(ab.get("confidence") or ab.get("detector_score") or 0)
                if score_a >= score_b:
                    result[aj]["bbox"] = None
                    result[aj]["grounding_status"] = "unresolved"
                else:
                    result[ai]["bbox"] = None
                    result[ai]["grounding_status"] = "unresolved"
    return result


def _bbox_iou(a: list[float], b: list[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] bboxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# Role priority for conflict resolution: higher = kept when two args claim the same bbox.
# Only covers roles that ground to a person. Place/Instrument/Vehicle are excluded — they
# may legitimately overlap with person boxes.
_PERSON_ROLE_PRIORITY: dict[str, int] = {
    "Agent": 10, "Attacker": 10,
    "Giver": 9, "Police": 9,
    "Victim": 8, "Defendant": 8, "Arrestee": 8, "Target": 8,
    "Recipient": 7, "Beneficiary": 7,
    "Entity": 6, "Protester": 6,
}
_CONFLICT_IOU_THRESHOLD = 0.65


def _resolve_role_bbox_conflicts(args: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Demote the lower-priority arg when two grounded args claim the same person bbox.

    Scope: single / multiple_instances person-like roles only.
    Collective-region args (crowds, piles) are never demoted — their large boxes
    intentionally overlap with individual-person boxes.
    """
    grounded = [
        (i, a) for i, a in enumerate(args)
        if a.get("bbox") is not None
        and a.get("grounding_status") == "grounded"
        and a.get("target_count_mode") != "collective_region"
    ]
    if len(grounded) < 2:
        return args

    result = list(args)
    demoted: set[int] = set()

    for ii in range(len(grounded)):
        for jj in range(ii + 1, len(grounded)):
            ai, aa = grounded[ii]
            aj, ab = grounded[jj]
            if ai in demoted or aj in demoted:
                continue
            if result[ai].get("grounding_status") == "unresolved":
                continue
            if result[aj].get("grounding_status") == "unresolved":
                continue

            ba = result[ai].get("bbox")
            bb = result[aj].get("bbox")
            if not ba or not bb or len(ba) != 4 or len(bb) != 4:
                continue

            iou = _bbox_iou(ba, bb)
            if iou < _CONFLICT_IOU_THRESHOLD:
                continue

            role_a = str(aa.get("role") or "")
            role_b = str(ab.get("role") or "")

            # Only act when at least one role is person-like
            if role_a not in _PERSON_ROLE_PRIORITY and role_b not in _PERSON_ROLE_PRIORITY:
                continue

            # Determine loser: lower priority loses; ties broken by confidence
            pri_a = _PERSON_ROLE_PRIORITY.get(role_a, 0)
            pri_b = _PERSON_ROLE_PRIORITY.get(role_b, 0)
            if pri_a == pri_b:
                score_a = float(aa.get("confidence") or aa.get("detector_score") or 0)
                score_b = float(ab.get("confidence") or ab.get("detector_score") or 0)
                loser = aj if score_a >= score_b else ai
            else:
                loser = aj if pri_a >= pri_b else ai

            result[loser]["bbox"] = None
            result[loser]["grounding_status"] = "unresolved"
            result[loser]["unresolved_reason"] = (
                f"role_bbox_conflict: IoU={iou:.2f} with {role_a if loser == aj else role_b}"
            )
            demoted.add(loser)

    return result




def _filter_low_salience_boxes(
    args: list[dict[str, Any]],
    raw_image: Any,
    min_frac: float,
) -> list[dict[str, Any]]:
    """Drop grounded boxes smaller than ``min_frac`` of the image area.

    A general salience prior: a box too small to plausibly be a salient
    argument (a few pixels of background clutter, a fragment of a distant
    sign) is noise. Applied uniformly across roles so it encodes no
    dataset-specific tuning. Boxes with no bbox are left untouched.

    Final bboxes are in raw-image coordinates, so the reference area is the
    raw image size (not the compressed dims used for the VLM prompt).
    """
    if min_frac <= 0.0:
        return args
    try:
        from PIL import Image
        with Image.open(raw_image) as _im:
            raw_w, raw_h = _im.size
    except Exception:
        return args
    img_area = float(max(1, raw_w) * max(1, raw_h))
    kept: list[dict[str, Any]] = []
    for a in args:
        bbox = a.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            w = max(0.0, float(bbox[2]) - float(bbox[0]))
            h = max(0.0, float(bbox[3]) - float(bbox[1]))
            if (w * h) / img_area < min_frac:
                continue
        kept.append(a)
    return kept








def _normalize_string_list(value: Any) -> list[str]:
    """Normalize a string list from LLM output."""
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        s = str(item or "").strip()
        if s:
            result.append(s)
    return result


def _normalize_grounding_type(value: Any) -> str:
    """Normalize grounding_type to one of: direct, proxy, collective, composite."""
    raw = str(value or "").strip().lower()
    if raw in {"direct", "proxy", "collective", "composite"}:
        return raw
    return "direct"


def _normalize_target_count_mode(value: Any) -> str:
    """Normalize target_count_mode."""
    raw = str(value or "").strip().lower()
    if raw in {"single", "multiple_instances", "collective_region"}:
        return raw
    return "single"


_ABSTRACT_BARE_WORDS = frozenset({
    "victim", "agent", "police", "attacker", "participant",
    "vehicle", "instrument", "money", "detainee", "suspect",
    "police officer", "coffin", "cargo", "goods", "artifact",
    "object", "entity", "device", "equipment", "item", "items",
    "protester", "protesters", "soldier", "soldiers",
    "criminal", "security force",
})

_CONCRETE_SINGLE_WORD_PROMPTS = frozenset({
    "person", "people", "man", "woman", "child",
    "banknote", "headset", "rifle", "camera", "microphone",
    "truck", "bus", "car", "motorcycle", "bicycle",
    "helmet", "stretcher", "backpack", "weapon", "knife", "gun",
    "handcuffs", "shield", "flag", "uniform",
    "box", "boxes", "package", "banknote",
})




def _normalize_prompt_plan(value: Any) -> dict[str, Any]:
    """Normalize prompt_plan from LLM output."""
    if not isinstance(value, dict):
        return {"primary_prompt": "", "fallback_prompts": []}
    primary = str(value.get("primary_prompt") or "").strip()
    fallbacks = _normalize_string_list(value.get("fallback_prompts"))
    # Deduplicate: remove fallbacks that match primary
    deduped = []
    primary_lower = primary.lower()
    for fb in fallbacks:
        if fb.lower() == primary_lower:
            continue
        deduped.append(fb)
    return {"primary_prompt": primary, "fallback_prompts": deduped}


def _normalize_scene_grounding_analysis(value: Any) -> dict[str, Any] | None:
    """Extract and normalize scene_grounding_analysis from LLM output.

    Compatible with both new schema (global_scene, visible_entity_inventory, etc.)
    and old schema (scene_overview, event_relevant_visible_entities).
    """
    if not isinstance(value, dict):
        return None
    result: dict[str, Any] = {
        "scene_overview": str(value.get("scene_overview") or value.get("global_scene") or "").strip(),
        "global_scene": str(value.get("global_scene") or "").strip(),
        "scene_type": str(value.get("scene_type") or "").strip(),
        "main_visible_action": str(value.get("main_visible_action") or "").strip(),
        "foreground": _normalize_string_list(value.get("foreground")),
        "midground": _normalize_string_list(value.get("midground")),
        "background": _normalize_string_list(value.get("background")),
    }
    # New field: visible_entity_inventory
    raw_inventory = value.get("visible_entity_inventory")
    inventory: list[dict[str, Any]] = []
    if isinstance(raw_inventory, list):
        for ent in raw_inventory:
            if not isinstance(ent, dict):
                continue
            eid = str(ent.get("entity_id") or "").strip()
            if not eid:
                continue
            inventory.append({
                "entity_id": eid,
                "entity_type": str(ent.get("entity_type") or "").strip(),
                "visible_description": str(ent.get("visible_description") or "").strip(),
                "count_mode": str(ent.get("count_mode") or "").strip(),
                "approx_count": str(ent.get("approx_count") or "").strip(),
                "location": str(ent.get("location") or "").strip(),
                "actions": _normalize_string_list(ent.get("actions")),
                "relations": _normalize_string_list(ent.get("relations")),
                "sam3_description_hint": str(ent.get("sam3_description_hint") or "").strip(),
            })
    result["visible_entity_inventory"] = inventory

    # Old field: event_relevant_visible_entities (synthesize from inventory if missing)
    raw_entities = value.get("event_relevant_visible_entities")
    entities: list[dict[str, Any]] = []
    if isinstance(raw_entities, list):
        for ent in raw_entities:
            if not isinstance(ent, dict):
                continue
            eid = str(ent.get("entity_id") or "").strip()
            if not eid:
                continue
            entities.append({
                "entity_id": eid,
                "visible_description": str(ent.get("visible_description") or "").strip(),
                "location": str(ent.get("location") or "").strip(),
                "count_mode": str(ent.get("count_mode") or "single").strip(),
                "relations": _normalize_string_list(ent.get("relations")),
                "occlusion_or_proxy": str(ent.get("occlusion_or_proxy") or "none").strip(),
                "possible_event_roles": _normalize_string_list(ent.get("possible_event_roles")),
                "grounding_type_hint": _normalize_grounding_type(ent.get("grounding_type_hint")),
                "sam3_description_hint": str(ent.get("sam3_description_hint") or "").strip(),
            })
    elif inventory and not entities:
        entities = [
            {
                "entity_id": e["entity_id"],
                "visible_description": e["visible_description"],
                "location": e["location"],
                "count_mode": e["count_mode"],
                "relations": e["relations"],
                "occlusion_or_proxy": "none",
                "possible_event_roles": [],
                "grounding_type_hint": "direct",
                "sam3_description_hint": e.get("sam3_description_hint", ""),
            }
            for e in inventory
        ]
    result["event_relevant_visible_entities"] = entities

    # New fields
    result["event_relevant_mapping_notes"] = value.get("event_relevant_mapping_notes") if isinstance(value.get("event_relevant_mapping_notes"), list) else []
    result["visual_uncertainties"] = _normalize_string_list(value.get("visual_uncertainties"))
    return result






# Words that unambiguously mean an indistinct collective (force collective_region).
_DENSE_COLLECTIVE_WORDS = frozenset({
    "crowd", "dense", "packed", "overlapping", "shoulder-to-shoulder",
    "mass of", "mass of bodies", "mob",
    "pile of", "stack of", "cargo load", "heap of",
    "people lying", "bodies lying", "lying on the ground",
})

# Words that suggest a group but may still be separable individuals.
# These only force collective_region when NO separability cue is present.
_AMBIGUOUS_GROUP_WORDS = frozenset({
    "group of people", "group of", "large group",
    "line of", "row of", "police line",
    "group of soldiers", "line of soldiers", "group of police",
})

# If any of these appear, individual separability is confirmed → keep multiple_instances.
_SEPARABLE_OVERRIDE_WORDS = frozenset({
    "distinguishable", "separated", "individual", "spaced",
    "seated around", "seated at", "seated in", "sitting around",
    "clearly visible", "each person",
})


def _is_group_level_phrase(text: str) -> bool:
    """Return True only when text describes a truly indistinct collective.

    Dense collective cues always trigger.
    Ambiguous group cues (line of, row of, group of) only trigger when no
    separability cue is present.
    """
    t = text.lower()
    if any(w in t for w in _DENSE_COLLECTIVE_WORDS):
        return True
    if any(w in t for w in _AMBIGUOUS_GROUP_WORDS):
        if any(w in t for w in _SEPARABLE_OVERRIDE_WORDS):
            return False   # separable → keep multiple_instances
        return True
    return False


def _normalize_target_count_strategy(arg: dict[str, Any]) -> dict[str, Any]:
    """Apply count strategy normalization. Returns warnings dict."""
    warnings: dict[str, Any] = {}
    tcm = str(arg.get("target_count_mode") or "").strip()
    tc = int(arg.get("target_count") or 1)
    role = str(arg.get("role") or "")
    vr = str(arg.get("visual_referent") or "").strip()
    pp = arg.get("prompt_plan", {}) or {}
    primary = str((pp or {}).get("primary_prompt", "") or "").strip() \
        if isinstance(pp, dict) else ""
    ref_text = (vr + " " + primary).strip()

    # Rule 1: collective_region → target_count = 1
    if tcm == "collective_region":
        if tc != 1:
            arg["target_count"] = 1
            warnings["target_count_normalized"] = True
            warnings["target_count_normalization_reason"] = \
                "collective_region always has target_count=1"
        return warnings

    # Rule 2: group-level phrasing → convert to collective
    if _is_group_level_phrase(ref_text):
        arg["target_count"] = 1
        arg["target_count_mode"] = "collective_region"
        arg["grounding_type"] = "collective"
        warnings["target_count_normalized"] = True
        warnings["target_count_normalization_reason"] = \
            "group-level referent converted to collective_region"
        return warnings

    # Union/instance mode: the model decides union (collective_region) vs
    # instance (multiple_instances) boxes by visual separability, not by count.
    # Skip the count-threshold warnings/caps below so a large but separable
    # instance count is kept as-is. Rules 1 & 2 (semantic group-level) still apply.
    if _union_instance_enabled():
        return warnings

    # Rule 3: person-like role with large count → warn, optionally cap
    _person_roles = {"Agent", "Police", "Person", "Entity", "Detainee"}
    _enable_cap = bool(getattr(settings, "enable_uncertain_count_cap", False))

    if role in _person_roles and tc > 6:
        warnings["target_count_warning"] = True
        if tc > 20:
            warnings["target_count_warning_reason"] = (
                "very large target_count; group-level union-style prompt may be more stable"
            )
        else:
            warnings["target_count_warning_reason"] = (
                "large person-like target_count without group-level referent"
            )
        if _enable_cap:
            arg["target_count"] = min(tc, 3)
            warnings["target_count_normalized"] = True
            warnings["target_count_normalization_reason"] = (
                "uncertain dense person-like count capped (opt-in)"
            )
        return warnings

    # Rule 4: non-person very large count (>20) → warn
    if tc > 20:
        warnings["target_count_warning"] = True
        warnings["target_count_warning_reason"] = (
            "very large target_count; group-level union-style prompt may be more stable"
        )
        return warnings

    return warnings


def _sanitize_target_arguments(
    payload: Mapping[str, Any],
    *,
    allowed_roles: list[str],
) -> list[dict[str, Any]]:
    raw_args = payload.get("image_arguments")
    if not isinstance(raw_args, list):
        return []
    allowed_role_set = set(allowed_roles)
    image_arguments: list[dict[str, Any]] = []
    for raw_arg in raw_args:
        if not isinstance(raw_arg, Mapping):
            continue
        role = str(raw_arg.get("role") or "").strip()
        if role not in allowed_role_set:
            continue
        semantic_label = str(raw_arg.get("semantic_label") or raw_arg.get("label") or "").strip()
        if not semantic_label:
            continue
        detector_label = str(raw_arg.get("detector_label") or raw_arg.get("target") or "").strip()

        try:
            _tc_raw = raw_arg.get("target_count") or 1
            if isinstance(_tc_raw, str):
                import re as _re
                _m = _re.search(r"\d+", _tc_raw)
                target_count = int(_m.group()) if _m else 1
            else:
                target_count = int(_tc_raw)
        except (TypeError, ValueError):
            target_count = 1
        target_count = max(1, target_count)

        try:
            confidence = float(raw_arg.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0

        # ---- Extract visual grounding plan fields from LLM output ----
        visual_referent = str(raw_arg.get("visual_referent") or "").strip()
        visible_evidence = _normalize_string_list(raw_arg.get("visible_evidence"))
        grounding_type = _normalize_grounding_type(raw_arg.get("grounding_type"))
        proxy_for = str(raw_arg.get("proxy_for") or "") if raw_arg.get("proxy_for") else None
        target_count_mode = _normalize_target_count_mode(raw_arg.get("target_count_mode"))
        prompt_plan = _normalize_prompt_plan(raw_arg.get("prompt_plan"))
        scene_entity_id = str(raw_arg.get("scene_entity_id") or "").strip() or None

        # Phase A bbox is always ignored — SAM3 handles all localisation.
        image_arguments.append({
            "role": role,
            "label": semantic_label,
            "semantic_label": semantic_label,
            "target_count": target_count,
            "detector_label": detector_label,
            "descriptor_label": "",
            "target": detector_label,
            "bbox": None,
            "annotation_id": None,
            "grounding_status": "unresolved",
            "llm_fallback": False,
            "confidence": confidence,
            "visual_referent": visual_referent,
            "visible_evidence": visible_evidence,
            "grounding_type": grounding_type,
            "proxy_for": proxy_for,
            "target_count_mode": target_count_mode,
            "prompt_plan": prompt_plan,
            "scene_entity_id": scene_entity_id,
        })
    merged = _merge_same_role_label_targets(image_arguments)
    consolidated, _merge_count = _consolidate_generic_targets(merged)
    return consolidated


def _merge_same_role_label_targets(args: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge image_arguments with same (role, semantic_label) into one target.

    Same role + same label + same scene_entity_id → sum target_count.
    Different scene_entity_ids are NOT merged to preserve individual visual plans.
    Different labels → keep separate.
    """
    if not args:
        return []
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}
    order: list[tuple[str, str, str]] = []
    for a in args:
        eid = str(a.get("scene_entity_id") or "").strip()
        key = (str(a.get("role") or "").strip(),
               str(a.get("semantic_label") or "").strip().lower(),
               eid)
        if key in merged:
            merged[key]["target_count"] = merged[key].get("target_count", 1) + a.get("target_count", 1)
            merged[key]["confidence"] = max(merged[key].get("confidence", 0.0),
                                            float(a.get("confidence") or 0.0))
        else:
            merged[key] = dict(a)
            merged[key]["target_count"] = max(1, int(merged[key].get("target_count") or 1))
            order.append(key)
    return [merged[k] for k in order]


_GENERIC_CLASS_PROMPTS = frozenset({
    "person", "people", "man", "woman", "child",
    "person in dark uniform", "person in military uniform",
    "people in dark uniforms", "people in camouflage uniforms",
    "vehicle", "car", "truck", "bus", "motorcycle",
    "box", "cardboard box",
    "banknote", "paper money", "cash bill",
    "covered body", "cloth-covered body", "body bag",
    "handcuffed person", "people with hands restrained",
})

_SET_ROLES = frozenset({"Person", "Police", "Agent", "Entity"})

_SPECIFIC_RELATION_KEYWORDS = frozenset({
    "holding", "carrying", "standing between", "escorted", "escorting",
    "restrained", "restraining", "covered", "attached", "lying",
    "injured", "wounded", "stretcher", "coffin", "shroud",
})

_NO_MERGE_ROLES = frozenset({"Money", "Victim", "Detainee", "Instrument"})


def _consolidate_generic_targets(args: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Merge multiple same-role direct person-like targets into one generic target.

    Returns (consolidated_args, merge_count).
    """
    if len(args) <= 1:
        return list(args), 0

    # Group candidates for merging
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    non_mergeable: list[dict[str, Any]] = []

    for a in args:
        role = str(a.get("role") or "").strip()
        sl = str(a.get("semantic_label") or "").strip().lower()
        gt = a.get("grounding_type", "direct")
        tcm = a.get("target_count_mode", "single")
        pp = (a.get("prompt_plan") or {}) if isinstance(a.get("prompt_plan"), dict) else {}
        primary = str(pp.get("primary_prompt", "") or "").strip().lower()
        vr = str(a.get("visual_referent") or "").strip().lower()

        # Check merge eligibility
        if role in _NO_MERGE_ROLES:
            non_mergeable.append(a)
            continue
        if role not in _SET_ROLES:
            non_mergeable.append(a)
            continue
        if gt not in ("direct", ""):
            non_mergeable.append(a)
            continue
        if tcm not in ("single", "multiple_instances"):
            non_mergeable.append(a)
            continue
        combined_text = (vr + " " + primary).strip()
        if any(kw in combined_text for kw in _SPECIFIC_RELATION_KEYWORDS):
            non_mergeable.append(a)
            continue

        key = (role, sl)
        groups.setdefault(key, []).append(a)

    merged: list[dict[str, Any]] = list(non_mergeable)
    merge_count = 0

    for (role, sl), group in groups.items():
        if len(group) == 1:
            merged.append(group[0])
            continue
        # Merge: sum target_counts, use generic prompt
        total_tc = sum(int(a.get("target_count") or 1) for a in group)
        total_conf = max(float(a.get("confidence") or 0.0) for a in group)
        all_eids = [a.get("scene_entity_id") for a in group if a.get("scene_entity_id")]
        all_fbs: list[str] = []
        for a in group:
            pp = (a.get("prompt_plan") or {}) if isinstance(a.get("prompt_plan"), dict) else {}
            fbs = pp.get("fallback_prompts", []) if isinstance(pp, dict) else []
            for fb in fbs:
                s = str(fb or "").strip()
                if s and s not in all_fbs and s != sl:
                    all_fbs.append(s)

        generic_prompt = sl if sl in _GENERIC_CLASS_PROMPTS else "person"
        if generic_prompt not in all_fbs:
            all_fbs.insert(0, generic_prompt)

        merged.append({
            **group[0],
            "target_count": total_tc,
            "target_count_mode": "multiple_instances",
            "confidence": total_conf,
            "visual_referent": f"visible {sl} instances for role {role}",
            "prompt_plan": {
                "primary_prompt": generic_prompt,
                "fallback_prompts": all_fbs[:5],
            },
            "scene_entity_id": all_eids[0] if all_eids else group[0].get("scene_entity_id"),
            "merged_from_scene_entity_ids": all_eids if len(all_eids) > 1 else None,
        })
        merge_count += len(group) - 1

    return merged, merge_count


# ---------------------------------------------------------------------------
# Place conservative consolidation (split mode safeguard)
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Split Phase A: A0 Scene Inventory + A1 Event-role Planning
# ---------------------------------------------------------------------------

def _build_scene_inventory_prompt(
    *,
    image_width: int = 0,
    image_height: int = 0,
) -> str:
    """A0: VLM prompt that ONLY describes the visual scene.

    No event roles, no image_arguments, no ontology, no caption.
    Pure visual observation — unbiased by textual context.
    """
    return """You are a visual scene analyst. Describe ONLY what is visibly present.

Scan the image foreground → midground → background.
List every visible entity: people, groups, objects, vehicles, body proxies, cargo.
Use concrete visual descriptions, not event role names.
Prefer group-level entities for same-class targets.

Spatial zones for "location" field — pick the most specific zone that fits:
  top-left | top-center | top-right
  center-left | center | center-right
  bottom-left | bottom-center | bottom-right
  full-frame (entity spans the whole image)

For sam3_description_hint:
  - Write the most SAM3-friendly visual prompt: object class + appearance.
  - When MULTIPLE entities of the same visual class exist, APPEND the spatial zone
    so SAM3 can distinguish them.
    Example: "person in dark uniform at center-left" vs "person in dark uniform at bottom-right"
  - Do NOT append location when the entity is the ONLY instance of its class.

Return strict JSON:
{{
  "scene_grounding_analysis": {{
    "global_scene": "2-4 sentence prose description covering the overall setting, the main subjects and their arrangement, the dominant action or mood, and any notable objects or background details — written as a short paragraph that gives a complete picture of the image",
    "scene_type": "street / indoor / market / protest / funeral / vehicle_scene / conflict / unknown",
    "main_visible_action": "what is visibly happening",
    "foreground": ["entities with appearance, action, location"],
    "midground": ["entities"],
    "background": ["setting, crowd, vehicles, buildings"],
    "visible_entity_inventory": [
      {{
        "entity_id": "E1",
        "entity_type": "person / group / object / vehicle / money / weapon / cargo / body_or_proxy / other",
        "visible_description": "concrete visual appearance, not role name",
        "count_mode": "single / few / many / crowd / line / pile / load",
        "approx_count": "1 / 2 / 3-5 / 6-20 / >20 / unknown",
        "location": "spatial zone: top-left / top-center / top-right / center-left / center / center-right / bottom-left / bottom-center / bottom-right / full-frame",
        "actions": ["standing", "holding", "lying"],
        "relations": ["holding E2", "beside E3"],
        "sam3_description_hint": "visual class + appearance [+ spatial zone if multiple similar entities exist]"
      }}
    ],
    "visual_uncertainties": ["ambiguous points"]
  }}
}}"""


def _build_argument_planning_prompt(
    *,
    event_type: str,
    raw_text: str,
    text_arguments: list[dict[str, Any]],
    allowed_roles: list[str],
    a0_scene: dict[str, Any],
    schema_text: str,
    image_caption: str = "",
) -> str:
    """A1: multimodal LLM prompt that maps A0 scene entities to event roles.

    The planner uses the precomputed scene inventory and caption context.
    """
    scene_json = json.dumps(a0_scene, ensure_ascii=False, default=str)
    text_args_json = json.dumps(text_arguments, ensure_ascii=False, default=str)
    tcm_guidance_block = _tcm_guidance_block()
    trained_general_block = _load_skill_general_rules()
    caption_block = ""
    if image_caption:
        caption_block = (
            "\nImage caption (journalist-provided description of the photo):\n"
            f"{image_caption}\n"
            "\nCaption signal: Check whether the caption explicitly names any entity "
            "that corresponds to an allowed image role — such as a named person, "
            "weapon, vehicle, police officer, or crowd. An explicit caption mention "
            "of a role-relevant entity is strong evidence that this role is visually "
            "present in the image. Weigh caption-supported roles accordingly during "
            "role mapping.\n"
        )

    return f"""You are Phase A.1: map visible scene entities to event roles and plan SAM3 prompts.
{trained_general_block}
The event type is fixed. Do not change it.
Event type: {event_type}

Ontology:
{schema_text}

Allowed image roles:
{json.dumps(allowed_roles, ensure_ascii=False)}

Raw text for context:
{raw_text}

Text arguments already extracted:
{text_args_json}
{caption_block}
========================================
A0 SCENE INVENTORY (pre-computed from image)
========================================
{scene_json}

========================================
YOUR TASK
========================================

Using ONLY the entities in the A0 visible_entity_inventory above:

1. Map visible entities to allowed image roles using the event type ontology.
   Text arguments are HINTS, not a checklist.
2. For each mapped entity, plan a SAM3 primary_prompt following the strategy below.
   Role labels are NEVER SAM3 prompts — use visible class or appearance.

   PRINCIPLE 1 — Describe the VISIBLE OBJECT, not the abstract role.
   The visible object may be the entity itself OR a proxy that indicates it.
   NEVER use role names. Write what SAM3 can actually see and detect.

   PRINCIPLE 2 — Start with the simplest direct label; escalate in fallbacks.
   primary_prompt: simplest class label for the visible object.
   fallback_prompts: add context progressively — relation, location, action.
     Example: primary "coffin" → fallback "coffin carried above people"
              → fallback "wooden box lifted by crowd"
              → fallback "large rectangular object on people's shoulders"

3. Output image_arguments.

--- RULES ---

Grounding types:
  direct — role IS directly visible
  proxy — role not visible, proxy object indicates location (set proxy_for)
  collective — many targets form one region (crowd, pile, stack)
  composite — target with connected parts (tractor+trailer)

{tcm_guidance_block}

CONSOLIDATION / SPLIT: Same role + one shared SAM3 prompt covers all targets
→ ONE image_argument. Split ONLY when individuals need different prompts
(different appearance or location). Never create one argument per person
for groups that share the same visual appearance.

Location disambiguation:
- When multiple entities share the same visual class but fill DIFFERENT roles, include
  the A0 spatial zone in primary_prompt so SAM3 can target the correct individual.
  Example: E1 (Agent, bottom-left) and E2 (Victim, center-right), both "person in dark uniform"
    → E1 primary_prompt: "person in dark uniform at bottom-left"
    → E2 primary_prompt: "person in dark uniform at center-right"
- Only add the spatial qualifier when DISAMBIGUATION is needed (different roles or counts).
- Carry the spatial qualifier into visual_referent as well.

--- ROLE-SPECIFIC CONSTRAINTS ---

Place:
- Output at most ONE Place argument unless the ontology or text clearly requires multiple distinct places.
- Choose the most event-relevant coarse location or scene region.
- Do NOT separately output trees, buildings, structures, sky, road, background vegetation as multiple Place arguments.
- If Place is visually vague or only background context, prefer omitting it.

Entity:
- Do NOT use Entity as a dumping role for every visible group/object.
- Only output Entity when it is clearly event-relevant.

Agent / Police / Entity:
- Avoid duplicate group/person arguments that refer to the same visible set.
- If a group and its members have the same role and same function, prefer one representation.

- Every image_argument MUST reference an A0 entity_id via scene_entity_id.
- bbox must be null.
- role must be an allowed image role exactly.
- If an entity is abstract/invisible, set confidence below 0.3.

Return strict JSON:
{{
  "image_arguments": [
    {{
      "role": "ROLE",
      "semantic_label": "short visible class",
      "visual_referent": "concrete visual description for SAM3",
      "visible_evidence": ["visual cue 1", "visual cue 2"],
      "grounding_type": "direct",
      "proxy_for": null,
      "target_count_mode": "single",
      "prompt_plan": {{
        "primary_prompt": "best SAM3 prompt",
        "fallback_prompts": ["alternative 1", "alternative 2"]
      }},
      "scene_entity_id": "E1",
      "target_count": 1,
      "confidence": 0.0,
      "bbox": null
    }}
  ]
}}"""


def _invoke_llm(
    *,
    prompt: str,
    image_block: dict[str, Any] | None,
) -> tuple[dict[str, Any], str]:
    llm = _get_phase_a_llm()
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if image_block is not None:
        content.append(image_block)
    response = llm.invoke([HumanMessage(content=content)])
    raw_response = _msg_text(response)
    payload = extract_json_object(raw_response)
    if not isinstance(payload, Mapping):
        raise ValueError("image argument extraction did not return a JSON object")
    return dict(payload), raw_response


# ---------------------------------------------------------------------------
# annotated image compression
# ---------------------------------------------------------------------------
# Event context assembly
# ---------------------------------------------------------------------------

def _build_fusion_context(state: AgentState, *, text_arguments: list[dict[str, Any]]) -> dict[str, Any]:
    fusion_context = empty_fusion_context()
    if isinstance(state.get("fusion_context"), Mapping):
        fusion_context.update(dict(state["fusion_context"]))
    raw_text = str(fusion_context.get("raw_text") or state.get("raw_text") or state.get("text") or "")
    fusion_context["raw_text"] = raw_text
    evidence = state.get("evidence")
    fusion_context["evidence"] = list(evidence) if isinstance(evidence, list) else []
    fusion_context["selected_event_type"] = _event_type_from_state(state)
    fusion_context["text_mentions"] = [
        {"role": arg.get("role"), "text": arg.get("text"), "span": arg.get("span")}
        for arg in text_arguments
    ]
    return fusion_context


def _assemble_event(
    state: AgentState,
    *,
    event_type: str,
    image_arguments: list[dict[str, Any]],
    image_field_supports: list[dict[str, Any]],
) -> dict[str, Any]:
    existing_event = state.get("event") if isinstance(state.get("event"), Mapping) else {}
    event = empty_event()
    event.update(dict(existing_event))
    event["event_type"] = event_type
    event["trigger"] = _trigger_from_state(state)
    event["text_arguments"] = _text_arguments_from_state(state)
    event["image_arguments"] = image_arguments
    field_supports = _field_supports_from_state(state)
    field_supports.extend(image_field_supports)
    if event_type and not any(item.get("field_path") == "event_type" for item in field_supports):
        field_supports.append({
            "field_path": "event_type",
            "support_ids": ["candidate_typing:selected_event_type"],
            "contradiction_ids": [],
            "confidence": 0.9,
        })
    event["field_supports"] = field_supports
    return event


def _field_supports_for_args(image_arguments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    supports: list[dict[str, Any]] = []
    for idx, arg in enumerate(image_arguments):
        support_ids = [f"image_argument:{idx}:vlm_semantic"]
        if arg.get("grounding_status") == "grounded":
            support_ids.append(f"image_argument:{idx}:sam3_grounded")
        supports.append({
            "field_path": f"image_arguments[{idx}]",
            "support_ids": support_ids,
            "contradiction_ids": [],
            "confidence": float(arg.get("confidence") or 0.0),
        })
        arg["support_ids"] = support_ids
    return supports


# ---------------------------------------------------------------------------
# empty / disabled results
# ---------------------------------------------------------------------------

def _empty_result(
    state: AgentState,
    *,
    reason: str,
    started_at: float | None = None,
) -> dict[str, Any]:
    event_type = _event_type_from_state(state)
    event = _assemble_event(state, event_type=event_type, image_arguments=[], image_field_supports=[])
    text_arguments = event.get("text_arguments") if isinstance(event.get("text_arguments"), list) else []
    fusion_context = _build_fusion_context(state, text_arguments=text_arguments)
    stage_payload = {"status": "fallback", "reason": reason, "event_type": event_type,
                     "image_arguments": [], "grounding_results": [],
                     "detection_results": []}
    stage_outputs = merge_stage_outputs(state, {"image_argument_extraction": stage_payload})
    log_node_event("image_argument_extraction", state,
                   started_at if started_at is not None else time.perf_counter(),
                   False, fallback=True, reason=reason, image_argument_count=0)
    result: dict[str, Any] = {
        "image_arguments": [], "grounding_results": [], "detection_results": [],
        "image_argument_extraction_mode": "fallback",
        "event": event, "fusion_context": fusion_context, "field_supports": [],
        "stage_outputs": stage_outputs,
    }
    return result


# ---------------------------------------------------------------------------
# Unreachable compatibility helper for direct LLM grounding
# ---------------------------------------------------------------------------









# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------














# ---------------------------------------------------------------------------
# main node
# ---------------------------------------------------------------------------

def image_argument_extraction(state: AgentState) -> dict[str, Any]:
    started_at = time.perf_counter()
    event_type = _event_type_from_state(state)
    if not event_type or event_type == "Unsupported" or not is_supported_event_type(event_type):
        return _empty_result(state, reason="unsupported_or_missing_event_type", started_at=started_at)

    allowed_roles = get_allowed_image_roles(event_type)
    if not allowed_roles:
        return _empty_result(state, reason="no_ontology_image_roles", started_at=started_at)

    raw_image = state.get("raw_image")
    compressed_block, img_w, img_h = _load_image_content_block(raw_image)
    if compressed_block is None:
        return _empty_result(state, reason="no_raw_image", started_at=started_at)

    text_arguments = _text_arguments_from_state(state)
    compressed_size = _compressed_image_size()

    # Keep the compact A0/A1 stage data needed by downstream coordinate mapping.
    phase_a_diag: dict[str, Any] = {
        "phase_a_mode": "a0_a1",
        "phase_a_requested_mode": "a0_a1",
        "a0_entity_count": 0,
        "a0_visual_uncertainty_count": 0,
        "a1_image_argument_count": 0,
        "a0_elapsed_seconds": 0.0,
        "a1_elapsed_seconds": 0.0,
    }

    image_caption = get_image_caption(state.get("raw_image"))

    # ---- Phase A0: image-only scene inventory ----
    a0_started_at = time.perf_counter()
    try:
        a0_payload, _a0_raw = _invoke_llm(
            prompt=_build_scene_inventory_prompt(image_width=img_w, image_height=img_h),
            image_block=compressed_block,
        )
        scene_grounding = _normalize_scene_grounding_analysis(
            a0_payload.get("scene_grounding_analysis"),
        ) or {}
    except Exception as exc:
        return _empty_result(state, reason=f"a0_error:{type(exc).__name__}", started_at=started_at)

    phase_a_diag.update({
        "a0_entity_count": len(scene_grounding.get("visible_entity_inventory", [])),
        "a0_visual_uncertainty_count": len(scene_grounding.get("visual_uncertainties", [])),
        "a0_elapsed_seconds": round(time.perf_counter() - a0_started_at, 4),
    })

    # ---- Phase A1: multimodal event-role mapping and SAM3 planning ----
    a1_started_at = time.perf_counter()
    target_prompt = ""
    raw_response = ""
    phase_a_payload: dict[str, Any] = {}
    try:
        target_prompt = _build_argument_planning_prompt(
            event_type=event_type,
            raw_text=str(state.get("raw_text") or state.get("text") or ""),
            text_arguments=text_arguments,
            allowed_roles=allowed_roles,
            a0_scene=scene_grounding,
            schema_text=format_image_event_schema_for_prompt(event_type),
            image_caption=image_caption,
        )
        phase_a_payload, raw_response = _invoke_llm(
            prompt=target_prompt,
            image_block=compressed_block,
        )
        a1_payload = phase_a_payload
        image_arguments = _sanitize_target_arguments(a1_payload, allowed_roles=allowed_roles)
    except Exception as exc:
        return _empty_result(state, reason=f"a1_error:{type(exc).__name__}", started_at=started_at)

    phase_a_diag.update({
        "a1_image_argument_count": len(image_arguments),
        "a1_elapsed_seconds": round(time.perf_counter() - a1_started_at, 4),
    })

    if not image_arguments:
        return _empty_result(state, reason="no_valid_targets_from_a1", started_at=started_at)

    for arg in image_arguments:
        warnings = _normalize_target_count_strategy(arg)
        if warnings:
            for key, value in warnings.items():
                arg[key] = value

    # A1 emits the complete visual plan. SAM3 consumes it directly.

    # ---- Phase B: SAM3 interactive grounding ----
    # A1 emits unresolved plans; SAM3 grounds every image argument.
    unresolved = image_arguments

    # Tag unresolved args with their original indices so SAM3's sequential
    # source_image_argument_index can be mapped back correctly.
    for orig_idx, a in enumerate(image_arguments):
        a["_orig_idx"] = orig_idx

    from vegas_agent.nodes.interactive_sam3_grounding import interactive_sam3_grounding

    detection_results = interactive_sam3_grounding(
        raw_image=raw_image,
        image_arguments=unresolved if unresolved else image_arguments,
        llm=_get_llm(),
        compressed_size=compressed_size,
        event_type=event_type,
        raw_text=str(state.get("raw_text") or state.get("text") or ""),
        text_arguments=text_arguments,
        image_caption=image_caption,
    )
    detection_results = [dict(item) for item in detection_results if isinstance(item, Mapping)]

    # SAM3 path: boxes are already per-argument. Build final_args directly.
    final_args: list[dict[str, Any]] = []
    fallback_mode = "sam3_interactive"
    for dr in detection_results:
        seq_idx = dr.get("source_image_argument_index", -1)
        # Map SAM3 sequential index back to original image_arguments index
        if 0 <= seq_idx < len(unresolved):
            orig_idx = unresolved[seq_idx].get("_orig_idx", seq_idx)
        else:
            orig_idx = seq_idx
        orig = image_arguments[orig_idx] if 0 <= orig_idx < len(image_arguments) else {}
        # Copy the plan fields emitted directly by A1.
        _vps = orig.get("visual_plan_source", "")
        if not _vps:
            _vps = "a1"
        _vp_fields = {
            "visual_referent": orig.get("visual_referent", ""),
            "visible_evidence": orig.get("visible_evidence", []),
            "grounding_type": orig.get("grounding_type", "direct"),
            "proxy_for": orig.get("proxy_for"),
            "target_count_mode": orig.get("target_count_mode", "single"),
            "prompt_plan": orig.get("prompt_plan", {}),
            "visual_plan_source": _vps,
            "used_visual_grounding_plan": True,
            "scene_entity_id": orig.get("scene_entity_id"),
        }

        _det_query = str(dr.get("detector_label") or dr.get("prompt_used", "") or "")

        if dr.get("detection_status") == "found" and dr.get("bbox"):
            final_args.append({
                "role": dr.get("role", ""),
                "label": dr.get("label", ""),
                "semantic_label": dr.get("label", ""),
                "detector_label": _det_query,
                "descriptor_label": "",
                "target": _det_query,
                "bbox": dr.get("bbox"),
                "bbox_coordinate_system": dr.get("bbox_coordinate_system", ""),
                "annotation_id": dr.get("annotation_id"),
                "grounding_status": "grounded",
                "confidence": dr.get("score", 0.0),
                "detector_score": dr.get("score", 0.0),
                "prompt_used": dr.get("prompt_used", ""),
                "tried_prompts": dr.get("tried_prompts", []),
                **_vp_fields,
            })
        else:
            final_args.append({
                "role": dr.get("role", orig.get("role", "")),
                "label": dr.get("label", orig.get("semantic_label", "")),
                "semantic_label": dr.get("label", orig.get("semantic_label", "")),
                "detector_label": _det_query,
                "descriptor_label": "",
                "target": _det_query,
                "bbox": None,
                "annotation_id": None,
                "grounding_status": "unresolved",
                "confidence": 0.0,
                "prompt_used": dr.get("prompt_used", ""),
                "tried_prompts": dr.get("tried_prompts", []),
                **_vp_fields,
            })

    # Deduplicate: same bbox can't belong to multiple arguments.
    # If two grounded args share nearly the same bbox, keep the higher-score one.
    final_args = _dedup_bboxes(final_args)
    # Role conflict: demote lower-priority arg when two person-like args share
    # the same bbox (IoU > 0.65). Collective-region args are exempt.
    final_args = _resolve_role_bbox_conflicts(final_args)

    # Normalise grounding_status: any arg with a bbox but no status gets "grounded".
    for _a in final_args:
        if _a.get("bbox") is not None and not _a.get("grounding_status"):
            _a["grounding_status"] = "grounded"

    # Global salience floor: drop boxes too small to be a plausible argument
    # (background clutter, distant sign fragments). Uniform across roles.
    _min_frac = float(getattr(settings, "box_area_min_frac", 0.0) or 0.0)
    if _min_frac > 0.0:
        final_args = _filter_low_salience_boxes(final_args, raw_image, _min_frac)

    # SAM3-only mode: returns after Phase A + interactive SAM3 grounding.
    # Phases C (annotation drawing), D (LLM box→role selection), E (LLM
    # direct grounding), F (final annotation), and G (verification) are
    # intentionally skipped — SAM3 handles both detection and localisation
    # in a single interactive stage.
    grounding_results = [
        {"role": a.get("role"), "label": a.get("label"),
         "grounding_query": a.get("target"), "bbox": a.get("bbox"),
         "score": a.get("confidence"), "grounding_status": a.get("grounding_status"),
         "annotation_id": a.get("annotation_id"), "source_image_argument_index": idx}
        for idx, a in enumerate(final_args)
    ]
    image_field_supports = _field_supports_for_args(final_args)
    event = _assemble_event(state, event_type=event_type, image_arguments=final_args,
                            image_field_supports=image_field_supports)
    stage_outputs = merge_stage_outputs(state, {
        "image_argument_extraction": {"status": "ok", "event_type": event_type,
                                      "allowed_roles": allowed_roles,
                                      "image_arguments": final_args,
                                      "detection_results": detection_results,
                                      "fallback_mode": fallback_mode,
                                      "scene_grounding_analysis": scene_grounding,
                                      "phase_a_diag": phase_a_diag},
        "stage_c_output": event,
    })
    log_node_event("image_argument_extraction", state, started_at, True,
                   event_type=event_type, image_argument_count=len(final_args),
                   grounded_count=sum(1 for a in final_args if a.get("grounding_status") == "grounded"),
                   unresolved_count=sum(1 for a in final_args if a.get("grounding_status") == "unresolved"))
    return {
        "image_arguments": final_args,
        "grounding_results": grounding_results,
        "detection_results": detection_results,
        "image_argument_extraction_mode": fallback_mode,
        "event": event,
        "fusion_context": _build_fusion_context(state, text_arguments=event.get("text_arguments", [])),
        "field_supports": image_field_supports,
        "stage_outputs": stage_outputs,
    }

