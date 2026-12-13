"""VEGAS Per-Role Interactive SAM3 Grounding state machine.

Each Phase A image_argument gets its own independent grounding session.
LLM focuses on ONE target at a time: accept candidate boxes, retry with
a new label, or give up.  Accepted boxes are globally deduplicated so the
same bbox cannot be assigned to two different targets.
"""

from __future__ import annotations

import io
import json
import logging
import threading
from pathlib import Path
from typing import Any, Mapping

from langchain_core.messages import HumanMessage

from vegas_agent.detection.bbox_mapping import (
    RAW_IMAGE_COORDINATE_SYSTEM,
    build_image_coordinate_context,
    clip_bbox_to_size,
    normalize_bbox,
    size_to_list,
)
from vegas_agent.runtime_config import settings as global_settings
from vegas_agent.schemas import DetectionResult, extract_json_object
from vegas_agent.vlm_messages import build_image_content_block

# Global lock: SAM3 GPU detection is serial; LLM calls (Phase A, session) remain parallel.
_SAM3_DETECT_LOCK = threading.Lock()

logger = logging.getLogger("vegas_agent")

_MAX_ROUNDS = 20


# ======================================================================
# helpers
# ======================================================================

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


def _iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection over Union for two bboxes [x1,y1,x2,y2]."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter_area = max(0, xb - xa) * max(0, yb - ya)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def _union_bbox(boxes: list[list[float]]) -> list[float] | None:
    """Bounding box that encloses all given [x1,y1,x2,y2] boxes."""
    valid = [b for b in boxes if isinstance(b, (list, tuple)) and len(b) == 4]
    if not valid:
        return None
    return [
        min(b[0] for b in valid), min(b[1] for b in valid),
        max(b[2] for b in valid), max(b[3] for b in valid),
    ]


def _dedupe_overlapping_candidates(
    candidates: list[dict[str, Any]],
    prompt: str,
    role: str,
) -> int:
    """Remove duplicate overlapping candidates for person-like targets.

    Dedup triggers when IoU > 0.65 (containment alone is NOT sufficient).
    Does NOT modify bboxes, only removes near-duplicate candidates.
    Returns count of removed candidates.
    """
    prompt_lower = prompt.lower()
    # Determine preference: group prompt → prefer larger; single person → prefer complete person
    is_group_prompt = any(w in prompt_lower for w in
                          {"group", "crowd", "line", "row", "two officer",
                           "two police", "people", "soldiers"})

    removals: set[int] = set()
    for i in range(len(candidates)):
        if i in removals:
            continue
        bi = candidates[i].get("bbox")
        if not isinstance(bi, list) or len(bi) != 4:
            continue
        si = float(candidates[i].get("score", 0) or 0)
        for j in range(i + 1, len(candidates)):
            if j in removals:
                continue
            bj = candidates[j].get("bbox")
            if not isinstance(bj, list) or len(bj) != 4:
                continue
            iou_val = _iou(bi, bj)
            if iou_val <= 0.65:
                continue

            sj = float(candidates[j].get("score", 0) or 0)
            if is_group_prompt:
                # Prefer larger bbox
                area_i = (bi[2] - bi[0]) * (bi[3] - bi[1])
                area_j = (bj[2] - bj[0]) * (bj[3] - bj[1])
                if area_i >= area_j:
                    removals.add(j)
                else:
                    removals.add(i)
            else:
                # Prefer higher score
                if si >= sj:
                    removals.add(j)
                else:
                    removals.add(i)

    # Remove in reverse order
    for idx in sorted(removals, reverse=True):
        del candidates[idx]
    return len(removals)


def _boxes_same(a: list[float] | None, b: list[float] | None) -> bool:
    if not a or not b or len(a) != 4 or len(b) != 4:
        return False
    return all(abs(a[i] - b[i]) <= 2 for i in range(4))


_HUMAN_ROLES = frozenset({
    "Agent", "Person", "Attacker", "Police", "Entity", "Victim",
})


def _simple_sam3_label(role: str, label: str, *, is_retry: bool = False) -> str:
    """Normalize a SAM3 query label: simple-first for humans/vehicles."""
    role = str(role or "").strip()
    raw = str(label or "").strip().lower()
    if not raw:
        return "object"

    if role in _HUMAN_ROLES:
        if "crowd" in raw:
            return "crowd"
        if not is_retry:
            return "person"
        if "uniform" in raw:
            return "person in uniform"
        if "lying" in raw or "injured" in raw:
            return "person lying"
        if "standing" in raw:
            return "person standing"
        return "person"

    if role in {"Vehicle"}:
        if not is_retry:
            return "vehicle"
        for subtype in ("car", "truck", "bus", "boat", "motorcycle", "bicycle"):
            if subtype in raw:
                return subtype
        return "vehicle"

    _replacements = {"coffin": "cloth", "missile": "cylinder", "explosive": "bag"}
    for k, v in _replacements.items():
        if k in raw:
            return v
    words = raw.split()
    return " ".join(words[:2]) if words else "object"


def _dedupe_prompts(prompts: list[str]) -> list[str]:
    """Deduplicate prompts preserving order (case-insensitive)."""
    seen: set[str] = set()
    result: list[str] = []
    for p in prompts:
        p = (p or "").strip()
        if not p:
            continue
        key = p.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(p)
    return result


# ======================================================================
# SAM3 prompt hygiene — abstract term detection & rewrite
# ======================================================================

# Bare role-name terms that are abstract without visual context.
_ABSTRACT_SAM3_TERMS: frozenset[str] = frozenset({
    "participant", "participants", "protester", "protesters",
    "police officer", "police officers", "police",
    "detainee", "detainees", "victim", "victims",
    "agent", "agents", "money", "instrument", "artifact",
    "entity", "target", "suspect", "criminal",
    "security force", "dead person", "dead bodies",
    "payment", "transaction", "goods", "item", "object",
    "soldier", "soldiers",
})


def _contains_abstract_term(prompt_lower: str) -> list[str]:
    """Return list of abstract terms found in *prompt_lower*."""
    found: list[str] = []
    multi_word = [t for t in _ABSTRACT_SAM3_TERMS if " " in t]
    for term in sorted(multi_word, key=len, reverse=True):
        if term in prompt_lower:
            found.append(term)
            prompt_lower = prompt_lower.replace(term, " ")
    words = set(prompt_lower.split())
    for term in _ABSTRACT_SAM3_TERMS:
        if " " not in term and term in words:
            found.append(term)
    return found


def _get_sam3_prompts_for_target(
    role: str,
    semantic_label: str,
    *,
    prompt_plan: dict[str, Any] | None = None,
    use_visual_grounding_plan: bool = False,
    visual_referent: str = "",
) -> list[str]:
    """Build the ordered list of SAM3 prompts to try for a target.

    When ``use_visual_grounding_plan=True`` and a valid ``prompt_plan`` is
    provided, returns ``[primary_prompt, *fallback_prompts]`` (deduplicated).
    Otherwise falls back to the rule-based simple label.

    Abstract terms (participant, protester, police officer, detainee, victim,
    money, etc.) are rewritten to concrete SAM3-friendly prompts.
    """
    if use_visual_grounding_plan and isinstance(prompt_plan, dict):
        primary = str(prompt_plan.get("primary_prompt") or "").strip()
        fallbacks: list[str] = []
        raw_fallbacks = prompt_plan.get("fallback_prompts")
        if isinstance(raw_fallbacks, list):
            for fb in raw_fallbacks:
                fb_str = str(fb or "").strip()
                if fb_str:
                    fallbacks.append(fb_str)

        if primary:
            clean_fallbacks = [fb for fb in fallbacks if fb != primary]
            return _dedupe_prompts([primary] + clean_fallbacks)

    # Validate the rule-based fallback label as well.
    fallback_label = _simple_sam3_label(role, semantic_label, is_retry=False)
    if not fallback_label:
        return ["object"]
    return [fallback_label]


def _compressed_image_size() -> int:
    try:
        return int(getattr(global_settings, "compressed_image_size", 1000))
    except (TypeError, ValueError):
        return 1000


def _load_image_block(raw_image: Any) -> tuple[dict[str, Any] | None, int, int]:
    """Return (content_block, compressed_w, compressed_h).

    Respects image_resize_mode: when set to "none", sends the original image
    without downscaling.
    """
    from PIL import Image
    resize_mode = str(getattr(global_settings, "image_resize_mode", "long_side") or "long_side")
    try:
        if isinstance(raw_image, str):
            img = Image.open(raw_image).convert("RGB")
        elif isinstance(raw_image, Image.Image):
            img = raw_image.convert("RGB")
        elif isinstance(raw_image, (bytes, bytearray)):
            img = Image.open(io.BytesIO(bytes(raw_image))).convert("RGB")
        else:
            block = build_image_content_block(
                raw_image, provider=global_settings.vlm_provider,
                image_format=global_settings.vlm_image_format,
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
        buf.getvalue(), provider=global_settings.vlm_provider,
        image_format=global_settings.vlm_image_format,
        default_mime_type="image/jpeg", pil_format="JPEG",
    )
    return block, new_w, new_h


def _image_to_bytes(raw_image: Any) -> bytes:
    if isinstance(raw_image, (bytes, bytearray)):
        return bytes(raw_image)
    if isinstance(raw_image, str):
        path = Path(raw_image)
        if path.exists() and path.is_file():
            return path.read_bytes()
        raise ValueError(f"Image path does not exist: {raw_image}")
    if hasattr(raw_image, "save"):
        buf = io.BytesIO()
        raw_image.save(buf, format="PNG")
        return buf.getvalue()
    raise ValueError(f"Unsupported image type: {type(raw_image)}")


def _get_sam3_client() -> Any:
    from vegas_agent.detection.sam3_client import get_sam3_client
    endpoint = str(getattr(global_settings, "sam3_endpoint", "") or "").strip()
    timeout = max(1.0, float(getattr(global_settings, "sam3_timeout", 60.0)))
    return get_sam3_client(endpoint, timeout=timeout)


def _sam3_threshold() -> float:
    return max(0.0, min(1.0, float(getattr(global_settings, "sam3_threshold", 0.3))))


# ======================================================================
# annotated image for each round
# ======================================================================

def _build_annotated_round_image(
    raw_image: Any,
    detections: list[dict[str, Any]],
    *,
    accepted_boxes: list[dict[str, Any]] | None = None,
    compressed_size: int,
    round_num: int = 0,
    font_size: int = 36,
) -> tuple[dict[str, Any] | None, int, int]:
    """Draw numbered detection boxes on compressed image, return content block."""
    if not detections:
        return None, 0, 0

    from PIL import Image, ImageDraw, ImageFont

    try:
        if isinstance(raw_image, str):
            img = Image.open(raw_image).convert("RGB")
        elif isinstance(raw_image, Image.Image):
            img = raw_image.convert("RGB")
        elif isinstance(raw_image, (bytes, bytearray)):
            img = Image.open(io.BytesIO(bytes(raw_image))).convert("RGB")
        else:
            return None, 0, 0
    except Exception:
        return None, 0, 0

    orig_w, orig_h = img.size
    scale = compressed_size / max(orig_w, orig_h)
    new_w, new_h = round(orig_w * scale), round(orig_h * scale)
    if scale < 1.0:
        img = img.resize((new_w, new_h), Image.LANCZOS)

    draw = ImageDraw.Draw(img)
    # Smaller font for centered box numbers
    label_font_size = max(10, int(font_size * 0.55))
    try:
        label_font = ImageFont.truetype("arial.ttf", label_font_size)
    except Exception:
        label_font = ImageFont.load_default()

    # Draw already-accepted boxes in green first (background layer)
    _accepted = accepted_boxes or []
    _accepted_scaled: list[list[float]] = []
    for ai, ab in enumerate(_accepted):
        ab_bbox = ab.get("bbox") if isinstance(ab, dict) else None
        if not isinstance(ab_bbox, (list, tuple)) or len(ab_bbox) != 4:
            continue
        try:
            ax1, ay1, ax2, ay2 = [float(v) * scale for v in ab_bbox]
        except (TypeError, ValueError):
            continue
        ax1 = max(0.0, min(ax1, float(new_w)))
        ay1 = max(0.0, min(ay1, float(new_h)))
        ax2 = max(0.0, min(ax2, float(new_w)))
        ay2 = max(0.0, min(ay2, float(new_h)))
        if ax2 <= ax1 or ay2 <= ay1:
            continue
        _accepted_scaled.append([ax1, ay1, ax2, ay2])
        draw.rectangle([(ax1, ay1), (ax2, ay2)], outline=(0, 220, 80), width=4)
        a_text = f"✓{ai + 1}"
        try:
            tb = draw.textbbox((0, 0), a_text, font=label_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
        except Exception:
            tw, th = len(a_text) * label_font_size * 0.5, label_font_size
        draw.rectangle([ax1, ay1, ax1 + tw + 6, ay1 + th + 4], fill=(0, 160, 50))
        draw.text((ax1 + 3, ay1 + 2), a_text, fill=(255, 255, 255), font=label_font)

    def _candidate_overlaps_accepted(bbox_scaled: list[float]) -> bool:
        """Return True if this candidate bbox substantially overlaps any accepted box."""
        for ab in _accepted_scaled:
            if _iou(bbox_scaled, ab) > 0.4:
                return True
            # Also check center-point containment (catches partial overlaps)
            cx = (bbox_scaled[0] + bbox_scaled[2]) / 2
            cy = (bbox_scaled[1] + bbox_scaled[3]) / 2
            if ab[0] <= cx <= ab[2] and ab[1] <= cy <= ab[3]:
                return True
        return False

    annotations: list[dict[str, Any]] = []
    for idx, det in enumerate(detections):
        bbox = det.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox]
        except (TypeError, ValueError):
            continue

        x1 = max(0.0, min(x1 * scale, float(new_w)))
        y1 = max(0.0, min(y1 * scale, float(new_h)))
        x2 = max(0.0, min(x2 * scale, float(new_w)))
        y2 = max(0.0, min(y2 * scale, float(new_h)))
        if x2 <= x1 or y2 <= y1:
            continue

        # Skip candidates that overlap already-accepted boxes
        if _candidate_overlaps_accepted([x1, y1, x2, y2]):
            continue

        new_id = len(annotations) + 1  # renumber after filtering
        label = str(det.get("label") or "").strip()
        score = float(det.get("score") or 0.0)

        color = (0, 180, 255)
        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=3)

        num_text = f"#{new_id}"
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        try:
            tb = draw.textbbox((0, 0), num_text, font=label_font)
            nw = tb[2] - tb[0]
            nh = tb[3] - tb[1]
        except Exception:
            nw = len(num_text) * label_font_size * 0.5
            nh = label_font_size
        nx = cx - nw / 2
        ny = cy - nh / 2
        npad = 3
        draw.rectangle(
            [nx - npad, ny - npad, nx + nw + npad, ny + nh + npad],
            fill=(0, 0, 0),
        )
        draw.text((nx, ny), num_text, fill=(255, 255, 255), font=label_font)

        annotations.append({
            "id": new_id,
            "orig_idx": idx,      # maps back to detections list
            "label": label,
            "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "score": score,
        })

    if not annotations:
        return None, 0, 0

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    block = build_image_content_block(
        buf.getvalue(), provider=global_settings.vlm_provider,
        image_format=global_settings.vlm_image_format,
        default_mime_type="image/jpeg", pil_format="JPEG",
    )
    return block, new_w, new_h


# ======================================================================
# per-target session prompt
# ======================================================================

def _role_meaning(role: str, event_type: str = "") -> str:
    """Short description of what this role means visually."""
    # Event-specific overrides take priority over the generic table below.
    event_overrides: dict[str, dict[str, str]] = {
        "Movement:Transport": {
            "Agent": (
                "the person physically bearing/carrying the transported entity with their own "
                "body (e.g. a porter shouldering goods, a woman holding a child, a person pushing "
                "a cart) — a human acting as the means of transport, not a mechanical vehicle"
            ),
            "Artifact": "the person or object being carried/transported (the load)",
            "Vehicle": "the mechanical conveyance used for transport (car, truck, boat, plane, cart)",
        },
    }
    ev = event_overrides.get(event_type, {})
    if role in ev:
        return ev[role]
    meanings: dict[str, str] = {
        "Agent": "the person or authority performing the action (e.g. police making an arrest)",
        "Person": "the person affected by the event (e.g. person being arrested)",
        "Attacker": "the person or group carrying out an attack",
        "Target": "the person, object, or place being attacked",
        "Victim": "the person who died or was harmed",
        "Entity": "a person or group participating in the event",
        "Police": "police or security forces present",
        "Vehicle": "a vehicle involved in the event",
        "Instrument": "a weapon, tool, or object used in the event",
        "Place": "the location where the event occurs",
        "Giver": "the person providing money",
        "Recipient": "the person receiving money",
        "Money": "cash or financial asset",
        "Artifact": "the object or person being transported",
        "Destination": "the place being transported to",
        "Origin": "the place being transported from",
    }
    return meanings.get(role, f"a {role} role in the event")


# --- Routed object-rule injection --------------------------------------------
_ROLE_SECTION_MAP: dict[str, tuple[str, ...]] = {
    "Agent": ("person",), "Person": ("person",), "Police": ("person",),
    "Entity": ("person",), "Attacker": ("person",),
    "Giver": ("person",), "Recipient": ("person",),
    "Victim": ("covered_body",),
    "Vehicle": ("vehicle",),
    "Target": ("target",),
    "Place": ("structure",),
    "Money": ("money",),
    "Artifact": ("goods", "person"),
}
_ROLE_EVENT_SECTION_MAP: dict[tuple[str, str], tuple[str, ...]] = {
    ("Instrument", "Conflict:Attack"): ("weapon",),
    ("Instrument", "Conflict:Demonstrate"): ("sign",),
    ("Instrument", "Contact:Phone-Write"): ("tool",),
    ("Instrument", "Justice:Arrest-Jail"): ("tool",),
}


def _skill_object_sections(role: str, event_type: str = "") -> tuple[str, ...]:
    r = str(role or "").strip()
    e = str(event_type or "").strip()
    if (r, e) in _ROLE_EVENT_SECTION_MAP:
        return _ROLE_EVENT_SECTION_MAP[(r, e)]
    if r in _ROLE_SECTION_MAP:
        return _ROLE_SECTION_MAP[r]
    if r == "Instrument":
        return ("tool",)
    return ("object",)


def _load_skill_object_rules(object_type: str) -> str:
    from vegas_agent.grounding.sam3_skill import format_skill_block, load_skill_sections
    return format_skill_block(
        f"LEARNED SAM3 PROMPT RULES for a '{object_type}' target "
        "(apply when choosing the SAM3 label / retry_label below)",
        load_skill_sections(section_ids=(f"object.{object_type}",)),
    )


def _build_target_session_prompt(
    *,
    target_id: str,
    target_index: int,
    role: str,
    semantic_label: str,
    target_count: int,
    selected_count: int,
    event_type: str,
    raw_text: str,
    text_arguments: list[dict[str, Any]],
    all_image_args: list[dict[str, Any]],
    global_accepted_boxes: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    history: list[dict[str, Any]],
    round_num: int,
    image_width: int,
    image_height: int,
    visual_referent: str = "",
    image_caption: str = "",
    collective_union: bool = False,
    detection_union_eligible: bool = False,
) -> str:
    # In anchor-union modes, override remaining so LLM isn't limited to target_count=1
    if collective_union or detection_union_eligible:
        remaining = 4  # allow up to 4 anchor boxes
    else:
        remaining = max(0, target_count - selected_count)
    role_desc = _role_meaning(role, event_type)

    all_args_json = json.dumps(
        [{"target_id": f"img_arg_{i}", "role": a.get("role"), "semantic_label": a.get("semantic_label")}
         for i, a in enumerate(all_image_args)],
        ensure_ascii=False,
    )
    text_args_json = json.dumps(
        [{"role": a.get("role"), "text": a.get("text")} for a in text_arguments],
        ensure_ascii=False,
    )

    # Role-specific text evidence: extract spans that match the current role
    role_evidence = [
        a for a in text_arguments
        if str(a.get("role") or "").strip() == role
    ]
    if role_evidence:
        ev_lines = "\n".join(
            f'  "{str(a.get("text") or "").strip()}"'
            + (f'  [span: {a["span"]}]' if a.get("span") else "")
            for a in role_evidence
        )
        text_evidence_line = f"Text evidence for this role ({role}):\n{ev_lines}\n"
    else:
        text_evidence_line = f"Text evidence for this role ({role}): (not mentioned in text)\n"

    # Only list candidates not overlapping accepted boxes (matching blue #N boxes in image)
    _taken_bb_p = [ab["bbox"] for ab in global_accepted_boxes
                   if isinstance(ab.get("bbox"), list) and len(ab["bbox"]) == 4]
    def _c_overlaps_p(bbox: Any) -> bool:
        if not isinstance(bbox, list) or len(bbox) != 4:
            return False
        for tb in _taken_bb_p:
            if _iou(bbox, tb) > 0.4:
                return True
            cx_, cy_ = (bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2
            if tb[0] <= cx_ <= tb[2] and tb[1] <= cy_ <= tb[3]:
                return True
        return False
    _vis = [(d) for d in candidates if not _c_overlaps_p(d.get("bbox"))]
    candidates_json = json.dumps(
        [{"box_number": i + 1, "score": round(float(d.get("score", 0)), 3)}
         for i, d in enumerate(_vis)],
        ensure_ascii=False,
    )
    history_text = _format_target_history(history)
    caption_line = f"Image caption (journalist-provided): {image_caption}\n" if image_caption else ""
    vr_line = f"visual_referent: {visual_referent}\n" if visual_referent else ""
    skill_rules_block = "".join(
        _load_skill_object_rules(section)
        for section in _skill_object_sections(role, event_type)
    )

    if collective_union or detection_union_eligible:
        anchor_count_instruction = (
            "Select 2-4 ANCHOR boxes at the EXTREMES of the region "
            "(leftmost, rightmost, topmost, bottommost). "
            "These will be merged into ONE covering box — do NOT limit yourself to 1."
        )
    else:
        anchor_count_instruction = f"Accept NO MORE than remaining={remaining} boxes total."

    anchor_union_option = (
        '\n  "anchor_union" — SAM3 found many boxes; you judge the group should be ONE\n'
        '                   large box. Select 2-4 ANCHOR boxes at the EXTREMES of the\n'
        '                   group (leftmost, rightmost, topmost, bottommost individuals)\n'
        '                   and the system will MERGE them into ONE covering box.\n'
        '                   Use this only when the group is packed/spread across a region\n'
        '                   where individual boxes would be misleading.\n'
        '                   selected_boxes: the 2-4 anchor numbers, e.g. [2, 9, 21, 30]\n'
    ) if detection_union_eligible else ""

    if collective_union:
        job_block = (
            "Your job: this is ONE collective region (a spread-out group/row/pile of the\n"
            "same thing). A single box rarely covers it all. Instead, select 2-4 ANCHOR\n"
            "boxes at the EXTREMES of the region — e.g. top-left, bottom-left, top-right,\n"
            "bottom-right — so that together they span the full extent. These few boxes\n"
            "will be MERGED into ONE box covering the whole region. 2-3 well-placed\n"
            "anchors are usually enough; you need not box every instance."
        )
    elif detection_union_eligible:
        job_block = (
            "Your job: SAM3 detected MANY candidates for this target. Decide:\n"
            "  A) These individuals are separable → select each correct box (instance mode).\n"
            "  B) They form one continuous / packed group that should be ONE large box\n"
            "     → use decision='anchor_union': select 2-4 ANCHOR boxes at the EXTREMES\n"
            "     (e.g. leftmost, rightmost, topmost, bottommost individual) and the system\n"
            "     will MERGE them into ONE covering box.\n"
            "Choose anchor_union only when the group is physically packed or spread across\n"
            "a region where individual boxes would be misleading."
        )
    else:
        job_block = (
            "Your job: select ALL correct candidates in ONE response.\n"
            "These candidates will NOT be shown again unless SAM3 runs with a different label.\n"
            "Select every box that matches the role NOW — do not save any for later rounds."
        )

    prompt = f"""You are localising ONE image argument with SAM3.

Event type: {event_type}
Raw text: {raw_text}
{caption_line}
Text arguments already extracted:
{text_args_json}

ALL image arguments from Phase A:
{all_args_json}

========================================
CURRENT TARGET
========================================
target_id: {target_id}
role: {role}
role meaning: {role_desc}
semantic_label: {semantic_label}
{vr_line}{text_evidence_line}target_count: {target_count}  (how many distinct entities to find)
selected_count: {selected_count}  (already accepted — shown as ✓N green boxes in image)
remaining: {remaining}
========================================
{skill_rules_block}
Image: {image_width}x{image_height} pixels
GREEN boxes (✓N) = already accepted FOR THIS TARGET — do NOT re-select them.
BLUE boxes (#N) = new SAM3 candidates to evaluate now.
(A blue box may overlap an object that belongs to another role — that is fine;
 judge each blue box only against THIS target's role.)

Candidate boxes (blue, #N):
{candidates_json if candidates else "(none — no SAM3 detections this round)"}

History for this target:
{history_text}

Round {round_num}/{_MAX_ROUNDS}.

SELECTION CRITERION:
- Use the full event context (event_type, raw_text, role meaning) to decide.
- "semantic_label" / SAM3 label is for detection only — not for selection.
- For Agent/Attacker/Police: select person(s) performing the action.
- For Person/Victim/Entity: select person(s) affected by or participating in the event.
- For Vehicle/Instrument/Place: select according to event context.

VISIBILITY RULE — only accept a box if:
- The target occupies a substantial portion of the box (clearly identifiable).
- You can tell it matches the role from visual appearance.
- Do NOT accept edge/partial crops where only a tiny fragment of the target appears.

{job_block}

DECISION:

  "accept"       — Select boxes that match this role.
                   {anchor_count_instruction}
                   selected_boxes: all correct box numbers at once, e.g. [1,2,4,6,7].
                   retry_label controls what happens next:
                     ""        → run SAM3 again with same label for remaining slots
                     "done"    → stop immediately (no more SAM3 needed)
                     "X"       → run SAM3 again with label "X"

  "give_up"      — Current candidates are all wrong or empty; nothing to accept.
                   retry_label controls what happens next:
                     ""        → stop entirely (entity not visible at all)
                     "done"    → stop entirely
                     "X"       → run SAM3 with label "X" instead
{anchor_union_option}
RULES:
- selected_boxes numbers refer to BLUE (#N) boxes only. Green (✓N) = already accepted.
- Do NOT select a box that is clearly only a partial fragment of the target.
- Do NOT re-select a blue box that looks like any green box.
- Use text_evidence to disambiguate similar candidates.

Return strict JSON only:
{{
  "target_id": "{target_id}",
  "decision": "accept",
  "selected_boxes": [1],
  "retry_label": "",
  "reason": "brief explanation"
}}
"""
    return prompt


def _format_target_history(history: list[dict[str, Any]]) -> str:
    if not history:
        return "(first round)"
    lines = []
    for h in history:
        lines.append(
            f"  Round {h['round']}: decision={h.get('decision')} "
            f"query_label={h.get('query_label','')} "
            f"candidates={h.get('candidate_count',0)} "
            f"selected={h.get('selected_boxes',[])} "
            f"reason={h.get('reason','')}"
        )
    return "\n".join(lines)


# ======================================================================
# per-target session
# ======================================================================

def _run_target_session(
    *,
    target_index: int,
    role: str,
    semantic_label: str,
    target_count: int,
    event_type: str,
    raw_text: str,
    text_arguments: list[dict[str, Any]],
    all_image_args: list[dict[str, Any]],
    raw_image: Any,
    image_bytes: bytes,
    image_block: dict[str, Any],
    img_w: int,
    img_h: int,
    llm: Any,
    sam3_client: Any,
    threshold: float,
    compressed_size: int,
    global_accepted_boxes: list[dict[str, Any]],
    target_id: str = "",
    prompt_plan: dict[str, Any] | None = None,
    use_visual_grounding_plan: bool = False,
    grounding_type: str = "",
    target_count_mode: str = "",
    visual_referent: str = "",
    image_caption: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run grounding for a single target image argument.

    Returns (my_accepted_boxes, session_log, prompt_meta).
    """
    target_id = target_id or f"img_arg_{target_index}"
    my_boxes: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    session_log: list[dict[str, Any]] = []

    # collective_region + opt-in flag: the LLM picks a few anchor boxes at the
    # region's extremes and we union them into ONE box covering the whole spread.
    _collective_union = (
        target_count_mode == "collective_region"
        and bool(getattr(global_settings, "collective_anchor_union", False))
    )

    # ---- round 0: SAM3 detect with the prompt plan or fallback label ----
    _all_prompts = _get_sam3_prompts_for_target(
        role, semantic_label,
        prompt_plan=prompt_plan,
        use_visual_grounding_plan=use_visual_grounding_plan,
        visual_referent=visual_referent,
    )
    tried_prompts: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    query_label = _all_prompts[0] if _all_prompts else "object"

    for prompt in _all_prompts:
        with _SAM3_DETECT_LOCK:
            dets = _sam3_detect_and_filter(
                sam3_client, image_bytes, prompt, threshold,
                global_accepted_boxes, target_id,
            )

        if not dets:
            tried_prompts.append({
                "prompt": prompt,
                "status": "no_detection",
                "num_detections": 0,
            })
            continue

        # Use detector candidates directly; no separate verifier is part of the
        # current VEGAS grounding path.
        tried_prompts.append({
            "prompt": prompt,
            "status": "detected",
            "num_detections": len(dets),
        })
        query_label = prompt
        candidates = dets
        break

    prompt_used = query_label

    # Detection-triggered union: when SAM3 finds >= threshold candidates and
    # collective_anchor_union is not already active, offer LLM the anchor_union option.
    _du_threshold = int(getattr(global_settings, "detection_union_threshold", 15) or 15)
    _detection_union = (
        len(candidates) >= _du_threshold
        and not _collective_union
    )

    session_log.append({
        "target_id": target_id, "target_index": target_index,
        "role": role, "semantic_label": semantic_label,
        "round": 0, "decision": "auto_propose",
        "query_label": query_label, "candidate_count": len(candidates),
        "candidate_boxes": [
            {"box_id": i + 1, "bbox": c.get("bbox"), "score": c.get("score")}
            for i, c in enumerate(candidates)
        ],
        "tried_prompts": tried_prompts,
        "prompt_used": prompt_used,
        "detection_union_eligible": _detection_union,
    })

    # ---- candidate overlap dedup for person-like targets ----
    _person_roles = {"Agent", "Police", "Person", "Detainee", "Entity"}
    _person_words = {"person", "man", "woman", "officer", "soldier", "police", "people"}
    _is_person_target = (
        role in _person_roles
        or any(w in prompt_used.lower() for w in _person_words)
    )
    if _is_person_target and len(candidates) >= 2 and target_count_mode != "collective_region":
        _dedupe_overlapping_candidates(
            candidates, prompt_used, role,
        )

    for round_num in range(1, _MAX_ROUNDS + 1):
        selected_count = len(my_boxes)
        if selected_count >= target_count:
            break

        # Build prompt
        prompt = _build_target_session_prompt(
            target_id=target_id, target_index=target_index,
            role=role, semantic_label=semantic_label,
            target_count=target_count, selected_count=selected_count,
            event_type=event_type, raw_text=raw_text,
            text_arguments=text_arguments, all_image_args=all_image_args,
            # Same-target scope only (see annotated-image note above).
            global_accepted_boxes=my_boxes,
            candidates=candidates, history=history,
            round_num=round_num, image_width=img_w, image_height=img_h,
            visual_referent=visual_referent,
            image_caption=image_caption,
            collective_union=_collective_union,
            detection_union_eligible=_detection_union,
        )

        # Build content: annotated image with candidates + accepted boxes
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        ann_dets = [
            {"bbox": c["bbox"], "label": "", "score": c.get("score", 0)}
            for c in candidates
        ]
        ann_block, _, _ = _build_annotated_round_image(
            raw_image, ann_dets,
            # Scope green/filter to THIS target only. Cross-role boxes
            # legitimately overlap (boat contains crowd contains people),
            # so they must never filter out this target's candidates.
            accepted_boxes=my_boxes,
            compressed_size=compressed_size, round_num=round_num,
        )
        if ann_block is not None:
            content.append(ann_block)
        elif image_block is not None:
            content.append(image_block)

        # LLM call
        try:
            response = llm.invoke([HumanMessage(content=content)])
            raw_response = _msg_text(response)
        except Exception as exc:
            logger.warning("Target %s round %d: LLM failed: %s", target_id, round_num, exc)
            session_log.append({
                "round": round_num,
                "prompt_text": prompt,
                "error": f"LLM failed: {exc}",
            })
            break

        payload = extract_json_object(raw_response)
        if not isinstance(payload, Mapping):
            logger.warning("Target %s round %d: no JSON", target_id, round_num)
            session_log.append({
                "round": round_num,
                "prompt_text": prompt,
                "llm_response": raw_response,
                "error": "no_json",
            })
            continue

        decision = str(payload.get("decision") or "").strip().lower()
        reason = str(payload.get("reason") or "").strip()
        selected_boxes: list[int] = []
        raw_selected = payload.get("selected_boxes")
        if isinstance(raw_selected, list):
            for v in raw_selected:
                try:
                    selected_boxes.append(int(v))
                except (TypeError, ValueError):
                    pass
        retry_label = str(payload.get("retry_label") or "").strip()

        history.append({
            "round": round_num, "decision": decision,
            "query_label": query_label, "candidate_count": len(candidates),
            "selected_boxes": selected_boxes, "reason": reason,
        })

        # Retain decision context without embedding image bytes or data URLs.
        session_log.append({
            "round": round_num,
            "decision": decision,
            "query_label": query_label,
            "candidate_count": len(candidates),
            "candidate_boxes": [
                {"box_id": i + 1, "bbox": c.get("bbox"), "score": c.get("score")}
                for i, c in enumerate(candidates)
            ],
            "selected_boxes": selected_boxes,
            "retry_label": retry_label,
            "reason": reason,
            "prompt_text": prompt,
            "llm_response": raw_response,
        })

        if decision == "accept":
            # Build a mapping from displayed box_number → candidates index,
            # filtering out candidates that overlap THIS target's accepted boxes
            # (must mirror the image builder, which now uses my_boxes only —
            # cross-role overlaps would otherwise drop legitimate candidates).
            _taken_bboxes = [ab["bbox"] for ab in my_boxes
                             if isinstance(ab.get("bbox"), list) and len(ab["bbox"]) == 4]
            def _overlaps_accepted(bbox: list[float]) -> bool:
                for tb in _taken_bboxes:
                    if _iou(bbox, tb) > 0.4:
                        return True
                    cx, cy = (bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2
                    if tb[0] <= cx <= tb[2] and tb[1] <= cy <= tb[3]:
                        return True
                return False

            visible_map: dict[int, int] = {}  # displayed_number → candidates index
            display_num = 1
            for ci, cand in enumerate(candidates):
                cb = cand.get("bbox")
                if not isinstance(cb, list) or len(cb) != 4:
                    continue
                if _overlaps_accepted(cb):
                    continue
                visible_map[display_num] = ci
                display_num += 1

            if _collective_union:
                # Union the selected anchor boxes into ONE region box.
                sel_bboxes: list[list[float]] = []
                sel_scores: list[float] = []
                for box_num in selected_boxes:
                    ci = visible_map.get(box_num)
                    if ci is None or ci >= len(candidates):
                        continue
                    cb = candidates[ci].get("bbox")
                    if isinstance(cb, list) and len(cb) == 4:
                        sel_bboxes.append(cb)
                        sel_scores.append(float(candidates[ci].get("score") or 0.0))
                ub = _union_bbox(sel_bboxes)
                if ub is not None:
                    ub_entry = {
                        "target_id": target_id, "target_index": target_index,
                        "role": role, "semantic_label": semantic_label,
                        "bbox": ub, "score": max(sel_scores) if sel_scores else 0.0,
                        "query_label": query_label, "box_id": "union",
                        "anchor_count": len(sel_bboxes),
                    }
                    my_boxes = [ub_entry]
                    global_accepted_boxes.append(ub_entry)
                session_log.append({
                    "round": round_num, "decision": "accept_collective_union",
                    "selected_boxes": selected_boxes,
                    "anchor_count": len(sel_bboxes),
                    "union_bbox": ub, "reason": reason,
                })
                break

            for box_num in selected_boxes:
                ci = visible_map.get(box_num)
                if ci is None or ci >= len(candidates):
                    continue
                chosen = candidates[ci]
                box = chosen["bbox"]
                if not isinstance(box, list) or len(box) != 4:
                    continue
                if len(my_boxes) >= target_count:
                    break
                # Dedup against THIS target's own boxes only; a different role
                # may legitimately accept the same object's box.
                if any(_boxes_same(box, ab["bbox"]) for ab in my_boxes):
                    history[-1]["skipped_dup"] = history[-1].get("skipped_dup", 0) + 1
                    continue
                ab_entry = {
                    "target_id": target_id, "target_index": target_index,
                    "role": role, "semantic_label": semantic_label,
                    "bbox": box, "score": chosen.get("score", 0.0),
                    "query_label": query_label, "box_id": box_num,
                }
                my_boxes.append(ab_entry)
                global_accepted_boxes.append(ab_entry)

            _rl = retry_label.strip()
            _done_signal = (_rl.lower() == "done")
            session_log.append({
                "round": round_num, "decision": "accept",
                "selected_boxes": selected_boxes,
                "accepted_count": len(my_boxes),
                "done_signal": _done_signal,
                "reason": reason,
            })
            if _done_signal:
                break
            # Continue: new SAM3 call with same or updated label
            if _rl and not _done_signal:
                _abstract_hits = _contains_abstract_term(_rl.lower())
                _bare = len(_rl.split()) <= 2 and bool(_abstract_hits)
                query_label = _simple_sam3_label(role, _rl, is_retry=True) if _bare else _rl
            if len(my_boxes) < target_count:
                with _SAM3_DETECT_LOCK:
                    candidates = _sam3_detect_and_filter(
                        sam3_client, image_bytes, query_label, threshold,
                        global_accepted_boxes, target_id,
                    )

        elif decision == "anchor_union" and _detection_union:
            # Detection-triggered anchor union: LLM selected corner boxes;
            # union them into ONE covering box (same logic as collective_union).
            _visible_map_du: dict[int, int] = {}
            _dn = 1
            _taken_bb_du = [ab["bbox"] for ab in my_boxes
                            if isinstance(ab.get("bbox"), list) and len(ab["bbox"]) == 4]
            for _ci, _cand in enumerate(candidates):
                _cb = _cand.get("bbox")
                if not isinstance(_cb, list) or len(_cb) != 4:
                    continue
                _dup = False
                for _tb in _taken_bb_du:
                    if _iou(_cb, _tb) > 0.4:
                        _dup = True
                        break
                if not _dup:
                    _visible_map_du[_dn] = _ci
                    _dn += 1
            sel_bboxes_du: list[list[float]] = []
            sel_scores_du: list[float] = []
            for box_num in selected_boxes:
                ci = _visible_map_du.get(box_num)
                if ci is None or ci >= len(candidates):
                    continue
                cb = candidates[ci].get("bbox")
                if isinstance(cb, list) and len(cb) == 4:
                    sel_bboxes_du.append(cb)
                    sel_scores_du.append(float(candidates[ci].get("score") or 0.0))
            ub_du = _union_bbox(sel_bboxes_du)
            if ub_du is not None:
                ub_entry_du = {
                    "target_id": target_id, "target_index": target_index,
                    "role": role, "semantic_label": semantic_label,
                    "bbox": ub_du, "score": max(sel_scores_du) if sel_scores_du else 0.0,
                    "query_label": query_label, "box_id": "detection_union",
                    "anchor_count": len(sel_bboxes_du),
                }
                my_boxes = [ub_entry_du]
                global_accepted_boxes.append(ub_entry_du)
            session_log.append({
                "round": round_num, "decision": "accept_detection_union",
                "selected_boxes": selected_boxes,
                "anchor_count": len(sel_bboxes_du),
                "union_bbox": ub_du, "reason": reason,
            })
            break

        elif decision == "give_up":
            _rl = retry_label.strip()
            _done_signal = not _rl or _rl.lower() == "done"
            if _done_signal:
                session_log.append({
                    "round": round_num, "decision": "give_up",
                    "reason": reason,
                })
                break
            # Non-empty non-done label: try SAM3 with new label
            _abstract_hits = _contains_abstract_term(_rl.lower())
            _bare = len(_rl.split()) <= 2 and bool(_abstract_hits)
            query_label = _simple_sam3_label(role, _rl, is_retry=True) if _bare else _rl
            with _SAM3_DETECT_LOCK:
                candidates = _sam3_detect_and_filter(
                    sam3_client, image_bytes, query_label, threshold,
                    global_accepted_boxes, target_id,
                )
            session_log.append({
                "round": round_num, "decision": "give_up_retry",
                "query_label": query_label, "candidate_count": len(candidates),
                "reason": reason,
            })

    prompt_meta: dict[str, Any] = {
        "prompt_used": prompt_used,
        "tried_prompts": tried_prompts,
    }
    return my_boxes, session_log, prompt_meta


def _sam3_detect_and_filter(
    sam3_client: Any,
    image_bytes: bytes,
    label: str,
    threshold: float,
    global_accepted_boxes: list[dict[str, Any]],
    target_id: str,
) -> list[dict[str, Any]]:
    """Run SAM3 and filter out already-accepted boxes."""
    try:
        dets = sam3_client.detect(image_bytes, label, threshold=threshold)
    except Exception as exc:
        logger.warning("SAM3 detect '%s': %s", label, exc)
        return []
    if not dets:
        return []
    # Filter out boxes already accepted FOR THIS TARGET (re-call dedup).
    # Cross-role accepted boxes are kept: different roles may point to the
    # same object, so they must not be removed from this target's detections.
    taken = [ab["bbox"] for ab in global_accepted_boxes
             if ab.get("target_id") == target_id
             and isinstance(ab.get("bbox"), list) and len(ab["bbox"]) == 4]
    return [d for d in dets
            if isinstance(d, Mapping) and d.get("bbox")
            and not any(_boxes_same(d["bbox"], tb) for tb in taken)]


# ======================================================================
# entry point
# ======================================================================

def _unresolved_results(
    image_arguments: list[dict[str, Any]],
    *,
    status: str = "unresolved",
) -> list[DetectionResult]:
    return [
        {
            "role": str(a.get("role") or "").strip(),
            "label": str(a.get("semantic_label") or a.get("label") or ""),
            "detector_label": "",
            "bbox": None,
            "score": None,
            "detection_status": status,
            "source_image_argument_index": idx,
            "backend": "sam3_interactive",
        }
        for idx, a in enumerate(image_arguments)
        if isinstance(a, Mapping)
    ]


def interactive_sam3_grounding(
    *,
    raw_image: Any,
    image_arguments: list[dict[str, Any]],
    llm: Any,
    compressed_size: int = 1000,
    event_type: str = "",
    raw_text: str = "",
    text_arguments: list[dict[str, Any]] | None = None,
    image_caption: str = "",
) -> list[DetectionResult]:
    """Run per-target SAM3 grounding sessions.

    Each image_argument gets its own grounding session. LLM focuses on
    one target at a time. Accepted boxes are globally deduplicated.

    Returns detection results only.
    """
    image_block, img_w, img_h = _load_image_block(raw_image)
    if image_block is None:
        logger.warning("SAM3 grounding: cannot load image")
        return _unresolved_results(image_arguments, status="not_found")

    try:
        sam3_client = _get_sam3_client()
    except Exception as exc:
        logger.warning("SAM3 grounding: cannot create client: %s", exc)
        return _unresolved_results(image_arguments)

    threshold = _sam3_threshold()
    image_bytes = _image_to_bytes(raw_image)
    text_args = list(text_arguments) if isinstance(text_arguments, list) else []

    # Prepare targets from Phase A image_arguments
    targets: list[dict[str, Any]] = []
    for idx, a in enumerate(image_arguments):
        if not isinstance(a, Mapping):
            continue
        sem = str(a.get("semantic_label") or a.get("label") or "").strip()
        if not sem:
            continue
        targets.append({
            "target_index": idx,
            "target_id": f"img_arg_{idx}",
            "role": str(a.get("role") or "").strip(),
            "semantic_label": sem,
            "target_count": int(a.get("target_count") or 1),
            "prompt_plan": a.get("prompt_plan") if isinstance(a.get("prompt_plan"), dict) else None,
            "grounding_type": str(a.get("grounding_type") or "").strip(),
            "target_count_mode": str(a.get("target_count_mode") or "").strip(),
            "visual_referent": str(a.get("visual_referent") or "").strip(),
        })

    # Crowd-first ordering: process "crowd" targets before "person" targets
    # so crowd boxes are claimed first and not stolen by individual persons.
    def _target_priority(tgt: dict[str, Any]) -> int:
        label = str(tgt.get("semantic_label") or "").strip().lower()
        if "crowd" in label:
            return 0  # highest priority
        if "person" in label:
            return 1  # after crowd
        return 2  # vehicles, objects, etc. last

    targets.sort(key=_target_priority)

    global_accepted_boxes: list[dict[str, Any]] = []
    all_detection_results: list[DetectionResult] = []
    for tgt in targets:
        my_boxes, session_log, prompt_meta = _run_target_session(
            target_index=tgt["target_index"],
            role=tgt["role"],
            semantic_label=tgt["semantic_label"],
            target_count=tgt["target_count"],
            event_type=event_type,
            raw_text=raw_text,
            text_arguments=text_args,
            all_image_args=image_arguments,
            raw_image=raw_image,
            image_bytes=image_bytes,
            image_block=image_block,
            img_w=img_w,
            img_h=img_h,
            llm=llm,
            sam3_client=sam3_client,
            threshold=threshold,
            compressed_size=compressed_size,
            global_accepted_boxes=global_accepted_boxes,
            target_id=tgt["target_id"],
            prompt_plan=tgt.get("prompt_plan"),
            use_visual_grounding_plan=True,
            grounding_type=tgt.get("grounding_type", ""),
            target_count_mode=tgt.get("target_count_mode", ""),
            visual_referent=tgt.get("visual_referent", ""),
            image_caption=image_caption,
        )

        # Build detection results for this target
        coordinate_context = build_image_coordinate_context(
            raw_image, compressed_size,
            resize_mode=str(getattr(global_settings, "image_resize_mode", "long_side") or "long_side"),
        )
        raw_size = size_to_list(coordinate_context.get("raw_image_size"))

        _is_partial = 0 < len(my_boxes) < tgt["target_count"]
        if my_boxes:
            for i, ab in enumerate(my_boxes):
                bbox = ab["bbox"]
                original = normalize_bbox(bbox)
                bbox_out = clip_bbox_to_size(original, raw_size[0], raw_size[1]) if raw_size and original else original
                all_detection_results.append({
                    "role": tgt["role"],
                    "label": ab["semantic_label"],
                    "detector_label": ab["query_label"],
                    "bbox": bbox_out,
                    "score": ab["score"],
                    "detection_status": "found",
                    "source_image_argument_index": tgt["target_index"],
                    "annotation_id": len(all_detection_results) + 1,
                    "backend": "sam3_interactive",
                    "bbox_coordinate_system": RAW_IMAGE_COORDINATE_SYSTEM,
                    "compressed_image_size": raw_size if raw_size else [1000, 1000],
                    "image_resize_mode": str(coordinate_context.get("resize_mode") or ""),
                    "bbox_original": original,
                    "bbox_original_coordinate_system": RAW_IMAGE_COORDINATE_SYSTEM,
                    "bbox_mapped_to_compressed": False,
                    "raw_image_size": raw_size,
                    "target_id": tgt["target_id"],
                    "prompt_used": prompt_meta.get("prompt_used", ""),
                    "tried_prompts": prompt_meta.get("tried_prompts", []),
                    "partial_accept": _is_partial,
                    "partial_found": len(my_boxes) if _is_partial else None,
                    "partial_target_count": tgt["target_count"] if _is_partial else None,
                })
        else:
            # Determine unresolved reason
            last_decision = ""
            if session_log:
                last_entry = session_log[-1]
                last_decision = last_entry.get("decision", "")
                if "error" in last_entry:
                    unresolved_reason = "sam3_error"
                elif last_decision == "give_up":
                    unresolved_reason = "llm_gave_up"
                elif not any(s.get("decision") == "auto_propose" and s.get("candidate_count", 0) > 0 for s in session_log):
                    unresolved_reason = "sam3_empty"
                else:
                    unresolved_reason = "llm_no_accept"
            else:
                unresolved_reason = "no_proposal"

            all_detection_results.append({
                "role": tgt["role"],
                "label": tgt["semantic_label"],
                "detector_label": "",
                "bbox": None,
                "score": None,
                "detection_status": "unresolved",
                "source_image_argument_index": tgt["target_index"],
                "backend": "sam3_interactive",
                "unresolved_reason": unresolved_reason,
                "target_id": tgt["target_id"],
                "prompt_used": prompt_meta.get("prompt_used", ""),
                "tried_prompts": prompt_meta.get("tried_prompts", []),
            })

    return all_detection_results
