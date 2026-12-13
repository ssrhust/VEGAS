"""VEGAS event-schema stage: select the event hypothesis for the document.

The selected type supplies the ontology-constrained role schema used by STAE.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Mapping

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from vegas_agent.observability import log_node_event
from vegas_agent.ontology import (
    format_full_ontology_for_prompt,
    get_supported_event_types,
)
from vegas_agent.runtime_config import settings
from vegas_agent.trace_utils import merge_stage_outputs
from vegas_agent.utils.image_caption import get_image_caption
from vegas_agent.vlm_messages import build_image_content_block

logger = logging.getLogger(__name__)

_llm: ChatOpenAI | None = None


def _get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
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
        _llm = ChatOpenAI(**kwargs)
    return _llm


def _msg_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content)


def _build_image_content_block(raw_image: Any) -> dict[str, Any] | None:
    return build_image_content_block(
        raw_image,
        provider=settings.vlm_provider,
        image_format=settings.vlm_image_format,
        default_mime_type="image/png",
        pil_format="PNG",
    )


def _build_stage_message(prompt: str, *, raw_image: Any = None) -> HumanMessage:
    image_block = _build_image_content_block(raw_image)
    if image_block is None:
        return HumanMessage(content=prompt)
    return HumanMessage(content=[{"type": "text", "text": prompt}, image_block])


def _invoke_stage(
    *,
    stage: str,
    prompt: str,
    input_summary: Mapping[str, Any],
    raw_image: Any = None,
    llm_getter: Any = None,
) -> dict[str, Any]:
    getter = llm_getter or _get_llm
    out = getter().invoke([_build_stage_message(prompt, raw_image=raw_image)])
    raw = _msg_text(out.content)
    from vegas_agent.schemas import extract_json_object

    parsed = extract_json_object(raw)
    if parsed is None:
        raise ValueError("stage output is not valid JSON")
    return parsed


def _stage_a_select_event_type(
    raw_text: str,
    evidence_items: list[Any],
    raw_image: Any = None,
    *,
    llm_getter: Any = None,
    use_raw_image: bool | None = None,
) -> Any:
    allowed_event_types = get_supported_event_types()
    ontology_block = format_full_ontology_for_prompt()
    has_text = bool(str(raw_text or "").strip())
    head = (
        "Stage A uses the closed event ontology.\n"
        "Choose exactly one supported ontology event_type from the closed set.\n"
    )
    schema_label = "<one of the allowed labels>"
    if has_text:
        trigger_clause = (
            "Also identify the event trigger: the single word or short phrase in raw_text that most directly expresses the chosen event; copy it verbatim from raw_text. "
            + "Use null only if no token expresses the event.\n"
        )
        schema_clause = (
            f'Return ONLY JSON: {{"event_type": "{schema_label}", '
            '"trigger": {"text": "<verbatim trigger from raw_text>", "span": null} | null}\n\n'
        )
    else:
        # No text (e.g. image-only): there is no trigger; do not ask for or echo raw_text.
        trigger_clause = ""
        schema_clause = f'Return ONLY JSON: {{"event_type": "{schema_label}"}}\n\n'
    selection_rule = head + trigger_clause + schema_clause
    use_stage_raw_image = settings.extraction_stage_a_use_raw_image if use_raw_image is None else bool(use_raw_image)
    image_caption = get_image_caption(raw_image)
    caption_block = ""
    if image_caption:
        caption_block = (
            "Image caption (journalist-provided description of the photo):\n"
            f"{image_caption}\n\n"
        )
    if has_text:
        joint_block = (
            "The text and the image describe the same event.\n"
            "Use raw_text and the image as JOINT, paired evidence describing the SAME event; neither is merely auxiliary.\n"
            "- Choose the single event_type that the text and the image TOGETHER identify as that one shared event, "
            "i.e. the type most relevant to both modalities jointly. A type that fits only the text or only the image "
            "does not capture the shared event and should not be chosen.\n"
            "- Use event definitions and trigger hints to choose the best matching event type.\n"
            "- Choose the single main event, not a participant identity, object, place, title, or general topic.\n"
            "- The trigger and event_type must refer to the same event.\n"
            "- Do not invent new labels or open-set variants.\n"
            f"- raw_image direct vision is {'enabled' if use_stage_raw_image else 'disabled'} for this stage.\n"
            "- Identify the MAIN event centrally expressed by the paired text and image, not a secondary action mentioned in passing.\n"
            '  Example: "someone was held being transported to jail" → Justice:Arrest-Jail\n'
            '           (the person is UNDER ARREST during transport; the core event is the arrest)\n'
            '  Example: "the arrested suspect was taken to prison" → Movement:Transport\n'
            '           (the arrest is already complete; the core event is the transportation)\n'
        )
        input_echo = (
            f'{{"raw_text": {json.dumps(raw_text, ensure_ascii=False)}, '
            f'"evidence": {json.dumps(evidence_items, ensure_ascii=False)}}}'
        )
    else:
        joint_block = (
            "There is no text for this input; judge the event_type from the image (and its caption) alone.\n"
            "- The chosen event_type must be consistent with the visual evidence; if a candidate type "
            "contradicts what the image shows, it is WRONG.\n"
            "- Use event definitions to choose the best matching event type.\n"
            "- Choose the single main event depicted, not a participant identity, object, place, or general topic.\n"
            "- Do not invent new labels or open-set variants.\n"
            f"- raw_image direct vision is {'enabled' if use_stage_raw_image else 'disabled'} for this stage.\n"
        )
        input_echo = f'{{"evidence": {json.dumps(evidence_items, ensure_ascii=False)}}}'
    prompt = (
        "Stage A: event type selection.\n"
        "Classify the input using the closed event ontology.\n"
        f"{selection_rule}"
        "Supported ontology event types:\n"
        f"{json.dumps(allowed_event_types, ensure_ascii=False)}\n\n"
        "Ontology semantics:\n"
        f"{ontology_block}\n\n"
        f"{caption_block}"
        f"{joint_block}"
        f"{input_echo}"
    )
    parsed = _invoke_stage(
        stage="candidate_typing_stage_a",
        prompt=prompt,
        input_summary={
            "event_type_mode": "closed_set",
            "raw_text": raw_text,
            "image_caption": image_caption[:200] if image_caption else "",
            "evidence_count": len(evidence_items),
        },
        raw_image=raw_image if use_stage_raw_image else None,
        llm_getter=llm_getter,
    )
    event_type = str(parsed.get("event_type") or "").strip()
    if event_type not in allowed_event_types:
        raise ValueError("unsupported event_type")
    return event_type, parsed



def candidate_typing(state: Mapping[str, Any]) -> dict[str, Any]:
    started_at = time.perf_counter()
    raw_text = str(state.get("text") or "")
    raw_image = state.get("raw_image")
    evidence_items = list(state.get("evidence")) if isinstance(state.get("evidence"), list) else []
    event_type_mode = "closed_set"
    stage_decisions = dict(state.get("stage_decisions")) if isinstance(state.get("stage_decisions"), dict) else {}

    import time as _time
    _MAX_STAGE_A_ATTEMPTS = 2
    _last_exc: Exception | None = None
    selected_trigger: dict[str, Any] | None = None
    for _attempt in range(_MAX_STAGE_A_ATTEMPTS):
        try:
            selected_event_type, parsed_output = _stage_a_select_event_type(
                raw_text=raw_text,
                evidence_items=evidence_items,
                raw_image=raw_image,
            )
            _trig = parsed_output.get("trigger") if isinstance(parsed_output, dict) else None
            selected_trigger = _trig if isinstance(_trig, dict) and str(_trig.get("text") or "").strip() else None
            _last_exc = None
            break
        except Exception as _exc:
            _last_exc = _exc
            logger.warning(
                "candidate_typing Stage A attempt %d/%d failed: %s",
                _attempt + 1, _MAX_STAGE_A_ATTEMPTS, _exc,
            )
            if _attempt + 1 < _MAX_STAGE_A_ATTEMPTS:
                _time.sleep(2)
    try:
        if _last_exc is not None:
            raise _last_exc
        selected_event_type_for_state = selected_event_type
        selection_strategy = "llm_stage_a"
        _no_event = str(selected_event_type or "").strip().lower() in ("unsupported", "none", "", "null", "no_event")
        candidate_event_types = [{"label": selected_event_type, "source": "llm_stage_a", "score": 1.0, "status": "selected", "support_ids": []}] if (not _no_event and selected_event_type) else []
        stage_decisions["candidate_typing"] = {
            "mode": event_type_mode,
            "selected_event_type": selected_event_type_for_state,
            "selection_strategy": selection_strategy,
        }
        result = {
            "candidate_event_types": candidate_event_types,
            "selected_event_type": selected_event_type_for_state,
            "trigger": selected_trigger,
            "stage_decisions": stage_decisions,
        }
        result["stage_outputs"] = merge_stage_outputs(
            state,
            {
                "candidate_typing": {
                    "selected_event_type": selected_event_type_for_state,
                    "event_type_mode": event_type_mode,
                    "candidate_event_types": candidate_event_types,
                }
            },
        )
        log_node_event(
            "candidate_typing",
            state,
            started_at,
            True,
            selected_event_type=selected_event_type,
            candidate_count=len(candidate_event_types),
        )
        return result
    except Exception as exc:
        logger.error(
            "candidate_typing Stage A failed after %d attempts: %s",
            _MAX_STAGE_A_ATTEMPTS, exc, exc_info=True,
        )
        fallback_selected = ""
        fallback_candidates: list[dict[str, Any]] = []
        stage_decisions["candidate_typing"] = {
            "mode": event_type_mode,
            "selected_event_type": fallback_selected,
            "selection_strategy": "error_fallback",
            "fallback": True,
            "error": str(exc),
        }
        result = {
            "candidate_event_types": fallback_candidates,
            "selected_event_type": fallback_selected,
            "stage_decisions": stage_decisions,
            "stage_outputs": merge_stage_outputs(
                state,
                {
                    "candidate_typing": {
                        "selected_event_type": fallback_selected,
                        "event_type_mode": event_type_mode,
                        "candidate_event_types": fallback_candidates,
                        "fallback": True,
                    }
                },
            ),
        }
        log_node_event("candidate_typing", state, started_at, False, error=str(exc), selected_event_type=fallback_selected)
        return result


run = candidate_typing
