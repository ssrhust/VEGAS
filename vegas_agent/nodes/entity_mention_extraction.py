"""Construct typed entity candidates from the input text.

The first online stage identifies exact word spans and coarse entity types.
Those typed candidates are the schema context consumed by event typing and
role extraction; character offsets are preserved for downstream alignment.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Mapping

from langchain_core.messages import HumanMessage

from vegas_agent.observability import log_node_event
from vegas_agent.schemas import extract_json_object
from .llm import get_llm as _get_llm

logger = logging.getLogger(__name__)

_ENTITY_TYPES = ["PER", "ORG", "GPE", "LOC", "FAC", "VEH", "WEA", "VALUE"]
_ENTITY_TYPES_SET = frozenset(_ENTITY_TYPES)
_WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\w\s]", re.UNICODE)


def _word_level_tokens(state: Mapping[str, Any], text: str) -> list[dict[str, Any]]:
    words = state.get("words")
    if isinstance(words, list) and words:
        tokens = []
        cursor = 0
        for i, word_value in enumerate(words):
            word = str(word_value)
            start = text.find(word, cursor)
            if start < 0:
                start = cursor
            end = start + len(word)
            tokens.append({"id": i, "text": word, "char_start": start, "char_end": end})
            cursor = end
        return tokens
    return [
        {
            "id": i,
            "text": match.group(0),
            "char_start": match.start(),
            "char_end": match.end(),
        }
        for i, match in enumerate(_WORD_TOKEN_PATTERN.finditer(str(text or "")))
    ]


def _msg_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(item.get("text") or "") for item in content if isinstance(item, Mapping))
    return str(content)


def _build_prompt(raw_text: str, words: list[str]) -> str:
    return f"""You extract entity mentions from one sentence or caption.

Input fields:
- text: the original text.
- words: the authoritative word list used for all indices.

Allowed entity types:
PER = named people and human roles or groups.
ORG = organizations, institutions, agencies, companies, parties, and organized groups.
GPE = countries, cities, states, provinces, and other geopolitical entities.
LOC = named places and contextual geographic locations that are not GPEs.
FAC = generic physical facilities or infrastructure.
VEH = vehicles and transport objects.
WEA = weapons, ammunition, explosives, and weapon systems.
VALUE = a monetary expression containing both an amount and a currency.

Rules:
1. Return only entities explicitly expressed in the input. Do not infer entities.
2. Use token indices from words. start is inclusive and end is exclusive.
   The span must exactly reconstruct words[start:end].
3. Extract proper names as one complete span. Do not split a person's name,
   organization name, or place name into component tokens.
4. Extract common-noun entity heads when they refer to people, organizations,
   places, vehicles, weapons, facilities, or monetary values. A nested proper name
   may be emitted separately when it is itself an entity.
5. A title before a person's name is normally excluded from the person span;
   a title without a following name is a PER mention. Religious titles remain part
   of a full person name when they are used as part of that name.
6. Strip leading articles from mentions unless the article is part of an official
   organization name or a specific role expression.
7. Use FAC for an unnamed physical facility and LOC for a named place or facility.
   Use ORG when the text refers to an institution rather than its building.
8. Use GPE for country-derived adjectives that describe a geopolitical entity.
   Use PER for country-derived nouns that refer to people. Do not use NORP.
9. Do not tag bare numbers as VALUE. Do not tag event verbs or event nouns as
   entities unless the expression independently denotes an entity.
10. Emit repeated occurrences separately. Prefer recall, but never add unsupported
    mentions or labels.

Output only this JSON object:
{{
  "mentions": [
    {{
      "text": "exact entity text reconstructed from words",
      "entity-type": "PER|ORG|GPE|LOC|FAC|VEH|WEA|VALUE",
      "start": 0,
      "end": 1
    }}
  ]
}}

Input:
{{
  "text": {json.dumps(raw_text, ensure_ascii=False)},
  "words": {json.dumps(words, ensure_ascii=False)}
}}

Output:"""

# ---------------------------------------------------------------------------
# Token info extraction from state
# ---------------------------------------------------------------------------

def _token_infos_from_state(state: Mapping[str, Any], raw_text: str) -> list[dict[str, Any]]:
    """Return word-level token information with character offsets."""
    words = state.get("words")
    if isinstance(words, list) and words:
        infos = []
        cursor = 0
        for word_value in words:
            word = str(word_value)
            found = str(raw_text or "").find(word, cursor)
            if found >= 0:
                char_start, char_end = found, found + len(word)
                cursor = char_end
            else:
                char_start, char_end = cursor, cursor + len(word)
                cursor = char_end
            infos.append({"text": word, "char_start": char_start, "char_end": char_end})
        return infos

    # Fallback when the caller does not provide words.
    return _word_level_tokens(state, raw_text)

# ---------------------------------------------------------------------------
# Parsing & conversion
# ---------------------------------------------------------------------------

def _normalize_entity_type(raw: str) -> str:
    t = str(raw or "").strip().upper()
    if t in _ENTITY_TYPES_SET:
        return t
    # fallback heuristics for non-standard model outputs
    if t in ("OTHER", "TIME", "NUM"):
        return t
    return "OTHER"


def _norm_phrase(s: str) -> str:
    """Lowercase + collapse whitespace, for span/text comparison."""
    return " ".join(str(s).lower().split())


def _realign_span_by_text(words: list[str], text: str, max_len: int = 8) -> list[tuple[int, int]]:
    """Find every (start, end) where words[start:end] reconstructs *text*.

    Used as a fallback when the LLM-provided start/end don't match its text:
    the text is usually correct but the token indices drift, so we relocate the
    span from the surface form instead of dropping the mention.
    """
    target = _norm_phrase(text)
    if not target:
        return []
    n = len(words)
    spans: list[tuple[int, int]] = []
    for i in range(n):
        for length in range(1, min(max_len, n - i) + 1):
            if _norm_phrase(" ".join(words[i : i + length])) == target:
                spans.append((i, i + length))
                break  # shortest match from this start
    return spans


def _parse_mentions(
    payload: Any,
    token_infos: list[dict[str, Any]],
    raw_text: str,
) -> list[dict[str, Any]]:
    """Parse LLM output into mention dicts compatible with TextPrimitive.mentions.

    Uses token_infos for character offsets when available; falls back to
    _find_char_offset when offsets are missing.
    """
    if not isinstance(payload, list):
        return []
    mentions: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()
    words = [ti["text"] for ti in token_infos]
    for idx, item in enumerate(payload):
        if not isinstance(item, Mapping):
            continue
        try:
            start = int(item.get("start", -1))
            end = int(item.get("end", -1))
        except (TypeError, ValueError):
            continue

        mention_type = _normalize_entity_type(item.get("entity-type") or item.get("entity_type") or "")

        text = str(item.get("text") or "").strip()
        if not text:
            continue

        # Span/text agreement check. If the given (start, end) is valid AND
        # reconstructs the text, use it as-is.
        span_ok = (
            0 <= start < end <= len(words)
            and _norm_phrase(" ".join(words[start:end])) == _norm_phrase(text)
        )
        if not span_ok:
            # Rule gap fix: don't drop the mention — relocate the span from the
            # surface text. Pick the match closest to the originally given start.
            cands = _realign_span_by_text(words, text)
            if not cands:
                continue
            start, end = min(cands, key=lambda s: abs(s[0] - start))
            text = " ".join(words[start:end])

        span_key = (start, end)
        if span_key in seen_spans:
            continue
        seen_spans.add(span_key)

        # Build character span: prefer token_infos offsets
        cs = token_infos[start].get("char_start")
        ce = token_infos[end - 1].get("char_end") if end > 0 else None
        if isinstance(cs, int) and isinstance(ce, int):
            char_start, char_end = cs, ce
        else:
            char_start = _find_char_offset(raw_text, words, start)
            char_end = _find_char_offset(raw_text, words, end - 1) + len(words[end - 1]) if end > 0 else 0

        mentions.append({
            "mention_id": f"ent_{idx}",
            "text": text,
            "head_text": text,
            "head_token_id": None,
            "token_span": {"start": start, "end": end},
            "char_span": {"start": char_start, "end": char_end},
            "modifiers": [],
            "mention_type": mention_type,
            "confidence": 0.85,
        })
    return mentions


def _find_char_offset(raw_text: str, words: list[str], token_idx: int) -> int:
    """Find the character offset of token_idx in raw_text (fallback only)."""
    if token_idx < 0 or token_idx >= len(words):
        return 0
    word = words[token_idx]
    pos = 0
    for i in range(token_idx):
        found = raw_text.find(words[i], pos)
        if found >= 0:
            pos = found + len(words[i])
    final = raw_text.find(word, pos)
    return final if final >= 0 else pos


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

def _entity_output(
    token_infos: list[dict[str, Any]],
    mentions: list[dict[str, Any]],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "entity_mentions": mentions,
        "text_primitives": {
            "tokens": [{"id": i, **token} for i, token in enumerate(token_infos)],
            "dependency_edges": [],
            "head_modifier_groups": [],
            "mentions": mentions,
        },
        **extra,
    }

def entity_mention_extraction(state: Mapping[str, Any]) -> dict[str, Any]:
    """Extract entity mentions using a specialized prompt.

    Reads raw_text and words from state. Returns entity_mentions that
    get stored in the graph state for downstream stages.

    The online VEGAS path uses the LLM entity extractor.
    """
    started_at = time.perf_counter()
    raw_text = str(state.get("raw_text") or state.get("text") or "")
    token_infos = _token_infos_from_state(state, raw_text)
    words = [ti["text"] for ti in token_infos]

    if not raw_text.strip():
        log_node_event("entity_mention_extraction", state, started_at, True, empty_text=True)
        return _entity_output(token_infos, [])

    # Entity extraction is performed online by the LLM.
    prompt = _build_prompt(raw_text, words)
    raw_response = ""
    try:
        response = _get_llm().invoke([HumanMessage(content=prompt)])
        raw_response = _msg_text(response)
        payload = extract_json_object(raw_response)
        if isinstance(payload, dict):
            payload = payload.get("mentions", [])
        if not isinstance(payload, list):
            payload = []
    except Exception as exc:
        log_node_event("entity_mention_extraction", state, started_at, False, error=str(exc))
        return _entity_output(token_infos, [])

    mentions = _parse_mentions(payload, token_infos, raw_text)

    log_node_event(
        "entity_mention_extraction",
        state,
        started_at,
        True,
        mention_count=len(mentions),
    )

    return _entity_output(token_infos, mentions)


run = entity_mention_extraction
