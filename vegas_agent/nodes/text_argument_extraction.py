"""VEGAS STAE stage: resolve event roles to exact text spans.

Extraction is conditioned on the selected event type and its allowed roles;
word-level spans are retained so text arguments stay aligned with the input.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Mapping

from langchain_core.messages import HumanMessage

from vegas_agent.observability import log_node_event
from vegas_agent.ontology import (
    format_trigger_hint_guidance_for_prompt,
    get_allowed_text_roles,
    get_event_schema,
    is_supported_event_type,
    json_list,
)
from vegas_agent.schemas import (
    align_text_grounded_event,
    extract_json_object,
    normalize_text_argument_fallback,
    parse_event_json,
    resolve_text_token_sequence,
    tokenize_text,
)
from vegas_agent.trace_utils import merge_stage_outputs
from . import llm as _llm_module

logger = logging.getLogger(__name__)



def _get_llm() -> Any:
    """Return the shared extraction client while keeping this node patchable."""
    return _llm_module.get_llm()


def _msg_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content)


def _event_type_from_state(state: Mapping[str, Any]) -> str:
    event_type = str(state.get("selected_event_type") or "").strip()
    if event_type:
        return event_type
    event = state.get("event")
    if isinstance(event, Mapping):
        return str(event.get("event_type") or "").strip()
    return ""


def _alnum_content(text: str) -> str:
    """Lowercased alphanumeric content of *text* (punctuation/whitespace stripped)."""
    return "".join(c.lower() for c in text if c.isalnum())


def _words_from_state(state: Mapping[str, Any], raw_text: str) -> list[str]:
    """Resolve the token sequence that argument/candidate spans index into.

    The upstream entity candidates carry token_spans defined against the dataset
    tokenization (``words``), which can split punctuation differently from the
    node's own ``tokenize_text`` (e.g. a dateline "— CARACAS" drops a stray dash,
    so ``words`` is shorter).  Aligning arguments in a *different* token space
    than the spans were defined in shifts every index after the divergence, so a
    correctly-copied candidate span gets re-resolved to the wrong tokens.

    Therefore: honor a caller-provided token sequence whenever it covers the full
    word content of raw_text (its alphanumeric characters match), since that is
    the authoritative tokenization the spans live in.  A merely *partial* token
    list (missing whole words) fails the coverage test and falls back to naive
    tokenization.
    """
    fusion_context = state.get("fusion_context")
    default_tokens = resolve_text_token_sequence(raw_text)
    target = _alnum_content(raw_text)
    for container in (state, fusion_context, state.get("text_primitives")):
        if not isinstance(container, Mapping):
            continue
        value = container.get("words")
        if isinstance(value, list) and value:
            resolved = resolve_text_token_sequence(raw_text, value)
            if resolved and _alnum_content("".join(resolved)) == target:
                return resolved
    return default_tokens


def _format_text_only_event_schema_for_prompt(event_type: str) -> str:
    schema = get_event_schema(event_type)
    if schema is None:
        return "(unknown event type)"
    allowed_roles = get_allowed_text_roles(event_type)
    role_lines = [
        f"- {role}: {schema['role_definitions'][role]}"
        for role in allowed_roles
        if role in schema["role_definitions"]
    ]
    note_lines = [f"- {note}" for note in schema["extraction_notes"]]
    return (
        f"event_type: {event_type}\n"
        f"definition: {schema['definition']}\n"
        f"trigger_hint: {schema['trigger_hint']}\n"
        f"trigger_hint_guidance: {format_trigger_hint_guidance_for_prompt()}\n"
        f"allowed text roles: {json_list(allowed_roles)}\n"
        "text_role_definitions:\n"
        f"{chr(10).join(role_lines) if role_lines else '(none)'}\n"
        "text_extraction_notes:\n"
        f"{chr(10).join(note_lines) if note_lines else '(none)'}"
    )


def _mentions_to_candidates(text_primitives: Any) -> list[dict[str, Any]]:
    """Convert text_primitives.mentions into argument candidates.

    text_primitives.mentions IS the upstream entity-extraction result (merged
    from entity_mention_extraction, which under the external_file backend comes
    from the upstream entity extraction stage). Reusing it directly here
    guarantees argument candidates and predicted entities are identical.
    """
    if not isinstance(text_primitives, Mapping):
        return []
    mentions = text_primitives.get("mentions")
    if not isinstance(mentions, list):
        return []
    out: list[dict[str, Any]] = []
    for m in mentions:
        if not isinstance(m, Mapping):
            continue
        ts = m.get("token_span") or {}
        start, end = ts.get("start"), ts.get("end")
        if not (isinstance(start, int) and isinstance(end, int)):
            continue
        out.append(
            {
                "entity-type": str(m.get("mention_type") or "").strip().upper(),
                "text": m.get("head_text") or "",
                "start": start,
                "end": end,
            }
        )
    return out


def _role_candidates(candidates: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    """Candidates whose entity type is compatible with *role*."""
    allowed_upper = {t.upper() for t in _ROLE_ENTITY_CONSTRAINTS.get(role, set())}
    return [
        c for c in candidates
        if isinstance(c, dict)
        and str(c.get("entity-type") or c.get("entity_type") or c.get("mention_type") or "").upper()
        in allowed_upper
    ]


def _cand_span(c: dict[str, Any]) -> tuple[int, int] | None:
    s = c.get("start") if c.get("start") is not None else (c.get("token_span") or {}).get("start")
    e = c.get("end") if c.get("end") is not None else (c.get("token_span") or {}).get("end")
    if isinstance(s, int) and isinstance(e, int):
        return s, e
    return None


def _annotate_raw_text_for_role(raw_text: str, tokens: list[str],
                                role_cands: list[dict[str, Any]]) -> str:
    """Mark this role's candidates inline in the tokenized sentence with their
    1-based local index (matching the candidate list below), e.g. "[1]officers".
    Falls back to plain raw_text when tokens are unavailable."""
    if not tokens:
        return raw_text
    starts: dict[int, list[int]] = {}
    for i, c in enumerate(role_cands):
        sp = _cand_span(c)
        if sp is not None and 0 <= sp[0] < len(tokens):
            starts.setdefault(sp[0], []).append(i + 1)
    if not starts:
        return raw_text
    out: list[str] = []
    for ti, tok in enumerate(tokens):
        if ti in starts:
            out.append("".join(f"[{n}]" for n in sorted(starts[ti])) + tok)
        else:
            out.append(tok)
    return " ".join(out)


def _format_role_candidates(role_cands: list[dict[str, Any]]) -> str:
    """Format an already-filtered candidate list for a per-role section.
    1-based local index matches the [N] markers in the role's annotated raw_text."""
    lines: list[str] = []
    for idx, c in enumerate(role_cands):
        etype = c.get("entity-type") or c.get("entity_type") or c.get("mention_type") or "?"
        text = c.get("text", "")
        sp = _cand_span(c)
        start, end = (sp[0], sp[1]) if sp else ("?", "?")
        lines.append(f"    [{idx + 1}] type={etype} \"{text}\" span=[{start},{end}]")
    return "\n".join(lines)


def _notes_for_role(note_lines: list[str], role: str, all_roles: list[str]) -> list[str]:
    """Pick the notes relevant to *role*.

    A note that names one or more roles is role-specific and only shows under the
    roles it mentions (e.g. a note about "Target ..." only under Target; a note
    about "instrument ... attacker" only under Instrument and Attacker).  A note
    that mentions no role at all is generic and shows under every role.
    """
    relevant: list[str] = []
    for note in note_lines:
        low = note.lower()
        mentioned = [r for r in all_roles if r.lower() in low]
        if not mentioned or role in mentioned:
            relevant.append(note)
    return relevant


# Single source of truth: role -> allowed entity types.
# Calibrated on observed co-occurrence between roles and entity types.
# Roles absent from training data keep a hand-written prior.
# Used by both pre-LLM candidate filtering and per-role hard constraints.
_ROLE_ENTITY_CONSTRAINTS: dict[str, frozenset[str]] = {
    "Agent":       frozenset({"GPE", "ORG", "PER"}),
    "Artifact":    frozenset({"ORG", "PER", "VEH", "WEA"}),
    "Attacker":    frozenset({"GPE", "ORG", "PER"}),
    "Destination": frozenset({"FAC", "GPE", "LOC"}),
    "Entity":      frozenset({"GPE", "ORG", "PER"}),
    "Giver":       frozenset({"GPE", "ORG", "PER"}),
    "Instrument":  frozenset({"VEH", "WEA"}),
    "Origin":      frozenset({"FAC", "GPE", "LOC"}),
    "Person":      frozenset({"PER"}),
    "Place":       frozenset({"FAC", "GPE", "LOC"}),
    "Police":      frozenset({"PER"}),
    "Recipient":   frozenset({"GPE", "ORG", "PER"}),
    "Target":      frozenset({"FAC", "GPE", "LOC", "ORG", "PER", "VEH", "WEA"}),
    "Vehicle":     frozenset({"VEH"}),
    "Victim":      frozenset({"PER"}),
    # Money represents an amount — no standard entity type maps to it,
    # so the empty set means "never selectable via entity typing".
    "Money":       frozenset(),
    # --- Roles absent from training: hand-written prior ---
    "Defendant":   frozenset({"PER"}),
    "Adjudicator": frozenset({"PER", "ORG"}),
    "Prosecutor":  frozenset({"PER", "ORG"}),
    "Plaintiff":   frozenset({"PER", "ORG"}),
}

_ROLE_QUESTIONS: dict[str, dict[str, str]] = {
    "Conflict:Attack": {
        "Attacker":   "Who or what carried out the attack (the attacking person, group, or force)?",
        "Target":     "Who or what was attacked or damaged?",
        "Instrument": "What weapon or means was used to carry out the attack?",
        "Place":      "Where did the attack take place?",
    },
    "Conflict:Demonstrate": {
        "Entity": "Who took part in the demonstration (the protesters, crowd, or participating group)?",
        "Police": "Which police or security force was present at the demonstration?",
        "Place":  "Where did the demonstration take place?",
    },
    "Contact:Meet": {
        "Entity": "Who took part in the meeting?",
        "Place":  "Where did the meeting take place?",
    },
    "Contact:Phone-Write": {
        "Entity": "Who explicitly took part in the communication as a caller, speaker, writer, sender, addressee, or person spoken to? Select every explicitly stated participant.",
        "Place":  "Where did the communication take place?",
    },
    "Justice:Arrest-Jail": {
        "Agent":  "Who carried out the arrest or detention (the police or authority)?",
        "Person": "Who was arrested, detained, or jailed?",
        "Place":  "Where did the arrest or jailing take place?",
    },
    "Life:Die": {
        "Victim":     "Who died?",
        "Agent":      "Who or what caused the death? (The party that directly killed; do not infer from background)",
        "Instrument": "What weapon or means caused the death?",
        "Place":      "Where did the death take place? (The immediate site; a country only named as where casualties are reported is too broad — prefer [none])",
    },
    "Movement:Transport": {
        "Agent":       "Who moved or transported the person or object? (The party doing the moving)",
        "Artifact":    "Who or what was being transported? (The people or goods being moved)",
        "Vehicle":     "What vehicle or conveyance was used? (The conveyance itself, not the cargo)",
        "Destination": "Where was the person or object transported to? (Cued by \"to\", \"into\", \"arriving in\")",
        "Origin":      "Where was the person or object transported from? (Cued by \"from\", \"out of\", \"fleeing\")",
    },
    "Transaction:Transfer-Money": {
        "Giver":     "Who provided the money?",
        "Recipient": "Who received the money?",
        "Money":     "What amount or financial asset was transferred?",
    },
}


_ROLE_DISAMBIGUATION: dict[str, list[tuple[str, str, str]]] = {
    "Conflict:Attack": [
        ("Target", "Place",
         "a location that is itself struck, bombed, or destroyed is the Target; a "
         "location that is only the setting where the attack occurs is the Place. "
         "Cues for Target: \"strike on X\", \"target positions in X\", \"X was hit\". "
         "Cues for Place: \"smoke rises over X\", \"fighting in X\", \"X, <country>\"."),
    ],
    "Movement:Transport": [
        ("Agent", "Artifact",
         "the party doing the moving (driver, forces, organization, smugglers) is the "
         "Agent; the people or goods being moved (migrants, refugees, detainees, cargo) "
         "are the Artifact."),
        ("Vehicle", "Artifact",
         "the conveyance used to move things (truck, car, ship, plane) is the Vehicle; "
         "the cargo or people carried are the Artifact."),
        ("Origin", "Destination",
         "where the movement starts (cued by \"from\", \"out of\", \"fleeing\", \"leaving\") "
         "is the Origin; where it ends (cued by \"to\", \"into\", \"toward\", \"bound for\", "
         "\"arriving in\") is the Destination."),
    ],
    "Conflict:Demonstrate": [
        ("Entity", "Police",
         "the people taking part in the demonstration (protesters, marchers, crowd, "
         "participants) are the Entity; a uniformed police or security force present to "
         "monitor or control the demonstration is the Police."),
    ],
    "Life:Die": [
        ("Victim", "Agent",
         "the person(s) who died or were killed are the Victim; the party that directly "
         "caused the death (a killer, attacker, or armed force) is the Agent. If the "
         "sentence does not name who caused the death, Agent is [none] — do not infer a "
         "killer from background context."),
        ("Victim", "Place",
         "the people who died are the Victim; the location where the death occurred is "
         "the Place. A country or region named only as where casualties are reported "
         "(not the immediate site) is a broad Place at most — prefer the most specific "
         "site or leave [none]."),
    ],
}


def _role_disambiguation_block(event_type: str, roles_with_cands: set[str]) -> str:
    """Render disambiguation cues for rival role pairs that are both active.

    A pair is only emitted when both of its roles have at least one compatible
    candidate this sample — otherwise there is nothing to confuse.
    """
    lines = [
        f"- {ra} vs {rb}: {cue}"
        for ra, rb, cue in _ROLE_DISAMBIGUATION.get(event_type, [])
        if ra in roles_with_cands and rb in roles_with_cands
    ]
    if not lines:
        return ""
    return (
        "Distinguishing similar roles (their candidate entity types overlap, so use "
        "the cue — an entity still answers at most one question):\n"
        + "\n".join(lines)
        + "\n\n"
    )


def _question_for_role(event_type: str, role: str, role_def: str | None = None) -> str:
    """Return the natural-language question for (event_type, role).

    Falls back to a definition-derived question when no hand-written template
    exists (e.g. roles outside the target closed-set ontology).
    """
    q = _ROLE_QUESTIONS.get(event_type, {}).get(role)
    if q:
        return q
    if role_def:
        return f"Which entity is the {role} — {role_def}"
    return f"Which entity fills the {role} role?"

# Max candidates per entity type per sample. Caps the number of entity mentions
# fed into the LLM per type to keep prompt length manageable. Higher values
# increase recall ceiling at the cost of more distractors.
_MAX_CANDS_PER_ENTITY_TYPE: int = 6


def _estimate_trigger_position(source_tokens: list[str], event_type: str) -> float:
    """Cheaply estimate the trigger token index by scanning for trigger_hint words.

    At pre-filter time the trigger has not been extracted yet (it comes out of the
    same LLM call as the arguments), so ``state.trigger`` is empty and the
    distance-to-trigger tie-breaker would otherwise sort against position 0.
    Matching the event's canonical trigger_hint seed words against the token
    sequence revives that tie-breaker for free.  Returns 0.0 when no hint matches.
    """
    schema = get_event_schema(event_type)
    if schema is None or not source_tokens:
        return 0.0
    hints = {h.strip().lower() for h in str(schema.get("trigger_hint") or "").split(",") if h.strip()}
    if not hints:
        return 0.0
    for idx, tok in enumerate(source_tokens):
        low = str(tok or "").strip().lower()
        if len(low) < 3:  # skip function words ("a", "to", ...) that spuriously prefix-match
            continue
        # match a hint or its inflection: token equals a hint, or starts with one
        # (e.g. "arrested".startswith("arrest")).  Do NOT match the reverse
        # direction — a short token must not prefix-match a longer hint.
        if any(low == h or (len(h) >= 3 and low.startswith(h)) for h in hints):
            return float(idx)
    return 0.0


def filter_candidates_for_event(
    candidates: list[dict[str, Any]],
    event_type: str,
    trigger_pos: float = 0.0,
) -> list[dict[str, Any]]:
    """Filter entity candidates before passing to the LLM.

    1. Allowed entity types = union of _ROLE_ENTITY_CONSTRAINTS[role] over every
       role allowed by this event_type.  Because the per-role display uses the
       same table, this union is guaranteed to cover every type any role can
       show — the pre-filter can never starve a role's candidate list.
    2. Keep at most _MAX_CANDS_PER_ENTITY_TYPE per entity type (sorted by span
       length asc then distance-to-trigger asc).
    """
    allowed_roles = set(get_allowed_text_roles(event_type))
    if not allowed_roles:
        return candidates

    # Allowed entity types = union across this event's roles
    allowed_etypes: set[str] = set()
    for role in allowed_roles:
        allowed_etypes.update(_ROLE_ENTITY_CONSTRAINTS.get(role, frozenset()))
    if not allowed_etypes:
        return candidates

    def _etype(c: dict[str, Any]) -> str:
        return str(c.get("entity-type") or c.get("entity_type") or c.get("mention_type") or "").strip().upper()

    def _span_len(c: dict[str, Any]) -> int:
        s = c.get("start") or (c.get("token_span") or {}).get("start") or 0
        e = c.get("end") or (c.get("token_span") or {}).get("end") or s
        return max(0, int(e) - int(s))

    def _dist_to_trigger(c: dict[str, Any]) -> float:
        s = c.get("start") or (c.get("token_span") or {}).get("start") or 0
        e = c.get("end") or (c.get("token_span") or {}).get("end") or s
        return abs((int(s) + int(e)) / 2.0 - trigger_pos)

    # Step 1: entity-type whitelist
    filtered = [c for c in candidates if _etype(c) in allowed_etypes]

    # Step 2: per-type count cap
    from collections import defaultdict as _defaultdict
    by_type: dict[str, list[dict[str, Any]]] = _defaultdict(list)
    for c in filtered:
        by_type[_etype(c)].append(c)
    final: list[dict[str, Any]] = []
    for ents in by_type.values():
        ents_sorted = sorted(ents, key=lambda x: (_span_len(x), _dist_to_trigger(x)))
        final.extend(ents_sorted[:_MAX_CANDS_PER_ENTITY_TYPE])

    return final


def _build_text_prompt(
    *,
    event_type: str,
    raw_text: str,
    text_primitives: Any,
    argument_candidates: list[dict[str, Any]] | None = None,
    trigger: Mapping[str, Any] | None = None,
) -> str:
    allowed_roles = get_allowed_text_roles(event_type)
    schema = get_event_schema(event_type)
    _numbered = False
    _evidence = True
    trig_text = str((trigger or {}).get("text") or "").strip() if isinstance(trigger, Mapping) else ""
    trigger_block = (
        f'Event trigger (already identified upstream): "{trig_text}" — extract only arguments that '
        f"participate in THIS triggered event; ignore entities tied to other events.\n\n"
        if trig_text else ""
    )

    if argument_candidates:
        defn = schema["definition"] if schema else "(unknown)"
        role_defs = schema.get("role_definitions", {}) if schema else {}
        note_lines = [f"- {note}" for note in (schema.get("extraction_notes") or [])] if schema else []

        # QA-based extraction: each role is a natural-language question.  A single
        # call answers all of them, so the model keeps a global view (judging
        # presence, picking the span, and avoiding cross-role entity reuse in one
        # pass) instead of scoring candidates per role in isolation.
        # Compatible candidates per role (computed once; reused for the question
        # blocks and to activate role-pair disambiguation only when both rivals
        # actually have candidates this sample).
        role_cand_map = {role: _role_candidates(argument_candidates, role) for role in allowed_roles}
        tokens = []
        if isinstance(text_primitives, Mapping):
            toks = text_primitives.get("tokens")
            if isinstance(toks, list):
                tokens = [str(t) for t in toks]

        question_blocks: list[str] = []
        for role in allowed_roles:
            role_cands = role_cand_map[role]
            # Skip roles with no compatible candidate — don't emit an empty block.
            if not role_cands:
                continue
            question = _question_for_role(event_type, role, role_defs.get(role))
            cand_str = _format_role_candidates(role_cands)
            role_notes = _notes_for_role(note_lines, role, allowed_roles)
            note_block = ""
            if role_notes:
                indented_notes = "\n".join(f"    {ln}" for ln in role_notes)
                note_block = f"  Notes:\n{indented_notes}\n"
            annotated_block = ""
            if _numbered:
                annotated = _annotate_raw_text_for_role(raw_text, tokens, role_cands)
                annotated_block = f"  raw_text (this role's candidates marked [N] inline): {annotated}\n"
            question_blocks.append(
                f"role={role}  question: {question}\n"
                f"{note_block}"
                f"{annotated_block}"
                f"  candidates:\n{cand_str}\n"
                f"    [none] no candidate truly fills this role for this event — select this if "
                f"the sentence does not state a {role} for this specific event"
            )
        questions_str = "\n\n".join(question_blocks)
        disamb_block = _role_disambiguation_block(
            event_type, {role for role, cands in role_cand_map.items() if cands}
        )
        evidence_rule = (
            '- For every text_arguments entry, give an "evidence" field justifying it: the [N] '
            "number of the candidate you chose plus the short clause in raw_text that shows it "
            'plays the role, e.g. "[2]: \\"arrested a man\\" -> the person taken into custody". '
            "Decide the answer from this evidence; if you cannot point to such evidence, answer [none].\n"
        ) if _evidence else ""
        evidence_schema = ', "evidence": "..."' if _evidence else ""

        return (
            f"Event type: {event_type}\n"
            f"Definition: {defn}\n\n"
            f"raw_text: {raw_text}\n\n"
            f"{trigger_block}"
            f"Answer each question below about the event described in raw_text.\n"
            f"Rules:\n"
            f"- Answer a question by selecting ONE OR MORE distinct entities from the candidates listed under it, "
            f"or [none] if no candidate genuinely fills that role.\n"
            f"- Selecting [none] is normal and expected: a question only has an answer when the sentence "
            f"explicitly assigns that role for THIS event. A candidate that is merely present in the "
            f"sentence but not stated to play the role is [none]. Use [none] only when no listed candidate "
            f"is explicitly linked to the event in that role.\n"
            f'- In each answer, set "role" to the role= label of the question you are answering '
            f"(e.g. {(allowed_roles[0] if allowed_roles else 'Place')!r}); never put the question sentence in the role field.\n"
            f"- Emit a text_arguments entry only for roles you answered with a candidate; omit every role you answered [none].\n"
            f"- An entity may answer at most ONE question; never reuse the same entity for competing roles.\n"
            f"- The candidate's entity type is a filter, not proof: judge from context and the question whether the entity truly plays that role.\n"
            f"- Place / location: answer the Place question with AT MOST ONE candidate — the single most specific location where THIS event actually happens (a venue, facility, neighborhood, or city directly hosting it). Do NOT pick a broader enclosing region (province/country/wider area) or a place only incidentally mentioned; when both a specific and a broad place appear, choose the specific one and leave the broad one [none]. Prefer the smallest grounded location tied to the trigger.\n"
            f"- Participant roles (Entity, Agent, Person, Attacker, Victim, Giver, Recipient, Detainee): select a candidate only if the sentence states it actually takes part in THIS event. An entity merely named, quoted as a source, or giving background (a country, an official commenting, an unrelated party) is [none].\n"
            f"- When several candidates fill the SAME role, emit every non-overlapping candidate explicitly tied to the event trigger; never emit near-duplicate or overlapping spans.\n"
            f"- Copy the entity text and span exactly as shown in the candidates.\n"
            f"{evidence_rule}"
            f"{disamb_block}"
            f"Questions:\n{questions_str}\n\n"
            'Return JSON: {"text_arguments": [{"role": "<role= label>", "text": "...", '
            f'"span": {{"start": ..., "end": ...}}{evidence_schema}}}]}}'
        )

    # Fallback: NO entity candidates (entity extraction returned empty for this
    # sentence). Do NOT ask the model to "SELECT from candidates" over an empty
    # list — qwen then non-deterministically returns 0 or N args. Instead use a
    # FREE-FORM extraction prompt over a NUMBERED token list, so the model reads
    # the sentence itself and returns CONCRETE token spans (start/end) rather than
    # span:null (which forced the fragile find_text_span alignment that dropped
    # hyphenated multi-token phrases like "pro- and anti-government factions").
    tok_texts: list[str] = []
    if isinstance(text_primitives, Mapping) and isinstance(text_primitives.get("tokens"), list):
        tok_texts = [
            str(t.get("text") if isinstance(t, Mapping) else t)
            for t in text_primitives["tokens"]
        ]
    if not tok_texts:
        tok_texts = raw_text.split()
    numbered = " ".join(f"[{i}]{t}" for i, t in enumerate(tok_texts))
    return (
        f"Event type: {event_type}\n\n"
        f"Ontology:\n{_format_text_only_event_schema_for_prompt(event_type)}\n\n"
        f"Numbered tokens (the [i] is the token index):\n{numbered}\n\n"
        f"raw_text: {raw_text}\n\n"
        f"{trigger_block}"
        f"Allowed roles: {', '.join(allowed_roles)}\n\n"
        f"Task: there is NO candidate list. Read the sentence and DIRECTLY extract the "
        f"text arguments of THIS event yourself.\n"
        f"Rules:\n"
        f"- For each allowed role the sentence states for THIS event, output the argument "
        f"as the SHORTEST head span (the head noun, e.g. \"factions\", NOT "
        f"\"pro- and anti-government factions\"; \"streets\", NOT \"the streets\").\n"
        f"- Give the span as token indices read off the [i] numbers above: start = first "
        f"token index, end = last token index + 1 (end-exclusive). \"text\" MUST equal the "
        f"tokens from start to end-1 joined by spaces.\n"
        f"- Omit a role the sentence does not state for THIS event. A token span fills at "
        f"most one role; never reuse a span for competing roles.\n\n"
        'Return JSON: {"text_arguments": [{"role": "...", "text": "...", '
        '"span": {"start": <int>, "end": <int>}}]}'
    )


def _field_supports_for_text(
    *,
    trigger: dict[str, Any] | None,
    text_arguments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    supports: list[dict[str, Any]] = []
    if trigger is not None:
        span = trigger.get("span")
        support_ids = [
            f"text:trigger:{span['start']}:{span['end']}"
            if isinstance(span, Mapping)
            else f"text:trigger:{trigger.get('text', '')}"
        ]
        supports.append(
            {
                "field_path": "trigger",
                "support_ids": support_ids,
                "contradiction_ids": [],
                "confidence": 0.95 if isinstance(span, Mapping) else 0.65,
            }
        )
    for index, item in enumerate(text_arguments):
        span = item.get("span")
        support_ids = [
            f"text:argument:{index}:{span['start']}:{span['end']}"
            if isinstance(span, Mapping)
            else f"text:argument:{index}:{item.get('text', '')}"
        ]
        supports.append(
            {
                "field_path": f"text_arguments[{index}]",
                "support_ids": support_ids,
                "contradiction_ids": [],
                "confidence": 0.92 if isinstance(span, Mapping) else 0.62,
            }
        )
    return supports


def _empty_result(
    state: Mapping[str, Any],
    *,
    event_type: str,
    reason: str,
    error: str = "",
) -> dict[str, Any]:
    partial_event_text = {
        "event_type": event_type,
        "trigger": None,
        "text_arguments": [],
        "field_supports": [],
        "alignment_issues": [],
        "alignment_diagnostics": [],
    }
    stage_output: dict[str, Any] = {
        "event_type": event_type,
        "trigger": None,
        "text_arguments": [],
        "field_supports": [],
        "fallback": True,
        "reason": reason,
        "parallel_branch": "text",
    }
    if error:
        stage_output["error"] = error
    return {
        "trigger": None,
        "text_arguments": [],
        "partial_event_text": partial_event_text,
        "field_supports": [],
        "argument_candidates": None,
        "stage_outputs": merge_stage_outputs(
            state,
            {
                "text_argument_extraction": stage_output,
                "stage_a_output": {"event_type": event_type},
                "stage_b_output": {"trigger": None, "text_arguments": []},
                "assign_text_arguments": {"trigger": None, "text_arguments": []},
            },
        ),
    }


def _invoke_text_extraction(prompt: str) -> tuple[dict[str, Any], str]:
    response = _get_llm().invoke([HumanMessage(content=prompt)])
    raw = _msg_text(getattr(response, "content", response))
    parsed = extract_json_object(raw)
    if parsed is None:
        raise ValueError(f"text argument extraction output is not valid JSON. raw={raw[:500]!r}")
    return parsed, raw


def _build_entity_lookup(text_primitives: Any) -> dict[tuple[int, int], set[str]]:
    """Build a (start, end) -> {entity_type, ...} lookup from entity mentions."""
    lookup: dict[tuple[int, int], set[str]] = {}
    if not isinstance(text_primitives, Mapping):
        return lookup
    mentions = text_primitives.get("mentions")
    if not isinstance(mentions, list):
        return lookup
    for m in mentions:
        if not isinstance(m, Mapping):
            continue
        ts = m.get("token_span")
        if not isinstance(ts, Mapping):
            continue
        start = ts.get("start")
        end = ts.get("end")
        if not (isinstance(start, int) and isinstance(end, int) and start < end):
            continue
        mtype = str(m.get("mention_type") or "").strip().upper()
        lookup.setdefault((start, end), set()).add(mtype)
    return lookup


def _is_valid_span(span: dict[str, Any] | None, source_tokens: list[str]) -> bool:
    """Check span boundaries against the word-level input sequence."""
    if not isinstance(span, dict):
        return False
    start = span.get("start")
    end = span.get("end")
    if not (isinstance(start, int) and isinstance(end, int)):
        return False
    return 0 <= start < end <= len(source_tokens)


def _shrink_to_entity(
    start: int,
    end: int,
    role: str,
    entity_lookup: dict[tuple[int, int], set[str]],
    source_tokens: list[str],
) -> tuple[int, int] | None:
    """Shrink a span to a compatible entity span when possible.

    This handles spans normalized by Step 1, such as "Chicago police officers".
    Priority is type compatibility, then the longest token span, then the rightmost span.
    Callers should use this only for descriptive phrases; proper names are protected by
    _all_proper.
    """
    if end - start <= 1:
        return None

    allowed = _ROLE_ENTITY_CONSTRAINTS.get(role)

    def _score(s: int, e: int, types: set[str]) -> tuple[int, int, int]:
        type_ok = 1 if (allowed is not None and (types & allowed)) else 0
        return (type_ok, e - s, e)

    best_span: tuple[int, int] | None = None
    best_score = (-1, -1, -1)

    for left in range(start, end):
        for right in range(end, left, -1):
            if (left, right) in entity_lookup:
                score = _score(left, right, entity_lookup[(left, right)])
                if score > best_score:
                    best_score = score
                    best_span = (left, right)

    if best_span is None:
        return None

    new_len = best_span[1] - best_span[0]
    # Reject only when more than 75% of the span would be removed; proper names
    # have already been protected by _all_proper.
    if new_len < (end - start) * 0.25:
        return None

    return best_span


def _apply_hard_constraints(
    text_arguments: list[dict[str, Any]],
    text_primitives: Any,
    event_type: str,
    source_tokens: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply hard constraints and return (kept arguments, filtered details).

    The rules preserve the former field and event-role validation behavior.

    Rules:
      1. spans must stay within the source token range;
      2. span text must match the extracted text;
      3. determiners such as "a" and "the" are removed;
      4. quantity words are removed;
      5. broad spans are replaced with narrower normalized spans;
      6. roles must be allowed for the selected event type;
      7. roles must be compatible with entity types when mentions are available.
    """
    if not text_arguments:
        return [], []

    allowed_text_roles = set(get_allowed_text_roles(event_type))
    entity_lookup = _build_entity_lookup(text_primitives)

    kept: list[dict[str, Any]] = []
    filtered: list[dict[str, Any]] = []

    for arg in text_arguments:
        role = str(arg.get("role") or "").strip()
        text = str(arg.get("text") or "").strip()
        span = arg.get("span") if isinstance(arg.get("span"), Mapping) else None

        # ---- Constraint: valid role ----
        if not role:
            filtered.append({**arg, "filter_reason": "missing_role"})
            continue
        if allowed_text_roles and role not in allowed_text_roles:
            filtered.append({**arg, "filter_reason": f"invalid_role_for_event_type:{role}"})
            continue

        # ---- Constraint: valid span ----
        if span is not None:
            if not _is_valid_span(span, source_tokens):
                filtered.append({**arg, "filter_reason": "invalid_span_boundary"})
                continue

            span_start = span["start"]
            span_end = span["end"]
            span_tokens = source_tokens[span_start:span_end]

            # Span-text consistency.
            if span_tokens != tokenize_text(text):
                filtered.append({**arg, "filter_reason": "span_text_mismatch"})
                continue
        else:
            span_start = span_end = None
            span_tokens = []

        # ---- Constraint: span normalization and entity alignment ----
        if span is not None and span_tokens:
            # Step 1: remove determiners, quantities, prepositions, and broad context.
            fallback_text, fallback_span = normalize_text_argument_fallback(
                text, span, source_tokens, role=role,
            )
            step1_changed = False
            if fallback_span and _is_valid_span(fallback_span, source_tokens):
                if (fallback_text != text
                        or fallback_span["start"] != span["start"]
                        or fallback_span["end"] != span["end"]):
                    step1_changed = True
                text = fallback_text
                span = fallback_span
                span_start, span_end = span["start"], span["end"]

            # Step 2: if Step 1 changed the span and the normalized span is not an
            # entity, try shrinking to the entity head word. If all normalized
            # tokens are proper nouns, keep the complete entity name.
            _span_tokens = source_tokens[span_start:span_end]
            _all_proper = all(t[0].isupper() for t in _span_tokens if t) if span is not None else False
            if (entity_lookup and step1_changed and not _all_proper
                    and (span_start, span_end) not in entity_lookup):
                matched_span = _shrink_to_entity(
                    span_start, span_end, role, entity_lookup, source_tokens,
                )
                if matched_span is not None:
                    span_start, span_end = matched_span
                    span = {"start": span_start, "end": span_end}
                    text = " ".join(source_tokens[span_start:span_end])

        # ---- Constraint: role/entity-type compatibility ----
        if entity_lookup and span is not None:
            entity_types = entity_lookup.get((span_start, span_end))
            if entity_types is not None:
                allowed_types = _ROLE_ENTITY_CONSTRAINTS.get(role)
                if allowed_types is not None and not (entity_types & allowed_types):
                    filtered.append({
                        **arg, "text": text, "span": span,
                        "filter_reason": f"role_entity_type_mismatch:{role}:{entity_types}",
                    })
                    continue

        kept.append({**arg, "text": text, "span": span})

    return kept, filtered


def text_argument_extraction(state: Mapping[str, Any]) -> dict[str, Any]:
    """Extract trigger/text_arguments, then strictly align them to raw_text."""
    started_at = time.perf_counter()
    event_type = _event_type_from_state(state)
    raw_text = str(state.get("text") or state.get("raw_text") or "").strip()
    text_primitives = state.get("text_primitives")

    if not event_type or event_type == "Unsupported" or not is_supported_event_type(event_type) or not raw_text:
        result = _empty_result(
            state,
            event_type=event_type,
            reason="missing_or_unsupported_event_type_or_text",
        )
        log_node_event("text_argument_extraction", state, started_at, True, fallback=True, text_arguments=0)
        return result

    # ------------------------------------------------------------------
    # Resolve argument candidates from upstream entity extraction.
    # Always uses text_primitives.mentions produced by entity_mention_extraction.
    # ------------------------------------------------------------------
    argument_candidates: list[dict[str, Any]] | None = None
    argument_candidates = _mentions_to_candidates(text_primitives)
    if not argument_candidates:
        fallback = state.get("text_entities") or state.get("entities")
        if isinstance(fallback, list) and fallback:
            argument_candidates = fallback
        else:
            logger.warning(
                "[WARN] No argument candidates from entity extraction "
                "(text_primitives.mentions empty) and no state entities."
            )

    # ------------------------------------------------------------------
    # Pre-LLM candidate filtering: entity-type constraints + per-type cap.
    # Reduces LLM decision space. Shares _ROLE_ENTITY_CONSTRAINTS with the
    # per-role display below.
    # ------------------------------------------------------------------
    if argument_candidates:
        trigger_state = state.get("trigger") or {}
        trig_s = trigger_state.get("start") or trigger_state.get("span", {}) and trigger_state.get("span", {}).get("start") or 0
        trig_e = trigger_state.get("end") or trigger_state.get("span", {}) and trigger_state.get("span", {}).get("end") or trig_s
        trigger_pos = (int(trig_s) + int(trig_e)) / 2.0 if trig_s else 0.0
        # Trigger is unknown at this point (extracted in the same LLM call as the
        # arguments), so estimate its position from trigger_hint words to keep the
        # distance-to-trigger tie-breaker meaningful when a type exceeds the cap.
        if not trigger_pos:
            trigger_pos = _estimate_trigger_position(
                _words_from_state(state, raw_text), event_type
            )
        n_before = len(argument_candidates)
        argument_candidates = filter_candidates_for_event(
            argument_candidates, event_type, trigger_pos=trigger_pos
        )
        n_after = len(argument_candidates)
        if n_before != n_after:
            logger.debug(
                "Candidate filtering: %d -> %d (event_type=%s)",
                n_before, n_after, event_type,
            )

    state_trigger = state.get("trigger")  # upstream trigger, passed as a prompt hint
    prompt = _build_text_prompt(
        event_type=event_type,
        raw_text=raw_text,
        text_primitives=text_primitives,
        argument_candidates=argument_candidates,
        trigger=state_trigger,
    )
    try:
        _max_retries = 3
        for _attempt in range(_max_retries):
            try:
                parsed, raw_response = _invoke_text_extraction(prompt)
                break
            except Exception:
                if _attempt + 1 >= _max_retries:
                    raise
                import time as _time
                _time.sleep(2 * (_attempt + 1))
        # Trigger is decided upstream (at/before event-type classification), NOT in
        # this node. Carry through the trigger already on the state; this node only
        # extracts text arguments.
        raw_trigger = state.get("trigger")
        if isinstance(raw_trigger, dict) and "modality" not in raw_trigger:
            raw_trigger = {**raw_trigger, "modality": "text"}
        parsed_text_arguments = [
            arg for arg in (parsed.get("text_arguments") or [])
            if isinstance(arg, Mapping)
            and str(arg.get("role") or "").strip() in set(get_allowed_text_roles(event_type))
        ]
        candidate_event = parse_event_json(
            json.dumps(
                {
                    "event_type": event_type,
                    "trigger": raw_trigger,
                    "text_arguments": parsed_text_arguments,
                    "image_arguments": [],
                },
                ensure_ascii=False,
            )
        )
        aligned_event, alignment_issues, alignment_diagnostics = align_text_grounded_event(
            candidate_event,
            raw_text,
            token_sequence=_words_from_state(state, raw_text),
        )
        raw_text_arguments: list[dict[str, Any]] = aligned_event["text_arguments"][:]
        source_tokens = _words_from_state(state, raw_text)
        # ---- hard constraints: span + role-type validation ----
        text_arguments, filtered_args = _apply_hard_constraints(
            raw_text_arguments, text_primitives, event_type, source_tokens,
        )
        if filtered_args:
            alignment_diagnostics.append({
                "stage": "hard_constraints",
                "filtered_count": len(filtered_args),
                "filtered_details": [
                    {"role": a.get("role"), "text": a.get("text"),
                     "reason": a.get("filter_reason", "")}
                    for a in filtered_args
                ],
            })
        trigger = aligned_event["trigger"]
        # Attach support IDs to each retained argument.
        text_arguments = [
            {
                **a,
                "support_ids": [
                    f"text:argument:{i}:{a['span']['start']}:{a['span']['end']}"
                    if isinstance(a.get("span"), Mapping)
                    else f"text:argument:{i}:{a.get('text', '')}"
                ],
            }
            for i, a in enumerate(text_arguments)
        ]
        field_supports = _field_supports_for_text(trigger=trigger, text_arguments=text_arguments)
        partial_event_text = {
            "event_type": event_type,
            "trigger": trigger,
            "text_arguments": text_arguments,
            "field_supports": field_supports,
            "alignment_issues": alignment_issues,
            "alignment_diagnostics": alignment_diagnostics,
        }
        stage_output = {
            "event_type": event_type,
            "trigger": trigger,
            "text_arguments": text_arguments,
            "field_supports": field_supports,
            "alignment_issues": alignment_issues,
            "alignment_diagnostics": alignment_diagnostics,
            "parallel_branch": "text",
        }
        result = {
            "trigger": trigger,
            "text_arguments": text_arguments,
            "partial_event_text": partial_event_text,
            "field_supports": field_supports,
            "argument_candidates": argument_candidates,
            "stage_outputs": merge_stage_outputs(
                state,
                {
                    "stage_a_output": {"event_type": event_type},
                    "stage_b_output": {"trigger": trigger, "text_arguments": text_arguments},
                    "assign_text_arguments": {"trigger": trigger, "text_arguments": text_arguments},
                    "text_argument_extraction": stage_output,
                },
            ),
        }
        log_node_event(
            "text_argument_extraction",
            state,
            started_at,
            True,
            event_type=event_type,
            text_arguments=len(text_arguments),
        )
        return result
    except Exception as exc:
        result = _empty_result(
            state,
            event_type=event_type,
            reason="text_argument_extraction_failed",
            error=str(exc),
        )
        log_node_event("text_argument_extraction", state, started_at, False, error=str(exc), text_arguments=0)
        return result


run = text_argument_extraction
