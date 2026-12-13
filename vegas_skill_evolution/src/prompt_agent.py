"""PromptAgent: uses an MLLM to generate a SAM3 text prompt for a grounding episode.

The agent receives:
  - The image
  - Verb + role + text_hint (from PromptInput)
  - Retrieved skill context (from SkillRetriever) — all task-specific rules live here

It must NOT receive gt_bbox.  It outputs a PromptAction (JSON).

The system prompt is intentionally minimal: only the output contract and the
three universal hard rules (no abstract roles, no box reference, visible-form only).
All domain-specific rules (person generalisations, group prompts, coffin descriptions,
weapon generics, etc.) live in vegas_agent/grounding/sam3_prompting_skill.md so
their contribution to performance can be isolated and measured.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from .mllm_client import MLLMClientBase
from .schemas import PromptAction, PromptInput, PromptType, SkillSection

logger = logging.getLogger(__name__)

_SYSTEM_TEMPLATE = """\
You are a visual grounding agent for SAM3 (Segment Anything Model 3).
Given an image and information about a target role in an event, generate a short
text prompt that SAM3 can use to locate the target in the image.

## Retrieved Skill (rules for this target type)
{skill_context}

## Hard Contract (always apply, cannot be overridden)
1. Prompt ≤ 6 words. A bare noun is a valid prompt — do not over-qualify.
2. Never use an abstract role name as the prompt.
   Forbidden: "agent", "item", "tool", "place", "source", "destination", "victim",
   "entity", "instrument", "artifact", "attacker", "target", "coagent".
   Name the CONCRETE thing visible instead.
3. Never reference the annotation box, highlight, or bounding-box coordinates.
4. Describe what is VISIBLY observable (appearance, position, action, state).
5. Output JSON only — no markdown fences, no prose before or after.

## Retry rule
If you are called again with failed_prompts, give a DIFFERENT phrasing —
change the object word or relation, do not repeat or paraphrase what failed.

## Output format
{{"prompt": "...", "prompt_type": "visual_description", "target_count": 1,
  "rationale": "brief one-sentence reason", "retrieved_skill_ids": [...]}}
Allowed prompt_type values: visual_description, relation_anchor, collective, spatial, oracle
"""

_USER_TEMPLATE = """\
Event verb: {verb}
Target role: {role}
Mode: {mode}{hint_line}

Generate the best SAM3 prompt to locate the *{role}* in this image.
Do NOT use "{role}" as the prompt.
Output JSON only.
"""

_RETRY_SUFFIX = """\

PREVIOUS ATTEMPTS that returned ZERO boxes (do NOT repeat or paraphrase):
{history}
Give a DIFFERENT prompt — change the object word, relation, or strategy."""


class PromptAgent:
    """Generate a PromptAction for each episode using an MLLM."""

    def __init__(self, mllm: MLLMClientBase) -> None:
        self._mllm = mllm

    def generate(
        self,
        prompt_input: PromptInput,
        retrieved_skills: list[SkillSection],
        failed_prompts: "list[str] | None" = None,
    ) -> PromptAction:
        """Call the MLLM and parse its JSON output into a PromptAction.

        ``failed_prompts`` are prior prompts that returned ZERO boxes; when given,
        the agent is asked for a DIFFERENT prompt (interactive retry, ≤3 rounds).
        Falls back to a hint-based default if the response is unparseable.
        """
        skill_context = _format_skills(retrieved_skills)
        skill_ids = [s.skill_id for s in retrieved_skills]

        system = _SYSTEM_TEMPLATE.format(skill_context=skill_context)
        user_text = _build_user_text(prompt_input, failed_prompts)

        try:
            raw = self._mllm.complete(
                system=system,
                user_text=user_text,
                image_path=prompt_input.image_path if prompt_input.image_path.exists() else None,
            )
            action = _parse_action(raw, skill_ids)
        except Exception as exc:
            logger.warning(
                "PromptAgent MLLM error (episode=%s): %s — using fallback",
                prompt_input.episode_id, exc,
            )
            action = _fallback_action(prompt_input, skill_ids)

        return action


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_skills(sections: list[SkillSection]) -> str:
    if not sections:
        return "(no skill context retrieved — rely on the Hard Contract above)"
    parts = []
    for s in sections:
        parts.append(f"[{s.skill_id}]\n{s.body}")
    return "\n\n---\n\n".join(parts)


def _build_user_text(inp: PromptInput, failed_prompts: "list[str] | None" = None) -> str:
    hint_line = ""
    if inp.text_hint:
        if inp.mode == "oracle_target":
            hint_line = f"\nOracle target label: {inp.text_hint}"
        else:
            hint_line = f"\nSemantic hint: {inp.text_hint}"
    text = _USER_TEMPLATE.format(
        verb=inp.verb,
        role=inp.role,
        mode=inp.mode,
        hint_line=hint_line,
    )
    if failed_prompts:
        history = "\n".join(f"  - '{p}'" for p in failed_prompts)
        text += _RETRY_SUFFIX.format(history=history)
    return text


def _parse_action(raw: str, fallback_skill_ids: list[str]) -> PromptAction:
    """Parse the MLLM response JSON into a PromptAction."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    try:
        d: dict[str, Any] = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            d = json.loads(m.group(0))
        else:
            raise ValueError(f"No JSON object found in response: {text[:200]}")

    prompt = str(d.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Empty prompt in MLLM response")

    raw_type = str(d.get("prompt_type", "visual_description"))
    prompt_type: PromptType = raw_type if raw_type in (
        "visual_description", "relation_anchor", "collective", "spatial", "oracle"
    ) else "visual_description"

    retrieved_ids = d.get("retrieved_skill_ids")
    if not isinstance(retrieved_ids, list):
        retrieved_ids = fallback_skill_ids

    return PromptAction(
        prompt=prompt,
        prompt_type=prompt_type,
        target_count=int(d.get("target_count", 1)),
        rationale=str(d.get("rationale", "")),
        retrieved_skill_ids=retrieved_ids,
    )


def _fallback_action(inp: PromptInput, skill_ids: list[str]) -> PromptAction:
    if inp.text_hint and inp.mode != "role_only":
        prompt = inp.text_hint.split()[0] if inp.text_hint.split() else "object"
    else:
        prompt = "person" if inp.role in (
            "agent", "victim", "entity", "police", "person", "attacker",
        ) else "object"
    return PromptAction(
        prompt=prompt,
        prompt_type="visual_description",
        target_count=1,
        rationale="fallback: MLLM parse error",
        retrieved_skill_ids=skill_ids,
    )
