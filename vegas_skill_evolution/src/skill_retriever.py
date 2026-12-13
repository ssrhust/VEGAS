"""Rule-based skill retrieval, keyed by OBJECT TYPE x CARDINALITY.

The skill is organised by the lowest-level described object (person, vehicle,
sign, ...) and cardinality (individual / group), NOT by event role — roles do
not align across datasets. Retrieval order:
  1. shared.*                — always included
  2. cardinality.<card>      — individual | group
  3. object.<type>           — the described object's type

object_type / cardinality are classified from a descriptive text — ideally the
hint noun PLUS the LLM's own description of the boxed object (hints can be wrong,
so the two are matched together). The role is never used.
"""

from __future__ import annotations

import logging

from .object_taxonomy import classify_cardinality, classify_object_type
from .schemas import EpisodeMode, SkillSection
from .skill_store import SkillStore

logger = logging.getLogger(__name__)


class SkillRetriever:
    """Retrieve SkillSections by (object_type, cardinality)."""

    def __init__(self, store: SkillStore) -> None:
        self._store = store

    def retrieve_for(self, object_type: str, cardinality: str) -> list[SkillSection]:
        """Core retrieval: shared.* + refinement.* + cardinality.<card> + object.<type>."""
        seen: set[str] = set()
        result: list[SkillSection] = []
        for group in (
            self._store.get_shared(),
            self._store.get_refinement(),   # always-included feedback-loop policy
            self._store.get_cardinality(cardinality),
            self._store.get_object(object_type),
        ):
            for section in group:
                if section.skill_id not in seen:
                    result.append(section)
                    seen.add(section.skill_id)
        logger.debug(
            "Retrieved %d skills for object=%s cardinality=%s: %s",
            len(result), object_type, cardinality, [s.skill_id for s in result],
        )
        return result

    def retrieve(
        self,
        verb: str,
        role: str,
        text_hint: str | None = None,
        mode: EpisodeMode = "role_hint",
        description: str = "",
        n_gt: int = 1,
    ) -> list[SkillSection]:
        """Classify (object_type, cardinality) from the noun + optional LLM box
        description, then retrieve. ``verb``/``role`` are accepted for caller
        compatibility but NOT used for classification (roles do not transfer).
        """
        text = " ".join(x for x in (text_hint or "", description) if x).strip()
        object_type = classify_object_type(text)
        cardinality = classify_cardinality(text, n_gt=n_gt)
        return self.retrieve_for(object_type, cardinality)

    def format_context(self, sections: list[SkillSection]) -> str:
        """Render retrieved skill sections as a single markdown string for the prompt."""
        if not sections:
            return "(no skill context retrieved)"
        parts: list[str] = []
        for s in sections:
            parts.append(f"[{s.skill_id}]\n{s.body}")
        return "\n\n---\n\n".join(parts)

    def skill_ids(self, sections: list[SkillSection]) -> list[str]:
        return [s.skill_id for s in sections]
