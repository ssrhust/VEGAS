"""Parse and serve skill sections from the skill markdown file.

Skills are delimited by HTML comment markers:

    <!-- skill:general.visible_form_bias -->
    ## General: Visible-Form Bias
    ...body text...

    <!-- skill:role.agent -->
    ## Role: agent
    ...body text...

Each section runs from its opening marker to the next ``<!-- skill:... -->``
marker (or EOF).  The first markdown heading within the section is its title.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .schemas import SkillSection

logger = logging.getLogger(__name__)

_SKILL_MARKER_RE = re.compile(r"<!--\s*skill:([\w.\-]+)\s*-->")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


class SkillStore:
    """Loads and caches skill sections from a single markdown file."""

    def __init__(self, skill_path: Path) -> None:
        self._path = Path(skill_path)
        self._sections: list[SkillSection] = []
        self._id_index: dict[str, SkillSection] = {}
        self._loaded = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, *, force: bool = False) -> None:
        """Parse the skill file.  Call once at startup; use force=True to reload."""
        if self._loaded and not force:
            return
        raw = self._path.read_text(encoding="utf-8")
        self._sections = _parse_sections(raw)
        self._id_index = {s.skill_id: s for s in self._sections}
        self._loaded = True
        logger.debug("Loaded %d skill sections from %s", len(self._sections), self._path.name)

    def reload(self) -> None:
        self.load(force=True)

    def all_skills(self) -> list[SkillSection]:
        self._ensure_loaded()
        return list(self._sections)

    def get(self, skill_id: str) -> SkillSection | None:
        self._ensure_loaded()
        return self._id_index.get(skill_id)

    def get_by_prefix(self, prefix: str) -> list[SkillSection]:
        """Return all skills whose ID starts with ``prefix``."""
        self._ensure_loaded()
        return [s for s in self._sections if s.skill_id.startswith(prefix)]

    # --- object-type x cardinality organisation (new schema) ---------
    def get_shared(self) -> list[SkillSection]:
        return self.get_by_prefix("shared.")

    def get_refinement(self) -> list[SkillSection]:
        # Cross-cutting FEEDBACK-LOOP rules (how to react to SAM3's response:
        # 0 boxes -> relax; too many -> discriminate; wrong region -> re-anchor).
        # Always retrieved, like shared.*, so the loop policy applies to every target.
        return self.get_by_prefix("refinement.")

    def get_cardinality(self, cardinality: str) -> list[SkillSection]:
        return self.get_by_prefix(f"cardinality.{cardinality}")

    def get_object(self, object_type: str) -> list[SkillSection]:
        return self.get_by_prefix(f"object.{object_type}")

    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def _parse_sections(text: str) -> list[SkillSection]:
    """Split markdown text into SkillSection objects using skill marker comments."""
    sections: list[SkillSection] = []

    # Find all marker positions
    markers = [(m.group(1), m.end()) for m in _SKILL_MARKER_RE.finditer(text)]
    if not markers:
        logger.warning("No <!-- skill:... --> markers found in skill file")
        return sections

    for idx, (skill_id, body_start) in enumerate(markers):
        body_end = markers[idx + 1][1] - len(markers[idx + 1][0]) - 20 if idx + 1 < len(markers) else len(text)
        # Walk back to the start of the comment line for a clean boundary
        body_end = _find_section_end(text, body_start, markers, idx)
        body = text[body_start:body_end].strip()
        title = _extract_title(body) or skill_id
        sections.append(SkillSection(skill_id=skill_id, title=title, body=body))

    return sections


def _find_section_end(text: str, body_start: int, markers: list, current_idx: int) -> int:
    """Find where the current section ends (start of next marker comment line)."""
    if current_idx + 1 >= len(markers):
        return len(text)
    next_marker_body_start = markers[current_idx + 1][1]
    # Walk backwards to find the start of the <!-- skill:... --> comment
    search_from = next_marker_body_start - 1
    # Find the newline before the comment tag
    newline_pos = text.rfind("\n", 0, search_from)
    if newline_pos < body_start:
        return next_marker_body_start
    # Check if the line contains our marker
    line = text[newline_pos:next_marker_body_start]
    if "<!-- skill:" in line:
        return newline_pos
    return next_marker_body_start


def _extract_title(body: str) -> str | None:
    m = _HEADING_RE.search(body)
    return m.group(1).strip() if m else None
