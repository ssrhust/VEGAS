"""Load canonical annotation records and produce GroundingEpisode objects.

Annotation format (per-image):
    {
      "image_id.jpg": {
        "verb": "throwing",
        "bb": {
          "agent": [x1, y1, x2, y2],   // -1 values = not grounded
          "item":  [x1, y1, x2, y2],
          ...
        },
        "frames": [
          {"agent": ["person", "n10787470"], "item": ["ball", "n02782778"], ...},
          ...  // one entry per annotator (typically 3)
        ]
      }
    }
"""

from __future__ import annotations

import json
import logging
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .schemas import BBox, EpisodeMode, GroundingEpisode

logger = logging.getLogger(__name__)

# Roles that are purely abstract / not visually grounded
_SKIP_ROLES: frozenset[str] = frozenset({"cause", "purpose", "result", "manner"})

# Sentinel for missing noun annotation
_NULL_NOUN = "[Null]"

# Synset → readable word. Some annotation sources store bare WordNet synset ids in
# frames (e.g. "n05564590"), which are meaningless as a text hint to the MLLM.
# imsitu_space.json (shipped alongside train/dev/test.json) maps each synset to
# its glosses; we resolve to the first gloss word so hints are concrete.
_SYNSET_RE = re.compile(r"^n\d{6,}$")
_GLOSS_CACHE: dict[str, dict[str, str]] = {}


def _load_noun_glosses(jsons_dir: Path) -> dict[str, str]:
    """Load (cached) synset→first-gloss-word map from imsitu_space.json."""
    key = str(jsons_dir)
    if key in _GLOSS_CACHE:
        return _GLOSS_CACHE[key]
    path = jsons_dir / "imsitu_space.json"
    mapping: dict[str, str] = {}
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                space = json.load(f)
            for sid, info in space.get("nouns", {}).items():
                gloss = info.get("gloss") or []
                if gloss:
                    # First gloss is the most common word; normalise underscores.
                    mapping[sid] = str(gloss[0]).replace("_", " ").strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load noun glosses from %s: %s", path, exc)
    else:
        logger.warning("imsitu_space.json not found at %s; hints stay as synsets", path)
    _GLOSS_CACHE[key] = mapping
    return mapping


def _resolve_noun(noun: str | None, glosses: dict[str, str]) -> str | None:
    """Resolve a bare synset id to its concrete word; pass other strings through."""
    if noun is None:
        return None
    if _SYNSET_RE.match(noun):
        return glosses.get(noun, noun)  # fall back to raw id if unmapped
    return noun


# Human age/child subtypes that SAM3 detects poorly as the subtype WORD — it reads
# surface appearance (a child is still a person shape), but "boy"/"baby" themselves
# return few or zero boxes. Generalise the hint to "person" so the agent prompts the
# visible surface form. "man"/"woman"/"person" are kept (visible adult-human forms).
# Animals/objects as agent are rare and left to the agent's surface-form rule.
_HUMAN_SUBTYPES: frozenset[str] = frozenset({
    "baby", "infant", "newborn", "toddler", "child", "kid", "youngster",
    "boy", "girl", "schoolboy", "schoolgirl", "youngster", "youth",
    "adolescent", "teenager", "teen", "juvenile", "minor", "tot", "tyke",
})


# Generic surface words that are already SAM3-friendly — never rewrite these.
_GENERIC_SURFACE: frozenset[str] = frozenset({
    "person", "people", "man", "woman", "men", "women", "child", "animal",
    "dog", "bird", "object", "ball", "car", "truck", "vehicle", "hand",
})

# Learned noun->surface-form rewrites, mined deterministically from solved trial
# pairs (skills/noun_rewrites.json). This is how the curator DELIVERS: an
# enforceable rewrite applied to the hint in code, not prose the frozen agent
# may ignore. Cached per path.
_REWRITES_CACHE: dict[str, dict[str, str]] = {}


def _load_noun_rewrites(skill_path: Path) -> dict[str, str]:
    """Load (cached) learned noun rewrites living next to the skill file."""
    path = skill_path.parent / "noun_rewrites.json"
    key = str(path)
    if key in _REWRITES_CACHE:
        return _REWRITES_CACHE[key]
    mapping: dict[str, str] = {}
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
            mapping = {str(k).strip().lower(): str(v).strip()
                       for k, v in raw.items() if str(k).strip() and str(v).strip()}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load noun_rewrites from %s: %s", path, exc)
    _REWRITES_CACHE[key] = mapping
    return mapping


def is_generic_surface(word: str | None) -> bool:
    """True if the word is already a generic SAM3-friendly surface noun."""
    return bool(word) and word.strip().lower() in _GENERIC_SURFACE


# Collective / plural human hints. SAM3 does not understand plurality, so a bare
# plural ("people", "men") boxes one individual; map these to a MASS phrase that
# names the group as ONE region. (man/woman singular are NOT here.)
_COLLECTIVE_HINTS: frozenset[str] = frozenset({
    "people", "peoples", "team", "teams", "crowd", "crowds", "group", "groups",
    "audience", "audiences", "players", "men", "women", "soldiers", "crew",
    "gang", "mob", "congregation", "choir", "orchestra", "spectators",
    "protesters", "protestors", "demonstrators", "marchers", "troops",
})
_COLLECTIVE_FORM = "group of people"


def _generalize_noun(word: str | None, rewrites: dict[str, str] | None = None) -> str | None:
    """Map a poorly-detected sub-category word to a visible surface form.

    Order: collective/plural human words -> 'group of people' (SAM3 ignores
    plurality); hardcoded human age/child subtypes -> 'person'; then the learned
    rewrite table (syringe/porpoise/...) discovered by trial mining.
    """
    if not word:
        return word
    key = word.strip().lower()
    if key in _COLLECTIVE_HINTS:
        return _COLLECTIVE_FORM
    if key in _HUMAN_SUBTYPES:
        return "person"
    if rewrites and key in rewrites:
        return rewrites[key]
    return word


def _parse_bbox(raw: Any) -> BBox | None:
    """Parse a raw bbox value into BBox, returning None if invalid/unannotated."""
    # Handle nested list (multiple annotators' boxes) — take first valid entry
    if isinstance(raw, list) and raw and isinstance(raw[0], (list, tuple)):
        for entry in raw:
            result = _parse_bbox(entry)
            if result is not None:
                return result
        return None

    if not isinstance(raw, (list, tuple)) or len(raw) < 4:
        return None
    try:
        coords = [float(c) for c in raw[:4]]
    except (TypeError, ValueError):
        return None
    # -1 sentinel means the role is not grounded in this image
    if any(c < 0 for c in coords):
        return None
    # Degenerate box
    if coords[2] <= coords[0] or coords[3] <= coords[1]:
        return None
    return BBox(x1=coords[0], y1=coords[1], x2=coords[2], y2=coords[3])


def _majority_noun(
    frames: list[dict[str, Any]],
    role: str,
    glosses: dict[str, str] | None = None,
) -> str | None:
    """Return the majority-vote noun for a role across annotator frames.

    Annotators often give DIFFERENT synsets for the same thing (e.g. 'plow horse'
    and 'horse'). Voting on the raw synset splits those and a minority label can
    win on a tie (the 'man'-for-a-horse bug). When ``glosses`` is available we
    resolve each vote to its gloss and tally by the HEAD WORD (last token), so
    'plow horse' + 'horse' merge to 'horse' and the true majority wins. The
    shortest gloss matching the winning head is returned (prefers 'horse' over
    'plow horse', but keeps a compound when it is the only vote).
    """
    raw: list[str] = []
    for frame in frames:
        entry = frame.get(role)
        if not entry:
            continue
        # entry is ["noun_string", "synset_id"] or just a string
        noun = str(entry[0] if isinstance(entry, (list, tuple)) else entry).strip()
        if noun and noun != _NULL_NOUN:
            raw.append(noun)
    if not raw:
        return None
    if not glosses:
        return Counter(raw).most_common(1)[0][0]

    words = [_resolve_noun(sid, glosses) or sid for sid in raw]
    heads = [w.split()[-1].lower() for w in words]
    top_head = Counter(heads).most_common(1)[0][0]
    matching = [w for w in words if w.split()[-1].lower() == top_head]
    return min(matching, key=len)


def _make_text_hint(noun: str | None, mode: EpisodeMode) -> str | None:
    """Derive the text_hint given the mode and annotated noun."""
    if noun is None:
        return None
    if mode == "role_only":
        return None
    if mode == "role_hint":
        # Noun as a loose semantic hint — PromptAgent should translate to visual form
        return noun
    if mode == "oracle_target":
        # More direct framing — PromptAgent may use this label more literally
        return noun
    return None


def load_episodes(
    annotation_path: Path,
    images_dir: Path,
    *,
    mode: EpisodeMode = "role_hint",
    include_roles: set[str] | None = None,
    skip_roles: set[str] = _SKIP_ROLES,
    require_noun: bool = True,
    max_episodes: int | None = None,
    rewrites: dict[str, str] | None = None,
) -> list[GroundingEpisode]:
    """Load an annotation JSON and produce one episode per grounded image-role pair.

    Args:
        annotation_path: Path to an annotation JSON file.
        images_dir:       Directory containing the image files (e.g. images/).
        mode:             Episode mode controlling what text_hint is exposed.
        include_roles:    Whitelist of roles to include; None = all valid roles.
        skip_roles:       Roles to exclude (default: abstract roles).
        require_noun:     Skip episodes without a valid noun annotation.
        max_episodes:     Randomly subsample to this many episodes if set.

    Returns:
        List of GroundingEpisode objects (gt_bbox populated; text_hint NOT stored here —
        call ``make_prompt_input`` in the runner to derive it from mode).
    """
    with open(annotation_path, encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)

    # Resolve bare synset nouns to readable words via the sibling imsitu_space.json.
    glosses = _load_noun_glosses(annotation_path.parent)

    episodes: list[GroundingEpisode] = []
    skipped_no_bbox = 0
    skipped_no_noun = 0

    for image_id, ann in data.items():
        verb = str(ann.get("verb", "")).strip()
        bb: dict[str, Any] = ann.get("bb", {})
        frames: list[dict[str, Any]] = ann.get("frames", [])

        for role, raw_bbox in bb.items():
            if role in skip_roles:
                continue
            if include_roles is not None and role not in include_roles:
                continue

            gt_bbox = _parse_bbox(raw_bbox)
            if gt_bbox is None:
                skipped_no_bbox += 1
                continue

            noun = _generalize_noun(_resolve_noun(_majority_noun(frames, role, glosses), glosses), rewrites)
            if require_noun and noun is None:
                skipped_no_noun += 1
                continue

            episodes.append(GroundingEpisode(
                episode_id=f"{image_id}::{role}",
                image_id=image_id,
                image_path=images_dir / image_id,
                verb=verb,
                role=role,
                noun=noun,
                gt_bbox=gt_bbox,
            ))

    logger.info(
        "Loaded %d episodes from %s (skipped: %d no-bbox, %d no-noun)",
        len(episodes), annotation_path.name, skipped_no_bbox, skipped_no_noun,
    )

    if max_episodes is not None and max_episodes < len(episodes):
        episodes = random.sample(episodes, max_episodes)
        logger.info("Subsampled to %d episodes", len(episodes))

    return episodes


def make_prompt_input(episode: GroundingEpisode, mode: EpisodeMode) -> "PromptInput":  # noqa: F821
    """Construct a PromptInput from a GroundingEpisode, applying the mode transformation.

    This is the ONLY place where gt_bbox is touched before being stripped.
    The returned PromptInput contains no GT information.
    """
    from .schemas import PromptInput  # local import to avoid circularity

    text_hint = _make_text_hint(episode.noun, mode)
    return PromptInput(
        episode_id=episode.episode_id,
        image_id=episode.image_id,
        image_path=episode.image_path,
        verb=episode.verb,
        role=episode.role,
        text_hint=text_hint,
        mode=mode,
    )
