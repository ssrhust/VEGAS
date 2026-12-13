"""Scan–Mine–Revise component: propose the next VEGAS skill revision."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from .mllm_client import MLLMClientBase
from .reflector import FailureCase, FailureSummary

logger = logging.getLogger(__name__)

# Image-specific tokens that must NOT enter a generalisable noun rewrite (a rewrite
# keyed on a noun should hold across images, so colours/positions are excluded).
_IMAGE_SPECIFIC_TOKENS: frozenset[str] = frozenset({
    "red", "blue", "green", "black", "white", "yellow", "dark", "brown",
    "orange", "pink", "purple", "grey", "gray", "left", "right", "leftmost",
    "rightmost", "foreground", "background", "top", "bottom", "front", "behind",
})


def update_noun_rewrites(outcomes: list, skill_path: "Path | str", max_words: int = 3) -> dict:
    """Deterministically learn noun->surface-form rewrites from solved trial pairs.

    This is the curator's ENFORCEABLE delivery channel: instead of prose the frozen
    agent may ignore, a solved trial whose hint is a SPECIFIC noun (e.g. 'syringe')
    and whose winning prompt is a short, generalisable surface form (e.g. 'metal
    needle') becomes a code-applied rewrite hint->form in skills/noun_rewrites.json.

    A rewrite is learned only when ALL hold: the case was solved; the hint is a
    specific noun (not already a generic surface word or a hardcoded human subtype);
    the winning prompt differs from the hint, is <= max_words, and contains no
    image-specific colour/position token. Returns the newly added rewrites.
    """
    from .annotation_loader import is_generic_surface, _HUMAN_SUBTYPES, _COLLECTIVE_FORM

    path = Path(skill_path).parent / "noun_rewrites.json"
    existing: dict[str, str] = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            existing = {}

    added: dict[str, str] = {}
    for o in outcomes:
        if not getattr(o, "solved", False):
            continue
        hint = str(getattr(o, "hint", "") or "").strip().lower()
        best = str(getattr(o, "best_prompt", "") or "").strip()
        if not hint or not best:
            continue
        if is_generic_surface(hint) or hint in _HUMAN_SUBTYPES:
            continue  # already SAM3-friendly / handled deterministically
        # Never key a rewrite on an ALREADY-generalised form (e.g. the collective
        # form 'group of people'): a single image where it overshoots would learn
        # a rule that undoes the generalisation everywhere.
        if hint == _COLLECTIVE_FORM or hint.startswith(("group of", "crowd of")):
            continue
        if hint == best.lower() or hint in existing:
            continue
        words = best.lower().split()
        if len(words) > max_words:
            continue  # too long -> likely image-specific, won't generalise
        if any(w in _IMAGE_SPECIFIC_TOKENS for w in words):
            continue  # colour/position cue -> not a reusable noun rewrite
        existing[hint] = best
        added[hint] = best

    if added:
        path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Learned %d noun rewrite(s) -> %s: %s", len(added), path.name, added)
    return added

_SYSTEM_CASE_ANALYSIS = """\
You are analyzing a SAM3 visual grounding failure.
SAM3 is a segmentation model that detects objects in images given a short text prompt.

Your job: given the failure details and the image, explain in 2-3 sentences:
1. What the correct target visually looks like in this image (be specific).
2. Why the prompt that was used failed to find it.
3. What a better SAM3 prompt (≤ 6 words, visible-form only) would be.

Be concrete and visual. Do NOT use abstract role names or event ontology terms.
"""

_SYSTEM_PATCH = """\
You are an expert in visual grounding and prompt engineering for SAM3 (Segment Anything Model 3).
Your task is to improve a prompting skill by proposing targeted edits based on concrete visual failure analyses.

The skill is a markdown document organised by OBJECT TYPE × CARDINALITY.
Each section is identified by a <!-- skill:id --> marker.

Rules for prompts inside the skill:
- SAM3 prompts ≤ 6 words; visible-form language only.
- Do not reference test-set statistics, dataset names, or bounding boxes.

ALLOWED SECTION IDs — hard constraint (do not violate):
You may ONLY edit sections whose skill_id starts with:
  shared.*         — cross-cutting rules (contract, descriptor choice, length)
  refinement.*     — FEEDBACK-LOOP policy: how the controller should REACT to SAM3's
                     response across rounds (these sections are ALWAYS retrieved, so
                     they apply to every target). Put loop-aware, conditional rules
                     here, e.g. refinement.miss ("if a query returns 0 boxes, drop the
                     most specific modifier and retry the barer noun"), refinement.over
                     ("if it returns far more boxes than expected, add ONE discriminator
                     or switch cardinality"), refinement.wrong ("if the box is in the
                     wrong place, re-anchor to a co-located visible landmark"). Prefer
                     this namespace for ANY "if X happens, then refine toward Y" rule
                     instead of burying it inside a single object.<type> section.
  cardinality.*    — individual / group prompting strategies
  object.*         — rules specific to an object type. Existing types:
                     person, covered_body, sign, vehicle, weapon, structure,
                     tool (handheld: phone, radio, document, baton),
                     goods (cargo / bulk material / container / substance),
                     money (cash / banknote), target (attack-struck place/object),
                     object (GENERIC FALLBACK ONLY).

FORBIDDEN:
  role.*           — forbidden (old taxonomy, no longer used)
  general.*        — forbidden (old taxonomy, no longer used)
  verb_role.*      — forbidden (never use verb-specific sections)

FALLBACK DIVERSITY (so the multi-query feedback loop actually pays off):
Production grounds with a best-of-k loop, so a rule's fallback wordings MUST be
GENUINELY DIFFERENT strategies -- e.g. a barer noun, a DIFFERENT visible attribute,
a co-located anchor, or a different cardinality -- NOT paraphrases of the same
phrase. If a rule's fallbacks are near-duplicates, best-of-k collapses to one-shot
and the loop adds nothing; diverse fallbacks let later rounds explore and recover
misses. When you add or edit a rule that lists alternative prompts, make each
alternative attack the failure from a distinct angle.

Every lesson, even one drawn from a single failure, MUST be distilled into a
general principle that holds across verbs. Do not memorise individual verb cases.
Prefer editing the most specific existing section; only add a "new_sections" entry
for a genuinely new cross-cutting principle not covered by any existing section.
A new section's skill_id MUST start with "shared.", "refinement.", "cardinality.", or "object.".

SECTION ROUTING (hard requirement — production routes by object type, so a rule in
the wrong section never reaches its targets):
- Route each rule to the object.<type> section matching the FAILING TARGET'S visible
  class, classified from the per-case visual analyses: rifle/knife/gun → object.weapon;
  phone/handset/radio/document/baton → object.tool; cargo/crate/bulk material/container
  → object.goods; cash/banknote → object.money; banner/placard/flag → object.sign;
  building/bridge/monument → object.structure; a live human → object.person.
- object.object is a LAST-RESORT fallback: write there ONLY when the target fits no
  specific type above. NEVER put weapon/sign/tool/goods/money/structure rules into
  object.object.

GENERALITY & SCOPE-GATING (hard requirement — over-specialization is the #1 failure mode):
- The bare-noun-first default is the primary path and MUST be preserved. Never let a
  new rule replace or override the simple prompt for common cases.
- A specialized rule is a FALLBACK: scope it to fire ONLY when the bare/simple prompt
  returns zero or wrong boxes. Phrase it as "if <bare prompt> misses, then ...".
- A new rule must add net coverage WITHOUT regressing targets the simple prompt already
  hits. If you cannot state which failing subtype it rescues, do not add it.
- When a section is already large/saturated, prefer making an existing rule MORE GENERAL
  over appending yet another narrow row. Adding narrow rows to a saturated section is
  the over-specialization trap and will be rejected by the gate.

Output format — return ONLY a raw JSON object, NO markdown fences (no ```json), no explanation:
{
  "changes": [
    {
      "skill_id": "object.person",
      "new_body": "Updated section body here (markdown, no heading line needed)"
    }
  ],
  "new_sections": [
    {
      "skill_id": "object.animal",
      "title": "Object: animal",
      "new_body": "New section body here"
    }
  ],
  "reasoning": "One sentence explaining what changed and why"
}

- Only include sections that actually need changing in "changes".
- Sections not mentioned are kept unchanged.
- "new_body": body text only — no <!-- skill:... --> marker, no ## heading.
- CRITICAL: Inside JSON string values use single quotes ('like this') instead of
  double quotes for any quoted examples. Never leave unescaped double quotes inside
  a JSON string value.
"""


class SkillCurator:
    def __init__(
        self,
        mllm: MLLMClientBase,
        locked_path: Path,
        candidate_path: Path,
    ) -> None:
        self._mllm = mllm
        self._locked_path = Path(locked_path)
        self._candidate_path = Path(candidate_path)
        # Populated by propose(); read by the training loop for instrumentation.
        self.last_diff_stats: dict = {}
        self.last_diff: "dict | None" = None

    # ------------------------------------------------------------------
    def propose(
        self,
        failure_summary: FailureSummary,
        image_dir: "Path | None" = None,
        prior_lessons: str = "",
        seed_knowledge: str = "",
    ) -> str:
        """Map-reduce skill improvement.

        Phase 1 (Map): For each failure case, call LLM with the image to get
                        a concrete visual analysis of what went wrong.
        Phase 2 (Reduce): Aggregate all analyses and call LLM once more to
                           produce a JSON diff of skill changes.

        ``prior_lessons`` carries diff post-mortems from previously REJECTED
        candidates (over-specialization / too-vague diagnoses), so the curator
        avoids repeating the same mistake and calibrates rule generality.
        """

        locked_skill = self._locked_path.read_text(encoding="utf-8")

        # ── Phase 1: per-case visual analysis ──────────────────────────
        case_analyses: list[str] = []
        for i, case in enumerate(failure_summary.failure_cases):
            image_path = self._resolve_image(case, image_dir)
            user_text = (
                f"Event verb: {case.verb}\n"
                f"Role to locate: {case.role}\n"
                f"Text hint: '{case.hint}'\n"
                f"SAM3 prompt used: '{case.prompt_used}'\n"
                f"LLM rationale: '{case.rationale}'\n"
                f"Failure type: {case.failure_type}  IoU={case.iou:.3f}\n"
                f"Ground-truth bbox: {[round(v) for v in case.gt_bbox] if case.gt_bbox else 'n/a'}\n"
                f"Predicted bbox: {[round(v) for v in case.pred_bbox] if case.pred_bbox else 'none'}\n"
            )
            if image_path:
                user_text += "\nThe image is attached. Analyze the visual content."
            else:
                user_text += "\n(No image available — reason from the bbox coordinates.)"

            try:
                analysis = self._mllm.complete(
                    system=_SYSTEM_CASE_ANALYSIS,
                    user_text=user_text,
                    image_path=image_path,
                    max_tokens=8192,
                )
                label = f"Case {i+1}: {case.episode_id}"
                case_analyses.append(f"### {label}\n{analysis.strip()}")
                logger.info("Case analysis %d/%d done: %s",
                            i + 1, len(failure_summary.failure_cases), case.episode_id)
            except Exception as exc:
                logger.warning("Case analysis failed for %s: %s", case.episode_id, exc)

        # ── Phase 2: aggregate → patch proposal ────────────────────────
        analyses_text = "\n\n".join(case_analyses) if case_analyses else "(no case analyses)"

        # Positive evidence: prompts that actually localised the target when
        # tried against real SAM3 (from PromptTrialSearch). This tells the
        # curator what WORKS, not just what failed.
        trial_block = ""
        outcomes = getattr(failure_summary, "trial_outcomes", None) or []
        useful = [o for o in outcomes if getattr(o, "best_iou", 0) > getattr(o, "failed_iou", 0)]
        if useful:
            evidence = "\n\n".join(o.as_curator_evidence() for o in useful)
            n_solved = sum(1 for o in useful if getattr(o, "solved", False))
            trial_block = (
                "## Grounding refinement trajectories (multi-round feedback loop vs real SAM3)\n\n"
                f"For the failures below, the grounder was driven through a FEEDBACK LOOP: a "
                f"prompt was tried, scored by IoU vs the ground-truth box, and refined across "
                f"rounds until it hit (or the budget ran out). {n_solved}/{len(useful)} reached "
                f"a full hit. Each entry shows the attempt TRAJECTORY -- how the prompt changed "
                f"and how IoU responded round by round.\n\n"
                f"Production grounds with this SAME loop, so do NOT just copy the final winning "
                f"prompt. Study the TRAJECTORY across the cases: what KIND of change moved IoU "
                f"up (e.g. dropping an over-qualified modifier, falling back to a barer noun, "
                f"adding a discriminator, switching cardinality). Encode that REFINEMENT "
                f"STRATEGY as ONE general, loop-aware rule in the appropriate section -- prefer "
                f"a CONDITIONAL form (\"if a query like X returns 0/low-IoU boxes, refine toward "
                f"Y\") so the controller can apply it live during the feedback loop. Never write "
                f"a verb_role.* entry:\n\n"
                f"{evidence}\n\n"
            )

        # Proven, hand-built SAM3-usage rules the curator should BUILD ON instead
        # of rediscovering. This is positive prior knowledge, distinct from
        # rejected-candidate lessons.
        seed_block = ""
        if seed_knowledge.strip():
            seed_block = (
                "## PROVEN PRODUCTION RULES — build on these, do NOT rediscover\n\n"
                "The following SAM3-usage rules are validated production rules. "
                "Treat them as a trusted prior: prefer to EXTEND or "
                "SPECIALISE them for the observed failures rather than contradict "
                "them; only override one if the evidence below clearly shows it "
                "fails. Encode any new rule in the SAME section schema.\n\n"
                f"{seed_knowledge.strip()}\n\n"
            )

        lessons_block = ""
        if prior_lessons.strip():
            lessons_block = (
                "## Lessons from PREVIOUSLY REJECTED candidates (do NOT repeat)\n\n"
                "Earlier skill edits were rejected because they hurt the validation set. "
                "Each entry says what went wrong and how to fix the rule's GENERALITY. "
                "Apply this directly: if a past edit over-specialized and lost "
                "generalization, write the new rule MORE GENERAL or SCOPE it to fire only "
                "when the simple prompt fails; if a past edit was too vague, make it MORE "
                "SPECIFIC with concrete visible-form examples.\n\n"
                f"{prior_lessons.strip()}\n\n"
            )

        user_prompt = (
            "Below is the current locked skill:\n\n"
            f"```markdown\n{locked_skill}\n```\n\n"
            "## Statistical failure summary\n\n"
            f"{failure_summary.raw_text}\n\n"
            "## Per-case visual analyses\n\n"
            f"{analyses_text}\n\n"
            f"{seed_block}"
            f"{trial_block}"
            f"{lessons_block}"
            "Based on the above evidence, return ONLY the JSON diff. "
            "When verified working prompts are provided, encode their concrete patterns. "
            "Heed the lessons from rejected candidates to calibrate rule generality. "
            "Only include sections that need changing."
        )

        raw = self._mllm.complete(
            system=_SYSTEM_PATCH,
            user_text=user_prompt,
            image_path=None,
            max_tokens=8192,
        )

        patched, diff, stats = _apply_patch(locked_skill, raw)
        # candidate.md = full patched skill (used by the validation gate)
        self._candidate_path.write_text(patched, encoding="utf-8")
        # candidate.json = raw parsed diff (used for surgical promotion)
        diff_path = self._candidate_path.with_suffix(".json")
        raw_dump_path = self._candidate_path.with_suffix(".rawfail.txt")
        if diff is not None:
            diff_path.write_text(
                json.dumps(diff, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if raw_dump_path.exists():
                raw_dump_path.unlink()  # clear stale failure dump after a success
        else:
            # Parse failed — dump the raw LLM output so the failure can be diagnosed
            raw_dump_path.write_text(raw, encoding="utf-8")
            logger.warning("SkillCurator: raw output dumped to %s", raw_dump_path)
            if diff_path.exists():
                diff_path.unlink()  # remove stale diff from previous episode
        logger.info(
            "Curator diff: proposed=%d applied=%d dropped=%d applied_sections=%s",
            stats["n_diff_changes"], stats["n_applied_changes"],
            stats["n_dropped_changes"], stats["applied_sections"],
        )
        if stats["n_dropped_changes"]:
            logger.warning("Curator DROPPED %d edit(s): %s",
                           stats["n_dropped_changes"], stats["dropped_changes"])
        # Stash for the caller (run_evolve_skills logs these per episode).
        self.last_diff_stats = stats
        self.last_diff = diff
        return patched

    # ------------------------------------------------------------------
    def _resolve_image(
        self,
        case: "FailureCase",
        image_dir: "Path | None",
    ) -> "Path | None":
        from pathlib import Path as _Path
        if case.image_path and case.image_path.exists():
            return case.image_path
        if image_dir and case.episode_id:
            image_id = case.episode_id.split("::")[0]
            candidate = _Path(image_dir) / image_id
            if candidate.exists():
                return candidate
        return None


# ---------------------------------------------------------------------------
# Patch logic
# ---------------------------------------------------------------------------

_MARKER_RE = re.compile(r"<!--\s*skill:([\w.\-]+)\s*-->")
_HEADING_RE = re.compile(r"^#{1,6}\s+.+$", re.MULTILINE)


def _repair_json_quotes(text: str) -> str:
    """Escape unescaped double quotes and literal newlines inside JSON string values.

    Some VLMs write 'word' inside JSON string values with unescaped
    double quotes, making json.loads() fail. This scanner walks the JSON
    character-by-character and escapes any quote that is NOT followed by a
    JSON structural character (,:{}[]) or end-of-input.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch != '"':
            out.append(ch)
            i += 1
            continue
        # Opening quote of a JSON string
        out.append('"')
        i += 1
        while i < n:
            c = text[i]
            if c == '\\':
                out.append(c)
                i += 1
                if i < n:
                    out.append(text[i])
                    i += 1
            elif c == '\n':
                out.append('\\n')
                i += 1
            elif c == '\r':
                i += 1  # skip bare CR
            elif c == '"':
                # Peek at next non-whitespace to decide end-of-string vs inner quote
                j = i + 1
                while j < n and text[j] in ' \t\r\n':
                    j += 1
                if j >= n or text[j] in ',:}]':
                    out.append('"')
                    i += 1
                    break
                else:
                    out.append('\\"')
                    i += 1
            else:
                out.append(c)
                i += 1
    return ''.join(out)


def _parse_diff(llm_output: str) -> "dict | None":
    """Parse LLM output into a diff dict using increasingly lenient strategies.

    Returns None only when all four strategies fail.
    """
    text = llm_output.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    for candidate in [text, _repair_json_quotes(text)]:
        try:
            result = json.loads(candidate)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        for candidate in [m.group(0), _repair_json_quotes(m.group(0))]:
            try:
                result = json.loads(candidate)
                if isinstance(result, dict):
                    return result
            except json.JSONDecodeError:
                pass

    # Final fallback: json_repair — handles unescaped quotes and literal newlines
    # inside string values (e.g. `Examples: "a", "b"`) that the heuristics
    # above cannot disambiguate.
    try:
        import json_repair
        for candidate in [text, m.group(0) if m else text]:
            result = json_repair.loads(candidate)
            if isinstance(result, dict) and (
                result.get("changes") or result.get("new_sections")
            ):
                logger.info("SkillCurator: parsed via json_repair fallback")
                return result
    except Exception:
        pass

    return None


def _is_allowed_skill_id(skill_id: str) -> bool:
    """Allow only the new object-type × cardinality taxonomy sections.

    shared.*, refinement.*, cardinality.*, object.* → allowed.
    role.*, general.*, verb_role.* → forbidden.
    """
    sid = (skill_id or "").strip()
    return sid.startswith(("shared.", "refinement.", "cardinality.", "object."))


def _looks_like_table(s: str) -> bool:
    """Heuristic: markdown table present (a header separator row)."""
    return "|" in s and re.search(r"\|\s*-{2,}", s) is not None


def _get_section_body(text: str, skill_id: str) -> str:
    """Return the current body (no marker/heading) of a section, or '' if absent."""
    marker = f"<!-- skill:{skill_id} -->"
    pos = text.find(marker)
    if pos == -1:
        return ""
    body_start = text.find("\n", pos) + 1
    hm = _HEADING_RE.match(text, body_start)
    if hm:
        body_start = hm.end() + 1
    nxt = _MARKER_RE.search(text, body_start)
    end = nxt.start() if nxt else len(text)
    return text[body_start:end].strip()


def _guard_against_shrink(old_body: str, new_body: str) -> "tuple[str, bool, int]":
    """Stop a section rewrite from silently DROPPING mined content (e.g. a
    concrete object→prompt mapping table). If the proposed body loses a markdown
    table the old one had, or shrinks below 60% of the old length, keep the OLD
    body and append only the net-new lines from the proposal — so the new RULE
    survives while the old content is preserved.
    Returns (final_body, guarded, n_appended_lines)."""
    old, new = old_body.strip(), new_body.strip()
    if not old:
        return new, False, 0
    drops_table = _looks_like_table(old) and not _looks_like_table(new)
    shrinks = len(new) < 0.6 * len(old)
    if not (drops_table or shrinks):
        return new, False, 0
    old_norm = old.lower()
    extra = [ln for ln in new.splitlines()
             if ln.strip() and ln.strip().lower() not in old_norm]
    if not extra:
        return old, True, 0
    return old.rstrip() + "\n" + "\n".join(extra), True, len(extra)


def apply_diff(locked_text: str, diff: dict, *, return_stats: bool = False):
    """Apply a parsed diff dict to locked_text; return the full patched skill.

    Allowed sections: shared.* / cardinality.* / object.* (new taxonomy).
    Dropped: role.* / general.* / verb_role.* (forbidden) and empty bodies.

    When ``return_stats`` is True, returns ``(patched_text, stats)`` where stats
    records how many proposed edits were applied vs dropped and why — used by the
    training loop to surface "why nothing changed" (e.g. the LLM emitted the old
    schema, so every change was dropped).
    """
    reasoning = diff.get("reasoning", "")
    if reasoning:
        logger.info("Curator reasoning: %s", reasoning)

    result = locked_text
    applied_sections: list[str] = []
    guarded_sections: list[dict] = []
    dropped: list[dict] = []
    n_proposed = len(diff.get("changes", []) or []) + len(diff.get("new_sections", []) or [])

    for change in diff.get("changes", []):
        skill_id = change.get("skill_id", "")
        new_body = change.get("new_body", "").strip()
        if not skill_id or not new_body:
            dropped.append({"skill_id": skill_id, "reason": "empty_body"})
            continue
        if not _is_allowed_skill_id(skill_id):
            logger.info("Curator: DROP change %s (forbidden schema — not shared/cardinality/object)", skill_id)
            dropped.append({"skill_id": skill_id, "reason": "forbidden_schema"})
            continue
        old_body = _get_section_body(result, skill_id)
        final_body, guarded, n_extra = _guard_against_shrink(old_body, new_body)
        result = _replace_section_body(result, skill_id, final_body)
        applied_sections.append(skill_id)
        if guarded:
            logger.warning(
                "Curator: SHRINK-GUARD on %s — proposed body would drop content "
                "(table/large shrink); preserved old + appended %d net-new line(s)",
                skill_id, n_extra)
            guarded_sections.append({"skill_id": skill_id, "appended_lines": n_extra})
        else:
            logger.info("Curator: updated section %s", skill_id)

    for ns in diff.get("new_sections", []):
        skill_id = ns.get("skill_id", "")
        title = ns.get("title", skill_id)
        new_body = ns.get("new_body", "").strip()
        if not skill_id or not new_body:
            dropped.append({"skill_id": skill_id, "reason": "empty_body"})
            continue
        if not _is_allowed_skill_id(skill_id):
            logger.info("Curator: DROP new section %s (forbidden schema — not shared/cardinality/object)", skill_id)
            dropped.append({"skill_id": skill_id, "reason": "forbidden_schema"})
            continue
        if f"<!-- skill:{skill_id} -->" in result:
            logger.info("Curator: section %s already exists, skipping add", skill_id)
            dropped.append({"skill_id": skill_id, "reason": "already_exists"})
            continue
        result = result.rstrip() + (
            f"\n\n<!-- skill:{skill_id} -->\n## {title}\n\n{new_body}\n"
        )
        applied_sections.append(skill_id)
        logger.info("Curator: added new section %s", skill_id)

    if not return_stats:
        return result
    stats = {
        "n_diff_changes": n_proposed,
        "n_applied_changes": len(applied_sections),
        "n_dropped_changes": len(dropped),
        "applied_sections": applied_sections,
        "dropped_changes": dropped,
        "guarded_sections": guarded_sections,
    }
    return result, stats


def _apply_patch(locked_text: str, llm_output: str) -> "tuple[str, dict | None, dict]":
    """Parse LLM diff and apply to locked_text.

    Returns (patched_text, diff_or_None, stats). On parse failure, returns
    (locked_text, None, zeroed-stats) so the candidate always remains valid.
    """
    diff = _parse_diff(llm_output)
    if diff is None:
        logger.warning(
            "SkillCurator: JSON parse failed after all repair attempts; "
            "keeping locked skill unchanged as candidate"
        )
        return locked_text, None, {
            "n_diff_changes": 0, "n_applied_changes": 0, "n_dropped_changes": 0,
            "applied_sections": [], "dropped_changes": [], "parse_failed": True,
        }
    patched, stats = apply_diff(locked_text, diff, return_stats=True)
    stats["parse_failed"] = False
    return patched, diff, stats


def _replace_section_body(text: str, skill_id: str, new_body: str) -> str:
    """Replace the body of a section identified by skill_id."""
    marker = f"<!-- skill:{skill_id} -->"
    marker_pos = text.find(marker)
    if marker_pos == -1:
        logger.warning("Curator: section %s not found in skill, skipping", skill_id)
        return text

    # Find the end of the marker line
    body_start = text.find("\n", marker_pos) + 1

    # Skip the heading line if present
    heading_match = _HEADING_RE.match(text, body_start)
    if heading_match:
        body_start = heading_match.end() + 1  # +1 for newline

    # Find the start of the next section (next <!-- skill: marker)
    next_marker = _MARKER_RE.search(text, body_start)
    body_end = next_marker.start() if next_marker else len(text)

    # Preserve the heading line
    original_section = text[marker_pos:body_end]
    heading_line = ""
    hm = _HEADING_RE.search(original_section)
    if hm:
        heading_line = hm.group(0) + "\n\n"

    new_section = f"{marker}\n{heading_line}{new_body}\n\n"
    return text[:marker_pos] + new_section + text[body_end:]
