"""Trial-and-error prompt search for failed grounding cases.

The plain Reflector only diagnoses *what went wrong*. That is not enough to
improve: knowing a prompt missed the target does not reveal which prompt would
have hit it. This module closes that gap by actively *searching* for a working
prompt — it shows the MLLM the true target (GT box drawn on the image), lets it
propose short SAM3 prompts, runs each one against the real SAM3 model, and
scores it by IoU against the ground-truth box. The loop repeats, feeding back
each attempt's IoU, until a prompt actually localises the target (a "hit") or
the round budget runs out.

This mirrors the multi-round interactive loop in the agent pipeline's
``interactive_sam3_grounding.py`` (LLM ↔ SAM3, accept / retry-with-new-label),
but the objective here is *supervised*: because we hold the GT box, every round
is scored and the search is steered toward a hit. The winning prompt is then
concrete, verified evidence — "for verb=X role=agent, 'person throwing ball'
reaches IoU 0.72" — that the SkillCurator can convert into a reusable rule.
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .evaluator import best_box, box_iou, pred_inside_gt
from .mllm_client import MLLMClientBase
from .reflector import FailureCase
from .sam3_executor import Sam3ExecutorBase
from .schemas import BBox

logger = logging.getLogger(__name__)

# Hard ceiling on propose→SAM3 rounds. The loop is already bounded by max_rounds,
# but this caps it regardless of caller input so a bad config can never spin SAM3
# indefinitely (each round costs real SAM3 + MLLM calls).
_MAX_ROUNDS_CAP = 5


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class TrialAttempt:
    """One prompt tried against SAM3, scored by IoU vs the GT box."""
    round: int
    prompt: str
    iou: float
    hit: bool
    n_detections: int
    pred_bbox: list[float] | None


@dataclass
class TrialOutcome:
    """Result of searching for a working prompt on one failure case."""
    episode_id: str
    verb: str
    role: str
    hint: str
    failed_prompt: str
    failed_iou: float
    solved: bool
    best_prompt: str
    best_iou: float
    insight: str = ""
    attempts: list[TrialAttempt] = field(default_factory=list)

    def as_curator_evidence(self) -> str:
        """Render as a positive-evidence block for the SkillCurator prompt."""
        status = "SOLVED" if self.solved else "best-effort (no full hit)"
        lines = [
            f"verb={self.verb}  role={self.role}  hint='{self.hint}'",
            f"  failed prompt: '{self.failed_prompt}' (IoU={self.failed_iou:.3f})",
            f"  → BEST WORKING prompt: '{self.best_prompt}' (IoU={self.best_iou:.3f}, {status})",
        ]
        if self.insight:
            lines.append(f"  why it worked: {self.insight}")
        # Full refinement TRAJECTORY: each round's prompt and the IoU it scored, in
        # order, so the curator can learn HOW the prompt was refined round-by-round
        # (the production feedback loop), not just the winning endpoint.
        traj = " -> ".join(
            f"round{i+1}: '{a.prompt}' (IoU={a.iou:.2f}{', HIT' if a.hit else ''})"
            for i, a in enumerate(self.attempts)
        )
        if traj:
            lines.append(f"  refinement trajectory: {traj}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

# Minimal I/O contract ONLY. All heuristic priors (start-simple, discriminating
# cue, visible-form, <=6 words, no-role-words, examples, diagnostic reasoning)
# were stripped and live in docs/priors_archive.md — they must be LEARNED into
# the skill by the oracle loop, not pre-baked here. This is what makes the
# from-scratch run actually from scratch.
_SYSTEM_PROPOSE = """\
You are tuning text prompts for SAM3, an open-vocabulary detector that takes a
text prompt and returns bounding boxes.

You are shown an image in which the ONE correct target is outlined by a RED box.
Your goal: give SAM3 a text prompt that makes it accurately detect the object
INSIDE the red box — SAM3's returned box should tightly match the red box.

This is an iterative search: you are shown your own previous prompts and the IoU
each scored against the red box. Build on that memory; never repeat a tried prompt.

Rules:
- SAM3 never sees the red box — only your words. Never mention the box, highlight,
  or annotation in the prompt itself.
- Each proposal must be meaningfully different from the others and from tried ones.
- Follow any rules given in the "LEARNED SKILL GUIDELINES" block of the user
  message. If that block is empty, you have no prior guidance yet — reason from
  the image alone.

Output ONLY a raw JSON object (no markdown fences):
{"reasoning": "what the scores tell you and why these new prompts",
 "prompts": ["...", "..."]}
"""

_SYSTEM_EXPLAIN = """\
You tune SAM3 grounding. A multi-round trial eventually found a prompt that
localised the target (RED box) after several failed tries. Distil the ONE-SHOT
RULE: given ONLY the verb, role, and image (NOT the failed attempts), what general
heuristic would let you produce the winning prompt on the FIRST try, every time?

Write ONE concrete, reusable sentence stating the decision cue — e.g. "the agent
of grinding is the acting hand, so prompt the bare body-part noun 'hand'", or
"over-qualifying a person returns nothing, so use the bare noun first". Make it
generalise beyond this one image; no abstract ontology words.
"""


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

class PromptTrialSearch:
    """Search for a SAM3 prompt that localises the GT box of a failed case.

    Memory is PER-SAMPLE and never shared. The instance holds only configuration
    (no per-case state); all search memory (prior reasoning, tried prompts, scores)
    lives in locals inside ``search()`` and is recreated fresh for every case, so
    one episode's trial history never leaks into another's. Do NOT promote that
    memory to an instance attribute.
    """

    def __init__(
        self,
        mllm: MLLMClientBase,
        executor: Sam3ExecutorBase,
        iou_threshold: float = 0.5,
        max_rounds: int = 3,
        prompts_per_round: int = 3,
        stop_on_first_hit: bool = True,
        image_dir: "Path | None" = None,
        skill_context: str = "",
        score_mode: str = "set",
        instance_overlap: float = 0.3,
    ) -> None:
        self._mllm = mllm
        self._executor = executor
        self._iou_threshold = iou_threshold
        # Description level (agreed two-level scoring):
        #   "set"      — extract-then-pick: hit iff the target is among the boxes;
        #                extra boxes are NOT penalised (best-IoU only).
        #   "instance" — single target: extra boxes on OTHER objects are FP, so
        #                the score is best_iou * precision (matched / total boxes).
        #                A description must isolate the target to score well.
        self._score_mode = score_mode
        self._instance_overlap = instance_overlap
        # Rendered skill.md guidelines consumed by the proposer. This makes the
        # oracle-box policy skill-DEPENDENT: locked vs candidate skill yield
        # different proposals, so the validation gate is meaningful. The runner
        # may set this per-episode (retrieval relevance).
        self.skill_context = skill_context
        # Clamp to the hard ceiling so the search can never run away.
        self._max_rounds = max(1, min(int(max_rounds), _MAX_ROUNDS_CAP))
        if int(max_rounds) > _MAX_ROUNDS_CAP:
            logger.warning(
                "max_rounds=%d exceeds cap; clamped to %d", max_rounds, _MAX_ROUNDS_CAP
            )
        self._prompts_per_round = prompts_per_round
        self._stop_on_first_hit = stop_on_first_hit
        # Fallback directory for relative image ids and bare filenames,
        # so FailureCase.image_path is often None). Mirrors SkillCurator._resolve_image.
        self._image_dir = Path(image_dir) if image_dir else None

    # ------------------------------------------------------------------
    def _resolve_image(self, case: FailureCase) -> "Path | None":
        """Resolve the case's image to an existing absolute path, or None."""
        if case.image_path and case.image_path.exists():
            return case.image_path
        if self._image_dir and case.episode_id:
            image_id = case.episode_id.split("::")[0]
            candidate = self._image_dir / image_id
            if candidate.exists():
                return candidate
        return None

    # ------------------------------------------------------------------
    def search(self, case: FailureCase) -> TrialOutcome | None:
        """Run the trial loop on one failure case.

        Returns None when the case lacks the inputs the search needs (image or
        GT box). Otherwise returns a TrialOutcome whose best_prompt is the most
        successful prompt found (possibly a full hit).
        """
        image_path = self._resolve_image(case)
        if case.gt_bbox is None or image_path is None:
            logger.debug("Trial skipped for %s: no image or GT box", case.episode_id)
            return None

        gt = BBox.from_list(case.gt_bbox)
        annotated = _annotate_gt(image_path, case.gt_bbox)
        # MLLM sees the GT-annotated image; SAM3 always runs on the ORIGINAL image
        # so detections share the GT pixel-coordinate system.
        mllm_image = annotated or image_path

        attempts: list[TrialAttempt] = []
        tried: set[str] = {case.prompt_used.strip().lower()}
        best_prompt, best_iou = case.prompt_used, case.iou
        solved = False
        # Conversational memory replayed to the MLLM each round (production style):
        # its own prior reasoning + the prompts it proposed and how they scored.
        # Scoped to THIS case only — a fresh list per search() call, never shared
        # across samples.
        memory: list[dict] = []

        # Warm-start seeds (prior knowledge) are tried as round 1, so their IoU
        # enters memory and the MLLM iterates from real anchors in later rounds.
        try:
            for rnd in range(1, self._max_rounds + 1):
                proposals, reasoning = self._propose(case, mllm_image, memory)
                proposals = [p for p in proposals if p.strip().lower() not in tried]
                if not proposals:
                    logger.debug("Trial %s round %d: no new proposals", case.episode_id, rnd)
                    break

                round_results: list[dict] = []
                for prompt in proposals:
                    tried.add(prompt.strip().lower())
                    iou, n_det, pred = self._score_prompt(case, image_path, prompt, gt)
                    hit = iou >= self._iou_threshold
                    attempts.append(TrialAttempt(
                        round=rnd, prompt=prompt, iou=round(iou, 4),
                        hit=hit, n_detections=n_det,
                        pred_bbox=pred.to_list() if pred else None,
                    ))
                    round_results.append(
                        {"prompt": prompt, "iou": round(iou, 4), "hit": hit, "n_det": n_det}
                    )
                    if iou > best_iou:
                        best_iou, best_prompt = iou, prompt
                    if hit:
                        solved = True
                        if self._stop_on_first_hit:
                            break
                # Record this round into memory before the next propose call.
                memory.append({"round": rnd, "reasoning": reasoning, "results": round_results})
                if solved and self._stop_on_first_hit:
                    break

            insight = ""
            if attempts and best_prompt != case.prompt_used:
                insight = self._explain(case, mllm_image, best_prompt, best_iou, solved, attempts)
        finally:
            if annotated is not None:
                annotated.unlink(missing_ok=True)

        return TrialOutcome(
            episode_id=case.episode_id,
            verb=case.verb,
            role=case.role,
            hint=case.hint,
            failed_prompt=case.prompt_used,
            failed_iou=round(case.iou, 4),
            solved=solved,
            best_prompt=best_prompt,
            best_iou=round(best_iou, 4),
            insight=insight,
            attempts=attempts,
        )

    # ------------------------------------------------------------------
    def _score_prompt(
        self, case: FailureCase, image_path: Path, prompt: str, gt: BBox,
    ) -> tuple[float, int, BBox | None]:
        """Run SAM3 with *prompt* on the original image; return (best_iou, n_det, box)."""
        pred = self._executor.detect(
            image_path=image_path,
            prompt=prompt,
            episode_id=case.episode_id,
        )
        if pred.error:
            logger.debug("Trial SAM3 error (%s, '%s'): %s", case.episode_id, prompt, pred.error)
            return 0.0, 0, None
        box, iou = best_box(pred, gt, self._iou_threshold)
        n_det = len(pred.detections)
        if self._score_mode == "instance" and n_det > 0:
            # Boxes on OTHER objects are false positives. Precision penalises a
            # prompt that drags in extra entities, so the search is steered toward
            # a description that isolates THIS target.
            on_target = sum(
                1 for d in pred.detections
                if box_iou(d.bbox, gt) >= self._instance_overlap
                or pred_inside_gt(d.bbox, gt)
            )
            precision = on_target / n_det
            return iou * precision, n_det, box
        return iou, n_det, box

    # ------------------------------------------------------------------
    def _propose(
        self, case: FailureCase, image: Path, memory: list[dict],
    ) -> tuple[list[str], str]:
        """Ask the MLLM for candidate prompts, replaying its own prior answers.

        Returns (prompts, reasoning). The memory (prior reasoning + each prompt's
        IoU) is rendered back so the model knows what it already said and tried.
        """
        memory_text = _format_memory(memory) if memory else "(this is round 1 — no prior answers yet)"
        skill_block = (
            f"LEARNED SKILL GUIDELINES (apply these when phrasing prompts):\n{self.skill_context}\n\n"
            if self.skill_context.strip() else ""
        )
        user_text = (
            f"{skill_block}"
            f"Event verb: {case.verb}\n"
            f"Role to locate: {case.role}\n"
            f"Text hint: '{case.hint}'\n"
            f"Original prompt that FAILED: '{case.prompt_used}' (IoU={case.iou:.3f})\n\n"
            f"YOUR MEMORY OF THIS SEARCH SO FAR (your reasoning + what each prompt scored):\n"
            f"{memory_text}\n\n"
            f"Building on the above, propose {self._prompts_per_round} NEW SAM3 prompts "
            f"that should make SAM3 detect the object inside the RED box. "
            f"Return the JSON object with 'reasoning' and 'prompts'."
        )
        try:
            raw = self._mllm.complete(
                system=_SYSTEM_PROPOSE,
                user_text=user_text,
                image_path=image,
                max_tokens=8192,
            )
        except Exception as exc:
            logger.warning("Trial propose failed (%s): %s", case.episode_id, exc)
            return [], ""
        prompts, reasoning = _parse_proposal(raw)
        return prompts[: self._prompts_per_round], reasoning

    # ------------------------------------------------------------------
    def _explain(
        self, case: FailureCase, image: Path, best_prompt: str,
        best_iou: float, solved: bool, attempts: list[TrialAttempt],
    ) -> str:
        status = "localised it" if solved else f"got closest (IoU={best_iou:.2f})"
        user_text = (
            f"Event verb: {case.verb}\nRole: {case.role}\nText hint: '{case.hint}'\n"
            f"Prompt that failed first: '{case.prompt_used}'\n"
            f"Prompt that {status}: '{best_prompt}'\n"
            f"Full trial trace:\n{_format_attempts(attempts)}\n\n"
            "Give the ONE-SHOT rule: seeing only verb/role/image next time, what "
            "heuristic produces '" + best_prompt + "'-style prompts on the FIRST try? "
            "One concrete, generalisable sentence."
        )
        try:
            return self._mllm.complete(
                system=_SYSTEM_EXPLAIN,
                user_text=user_text,
                image_path=image,
                max_tokens=8192,
            ).strip()
        except Exception as exc:
            logger.warning("Trial explain failed (%s): %s", case.episode_id, exc)
            return ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_attempts(attempts: list[TrialAttempt]) -> str:
    return "\n".join(
        f"  '{a.prompt}' → IoU={a.iou:.3f} ({a.n_detections} boxes)"
        f"{' HIT' if a.hit else ''}"
        for a in attempts
    )


def _format_memory(memory: list[dict]) -> str:
    """Render the model's own prior rounds (reasoning + scored prompts) as memory."""
    blocks: list[str] = []
    for m in memory:
        lines = [f"Round {m['round']} — you reasoned: \"{m.get('reasoning', '').strip()}\""]
        lines.append("  you proposed → result:")
        for r in m.get("results", []):
            lines.append(
                f"    '{r['prompt']}' → IoU={r['iou']:.3f} "
                f"({r['n_det']} boxes){' HIT' if r['hit'] else ' miss'}"
            )
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def _parse_proposal(raw: str) -> tuple[list[str], str]:
    """Parse the propose response into (prompts, reasoning).

    Accepts the {"reasoning","prompts"} object; falls back to a bare array (with
    empty reasoning) so older/looser model outputs still work.
    """
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                prompts = obj.get("prompts")
                if isinstance(prompts, list):
                    cleaned = [str(x).strip() for x in prompts if str(x).strip()]
                    return cleaned, str(obj.get("reasoning", "")).strip()
        except json.JSONDecodeError:
            pass
    # Truncated/malformed JSON: extract ONLY the prompts array. NEVER line-parse
    # the prose — doing so leaks the reasoning text as a bogus SAM3 prompt.
    arr = re.search(r'"prompts"\s*:\s*\[(.*?)\]', text, re.DOTALL)
    if arr:
        try:
            prompts = json.loads("[" + arr.group(1) + "]")
            if isinstance(prompts, list):
                return [str(x).strip() for x in prompts if str(x).strip()], ""
        except json.JSONDecodeError:
            pass
    # Only accept a bare top-level array; otherwise yield nothing this round.
    if text.lstrip().startswith("["):
        return _parse_prompt_list(text), ""
    return [], ""


def _parse_prompt_list(raw: str) -> list[str]:
    """Parse the MLLM response into a list of prompt strings."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    # Prefer a JSON array anywhere in the text.
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, list):
                return [str(x).strip() for x in data if str(x).strip()]
        except json.JSONDecodeError:
            pass
    # Fallback: one prompt per line, stripping list/bullet markers.
    out: list[str] = []
    for line in text.splitlines():
        line = re.sub(r'^[\s\-\*\d\.\)"]+', "", line).strip().strip('",')
        if line:
            out.append(line)
    return out


def _annotate_gt(image_path: Path, gt_bbox: list) -> Path | None:
    """Draw the GT box(es) (red) on a copy of the image; return the temp path.

    Accepts EITHER a single box ``[x1,y1,x2,y2]`` OR a list of boxes
    ``[[x1,y1,x2,y2], ...]``. When the target is a multi-instance set (e.g. an
    multi-instance group role), drawing ALL instances tells the LLM the full extent it
    must make SAM3 cover, instead of a single representative instance.

    Returns None if PIL is unavailable, the image cannot be opened, or no valid
    box could be drawn — callers then fall back to the un-annotated original.
    """
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception:
        return None
    # Normalise to a list of boxes (single box = list of 4 numbers).
    boxes = gt_bbox if (gt_bbox and isinstance(gt_bbox[0], (list, tuple))) else [gt_bbox]
    draw = ImageDraw.Draw(img)
    w = max(3, round(min(img.size) * 0.012))
    n_drawn = 0
    for box in boxes:
        try:
            x1, y1, x2, y2 = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        draw.rectangle([(x1, y1), (x2, y2)], outline=(255, 0, 0), width=w)
        n_drawn += 1
    if n_drawn == 0:
        return None
    fd, tmp = tempfile.mkstemp(suffix=".jpg", prefix="trial_gt_")
    import os as _os
    _os.close(fd)
    out = Path(tmp)
    try:
        img.save(out, format="JPEG", quality=90)
    except Exception:
        out.unlink(missing_ok=True)
        return None
    return out
