"""TargetConditionedExpressionRunner — the VALIDATION policy for this framework.

TASK DEFINITION (read this before changing anything):
  This framework trains a *target-conditioned SAM3 expression skill*, NOT a target
  discovery policy. The LLM is GIVEN the target (an oracle red box drawn on the
  image) and its only job is to REWRITE that target into a short text prompt that
  SAM3 can ground. SAM3 NEVER sees the red box — it receives the text prompt alone.

  - Oracle box  → tells the LLM WHICH object to describe (teacher signal only).
  - SAM3 input  → the text prompt only, run on the ORIGINAL (un-annotated) image.

This runner is the target-conditioned FIXED-BUDGET Scan/Gate evaluator:
  - The LLM sees the red-boxed image and, in a SINGLE call, emits K candidate
    prompts (K configurable; K=1 is pure one-shot).
  - Each prompt is run through SAM3 once. NO IoU feedback is returned to the LLM
    and there is NO retry loop — this measures the skill's *intrinsic* ability to
    map a target to a working expression, not a search procedure's success.
  - Scoring (vs GT bbox):
      one-shot       = did prompt[0] localise the target?      (PRIMARY metric)
      best-of-K      = did ANY of the K prompts localise it?    (auxiliary)
      mean_iou, prompt_len, n_detections                        (auxiliary)

Contrast with OracleEpisodeRunner + PromptTrialSearch, which DO allow multi-round
IoU-feedback search — those are for TRIAL MINING (finding working prompts and
failure modes to feed the curator), NOT for promotion decisions.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .evaluator import evaluate_episode, match_multi
from .episode_runner import RunStats
from .mllm_client import MLLMClientBase
from .prompt_trial import _annotate_gt
from .sam3_executor import Sam3ExecutorBase
from .schemas import EpisodeLog, EvalResult, PromptAction, GroundingEpisode
from .annotation_loader import make_prompt_input

logger = logging.getLogger(__name__)


def _f1_of(res: Any) -> float:
    """F1 of a single EvalResult: tp=n_matched, fp=n_detections−tp, fn=n_gt−tp."""
    tp = int(getattr(res, "n_matched", 0) or 0)
    nd = int(getattr(res, "n_detections", 0) or 0)
    ng = int(getattr(res, "n_gt", 0) or 0)
    p = (tp / nd) if nd else 0.0
    r = (tp / ng) if ng else 0.0
    return (2 * p * r / (p + r)) if (p + r) else 0.0


# One-shot, target-conditioned expression. The LLM is shown the RED-boxed target
# and asked to REWRITE it into SAM3 prompts in a SINGLE pass — no feedback, no
# retries. This is deliberately different from prompt_trial._SYSTEM_PROPOSE, which
# is an iterative searcher that replays IoU memory.
_SYSTEM_EXPRESS = """\
You convert a KNOWN target into text prompts for SAM3, an open-vocabulary detector.

You are shown an image with the ONE target outlined by a RED box. The target is
GIVEN to you — you do NOT need to find it. Your only job is to REWRITE that target
into short text prompts that make SAM3 return a box matching the red box.

Critical:
- SAM3 never sees the red box — only your text. NEVER mention the box/highlight/
  annotation in a prompt.
- This is ONE shot: you get NO feedback and NO retries. Give your best prompts now.
- Apply the LEARNED SKILL GUIDELINES in the user message when phrasing prompts.

Output ONLY a raw JSON object (no markdown fences):
{"prompts": ["best prompt", "alternative 1", "alternative 2"]}
List your single most-likely-to-work prompt FIRST (it is scored as the one-shot
answer); the rest are ranked alternatives.
"""


class TargetConditionedExpressionRunner:
    """One-shot / fixed-budget target→SAM3-expression validator.

    Args:
        mllm:          MLLM client.
        executor:      SAM3 executor (sees ONLY the text prompt + original image).
        retriever:     SkillRetriever supplying per-episode skill context.
        iou_threshold: IoU threshold for a hit.
        image_dir:     Fallback dir to resolve bare image filenames.
                       k:             Number of prompts the LLM emits per episode (>=1);
                                      the formal Scan default is 3.
                       prompt[0] is the one-shot answer; all K feed best-of-K.
        mode:          EpisodeMode for make_prompt_input.
        score_mode:    'set' (best-IoU only) or 'instance' (precision-weighted).
    """

    def __init__(
        self,
        mllm: MLLMClientBase,
        executor: Sam3ExecutorBase,
        retriever: Any,
        *,
        iou_threshold: float = 0.5,
        image_dir: "Path | None" = None,
        k: int = 3,
        mode: str = "role_hint",
        score_mode: str = "set",
    ) -> None:
        self._mllm = mllm
        self._executor = executor
        self._retriever = retriever
        self._iou_threshold = iou_threshold
        self._image_dir = Path(image_dir) if image_dir else None
        self._k = max(1, int(k))
        self._mode = mode
        self._score_mode = score_mode

    # ------------------------------------------------------------------
    def _resolve_image(self, episode: GroundingEpisode) -> "Path | None":
        if episode.image_path and episode.image_path.exists():
            return episode.image_path
        if self._image_dir and episode.episode_id:
            cand = self._image_dir / episode.episode_id.split("::")[0]
            if cand.exists():
                return cand
        return None

    def _skill_context_for(self, verb: str, role: str, text_hint: str) -> str:
        try:
            sections = self._retriever.retrieve(
                verb=verb, role=role, text_hint=text_hint, mode=self._mode,
            )
            return self._retriever.format_context(sections)
        except Exception:  # noqa: BLE001
            return ""

    def _express(
        self, verb: str, role: str, hint: str, annotated_image: Path, skill_ctx: str,
        *, n_targets: int = 1,
    ) -> list[str]:
        """SINGLE LLM call → K prompts. No feedback, no retry."""
        skill_block = (
            f"LEARNED SKILL GUIDELINES (apply when phrasing prompts):\n{skill_ctx}\n\n"
            if skill_ctx.strip() else ""
        )
        if n_targets > 1:
            target_line = (
                f"The target is a SET of {n_targets} SEPARATE instances of role "
                f"'{role}', each outlined by its own RED box. Scoring matches SAM3 "
                f"detections to the {n_targets} red boxes 1-to-1 (IoU>=0.5, partial "
                f"credit: k of {n_targets}). Write ONE prompt that makes SAM3 return a "
                f"DISTINCT box for EVERY instance — use the instance CLASS noun so each "
                f"one is detected individually. Do NOT collapse them into a single "
                f"collective region: one big box can match at most ONE instance."
            )
        else:
            target_line = "The target is in the RED box."
        user_text = (
            f"{skill_block}"
            f"Event verb: {verb}\n"
            f"Target role: {role}\n"
            f"Text hint: '{hint}'\n\n"
            f"{target_line} Rewrite it into {self._k} SAM3 prompt(s). "
            f"Return JSON: {{\"prompts\": [...]}} with the best prompt first."
        )
        try:
            raw = self._mllm.complete(
                system=_SYSTEM_EXPRESS,
                user_text=user_text,
                image_path=annotated_image,
                max_tokens=2048,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TC express failed: %s", exc)
            return []
        return _parse_prompts(raw)[: self._k]

    # ------------------------------------------------------------------
    def run_one(self, episode: GroundingEpisode) -> EpisodeLog:
        pi = make_prompt_input(episode, self._mode)
        skill_ctx = self._skill_context_for(pi.verb, pi.role, pi.text_hint or "")
        image_path = self._resolve_image(episode)
        gt = episode.gt_bbox

        empty = self._empty_log(episode, pi, "no_image_or_box")
        if image_path is None or gt is None:
            return empty

        # Red box(es) are for the LLM ONLY; SAM3 always runs on the original
        # image. For a multi-instance target set (group roles), draw ALL
        # ground-truth instances so the LLM sees the full extent it must make SAM3 cover
        # — not just one representative instance.
        gt_boxes = (
            [b.to_list() for b in episode.gt_bboxes]
            if episode.gt_bboxes else [gt.to_list()]
        )
        n_targets = len(gt_boxes)
        annotated = _annotate_gt(image_path, gt_boxes)
        mllm_image = annotated or image_path
        try:
            prompts = self._express(
                pi.verb, pi.role, pi.text_hint or "", mllm_image, skill_ctx,
                n_targets=n_targets,
            )
        finally:
            if annotated is not None:
                annotated.unlink(missing_ok=True)

        if not prompts:
            return empty

        # Run each prompt ONCE through SAM3 (no feedback to the LLM).
        per_prompt: list[tuple[EvalResult, str, Any]] = []
        one_shot_pred = None
        for idx, p in enumerate(prompts):
            pred = self._executor.detect(
                image_path=image_path, prompt=p, episode_id=episode.episode_id,
            )
            if idx == 0:
                one_shot_pred = pred
            action = PromptAction(prompt=p, prompt_type="visual_description")
            res = evaluate_episode(episode, pred, action, iou_threshold=self._iou_threshold)
            per_prompt.append((res, p, pred))

        one_shot_res = per_prompt[0][0]

        # Best-of-K, scored the way PRODUCTION scores: production accumulates every
        # accepted box across the loop and globally de-dupes them, so its answer is
        # the UNION of detections, not any single prompt. We mirror that — pool ALL
        # K prompts' detections and max-match them to the ground-truth instances. Because
        # the pool is a superset of prompt[0]'s detections and max-matching is
        # monotonic in the detection set, best-of-K recall is GUARANTEED >= the
        # one-shot recall (a proportion can never drop below its own first term).
        gt_list = episode.gt_bboxes if episode.gt_bboxes else [gt]
        pooled = SimpleNamespace(
            detections=[d for (_, _, pr) in per_prompt if pr for d in pr.detections]
        )
        union_matched, union_iou, _ = match_multi(gt_list, pooled, self._iou_threshold)

        # Best-of-K under F1: the single best prompt by its OWN F1 (production emits
        # one filtered answer, so the F1-optimal pick is a single prompt, not the
        # raw union whose pooled boxes would crush precision).
        bestf1_res = max((r for r, _, _ in per_prompt), key=_f1_of)

        eval_result = one_shot_res.model_dump()
        eval_result.update({
            "best_of_k_hit": bool(n_targets > 0 and union_matched == n_targets),
            "best_of_k_iou": float(sum(union_iou) / len(union_iou)) if union_iou else 0.0,
            # Production-consistent best-of-K recall: ground-truth instances covered by the
            # UNION of all K prompts' detections (Σmatched/Σgt aggregated later).
            "best_of_k_n_matched": int(union_matched),
            "best_of_k_f1_n_matched": int(bestf1_res.n_matched),
            "best_of_k_f1_n_pred": int(bestf1_res.n_detections),
            "prompt_len": len(one_shot_res.prompt.split()),
            "n_prompts": len(prompts),
            "all_prompts": [p for _, p, _ in per_prompt],
            # Diagnostic-only (ignored by the gate): ALL one-shot detection boxes
            # and ALL ground-truth boxes, so downstream evals can re-score under other
            # rules (e.g. FP-penalised P/R/F1).
            "pred_bboxes_all": [d.bbox.to_list() for d in one_shot_pred.detections]
            if one_shot_pred else [],
            "gt_bboxes_all": [b.to_list() for b in episode.gt_bboxes]
            if episode.gt_bboxes else ([gt.to_list()] if gt else []),
        })

        return EpisodeLog(
            episode_id=episode.episode_id,
            image_id=episode.episode_id.split("::")[0],
            verb=pi.verb, role=pi.role, mode=self._mode,
            text_hint=pi.text_hint, gt_bbox=gt.to_list() if gt else None,
            prompt_action={"prompt": one_shot_res.prompt, "source": "target_conditioned_one_shot"},
            eval_result=eval_result,
        )

    # ------------------------------------------------------------------
    def _empty_log(self, episode: GroundingEpisode, pi: Any, reason: str) -> EpisodeLog:
        gt = episode.gt_bbox.to_list() if episode.gt_bbox else None
        er = {
            "episode_id": episode.episode_id,
            "image_id": episode.episode_id.split("::")[0],
            "verb": pi.verb, "role": pi.role,
            "gt_bbox": gt, "pred_bbox": None, "iou": 0.0, "hit": False,
            "failure_type": "no_output", "n_detections": 0,
            "n_gt": 1, "n_matched": 0, "prompt": "", "prompt_type": "oracle",
            "best_of_k_hit": False, "best_of_k_iou": 0.0,
            "prompt_len": 0, "n_prompts": 0, "all_prompts": [],
        }
        return EpisodeLog(
            episode_id=episode.episode_id,
            image_id=episode.episode_id.split("::")[0],
            verb=pi.verb, role=pi.role, mode=self._mode,
            text_hint=pi.text_hint, gt_bbox=gt,
            prompt_action={"prompt": "", "source": f"tc_empty:{reason}"},
            eval_result=er,
        )

    # ------------------------------------------------------------------
    def run_all(
        self, episodes: list[GroundingEpisode], *args: Any, **kwargs: Any
    ) -> tuple[list[EpisodeLog], RunStats]:
        logs: list[EpisodeLog] = []
        n_error = 0
        for ep in episodes:
            try:
                logs.append(self.run_one(ep))
            except Exception as exc:  # noqa: BLE001
                logger.error("TC episode %s failed: %s", ep.episode_id, exc)
                n_error += 1
        n_hit = sum(1 for log in logs if log.eval_result.get("hit"))
        return logs, RunStats(n_total=len(logs), n_hit=n_hit, n_error=n_error)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def aggregate_tc_metrics(logs: list[EpisodeLog]) -> dict:
    """Aggregate target-conditioned one-shot / best-of-K metrics.

    Returns:
        one_shot_recall     — instance-level recall of prompt[0]: Σn_matched/Σn_gt
                              (PRIMARY — the quantity the gate promotes on). Gives
                              partial credit when an episode has multiple ground-truth
                              boxes (group/collective), so the signal is purely
                              "were the ground-truth boxes captured?" with NO FP penalty.
                              For single-target episodes (n_gt=1) it equals the
                              binary hit rate, so single and group are scored on
                              the same recall axis.
        best_of_k_recall    — instance-level recall of the best-of-K prompt
        one_shot_hit_rate   — fraction of episodes where prompt[0] FULLY hit (all
                              target found); binary, kept for logging/diagnostics
        best_of_k_hit_rate  — fraction where ANY of the K prompts fully hit
        mean_iou            — mean one-shot IoU
        mean_prompt_len     — mean word count of the one-shot prompt
        mean_detections     — mean SAM3 box count for the one-shot prompt
        n                   — episode count
    """
    if not logs:
        return {
            "one_shot_recall": 0.0, "best_of_k_recall": 0.0,
            "one_shot_hit_rate": 0.0, "best_of_k_hit_rate": 0.0,
            "mean_iou": 0.0, "mean_prompt_len": 0.0, "mean_detections": 0.0, "n": 0,
        }
    n = len(logs)
    ers = [log.eval_result for log in logs]
    one_shot = sum(1 for e in ers if e.get("hit")) / n
    best_k = sum(1 for e in ers if e.get("best_of_k_hit")) / n
    # Instance-level recall: total ground-truth boxes captured / total ground-truth boxes. This
    # is the gating signal — maximise target capture (group AND single), no FP term.
    total_gt = sum(int(e.get("n_gt", 0) or 0) for e in ers)
    total_matched = sum(int(e.get("n_matched", 0) or 0) for e in ers)
    total_bk_matched = sum(
        int(e.get("best_of_k_n_matched", e.get("n_matched", 0)) or 0) for e in ers
    )
    one_shot_recall = (total_matched / total_gt) if total_gt else 0.0
    best_k_recall = (total_bk_matched / total_gt) if total_gt else 0.0

    # --- F1: max-matching tp, fp = predictions - tp, fn = gt - tp. ---
    # One-shot F1 scores the first prompt's detection set consistently with evaluation.
    # scorer does for a single prediction set: precision counts its extra boxes.
    total_pred = sum(int(e.get("n_detections", 0) or 0) for e in ers)
    one_shot_p = (total_matched / total_pred) if total_pred else 0.0
    one_shot_f1 = (2 * one_shot_p * one_shot_recall / (one_shot_p + one_shot_recall)
                   if (one_shot_p + one_shot_recall) else 0.0)
    # Best-of-K F1 uses the single best prompt by its OWN F1, NOT the raw union:
    # production emits one filtered answer, so pooling every prompt's boxes would
    # inflate FP and crush precision. (best_of_k_recall above keeps the union for
    # the recall-only diagnostic.)
    total_bkf1_matched = sum(
        int(e.get("best_of_k_f1_n_matched", e.get("n_matched", 0)) or 0) for e in ers
    )
    total_bkf1_pred = sum(
        int(e.get("best_of_k_f1_n_pred", e.get("n_detections", 0)) or 0) for e in ers
    )
    bkf1_p = (total_bkf1_matched / total_bkf1_pred) if total_bkf1_pred else 0.0
    bkf1_r = (total_bkf1_matched / total_gt) if total_gt else 0.0
    best_k_f1 = (2 * bkf1_p * bkf1_r / (bkf1_p + bkf1_r)) if (bkf1_p + bkf1_r) else 0.0

    mean_iou = sum(float(e.get("iou", 0.0)) for e in ers) / n
    mean_plen = sum(int(e.get("prompt_len", 0)) for e in ers) / n
    mean_det = sum(int(e.get("n_detections", 0)) for e in ers) / n
    return {
        "one_shot_recall": round(one_shot_recall, 4),
        "best_of_k_recall": round(best_k_recall, 4),
        "one_shot_precision": round(one_shot_p, 4),
        "one_shot_f1": round(one_shot_f1, 4),
        "best_of_k_f1": round(best_k_f1, 4),
        "one_shot_hit_rate": round(one_shot, 4),
        "best_of_k_hit_rate": round(best_k, 4),
        "mean_iou": round(mean_iou, 4),
        "mean_prompt_len": round(mean_plen, 2),
        "mean_detections": round(mean_det, 2),
        "n": n,
    }


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _parse_prompts(raw: str) -> list[str]:
    """Extract a prompts list from the LLM response (JSON object or bare array)."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    # Preferred: {"prompts": [...]}
    try:
        d = json.loads(text)
        if isinstance(d, dict) and isinstance(d.get("prompts"), list):
            return [str(x).strip() for x in d["prompts"] if str(x).strip()]
        if isinstance(d, list):
            return [str(x).strip() for x in d if str(x).strip()]
    except json.JSONDecodeError:
        pass
    # Salvage a "prompts": [...] array
    m = re.search(r'"prompts"\s*:\s*\[(.*?)\]', text, re.DOTALL)
    if m:
        try:
            arr = json.loads("[" + m.group(1) + "]")
            return [str(x).strip() for x in arr if str(x).strip()]
        except json.JSONDecodeError:
            pass
    # Bare top-level array
    if text.lstrip().startswith("["):
        m2 = re.search(r"\[.*\]", text, re.DOTALL)
        if m2:
            try:
                arr = json.loads(m2.group(0))
                if isinstance(arr, list):
                    return [str(x).strip() for x in arr if str(x).strip()]
            except json.JSONDecodeError:
                pass
    return []
