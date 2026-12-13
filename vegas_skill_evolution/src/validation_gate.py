"""Gate stage of VEGAS Scan–Mine–Revise–Gate skill evolution.

TASK DEFINITION:
  This framework trains a *target-conditioned SAM3 expression skill*. The gate
  therefore measures how well a skill turns a GIVEN target (oracle red box, shown
  to the LLM only) into a SAM3 text prompt — in ONE shot, with NO IoU feedback and
  NO retry. SAM3 only ever receives the text prompt, never the red box.

  This is NOT a blind discovery gate and NOT an oracle multi-round search gate:
    - blind discovery  = LLM must find the target itself (not our task)
    - oracle trial      = multi-round IoU-feedback prompt search (used for MINING
                          working prompts during training, never for promotion)
    - target-conditioned one-shot (THIS gate) = the promotion criterion

Promotion criterion (primary):
    compare best_of_k_recall first; if tied, compare best_of_k_f1.

  where one_shot_recall = Σn_matched / Σn_gt (instance-level recall of prompt[0]).
  The skill's job is to make SAM3 CAPTURE the given ground-truth target(s); surplus boxes
  (precision/FP) are a DOWNSTREAM selection concern, NOT penalised here. Recall
  scores single (n_gt=1) and group/collective (union / multi-instance) targets on
  one axis, so over-detecting individuals that miss a union target box correctly
  shows up as a recall LOSS.

Auxiliary metrics (logged, not gating): one_shot_hit_rate (binary all-target-found),
best_of_k_recall, best_of_k_hit_rate, mean_iou, mean_prompt_len, mean_detections.

Optimisations:
  - Locked baseline is evaluated once (warm_up) and cached; val episodes are fixed,
    so it is valid for the whole run and re-evaluated only after a promotion.
  - Candidate coverage check rejects empty / placeholder-only / identical diffs
    before spending any SAM3 calls.
  - Diff post-mortem classifies why a rejected candidate gained/lost.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .object_taxonomy import classify_object_type
from .schemas import GroundingEpisode
from .skill_curator import apply_diff
from .skill_retriever import SkillRetriever
from .skill_store import SkillStore
from .target_conditioned_runner import (
    TargetConditionedExpressionRunner,
    aggregate_tc_metrics,
)
from .utils.logging import get_logger

logger = get_logger(__name__)

_EMPTY_BODY_MARKERS = frozenset({
    "(no learned rules yet)",
    "(no learned rules)",
})


def _section_bodies(skill_text: str) -> dict[str, str]:
    """Parse skill markdown → {skill_id: stripped_body} mapping."""
    marker_re = re.compile(r"<!--\s*skill:([\w.\-]+)\s*-->")
    matches = list(marker_re.finditer(skill_text))
    out: dict[str, str] = {}
    for i, m in enumerate(matches):
        sid = m.group(1)
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(skill_text)
        body = skill_text[body_start:body_end].strip()
        body = re.sub(r"^#{1,6}[^\n]*\n", "", body).strip()
        out[sid] = body
    return out


def _candidate_coverage(locked_text: str, candidate_text: str) -> tuple[bool, str]:
    """Return (passes, reason). Fails if no section has a non-trivial change."""
    locked_bodies = _section_bodies(locked_text)
    cand_bodies = _section_bodies(candidate_text)
    changed: list[str] = []
    for sid, body in cand_bodies.items():
        if body == locked_bodies.get(sid, ""):
            continue
        clean = body
        for marker in _EMPTY_BODY_MARKERS:
            clean = clean.replace(marker, "").strip()
        if len(clean) >= 20:
            changed.append(sid)
    if not changed:
        return False, "Rejected (coverage): candidate has no non-trivial section changes"
    return True, f"Coverage OK: changed {changed}"


def _changed_sections(locked_text: str, candidate_text: str) -> list[str]:
    lb, cb = _section_bodies(locked_text), _section_bodies(candidate_text)
    return [sid for sid in cb if cb.get(sid) != lb.get(sid)]


def diagnose_diff(
    locked_hits: dict[str, dict],
    cand_hits: dict[str, dict],
    changed_sections: list[str],
    delta: float,
) -> str:
    """Summarise WHY a candidate diff gained/lost (paired, same val), with guidance."""
    from collections import Counter

    regressions, gains = [], []
    for eid, c in cand_hits.items():
        locked = locked_hits.get(eid)
        if locked is None:
            continue
        if locked["hit"] and not c["hit"]:
            regressions.append(c)
        elif not locked["hit"] and c["hit"]:
            gains.append(c)
    n_reg, n_gain = len(regressions), len(gains)

    def _profile(items: list[dict]) -> tuple[Counter, Counter]:
        roles = Counter(i["role"] for i in items if i["role"])
        otypes = Counter(classify_object_type(i["hint"] or i["prompt"]) for i in items)
        return roles, otypes

    reg_roles, reg_otypes = _profile(regressions)
    _, gain_otypes = _profile(gains)

    if n_reg == 0 and n_gain == 0:
        cause = "no per-sample change (delta is pure eval noise)"
        guidance = "the diff did not move any val sample; treat as noise, keep iterating"
    elif n_reg > n_gain:
        cause = (
            f"OVER-SPECIALIZATION — lost generalization. {n_reg} regressions vs "
            f"{n_gain} gains. New rules in {changed_sections} pushed previously-working "
            f"targets (object_types={dict(reg_otypes)}, roles={dict(reg_roles)}) toward "
            f"over-qualified prompts that miss."
        )
        guidance = (
            "Make the new rules MORE GENERAL, or SCOPE them to fire ONLY when the "
            "bare/simple prompt returns zero or wrong boxes. Preserve the bare-noun-"
            "first default for common cases."
        )
    elif n_gain > 0 and n_gain <= n_reg:
        cause = (
            f"MIXED — helps {n_gain} (object_types={dict(gain_otypes)}) but hurts "
            f"{n_reg} (object_types={dict(reg_otypes)})."
        )
        guidance = (
            "Narrow the new rule's TRIGGER to the subtype it helped; add an explicit "
            "exception so it does not touch the subtypes it hurt."
        )
    else:
        cause = (
            f"UNDER-POWERED — {n_gain} gains, {n_reg} regressions, net positive but "
            f"below threshold. Rules help but are TOO VAGUE to fix enough cases."
        )
        guidance = (
            "Make the new rules MORE SPECIFIC: add concrete visible-form examples for "
            f"the targeted object_types={dict(gain_otypes)} so they fire reliably."
        )

    lines = [
        f"delta={delta:+.3f}  gains={n_gain}  regressions={n_reg}  sections={changed_sections}",
        f"diagnosis: {cause}",
        f"next-iteration guidance: {guidance}",
    ]
    if regressions:
        ex = "; ".join(f"{r['role']}:'{r['prompt']}'" for r in regressions[:5])
        lines.append(f"regressed examples: {ex}")
    return "\n".join(lines)


def _hits_map(logs: list) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for log in logs:
        er = log.eval_result
        out[log.episode_id] = {
            "hit": bool(er.get("hit")),
            "role": er.get("role", ""),
            "hint": getattr(log, "text_hint", "") or "",
            "prompt": er.get("prompt", ""),
        }
    return out


@dataclass
class GateVerdict:
    promoted: bool
    # Legacy one-shot metrics retained for logging compatibility.
    tc_locked_one_shot_hit_rate: float
    tc_candidate_one_shot_hit_rate: float
    tc_one_shot_delta: float
    reason: str
    # F1 (instance-level, max-matching, FP-penalised) — the actual gating quantity.
    tc_locked_one_shot_f1: float = 0.0
    tc_candidate_one_shot_f1: float = 0.0
    # Recall (instance-level Σmatched/Σgt) — logged diagnostic, no FP penalty.
    tc_locked_one_shot_recall: float = 0.0
    tc_candidate_one_shot_recall: float = 0.0
    # Best-of-k recall is the primary promotion quantity.
    tc_locked_best_of_k: float = 0.0
    tc_candidate_best_of_k: float = 0.0
    tc_locked_best_of_k_f1: float = 0.0
    tc_candidate_best_of_k_f1: float = 0.0
    tc_locked_mean_iou: float = 0.0
    tc_candidate_mean_iou: float = 0.0
    tc_candidate_mean_prompt_len: float = 0.0
    tc_candidate_mean_detections: float = 0.0
    locked_from_cache: bool = False
    diff_diagnosis: str = ""

    @property
    def delta(self) -> float:
        return self.tc_one_shot_delta


class TargetConditionedExpressionGate:
    """Promote a candidate skill only if it improves one-shot target→expression.

    Locked and candidate are evaluated with the SAME val episodes, the SAME prompt
    budget (k), and the SAME runner config — a strict paired comparison.

    Args:
        locked_path:     Current locked skill markdown.
        candidate_path:  Proposed candidate skill markdown.
        mllm:            MLLM client.
        executor:        SAM3 executor.
        iou_threshold:   Hit threshold.
        image_dir:       Image resolution dir.
        k:               Fixed prompt budget per episode (one-shot uses prompt[0]).
        mode:            EpisodeMode.
        score_mode:      'set' | 'instance'.
    """

    def __init__(
        self,
        locked_path: Path,
        candidate_path: Path,
        mllm: Any,
        executor: Any,
        *,
        iou_threshold: float = 0.5,
        image_dir: "Path | None" = None,
        k: int = 3,
        mode: str = "role_hint",
        score_mode: str = "set",
    ) -> None:
        self._locked_path = Path(locked_path)
        self._candidate_path = Path(candidate_path)
        self._mllm = mllm
        self._executor = executor
        self._iou_threshold = iou_threshold
        self._image_dir = image_dir
        self._k = k
        self._mode = mode
        self._score_mode = score_mode
        # When True, score with the real multi-round feedback loop (option ②):
        # best_of_k_recall then means "recall after the production-style loop"
        # rather than "recall of the best parallel guess". k is the loop budget.
        # Cache: (locked_text, tc_metrics_dict, hits_map)
        self._locked_cache: tuple[str, dict, dict] | None = None

    # ------------------------------------------------------------------
    def _snapshot_index(self) -> str:
        stem = self._locked_path.stem
        existing = sorted(self._locked_path.parent.glob(f"{stem}.ep*.md"))
        return f"{len(existing) + 1:03d}"

    def _make_runner(self, skill_path: Path) -> TargetConditionedExpressionRunner:
        store = SkillStore(skill_path)
        store.load()
        return TargetConditionedExpressionRunner(
            mllm=self._mllm,
            executor=self._executor,
            retriever=SkillRetriever(store),
            iou_threshold=self._iou_threshold,
            image_dir=self._image_dir,
            k=self._k,
            mode=self._mode,
            score_mode=self._score_mode,
        )

    def _run(self, skill_path: Path, val_episodes: list[GroundingEpisode], label: str) -> tuple[dict, dict]:
        runner = self._make_runner(skill_path)
        logs, _ = runner.run_all(val_episodes)
        metrics = aggregate_tc_metrics(logs)
        logger.info(
            "[TC GATE] %-16s best_of_%d_R=%.4f best_of_%d_F1=%.4f one_shot_F1=%.4f "
            "mean_iou=%.4f mean_prompt_len=%.2f mean_det=%.2f n=%d",
            label, self._k, metrics["best_of_k_recall"], self._k,
            metrics["best_of_k_f1"], metrics["one_shot_f1"],
            metrics["mean_iou"], metrics["mean_prompt_len"], metrics["mean_detections"],
            metrics["n"],
        )
        return metrics, _hits_map(logs)

    # ------------------------------------------------------------------
    def warm_up(self, val_episodes: list[GroundingEpisode]) -> float:
        """Evaluate the locked baseline once; cache it for the whole run."""
        locked_text = self._locked_path.read_text(encoding="utf-8")
        logger.info("[TC GATE] Warming up locked baseline (target-conditioned one-shot)")
        metrics, hits = self._run(self._locked_path, val_episodes, "locked(warm-up)")
        self._locked_cache = (locked_text, metrics, hits)
        return metrics["best_of_k_recall"]

    # ------------------------------------------------------------------
    def evaluate(self, val_episodes: list[GroundingEpisode]) -> GateVerdict:
        candidate_text = self._candidate_path.read_text(encoding="utf-8")
        locked_text = self._locked_path.read_text(encoding="utf-8")

        # Guard: malformed
        if not re.search(r"<!--\s*skill:", candidate_text):
            reason = "Rejected: candidate has no skill markers (curator output malformed)"
            logger.warning(reason)
            return GateVerdict(False, 0.0, 0.0, 0.0, reason)

        # Guard: identical
        if candidate_text.strip() == locked_text.strip():
            reason = "Rejected: candidate identical to locked (no change)"
            logger.info(reason)
            return GateVerdict(False, 0.0, 0.0, 0.0, reason)

        # Coverage (free)
        passes, cov_reason = _candidate_coverage(locked_text, candidate_text)
        logger.info("[TC GATE] %s", cov_reason)
        if not passes:
            return GateVerdict(False, 0.0, 0.0, 0.0, cov_reason)

        # Locked baseline: cached unless locked.md changed (after a promotion)
        from_cache = False
        if self._locked_cache is not None and self._locked_cache[0] == locked_text:
            locked_metrics, locked_hits = self._locked_cache[1], self._locked_cache[2]
            from_cache = True
            logger.info("[TC GATE] locked(cached)     F1=%.4f (R=%.4f hit=%.4f, no re-eval)",
                        locked_metrics["one_shot_f1"], locked_metrics["one_shot_recall"],
                        locked_metrics["one_shot_hit_rate"])
        else:
            logger.info("[TC GATE] Locked changed — re-evaluating baseline")
            locked_metrics, locked_hits = self._run(self._locked_path, val_episodes, "locked(refresh)")
            self._locked_cache = (locked_text, locked_metrics, locked_hits)

        # Candidate (same val, same k, same config)
        cand_metrics, cand_hits = self._run(self._candidate_path, val_episodes, "candidate")

        # Promotion compares best-of-k recall first, then best-of-k F1.
        locked_rec = locked_metrics["best_of_k_recall"]
        cand_rec = cand_metrics["best_of_k_recall"]
        locked_one_shot_rec = locked_metrics["one_shot_recall"]
        cand_one_shot_rec = cand_metrics["one_shot_recall"]
        locked_os = locked_metrics["one_shot_hit_rate"]
        cand_os = cand_metrics["one_shot_hit_rate"]
        locked_f1 = locked_metrics["one_shot_f1"]
        cand_f1 = cand_metrics["one_shot_f1"]
        delta = round(cand_rec - locked_rec, 4)
        bestk_f1_delta = round(
            cand_metrics["best_of_k_f1"] - locked_metrics["best_of_k_f1"], 4
        )
        promoted = cand_rec > locked_rec or (cand_rec == locked_rec and bestk_f1_delta > 0.0)

        diagnosis = diagnose_diff(
            locked_hits, cand_hits, _changed_sections(locked_text, candidate_text), delta,
        )
        logger.info("[TC GATE] diff post-mortem:\n%s", diagnosis)

        if promoted:
            snapshot_path = self._locked_path.with_suffix(f".ep{self._snapshot_index()}.md")
            snapshot_path.write_text(candidate_text, encoding="utf-8")
            logger.info("Saved skill snapshot to %s", snapshot_path)

            diff_path = self._candidate_path.with_suffix(".json")
            if diff_path.exists():
                diff = json.loads(diff_path.read_text(encoding="utf-8"))
                self._locked_path.write_text(apply_diff(locked_text, diff), encoding="utf-8")
                logger.info("[TC GATE] Applied diff surgically to locked skill")
            else:
                logger.warning("No diff JSON at %s; copying candidate", diff_path)
                self._locked_path.write_text(candidate_text, encoding="utf-8")

            self._locked_cache = None  # locked changed
            reason = (f"Promoted: best-of-k Recall delta={delta:+.4f} > 0, "
                      f"best-of-k F1 delta={bestk_f1_delta:+.4f}")
        elif cand_rec == locked_rec:
            reason = (f"Rejected: best-of-k Recall tied and F1 delta={bestk_f1_delta:+.4f} <= 0")
        else:
            reason = f"Rejected: best-of-k Recall regressed (delta={delta:+.4f} < 0)"

        logger.info(reason)
        return GateVerdict(
            promoted=promoted,
            tc_locked_one_shot_hit_rate=locked_os,
            tc_candidate_one_shot_hit_rate=cand_os,
            tc_one_shot_delta=delta,
            reason=reason,
            tc_locked_one_shot_f1=locked_f1,
            tc_candidate_one_shot_f1=cand_f1,
            tc_locked_one_shot_recall=locked_one_shot_rec,
            tc_candidate_one_shot_recall=cand_one_shot_rec,
            tc_locked_best_of_k=locked_metrics["best_of_k_recall"],
            tc_candidate_best_of_k=cand_metrics["best_of_k_recall"],
            tc_locked_best_of_k_f1=locked_metrics["best_of_k_f1"],
            tc_candidate_best_of_k_f1=cand_metrics["best_of_k_f1"],
            tc_locked_mean_iou=locked_metrics["mean_iou"],
            tc_candidate_mean_iou=cand_metrics["mean_iou"],
            tc_candidate_mean_prompt_len=cand_metrics["mean_prompt_len"],
            tc_candidate_mean_detections=cand_metrics["mean_detections"],
            locked_from_cache=from_cache,
            diff_diagnosis=diagnosis,
        )

