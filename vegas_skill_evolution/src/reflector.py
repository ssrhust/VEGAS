"""Summarise evaluation failures into a concise diagnosis for the skill curator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .schemas import EpisodeLog, EvalResult


@dataclass
class FailureCase:
    """One concrete failure, with everything needed for visual LLM analysis."""
    episode_id: str
    verb: str
    role: str
    hint: str
    prompt_used: str
    rationale: str
    failure_type: str
    iou: float
    gt_bbox: list[float] | None
    pred_bbox: list[float] | None
    image_path: Path | None  # resolved absolute path, or None if not found


@dataclass
class SuccessCase:
    """A prompt that DID localise its target in this run (free positive evidence)."""
    episode_id: str
    verb: str
    role: str
    hint: str
    prompt: str
    iou: float


@dataclass
class FailureSummary:
    worst_samples: list[str]
    worst_roles: list[str]
    patterns: list[str] = field(default_factory=list)
    raw_text: str = ""
    failure_cases: list[FailureCase] = field(default_factory=list)
    worst_image_path: Path | None = None  # kept for backward compat
    # Free positive evidence harvested from the same train pass: prompts that hit.
    # Fed to the curator so it learns what WORKS, not only what failed — no extra
    # SAM3 calls. (Same-image winning/losing contrast is handled by the stronger,
    # causal PromptTrialSearch, so we deliberately do NOT fabricate cross-instance
    # contrast pairs here.)
    success_cases: list = field(default_factory=list)
    # Verified working prompts discovered by PromptTrialSearch (trial-and-error
    # against the real SAM3). Loosely typed (list[TrialOutcome]) to avoid a
    # reflector ↔ prompt_trial import cycle.
    trial_outcomes: list = field(default_factory=list)


class Reflector:
    def __init__(
        self,
        top_k_failures: int = 10,
        failure_iou_threshold: float = 0.3,
    ) -> None:
        self.top_k = top_k_failures
        self.failure_iou = failure_iou_threshold

    # ------------------------------------------------------------------
    def reflect(
        self,
        logs: list[EpisodeLog],
        agg: dict,
    ) -> FailureSummary:
        """Analyse a batch of EpisodeLogs and return a FailureSummary.

        Args:
            logs: Full EpisodeLog objects (contain prompt, gt_bbox, pred_bbox).
            agg:  Aggregate metrics dict from aggregate_results().
        """
        eval_results = [EvalResult(**log.eval_result) for log in logs]

        # Sort failures by IoU ascending (worst first)
        failed = [r for r in eval_results if not r.hit]
        sorted_failures = sorted(failed, key=lambda r: r.iou)
        worst_results = sorted_failures[: self.top_k]
        worst_sample_ids = [r.episode_id for r in worst_results]

        # Build episode_id → log index for quick lookup
        log_by_id = {log.episode_id: log for log in logs}

        # Worst roles by hit_rate ascending
        by_role = agg.get("by_role", {})
        worst_roles = sorted(by_role, key=lambda r: by_role[r]["hit_rate"])

        patterns = self._detect_patterns(by_role)
        hit_rate = agg.get("hit_rate", 0.0)

        # Build structured FailureCase objects for all failures
        failure_cases: list[FailureCase] = []
        concrete_failures = []
        for r in worst_results:
            log = log_by_id.get(r.episode_id)
            prompt_used = r.prompt or (log.prompt_action.get("prompt", "") if log else "")
            rationale = (log.prompt_action.get("rationale", "") if log else "")
            hint = (log.text_hint or "") if log else ""

            # Try to resolve absolute image path
            image_path: Path | None = None
            if log and log.image_id:
                p = Path(log.image_id)
                image_path = p if p.is_absolute() and p.exists() else None

            failure_cases.append(FailureCase(
                episode_id=r.episode_id,
                verb=r.verb,
                role=r.role,
                hint=hint,
                prompt_used=prompt_used,
                rationale=rationale,
                failure_type=r.failure_type,
                iou=r.iou,
                gt_bbox=r.gt_bbox,
                pred_bbox=r.pred_bbox,
                image_path=image_path,
            ))

            gt = r.gt_bbox
            pred = r.pred_bbox
            detail = (
                f"  episode: {r.episode_id}\n"
                f"  verb={r.verb}  role={r.role}  hint='{hint}'\n"
                f"  prompt_sent_to_SAM3: '{prompt_used}'\n"
                f"  rationale: '{rationale}'\n"
                f"  failure: {r.failure_type}  iou={r.iou:.3f}\n"
                f"  gt_bbox: {[round(v) for v in gt] if gt else 'n/a'}\n"
                f"  pred_bbox: {[round(v) for v in pred] if pred else 'none'}"
            )
            concrete_failures.append(detail)

        # Harvest free positive evidence from the SAME train pass: prompts that hit.
        success_cases = self._collect_positives(eval_results, log_by_id)

        summary_text = self._format(
            worst_sample_ids, worst_roles, patterns,
            hit_rate, by_role, concrete_failures,
            success_cases,
        )

        worst_image_path = failure_cases[0].image_path if failure_cases else None

        return FailureSummary(
            worst_samples=worst_sample_ids,
            worst_roles=worst_roles[:5],
            patterns=patterns,
            raw_text=summary_text,
            failure_cases=failure_cases,
            worst_image_path=worst_image_path,
            success_cases=success_cases,
        )

    # ------------------------------------------------------------------
    def _collect_positives(
        self,
        eval_results: list[EvalResult],
        log_by_id: dict,
        max_success: int = 8,
    ) -> "list[SuccessCase]":
        """Group results by (verb, role); return the top hits as positive evidence."""
        from collections import defaultdict

        hits_by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in eval_results:
            if not r.hit:
                continue
            prompt = (r.prompt or "").strip()
            if not prompt:
                continue
            log = log_by_id.get(r.episode_id)
            hits_by_group[(r.verb, r.role)].append({
                "episode_id": r.episode_id, "verb": r.verb, "role": r.role,
                "hint": (log.text_hint or "") if log else "",
                "prompt": prompt, "iou": r.iou,
            })

        # Top ≤2 hits per group, then global top by IoU, deduped on (verb, role, prompt).
        all_hits: list[dict] = []
        for recs in hits_by_group.values():
            recs.sort(key=lambda x: x["iou"], reverse=True)
            all_hits.extend(recs[:2])
        all_hits.sort(key=lambda x: x["iou"], reverse=True)

        success: list[SuccessCase] = []
        seen: set[tuple[str, str, str]] = set()
        for rec in all_hits:
            key = (rec["verb"], rec["role"], rec["prompt"].lower())
            if key in seen:
                continue
            seen.add(key)
            success.append(SuccessCase(
                episode_id=rec["episode_id"], verb=rec["verb"], role=rec["role"],
                hint=rec["hint"], prompt=rec["prompt"], iou=round(rec["iou"], 4),
            ))
            if len(success) >= max_success:
                break
        return success

    # ------------------------------------------------------------------
    def _detect_patterns(self, by_role: dict) -> list[str]:
        patterns: list[str] = []
        for role, stats in by_role.items():
            hr = stats.get("hit_rate", 0.0)
            if hr < 0.3:
                patterns.append(
                    f"Very low hit rate for role '{role}' "
                    f"(hit_rate={hr:.2f}, n={stats.get('n', 0)})"
                )
        return patterns

    def _format(
        self,
        worst_samples: list[str],
        worst_roles: list[str],
        patterns: list[str],
        hit_rate: float,
        by_role: dict,
        concrete_failures: list[str],
        success_cases: "list[SuccessCase] | None" = None,
    ) -> str:
        lines = [
            f"## Reflection — hit_rate={hit_rate:.4f}",
            "",
            "### Worst roles",
        ]
        for r in worst_roles[:5]:
            stats = by_role.get(r, {})
            lines.append(
                f"- {r}: hit_rate={stats.get('hit_rate', 0):.3f}"
                f"  mean_iou={stats.get('mean_iou', 0):.3f}"
                f"  n={stats.get('n', 0)}"
            )

        lines += ["", "### Detected patterns"]
        if patterns:
            for p in patterns:
                lines.append(f"- {p}")
        else:
            lines.append("- (none detected)")

        if concrete_failures:
            lines += ["", "### Concrete failure cases (prompt sent → what went wrong)"]
            for detail in concrete_failures:
                lines.append(detail)
                lines.append("")

        if success_cases:
            lines += ["### What already works (verified hits, same run — reuse these patterns)"]
            for s in success_cases:
                lines.append(
                    f"- verb={s.verb} role={s.role} hint='{s.hint}': "
                    f"'{s.prompt}' (IoU={s.iou:.2f})"
                )
            lines.append("")

        lines += ["### Worst sample IDs"]
        lines.append(", ".join(worst_samples[:10]))

        return "\n".join(lines)
