"""EpisodeRunner: orchestrates one full grounding episode.

Pipeline per episode:
  GroundingEpisode
    → annotation_loader.make_prompt_input   (strips gt_bbox)
    → SkillRetriever.retrieve
    → PromptAgent.generate            (MLLM call)
    → Sam3ExecutorBase.detect         (SAM3 call)
    → evaluator.evaluate_episode      (uses gt_bbox from GroundingEpisode)
    → EpisodeLog

The runner writes nothing — callers handle persistence.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .evaluator import evaluate_episode
from .prompt_agent import PromptAgent
from .sam3_executor import Sam3ExecutorBase
from .schemas import (
    EpisodeLog,
    EpisodeMode,
    EvalResult,
    PromptAction,
    Sam3Prediction,
    GroundingEpisode,
)
from .skill_retriever import SkillRetriever
from .annotation_loader import make_prompt_input

logger = logging.getLogger(__name__)


@dataclass
class RunStats:
    n_total: int = 0
    n_hit: int = 0
    n_error: int = 0
    elapsed_s: float = 0.0
    by_failure: dict[str, int] = field(default_factory=dict)

    @property
    def hit_rate(self) -> float:
        return self.n_hit / self.n_total if self.n_total > 0 else 0.0


class EpisodeRunner:
    """Runs grounding episodes end-to-end.

    Args:
        retriever:   SkillRetriever providing skill context.
        agent:       PromptAgent (wraps MLLM client).
        executor:    Sam3ExecutorBase (real or mock).
        mode:        EpisodeMode applied to all episodes.
        iou_threshold: IoU threshold for a hit (passed to evaluator).
    """

    def __init__(
        self,
        retriever: SkillRetriever,
        agent: PromptAgent,
        executor: Sam3ExecutorBase,
        mode: EpisodeMode = "role_hint",
        iou_threshold: float = 0.5,
        max_attempts: int = 3,
    ) -> None:
        self._retriever = retriever
        self._agent = agent
        self._executor = executor
        self._mode = mode
        self._iou_threshold = iou_threshold
        self._max_attempts = max(1, max_attempts)

    # ------------------------------------------------------------------
    # Single episode
    # ------------------------------------------------------------------

    def run_one(self, episode: GroundingEpisode) -> EpisodeLog:
        """Run a single episode and return an EpisodeLog."""
        # 1. Strip GT — PromptAgent and Executor never see gt_bbox
        prompt_input = make_prompt_input(episode, self._mode)

        # 2. Retrieve relevant skills
        skills = self._retriever.retrieve(
            verb=prompt_input.verb,
            role=prompt_input.role,
            text_hint=prompt_input.text_hint,
            mode=self._mode,
        )

        # 4. Interactive retry (≤ max_attempts, memory-based): the agent proposes a
        #    prompt; if SAM3 returns ZERO boxes the agent is asked again WITH the
        #    failed prompt(s) and gives a DIFFERENT one. The moment SAM3 returns any
        #    box we ACCEPT it (at deployment there is no GT to verify correctness),
        #    so we never retry a wrong-but-present detection. Fewer attempts = better.
        #
        failed_prompts: list[str] = []
        accepted_pred = accepted_result = accepted_action = None
        n_attempts = 0
        for _ in range(self._max_attempts):
            n_attempts += 1
            action = self._agent.generate(
                prompt_input, skills, failed_prompts=failed_prompts or None,
            )
            prompt = action.prompt
            pred = self._executor.detect(
                image_path=prompt_input.image_path,
                prompt=prompt,
                episode_id=episode.episode_id,
            )
            res = evaluate_episode(
                episode, pred, action, iou_threshold=self._iou_threshold
            )
            accepted_pred, accepted_result, accepted_action = pred, res, action
            if len(pred.detections) > 0:
                break  # SAM3 found something — accept (no GT at deployment)
            if prompt not in failed_prompts:
                failed_prompts.append(prompt)  # zero boxes — retry differently

        return _build_log(
            episode, prompt_input.mode, prompt_input.text_hint,
            accepted_action, accepted_pred, accepted_result, n_attempts=n_attempts,
        )

    # ------------------------------------------------------------------
    # Batch
    # ------------------------------------------------------------------

    def run_all(
        self,
        episodes: list[GroundingEpisode],
        *,
        verbose: bool = True,
    ) -> tuple[list[EpisodeLog], RunStats]:
        """Run all episodes; return logs and aggregate stats."""
        logs: list[EpisodeLog] = []
        stats = RunStats()
        t0 = time.monotonic()

        for i, episode in enumerate(episodes):
            try:
                log = self.run_one(episode)
                logs.append(log)
                stats.n_total += 1
                if log.eval_result.get("hit"):
                    stats.n_hit += 1
                ft = log.eval_result.get("failure_type", "unknown")
                stats.by_failure[ft] = stats.by_failure.get(ft, 0) + 1
            except Exception as exc:
                logger.error("Episode %s failed: %s", episode.episode_id, exc, exc_info=True)
                stats.n_error += 1

            if verbose and (i + 1) % 50 == 0:
                logger.info(
                    "Progress %d/%d  hit_rate=%.3f",
                    i + 1, len(episodes), stats.n_hit / max(stats.n_total, 1),
                )

        stats.elapsed_s = time.monotonic() - t0
        logger.info(
            "Completed %d/%d episodes in %.1fs  hit_rate=%.3f  errors=%d",
            stats.n_total, len(episodes), stats.elapsed_s, stats.hit_rate, stats.n_error,
        )
        return logs, stats


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _build_log(
    episode: GroundingEpisode,
    mode: EpisodeMode,
    text_hint: str | None,
    action: PromptAction,
    prediction: Sam3Prediction,
    result: EvalResult,
    n_attempts: int = 1,
) -> EpisodeLog:
    pa = action.model_dump()
    pa["n_attempts"] = n_attempts
    return EpisodeLog(
        episode_id=episode.episode_id,
        image_id=episode.image_id,
        verb=episode.verb,
        role=episode.role,
        mode=mode,
        text_hint=text_hint,
        noun=episode.noun,
        gt_bbox=episode.gt_bbox.to_list() if episode.gt_bbox else None,
        prompt_action=pa,
        sam3_detections=[
            {"bbox": d.bbox.to_list(), "score": d.score, "class_name": d.class_name}
            for d in prediction.detections
        ],
        selected_bbox=prediction.selected_bbox.to_list() if prediction.selected_bbox else None,
        sam3_error=prediction.error,
        eval_result=result.model_dump(),
    )
