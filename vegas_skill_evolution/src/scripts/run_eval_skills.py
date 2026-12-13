"""Evaluate the current SAM3 prompting skill

Usage examples:
  # Mock mode (no GPU, no API key required)
  python run_eval_skills.py --data-root data/annotations --mock-sam3 --mock-mllm --limit 20

  # Real mode
  python run_eval_skills.py \\
      --data-root data/annotations --split dev --mode role_hint \\
      --output outputs/runs/dev_hint --limit 200

Outputs:
  <output>/episodes.jsonl    — per-episode log
  <output>/metrics.json      — aggregate metrics
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from vegas_skill_evolution.episode_runner import EpisodeRunner, RunStats
from vegas_skill_evolution.evaluator import aggregate_results
from vegas_skill_evolution.mllm_client import MockMLLMClient, OpenAICompatibleClient
from vegas_skill_evolution.prompt_agent import PromptAgent
from vegas_skill_evolution.sam3_executor import MockSam3Executor, RealSam3Executor
from vegas_skill_evolution.schemas import EvalResult
from vegas_skill_evolution.skill_retriever import SkillRetriever
from vegas_skill_evolution.skill_store import SkillStore
from vegas_skill_evolution.annotation_loader import load_episodes
from vegas_skill_evolution.utils.jsonl import append_jsonl

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate SAM3 prompting skill on grounding data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Data
    p.add_argument("--data-root", default="data",
                   help="Root directory containing annotation splits")
    p.add_argument("--annotation", default=None,
                   help="Explicit annotation JSON path (overrides --data-root + --split)")
    p.add_argument("--split", default="dev", choices=["train", "dev", "test"],
                   help="Annotation split to evaluate on")
    p.add_argument("--images-dir", default=None,
                   help="Directory containing images (default: <data-root>/images)")
    # Skill
    p.add_argument("--skill", default="vegas_agent/grounding/sam3_prompting_skill.md",
                   help="Path to the skill markdown file")
    # Episode mode
    p.add_argument("--mode", default="role_hint",
                   choices=["role_only", "role_hint", "oracle_target"],
                   help="Episode mode controlling what text hint is exposed to PromptAgent")
    # Sampling
    p.add_argument("--limit", type=int, default=None,
                   help="Subsample to this many episodes (for quick runs)")
    # Output
    p.add_argument("--output", default="outputs/runs/eval",
                   help="Output directory for results")
    # Mock flags
    p.add_argument("--mock-sam3", action="store_true",
                   help="Use MockSam3Executor (no GPU required)")
    p.add_argument("--mock-mllm", action="store_true",
                   help="Use MockMLLMClient (no API key required)")
    # Real SAM3 settings
    p.add_argument("--sam3-endpoint", default="",
                   help="SAM3 server endpoint")
    p.add_argument("--sam3-threshold", type=float, default=0.3)
    # Real MLLM settings
    p.add_argument("--mllm-model", default="",
                   help="MLLM model name")
    p.add_argument("--mllm-base-url", default="",
                   help="OpenAI-compatible API base URL")
    p.add_argument("--mllm-api-key", default="",
                   help="API key (or set via OPENAI_API_KEY env var)")
    # Evaluation
    p.add_argument("--iou-threshold", type=float, default=0.5)
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        stream=sys.stdout,
    )
    logger = logging.getLogger(__name__)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", out_dir.resolve())

    # ------------------------------------------------------------------
    # Load episodes
    # ------------------------------------------------------------------
    data_root = Path(args.data_root)
    if args.annotation:
        ann_path = Path(args.annotation)
    else:
        ann_path = data_root / f"{args.split}.json"
    images_dir = Path(args.images_dir) if args.images_dir else data_root / "images"
    logger.info("Loading grounding data episodes from %s  mode=%s  limit=%s",
                ann_path, args.mode, args.limit)
    episodes = load_episodes(
        annotation_path=ann_path,
        images_dir=images_dir,
        mode=args.mode,
        max_episodes=args.limit,
        )

    logger.info("Loaded %d episodes", len(episodes))
    if not episodes:
        logger.error("No episodes loaded — check data paths")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Build pipeline components
    # ------------------------------------------------------------------
    skill_path = Path(args.skill)
    store = SkillStore(skill_path)
    store.load()
    logger.info("Loaded %d skill sections from %s", len(store.all_skills()), skill_path.name)

    retriever = SkillRetriever(store)

    if args.mock_mllm:
        logger.info("Using MockMLLMClient")
        mllm = MockMLLMClient()
    else:
        api_key = args.mllm_api_key or os.environ.get("OPENAI_API_KEY", "")
        base_url = args.mllm_base_url or os.environ.get("OPENAI_BASE_URL", "")
        logger.info("Using OpenAICompatibleClient model=%s", args.mllm_model)
        mllm = OpenAICompatibleClient(
            model=args.mllm_model,
            api_key=api_key,
            base_url=base_url,
            max_tokens=4096,
            thinking={"type": "disabled"},  # keep reasoning disabled for structured JSON output
        )

    agent = PromptAgent(mllm)

    if args.mock_sam3:
        logger.info("Using MockSam3Executor")
        executor = MockSam3Executor()
    else:
        logger.info("Using RealSam3Executor endpoint=%s threshold=%s",
                    args.sam3_endpoint, args.sam3_threshold)
        executor = RealSam3Executor(
            endpoint=args.sam3_endpoint,
            threshold=args.sam3_threshold,
        )

    runner = EpisodeRunner(
        retriever=retriever,
        agent=agent,
        executor=executor,
        mode=args.mode,
        iou_threshold=args.iou_threshold,
    )

    # ------------------------------------------------------------------
    # Run episodes — write each result immediately on completion
    # ------------------------------------------------------------------
    logger.info("Starting evaluation (%d episodes)...", len(episodes))
    episodes_path = out_dir / "episodes.jsonl"
    eval_results: list[EvalResult] = []
    stats = RunStats()
    import time as _time
    t0 = _time.monotonic()

    for i, episode in enumerate(episodes):
        try:
            log = runner.run_one(episode)
            stats.n_total += 1
            if log.eval_result.get("hit"):
                stats.n_hit += 1
            ft = log.eval_result.get("failure_type", "unknown")
            stats.by_failure[ft] = stats.by_failure.get(ft, 0) + 1
        except Exception as exc:
            logger.error("Episode %s failed: %s", episode.episode_id, exc, exc_info=True)
            stats.n_error += 1
            continue

        append_jsonl(episodes_path, log)
        er_data = log.eval_result
        eval_results.append(EvalResult(**er_data))

        if (i + 1) % 50 == 0:
            logger.info(
                "Progress %d/%d  hit_rate=%.3f",
                i + 1, len(episodes), stats.n_hit / max(stats.n_total, 1),
            )


    stats.elapsed_s = _time.monotonic() - t0
    logger.info(
        "Completed %d/%d episodes in %.1fs  hit_rate=%.3f  errors=%d",
        stats.n_total, len(episodes), stats.elapsed_s, stats.hit_rate, stats.n_error,
    )

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    metrics = aggregate_results(eval_results)
    metrics["run_config"] = {
        "split": args.split,
        "mode": args.mode,
        "n_episodes_requested": args.limit,
        "iou_threshold": args.iou_threshold,
        "mock_sam3": args.mock_sam3,
        "mock_mllm": args.mock_mllm,
        "skill_file": str(skill_path),
        "annotation": str(ann_path),
    }

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    print(f"\n{'='*55}")
    print(f"  Eval results — {args.mode}  split={args.split}")
    print(f"{'='*55}")
    print(f"  Episodes : {metrics.get('n_episodes', 0)}")
    print(f"  Hit rate : {metrics.get('hit_rate', 0):.4f}  (IoU >= {args.iou_threshold})")
    print(f"  Mean IoU : {metrics.get('mean_iou', 0):.4f}")
    print("\n  Per role:")
    for role, rv in metrics.get("by_role", {}).items():
        print(f"    {role:<16} hit={rv['hit_rate']:.3f}  iou={rv['mean_iou']:.3f}  n={rv['n']}")
    print("\n  Failure breakdown:")
    for ft, cnt in metrics.get("by_failure_type", {}).items():
        print(f"    {ft:<16} {cnt}")
    print(f"\n  Output: {out_dir.resolve()}")
    print(f"{'='*55}\n")

    logger.info("Done.  metrics.json written to %s", metrics_path)


if __name__ == "__main__":
    main()
