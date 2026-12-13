"""Run VEGAS offline Scan–Mine–Revise–Gate skill-evolution cycles.

TASK DEFINITION (important):
  This framework trains a *target-conditioned SAM3 expression skill*, NOT a target
  discovery policy. The target is GIVEN (an oracle red box shown to the LLM only);
  the skill's job is to rewrite that target into a SAM3 text prompt. SAM3 never
  sees the box — it receives the text prompt alone.

Two distinct phases, two distinct uses of the oracle box:
  TRAINING (mining): --oracle runs failed train samples through PromptTrialSearch
    — multi-round, IoU-feedback prompt search with the red box visible to the LLM
    — to MINE working prompts and failure modes for the curator. Mining only.
  VALIDATION (promotion): the TargetConditionedExpressionGate scores locked vs
    candidate by ONE-SHOT / fixed-budget target→expression on a held-out val split
    (no IoU feedback, no retry). This — not the oracle trial solved rate — is the
    promotion criterion.

  End-to-end eval is a discovery check, never the main promotion gate.

Usage examples:
  # Mock mode (no GPU, no API key required)
  python run_evolve_skills.py --mock-sam3 --mock-mllm --episodes 2 --limit 30

  # Recommended real run: oracle trial mining + target-conditioned gate
  python run_evolve_skills.py --oracle --llm-curator \\
      --episodes 5 --limit 100 --val-limit 100 --k-prompts 3

Outputs:
  <output>/evolution_log.jsonl  — per-episode mining + gate verdicts
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import yaml

# Load .env so API credentials are available without
# manual export. Explicit shell env still wins (override=False).
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[4] / ".env", override=False)
except Exception:
    pass

from vegas_skill_evolution.evaluator import aggregate_results
from vegas_skill_evolution.mllm_client import MockMLLMClient, OpenAICompatibleClient
from vegas_skill_evolution.prompt_trial import PromptTrialSearch
from vegas_skill_evolution.reflector import Reflector
from vegas_skill_evolution.sam3_executor import MockSam3Executor, RealSam3Executor
from vegas_skill_evolution.schemas import EvalResult
from vegas_skill_evolution.skill_curator import SkillCurator
from vegas_skill_evolution.skill_retriever import SkillRetriever
from vegas_skill_evolution.skill_store import SkillStore
from vegas_skill_evolution.annotation_loader import load_episodes
from vegas_skill_evolution.utils.logging import configure_logging, get_logger
from vegas_skill_evolution.validation_gate import GateVerdict

logger = get_logger(__name__)


def load_config(path: str | None) -> dict:
    """Load the user-supplied YAML configuration."""
    if not path:
        raise ValueError("Pass --config with a completed YAML configuration")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
def build_mining_searcher(
    mllm, executor, *, iou_threshold: float, trial_rounds: int,
    image_dir, score_mode: str,
) -> "PromptTrialSearch":
    """Build the PromptTrialSearch used for TRIAL MINING (not the gate, not the scan).

    Centralised so trial settings reliably reach the miner.
    """
    return PromptTrialSearch(
        mllm=mllm, executor=executor, iou_threshold=iou_threshold,
        max_rounds=trial_rounds, image_dir=image_dir,
        score_mode=score_mode,
    )


# ---------------------------------------------------------------------------
# Failure-analysis dump (human-in-the-loop curation, no LLM curator)
# ---------------------------------------------------------------------------

def _write_analysis_dump(path, ep: int, agg: dict, summary) -> None:
    """Write a concise markdown of failures + trial findings for manual review."""
    lines = [
        f"# Failure analysis — Episode {ep}",
        "",
        f"Train hit_rate={agg.get('hit_rate', 0):.3f}  mean_iou={agg.get('mean_iou', 0):.3f}  "
        f"n={agg.get('n_episodes', 0)}",
        "",
    ]
    outcomes = getattr(summary, "trial_outcomes", []) or []
    if outcomes:
        lines += ["## Trial findings (agent prompt → best working prompt)", ""]
        for o in outcomes:
            status = "SOLVED" if o.solved else f"unsolved (best IoU={o.best_iou:.2f})"
            lines.append(
                f"- **{o.episode_id}**  verb={o.verb}  hint='{o.hint}': "
                f"`{o.failed_prompt}` ({o.failed_iou:.2f}) → `{o.best_prompt}` "
                f"({o.best_iou:.2f})  [{status}]"
            )
            if o.insight:
                lines.append(f"    - one-shot rule: {o.insight}")
        lines.append("")
    cases = getattr(summary, "failure_cases", []) or []
    if cases:
        lines += ["## Failure cases (raw)", ""]
        for c in cases:
            gt = [round(v) for v in c.gt_bbox] if c.gt_bbox else None
            pred = [round(v) for v in c.pred_bbox] if c.pred_bbox else None
            lines.append(
                f"- {c.episode_id}  verb={c.verb}  hint='{c.hint}'  prompt='{c.prompt_used}'  "
                f"iou={c.iou:.2f}  type={c.failure_type}  gt={gt}  pred={pred}"
            )
        lines.append("")
    lines += [
        "## Manual actions",
        "- Clean noun→surface rewrites already auto-applied to skills/noun_rewrites.json.",
        "- Review the patterns above and edit the shared.* / cardinality.* / object.*",
        "  sections in vegas_agent/grounding/sam3_prompting_skill.md directly",
        "  for any STRUCTURAL fix",
        "  (groups, selection, new surface-form rule). Do NOT add role.* / general.* "
        "sections — they are forbidden by the curator schema.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Proposed-rules sink (human review)
# ---------------------------------------------------------------------------

def _append_proposed_rules(path, ep: int, verdict, diff, dstats: dict) -> None:
    """Append an UNPROMOTED-but-applied candidate diff for human review.

    Skill DISCOVERY is not pure auto-RL: a rule can be genuinely useful (e.g. it
    cuts mean_attempts_to_hit) without immediately raising the val one-shot hit
    rate above the promotion threshold. Rather than discard such rules, we sink
    them here so a human can review and merge the good ones into the locked skill.
    """
    if diff is None:
        return
    lines = [
        f"\n## Episode {ep} — NOT promoted (gate_delta={verdict.tc_one_shot_delta:+.4f})",
        f"- reason: {verdict.reason}",
        f"- applied sections: {dstats.get('applied_sections', [])}",
        f"- curator reasoning: {diff.get('reasoning', '')}",
        "",
    ]
    for ch in (diff.get("changes", []) or []):
        sid = ch.get("skill_id", "")
        if sid in dstats.get("applied_sections", []):
            lines.append(f"### change → `{sid}`\n{ch.get('new_body', '').strip()}\n")
    for ns in (diff.get("new_sections", []) or []):
        sid = ns.get("skill_id", "")
        if sid in dstats.get("applied_sections", []):
            lines.append(f"### new section → `{sid}` ({ns.get('title', '')})\n{ns.get('new_body', '').strip()}\n")
    header = ""
    p = Path(path)
    if not p.exists():
        header = (
            "# Proposed SAM3 skill rules (awaiting human review)\n\n"
            "Candidate edits that APPLIED cleanly (shared/cardinality/object schema) "
            "but did NOT clear the promotion gate. Review and merge the useful ones "
            "into `vegas_agent/grounding/sam3_prompting_skill.md` by hand.\n"
        )
    with open(p, "a", encoding="utf-8") as f:
        f.write(header + "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evolve the SAM3 prompting skill",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", required=True,
                   help="Completed YAML configuration")
    p.add_argument("--episodes", type=int, default=None,
                   help="Number of evolution cycles (overrides config)")
    p.add_argument("--train-split", default=None,
                   choices=["train", "dev", "test"],
                   help="grounding data split for training episodes (default: config train_split)")
    p.add_argument("--val-split", default=None,
                   choices=["train", "dev", "test"],
                   help="grounding data split for validation gate (default: config val_split)")
    p.add_argument("--limit", type=int, default=None,
                   help="Max train episodes per cycle (overrides config)")
    p.add_argument("--val-limit", type=int, default=50,
                   help="Validation episodes per gate check")
    p.add_argument("--mock-sam3", action="store_true",
                   help="Use MockSam3Executor (no GPU required)")
    p.add_argument("--mock-mllm", action="store_true",
                   help="Use MockMLLMClient (no API key required)")
    p.add_argument("--include-object-types", default=None,
                   help="OBJECT-TAXONOMY bucket training (recommended): comma-separated "
                        "object types to keep — person,weapon,vehicle,sign,covered_body,"
                        "structure,object. Filters train AND val by classify_object_type"
                        "(hint), matching the retriever's object×cardinality organisation. "
                        "Combine with --include-roles for the group/cardinality axis.")
    p.add_argument("--role", default=None,
                   help="Train/eval on a single grounding data role only (e.g. 'agent'). "
                        "For per-role fine-tuning (stage 2). "
                        "Both train and val are filtered to this role.")
    p.add_argument("--exclude-roles", default=None,
                   help="Comma-separated roles to EXCLUDE (e.g. 'agent'). "
                        "Lets you train every non-agent role together.")
    p.add_argument("--include-roles", default=None,
                   help="Comma-separated custom role set to train (e.g. 'item,tool,substance'). "
                        "Use to train a group of related roles together.")
    p.add_argument("--trial-cases", type=int, default=3,
                   help="Number of failed train samples to mine per episode")
    p.add_argument("--trial-iou-ceiling", type=float, default=1.0,
                   help="trial mode: retry failures with IoU ≤ this. Default 1.0 = retry ALL "
                        "non-hits (no wrong-object/borderline distinction). Lower it (e.g. 0.3) "
                        "to skip borderline boxes that plateau regardless of phrasing.")
    p.add_argument("--trial-rounds", type=int, default=3,
                   help="Max propose→SAM3 rounds per trial case (hard cap 5)")
    p.add_argument("--learn-rewrites", action="store_true",
                   help="Auto-persist mined noun→surface rewrites to noun_rewrites.json. "
                        "OFF by default — it overfits image-specific phrases for object/"
                        "substance roles; review the dump and add generalisable rewrites by hand.")
    p.add_argument("--llm-curator", action="store_true",
                   help="Use the LLM SkillCurator (per-case analysis + prose patch) and "
                        "the val gate. Default OFF: the loop only does deterministic "
                        "noun-rewrite delivery and writes a failure-analysis dump for a "
                        "human to review and edit the agent/skill directly.")
    # Scan is always target-conditioned; oracle trial search is Mine-only.
    p.add_argument("--train-k-prompts", type=int, default=3,
                   help="Number of prompts emitted by one Scan LLM call (default 3).")
    p.add_argument("--oracle", action="store_true",
                   help="Enable oracle-box TRIAL MINING for failed train samples. "
                        "PromptTrialSearch uses the oracle box for multi-round "
                        "IoU-feedback search to mine working prompts and failure modes. "
                        "This is Mine-only; Scan and validation use target-conditioned "
                        "fixed-budget expression.")
    p.add_argument("--k-prompts", type=int, default=3,
                   help="Number of prompts emitted per validation episode.")
    p.add_argument("--regen-episode", type=int, default=0, dest="regen_episode",
                   help="REGEN MODE: re-run ONLY this episode number (rebuild its "
                        "train-scan failures), curate a candidate, ARCHIVE it, and SKIP the "
                        "warm-up + promotion gate. For manually reviewing a rejected-but-"
                        "promising candidate whose .md was overwritten. Pair with "
                        "--locked-override to set the locked skill that episode saw.")
    p.add_argument("--locked-override", default=None, dest="locked_override",
                   help="Use this skill .md as the locked baseline (overrides config skill.path). "
                        "E.g. point at the ep snapshot the target episode actually evolved from.")
    p.add_argument("--score-mode", default="set", choices=["set", "instance"],
                   help="Description level for PromptTrialSearch trial mining. 'set': "
                        "extract-then-pick, hit iff the target is among the boxes, extras "
                        "NOT penalised. 'instance': single target, boxes on other objects "
                        "are FP (score = best_iou * precision). NOTE: this currently only "
                        "affects trial MINING; the TC train scan and the TC promotion gate "
                        "score on set/best-IoU one-shot regardless of this flag.")
    p.add_argument("--resume", action="store_true",
                   help="Resume from last completed episode in evolution_log.jsonl")
    p.add_argument("--output", default=None,
                   help="Override output directory")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    cfg = load_config(args.config)

    configure_logging(args.log_level)

    # ---------------------------------------------------------------- Config
    max_episodes = args.episodes or cfg["run"].get("max_episodes", 3)
    if args.regen_episode:
        # Regen mode runs ONLY the requested episode (its train sample is seeded
        # independently for manual review).
        max_episodes = args.regen_episode
    data_cfg = cfg["data"]
    if not data_cfg.get("data_root"):
        raise ValueError("Set data.data_root in the config")
    data_root = Path(data_cfg["data_root"])
    jsons_dir = data_root
    images_dir = data_root / data_cfg.get("images_subdir", "images")
    train_split = args.train_split or data_cfg.get("train_split", "train")
    val_split = args.val_split or data_cfg.get("val_split", "dev")
    train_limit = args.limit or data_cfg.get("max_episodes")
    mode = cfg["episode"].get("mode", "role_hint")
    iou_threshold = cfg["episode"].get("iou_threshold", 0.5)

    out_dir = Path(args.output or cfg["run"].get("output_dir", "outputs/runs")) / "evolve"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ Data
    from vegas_skill_evolution.annotation_loader import _SKIP_ROLES as _BASE_SKIP
    _exclude = frozenset(r.strip() for r in args.exclude_roles.split(",")) if args.exclude_roles else frozenset()
    _skip_roles = _BASE_SKIP | _exclude
    if args.role:
        include_roles = frozenset({args.role})
        logger.info("Single-role mode: train/val filtered to role '%s'", args.role)
    elif args.include_roles:
        include_roles = frozenset(r.strip() for r in args.include_roles.split(",")) - _exclude
        logger.info("Custom role set (%d): %s", len(include_roles), sorted(include_roles))
    else:
        include_roles = None
        if _exclude:
            logger.info("All roles except %s", sorted(_exclude))

    # Learned noun rewrites (curator's enforceable delivery channel) — applied to
    # hints at load time. Loaded once at startup; rewrites mined this run persist
    # to disk and take effect on the next run.
    from vegas_skill_evolution.annotation_loader import _load_noun_rewrites
    if not cfg.get("skill", {}).get("path"):
        raise ValueError("Set skill.path in the config")
    _skill_path_cfg = Path(cfg["skill"]["path"])
    _rewrites = _load_noun_rewrites(_skill_path_cfg)
    if _rewrites:
        logger.info("Loaded %d learned noun rewrites", len(_rewrites))

    # Object-taxonomy bucket filter (recommended): keep episodes whose described
    # object classifies into one of the requested object types. Aligns training
    # with the retriever's object×cardinality organisation.
    _obj_types = (
        frozenset(t.strip() for t in args.include_object_types.split(",") if t.strip())
        if args.include_object_types else None
    )

    def _filter_object_types(eps: list) -> list:
        if not _obj_types:
            return eps
        from vegas_skill_evolution.object_taxonomy import classify_object_type
        return [e for e in eps if classify_object_type(e.noun or "") in _obj_types]

    # Train on grounding data split(s).
    _all_train: list = []
    # train_split may be comma-separated (e.g. "train,test")
    _train_splits = [s.strip() for s in train_split.split(",")]
    for sp in _train_splits:
        _all_train += load_episodes(
            annotation_path=jsons_dir / f"{sp}.json",
            images_dir=images_dir,
            mode=mode,
            include_roles=include_roles,
            skip_roles=_skip_roles,
            rewrites=_rewrites,
        )
    if _obj_types:
        _before = len(_all_train)
        _all_train = _filter_object_types(_all_train)
        logger.info("Object-type bucket %s: train %d → %d episodes",
                    sorted(_obj_types), _before, len(_all_train))
    if not _all_train:
        raise SystemExit(
            f"No training episodes loaded (role={args.role!r}, "
            f"object_types={sorted(_obj_types) if _obj_types else None}). "
            f"Check that the filters match the annotation data."
        )

    def _sample_train() -> list:
        """Sample the requested number of training episodes for this round."""
        if train_limit and train_limit < len(_all_train):
            return random.sample(_all_train, train_limit)
        return _all_train

    # When object-bucket filtering is on, load the full split first (no cap),
    # filter to the target object types, THEN deterministically subsample to
    # val_limit — otherwise the cap would bite before the object filter.
    _val_cap = None if _obj_types else args.val_limit
    val_episodes = load_episodes(
        annotation_path=jsons_dir / f"{val_split}.json",
        images_dir=images_dir,
        rewrites=_rewrites,
        mode=mode,
        include_roles=include_roles,
        skip_roles=_skip_roles,
        max_episodes=_val_cap,
    )
    if _obj_types:
        _before = len(val_episodes)
        val_episodes = _filter_object_types(val_episodes)
        if args.val_limit and args.val_limit < len(val_episodes):
            val_episodes = random.sample(val_episodes, args.val_limit)
        logger.info("Object-type bucket %s: val %d → %d episodes",
                    sorted(_obj_types), _before, len(val_episodes))
    logger.info("Validation split %s: %d episodes", val_split, len(val_episodes))

    # ---------------------------------------------------------- Skill paths
    skill_path = Path(args.locked_override or cfg["skill"]["path"])
    stem = skill_path.stem  # e.g. "sam3_prompting_skill"
    candidate_path = skill_path.parent / f"{stem}.candidate.md"

    # ------------------------------------------------------------ Executor
    if args.mock_sam3:
        logger.info("Using MockSam3Executor")
        executor = MockSam3Executor()
    else:
        sam3_cfg = cfg["sam3"]
        logger.info("Using RealSam3Executor endpoint=%s threshold=%s",
                    sam3_cfg["endpoint"], sam3_cfg.get("threshold", 0.3))
        executor = RealSam3Executor(
            endpoint=sam3_cfg["endpoint"],
            timeout=sam3_cfg.get("timeout", 120.0),
            serialise_gpu=sam3_cfg.get("serialise_gpu", True),
            threshold=sam3_cfg.get("threshold", 0.3),
        )

    # -------------------------------------------------------------- MLLM
    if args.mock_mllm:
        logger.info("Using MockMLLMClient")
        mllm = MockMLLMClient()
    else:
        mllm_cfg = cfg["mllm"]
        if not mllm_cfg.get("model"):
            raise ValueError("Set mllm.model in the config or use --mock-mllm")
        api_key = mllm_cfg.get("api_key") or os.environ.get("OPENAI_API_KEY", "")
        logger.info("Using OpenAICompatibleClient model=%s", mllm_cfg["model"])
        mllm = OpenAICompatibleClient(
            model=mllm_cfg["model"],
            api_key=api_key,
            base_url=mllm_cfg.get("base_url") or os.environ.get("OPENAI_BASE_URL", ""),
            temperature=mllm_cfg.get("temperature", 0.2),
            max_tokens=mllm_cfg.get("max_tokens", 8192),
            timeout=mllm_cfg.get("timeout", 180.0),
            image_format=mllm_cfg.get("image_format", "data_url"),
            thinking=mllm_cfg.get("thinking"),
        )

    # --------------------------------------------------------- Main runner
    store = SkillStore(skill_path)
    store.load()
    logger.info("Loaded skill: %s (%d sections)", skill_path.name, len(store.all_skills()))

    # ── TRAINING runner setup ────────────────────────────────────────────
    # TASK: train a target-conditioned SAM3 *expression* skill (not target
    # discovery). The training SCAN runner sees the oracle red box ONLY to know
    # which target to describe; SAM3 receives the text prompt alone.
    #
    # Scan always uses target-conditioned fixed-budget expression. --oracle only
    # enables trial mining of the failures this
    # scan produces (PromptTrialSearch, multi-round IoU-feedback, in the trial
    # block below). Promotion is always the TargetConditionedExpressionGate.
    from vegas_skill_evolution.target_conditioned_runner import (
        TargetConditionedExpressionRunner,
    )
    runner = TargetConditionedExpressionRunner(
        mllm=mllm,
        executor=executor,
        retriever=SkillRetriever(store),
        iou_threshold=iou_threshold,
        image_dir=images_dir,
        k=max(1, int(args.train_k_prompts)),
        mode=mode,
        score_mode=args.score_mode,
    )
    logger.info(
        "TRAINING scan runner: target-conditioned expression is "
        "fixed-budget, red box visible to LLM only; SAM3 sees text prompt only) | "
        "train_k_prompts=%d | score_mode=%s",
        args.train_k_prompts, args.score_mode,
    )
    if args.score_mode == "instance":
        logger.info(
            "NOTE: --score-mode instance only affects PromptTrialSearch trial mining; "
            "the TC train scan and TC promotion gate score set/best-IoU one-shot."
        )

    reflector = Reflector(
        top_k_failures=cfg.get("reflector", {}).get("top_k_failures", 10),
        failure_iou_threshold=cfg.get("reflector", {}).get("failure_iou_threshold", 0.3),
    )
    curator = SkillCurator(
        mllm=mllm,
        locked_path=skill_path,
        candidate_path=candidate_path,
    )
    # Proven hand-built SAM3-usage rules, injected into every curator call as
    # a trusted prior so evolution BUILDS ON existing experience rather than
    # rediscovering it. Loaded once; '' / 'none' disables.
    # ── VALIDATION gate ──────────────────────────────────────────────────
    # Promotion is decided by the TargetConditionedExpressionGate: ONE-SHOT /
    # fixed-budget target→SAM3-expression on the held-out val split (no IoU
    # feedback, no retry). This is NOT a blind discovery gate and NOT the oracle
    # multi-round search. It measures the skill's intrinsic expression ability.
    from vegas_skill_evolution.validation_gate import TargetConditionedExpressionGate
    gate = TargetConditionedExpressionGate(
        locked_path=skill_path,
        candidate_path=candidate_path,
        mllm=mllm,
        executor=executor,
        iou_threshold=iou_threshold,
        image_dir=images_dir,
        k=args.k_prompts,
        mode=mode,
        score_mode=args.score_mode,
    )

    # ---------------------------------------------------- Evolution loop
    evolution_log_path = out_dir / "evolution_log.jsonl"
    logger.info("Output: %s", out_dir.resolve())

    # Warm up locked baseline once (val is fixed, so this is valid for the
    # whole run; re-evaluated automatically after any promotion).
    # Regen mode skips warm-up entirely (no gate is run).
    if args.llm_curator and not args.regen_episode:
        gate.warm_up(val_episodes)

    # Determine starting episode for resume
    start_ep = 1
    if args.regen_episode:
        start_ep = args.regen_episode  # run ONLY this episode
    elif args.resume and evolution_log_path.exists():
        completed = sum(1 for _ in evolution_log_path.read_text(encoding="utf-8").splitlines() if _.strip())
        if completed >= max_episodes:
            logger.info("All %d episodes already completed. Nothing to do.", max_episodes)
            return
        start_ep = completed + 1
        logger.info("Resuming from episode %d / %d (skipping %d completed)", start_ep, max_episodes, completed)

    # Accumulated diff post-mortems from rejected candidates. Fed to the curator
    # each episode so it calibrates rule generality and stops repeating mistakes.
    rejected_lessons: list[str] = []

    for ep in range(start_ep, max_episodes + 1):
        logger.info("=== Episode %d / %d ===", ep, max_episodes)

        # 1. Scan the current locked skill with fixed-budget TC expression.
        train_episodes = _sample_train()
        logger.info("Train sample: %d episodes", len(train_episodes))
        logs, stats = runner.run_all(train_episodes)
        n_err = stats.n_error
        agg = aggregate_results([EvalResult(**log.eval_result) for log in logs])
        logger.info(
            "Train  hit_rate=%.4f  mean_iou=%.4f  n=%d  errors=%d",
            agg.get("hit_rate", 0.0), agg.get("mean_iou", 0.0),
            agg.get("n_episodes", 0), n_err,
        )

        # 2. Reflect on failures — pass full logs so Reflector sees actual prompts + bboxes
        summary = reflector.reflect(logs, agg)
        logger.info("Reflection:\n%s", summary.raw_text)

        # Mining instrumentation (filled in the trial block below).
        n_failures = len(summary.failure_cases)
        n_trialed = n_solved = n_useful_outcomes = 0
        mean_attempts_to_hit = None

        # 2b. Mine failed cases only when explicitly requested.
        trial_on = args.oracle
        if trial_on and summary.failure_cases:
            candidates = [c for c in summary.failure_cases
                          if c.iou <= args.trial_iou_ceiling][: args.trial_cases]
            logger.info(
                "Oracle mining: retrying %d failures (IoU<=%.2f)",
                len(candidates), args.trial_iou_ceiling,
            )

            searcher = build_mining_searcher(
                mllm, executor,
                iou_threshold=iou_threshold,
                trial_rounds=args.trial_rounds,
                image_dir=images_dir,
                score_mode=args.score_mode,
            )
            outcomes = []
            trialed_cases = []
            for case in candidates:
                outcome = searcher.search(case)
                if outcome is None:
                    continue
                outcomes.append(outcome)
                trialed_cases.append(case)
                logger.info(
                    "Trial %s: '%s'(IoU=%.2f) -> '%s'(IoU=%.2f) solved=%s",
                    case.episode_id, outcome.failed_prompt, outcome.failed_iou,
                    outcome.best_prompt, outcome.best_iou, outcome.solved,
                )
            summary.trial_outcomes = outcomes
            n_trialed = len(outcomes)
            n_solved = sum(1 for o in outcomes if o.solved)
            # "useful" = trial improved on the failed prompt (best > failed IoU).
            n_useful_outcomes = sum(
                1 for o in outcomes if getattr(o, "best_iou", 0) > getattr(o, "failed_iou", 0)
            )
            # mean_attempts_to_hit: among SOLVED cases, the round at which the first
            # hit occurred (lower = the skill expresses the target faster).
            _hit_rounds = []
            for o in outcomes:
                if not o.solved:
                    continue
                first_hit = next((a.round for a in o.attempts if a.hit), None)
                if first_hit is not None:
                    _hit_rounds.append(first_hit)
            mean_attempts_to_hit = (
                round(sum(_hit_rounds) / len(_hit_rounds), 3) if _hit_rounds else None
            )
            logger.info(
                "Trial mining: trialed=%d solved=%d useful=%d mean_attempts_to_hit=%s",
                n_trialed, n_solved, n_useful_outcomes, mean_attempts_to_hit,
            )
            # Opt-in: persist clean noun->surface rewrites when --learn-rewrites is enabled.
            if args.learn_rewrites:
                from vegas_skill_evolution.skill_curator import update_noun_rewrites
                update_noun_rewrites(outcomes, skill_path)

        # Mining solved rate = fraction of TRIALED failures for which PromptTrialSearch
        # found a working prompt. This is the MINING signal — distinct from the train
        # SCAN hit rate (agg.hit_rate) is the target-conditioned fixed-budget
        # one-shot hit rate.
        oracle_trial_solved_rate = (
            round(n_solved / n_trialed, 4) if (trial_on and n_trialed) else None
        )
        tc_train_one_shot_hit_rate = round(agg.get("hit_rate", 0.0), 4)

        if args.llm_curator:
            # 3. Curate: MLLM proposes updated skill, informed by lessons from
            #    previously rejected candidates (generality calibration).
            _lessons = "\n\n".join(rejected_lessons[-3:])  # last 3 to bound prompt size
            curator.propose(summary, image_dir=images_dir, prior_lessons=_lessons,
                            )
            logger.info("Candidate skill written to %s", candidate_path)
            dstats = curator.last_diff_stats or {}
            # 4. Validate: target-conditioned gate decides promotion. Regen mode
            #    skips the gate (we only want the candidate .md for manual review).
            if args.regen_episode:
                verdict = GateVerdict(
                    promoted=False, tc_locked_one_shot_hit_rate=0.0,
                    tc_candidate_one_shot_hit_rate=0.0, tc_one_shot_delta=0.0,
                    reason="regen mode — gate skipped",
                )
            else:
                verdict = gate.evaluate(val_episodes)
            logger.info("Gate: %s", verdict.reason)
            # Archive EVERY candidate (promoted OR rejected) so best-of-k-rising-but-
            # rejected edits stay reviewable for manual adoption. The gate itself only
            # snapshots PROMOTED candidates; rejected ones were previously overwritten.
            try:
                _cand_dir = out_dir / "candidates"
                _cand_dir.mkdir(parents=True, exist_ok=True)
                _tag = "promoted" if verdict.promoted else "rejected"
                (_cand_dir / f"ep{ep:03d}_{_tag}.md").write_text(
                    candidate_path.read_text(encoding="utf-8"), encoding="utf-8")
                _cj = candidate_path.with_suffix(".json")
                if _cj.exists():
                    (_cand_dir / f"ep{ep:03d}_{_tag}.json").write_text(
                        _cj.read_text(encoding="utf-8"), encoding="utf-8")
                logger.info("[ARCHIVE] candidate -> %s (best-of-k Recall Δ=%+.4f, best-of-k F1 Δ=%+.4f)",
                            _cand_dir / f"ep{ep:03d}_{_tag}.md",
                            verdict.tc_candidate_one_shot_f1 - verdict.tc_locked_one_shot_f1,
                            verdict.tc_candidate_best_of_k_f1 - verdict.tc_locked_best_of_k_f1)
            except Exception as _e:  # noqa: BLE001
                logger.warning("candidate archive failed: %s", _e)
            if verdict.promoted:
                store.reload()
                logger.info(
                    "Skill promoted! tc_candidate_recall=%.4f > tc_locked_recall=%.4f",
                    verdict.tc_candidate_one_shot_recall,
                    verdict.tc_locked_one_shot_recall,
                )
            else:
                if verdict.diff_diagnosis:
                    # Rejected: feed the post-mortem to the next curator call.
                    rejected_lessons.append(f"[episode {ep}] {verdict.diff_diagnosis}")
                # Sink useful-but-unpromoted rules for human review (skill discovery
                # is not pure auto-RL — a rule may help without moving val hit rate).
                if dstats.get("n_applied_changes", 0) > 0:
                    _append_proposed_rules(
                        skill_path.parent / "proposed_rules.md",
                        ep, verdict, curator.last_diff, dstats,
                    )

            # Per-episode instrumentation: "why did (n't) anything change?"
            # oracle_* = training trial signal; tc_* = target-conditioned gate.
            logger.info(
                "INSTR ep%d | failures=%d trialed=%d solved=%d useful=%d "
                "mean_attempts_to_hit=%s | diff: proposed=%d applied=%d dropped=%d "
                "sections=%s | gate_delta=%+.4f promoted=%s",
                ep, n_failures, n_trialed, n_solved, n_useful_outcomes,
                mean_attempts_to_hit,
                dstats.get("n_diff_changes", 0), dstats.get("n_applied_changes", 0),
                dstats.get("n_dropped_changes", 0), dstats.get("applied_sections", []),
                verdict.tc_one_shot_delta, verdict.promoted,
            )
            record: dict = {
                "episode": ep,
                # --- training scan configuration ---
                "train_k_prompts": args.train_k_prompts,
                "trial_mining_enabled": bool(trial_on),
                "trial_score_mode": args.score_mode,
                # --- training scan + mining signal (kept distinct) ---
                # tc_train_one_shot_hit_rate = the TC fixed-budget scan hit rate;
                # oracle_trial_solved_rate  = PromptTrialSearch mining solved rate.
                "tc_train_one_shot_hit_rate": tc_train_one_shot_hit_rate,
                "oracle_trial_solved_rate": oracle_trial_solved_rate,
                "train_mean_iou": round(agg.get("mean_iou", 0.0), 4),
                "n_failures": n_failures,
                "n_trialed": n_trialed,
                "n_solved": n_solved,
                "n_useful_outcomes": n_useful_outcomes,
                "mean_attempts_to_hit": mean_attempts_to_hit,
                # --- curator diff accounting (why nothing changed) ---
                "n_diff_changes": dstats.get("n_diff_changes", 0),
                "n_applied_changes": dstats.get("n_applied_changes", 0),
                "n_dropped_changes": dstats.get("n_dropped_changes", 0),
                "dropped_changes": dstats.get("dropped_changes", []),
                "candidate_changed_sections": dstats.get("applied_sections", []),
                # --- target-conditioned validation gate ---
                # Promotion compares best-of-k Recall first, then best-of-k F1.
                "tc_locked_one_shot_f1": verdict.tc_locked_one_shot_f1,
                "tc_candidate_one_shot_f1": verdict.tc_candidate_one_shot_f1,
                "tc_locked_one_shot_recall": verdict.tc_locked_one_shot_recall,
                "tc_candidate_one_shot_recall": verdict.tc_candidate_one_shot_recall,
                "tc_locked_one_shot_hit_rate": verdict.tc_locked_one_shot_hit_rate,
                "tc_candidate_one_shot_hit_rate": verdict.tc_candidate_one_shot_hit_rate,
                "tc_one_shot_delta": verdict.tc_one_shot_delta,
                "tc_locked_best_of_k": verdict.tc_locked_best_of_k,
                "tc_candidate_best_of_k": verdict.tc_candidate_best_of_k,
                "tc_locked_best_of_k_f1": verdict.tc_locked_best_of_k_f1,
                "tc_candidate_best_of_k_f1": verdict.tc_candidate_best_of_k_f1,
                "tc_candidate_mean_iou": verdict.tc_candidate_mean_iou,
                "tc_candidate_mean_prompt_len": verdict.tc_candidate_mean_prompt_len,
                "tc_candidate_mean_detections": verdict.tc_candidate_mean_detections,
                "gate_delta": verdict.tc_one_shot_delta,
                "promoted": verdict.promoted,
                "reason": verdict.reason,
                "diff_diagnosis": verdict.diff_diagnosis,
            }
        else:
            # 3'. No LLM curator: write failure-analysis dump for manual review.
            n_solved = sum(1 for o in getattr(summary, "trial_outcomes", []) if o.solved)
            dump_path = out_dir / f"analysis_ep{ep:03d}.md"
            _write_analysis_dump(dump_path, ep, agg, summary)
            logger.info("Analysis dump written to %s (review + edit skill by hand)", dump_path)
            record = {
                "episode": ep,
                "train_hit_rate": agg.get("hit_rate", 0.0),
                "train_mean_iou": agg.get("mean_iou", 0.0),
                "n_failures": len(getattr(summary, "failure_cases", [])),
                "n_trial_solved": n_solved,
                "analysis_dump": dump_path.name,
            }

        with open(evolution_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info("Done. Evolution log: %s", evolution_log_path)


if __name__ == "__main__":
    main()
