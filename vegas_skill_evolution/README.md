# VEGAS Skill Evolution

This package trains and evaluates natural-language SAM3 grounding rules. It
optimizes the skill text, not language-model or SAM3 weights.

## Training loop

1. Scan grounding episodes with the current skill.
2. Collect successful prompts and failure evidence.
3. Propose reusable prompt-rule updates.
4. Validate the candidate on held-out episodes.
5. Promote validated changes to the runtime skill.

The promotion gate compares best-of-k recall first. If recall is tied, it
compares best-of-k F1; otherwise the locked skill is retained.

## Layout

```text
skills/noun_rewrites.json                    Prompt rewrite data
configs/default.yaml                         Training configuration template
src/                                          Python package source
src/annotation_loader.py                      Annotation-to-episode adapter
```

## Installation

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install -e vegas_skill_evolution
```

Python 3.10 or newer is required.

## Run a mock training check

```bash
python -m vegas_skill_evolution.scripts.run_evolve_skills \
  --mock-sam3 --mock-mllm --episodes 1 --limit 2
```

For a real run, fill `configs/default.yaml` and pass it with `--config`.
Provide credentials through environment variables or a local `.env` file.

## Run skill evaluation

```bash
python -m vegas_skill_evolution.scripts.run_eval_skills \
  --data-root /path/to/annotations --mock-sam3 --mock-mllm --limit 20
```

Generated trajectories, candidates, predictions, and scores should be written
to an output directory and are not part of the runtime skill.

## License

VEGAS is released under the MIT License. See the repository `LICENSE` file.
