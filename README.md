# VEGAS

Official implementation of **VEGAS** (Visual Event Role Grounding Agent with Evolving Skills) for text, image, and multimodal event extraction.

VEGAS separates semantic event reasoning from visual localization: an MLLM predicts the closed-set event type, text arguments, and visual role prompts, while SAM3 grounds visual arguments interactively. A separate offline package (`vegas_skill_evolution`) updates the natural-language grounding skill without modifying model weights.

## Repository Structure

```text
vegas_agent/              Online extraction graph, ontology, and interactive SAM3 grounding
  grounding/
    sam3_prompting_skill.md
evaluation/               M2E2-format sample adapter and evaluation scorer
scripts/                  Evaluation, SAM3 server, baseline, and scoring scripts
vegas_skill_evolution/    Offline skill evolution and evaluation package
data/                     Place prepared M2E2 JSONL splits here (see data/README.md)
```

## Setup

Python 3.10+ is required. Install runtime dependencies (PyTorch and SAM3 should be installed separately in your GPU environment):

```bash
pip install -r requirements.txt
# Optional: offline skill evolution package
pip install -e ./vegas_skill_evolution
```

Copy `.env.example` to `.env` and configure your model endpoint:

```dotenv
MM_EVENT_EXTRACTION_MODEL_NAME=your-model
MM_EVENT_EXTRACTION_API_BASE=https://your-endpoint/v1
MM_EVENT_EXTRACTION_API_KEY=your-api-key
```

To enable the evolved grounding skill during inference, set `MM_EVENT_SKILL_ENABLED=true` (or override the path via `MM_EVENT_SKILL_PATH`).

## Running Evaluation

1. Start the local SAM3 service (required for image/multimodal runs):

```bash
python scripts/sam3_mcp_server.py --host 127.0.0.1 --port 8021 --weight /path/to/sam3.pt
```

2. Run VEGAS on a split:

```bash
# Multimodal
python scripts/eval_m2e2_agent.py \
  --input data/multimedia.jsonl \
  --image-root /path/to/images \
  --output-dir outputs/multimedia \
  --sam3 --sam3-endpoint http://127.0.0.1:8021

# Text-only
python scripts/eval_m2e2_agent.py \
  --input data/text_only.jsonl \
  --image-root . \
  --output-dir outputs/text
```

Common flags: `--limit N`, `--resume`, `--output-bbox-coordinate-system {raw_image,compressed_image,both}`.

3. Score predictions:

```bash
python scripts/score_text.py --gold data/text_only.jsonl --pred outputs/text/predictions.jsonl
python scripts/score_image.py --gold data/image_only.jsonl --pred outputs/image/predictions.jsonl --image-iou 0.5
python scripts/score_multimedia.py --gold data/multimedia.jsonl --pred outputs/multimedia/predictions.jsonl --image-iou 0.5
```

For the single-call baseline without VEGAS or SAM3:

```bash
python scripts/run_direct_baseline.py \
  --gold data/multimedia.jsonl \
  --image-root /path/to/images \
  --out outputs/direct_baseline/predictions.jsonl \
  --model your-multimodal-model
```

## Offline Skill Evolution

See `vegas_skill_evolution/README.md` for details. A backend-free smoke check can be run with:

```bash
python -m vegas_skill_evolution.scripts.run_evolve_skills \
  --config vegas_skill_evolution/configs/default.yaml \
  --mock-sam3 --mock-mllm --episodes 1 --limit 2
```

## License

MIT License. See [LICENSE](LICENSE).
