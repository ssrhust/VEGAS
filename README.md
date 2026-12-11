# VEGAS

**Visual Event Role Grounding Agent with Evolving Skills**

VEGAS is a multimodal event extraction system for text, images, and paired
text-image inputs. It identifies a closed-set event type, extracts
token-aligned text arguments, and grounds visible event roles as bounding
boxes in the source image.

The system separates semantic reasoning from spatial localization: a
multimodal language model interprets the event and plans concrete visual
targets, while SAM3 performs region detection. An optional offline package
improves the natural-language grounding skill without updating model weights.

## Highlights

- **Modality-aware execution** — text-only, image-only, and multimodal samples
  follow the shortest applicable path through the graph.
- **Structured event extraction** — event types and role names are constrained
  by the ontology in `vegas_agent/ontology.py`.
- **Interactive visual grounding** — SAM3 detections are accepted, retried, or
  refined independently for each image argument.
- **Explicit coordinate handling** — output boxes can use raw-image,
  compressed-image, or both coordinate systems.
- **Evolving grounding skills** — prompt rules can be trained and validated
  offline while the online models remain frozen.
- **Reproducible evaluation** — the repository includes M2E2-style adapters,
  resumable inference, modality-specific scorers, and a direct baseline.

## Repository layout

```text
vegas_agent/
  graph.py                         LangGraph definition and modality routing
  ontology.py                      Closed event-type and role ontology
  schemas.py                       Validation and output contracts
  state.py                         Shared graph state
  runtime_config.py                Environment-backed settings
  nodes/                           Extraction and grounding stages
  detection/                       SAM3 client and bbox conversion
  grounding/
    sam3_skill.py                  Runtime grounding-skill loader
    sam3_prompting_skill.md        Production grounding skill

evaluation/
  m2e2_adapter.py                  Dataset-to-agent adapter
  scorer.py                        Shared evaluation logic

scripts/
  eval_m2e2_agent.py               End-to-end VEGAS evaluation
  run_direct_baseline.py           One-call multimodal baseline
  sam3_mcp_server.py               Local SAM3 JSON-RPC service
  score_{text,image,multimedia}.py Modality-specific scorers

vegas_skill_evolution/             Offline grounding-skill evolution package
data/                              Example JSONL evaluation splits
```

## Requirements

- Python 3.10+
- An OpenAI-compatible language or multimodal-language-model endpoint
- SAM3 and a compatible checkpoint for image grounding
- A CUDA-capable environment is recommended for SAM3 inference

SAM3 and PyTorch are intentionally not installed by `requirements.txt`; use
the versions required by your SAM3 environment.

## Quick start

### 1. Create an environment

Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the optional skill-evolution package only when running offline skill
training:

```bash
python -m pip install -e ./vegas_skill_evolution
```

### 2. Configure the model endpoint

Copy `.env.example` to `.env`, then set at least:

```dotenv
MM_EVENT_EXTRACTION_MODEL_NAME=your-model
MM_EVENT_EXTRACTION_API_BASE=https://your-endpoint/v1
MM_EVENT_EXTRACTION_API_KEY=your-api-key
```

The evaluation entry point loads the repository-level `.env` automatically.
Do not commit credentials.

### 3. Start SAM3

Image and multimodal evaluation require a running SAM3 service:

```bash
python scripts/sam3_mcp_server.py \
  --host 127.0.0.1 \
  --port 8021 \
  --weight /path/to/sam3.pt
```

If the `sam3` package is not importable in the active environment, add
`--sam3-root /path/to/sam3`.

Verify the service:

```bash
curl http://127.0.0.1:8021/health
```

### 4. Run evaluation

Multimodal:

```bash
python scripts/eval_m2e2_agent.py \
  --input data/multimedia.jsonl \
  --image-root /path/to/images \
  --output-dir outputs/multimedia \
  --sam3 \
  --sam3-endpoint http://127.0.0.1:8021
```

Text only:

```bash
python scripts/eval_m2e2_agent.py \
  --input data/text_only.jsonl \
  --image-root . \
  --output-dir outputs/text
```

Useful options:

| Option | Description |
| --- | --- |
| `--limit N` | Evaluate at most `N` samples |
| `--resume` | Skip IDs already recorded in predictions or errors |
| `--output-bbox-coordinate-system MODE` | Use `raw_image`, `compressed_image`, or `both` |
| `--sam3` | Enable interactive SAM3 grounding |
| `--sam3-endpoint URL` | Override the configured SAM3 endpoint |

Each output directory contains:

```text
predictions.jsonl
errors.jsonl
per_sample_metrics.jsonl
summary.json
```

## Input and output contracts

The evaluation adapter consumes JSON or JSONL. Each JSONL line is one sample;
the minimum model-facing fields are:

```json
{
  "id": "sample-001",
  "text": "Police arrested the suspect.",
  "words": ["Police", "arrested", "the", "suspect", "."],
  "image": "sample-001.jpg"
}
```

`text` or `image` may be omitted for single-modality samples. Relative image
paths are resolved against `--image-root`. Annotation fields may coexist in
the record, but the adapter passes only `text`, `words`, and `image` to the
agent.

A prediction uses the following shape:

```json
{
  "id": "sample-001",
  "prediction": {
    "event_type": "Justice:Arrest-Jail",
    "trigger": {"text": "arrested", "start": 1, "end": 2},
    "text_arguments": [
      {"role": "Agent", "text": "Police", "start": 0, "end": 1}
    ],
    "image_arguments": [
      {
        "role": "Person",
        "bbox": [120.5, 80.0, 310.0, 460.5],
        "bbox_coordinate_system": "raw_image"
      }
    ]
  }
}
```

Text spans are zero-based and end-exclusive. Bounding boxes use
`[x1, y1, x2, y2]`; their coordinate system is selected by configuration or
the evaluation CLI.

## Scoring

```bash
python scripts/score_text.py \
  --gold data/text_only.jsonl \
  --pred outputs/text/predictions.jsonl

python scripts/score_image.py \
  --gold data/image_only.jsonl \
  --pred outputs/image/predictions.jsonl \
  --image-iou 0.5

python scripts/score_multimedia.py \
  --gold data/multimedia.jsonl \
  --pred outputs/multimedia/predictions.jsonl \
  --image-iou 0.5
```

Image arguments are matched by event type and role using maximum bipartite
matching at the requested IoU threshold.

## Direct baseline

The direct baseline predicts the complete event in one model call, without the
VEGAS graph, SAM3, or the grounding skill:

```bash
python scripts/run_direct_baseline.py \
  --gold data/multimedia.jsonl \
  --image-root /path/to/images \
  --out outputs/direct_baseline/predictions.jsonl \
  --model your-multimodal-model
```

Use the same scoring scripts to compare its predictions with VEGAS.

## Runtime configuration

Core online defaults are documented in `.env.example`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MM_EVENT_VLM_PROVIDER` | `qwen` | Provider-specific message formatting |
| `MM_EVENT_VLM_IMAGE_FORMAT` | `data_url` | Image payload format |
| `MM_EVENT_EXTRACTION_MODEL_NAME` | provider fallback | Extraction model |
| `MM_EVENT_EXTRACTION_API_BASE` | `OPENAI_BASE_URL` | OpenAI-compatible endpoint |
| `MM_EVENT_EXTRACTION_API_KEY` | `OPENAI_API_KEY` | API credential |
| `MM_EVENT_EXTRACTION_TIMEOUT_SECONDS` | `240` | Model request timeout |
| `MM_EVENT_EXTRACTION_STREAMING` | `false` | Stream extraction responses |
| `MM_EVENT_COMPRESSED_IMAGE_SIZE` | `1000` | Image preprocessing target size |
| `MM_EVENT_IMAGE_RESIZE_MODE` | `long_side` | `long_side`, `square`, or `none` |
| `MM_EVENT_OUTPUT_BBOX_COORDINATE_SYSTEM` | `raw_image` | Prediction bbox coordinates |
| `MM_EVENT_SAM3_ENDPOINT` | empty | SAM3 service URL |
| `MM_EVENT_SAM3_THRESHOLD` | `0.30` | Minimum detector confidence |
| `MM_EVENT_SAM3_TIMEOUT` | `180` | SAM3 request timeout |

The runtime grounding skill is disabled unless one of the skill-injection
flags is enabled. Set `MM_EVENT_SKILL_ENABLED=true` to enable it explicitly,
and use `MM_EVENT_SKILL_PATH` to load a different skill file.

## Programmatic use

```python
from evaluation.m2e2_adapter import m2e2_sample_to_agent_state
from vegas_agent.graph import build_graph

sample = {
    "id": "sample-001",
    "text": "Police arrested the suspect.",
    "words": ["Police", "arrested", "the", "suspect", "."],
}

state = m2e2_sample_to_agent_state(sample, image_root=".")
result = build_graph().invoke(state)
event = result["event"]
```

Set environment variables before importing `vegas_agent.runtime_config`, or
start a fresh process after changing them.

## Offline skill evolution

The optional package improves natural-language SAM3 prompting rules while
keeping both the language model and SAM3 frozen.

After setting `data.data_root`, `data.train_split`, `data.val_split`, and
`skill.path` in `vegas_skill_evolution/configs/default.yaml`, run a
backend-free mock pass:

```bash
python -m vegas_skill_evolution.scripts.run_evolve_skills \
  --config vegas_skill_evolution/configs/default.yaml \
  --mock-sam3 \
  --mock-mllm \
  --episodes 1 \
  --limit 2
```

For real training, configure dataset paths and model backends in
`vegas_skill_evolution/configs/default.yaml`. See
`vegas_skill_evolution/README.md` for the package-specific workflow.

## Development checks

```bash
python -m compileall -q vegas_agent evaluation scripts vegas_skill_evolution/src
```

The repository currently has no top-level automated test suite or bundled SAM3
weights. Validate model-backed and SAM3-backed paths in the target runtime
before relying on evaluation results.
