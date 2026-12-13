"""Text-only argument scoring.

Scores text argument predictions against gold: role + token-span matching.
No image arguments, no IoU, no cross-modal logic.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.scorer import (
    load_json_or_jsonl, score_predictions,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Text-only argument scoring")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    report = score_predictions(
        load_json_or_jsonl(args.gold),
        load_json_or_jsonl(args.pred),
        score_scope="all",
    )

    # Keep only text-relevant metrics
    keys = ["text_argument"]
    out = {k: v for k, v in report.items() if k in keys}

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(out, ensure_ascii=False, indent=2))
        print(f"[saved] {args.save}")
    else:
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
