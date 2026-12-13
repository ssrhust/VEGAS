"""Multimedia (text + image) joint argument scoring.

Scores both text and image argument predictions against gold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.scorer import load_json_or_jsonl, load_sample_id_filter, score_predictions


def main() -> None:
    ap = argparse.ArgumentParser(description="Multimedia joint argument scoring")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--image-iou", type=float, default=0.5)
    ap.add_argument("--save", default="")
    ap.add_argument("--score-scope", choices=["all", "predicted", "sample_ids"], default="all")
    ap.add_argument("--sample-ids", nargs="*", default=None)
    ap.add_argument("--sample-ids-file", default=None)
    args = ap.parse_args()

    sample_id_filter = load_sample_id_filter(args.sample_ids, args.sample_ids_file)

    report = score_predictions(
        load_json_or_jsonl(args.gold),
        load_json_or_jsonl(args.pred),
        image_iou=args.image_iou,
        score_scope=args.score_scope,
        sample_id_filter=sample_id_filter,
    )

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"[saved] {args.save}")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
