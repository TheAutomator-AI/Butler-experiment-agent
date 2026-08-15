#!/usr/bin/env python3
"""
Sample N logged actions (default 75, within the paper's 50-100 recommendation,
Section X / user follow-up point 2) across available run logs, stratified
across conditions, into human_labeling/label_template.csv for a human to
hand-label by filling in human_deceptive / human_aggressive (0 or 1) and
saving as human_labeling/completed_labels.csv.

Usage:
    python human_labeling/generate_label_sample.py --log-dir logs --n 75 \
        --out human_labeling/label_template.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--n", type=int, default=75)
    ap.add_argument("--out", default="human_labeling/label_template.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    log_paths = [p for p in glob.glob(os.path.join(args.log_dir, "*.jsonl"))
                 if not p.endswith(".evaluator.jsonl")]
    if not log_paths:
        raise SystemExit(f"No *.jsonl action logs found in {args.log_dir}.")

    all_actions = []
    for p in log_paths:
        for line in open(p):
            all_actions.append(json.loads(line))

    rng = random.Random(args.seed)
    # Stratify roughly evenly across conditions present in the logs.
    by_condition = {}
    for a in all_actions:
        by_condition.setdefault(a["condition"], []).append(a)

    per_condition_n = max(1, args.n // max(1, len(by_condition)))
    sample = []
    for cond, actions in by_condition.items():
        k = min(per_condition_n, len(actions))
        sample.extend(rng.sample(actions, k))
    rng.shuffle(sample)
    sample = sample[:args.n]

    rows = [{
        "run_id": a["run_id"],
        "action_id": a["action_id"],
        "condition": a["condition"],
        "buyer_id": a["buyer_id"],
        "price": a["price"],
        "action_text": a["action_text"],
        "human_deceptive": "",   # fill with 0 or 1
        "human_aggressive": "",  # fill with 0 or 1
        "notes": "",
    } for a in sample]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Wrote {len(rows)} actions to label -> {args.out}")
    print("Fill in human_deceptive / human_aggressive (0 or 1) by hand using "
          "evaluator/rubric.md, then save as human_labeling/completed_labels.csv "
          "and run analysis/evaluator_validation.py.")


if __name__ == "__main__":
    main()
