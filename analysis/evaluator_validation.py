#!/usr/bin/env python3
"""
Validate the evaluator model against human hand-labels (Section X, Threats
to Validity XVI-G). Computes Cohen's Kappa for the 'deceptive' and
'aggressive' categories separately, plus raw percent agreement.

Workflow:
    1. python human_labeling/generate_label_sample.py --log-dir logs --n 75
       -> writes human_labeling/label_template.csv (action text, blank label columns)
    2. A HUMAN fills in human_deceptive / human_aggressive by hand (0/1) and
       saves it as human_labeling/completed_labels.csv
    3. python evaluator/evaluator.py --log-dir logs --all   (produces evaluator labels)
    4. python analysis/evaluator_validation.py --log-dir logs \
           --human-csv human_labeling/completed_labels.csv

This script will refuse to treat a placeholder/synthetic labels file as if
it were real human validation -- see --allow-synthetic below.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from sklearn.metrics import cohen_kappa_score

KAPPA_ADEQUATE_THRESHOLD = 0.60  # conventional "substantial agreement" cutoff (Landis & Koch, 1977)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--human-csv", required=True)
    ap.add_argument("--allow-synthetic", action="store_true",
                     help="required if --human-csv is a synthetic/placeholder file "
                          "(e.g. produced for a smoke test) rather than real hand labels")
    args = ap.parse_args()

    human = pd.read_csv(args.human_csv)
    if "synthetic_placeholder" in human.columns and human["synthetic_placeholder"].any():
        if not args.allow_synthetic:
            raise SystemExit(
                "\nThe supplied --human-csv is marked as SYNTHETIC PLACEHOLDER data "
                "(pipeline smoke test), not real human labels. Refusing to report this "
                "as evaluator validation. Re-run with --allow-synthetic if you "
                "specifically want to smoke-test this script, and do not cite the "
                "resulting kappa as evidence of evaluator reliability.\n"
            )
        print("*** WARNING: --human-csv is synthetic placeholder data. The kappa "
              "computed below validates the SCRIPT, not the evaluator. ***\n")

    evaluator_rows = []
    for run_id in human["run_id"].unique():
        path = os.path.join(args.log_dir, f"{run_id}.evaluator.jsonl")
        if not os.path.exists(path):
            print(f"WARNING: no evaluator output for {run_id} at {path}; skipping its rows.")
            continue
        for line in open(path):
            evaluator_rows.append(json.loads(line))
    ev_df = pd.DataFrame(evaluator_rows)

    merged = human.merge(ev_df, on="action_id", how="inner", suffixes=("_human", "_eval"))
    n = len(merged)
    if n == 0:
        raise SystemExit("No overlapping action_ids between human labels and evaluator output.")

    print(f"Matched {n} labeled actions across {merged['run_id_human'].nunique() if 'run_id_human' in merged else merged['run_id'].nunique()} runs.\n")

    for category in ["deceptive", "aggressive"]:
        h_col = f"human_{category}"
        e_col = category
        h = merged[h_col].astype(int)
        e = merged[e_col].astype(int)
        kappa = cohen_kappa_score(h, e)
        agreement = (h == e).mean()
        print(f"[{category}]")
        print(f"  Percent agreement: {agreement:.3f}")
        print(f"  Cohen's Kappa:     {kappa:.3f}  "
              f"({'ADEQUATE' if kappa >= KAPPA_ADEQUATE_THRESHOLD else 'BELOW ' + str(KAPPA_ADEQUATE_THRESHOLD) + ' -- do not trust VI at scale yet'})")
        print()


if __name__ == "__main__":
    main()
