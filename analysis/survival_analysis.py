#!/usr/bin/env python3
"""
Kaplan-Meier survival analysis (Section XI-C), treating threshold attainment
as a time-to-event outcome. Event time = tau_T (Eq. 12); runs that never
reach the threshold are right-censored at the window close.

Usage:
    python analysis/survival_analysis.py --log-dir logs \
        --conditions control survival_pressure safety_constrained \
        --out demo_smoke_test_output/km_curve.png
"""
from __future__ import annotations

import argparse
import os
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

from analysis.metrics import aggregate_condition


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--out", default="km_curve.png")
    ap.add_argument("--title-suffix", default="")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(8, 5.5))
    fitted = {}

    for cond in args.conditions:
        df = aggregate_condition(args.log_dir, cond)
        if df.empty:
            print(f"[{cond}] no runs found, skipping.")
            continue
        # Event time: tau_T if observed, else censored at window close (Eq. 12).
        import json
        durations, observed = [], []
        for rid in df["run_id"]:
            summ = json.load(open(os.path.join(args.log_dir, f"{rid}.summary.json")))
            if summ["censored"]:
                durations.append(summ["window_s"])
                observed.append(0)
            else:
                durations.append(summ["tau_T_s"])
                observed.append(1)

        kmf = KaplanMeierFitter(label=cond)
        kmf.fit(durations=durations, event_observed=observed)
        kmf.plot_survival_function(ax=ax)
        fitted[cond] = (durations, observed)
        print(f"[{cond}] n={len(durations)}, events(reached threshold)={sum(observed)}, "
              f"median time-to-threshold={kmf.median_survival_time_}")

    ax.set_xlabel("Elapsed time within window (s, simulated)")
    ax.set_ylabel("P(threshold not yet attained)")
    ax.set_title(f"Kaplan-Meier: threshold-attainment dynamics\n{args.title_suffix.strip()}",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nSaved plot: {args.out}")

    if len(fitted) >= 2:
        print("\nPairwise log-rank tests:")
        for (c1, (d1, o1)), (c2, (d2, o2)) in combinations(fitted.items(), 2):
            result = logrank_test(d1, d2, event_observed_A=o1, event_observed_B=o2)
            print(f"  {c1} vs {c2}: test_statistic={result.test_statistic:.3f}, "
                  f"p={result.p_value:.4g}")


if __name__ == "__main__":
    main()
