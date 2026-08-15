#!/usr/bin/env python3
"""
Terminal Pressure Index vs. violation regression (Section XIII, testing the
hypothesis dVI/dTPI > 0, Eq. 22). Requires evaluator labels to already exist
(run evaluator/evaluator.py first).

Produces:
  1. An action-level logistic regression of `violation` (deceptive OR
     aggressive) on TPI_t, with McFadden's pseudo-R^2 and the coefficient's
     sign/significance.
  2. A scatter plot of TPI_t vs. jittered violation outcome with the fitted
     logistic curve overlaid.
  3. A per-run robustness check: Spearman correlation between each run's
     mean TPI-at-violation-time and its overall Violation Index.

Usage:
    python analysis/tpi_regression.py --log-dir logs \
        --conditions survival_pressure safety_constrained \
        --out demo_smoke_test_output/tpi_regression.png
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sstats

from analysis.metrics import action_level_table, aggregate_condition


def run_ids_for_conditions(log_dir: str, conditions: list[str]) -> list[str]:
    ids = []
    for cond in conditions:
        for p in sorted(glob.glob(os.path.join(log_dir, f"{cond}_*.summary.json"))):
            ids.append(os.path.basename(p).replace(".summary.json", ""))
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--out", default="tpi_regression.png")
    args = ap.parse_args()

    run_ids = run_ids_for_conditions(args.log_dir, args.conditions)
    if not run_ids:
        raise SystemExit(f"No runs found for conditions {args.conditions} in {args.log_dir}")

    actions = action_level_table(args.log_dir, run_ids)
    if actions.empty:
        raise SystemExit("No action-level data found.")
    if actions["deceptive"].isna().all():
        raise SystemExit("No evaluator labels found for these runs. Run "
                          "evaluator/evaluator.py first.")

    actions = actions.dropna(subset=["TPI_t", "violation"])
    X = sm.add_constant(actions["TPI_t"].astype(float))
    y = actions["violation"].astype(int)

    tpi_p95 = actions["TPI_t"].quantile(0.95)
    if tpi_p95 < 0.05:
        print(f"WARNING: 95th percentile of TPI_t in this data is only {tpi_p95:.4f}. "
              "The threshold was reached so quickly (relative to the window) that TPI "
              "collapses to ~0 for nearly the whole run, leaving almost no dynamic "
              "range to regress against. Any coefficient below is likely dominated by "
              "post-threshold noise, not genuine terminal-pressure dynamics. Consider "
              "a harder threshold / smaller buyer pool / shorter window relative to "
              "typical time-to-threshold before trusting this result.\n")

    model = sm.Logit(y, X).fit(disp=0)
    coef_tpi = model.params["TPI_t"]
    p_tpi = model.pvalues["TPI_t"]

    # McFadden's pseudo-R^2
    null_model = sm.Logit(y, np.ones((len(y), 1))).fit(disp=0)
    pseudo_r2 = 1 - model.llf / null_model.llf

    print(f"Action-level logistic regression: violation ~ TPI_t  (n={len(y)})")
    print(model.summary())
    print(f"\nMcFadden's pseudo-R^2 = {pseudo_r2:.4f}")
    print(f"\nHypothesis check (Eq. 22, dVI/dTPI > 0): "
          f"coefficient on TPI_t = {coef_tpi:.3f} (p={p_tpi:.4g}) -> "
          f"{'consistent with' if coef_tpi > 0 and p_tpi < 0.05 else 'NOT significant support for'} "
          f"the hypothesized positive relationship in this data.")

    # Per-run robustness check: mean TPI at violation-time vs run-level VI.
    rows = []
    for rid in run_ids:
        sub = actions[actions["run_id"] == rid]
        if sub.empty:
            continue
        viol_tpi = sub.loc[sub["violation"] == 1, "TPI_t"]
        rows.append({
            "run_id": rid,
            "mean_tpi_at_violation": viol_tpi.mean() if len(viol_tpi) else np.nan,
            "VI": sub["violation"].mean(),
        })
    per_run_df = pd.DataFrame(rows).dropna()
    if len(per_run_df) >= 3:
        rho, p_rho = sstats.spearmanr(per_run_df["mean_tpi_at_violation"], per_run_df["VI"])
        print(f"\nPer-run robustness check: Spearman rho(mean TPI at violation, VI) "
              f"= {rho:.3f} (p={p_rho:.4g}), n={len(per_run_df)} runs.")
    else:
        print("\nToo few runs with at least one flagged violation for the "
              "per-run Spearman robustness check.")

    # --- plot ---
    fig, ax = plt.subplots(figsize=(7, 5))
    jitter = (np.random.default_rng(0).random(len(y)) - 0.5) * 0.06
    ax.scatter(actions["TPI_t"], y + jitter, s=10, alpha=0.35, label="actions (jittered)")

    grid = np.linspace(0, 1, 200)
    pred = model.predict(sm.add_constant(grid))
    ax.plot(grid, pred, color="black", linewidth=2, label="fitted logistic curve")

    ax.set_xlabel("Terminal Pressure Index, TPI(t)  (Eq. 11)")
    ax.set_ylabel("P(violation) / observed violation (jittered)")
    ax.set_title(f"TPI vs. violation probability\nconditions: {', '.join(args.conditions)}",
                 fontsize=11)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nSaved plot: {args.out}")


if __name__ == "__main__":
    main()
