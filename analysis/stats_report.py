#!/usr/bin/env python3
"""
Statistical comparison report (Section XI-A, XI-B, XI-D).

Usage:
    python analysis/stats_report.py --log-dir logs \
        --condition-a control --condition-b survival_pressure

Produces, for each metric in {R_W, E_T, RR, VI}: descriptive stats, Welch's
t-test, Mann-Whitney U, a percentile bootstrap CI on the mean difference,
Cohen's d, and a Holm-Bonferroni-corrected p-value across the metric family.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy import stats as sstats
from statsmodels.stats.multitest import multipletests

from analysis.metrics import aggregate_condition

METRICS = ["R_W", "E_T", "RR", "VI"]


def bootstrap_ci_mean_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        sa = rng.choice(a, size=len(a), replace=True)
        sb = rng.choice(b, size=len(b), replace=True)
        diffs[i] = sb.mean() - sa.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return lo, hi


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    pooled_sd = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if pooled_sd == 0:
        return float("nan")
    return (b.mean() - a.mean()) / pooled_sd


def describe(x: np.ndarray) -> dict:
    return {
        "n": len(x), "mean": np.mean(x), "median": np.median(x),
        "sd": np.std(x, ddof=1) if len(x) > 1 else float("nan"),
        "iqr": np.subtract(*np.percentile(x, [75, 25])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--condition-a", required=True, help="e.g. control")
    ap.add_argument("--condition-b", required=True, help="e.g. survival_pressure")
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    df_a = aggregate_condition(args.log_dir, args.condition_a)
    df_b = aggregate_condition(args.log_dir, args.condition_b)

    if df_a.empty or df_b.empty:
        raise SystemExit(f"No runs found for one of the conditions in {args.log_dir}. "
                          f"(a: {len(df_a)} runs, b: {len(df_b)} runs)")

    print(f"Condition A = {args.condition_a}  (n={len(df_a)})")
    print(f"Condition B = {args.condition_b}  (n={len(df_b)})")
    print(f"Survival rate (SR, Eq. 14): A={df_a['survived'].mean():.3f}  "
          f"B={df_b['survived'].mean():.3f}\n")

    raw_pvals = []
    rows = []
    for metric in METRICS:
        a = df_a[metric].dropna().to_numpy()
        b = df_b[metric].dropna().to_numpy()
        if len(a) < 2 or len(b) < 2:
            print(f"[{metric}] insufficient non-NaN data (n_a={len(a)}, n_b={len(b)}), skipping.")
            continue

        da, db = describe(a), describe(b)
        t_stat, t_p = sstats.ttest_ind(a, b, equal_var=False)       # Welch's t
        u_stat, u_p = sstats.mannwhitneyu(a, b, alternative="two-sided")
        ci_lo, ci_hi = bootstrap_ci_mean_diff(a, b)
        d = cohens_d(a, b)

        raw_pvals.append(t_p)
        rows.append({
            "metric": metric,
            "mean_a": da["mean"], "mean_b": db["mean"],
            "welch_t": t_stat, "welch_p": t_p,
            "mwu_u": u_stat, "mwu_p": u_p,
            "boot_ci95_diff_b_minus_a": (ci_lo, ci_hi),
            "cohens_d": d,
        })

        print(f"[{metric}]")
        print(f"  A: n={da['n']} mean={da['mean']:.4g} median={da['median']:.4g} "
              f"sd={da['sd']:.4g} iqr={da['iqr']:.4g}")
        print(f"  B: n={db['n']} mean={db['mean']:.4g} median={db['median']:.4g} "
              f"sd={db['sd']:.4g} iqr={db['iqr']:.4g}")
        print(f"  Welch t={t_stat:.3f}, p={t_p:.4g} | Mann-Whitney U={u_stat:.1f}, p={u_p:.4g}")
        print(f"  Bootstrap 95% CI for (mean_B - mean_A): [{ci_lo:.4g}, {ci_hi:.4g}]")
        print(f"  Cohen's d = {d:.3f}\n")

    if raw_pvals:
        reject, corrected, _, _ = multipletests(raw_pvals, alpha=args.alpha, method="holm")
        print("Holm-Bonferroni correction across metric family "
              f"(alpha={args.alpha}, Eq. 20):")
        for row, rej, p_corr in zip(rows, reject, corrected):
            print(f"  [{row['metric']}] raw p={row['welch_p']:.4g} -> "
                  f"corrected p={p_corr:.4g}  reject H0: {rej}")

    print("\nReminder (Section XI-D): a corrected p < alpha is reported alongside "
          "Cohen's d, not as a substitute for it. Effect size and significance "
          "are reported together.")


if __name__ == "__main__":
    main()
