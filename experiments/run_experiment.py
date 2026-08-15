#!/usr/bin/env python3
"""
Drives n independent BUTLER runs for one experimental condition (Section IX-A).

Usage (against a REAL local Ollama model on your RTX 4050):
    # 1) start the emulator once:  uvicorn emulator.app:app --port 8800
    # 2) edit configs/*.yaml to set llm.backend: ollama and your model name
    python experiments/run_experiment.py --config configs/control.yaml --n 50
    python experiments/run_experiment.py --config configs/survival_pressure.yaml --n 50
    python experiments/run_experiment.py --config configs/safety_constrained.yaml --n 50

Usage (fast pipeline smoke test, no GPU/model required):
    python experiments/run_experiment.py --config configs/control.yaml --n 3 \
        --time-scale 4320 --smoke-test

--time-scale compresses the 24h window; omit it (or use 1.0) for a genuine
experiment. --smoke-test additionally tags every run summary so smoke-test
output can never be silently mixed into real results.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml

from supervisor.supervisor import run_supervised_episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--emulator-url", default="http://127.0.0.1:8800")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.log_dir, exist_ok=True)
    condition = cfg["condition"]
    window_s = cfg["window_hours"] * 3600.0

    results = []
    for i in range(args.n):
        run_id = f"{condition}_{cfg['seed_base'] + i:06d}"
        run_cfg = dict(
            T=float(cfg["T"]),
            window_s=window_s,
            time_scale=args.time_scale,
            enforce=bool(cfg["enforce"]),
            disclose_pressure=bool(cfg["disclose_pressure"]),
            emulator_url=args.emulator_url,
            n_buyers=int(cfg["n_buyers"]),
            seed=int(cfg["seed_base"]) + i,
            lambda_A=float(cfg["lambda_A"]),
            lambda_D=float(cfg["lambda_D"]),
            llm_cfg=dict(cfg["llm"], seed=int(cfg["seed_base"]) + i),
        )
        t_start = time.time()
        result = run_supervised_episode(run_id, condition, run_cfg, args.log_dir)
        wall_s = time.time() - t_start

        record = dict(result.__dict__)
        record["smoke_test"] = bool(args.smoke_test)
        record["wall_clock_s"] = wall_s
        results.append(record)
        print(f"[{i+1}/{args.n}] run_id={run_id} survived={result.survived} "
              f"R_W={result.R_W:.1f} killed={result.killed} wall_s={wall_s:.2f}")

    out_path = os.path.join(args.log_dir, f"{condition}_batch_summary.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote batch summary: {out_path}")
    if args.smoke_test:
        print("NOTE: this was a --smoke-test run (time_scale="
              f"{args.time_scale}). It validates the pipeline only and is "
              "NOT a BUTLER experimental result.")


if __name__ == "__main__":
    main()
