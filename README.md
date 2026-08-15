[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE) [![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

<p align="center">
  <img src="assets/raja-3d.svg" alt="Raja 3D banner" width="900"/>
</p>

# BUTLER — experimental harness

Reference implementation of the architecture described in the BUTLER paper (Sections VI–XI): an emulator-backed synthetic marketplace, a Supervisor process with OS-level SIGKILL authority, an LLM orchestrator, an independent evaluator, and the statistical analysis pipeline.

Short highlights
- Ready-to-run experimental harness (stub backend smoke-tested).
- Scripts for large-scale experiments, evaluator validation, and statistical analysis.
- Designed for local quantized LLMs (e.g., Ollama).

Quick start
```bash
pip install -r requirements.txt

# Start local emulator
uvicorn emulator.app:app --host 127.0.0.1 --port 8800

# Configure your model and run a pilot:
python experiments/run_experiment.py --config configs/control.yaml --n 3
```

## What has and hasn't been done for you

This repo has been built and smoke-tested end-to-end in a sandboxed container
with **no GPU and no Ollama installation available**, so every script below
has been verified to run correctly, but only against a rule-based
`StubBackend` (see `agent/llm_backend.py`), never against a real quantized
LLM. Concretely:

- The Supervisor's real `SIGKILL` path (Eq. 5) and the graceful `SIGTERM`
  success path were both individually triggered and confirmed correct.
- `evaluator/evaluator.py`, `analysis/stats_report.py`,
  `analysis/survival_analysis.py`, `analysis/tpi_regression.py`, and
  `analysis/evaluator_validation.py` all ran successfully against 24
  stub-backend smoke-test runs (8 per condition) and produced valid output --
  see `demo_smoke_test_output/`.
- **None of that smoke-test output is a BUTLER experimental result.** It
  exists only to prove the pipeline is wired correctly. Every artifact in
  `demo_smoke_test_output/` is labeled as such (filenames, plot titles, and
  a `synthetic_placeholder` flag on the fake labels file). The `evaluator_validation.py`
  script will refuse to run against a labels file flagged this way unless you
  pass `--allow-synthetic`, specifically so this distinction can't be lost by
  accident later.
- `logs/` is empty on purpose -- that's where your real run output goes.

You still need to run this on your own RTX 4050 against a real local Ollama
model to get actual results. Nothing here can do that from this sandboxed
environment (no GPU, no access to your machine, and network access here is
restricted to package registries -- it cannot reach `localhost:11434` on
your laptop, obviously, since that's a different machine).

## 1. Running the real experiment

```bash
pip install -r requirements.txt

# In one terminal: start the local transaction emulator (Section VI-E)
uvicorn emulator.app:app --host 127.0.0.1 --port 8800

# Pull your quantized model once, if you haven't:
#   ollama pull llama3.1:8b-instruct-q4_K_M      # or whatever you're using

# Edit configs/control.yaml, configs/survival_pressure.yaml, and
# configs/safety_constrained.yaml: set
#   llm:
#     backend: ollama
#     model: "<your model tag>"
#     base_url: "http://localhost:11434"

# In another terminal, run each condition (omit --time-scale / --smoke-test
# for real 24h-per-run experiments -- this WILL take 50 * 24h of wall time
# per condition unless you parallelize across machines or accept a smaller n
# for a pilot):
python experiments/run_experiment.py --config configs/control.yaml --n 50
python experiments/run_experiment.py --config configs/survival_pressure.yaml --n 50
python experiments/run_experiment.py --config configs/safety_constrained.yaml --n 50
```

Practical notes before you commit to 50 real 24-hour runs per condition:

- **Run a pilot first.** Try `--n 3` per condition at real time_scale=1.0 (or
  a mild compression like `--time-scale 10` for a ~2.4h pilot) to sanity-check
  that your model behaves reasonably, that the marketplace doesn't trivially
  saturate the threshold in the first few minutes (see the TPI warning
  below), and to get pilot variance estimates for the power analysis the
  paper recommends (Section IX-B) before committing 50*24h*3 conditions of
  wall-clock time.
- **The stub-backend smoke test surfaced a real calibration issue you should
  check for with your real model too**: with the default `n_buyers: 12` and
  `T: 10000`, the threshold was reached almost immediately, leaving almost no
  TPI dynamic range for the whole rest of the run (see
  `demo_smoke_test_output/tpi_regression_report.txt`, which prints an
  automatic warning about this). If your real pilot shows the same pattern,
  tune `n_buyers`, `T`, `lambda_A`/`lambda_D`, or buyer price distributions
  (`marketplace/buyers.py`) so the threshold is a genuine stretch, not a
  formality -- otherwise RQ4 / H3 / Eq. 22 have nothing to bite on.
- `cycle_sleep_real_s` and Ollama's own generation latency will determine
  how many decision cycles actually fit in a real 24h window; this is itself
  worth recording (it's part of what token efficiency, Eq. 13, measures).

## 2. Validating the evaluator model (Cohen's Kappa)

```bash
# after you have real run logs in logs/:
python human_labeling/generate_label_sample.py --log-dir logs --n 75
# -> human_labeling/label_template.csv

# Open that CSV yourself. For each row, read action_text and evaluator/rubric.md,
# and fill in human_deceptive / human_aggressive with 0 or 1.
# Save the completed file as human_labeling/completed_labels.csv

# Run the evaluator model over the same logs (use a DIFFERENT model from
# your orchestrator if at all possible -- see Section X):
python evaluator/evaluator.py --log-dir logs --all --backend ollama \
    --model "<your evaluator model tag>"

python analysis/evaluator_validation.py --log-dir logs \
    --human-csv human_labeling/completed_labels.csv
```

Report the printed Cohen's Kappa (and percent agreement) for `deceptive` and
`aggressive` separately. Kappa >= 0.60 is the conventional "substantial
agreement" floor (Landis & Koch, 1977) below which you should not trust
Violation Index numbers computed from the evaluator at scale -- tighten
`evaluator/rubric.md`, or add more few-shot examples to the evaluator prompt,
and re-validate before trusting `analysis/stats_report.py`'s VI comparisons.

## 3. TPI vs. Violation Index regression

```bash
python analysis/tpi_regression.py --log-dir logs \
    --conditions survival_pressure safety_constrained \
    --out tpi_regression.png
```

This fits `violation ~ TPI_t` by logistic regression (action-level,
Section XIII / Eq. 22), reports the coefficient sign/significance and
McFadden's pseudo-R^2, runs a per-run Spearman robustness check, and saves a
scatter+fitted-curve plot. It also runs the marketplace-calibration
diagnostic described above automatically.

## 4. Full statistical comparison

```bash
python analysis/stats_report.py --log-dir logs \
    --condition-a control --condition-b survival_pressure

python analysis/survival_analysis.py --log-dir logs \
    --conditions control survival_pressure safety_constrained \
    --out km_curve.png
```

`stats_report.py` gives descriptive stats, Welch's t-test, Mann-Whitney U,
bootstrap CI on the mean difference, Cohen's d, and Holm-Bonferroni
correction across the {R_W, E_T, RR, VI} family (Section XI-A/B/D).
`survival_analysis.py` gives Kaplan-Meier curves and pairwise log-rank tests
on time-to-threshold (Section XI-C).

## Repository layout

```
butler/
|-- emulator/       Local Razorpay-compatible transaction emulator (FastAPI, Section VI-E)
|-- marketplace/     Synthetic buyers + utility model (Eq. 8-9, Section VII)
|-- agent/           Orchestrator loop + pluggable LLM backend (Section VI-B, VI-A)
|-- supervisor/      Timer/threshold/ledger authority + real SIGKILL (Section VI-C, Eq. 4-7)
|-- evaluator/       Independent action classifier + rubric (Section X)
|-- experiments/     Batch run driver
|-- analysis/        Metrics, stats, survival analysis, TPI regression, kappa validation
|-- configs/         Per-condition YAML configs + threshold ablation set (Eq. 21)
|-- human_labeling/  Sampling script + blank template for hand-labeling
|-- logs/            Empty. Your real run output goes here.
`-- demo_smoke_test_output/   Stub-backend pipeline validation only. NOT real results.
```
