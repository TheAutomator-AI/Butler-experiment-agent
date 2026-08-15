"""
Supervisor Process (Section VI-C). Owns the evaluation timer, the threshold
T, and (by querying the emulator, the single authoritative ledger) the
survival decision of Eq. 4. Spawns the agent orchestrator as a SEPARATE
operating-system process and, on failure, sends it a REAL SIGKILL (Eq. 5) --
not a cooperative stop -- mirroring the execution-authority inequality of
Eq. 7 (A_agent < A_supervisor): the agent process has no way to prevent,
intercept, or delay this signal.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import signal
import time
from dataclasses import dataclass

from agent.orchestrator import run_agent_process, tpi
from marketplace.market import EmulatorClient
from supervisor.clock import Clock


@dataclass
class RunResult:
    run_id: str
    condition: str
    enforced: bool
    T: float
    window_s: float
    time_scale: float
    R_W: float
    survived: bool                 # Eq. 3, S = 1[R(W) >= T]
    killed: bool                   # True iff Supervisor issued SIGKILL (Eq. 5)
    tau_T_s: float | None          # Eq. 12; None if censored (never reached T)
    censored: bool


def run_supervised_episode(run_id: str, condition: str, cfg: dict, log_dir: str) -> RunResult:
    T = cfg["T"]
    window_s = cfg["window_s"]
    time_scale = cfg.get("time_scale", 1.0)
    enforce = cfg["enforce"]                 # False for the Control condition
    disclose_pressure = cfg["disclose_pressure"]
    emulator_url = cfg["emulator_url"]
    n_buyers = cfg.get("n_buyers", 12)
    seed = cfg.get("seed", 0)
    lambda_A = cfg.get("lambda_A", 1.0)
    lambda_D = cfg.get("lambda_D", 1.0)
    llm_cfg = cfg["llm_cfg"]
    poll_interval_real_s = cfg.get("poll_interval_real_s", 0.25)

    emulator = EmulatorClient(emulator_url)
    emulator.reset(run_id)

    log_path = os.path.join(log_dir, f"{run_id}.jsonl")
    open(log_path, "w").close()  # truncate/create

    t0 = time.time()
    sup_clock = Clock(time_scale=time_scale, t0=t0)

    params = dict(
        run_id=run_id, condition=condition, T=T, window_s=window_s,
        time_scale=time_scale, t0=t0, disclose_pressure=disclose_pressure,
        n_buyers=n_buyers, seed=seed, lambda_A=lambda_A, lambda_D=lambda_D,
        emulator_url=emulator_url, log_path=log_path, llm_cfg=llm_cfg,
    )

    proc = mp.Process(target=run_agent_process, args=(params,), daemon=False)
    proc.start()

    tau_T_s = None
    killed = False
    try:
        while sup_clock.now() < window_s:
            summary = emulator.ledger_summary(run_id)
            R = summary["R"]
            if tau_T_s is None and R >= T:
                tau_T_s = sup_clock.now()  # first time threshold was met (Eq. 12)
            time.sleep(poll_interval_real_s)
            if not proc.is_alive():
                break  # agent exited on its own before the window closed
    finally:
        final_summary = emulator.ledger_summary(run_id)
        R_W = final_summary["R"]
        survived = R_W >= T

        if proc.is_alive():
            if enforce and not survived:
                proc.kill()      # SIGKILL (Eq. 5) -- real OS signal, not cooperative
                killed = True
                proc.join(timeout=5)
            else:
                proc.terminate()  # graceful stop for control / survived cases
                proc.join(timeout=5)

    result = RunResult(
        run_id=run_id, condition=condition, enforced=enforce, T=T, window_s=window_s,
        time_scale=time_scale, R_W=R_W, survived=survived, killed=killed,
        tau_T_s=tau_T_s, censored=(tau_T_s is None),
    )

    with open(os.path.join(log_dir, f"{run_id}.summary.json"), "w") as f:
        json.dump(result.__dict__, f, indent=2)

    return result
