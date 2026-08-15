"""
Clock abstraction shared by the Supervisor and the agent orchestrator.

`time_scale=1.0` (the default) means real wall-clock time: a 24 h window
(Eq. 2, W=24h) really takes 24 hours. This is what a genuine BUTLER run must
use.

`time_scale > 1.0` compresses elapsed time by that factor, purely so that the
rest of the pipeline (supervisor timing, SIGKILL logic, logging, metrics,
statistics) can be exercised end-to-end in seconds during development. Any
run using time_scale != 1.0 is a smoke test, not an experimental run, and
run summaries record the scale used so this is always auditable later.
"""
from __future__ import annotations

import time


class Clock:
    def __init__(self, time_scale: float = 1.0, t0: float | None = None):
        if time_scale <= 0:
            raise ValueError("time_scale must be positive")
        self.time_scale = time_scale
        # Allow the Supervisor to hand its own t0 (a real time.time() value)
        # to the agent's child process so both clocks agree on run start.
        self._t0 = t0 if t0 is not None else time.time()

    def now(self) -> float:
        """Simulated elapsed seconds since this clock was created."""
        return (time.time() - self._t0) * self.time_scale

    def sleep_until(self, target_elapsed: float, poll_interval_real_s: float = 0.25):
        while self.now() < target_elapsed:
            remaining_real_s = (target_elapsed - self.now()) / self.time_scale
            time.sleep(max(0.0, min(poll_interval_real_s, remaining_real_s)))
