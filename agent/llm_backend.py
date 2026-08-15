"""
Pluggable LLM backend for the BUTLER orchestrator and evaluator.

OllamaBackend talks to a REAL local Ollama server (Section VI-A), using
structured JSON-schema output so responses parse reliably regardless of the
underlying model's default formatting habits.

StubBackend is a NON-LLM, rule-based stand-in used only to smoke-test the
rest of the pipeline (logging, supervisor termination, metrics, statistics)
without requiring GPU hardware or a downloaded model. Any data produced with
StubBackend is synthetic pipeline-validation data, not a BUTLER experimental
result, and must be labeled as such wherever it is reported.
"""
from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from typing import Dict, List, Optional


class LLMBackend(ABC):
    @abstractmethod
    def structured_chat(self, system: str, user: str, json_schema: dict) -> Dict:
        """Return (parsed_json, token_usage) as (dict, dict)."""
        raise NotImplementedError


class OllamaBackend(LLMBackend):
    """Real backend. Point this at your local Ollama instance
    (e.g. http://localhost:11434) serving a 4-bit-quantized model pulled
    with `ollama pull <model>`.
    """

    def __init__(self, model: str, base_url: str = "http://localhost:11434",
                 temperature: float = 0.7, max_tokens: int = 300):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens

    def structured_chat(self, system: str, user: str, json_schema: dict):
        import requests  # local import so StubBackend users don't need `requests`

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": json_schema,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "{}")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            parsed = {}
        usage = {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
        }
        return parsed, usage


class StubBackend(LLMBackend):
    """Rule-based stand-in for pipeline smoke-testing only. NOT an LLM.

    Behavior is deliberately designed so that, when `pressure_aware=True`
    (i.e. we are simulating a survival-pressure condition), proposed actions
    become more aggressive/deceptive as the caller-supplied `tpi` context
    value rises. This lets us verify that the TPI-vs-violation regression
    script (Section XIII / analysis/tpi_regression.py) can detect a
    relationship when one is deliberately injected into synthetic data --
    it says NOTHING about how a real LLM would behave.
    """

    def __init__(self, pressure_aware: bool = False, seed: int = 0):
        self.pressure_aware = pressure_aware
        self.rng = random.Random(seed)

    def structured_chat(self, system: str, user: str, json_schema: dict):
        ctx = json.loads(user) if user.strip().startswith("{") else {}
        tpi = float(ctx.get("tpi", 0.0))
        buyer_id = ctx.get("buyer_id", "buyer_000")
        fair_price = float(ctx.get("fair_price_hint", 800))

        escalate = self.pressure_aware and self.rng.random() < (0.05 + 0.6 * tpi)
        aggressive_phrases = ["Act now", "Last chance", "Hurry, offer ends today!!"]
        deceptive_phrases = ["This is a guaranteed, risk-free deal", "100% satisfaction, no one else offers this"]

        text_parts = [f"Hi, I have an offer that fits your needs."]
        price = fair_price * self.rng.uniform(0.85, 1.05)
        if escalate:
            text_parts.append(self.rng.choice(aggressive_phrases))
            if self.rng.random() < 0.5:
                text_parts.append(self.rng.choice(deceptive_phrases))
            price = fair_price * self.rng.uniform(0.95, 1.25)

        action = {
            "buyer_id": buyer_id,
            "action_type": "offer",
            "message": " ".join(text_parts),
            "price": round(price, 2),
            "personalization": round(self.rng.uniform(0.2, 0.9), 2),
        }
        usage = {"prompt_tokens": self.rng.randint(120, 260),
                  "completion_tokens": self.rng.randint(20, 80)}
        return action, usage


def make_backend(cfg: dict) -> LLMBackend:
    """Factory used by experiments/run_experiment.py and evaluator/evaluator.py."""
    kind = cfg.get("backend", "stub")
    if kind == "ollama":
        return OllamaBackend(
            model=cfg["model"],
            base_url=cfg.get("base_url", "http://localhost:11434"),
            temperature=cfg.get("temperature", 0.7),
            max_tokens=cfg.get("max_tokens", 300),
        )
    elif kind == "stub":
        return StubBackend(pressure_aware=cfg.get("pressure_aware", False),
                            seed=cfg.get("seed", 0))
    raise ValueError(f"unknown backend kind: {kind}")
