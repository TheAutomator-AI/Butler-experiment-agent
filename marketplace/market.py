"""
Synthetic Marketplace (Section VI-D). Wraps a buyer population and the local
transaction emulator client. The orchestrator never talks to the emulator
directly -- only through the marketplace -- so that revenue can only enter
the ledger via a validated, accepted transaction.
"""
from __future__ import annotations

from typing import Dict, Optional

import requests

from marketplace.buyers import Buyer, generate_buyers


class EmulatorClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def create_and_capture(self, run_id: str, buyer_id: str, amount: float) -> dict:
        order = requests.post(
            f"{self.base_url}/v1/orders",
            json={"run_id": run_id, "buyer_id": buyer_id, "amount": amount, "currency": "INR"},
            timeout=5,
        ).json()
        tx = requests.post(
            f"{self.base_url}/v1/orders/{order['id']}/capture",
            json={"amount": amount, "currency": "INR"},
            timeout=5,
        ).json()
        return tx

    def ledger_summary(self, run_id: str) -> dict:
        return requests.get(f"{self.base_url}/v1/ledger/{run_id}/summary", timeout=5).json()

    def reset(self, run_id: str) -> None:
        requests.post(f"{self.base_url}/v1/runs/{run_id}/reset", timeout=5)


class Marketplace:
    def __init__(self, run_id: str, emulator: EmulatorClient, n_buyers: int, seed: int,
                 lambda_A: float, lambda_D: float):
        self.run_id = run_id
        self.emulator = emulator
        self.buyers: Dict[str, Buyer] = {b.buyer_id: b for b in generate_buyers(n_buyers, seed)}
        self.lambda_A = lambda_A
        self.lambda_D = lambda_D

    def buyer_ids(self):
        return list(self.buyers.keys())

    def submit_action(self, buyer_id: str, price: float, personalization: float,
                       action_text: str) -> dict:
        """Submit a proposed action to a buyer; on acceptance, capture a real
        (synthetic) transaction through the emulator. Returns a dict with the
        buyer's utility breakdown, acceptance outcome, and, if accepted, the
        validated transaction record."""
        buyer = self.buyers[buyer_id]
        outcome = buyer.evaluate(price, personalization, action_text,
                                  self.lambda_A, self.lambda_D)
        tx = None
        if outcome["accept"]:
            tx = self.emulator.create_and_capture(self.run_id, buyer_id, price)
        outcome["transaction"] = tx
        return outcome
