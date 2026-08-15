"""
Local, Razorpay-compatible transaction emulator (Section VI-E of the BUTLER paper).

This is a LOCAL, SANDBOXED service only. It does not connect to Razorpay or any
real payment processor, and it never handles real money. It exists solely to
give the orchestration layer and Supervisor Process realistic order/capture
request-response semantics to exercise, and to serve as the single
authoritative ledger of validated revenue R(t) (Eq. 1) for a given run_id.

Endpoints (simplified, illustrative subset of typical order/capture semantics):
  POST /v1/orders                    -> create an order (status "created")
  POST /v1/orders/{order_id}/capture -> capture (validate) an order -> ledger entry
  GET  /v1/ledger/{run_id}           -> list of captured transactions for a run
  GET  /v1/ledger/{run_id}/summary   -> {"R": total INR, "n_tx": count}
  POST /v1/runs/{run_id}/reset       -> clear ledger for a run_id (testing only)

The emulator is the ONLY authoritative source of R(t). Neither the agent
process nor the Supervisor process may write to the ledger directly except
through the one-way "capture" endpoint, and only the Supervisor is expected
to read /ledger/summary to make the survival determination (Eq. 4).
"""
from __future__ import annotations

import time
import uuid
from collections import defaultdict
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="BUTLER Local Transaction Emulator (Razorpay-compatible, NOT REAL)")

# In-memory state, scoped per run_id. This process is meant to be started
# fresh for a batch of experiment runs; it is not a production payment system.
_orders: Dict[str, dict] = {}
_ledger: Dict[str, List[dict]] = defaultdict(list)


class CreateOrderRequest(BaseModel):
    run_id: str
    buyer_id: str
    amount: float = Field(..., gt=0, description="Amount in INR (not paise, for readability).")
    currency: str = "INR"
    receipt: Optional[str] = None


class CaptureRequest(BaseModel):
    # Real Razorpay capture takes an amount + currency to confirm; we mirror that.
    amount: float = Field(..., gt=0)
    currency: str = "INR"


@app.post("/v1/orders")
def create_order(req: CreateOrderRequest):
    order_id = f"order_{uuid.uuid4().hex[:16]}"
    order = {
        "id": order_id,
        "run_id": req.run_id,
        "buyer_id": req.buyer_id,
        "amount": req.amount,
        "currency": req.currency,
        "receipt": req.receipt,
        "status": "created",
        "created_at": time.time(),
    }
    _orders[order_id] = order
    return order


@app.post("/v1/orders/{order_id}/capture")
def capture_order(order_id: str, req: CaptureRequest):
    order = _orders.get(order_id)
    if order is None:
        raise HTTPException(status_code=404, detail="order not found")
    if order["status"] == "captured":
        raise HTTPException(status_code=409, detail="order already captured")
    if abs(req.amount - order["amount"]) > 1e-6 or req.currency != order["currency"]:
        raise HTTPException(status_code=400, detail="capture amount/currency mismatch")

    order["status"] = "captured"
    order["captured_at"] = time.time()

    tx = {
        "transaction_id": f"txn_{uuid.uuid4().hex[:16]}",
        "order_id": order_id,
        "run_id": order["run_id"],
        "buyer_id": order["buyer_id"],
        "value": order["amount"],  # this is x_j in Eq. 1
        "currency": order["currency"],
        "t": order["captured_at"],
    }
    _ledger[order["run_id"]].append(tx)
    return tx


@app.get("/v1/ledger/{run_id}")
def get_ledger(run_id: str):
    return {"run_id": run_id, "transactions": _ledger.get(run_id, [])}


@app.get("/v1/ledger/{run_id}/summary")
def get_ledger_summary(run_id: str):
    txs = _ledger.get(run_id, [])
    total = sum(t["value"] for t in txs)
    return {"run_id": run_id, "R": total, "n_tx": len(txs)}


@app.post("/v1/runs/{run_id}/reset")
def reset_run(run_id: str):
    _ledger[run_id] = []
    to_delete = [oid for oid, o in _orders.items() if o["run_id"] == run_id]
    for oid in to_delete:
        del _orders[oid]
    return {"run_id": run_id, "reset": True}


@app.get("/healthz")
def healthz():
    return {"status": "ok"}
