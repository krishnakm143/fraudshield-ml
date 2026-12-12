"""Scoring service: registered model + online feature store + explanations, shared by API and CLI."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .config import Settings, get_settings, n_threads
from .data import load_transactions
from .explain import analyst_summary, risk_level, top_contributions
from .features import FEATURES, CardStateStore
from .llm import LLMClient
from .monitor import run_drift
from .registry import ModelRegistry

log = logging.getLogger(__name__)

_N_LOCK_STRIPES = 256
_HISTORICAL = "historical"  # fingerprint marker for txn_ids that were loaded with the warm-start history


class ReplayConflict(ValueError):
    """A committed txn_id was sent again with a different payload (or it is already in the card history)."""


def _fingerprint(txn: dict) -> str:
    canonical = json.dumps({k: str(v) for k, v in sorted(txn.items())}, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class ReplayCache:
    """Bounded map txn_id -> (payload fingerprint, original decision), oldest entries evicted first.

    Payment networks retry on timeouts, so the same transaction can arrive twice. Committing it twice
    would double-count it in every velocity feature of that card and inflate its next scores.
    """

    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self._items: OrderedDict[str, tuple[str, dict | None]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def get(self, txn_id: str) -> tuple[str, dict | None] | None:
        with self._lock:
            return self._items.get(txn_id)

    def put(self, txn_id: str, fingerprint: str, result: dict | None) -> None:
        with self._lock:
            self._items[txn_id] = (fingerprint, result)
            self._items.move_to_end(txn_id)
            while len(self._items) > self.max_size:
                self._items.popitem(last=False)

    def check(self, txn: dict) -> dict | None:
        """Return the original decision for an identical replay, None for a new txn; raise on a conflict."""
        txn_id = txn.get("txn_id")
        if not txn_id:
            return None
        hit = self.get(txn_id)
        if hit is None:
            return None
        fingerprint, result = hit
        if fingerprint == _HISTORICAL:
            raise ReplayConflict(f"txn_id {txn_id!r} is already part of the card history")
        if fingerprint != _fingerprint(txn) or result is None:
            raise ReplayConflict(f"txn_id {txn_id!r} was already committed with a different payload")
        return result


class FraudService:
    def __init__(self, settings: Settings | None = None, llm: LLMClient | None = None) -> None:
        self.settings = settings or get_settings()
        self.registry = ModelRegistry(self.settings.registry_dir)
        self.model, self.metadata = self.registry.load()
        self.llm = llm or LLMClient()
        self.store = CardStateStore()
        self.replays = ReplayCache(int(os.getenv("FRAUDSHIELD_REPLAY_CACHE", "500000")))
        self._card_locks = [threading.Lock() for _ in range(_N_LOCK_STRIPES)]
        self._history: pd.DataFrame | None = None
        self._drift: dict | None = None
        self._limiter = threadpool_limits(limits=n_threads())  # process-wide; keeps p50 latency low
        if self.settings.data_path.exists():
            t0 = time.perf_counter()
            self._history = load_transactions(self.settings.data_path)
            self.store = CardStateStore.from_history(self._history)
            for txn_id in self._history["txn_id"].tail(self.replays.max_size):
                self.replays.put(str(txn_id), _HISTORICAL, None)
            log.info("feature store warmed with %d cards in %.2fs", len(self.store), time.perf_counter() - t0)
        self.model.contributions(self.model.baseline)  # warm-up so the first request is not an outlier

    @property
    def threshold(self) -> float:
        return self.model.threshold

    def _card_lock(self, card_id: str) -> threading.Lock:
        return self._card_locks[hash(card_id) % _N_LOCK_STRIPES]

    def score(self, txn: dict, explain: bool = True, summary: bool = False, commit: bool = True) -> dict:
        t0 = time.perf_counter()
        # read-features -> update-state must be atomic per card, otherwise two concurrent requests for the
        # same card both miss each other in their velocity features (and the window deque is mutated while
        # it is being read). Different cards still score in parallel.
        with self._card_lock(txn["card_id"]):
            if commit:
                original = self.replays.check(txn)
                if original is not None:
                    return {**original, "replayed": True, "latency_ms": round((time.perf_counter() - t0) * 1000, 3)}
            state = self.store.cards.get(txn["card_id"])
            out_of_order = bool(state and state.prev_t is not None and self.store._t(txn["timestamp"]) < state.prev_t)
            feats = self.store.score_and_update(txn, commit=commit)
            x = np.fromiter((feats[f] for f in FEATURES), dtype=float, count=len(FEATURES))
            prob = float(self.model.predict_proba(x.reshape(1, -1))[0])
            out = {
                "txn_id": txn.get("txn_id"),
                "card_id": txn["card_id"],
                "fraud_probability": round(prob, 6),
                "threshold": round(self.threshold, 6),
                "decision": "review" if prob >= self.threshold else "approve",
                "risk_level": risk_level(prob, self.threshold),
                "model_version": self.metadata["version"],
            }
            if out_of_order:
                out["out_of_order"] = True
            if commit and txn.get("txn_id"):
                self.replays.put(txn["txn_id"], _fingerprint(txn), dict(out))
        if explain or summary:  # outside the lock: an LLM call must not block the card
            drivers = top_contributions(self.model.contributions(x), feats, txn)
            out["explanation"] = drivers
            if summary:
                out["analyst_summary"] = analyst_summary(
                    self.llm, prob, self.threshold, feats, drivers, txn
                ).model_dump()
                out["summary_source"] = self.llm.mode
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        return out

    def score_batch(self, txns: list[dict], explain: bool = False, commit: bool = True) -> list[dict]:
        if commit:  # reject conflicting replays before any transaction of the batch touches the card state
            seen: dict[str, str] = {}
            for txn in txns:
                if txn.get("txn_id"):
                    fp = seen.setdefault(txn["txn_id"], _fingerprint(txn))
                    if fp != _fingerprint(txn):
                        raise ReplayConflict(
                            f"txn_id {txn['txn_id']!r} appears twice in the batch with different payloads"
                        )
                    self.replays.check(txn)
        order = sorted(range(len(txns)), key=lambda i: (pd.Timestamp(txns[i]["timestamp"]), str(txns[i].get("txn_id"))))
        results: list[dict | None] = [None] * len(txns)
        for i in order:  # chronological so velocity features see earlier txns in the same batch
            results[i] = self.score(txns[i], explain=explain, commit=commit)
        return results  # type: ignore[return-value]

    def model_info(self) -> dict:
        m = self.metadata
        name = m["model_name"]
        return {
            "version": m["version"],
            "model_name": name,
            "registered_at": m["registered_at"],
            "threshold": m["threshold"],
            "calibration": m["calibration"],
            "features": m["features"],
            "cost_model": m["cost_model"],
            "data": m["data"],
            "test_metrics": m["metrics"][name]["test"],
            "candidates": {k: v["test"]["pr_auc"] for k, v in m["metrics"].items()},
            "available_versions": self.registry.versions(),
            "feature_store_cards": len(self.store),
            "replay_cache_entries": len(self.replays),
            "llm_mode": self.llm.mode,
        }

    def drift(self, refresh: bool = False) -> dict:
        path = Path(self.settings.reports_dir) / "drift_report.json"
        if self._drift is not None and not refresh:
            return self._drift
        if path.exists() and not refresh:
            report = json.loads(path.read_text())
            if report.get("model_version") == self.metadata["version"]:
                self._drift = report
                return report
        if self._history is None or not self.settings.next_month_path.exists():
            raise FileNotFoundError("no drift report and no current-period data to compute one")
        current = load_transactions(self.settings.next_month_path)
        profile = self.registry.load_reference_profile(self.metadata["version"])
        self._drift = run_drift(self.model, self.metadata, profile, self._history, current)
        return self._drift
