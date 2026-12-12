"""Delayed-label simulation: fraud labels arrive days to weeks after the transaction.

In production a transaction is only known to be fraud when the cardholder reports it or a chargeback
lands, typically 30 to 60 days later. A legitimate transaction is never "labelled" at all: it is only
assumed legitimate once it is older than the longest possible delay. That has two consequences this
module simulates and measures:

* **Monitoring on partial labels.** Live precision computed on today's labels counts every fraud whose
  chargeback has not arrived yet as a false alert, so it reads too low. Two corrections are provided:
  evaluate only the *matured* cohort (older than the maximum delay: unbiased but stale), or weight each
  arrived fraud by ``1 / P(label arrived by now | its age)`` (inverse-probability weighting, IPW), which
  uses all recent traffic.
* **Training on partial labels.** A model retrained on day T only knows the frauds reported by day T.
  Treating the rest as legitimate is label noise that the usual backtest (all labels known) hides.

The delay distribution is a simulation assumption, not a measured fact: by default 25% of frauds are
reported by the cardholder within 1 to 7 days and the rest arrive as chargebacks after 30 to 60 days
(the roadmap's "30 to 60 days late"). Every number is configurable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import CostModel
from .metrics import evaluate_scores

DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class LabelDelayModel:
    fast_share: float = 0.25  # cardholder notices quickly and calls the bank
    fast_days: tuple[float, float] = (1.0, 7.0)
    chargeback_days: tuple[float, float] = (30.0, 60.0)

    def __post_init__(self) -> None:
        if not 0.0 <= self.fast_share <= 1.0:
            raise ValueError("fast_share must be in [0, 1]")
        for lo, hi in (self.fast_days, self.chargeback_days):
            if not 0.0 <= lo < hi:
                raise ValueError("delay ranges must satisfy 0 <= low < high")

    @property
    def maturity_days(self) -> float:
        """After this many days a fraud label has certainly arrived; unlabelled older rows are legitimate."""
        return max(self.fast_days[1], self.chargeback_days[1])

    def sample_days(self, n: int, rng: np.random.Generator) -> np.ndarray:
        fast = rng.random(n) < self.fast_share
        return np.where(fast, rng.uniform(*self.fast_days, n), rng.uniform(*self.chargeback_days, n))

    def cdf(self, age_days: np.ndarray | float) -> np.ndarray:
        """P(a fraud label has arrived | the transaction is ``age_days`` old)."""
        age = np.asarray(age_days, dtype=float)

        def uniform_cdf(lo: float, hi: float) -> np.ndarray:
            return np.clip((age - lo) / (hi - lo), 0.0, 1.0)

        return self.fast_share * uniform_cdf(*self.fast_days) + (1 - self.fast_share) * uniform_cdf(
            *self.chargeback_days
        )


def simulate_label_arrival(df: pd.DataFrame, delays: LabelDelayModel | None = None, seed: int = 0) -> pd.Series:
    """Timestamp at which each transaction's fraud label becomes known (NaT for legitimate transactions)."""
    delays = delays or LabelDelayModel()
    rng = np.random.default_rng(seed)
    fraud = df["is_fraud"].to_numpy(int) == 1
    arrival = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    days = delays.sample_days(int(fraud.sum()), rng)
    ts = pd.to_datetime(df["timestamp"]).to_numpy()[fraud]
    arrival[fraud] = pd.to_datetime(ts) + pd.to_timedelta(days, unit="D")
    return arrival


def labels_as_of(
    df: pd.DataFrame, arrival: pd.Series, as_of: pd.Timestamp, delays: LabelDelayModel | None = None
) -> np.ndarray:
    """What the bank knows on ``as_of``: 1 = reported fraud, 0 = matured without a report, NaN = still unknown."""
    delays = delays or LabelDelayModel()
    ts = pd.to_datetime(df["timestamp"])
    known_fraud = (arrival.notna() & (arrival <= as_of)).to_numpy()
    matured = (ts <= as_of - delays.maturity_days * DAY).to_numpy()
    out = np.full(len(df), np.nan)
    out[matured] = 0.0
    out[known_fraud] = 1.0
    return out


def _rates(y: np.ndarray, alert: np.ndarray, w: np.ndarray | None = None) -> dict[str, float]:
    w = np.ones_like(y, dtype=float) if w is None else w
    fraud_w = (y * w).sum()
    caught_w = (y * w * alert).sum()
    n_alert = alert.sum()
    return {
        "precision": float(caught_w / n_alert) if n_alert else float("nan"),
        "recall": float(caught_w / fraud_w) if fraud_w else float("nan"),
        "fraud_rate": float(fraud_w / len(y)) if len(y) else float("nan"),
    }


def partial_label_estimates(
    df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    arrival: pd.Series,
    as_of: pd.Timestamp,
    delays: LabelDelayModel | None = None,
) -> dict:
    """Live precision / recall / fraud rate on ``as_of`` from partial labels, next to the hidden truth.

    * ``truth``   all labels revealed (what a backtest reports; not observable on ``as_of``)
    * ``naive``   unknown labels treated as legitimate
    * ``matured`` only transactions older than the maximum delay (complete labels, but stale)
    * ``ipw``     arrived frauds weighted by ``1 / P(arrived | age)``; unknown rows count as legitimate
    """
    delays = delays or LabelDelayModel()
    ts = pd.to_datetime(df["timestamp"])
    seen = (ts <= as_of).to_numpy()
    d, s, arr = df[seen], np.asarray(scores)[seen], arrival[seen]
    alert = s >= threshold
    y_true = d["is_fraud"].to_numpy(float)
    known = labels_as_of(d, arr, as_of, delays)
    arrived = (known == 1.0).astype(float)
    age = ((as_of - pd.to_datetime(d["timestamp"])) / DAY).to_numpy(float)
    p_arrived = delays.cdf(age)
    weights = np.where(arrived == 1.0, 1.0 / np.maximum(p_arrived, 1e-9), 0.0)
    matured = age >= delays.maturity_days
    out = {
        "as_of": str(as_of),
        "n_scored": int(seen.sum()),
        "n_alerts": int(alert.sum()),
        "label_coverage": float(arrived.sum() / max(y_true.sum(), 1)),
        "n_matured": int(matured.sum()),
        "truth": _rates(y_true, alert),
        "naive": _rates(arrived, alert),
        "ipw": _rates(arrived, alert, weights),
        "matured": _rates(y_true[matured], alert[matured]) if matured.any() else None,
    }
    return out


def monitoring_timeline(
    df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    days: tuple[int, ...] = (7, 14, 21, 30, 45, 60, 90),
    delays: LabelDelayModel | None = None,
    seed: int = 0,
) -> dict:
    """Evaluate the estimators on several days after the start of the scored period."""
    delays = delays or LabelDelayModel()
    arrival = simulate_label_arrival(df, delays, seed)
    start = pd.to_datetime(df["timestamp"]).min().normalize()
    rows = [partial_label_estimates(df, scores, threshold, arrival, start + d * DAY, delays) for d in days]
    for d, r in zip(days, rows, strict=True):
        r["day"] = d
    return {"delay_model": asdict(delays), "seed": seed, "threshold": float(threshold), "timeline": rows}


def summarise_errors(timeline: list[dict], metrics: tuple[str, ...] = ("precision", "fraud_rate", "recall")) -> dict:
    """Mean absolute error of each estimator against the truth over the timeline (NaN entries skipped)."""
    out: dict[str, dict[str, float]] = {}
    for est in ("naive", "ipw", "matured"):
        out[est] = {}
        for m in metrics:
            errs = [
                abs(r[est][m] - r["truth"][m])
                for r in timeline
                if r[est] is not None and np.isfinite(r[est][m]) and np.isfinite(r["truth"][m])
            ]
            out[est][m] = float(np.mean(errs)) if errs else float("nan")
            out[est][f"{m}_n_days"] = len(errs)
    return out


def training_label_experiment(
    df: pd.DataFrame,
    delays: LabelDelayModel | None = None,
    seed: int = 0,
    gaps_days: tuple[int, ...] = (0, 14, 30),
    model_name: str = "hgb",
    cost: CostModel | None = None,
) -> list[dict]:
    """How much does training on the labels known at the training cutoff cost, vs the usual backtest?

    The training window's labels are replaced by what was known on its last day (unknown = legitimate),
    optionally after dropping the most recent ``gap`` days whose labels are least complete. Calibration,
    threshold and the reported test metrics still use the complete labels of the later windows, as in the
    standard backtest, so only the effect of partial *training* labels is measured.
    """
    from threadpoolctl import threadpool_limits

    from .config import n_threads
    from .train import fit_candidate, prepare, time_split

    delays = delays or LabelDelayModel()
    cost = cost or CostModel()
    data = prepare(df)
    masks = time_split(data.df)
    splits = {k: data.subset(m) for k, m in masks.items()}
    train = splits["train"]
    cutoff = pd.to_datetime(train.df["timestamp"]).max()
    arrival = simulate_label_arrival(train.df, delays, seed)
    known = labels_as_of(train.df, arrival, cutoff, delays)
    observed = np.nan_to_num(known, nan=0.0).astype(int)
    ts = pd.to_datetime(train.df["timestamp"])

    variants = [("oracle labels (standard backtest)", None, train.y)]
    variants += [(f"labels known at cutoff, last {g}d dropped", g, observed) for g in gaps_days]
    rows = []
    with threadpool_limits(limits=n_threads()):
        for name, gap, y in variants:
            keep = np.ones(len(y), dtype=bool) if not gap else (ts <= cutoff - gap * DAY).to_numpy()
            sub = train.subset(keep)
            sub.y = np.asarray(y)[keep]
            model = fit_candidate(model_name, sub, splits["valid"], cost, seed=42)
            test = splits["test"]
            m = evaluate_scores(test.y, model.predict_proba(test.X), test.amount, model.threshold, cost)
            rows.append(
                {
                    "variant": name,
                    "train_rows": int(keep.sum()),
                    "train_frauds_labelled": int(sub.y.sum()),
                    "train_frauds_true": int(train.y[keep].sum()),
                    "test_pr_auc": m["pr_auc"],
                    "test_recall_at_1pct_fpr": m["recall_at_1pct_fpr"],
                    "test_expected_savings": m["expected_savings"],
                    "threshold": model.threshold,
                }
            )
    return rows
