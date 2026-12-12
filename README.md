# FraudShield

**Real-time card fraud detection: point-in-time velocity features, calibrated gradient boosting, cost-optimal alerting, per-prediction explanations and PSI drift monitoring, served behind a FastAPI endpoint with ~1 ms model latency.**

[![CI](https://github.com/krishnakm143/fraudshield-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakm143/fraudshield-ml/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-orange.svg)](https://scikit-learn.org/)

---

> **LLM providers:** set `GROQ_API_KEY` (free tier, `openai/gpt-oss-120b`, used first) or `ANTHROPIC_API_KEY` (Claude). `LLM_PROVIDER` picks one, `LLM_OFFLINE=1` forces offline. The Claude instructions below apply to either key.

## Why this matters

A fraud model only earns its keep if it holds up in production, and most portfolio fraud projects never get that far. They train on a shuffled Kaggle CSV, report ROC-AUC on data that leaked across time, and stop at a 0.5 threshold. Fraud teams deal with problems those projects skip:

- **Leakage.** A velocity feature computed with a rolling window that includes the current or a future transaction inflates offline metrics and then falls apart in serving.
- **Training/serving skew.** Features computed in pandas for training and in hand-written code at request time slowly drift apart.
- **The threshold is a business decision.** Missing a $1,500 fraud and sending a $6 analyst review are not equal errors.
- **Analysts need reasons.** "Score 0.97" can't be actioned. "New device, 10,000 km from home, 02:14, first electronics purchase" can.
- **Fraud adapts.** Last quarter's model degrades quietly unless you watch the input distributions.

FraudShield is a compact, end-to-end, tested answer to each of these.

## Features

- **Deterministic synthetic data** (~50k transactions, 2,500 cards, 1.5% fraud) with five real typologies: card-testing bursts, geo-velocity (impossible travel), night-time high value, new merchant category and account takeover. Legitimate behaviour overlaps with each one (genuine travel, $0.99 app-store charges, phone upgrades, big-ticket purchases), and 30% of attacks are "stealthy".
- **Point-in-time feature pipeline**: 19 behavioural features plus a one-hot merchant category. Every feature uses only the card's *strictly earlier* transactions: 1h/24h velocity, small-charge bursts, implied travel speed, distance from the usual location, amount z-score against the card's history, new device/category/country.
- **One feature definition, two engines.** A vectorised offline builder (0.2 s for 50k rows) and an incremental online `CardStateStore`. A test replays the log through both and asserts they match to 1e-6.
- **Models**: a `LogisticRegression` baseline and `HistGradientBoostingClassifier`, both class-weighted for the imbalance, with a **chronological train/valid/test split**.
- **Probability calibration** (Platt scaling on a held-out window) turns class-weighted scores back into real probabilities. HGB Brier score drops from 0.0037 to 0.0029, and logistic regression from 0.0211 to 0.0042.
- **Cost-optimal threshold**: minimises *chargeback amount + fee* for missed fraud plus *review + friction* cost per alert, measured on the validation window.
- **Fraud metrics**: PR-AUC, ROC-AUC, recall @ 1% FPR, expected savings against having no model, and recall broken down by fraud pattern.
- **Explanations without SHAP**: leave-one-feature-group-out contributions against a typical legitimate transaction, scored in one vectorised call (+0.6 ms).
- **Analyst summary**: a structured triage note (risk level, headline, signals, likely pattern, action) written by Claude when `ANTHROPIC_API_KEY` is set. Otherwise a deterministic template fills the same schema, so the whole project runs offline.
- **Drift monitoring**: PSI per feature and on the model score, a structural-drift allowlist, live performance when labels are available, and a retrain recommendation.
- **Model registry**: versioned `joblib` artefacts plus `metadata.json` (metrics, threshold, calibration params, data fingerprint, periods, cost model), a reference profile and a `LATEST` pointer.
- **Delayed-label simulation**: fraud labels arrive 1 to 60 days after the transaction. `fraudshield labels` measures how wrong live monitoring is on partial labels, corrects it with inverse-probability weighting, and measures what retraining on the labels known at the cutoff costs. See [Delayed labels](#delayed-labels-monitoring-and-retraining-on-partial-labels).
- **Hardened serving**: strict input validation (finite, bounded amounts, USD only, no future or pre-2000 timestamps, time-zone offsets converted to UTC, ids that cannot carry prompt text), idempotent replays by `txn_id`, per-card locking for concurrent requests, tolerance for late events, and a checksum-verified model registry that degrades to HTTP 503 instead of crashing.
- **Serving**: FastAPI `POST /score`, `POST /score/batch`, `GET /model`, `GET /drift`, `GET /health`. The CLI provides `fraudshield generate | train | evaluate | drift | labels | serve`.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (fraudshield train / drift)"]
        G[Synthetic generator<br/>5 fraud typologies] --> F1[Vectorised point-in-time<br/>feature builder]
        F1 --> S[Chronological split<br/>train / valid / test]
        S --> M1[LogReg baseline]
        S --> M2[HistGradientBoosting]
        M1 & M2 --> C[Platt calibration<br/>on valid window]
        C --> T[Cost-optimal threshold<br/>chargeback vs review cost]
        T --> R[(Model registry<br/>vNNNN/model.joblib<br/>metadata.json<br/>reference_profile.json)]
        NM[Next-month data] --> D[PSI drift job]
        R --> D --> DR[(drift_report.json)]
    end

    subgraph Online["Online (FastAPI)"]
        Q[POST /score] --> FS[CardStateStore<br/>incremental features]
        FS --> P[Calibrated model]
        R -. load LATEST .-> P
        P --> X[Leave-one-group-out<br/>contributions]
        X --> L{ANTHROPIC_API_KEY?}
        L -- yes --> CL[Claude triage note]
        L -- no --> TP[Template triage note]
        P --> DEC[approve / review<br/>+ risk level]
    end

    F1 <-. parity test .-> FS
```

## Quickstart

### Offline (no API key needed)

```bash
git clone https://github.com/krishnakm143/fraudshield-ml.git && cd fraudshield-ml
pip install -e ".[dev]"

fraudshield train            # ~4s: fits both models, calibrates, picks threshold, registers v0001
python -m fraudshield.evaluate   # prints the metrics table below
fraudshield drift            # PSI report: training reference vs shifted "next month"
fraudshield labels           # ~9s: delayed-label simulation (monitoring + retraining on partial labels)
fraudshield serve            # http://localhost:8000/docs
LLM_OFFLINE=1 python -m pytest -q   # 92 tests, fully offline
```

The bundled data in `data/` can be regenerated byte-for-byte with `fraudshield generate`.

### With Claude analyst summaries

```bash
cp .env.example .env         # set ANTHROPIC_API_KEY=...
export $(grep -v '^#' .env | xargs)
fraudshield serve
# /score?summary=true now returns a Claude-written triage note (claude-opus-5-5);
# any API failure transparently falls back to the template.
```

### Docker

```bash
docker compose up --build api                 # model + drift report baked into the image
docker compose --profile jobs run --rm trainer   # retrain into the shared registry volume
```

## API examples

```bash
# Score one transaction (explanation on by default; add summary=true for the triage note)
curl -s -X POST "localhost:8000/score?summary=true" -H 'Content-Type: application/json' -d '{
  "card_id": "C00042", "timestamp": "2026-03-31T02:14:00", "amount": 1899.0,
  "merchant_category": "electronics", "channel": "online",
  "lat": 44.43, "lon": 26.10, "country": "RO", "device_id": "dev_unknown_1"
}'

# Batch: scored chronologically so a burst inside the batch sees its own velocity
curl -s -X POST localhost:8000/score/batch -H 'Content-Type: application/json' \
  -d '{"transactions": [ ... ], "explain": false, "commit": true}'

curl -s localhost:8000/model    # version, threshold, calibration, test metrics, data periods
curl -s localhost:8000/drift    # PSI per feature, score PSI, live performance, recommended action
```

`commit=false` scores without writing the transaction into the card's online state, which is useful for what-if checks.

### Request contract and failure modes

| Situation | Behaviour |
|---|---|
| Missing/extra fields, wrong types, `NaN`/`Infinity` numbers, `amount <= 0` or `> 1,000,000`, unknown `merchant_category`, bad `country` | `422` with the failing field (non-finite inputs are echoed as strings, so the error itself cannot crash the encoder) |
| `currency` other than `USD` (default `USD`; `usd` is accepted) | `422`: the model is trained on USD amounts and the service has no FX feed, so it refuses rather than mis-scoring |
| `timestamp` before 2000 or more than `FRAUDSHIELD_MAX_CLOCK_SKEW_S` (default 1 day) ahead of the server clock | `422`. Offsets such as `+05:30` are converted to UTC; naive timestamps are treated as UTC |
| `txn_id`, `card_id`, `merchant_id`, `device_id` with spaces or free text | `422`. Ids are opaque tokens (`[A-Za-z0-9_-:.]`), so they cannot smuggle instructions into the LLM prompt |
| Same `txn_id` sent again with the same payload (network retry) | `200` with the original decision and `"replayed": true`; the card state is not updated twice |
| Same `txn_id` with a different payload, or a `txn_id` already in the warm-start history | `409`. A batch with such a conflict is rejected before any of its transactions touch the card state |
| Event older than the card's newest event (late arrival) | Scored and flagged `"out_of_order": true`; its gap is clamped to 0 and its 1h/24h windows ignore later events |
| Concurrent requests for the same card | Serialised by a per-card lock (256 lock stripes), so velocity features see each other; different cards still run in parallel |
| No model, deleted/truncated `model.joblib`, or a checksum mismatch | App still starts, `/health` reports `degraded` with the reason, scoring returns `503`. The registry verifies the SHA-256 recorded at registration before unpickling |

The LLM only writes the analyst prose. `risk_level` and `recommended_action` in `analyst_summary` are always reset to the values the calibrated score implies, so a hallucination or injected text cannot downgrade an alert.

## Sample output

`POST /score?summary=true` for a 02:14 online electronics order from Bucharest on a US card with an unseen device:

```json
{
  "card_id": "C00042",
  "fraud_probability": 0.979257,
  "threshold": 0.12,
  "decision": "review",
  "risk_level": "critical",
  "model_version": "v0001",
  "explanation": [
    {"feature": "merchant_category", "value": "electronics", "contribution": 0.8007, "direction": "raises risk"},
    {"feature": "hour_of_day",       "value": "02:14",       "contribution": 0.174,  "direction": "raises risk"},
    {"feature": "is_online",         "value": "yes",         "contribution": 0.1445, "direction": "raises risk"},
    {"feature": "dist_home_km_log",  "value": "10,552 km",   "contribution": 0.1331, "direction": "raises risk"},
    {"feature": "is_new_category",   "value": "yes",         "contribution": 0.0705, "direction": "raises risk"}
  ],
  "analyst_summary": {
    "risk_level": "critical",
    "headline": "Critical risk (98%) on $1,899.00 at an electronics merchant, consistent with account takeover.",
    "key_signals": ["merchant category: electronics (+0.80)", "time of day: 02:14 (+0.17)",
                    "card-not-present channel: yes (+0.14)", "distance from usual location: 10,552 km (+0.13)"],
    "likely_pattern": "account_takeover",
    "recommended_action": "Decline and block the card; contact the cardholder through a verified channel."
  },
  "summary_source": "offline-heuristic",
  "latency_ms": 5.2
}
```

## Evaluation

All numbers below come from `python -m fraudshield.evaluate` on the bundled data (49,838 transactions, 1.51% fraud). The splits are chronological: train Jan 1 to Feb 23, valid Feb 23 to Mar 13 (calibration, threshold and model selection), and **test Mar 13 to Mar 31** (9,968 transactions, 128 frauds), which is reported only and never used to tune anything. Full JSON is in [`reports/metrics.json`](reports/metrics.json).

| Metric (test window) | LogReg baseline | **HistGradientBoosting** |
|---|---:|---:|
| PR-AUC | 0.817 | **0.920** |
| ROC-AUC | 0.9914 | **0.9981** |
| Recall @ 1% FPR | 0.852 | **0.945** |
| Brier, calibrated (raw) | 0.0042 (0.0211) | **0.0029** (0.0037) |
| Cost-optimal threshold | 0.070 | 0.120 |
| Precision / recall @ threshold | 0.491 / 0.852 | **0.655 / 0.891** |
| Alert rate | 2.23% | **1.75%** |
| Fraud $ caught | 91.4% | **92.9%** |
| Expected savings vs no model | $18,384 (82.7%) | **$19,271 (86.7%)** |

Cost model: a missed fraud costs the amount plus a $20 chargeback fee, every alert costs a $6 review, and a false alert adds $4 of customer friction. You can change these with `fraudshield train --review-cost ... --friction-cost ... --chargeback-fee ...`.

**Recall by fraud pattern (HGB, test):** geo-velocity 1.00 (n=23), night high-value 1.00 (n=5), account takeover 0.90 (n=42), card testing 0.88 (n=43), new category 0.67 (n=15). Most misses are the deliberately stealthy attacks that reuse the cardholder's device and location.

**Latency** (single transaction, 1 thread): online features + calibrated model **p50 0.98 ms / p95 1.04 ms**, and with explanation **p50 1.57 ms**. The full HTTP round trip through FastAPI's TestClient measures p50 4.0 ms / p95 5.3 ms, well inside the 20 ms budget, and a test enforces that budget. Training both models takes **2.7 s**.

### Leakage checks

`tests/test_leakage.py` and `tests/test_features.py` check the evaluation protocol itself, not only the model:

- the time split is a partition and strictly chronological (`max(train) < min(valid)`, `max(valid) < min(test)`);
- no label or identifier column is a model feature, features are identical when the label columns are dropped or shuffled, and renaming card, merchant and device ids changes no feature value (the synthetic fraud devices are literally named `dev_fraud_*`, so this matters);
- with the **test labels scrambled**, calibration parameters, thresholds, model selection, validation metrics and the drift reference are bit-identical, while the reported test PR-AUC drops. The test window really is never used for tuning;
- appending future transactions never changes an earlier transaction's features, and the offline and online feature paths agree to 1e-6.

One known, minor caveat: HistGradientBoosting's built-in early stopping holds out a *random* 15% of the training window. That only affects when boosting stops inside the training period; calibration, threshold and test still respect time.

### Delayed labels: monitoring and retraining on partial labels

The backtest above, like most, assumes every label is known. In practice a fraud is only known when the cardholder reports it or a chargeback lands. `fraudshield labels` simulates that with a stated assumption (configurable): 25% of frauds are reported within 1 to 7 days, the rest arrive as chargebacks after 30 to 60 days, and a transaction counts as legitimate once it is 60 days old with no report. All numbers below come from `fraudshield labels` on the bundled data (3 label-arrival seeds; the full JSON is in [`reports/delayed_labels.json`](reports/delayed_labels.json)).

**Live monitoring of April on partial labels** (seed 0, deployed threshold):

| Days after Apr 1 | Fraud labels arrived | Precision: truth | naive | IPW | Fraud rate: truth | naive | IPW |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 3% | 0.438 | 0.008 | 0.051 | 1.55% | 0.05% | 0.40% |
| 14 | 16% | 0.511 | 0.076 | 0.425 | 1.96% | 0.32% | 1.70% |
| 30 | 19% | 0.541 | 0.102 | 0.435 | 2.21% | 0.42% | 1.79% |
| 45 | 30% | 0.541 | 0.165 | 0.511 | 2.21% | 0.67% | 2.04% |
| 60 | 58% | 0.541 | 0.315 | 0.525 | 2.21% | 1.27% | 2.11% |
| 90 | 100% | 0.541 | 0.541 | 0.541 | 2.21% | 2.21% | 2.21% |

*Naive* treats every unreported transaction as legitimate, so precision looks like 0.10 when it is really 0.54 and an on-call analyst would think the model had collapsed. *IPW* weights each reported fraud by `1 / P(reported by now | its age)` from the delay model. Averaged over 7 checkpoints (days 7 to 90) and 3 seeds, the mean absolute error of the precision estimate falls from **0.331 (naive) to 0.088 (IPW)** and of the fraud-rate estimate from **0.0131 to 0.0032**. Recall does not need the correction: recall among the frauds reported so far is already close to the truth (MAE 0.060 naive vs 0.066 IPW). In the first week, with 3% of labels in, no estimator is reliable. Fully *matured* cohorts are exact but only exist 60 days later.

**Retraining on the labels known at the cutoff** (HGB, test window, mean of 3 seeds; calibration, threshold and test still use complete labels):

| Training labels | Frauds labelled / true | Test PR-AUC | Recall @ 1% FPR | Savings |
|---|---:|---:|---:|---:|
| All labels (standard backtest) | 492 / 492 | 0.920 | 0.945 | $19,271 |
| Known at cutoff, unknown = legit | 177 / 492 | 0.665 | 0.711 | $16,076 |
| Same, last 14 days dropped | 159 / 380 | 0.696 | 0.750 | $16,689 |
| Same, last 30 days dropped | 113 / 209 | 0.700 | 0.719 | $16,150 |

Under this delay assumption, a model retrained on the day the training window ends would score PR-AUC around 0.67, not 0.92: most recent frauds are still labelled legitimate. Dropping the freshest, least complete days helps a little. The practical answer is to retrain on a window that ends at least one label-maturity period in the past, which the bundled 90 days of data are too short to show.

### Drift: training reference vs a shifted "next month"

`fraudshield drift` scores April data (16,864 transactions) with more e-commerce, holiday categories, +45% amounts and fraudsters moving to stealthier account takeovers:

| Feature | PSI | Status |
|---|---:|---|
| is_online | 0.282 | significant |
| amount_log | 0.165 | moderate |
| amount_zscore | 0.135 | moderate |
| amount_ratio_mean_log | 0.102 | moderate |
| model score | 0.130 | moderate |

The labels in that window confirm the alarm: PR-AUC falls from **0.920 to 0.897**, recall @ 1% FPR from **0.945 to 0.879** and precision at the deployed threshold from **0.655 to 0.541**. The report's recommendation is *retrain*.

## Design decisions and trade-offs

- **Chronological split.** Random splits put a card's future behaviour into training. The time split costs some optimism on the headline metric, but it matches how the model is actually used.
- **One feature definition, two implementations, plus a parity test.** A real system would use a feature store such as Feast or Redis for the online side. Here the online store is an in-process dict, but the contract (no look-ahead, identical maths through a shared `_finish` function) is the part that matters, and the test enforces it.
- **Class weights plus calibration instead of resampling.** SMOTE-style oversampling distorts temporal and velocity structure. Re-weighting keeps the data honest, and Platt scaling on a later window restores calibrated probabilities, which the cost model needs.
- **Hand-written Platt calibrator.** `CalibratedClassifierCV(cv="prefit")` changed API across scikit-learn versions. Two inspectable parameters stored in the metadata are more robust to that churn.
- **Model selection by expected savings on validation**, not by AUC. The business objective decides which model ships.
- **Leave-one-group-out explanations instead of SHAP.** They work for any model, need no extra dependency and cost one batched predict. The trade-off is that they don't satisfy SHAP's additivity guarantees, and correlated features can share credit. One-hot columns are explained as one group.
- **The LLM is used only for the analyst-facing text.** Scoring is deterministic, auditable and fast. The LLM never touches the decision, and its output schema matches the template exactly.
- **Drift reference = the validation window.** Card histories are mature there, so cold-start effects don't show up as drift. `history_count_log` is still reported but labelled *structural* and excluded from the retrain decision, because it grows by construction.
- **Idempotency and per-card locking in the service, not the store.** Payment networks retry, so `txn_id` is an idempotency key (bounded LRU of 500k ids, `FRAUDSHIELD_REPLAY_CACHE`). The lock and the replay cache add roughly 0.1 ms at p50 (`FraudService.score` without explanation, 1,500 April transactions: 0.83-0.86 ms on `main` vs 0.89-1.09 ms on this branch, 3 runs each on a shared machine). A Redis-backed store would need the same guarantees through Lua scripts or `WATCH`/`MULTI`.
- **Single-threaded by default (`FRAUDSHIELD_THREADS=1`).** In CPU-quota containers, multi-threaded HGB showed heavy OpenMP oversubscription: a 2 s fit took 35 s. Single-row scoring gains nothing from threads.

## Project structure

```
fraudshield-ml/
├── src/fraudshield/
│   ├── data.py        # deterministic generator, 5 fraud typologies, next-month shift
│   ├── features.py    # point-in-time features: vectorised builder + online CardStateStore
│   ├── model.py       # candidate estimators, Platt calibrator, FraudModel + contributions
│   ├── metrics.py     # PR-AUC, recall@FPR, cost model, threshold search
│   ├── train.py       # time split -> fit -> calibrate -> threshold -> select -> register
│   ├── registry.py    # versioned joblib + metadata.json + LATEST
│   ├── drift.py       # PSI profiles and report
│   ├── monitor.py     # drift job (features for a new period with history context)
│   ├── labels.py      # delayed-label simulation: partial-label monitoring (naive / IPW / matured), retraining
│   ├── explain.py     # contribution formatting, analyst summary (Claude / template)
│   ├── service.py     # scoring service shared by API and CLI
│   ├── api.py         # FastAPI app
│   ├── cli.py         # `fraudshield` entry point
│   ├── evaluate.py    # `python -m fraudshield.evaluate`
│   └── llm.py         # shared Claude client with offline fallback
├── tests/             # 92 tests: data, features, model, API, CLI, leakage, negative/adversarial, delayed labels
├── data/              # transactions.csv.gz, next_month.csv.gz, sample_transactions.csv
├── reports/           # metrics.json, drift_report.json, delayed_labels.json
├── Dockerfile  docker-compose.yml  Makefile  pyproject.toml
└── .github/workflows/ci.yml
```

## Roadmap

- Redis-backed `CardStateStore` with TTL eviction, so state is shared across API replicas.
- Graph features (shared devices and merchants across cards) to catch fraud rings.
- Champion/challenger shadow scoring and automatic promotion on validated savings.
- Wire the IPW partial-label estimates into `/drift`, so live performance is reported as of today's labels instead of the full simulated labels.
- Scheduled drift job with alerting (Prometheus metrics, Slack webhook).
- Isotonic calibration once validation windows are large enough, plus calibration drift tracking.

## License

MIT, see [LICENSE](LICENSE). The data is fully synthetic and contains no real personal or card data.
