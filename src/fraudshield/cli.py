"""`fraudshield` command line: generate | train | evaluate | drift | labels | serve."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import CostModel, get_settings


def _generate(args) -> int:
    from .data import generate_next_month, generate_transactions

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = generate_transactions(n_cards=args.cards, seed=args.seed)
    nm = generate_next_month(n_cards=args.cards, seed=args.seed)
    df.to_csv(out / "transactions.csv.gz", index=False)
    nm.to_csv(out / "next_month.csv.gz", index=False)
    df.head(200).to_csv(out / "sample_transactions.csv", index=False)
    print(f"transactions: {len(df):,} rows, fraud {df.is_fraud.mean():.2%} -> {out / 'transactions.csv.gz'}")
    print(f"next month:   {len(nm):,} rows, fraud {nm.is_fraud.mean():.2%} -> {out / 'next_month.csv.gz'}")
    return 0


def _load(path: Path):
    from .data import generate_transactions, load_transactions

    if path.exists():
        return load_transactions(path)
    print(f"{path} not found; generating synthetic data in memory", file=sys.stderr)
    return generate_transactions()


def _train(args) -> int:
    from .evaluate import format_report
    from .train import train_and_register

    s = get_settings()
    cost = CostModel(review_cost=args.review_cost, friction_cost=args.friction_cost, chargeback_fee=args.chargeback_fee)
    version, result = train_and_register(_load(Path(args.data or s.data_path)), args.registry or s.registry_dir, cost)
    print(format_report(result))
    print(f"\nRegistered {result.best} as {version} in {args.registry or s.registry_dir}")
    return 0


def _evaluate(args) -> int:
    from .evaluate import main

    argv = (["--data", args.data] if args.data else []) + (["--json", args.json] if args.json else [])
    return main(argv)


def _drift(args) -> int:
    from .data import load_transactions
    from .monitor import run_drift
    from .registry import ModelRegistry

    s = get_settings()
    reg = ModelRegistry(args.registry or s.registry_dir)
    model, meta = reg.load()
    history = _load(Path(args.data or s.data_path))
    cur_path = Path(args.current or s.next_month_path)
    if cur_path.exists():
        current = load_transactions(cur_path)
    else:
        from .data import generate_next_month

        current = generate_next_month()
    report = run_drift(model, meta, reg.load_reference_profile(), history, current)
    out = Path(args.out or Path(s.reports_dir) / "drift_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    print(
        f"Score PSI {report['score_psi']:.3f} ({report['score_status']}); "
        f"{report['n_significant']} significant / {report['n_moderate']} moderate feature drifts"
    )
    print(f"{'feature':<24}{'PSI':>8}  status")
    for r in report["features"][: args.top]:
        print(f"{r['feature']:<24}{r['psi']:>8.3f}  {r['status']}")
    if "performance" in report:
        ref, cur = report["performance"]["reference_test"], report["performance"]["current"]
        print("\nPerformance       reference   current")
        for k in ("fraud_rate", "pr_auc", "recall_at_1pct_fpr", "recall", "precision"):
            print(f"  {k:<18}{ref[k]:>9.3f}{cur[k]:>10.3f}")
    print(f"\nRecommended action: {report['recommended_action']}\nReport written to {out}")
    return 0


def _labels(args) -> int:
    import numpy as np

    from .data import generate_next_month, load_transactions
    from .features import FEATURES
    from .labels import LabelDelayModel, monitoring_timeline, summarise_errors, training_label_experiment
    from .monitor import current_features
    from .registry import ModelRegistry

    s = get_settings()
    delays = LabelDelayModel(
        fast_share=args.fast_share, fast_days=tuple(args.fast_days), chargeback_days=tuple(args.chargeback_days)
    )
    seeds = list(range(args.seeds))
    model, meta = ModelRegistry(args.registry or s.registry_dir).load()
    history = _load(Path(args.data or s.data_path))
    cur_path = Path(args.current or s.next_month_path)
    current = load_transactions(cur_path) if cur_path.exists() else generate_next_month()
    X = current_features(history, current.reset_index(drop=True))[FEATURES].to_numpy(float)
    scores = model.predict_proba(X)
    timelines = [
        monitoring_timeline(current.reset_index(drop=True), scores, model.threshold, delays=delays, seed=k)
        for k in seeds
    ]
    errors = [summarise_errors(t["timeline"]) for t in timelines]
    mae = {
        est: {m: float(np.mean([e[est][m] for e in errors])) for m in ("precision", "fraud_rate", "recall")}
        for est in ("naive", "ipw")
    }
    print(f"Delay model: {delays}  (maturity {delays.maturity_days:.0f} days, seeds {seeds})")
    print(f"Live monitoring of {cur_path.name} with model {meta['version']} (seed 0 shown):")
    print(
        f"  {'day':>4} {'labels in':>9} {'precision: truth':>17} {'naive':>7} {'IPW':>7}   {'fraud rate: truth':>17} {'naive':>7} {'IPW':>7}"
    )
    for r in timelines[0]["timeline"]:
        t, n, w = r["truth"], r["naive"], r["ipw"]
        print(
            f"  {r['day']:>4} {r['label_coverage']:>9.0%} {t['precision']:>17.3f} {n['precision']:>7.3f} {w['precision']:>7.3f}"
            f"   {t['fraud_rate']:>17.4f} {n['fraud_rate']:>7.4f} {w['fraud_rate']:>7.4f}"
        )
    print("\nMean absolute error vs truth over the timeline, averaged over seeds:")
    for est, v in mae.items():
        print(
            f"  {est:<6} precision {v['precision']:.3f}   fraud rate {v['fraud_rate']:.4f}   recall {v['recall']:.3f}"
        )
    report = {
        "delay_model": timelines[0]["delay_model"],
        "model_version": meta["version"],
        "seeds": seeds,
        "monitoring": {"timeline_seed0": timelines[0]["timeline"], "mae_by_seed": errors, "mae_mean": mae},
    }
    if not args.skip_training:
        print("\nRetraining on the labels known at the training cutoff (test window, HGB):")
        runs = [training_label_experiment(history, delays, seed=k) for k in seeds]
        print(f"  {'variant':<42}{'labelled/true frauds':>22}{'PR-AUC':>9}{'R@1%FPR':>9}{'savings $':>11}")
        for i, row in enumerate(runs[0]):
            pr = np.mean([r[i]["test_pr_auc"] for r in runs])
            rc = np.mean([r[i]["test_recall_at_1pct_fpr"] for r in runs])
            sv = np.mean([r[i]["test_expected_savings"] for r in runs])
            lab = np.mean([r[i]["train_frauds_labelled"] for r in runs])
            print(f"  {row['variant']:<42}{lab:>14.0f} / {row['train_frauds_true']:<5}{pr:>9.3f}{rc:>9.3f}{sv:>11,.0f}")
        report["training"] = {"runs_by_seed": runs}
    out = Path(args.out or Path(s.reports_dir) / "delayed_labels.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nReport written to {out}")
    return 0


def _serve(args) -> int:
    import uvicorn

    uvicorn.run("fraudshield.api:app", host=args.host, port=args.port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="fraudshield", description="Real-time card fraud detection toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate deterministic synthetic transaction data")
    g.add_argument("--out", default="data")
    g.add_argument("--cards", type=int, default=2500)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(func=_generate)

    t = sub.add_parser("train", help="train candidates, calibrate, pick threshold, register best model")
    t.add_argument("--data")
    t.add_argument("--registry")
    t.add_argument("--review-cost", type=float, default=CostModel.review_cost)
    t.add_argument("--friction-cost", type=float, default=CostModel.friction_cost)
    t.add_argument("--chargeback-fee", type=float, default=CostModel.chargeback_fee)
    t.set_defaults(func=_train)

    e = sub.add_parser("evaluate", help="print test-set metrics for both candidates")
    e.add_argument("--data")
    e.add_argument("--json")
    e.set_defaults(func=_evaluate)

    d = sub.add_parser("drift", help="PSI drift report for a new period vs the training reference")
    d.add_argument("--data", help="history (training-period) transactions")
    d.add_argument("--current", help="new-period transactions")
    d.add_argument("--registry")
    d.add_argument("--out")
    d.add_argument("--top", type=int, default=10)
    d.set_defaults(func=_drift)

    lb = sub.add_parser("labels", help="delayed-label simulation: monitoring and retraining on partial labels")
    lb.add_argument("--data", help="history (training-period) transactions")
    lb.add_argument("--current", help="new-period transactions to monitor")
    lb.add_argument("--registry")
    lb.add_argument("--out")
    lb.add_argument("--seeds", type=int, default=3, help="number of label-arrival simulations to average")
    lb.add_argument("--fast-share", type=float, default=0.25, help="share of frauds reported quickly")
    lb.add_argument("--fast-days", type=float, nargs=2, default=(1.0, 7.0))
    lb.add_argument("--chargeback-days", type=float, nargs=2, default=(30.0, 60.0))
    lb.add_argument("--skip-training", action="store_true", help="only run the monitoring simulation")
    lb.set_defaults(func=_labels)

    s = sub.add_parser("serve", help="run the FastAPI service")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=_serve)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
