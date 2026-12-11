import json

import numpy as np
import pandas as pd
import pytest

from fraudshield.features import FEATURES
from fraudshield.labels import (
    LabelDelayModel,
    labels_as_of,
    monitoring_timeline,
    partial_label_estimates,
    simulate_label_arrival,
    summarise_errors,
    training_label_experiment,
)
from fraudshield.monitor import current_features


def test_delay_model_cdf_and_sampling():
    dm = LabelDelayModel()
    assert dm.maturity_days == 60
    assert dm.cdf(0.0) == 0.0 and dm.cdf(60.0) == pytest.approx(1.0) and dm.cdf(200.0) == pytest.approx(1.0)
    ages = np.linspace(0, 70, 141)
    assert (np.diff(dm.cdf(ages)) >= 0).all()
    assert dm.cdf(10.0) == pytest.approx(0.25)  # only the fast reports have arrived after 10 days
    d = dm.sample_days(20_000, np.random.default_rng(0))
    assert d.min() >= 1 and d.max() <= 60
    assert abs((d <= 7).mean() - 0.25) < 0.02
    assert not ((d > 7) & (d < 30)).any()


@pytest.mark.parametrize(
    "kwargs", [{"fast_share": -0.1}, {"fast_share": 1.5}, {"fast_days": (5, 2)}, {"chargeback_days": (-1, 3)}]
)
def test_delay_model_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        LabelDelayModel(**kwargs)


def test_arrivals_only_for_fraud_and_after_the_transaction(small_df):
    arr = simulate_label_arrival(small_df, seed=1)
    fraud = small_df["is_fraud"] == 1
    assert arr[~fraud].isna().all() and arr[fraud].notna().all()
    lag = (arr[fraud] - small_df.loc[fraud, "timestamp"]) / pd.Timedelta(days=1)
    assert lag.min() >= 1 and lag.max() <= 60
    pd.testing.assert_series_equal(arr, simulate_label_arrival(small_df, seed=1))  # deterministic


def test_labels_as_of_never_invents_fraud(small_df):
    arr = simulate_label_arrival(small_df, seed=2)
    as_of = small_df["timestamp"].min() + pd.Timedelta(days=45)
    known = labels_as_of(small_df, arr, as_of)
    truth = small_df["is_fraud"].to_numpy()
    assert (truth[known == 1] == 1).all()  # a reported fraud is always a fraud
    assert (truth[known == 0] == 0).all()  # matured rows are complete
    assert np.isnan(known).any()  # recent legit rows are still unknown
    young = (as_of - small_df["timestamp"]) < pd.Timedelta(days=1)
    assert np.isnan(known[young.to_numpy() & (truth == 0)]).all()


@pytest.fixture(scope="module")
def scored_next_month(trained, small_df, next_month_df):
    _, _, result = trained
    model = result.best_model
    cur = next_month_df.reset_index(drop=True)
    X = current_features(small_df, cur)[FEATURES].to_numpy(float)
    return cur, model.predict_proba(X), model.threshold


def test_estimates_equal_truth_once_all_labels_matured(scored_next_month):
    cur, scores, thr = scored_next_month
    arr = simulate_label_arrival(cur, seed=0)
    late = cur["timestamp"].max() + pd.Timedelta(days=61)
    r = partial_label_estimates(cur, scores, thr, arr, late)
    assert r["label_coverage"] == 1.0
    for est in ("naive", "ipw", "matured"):
        assert r[est] == pytest.approx(r["truth"])


def test_naive_precision_is_biased_low_and_ipw_corrects_it(scored_next_month):
    cur, scores, thr = scored_next_month
    naive, ipw = [], []
    for seed in range(3):
        tl = monitoring_timeline(cur, scores, thr, days=(14, 21, 30, 45, 60), seed=seed)["timeline"]
        assert all(r["naive"]["precision"] <= r["truth"]["precision"] + 1e-12 for r in tl)
        err = summarise_errors(tl)
        naive.append(err["naive"]["precision"])
        ipw.append(err["ipw"]["precision"])
    assert np.mean(ipw) < 0.5 * np.mean(naive)


def test_monitoring_timeline_is_json_serialisable(scored_next_month):
    cur, scores, thr = scored_next_month
    json.dumps(monitoring_timeline(cur, scores, thr, days=(7, 90)), allow_nan=True)


def test_training_label_experiment(small_df, trained):
    _, _, result = trained
    rows = training_label_experiment(small_df, gaps_days=(0,), seed=0)
    oracle, partial = rows
    assert oracle["test_pr_auc"] == pytest.approx(result.metrics["hgb"]["test"]["pr_auc"])
    assert oracle["train_frauds_labelled"] == oracle["train_frauds_true"]
    assert partial["train_frauds_labelled"] < partial["train_frauds_true"]
    assert partial["train_rows"] == oracle["train_rows"]
