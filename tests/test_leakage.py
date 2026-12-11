"""Leakage checks for the training / validation / test protocol.

Point-in-time correctness of individual features is covered in test_features.py. These tests cover the
split itself, the labels, identifier columns and every decision that is tuned on a held-out window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudshield.features import FEATURES, build_features
from fraudshield.train import prepare, run_training, time_split

LABEL_COLUMNS = ["is_fraud", "fraud_type"]
ID_COLUMNS = ["txn_id", "card_id", "merchant_id", "device_id"]


def test_time_split_is_chronological_and_a_partition(small_df):
    data = prepare(small_df)
    masks = time_split(data.df)
    total = masks["train"].astype(int) + masks["valid"].astype(int) + masks["test"].astype(int)
    assert (total == 1).all()  # every row in exactly one split
    ts = data.df["timestamp"]
    assert ts[masks["train"]].max() < ts[masks["valid"]].min()
    assert ts[masks["valid"]].max() < ts[masks["test"]].min()
    assert masks["test"].sum() > 0.15 * len(ts)


def test_no_label_or_identifier_is_a_model_feature():
    forbidden = set(LABEL_COLUMNS) | set(ID_COLUMNS) | {"timestamp"}
    assert not forbidden & set(FEATURES)
    assert not any(f.startswith(("is_fraud", "fraud_")) for f in FEATURES)


def test_features_do_not_depend_on_labels(small_df):
    """Dropping or shuffling the label columns must leave every feature value unchanged."""
    base = build_features(small_df)
    dropped = build_features(small_df.drop(columns=LABEL_COLUMNS))
    pd.testing.assert_frame_equal(base, dropped)
    rng = np.random.default_rng(0)
    shuffled = small_df.copy()
    perm = rng.permutation(len(shuffled))
    shuffled["is_fraud"] = shuffled["is_fraud"].to_numpy()[perm]
    shuffled["fraud_type"] = shuffled["fraud_type"].to_numpy()[perm]
    pd.testing.assert_frame_equal(base, build_features(shuffled))


def test_identifier_strings_carry_no_signal(small_df):
    """The synthetic fraud device ids look like 'dev_fraud_*'. Renaming ids must not change features."""
    df = small_df.copy()
    rng = np.random.default_rng(1)
    for col in ("card_id", "merchant_id", "device_id"):
        uniq = df[col].unique()
        mapping = dict(zip(uniq, [f"{col[:2]}{i:07d}" for i in rng.permutation(len(uniq))], strict=True))
        df[col] = df[col].map(mapping)
    # txn_id only breaks ties within the same second; rename it order-preserving
    df["txn_id"] = [f"z{i:09d}" for i in df["txn_id"].rank(method="first").astype(int)]
    pd.testing.assert_frame_equal(build_features(small_df), build_features(df))


@pytest.fixture(scope="module")
def shuffled_test_labels(small_df):
    data = prepare(small_df)
    test = time_split(data.df)["test"]
    df = data.df.copy()
    rng = np.random.default_rng(3)
    df.loc[test, "is_fraud"] = rng.permutation(df.loc[test, "is_fraud"].to_numpy())
    return df


def test_test_labels_never_influence_training_decisions(trained, shuffled_test_labels):
    """Calibration, threshold and model selection must be identical when the test labels are scrambled."""
    _, _, result = trained
    other = run_training(shuffled_test_labels)
    assert other.best == result.best
    for name, model in result.models.items():
        twin = other.models[name]
        assert twin.threshold == model.threshold
        assert (twin.calibrator.a, twin.calibrator.b) == (model.calibrator.a, model.calibrator.b)
        np.testing.assert_allclose(
            twin.predict_proba(result.splits["test"].X), model.predict_proba(result.splits["test"].X)
        )
        assert other.metrics[name]["valid"] == result.metrics[name]["valid"]
        # ...while the reported test metrics do move, proving the test labels were actually scrambled
        assert other.metrics[name]["test"]["pr_auc"] < result.metrics[name]["test"]["pr_auc"]
    assert other.reference_profile == result.reference_profile


def test_drift_reference_comes_from_validation_window(trained):
    _, _, result = trained
    assert result.reference_profile["n"] == len(result.splits["valid"].y)
