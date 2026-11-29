import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import ROOT, load_config


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def predictions(config):
    return pd.read_csv(ROOT / config["output"]["predictions"])


@pytest.fixture(scope="module")
def holdout(config):
    return pd.read_csv(ROOT / config["data"]["holdout"])


def test_prediction_columns(predictions):
    assert list(predictions.columns) == ["record_id", "prediction"]


def test_prediction_count(predictions):
    assert len(predictions) == 250


def test_unique_record_ids(predictions):
    assert predictions["record_id"].is_unique


def test_no_missing_predictions(predictions):
    assert not predictions.isna().any().any()


def test_predictions_are_finite(predictions):
    assert np.isfinite(predictions["prediction"]).all()


def test_predictions_are_non_negative(predictions):
    assert (predictions["prediction"] >= 0).all()


def test_record_ids_match_holdout(predictions, holdout):
    assert predictions["record_id"].tolist() == holdout["record_id"].tolist()


def test_predictions_match_deployed_model(config, predictions, holdout):
    model = joblib.load(ROOT / config["output"]["model"])

    features = (
        config["features"]["numerical"]
        + config["features"]["categorical"]
    )

    expected = model.predict(holdout[features])

    np.testing.assert_allclose(
        predictions["prediction"].to_numpy(),
        expected,
        rtol=1e-7,
        atol=1e-8
    )
