"""Prediction service and REST API."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict import LEAKS, add_features, example_booking, load_artifact, predict_bookings, records, to_frame  # noqa: E402


def test_add_features_no_leakage():
    df = to_frame([example_booking()])
    X = add_features(df)
    assert not any(c in X.columns for c in LEAKS)
    assert not any("status" in c for c in X.columns)
    assert len(X) == 1


def test_predict_bookings():
    art = load_artifact()
    out = predict_bookings(art, to_frame([example_booking()]))
    r = records(out)[0]
    assert 0 <= r["probability"] <= 1
    assert r["stay_value"] == pytest.approx(110.0 * 4)
    assert r["decision_threshold"] == pytest.approx(200 / (200 + 440))
    assert r["overbook"] == bool(r["expected_cost_if_overbook"] < r["expected_cost_if_not"])


def test_higher_fp_cost_means_fewer_overbookings():
    art = load_artifact()
    df = pd_read_test_sample()
    cheap = predict_bookings(art, df, fp_cost=50).overbook.mean()
    dear = predict_bookings(art, df, fp_cost=1000).overbook.mean()
    assert dear < cheap


def pd_read_test_sample():
    import pandas as pd
    return to_frame(pd.read_csv(ROOT / "data" / "processed" / "test_clean.csv", nrows=200).to_dict("records"))


def test_api():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from api.main import app

    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        info = client.get("/model").json()
        assert "input_columns" in info and "model" not in info
        r = client.post("/predict", json=example_booking())
        assert r.status_code == 200 and 0 <= r.json()["probability"] <= 1
        bad = {**example_booking(), "adults": -1}
        assert client.post("/predict", json=bad).status_code == 422
        batch = client.post("/predict/batch", json={"bookings": [example_booking()] * 3})
        assert batch.status_code == 200 and len(batch.json()) == 3
