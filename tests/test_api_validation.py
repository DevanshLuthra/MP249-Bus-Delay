import math
import pytest
from fastapi.testclient import TestClient
from src.api import app
import src.api as api

client = TestClient(app)

PAYLOAD = {
    "route_km": 15.5,
    "stops": 12,
    "passengers": 45,
    "hour": 9,
    "temp_c": 32,
    "driver_exp_yr": 20,
    "weather": "clear",
    "depot_zone": "North"
}


@pytest.mark.parametrize("field,value", [
    ("passengers", -1),
    ("hour", -1),
    ("hour", 24),
    ("driver_exp_yr", -1),
    ("route_km", "invalid")
])
def test_invalid_input_values(field, value):
    response = client.post(
        "/predict",
        json={**PAYLOAD, field: value}
    )
    assert response.status_code == 422


def test_missing_required_field():
    payload = PAYLOAD.copy()
    payload.pop("weather")
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_unexpected_extra_field():
    response = client.post(
        "/predict",
        json={**PAYLOAD, "unknown_field": 100}
    )
    assert response.status_code == 422


def test_prediction_response_schema():
    response = client.post("/predict", json=PAYLOAD)
    assert response.status_code == 200

    result = response.json()

    assert set(result) == {
        "predicted_delay_minutes",
        "model",
        "model_version"
    }

    prediction = result["predicted_delay_minutes"]

    assert isinstance(prediction, (int, float))
    assert math.isfinite(prediction)
    assert prediction >= 0
    assert result["model"] == "RandomForestRegressor"
    assert result["model_version"] == "2"


def unavailable_model():
    raise FileNotFoundError("Simulated missing model")


def test_health_model_unavailable(monkeypatch):
    monkeypatch.setattr(api, "load_model", unavailable_model)
    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["detail"] == "Model unavailable"


def test_prediction_model_unavailable(monkeypatch):
    monkeypatch.setattr(api, "load_model", unavailable_model)
    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 503
    assert response.json()["detail"] == "Model unavailable"
