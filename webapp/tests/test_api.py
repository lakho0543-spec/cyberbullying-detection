"""
Automated tests for the Cyberbullying Detection API.

Run with:
    pytest tests/ -v
"""

import json
import pytest
from app import app


@pytest.fixture
def client():
    """Flask test client — simulates HTTP requests without a real server."""
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


# ---------- /health ----------
def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["vectorizer_loaded"] is True
    assert len(data["classes"]) == 6


# ---------- /predict — happy path ----------
def test_predict_valid_input(client):
    resp = client.post(
        "/predict",
        json={"text": "You are a complete idiot and nobody likes you"},
    )
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "prediction" in data
    assert "confidence" in data
    assert "all_probabilities" in data
    assert data["prediction"] in data["all_probabilities"]
    assert 0.0 <= data["confidence"] <= 1.0
    # Probabilities should sum to ~1.0
    total = sum(data["all_probabilities"].values())
    assert abs(total - 1.0) < 0.01


def test_predict_longer_text(client):
    resp = client.post(
        "/predict",
        json={"text": "Great match today, both teams played really well"},
    )
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data["prediction"] in [
        "age", "ethnicity", "gender", "not_cyberbullying",
        "other_cyberbullying", "religion"
    ]


# ---------- /predict — error cases ----------
def test_predict_missing_json(client):
    resp = client.post("/predict", data="not json")
    assert resp.status_code == 400


def test_predict_missing_text_field(client):
    resp = client.post("/predict", json={"foo": "bar"})
    assert resp.status_code == 400
    assert "Missing" in json.loads(resp.data)["error"]


def test_predict_empty_text(client):
    resp = client.post("/predict", json={"text": "   "})
    assert resp.status_code == 400
    assert "empty" in json.loads(resp.data)["error"].lower()


def test_predict_non_string(client):
    resp = client.post("/predict", json={"text": 12345})
    assert resp.status_code == 400


def test_predict_too_long(client):
    long_text = "a" * 6000
    resp = client.post("/predict", json={"text": long_text})
    assert resp.status_code == 400
    assert "too long" in json.loads(resp.data)["error"].lower()


def test_predict_only_url(client):
    """URL gets stripped by cleaning — should error gracefully, not crash."""
    resp = client.post("/predict", json={"text": "https://example.com"})
    assert resp.status_code == 400
    assert "meaningful" in json.loads(resp.data)["error"].lower()


# ---------- /predict — response shape ----------
def test_predict_response_shape(client):
    resp = client.post("/predict", json={"text": "I hate you so much"})
    data = json.loads(resp.data)
    expected_keys = {
        "prediction", "confidence", "all_probabilities",
        "cleaned_text", "input_length"
    }
    assert expected_keys.issubset(data.keys())