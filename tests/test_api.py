import json
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.schemas import FEATURES

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_variable_manquante():
    assert client.post("/predict", json={}).status_code == 422


def test_predict_mauvais_type():
    data = {name: 1.0 for name in FEATURES}
    data["X_Minimum"] = "abc"
    assert client.post("/predict", json=data).status_code == 422




def test_predict_exemple_de_hadil():
    with open("models/best_model/sample_io.json", encoding="utf-8") as f:
        sample = json.load(f)
    response = client.post("/predict", json=sample["input_features"])
    assert response.status_code == 200
    expected = sample["expected_model_output"]["predicted_label"]
    assert response.json()["predicted_label"] == expected


def test_variables_identiques_aux_donnees():
    with open("data/processed/X_train.csv", encoding="utf-8") as f:
        columns = f.readline().strip().split(",")
    assert columns == FEATURES
    

def test_metrics():
    client.get("/health")
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "defectpredict_api_requests_total" in response.text