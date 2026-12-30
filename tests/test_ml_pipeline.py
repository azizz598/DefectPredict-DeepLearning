"""
Tests automatises de la partie Machine Learning & Tracking (Hadil Mansour).
Compatibles avec un runner CI (les tests MLflow locaux sont ignores si mlruns/mlflow.db est absent).
"""

import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import compute_metrics
from src.models.data_loader import (
    decode_labels,
    encode_labels,
    get_preprocessor,
    load_data,
)

ROOT = Path(__file__).resolve().parents[1]
BEST_DIR = ROOT / "models" / "best_model"
MLFLOW_DB = ROOT / "mlruns" / "mlflow.db"


def test_load_data_and_label_encoding():
    X_train, X_test, y_train, y_test, class_order = load_data()
    assert X_train.shape == (1552, 27)
    assert X_test.shape == (389, 27)
    assert list(X_train.columns) == list(X_test.columns)
    assert len(class_order) == 7
    assert "K_Scatch" in class_order
    assert X_train.isna().sum().sum() == 0
    assert X_test.isna().sum().sum() == 0

    enc = encode_labels(y_train, class_order)
    assert enc.min() == 0 and enc.max() == 6
    assert np.array_equal(decode_labels(enc, class_order), y_train.to_numpy())


def test_preprocessor_no_data_leakage():
    X_train, X_test, _, _, _ = load_data()
    prep = get_preprocessor(scale=True)
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)

    assert X_train_t.shape == X_train.shape
    assert X_test_t.shape == X_test.shape
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()

    # Les 25 variables continues sont centrees/reduites sur Train seul
    assert np.allclose(X_train_t[:, :25].mean(axis=0), 0.0, atol=1e-10)
    assert np.allclose(X_train_t[:, :25].std(axis=0), 1.0, atol=1e-10)
    # Le test n'est pas force a une moyenne nulle (pas de fuite)
    assert float(np.abs(X_test_t[:, :25].mean(axis=0)).max()) > 1e-3


def test_training_and_metrics_computation():
    X_train, X_test, y_train, y_test, class_order = load_data()
    y_train_enc = encode_labels(y_train, class_order)
    y_test_enc = encode_labels(y_test, class_order)

    pipe = Pipeline([
        ("prep", get_preprocessor(scale=True)),
        ("model", DummyClassifier(strategy="most_frequent")),
    ])
    pipe.fit(X_train, y_train_enc)
    y_pred = pipe.predict(X_test)
    metrics = compute_metrics(y_test_enc, y_pred, class_order)

    expected_keys = {
        "accuracy",
        "precision_macro",
        "precision_weighted",
        "recall_macro",
        "recall_weighted",
        "f1_macro",
        "f1_weighted",
        "balanced_accuracy",
    }
    assert set(metrics.keys()) == expected_keys
    assert all(0.0 <= v <= 1.0 for v in metrics.values())

    perfect = compute_metrics(y_test_enc, y_test_enc, class_order)
    assert all(abs(v - 1.0) < 1e-12 for v in perfect.values())


def test_best_model_artifacts_and_sample_io():
    model_path = BEST_DIR / "model.joblib"
    metadata_path = BEST_DIR / "metadata.json"
    sample_path = BEST_DIR / "sample_io.json"

    assert model_path.exists()
    assert metadata_path.exists()
    assert sample_path.exists()

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sample_io = json.loads(sample_path.read_text(encoding="utf-8"))

    X_train, X_test, _, _, class_order = load_data()
    assert metadata["feature_names"] == list(X_train.columns)
    assert metadata["class_order"] == class_order
    assert metadata["custom_code_required_for_loading"] is False
    assert metadata["target_name"] == "Fault_Type"

    # Rechargement autonome et verification de prediction sur l'exemple FastAPI
    model = joblib.load(model_path)
    sample_df = pd.DataFrame([sample_io["input_features"]])[metadata["feature_names"]]
    pred_idx = int(model.predict(sample_df)[0])
    pred_probs = model.predict_proba(sample_df)[0]

    assert pred_idx == sample_io["expected_model_output"]["predicted_index"]
    assert class_order[pred_idx] == sample_io["expected_model_output"]["predicted_label"]
    assert abs(float(pred_probs.sum()) - 1.0) < 1e-5
    for cls, prob in zip(class_order, pred_probs):
        assert abs(float(prob) - sample_io["expected_model_output"]["probabilities"][cls]) < 1e-5

    # Verification sur tout X_test
    all_preds = model.predict(X_test)
    assert all_preds.shape == (len(X_test),)
    assert set(np.unique(all_preds)).issubset(set(range(len(class_order))))


def test_monitoring_reference_contract():
    mon_path = BEST_DIR / "monitoring_reference.json"
    assert mon_path.exists()
    mon = json.loads(mon_path.read_text(encoding="utf-8"))

    X_train, _, _, _, class_order = load_data()
    assert mon["class_order"] == class_order
    assert mon["n_features"] == 27
    assert set(mon["feature_reference_stats_train"].keys()) == set(X_train.columns)
    for col in X_train.columns:
        stats = mon["feature_reference_stats_train"][col]
        assert {"mean", "std", "min", "q25", "median", "q75", "max"}.issubset(stats.keys())


@pytest.mark.skipif(not MLFLOW_DB.exists(), reason="Base MLflow locale absente (ex: runner CI)")
def test_mlflow_tracking_and_registry():
    tracking_uri = f"sqlite:///{MLFLOW_DB.resolve().as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)

    exp = mlflow.get_experiment_by_name("DefectPredict")
    if exp is None:
        # La base peut ne contenir que les runs Deep Learning (experience distincte)
        pytest.skip("Experiences ML 'DefectPredict' non lancees sur cette machine")

    runs = mlflow.search_runs(experiment_names=["DefectPredict"])
    assert len(runs) >= 10, f"Attendu >= 10 runs MLflow, trouve {len(runs)}."

    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions("name='DefectPredict_BestModel'")
    assert len(versions) >= 1, "Modele 'DefectPredict_BestModel' absent du Model Registry."