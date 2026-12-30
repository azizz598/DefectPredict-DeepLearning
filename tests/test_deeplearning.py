"""Tests unitaires pour le module Deep Learning (DefectPredict-DL)."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.deeplearning.config import FAULT_CLASSES, FEATURE_COLUMNS
from src.deeplearning.data import build_dl_preprocessor
from src.deeplearning.models import (
    AEClassifier,
    DefectAutoencoder,
    DefectMLP,
    FocalLoss,
)


def _synthetic_dataframe(n_rows: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = rng.normal(loc=10.0, scale=2.0, size=(n_rows, len(FEATURE_COLUMNS)))
    df = pd.DataFrame(data, columns=FEATURE_COLUMNS)
    df["TypeOfSteel_A300"] = rng.integers(0, 2, size=n_rows)
    df["TypeOfSteel_A400"] = 1 - df["TypeOfSteel_A300"]
    return df


def test_defect_mlp_forward_shape():
    model = DefectMLP(in_features=27, num_classes=len(FAULT_CLASSES))
    x = torch.randn(8, 27)
    logits = model(x)
    assert logits.shape == (8, len(FAULT_CLASSES))


def test_defect_autoencoder_shapes():
    ae = DefectAutoencoder(in_features=27, hidden_dim=20, latent_dim=8)
    x = torch.randn(8, 27)
    z = ae.encode(x)
    recon = ae(x)
    assert z.shape == (8, 8)
    assert recon.shape == (8, 27)


def test_ae_classifier_forward_and_freeze():
    ae = DefectAutoencoder(in_features=27, hidden_dim=20, latent_dim=8)
    clf = AEClassifier(autoencoder=ae, in_features=27, latent_dim=8, freeze_encoder=True)
    for p in clf.autoencoder.encoder.parameters():
        assert p.requires_grad is False
    x = torch.randn(8, 27)
    logits = clf(x)
    assert logits.shape == (8, len(FAULT_CLASSES))


def test_focal_loss_scalar_and_positive():
    criterion = FocalLoss(gamma=2.0)
    logits = torch.randn(10, len(FAULT_CLASSES), requires_grad=True)
    targets = torch.randint(0, len(FAULT_CLASSES), (10,))
    loss = criterion(logits, targets)
    assert loss.ndim == 0
    assert float(loss.item()) >= 0.0
    loss.backward()


def test_preprocessor_no_leakage_and_output_shape():
    df_train = _synthetic_dataframe(30)
    df_test = _synthetic_dataframe(10)
    prep = build_dl_preprocessor()
    x_tr = prep.fit_transform(df_train)
    x_te = prep.transform(df_test)
    assert x_tr.shape == (30, 27)
    assert x_te.shape == (10, 27)
    assert not np.isnan(x_tr).any()
    assert not np.isnan(x_te).any()


# --- Évaluation honnête : aucune donnée d'évaluation dans les choix ---


@pytest.fixture
def fast_config(monkeypatch):
    from src.deeplearning import training

    monkeypatch.setitem(training.MLP_CONFIG, "epochs", 2)
    monkeypatch.setitem(training.AE_CLASSIFIER_CONFIG, "cls_epochs", 2)
    monkeypatch.setitem(training.AE_CLASSIFIER_CONFIG, "ae_epochs", 1)


def _fake_split(n_train: int = 210, n_test: int = 70):
    """Données factices, réservées aux tests du code (jamais aux résultats)."""
    n = n_train + n_test
    X = _synthetic_dataframe(n)
    y = pd.Series([FAULT_CLASSES[i % len(FAULT_CLASSES)] for i in range(n)])
    return (
        X.iloc[:n_train].reset_index(drop=True), y.iloc[:n_train].reset_index(drop=True),
        X.iloc[n_train:].reset_index(drop=True), y.iloc[n_train:].reset_index(drop=True),
    )


def _spy_fit(monkeypatch, module):
    """Enregistre les lignes reçues par chaque entraînement du module."""
    seen = []
    original = module.fit_classifier

    def spy(candidate, X_train, y_train, **kwargs):
        seen.append(X_train.copy())
        return original(candidate, X_train, y_train, **kwargs)

    monkeypatch.setattr(module, "fit_classifier", spy)
    return seen


def test_inner_validation_is_disjoint_and_stratified():
    from src.deeplearning.training import split_inner_validation

    y = np.repeat(np.arange(7), 40)
    fit_idx, val_idx = split_inner_validation(y, seed=42)
    assert not set(fit_idx) & set(val_idx)
    assert len(fit_idx) + len(val_idx) == len(y)
    assert set(np.bincount(y[val_idx])) == {6}


@pytest.mark.parametrize("candidate", ["mlp_ce", "mlp_focal_sqrt", "ae_mlp_focal_balanced"])
def test_fit_classifier_is_reproducible(fast_config, candidate):
    from src.deeplearning.data import encode_labels
    from src.deeplearning.training import fit_classifier

    X_train, y_train, X_test, _ = _fake_split()
    runs = [fit_classifier(candidate, X_train, encode_labels(y_train), seed=1) for _ in range(2)]
    assert 1 <= runs[0].best_epoch <= 2
    assert runs[0].best_epoch == runs[1].best_epoch
    assert np.array_equal(runs[0].predict(X_test), runs[1].predict(X_test))


def test_cross_validation_never_trains_on_scored_fold(fast_config, monkeypatch, tmp_path):
    from src.deeplearning import cross_val

    X_train, y_train, X_test, y_test = _fake_split()
    monkeypatch.setattr(cross_val, "load_train_test_dataframes", lambda: (X_train, y_train, X_test, y_test))
    monkeypatch.setattr(cross_val, "CV_RESULTS_PATH", tmp_path / "cv.json")
    monkeypatch.setattr(cross_val, "log_mlflow_run_safe", lambda **kwargs: False)
    monkeypatch.setattr(cross_val, "CV_SEEDS", [42])
    seen = _spy_fit(monkeypatch, cross_val)

    report = cross_val.run_stratified_cv(jobs=1)

    assert len(seen) == 5 * len(cross_val.CANDIDATES)
    train_ids = [set(df.index) for df in seen[:5]]
    scored_ids = [set(X_train.index) - ids for ids in train_ids]
    # Chaque ligne est notée exactement une fois, par un modèle qui ne l'a pas vue
    assert sorted(i for ids in scored_ids for i in ids) == list(X_train.index)
    assert set(report["models"]) == set(cross_val.CANDIDATES)


def test_comparison_trains_on_train_only_and_selects_by_cv(fast_config, monkeypatch, tmp_path):
    from src.deeplearning import compare_models

    X_train, y_train, X_test, y_test = _fake_split()
    # `mlp_ce` gagne en validation croisée : il doit être retenu quel que soit son score de test
    cv = {"models": {
        name: {"summary": {"f1_macro": {"mean": 0.9 if name == "mlp_ce" else 0.1, "std": 0.0}}}
        for name in compare_models.CANDIDATES
    }}
    monkeypatch.setattr(compare_models, "load_train_test_dataframes", lambda: (X_train, y_train, X_test, y_test))
    monkeypatch.setattr(compare_models, "load_or_run_cv", lambda: cv)
    monkeypatch.setattr(compare_models, "log_mlflow_run_safe", lambda **kwargs: False)
    monkeypatch.setattr(compare_models, "DL_REPORTS_DIR", tmp_path)
    monkeypatch.setattr(compare_models, "DL_MODELS_DIR", tmp_path)
    seen = _spy_fit(monkeypatch, compare_models)

    report = compare_models.run_model_comparison()

    assert len(seen) == len(compare_models.CANDIDATES)
    assert all(df.equals(X_train) for df in seen)
    assert report["best_candidate"] == "mlp_ce"
    ckpt = torch.load(tmp_path / "best_dl_model.pt", weights_only=True)
    assert ckpt["candidate"] == "mlp_ce" and ckpt["model_kind"] == "mlp"


def test_tuned_candidate_matches_search_report():
    """Le réglage recopié dans CANDIDATES est bien le gagnant de la recherche."""
    import json

    from src.deeplearning.config import DL_REPORTS_DIR
    from src.deeplearning.training import CANDIDATES
    from src.deeplearning.tune_mlp import describe

    report = json.loads((DL_REPORTS_DIR / "mlp_tuning_results.json").read_text(encoding="utf-8"))
    finalists = report["finalists"]
    assert report["best_config"] == max(finalists, key=lambda n: finalists[n]["f1_macro_mean"])
    assert describe(CANDIDATES["mlp_tuned"]) == report["best_settings"]


def test_predict_dl_rebuilds_saved_architecture():
    """`/predict-dl` doit charger un réseau dont l'architecture n'est pas celle par défaut."""
    import json

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.api.main import app
    from src.deeplearning.config import DATA_PROCESSED_DIR

    if not (DATA_PROCESSED_DIR / "X_train.csv").exists():
        pytest.skip("Données absentes : lancer `dvc repro`")
    with open("models/best_model/sample_io.json", encoding="utf-8") as f:
        sample = json.load(f)
    response = TestClient(app).post("/predict-dl", json=sample["input_features"])
    assert response.status_code == 200
    assert abs(sum(response.json()["probabilities"].values()) - 1) < 1e-4
