"""Entraînement du modèle hybride Autoencoder + MLP (AEClassifier).

Étapes (toutes sur `X_train` seul, voir `training.py`) :
1. Pré-entraînement non supervisé de `DefectAutoencoder`.
2. Entraînement de la tête de classification (Focal Loss pondérée), avec un nombre
   d'époques choisi sur une validation interne.
3. Évaluation unique du modèle terminé sur `X_test` et sauvegarde du checkpoint
   `models/deeplearning/ae_classifier_best.pt`.
"""

from __future__ import annotations

import json

from src.deeplearning.config import AE_CLASSIFIER_CONFIG, DL_MODELS_DIR, DL_REPORTS_DIR
from src.deeplearning.data import encode_labels, load_train_test_dataframes
from src.deeplearning.training import CANDIDATES, fit_classifier, save_checkpoint
from src.deeplearning.utils import compute_classification_metrics, log_mlflow_run_safe

CANDIDATE = "ae_mlp_focal_balanced"


def run_ae_classifier_experiment(freeze_encoder: bool | None = None) -> dict:
    """Entraîne et évalue l'approche Autoencoder + MLP."""
    DL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    freeze = AE_CLASSIFIER_CONFIG["freeze_encoder"] if freeze_encoder is None else freeze_encoder

    X_train, y_train_s, X_test, y_test_s = load_train_test_dataframes()
    result = fit_classifier(
        CANDIDATE,
        X_train,
        encode_labels(y_train_s),
        seed=AE_CLASSIFIER_CONFIG["seed"],
        freeze_encoder=freeze,
    )

    metrics = compute_classification_metrics(
        encode_labels(y_test_s), result.predict(X_test), CANDIDATES[CANDIDATE]["label"]
    )
    metrics["best_epoch"] = result.best_epoch
    metrics["inner_val_f1_macro"] = result.inner_val_f1
    metrics["ae_final_train_mse"] = result.ae_final_train_mse
    metrics["freeze_encoder"] = freeze

    save_checkpoint(DL_MODELS_DIR / "ae_classifier_best.pt", CANDIDATE, result, metrics)

    report_path = DL_REPORTS_DIR / "ae_classifier_results.json"
    report_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )

    log_mlflow_run_safe(
        run_name="AEClassifier_FocalLoss",
        params={**AE_CLASSIFIER_CONFIG, "freeze_encoder": freeze, "best_epoch": result.best_epoch},
        metrics={
            "test_accuracy": metrics["accuracy"],
            "test_precision_macro": metrics["precision_macro"],
            "test_recall_macro": metrics["recall_macro"],
            "test_f1_macro": metrics["f1_macro"],
            "ae_final_train_mse": metrics["ae_final_train_mse"],
        },
        artifacts=[report_path],
    )

    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class_report"}, indent=2, ensure_ascii=False))
    return metrics


if __name__ == "__main__":
    run_ae_classifier_experiment()
