"""Entraînement du modèle hybride Autoencoder + MLP (AEClassifier).

Étapes :
1. Préprocesseur ajusté uniquement sur `X_train`.
2. Pré-entraînement non supervisé de `DefectAutoencoder` sur `X_train`.
3. Entraînement de la tête de classification `AEClassifier` (avec Focal Loss pondérée).
4. Évaluation sur `X_test` et sauvegarde du checkpoint `models/deeplearning/ae_classifier_best.pt`.
"""

from __future__ import annotations

import json

import torch

from src.deeplearning.config import (
    AE_CLASSIFIER_CONFIG,
    DL_MODELS_DIR,
    DL_REPORTS_DIR,
    FAULT_CLASSES,
)
from src.deeplearning.data import (
    build_dl_preprocessor,
    encode_labels,
    load_train_test_dataframes,
)
from src.deeplearning.models import AEClassifier, DefectAutoencoder, FocalLoss
from src.deeplearning.utils import (
    build_class_weights,
    compute_classification_metrics,
    log_mlflow_run_safe,
    set_seed,
    train_autoencoder_model,
    train_classifier_model,
)


def run_ae_classifier_experiment(freeze_encoder: bool | None = None) -> dict:
    """Entraîne et évalue l'approche Autoencoder + MLP."""
    set_seed(AE_CLASSIFIER_CONFIG["seed"])
    DL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_df, y_train_s, X_test_df, y_test_s = load_train_test_dataframes()
    y_train_np = encode_labels(y_train_s)
    y_test_np = encode_labels(y_test_s)

    prep = build_dl_preprocessor()
    X_train_np = prep.fit_transform(X_train_df).astype("float32")
    X_test_np = prep.transform(X_test_df).astype("float32")

    # 1. Pré-entraînement de l'Autoencoder sur X_train uniquement
    autoencoder = DefectAutoencoder(
        in_features=X_train_np.shape[1],
        hidden_dim=AE_CLASSIFIER_CONFIG["hidden_dim"],
        latent_dim=AE_CLASSIFIER_CONFIG["latent_dim"],
        dropout=0.10,
    ).to(device)
    ae_losses = train_autoencoder_model(
        model=autoencoder,
        x_train_np=X_train_np,
        epochs=AE_CLASSIFIER_CONFIG["ae_epochs"],
        batch_size=AE_CLASSIFIER_CONFIG["batch_size"],
        lr=AE_CLASSIFIER_CONFIG["lr"],
        device=device,
    )

    # 2. Classification à partir de l'espace latent
    freeze = (
        AE_CLASSIFIER_CONFIG["freeze_encoder"]
        if freeze_encoder is None
        else freeze_encoder
    )
    ae_cls = AEClassifier(
        autoencoder=autoencoder,
        in_features=X_train_np.shape[1],
        hidden_dim=AE_CLASSIFIER_CONFIG["hidden_dim"],
        latent_dim=AE_CLASSIFIER_CONFIG["latent_dim"],
        classifier_dims=AE_CLASSIFIER_CONFIG["classifier_dims"],
        num_classes=len(FAULT_CLASSES),
        dropout=AE_CLASSIFIER_CONFIG["dropout"],
        freeze_encoder=freeze,
    ).to(device)

    class_weights = build_class_weights(y_train_np, device)
    criterion = FocalLoss(alpha=class_weights, gamma=AE_CLASSIFIER_CONFIG["focal_gamma"])

    _, _, best_preds, best_state = train_classifier_model(
        model=ae_cls,
        x_train_np=X_train_np,
        y_train_np=y_train_np,
        x_eval_np=X_test_np,
        y_eval_np=y_test_np,
        criterion=criterion,
        epochs=AE_CLASSIFIER_CONFIG["cls_epochs"],
        batch_size=AE_CLASSIFIER_CONFIG["batch_size"],
        lr=AE_CLASSIFIER_CONFIG["lr"],
        weight_decay=AE_CLASSIFIER_CONFIG["weight_decay"],
        device=device,
    )

    metrics = compute_classification_metrics(
        y_test_np, best_preds, model_name="Autoencoder + MLP (FocalLoss)"
    )
    metrics["ae_final_train_mse"] = round(float(ae_losses[-1]), 4)
    metrics["freeze_encoder"] = freeze

    ckpt_path = DL_MODELS_DIR / "ae_classifier_best.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "config": {**AE_CLASSIFIER_CONFIG, "freeze_encoder": freeze},
            "classes": FAULT_CLASSES,
            "metrics": metrics,
        },
        ckpt_path,
    )

    report_path = DL_REPORTS_DIR / "ae_classifier_results.json"
    report_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    log_mlflow_run_safe(
        run_name="AEClassifier_FocalLoss",
        params={**AE_CLASSIFIER_CONFIG, "freeze_encoder": freeze},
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
