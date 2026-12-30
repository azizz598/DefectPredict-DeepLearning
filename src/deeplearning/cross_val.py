"""Validation croisée StratifiedKFold (5 folds) sans fuite de données sur X_train.

Chaque fold ajuste indépendamment :
1. Le préprocesseur (`build_dl_preprocessor()`).
2. Les poids de classe équilibrés.
3. L'Autoencoder (pour l'approche Autoencoder + MLP).
4. Les classifieurs `DefectMLP (CrossEntropy)`, `DefectMLP (FocalLoss)` et `AEClassifier (FocalLoss)`.

`X_test` n'est jamais utilisé pendant la validation croisée.
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

from src.deeplearning.config import (
    AE_CLASSIFIER_CONFIG,
    CV_CONFIG,
    DL_REPORTS_DIR,
    FAULT_CLASSES,
    MLP_CONFIG,
)
from src.deeplearning.data import (
    build_dl_preprocessor,
    encode_labels,
    load_train_test_dataframes,
)
from src.deeplearning.models import (
    AEClassifier,
    DefectAutoencoder,
    DefectMLP,
    FocalLoss,
)
from src.deeplearning.utils import (
    build_class_weights,
    compute_classification_metrics,
    log_mlflow_run_safe,
    set_seed,
    train_autoencoder_model,
    train_classifier_model,
)


def _aggregate_fold_metrics(fold_metrics: list[dict]) -> dict:
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "balanced_accuracy"]
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(m[k]) for m in fold_metrics]
        summary[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
        }
    return summary


def run_stratified_cv(n_splits: int | None = None) -> dict:
    """Exécute la validation croisée stratifiée à 5 folds sur `X_train`."""
    DL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_df, y_train_s, _, _ = load_train_test_dataframes()
    y_train_np = encode_labels(y_train_s)

    k_folds = n_splits or CV_CONFIG["n_splits"]
    skf = StratifiedKFold(
        n_splits=k_folds,
        shuffle=CV_CONFIG["shuffle"],
        random_state=CV_CONFIG["random_state"],
    )

    results_by_model: dict[str, list[dict]] = {
        "MLP_CrossEntropy": [],
        "MLP_FocalLoss": [],
        "AE_MLP_FocalLoss": [],
    }

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train_df, y_train_np), start=1):
        seed = MLP_CONFIG["seed"] + fold_idx
        set_seed(seed)

        X_tr_df = X_train_df.iloc[tr_idx]
        X_va_df = X_train_df.iloc[va_idx]
        y_tr = y_train_np[tr_idx]
        y_va = y_train_np[va_idx]

        # Préprocesseur ajusté uniquement sur le fold d'entraînement
        prep = build_dl_preprocessor()
        X_tr_np = prep.fit_transform(X_tr_df).astype(np.float32)
        X_va_np = prep.transform(X_va_df).astype(np.float32)
        weights = build_class_weights(y_tr, device)

        # 1. MLP CrossEntropy
        mlp_ce = DefectMLP(
            in_features=X_tr_np.shape[1],
            num_classes=len(FAULT_CLASSES),
            hidden_dims=MLP_CONFIG["hidden_dims"],
            dropout=MLP_CONFIG["dropout"],
        ).to(device)
        _, _, preds_ce, _ = train_classifier_model(
            model=mlp_ce,
            x_train_np=X_tr_np,
            y_train_np=y_tr,
            x_eval_np=X_va_np,
            y_eval_np=y_va,
            criterion=nn.CrossEntropyLoss(weight=weights),
            epochs=MLP_CONFIG["epochs"],
            batch_size=MLP_CONFIG["batch_size"],
            lr=MLP_CONFIG["lr"],
            weight_decay=MLP_CONFIG["weight_decay"],
            device=device,
        )
        results_by_model["MLP_CrossEntropy"].append(
            compute_classification_metrics(y_va, preds_ce, f"MLP_CE_fold{fold_idx}")
        )

        # 2. MLP FocalLoss
        set_seed(seed)
        mlp_fl = DefectMLP(
            in_features=X_tr_np.shape[1],
            num_classes=len(FAULT_CLASSES),
            hidden_dims=MLP_CONFIG["hidden_dims"],
            dropout=MLP_CONFIG["dropout"],
        ).to(device)
        _, _, preds_fl, _ = train_classifier_model(
            model=mlp_fl,
            x_train_np=X_tr_np,
            y_train_np=y_tr,
            x_eval_np=X_va_np,
            y_eval_np=y_va,
            criterion=FocalLoss(alpha=weights, gamma=MLP_CONFIG["focal_gamma"]),
            epochs=MLP_CONFIG["epochs"],
            batch_size=MLP_CONFIG["batch_size"],
            lr=MLP_CONFIG["lr"],
            weight_decay=MLP_CONFIG["weight_decay"],
            device=device,
        )
        results_by_model["MLP_FocalLoss"].append(
            compute_classification_metrics(y_va, preds_fl, f"MLP_Focal_fold{fold_idx}")
        )

        # 3. Autoencoder + MLP (Autoencoder ajusté uniquement sur X_tr_np du fold)
        set_seed(seed)
        ae = DefectAutoencoder(
            in_features=X_tr_np.shape[1],
            hidden_dim=AE_CLASSIFIER_CONFIG["hidden_dim"],
            latent_dim=AE_CLASSIFIER_CONFIG["latent_dim"],
            dropout=0.10,
        ).to(device)
        train_autoencoder_model(
            model=ae,
            x_train_np=X_tr_np,
            epochs=AE_CLASSIFIER_CONFIG["ae_epochs"],
            batch_size=AE_CLASSIFIER_CONFIG["batch_size"],
            lr=AE_CLASSIFIER_CONFIG["lr"],
            device=device,
        )
        ae_cls = AEClassifier(
            autoencoder=ae,
            in_features=X_tr_np.shape[1],
            hidden_dim=AE_CLASSIFIER_CONFIG["hidden_dim"],
            latent_dim=AE_CLASSIFIER_CONFIG["latent_dim"],
            classifier_dims=AE_CLASSIFIER_CONFIG["classifier_dims"],
            num_classes=len(FAULT_CLASSES),
            dropout=AE_CLASSIFIER_CONFIG["dropout"],
            freeze_encoder=AE_CLASSIFIER_CONFIG["freeze_encoder"],
        ).to(device)
        _, _, preds_ae, _ = train_classifier_model(
            model=ae_cls,
            x_train_np=X_tr_np,
            y_train_np=y_tr,
            x_eval_np=X_va_np,
            y_eval_np=y_va,
            criterion=FocalLoss(alpha=weights, gamma=AE_CLASSIFIER_CONFIG["focal_gamma"]),
            epochs=AE_CLASSIFIER_CONFIG["cls_epochs"],
            batch_size=AE_CLASSIFIER_CONFIG["batch_size"],
            lr=AE_CLASSIFIER_CONFIG["lr"],
            weight_decay=AE_CLASSIFIER_CONFIG["weight_decay"],
            device=device,
        )
        results_by_model["AE_MLP_FocalLoss"].append(
            compute_classification_metrics(y_va, preds_ae, f"AE_MLP_fold{fold_idx}")
        )

    summary = {
        "n_splits": k_folds,
        "train_samples": int(len(X_train_df)),
        "models": {
            name: {
                "summary": _aggregate_fold_metrics(folds),
                "folds": [
                    {
                        k: v
                        for k, v in f.items()
                        if k not in ("per_class_report", "confusion_matrix")
                    }
                    for f in folds
                ],
            }
            for name, folds in results_by_model.items()
        },
    }

    out_path = DL_REPORTS_DIR / "cv_5fold_results.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, info in summary["models"].items():
        log_mlflow_run_safe(
            run_name=f"CV5Fold_{name}",
            params={"n_splits": k_folds, "model": name},
            metrics={
                f"cv_{metric}_mean": vals["mean"]
                for metric, vals in info["summary"].items()
            },
            artifacts=[out_path],
        )

    print(json.dumps({m: d["summary"] for m, d in summary["models"].items()}, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_stratified_cv()
