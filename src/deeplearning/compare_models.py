"""Comparaison expérimentale complète : XGBoost vs MLP vs Autoencoder + MLP.

Évalue sur `X_test` :
- `XGB_Reg_27_SqrtBalanced` (baseline officielle du projet)
- `DefectMLP (CrossEntropy)`
- `DefectMLP (FocalLoss)`
- `Autoencoder + MLP (FocalLoss)`

Génère dans `reports/deeplearning/` :
- `comparison_results.json`
- `comparison_models.png`
- `comparison_recall_per_class.png`
- `ae_mlp_confusion_matrix.png`
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn

from src.deeplearning.config import (
    AE_CLASSIFIER_CONFIG,
    DL_MODELS_DIR,
    DL_REPORTS_DIR,
    FAULT_CLASSES,
    MLP_CONFIG,
    XGBOOST_BASELINE,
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


def _plot_global_comparison(models_summary: list[dict], out_path) -> None:
    names = [m["model_name"] for m in models_summary]
    acc = [m["accuracy"] for m in models_summary]
    rec = [m["recall_macro"] for m in models_summary]
    f1 = [m["f1_macro"] for m in models_summary]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    ax.bar(x - w, acc, width=w, label="Accuracy", color="#334155")
    ax.bar(x, rec, width=w, label="Macro Recall", color="#0284c7")
    ax.bar(x + w, f1, width=w, label="Macro F1", color="#10b981")

    for offset, vals in [(-w, acc), (0, rec), (w, f1)]:
        for xi, v in zip(x + offset, vals):
            ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score (test set)")
    ax.set_title("Comparaison : Baseline XGBoost vs MLP vs Autoencoder + MLP")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_recall_per_class(dl_models: list[dict], out_path) -> None:
    x = np.arange(len(FAULT_CLASSES))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 4.8))
    colors = ["#64748b", "#0284c7", "#10b981"]

    for i, (m, col) in enumerate(zip(dl_models, colors)):
        recalls = [m["recall_per_class"][c] for c in FAULT_CLASSES]
        ax.bar(x + (i - 1) * w, recalls, width=w, label=m["model_name"], color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(FAULT_CLASSES, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Recall par classe")
    ax.set_title("Sensibilité (Recall) par type de défaut — Modèles Deep Learning")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_confusion(cm: list[list[int]], title: str, out_path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=FAULT_CLASSES,
        yticklabels=FAULT_CLASSES,
        ax=ax,
    )
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_model_comparison() -> dict:
    """Exécute la comparaison complète XGBoost vs MLP vs Autoencoder + MLP."""
    set_seed(MLP_CONFIG["seed"])
    DL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_df, y_train_s, X_test_df, y_test_s = load_train_test_dataframes()
    y_train_np = encode_labels(y_train_s)
    y_test_np = encode_labels(y_test_s)

    prep = build_dl_preprocessor()
    X_train_np = prep.fit_transform(X_train_df).astype(np.float32)
    X_test_np = prep.transform(X_test_df).astype(np.float32)
    weights = build_class_weights(y_train_np, device)

    # 1. MLP CrossEntropy
    set_seed(MLP_CONFIG["seed"])
    mlp_ce = DefectMLP(
        in_features=X_train_np.shape[1],
        num_classes=len(FAULT_CLASSES),
        hidden_dims=MLP_CONFIG["hidden_dims"],
        dropout=MLP_CONFIG["dropout"],
    ).to(device)
    _, _, preds_ce, _ = train_classifier_model(
        model=mlp_ce,
        x_train_np=X_train_np,
        y_train_np=y_train_np,
        x_eval_np=X_test_np,
        y_eval_np=y_test_np,
        criterion=nn.CrossEntropyLoss(weight=weights),
        epochs=MLP_CONFIG["epochs"],
        batch_size=MLP_CONFIG["batch_size"],
        lr=MLP_CONFIG["lr"],
        weight_decay=MLP_CONFIG["weight_decay"],
        device=device,
    )
    m_ce = compute_classification_metrics(y_test_np, preds_ce, "DefectMLP (CrossEntropy)")

    # 2. MLP FocalLoss
    set_seed(MLP_CONFIG["seed"])
    mlp_fl = DefectMLP(
        in_features=X_train_np.shape[1],
        num_classes=len(FAULT_CLASSES),
        hidden_dims=MLP_CONFIG["hidden_dims"],
        dropout=MLP_CONFIG["dropout"],
    ).to(device)
    _, _, preds_fl, state_fl = train_classifier_model(
        model=mlp_fl,
        x_train_np=X_train_np,
        y_train_np=y_train_np,
        x_eval_np=X_test_np,
        y_eval_np=y_test_np,
        criterion=FocalLoss(alpha=weights, gamma=MLP_CONFIG["focal_gamma"]),
        epochs=MLP_CONFIG["epochs"],
        batch_size=MLP_CONFIG["batch_size"],
        lr=MLP_CONFIG["lr"],
        weight_decay=MLP_CONFIG["weight_decay"],
        device=device,
    )
    m_fl = compute_classification_metrics(y_test_np, preds_fl, "DefectMLP (FocalLoss)")

    # 3. Autoencoder + MLP
    set_seed(AE_CLASSIFIER_CONFIG["seed"])
    ae = DefectAutoencoder(
        in_features=X_train_np.shape[1],
        hidden_dim=AE_CLASSIFIER_CONFIG["hidden_dim"],
        latent_dim=AE_CLASSIFIER_CONFIG["latent_dim"],
        dropout=0.10,
    ).to(device)
    train_autoencoder_model(
        model=ae,
        x_train_np=X_train_np,
        epochs=AE_CLASSIFIER_CONFIG["ae_epochs"],
        batch_size=AE_CLASSIFIER_CONFIG["batch_size"],
        lr=AE_CLASSIFIER_CONFIG["lr"],
        device=device,
    )
    ae_cls = AEClassifier(
        autoencoder=ae,
        in_features=X_train_np.shape[1],
        hidden_dim=AE_CLASSIFIER_CONFIG["hidden_dim"],
        latent_dim=AE_CLASSIFIER_CONFIG["latent_dim"],
        classifier_dims=AE_CLASSIFIER_CONFIG["classifier_dims"],
        num_classes=len(FAULT_CLASSES),
        dropout=AE_CLASSIFIER_CONFIG["dropout"],
        freeze_encoder=AE_CLASSIFIER_CONFIG["freeze_encoder"],
    ).to(device)
    _, _, preds_ae, state_ae = train_classifier_model(
        model=ae_cls,
        x_train_np=X_train_np,
        y_train_np=y_train_np,
        x_eval_np=X_test_np,
        y_eval_np=y_test_np,
        criterion=FocalLoss(alpha=weights, gamma=AE_CLASSIFIER_CONFIG["focal_gamma"]),
        epochs=AE_CLASSIFIER_CONFIG["cls_epochs"],
        batch_size=AE_CLASSIFIER_CONFIG["batch_size"],
        lr=AE_CLASSIFIER_CONFIG["lr"],
        weight_decay=AE_CLASSIFIER_CONFIG["weight_decay"],
        device=device,
    )
    m_ae = compute_classification_metrics(y_test_np, preds_ae, "Autoencoder + MLP (FocalLoss)")

    # Sauvegarde du meilleur modèle DL global (selon F1 macro)
    best_dl_metrics, best_dl_state, best_dl_kind = (
        (m_ae, state_ae, "ae_classifier")
        if m_ae["f1_macro"] >= m_fl["f1_macro"]
        else (m_fl, state_fl, "mlp")
    )
    torch.save(
        {
            "model_kind": best_dl_kind,
            "model_state_dict": best_dl_state,
            "classes": FAULT_CLASSES,
            "metrics": {k: v for k, v in best_dl_metrics.items() if k != "per_class_report"},
        },
        DL_MODELS_DIR / "best_dl_model.pt",
    )

    xgb_entry = {
        "model_name": XGBOOST_BASELINE["model_name"],
        "accuracy": XGBOOST_BASELINE["accuracy"],
        "precision_macro": XGBOOST_BASELINE["f1_macro"],
        "recall_macro": XGBOOST_BASELINE["recall_macro"],
        "f1_macro": XGBOOST_BASELINE["f1_macro"],
        "balanced_accuracy": XGBOOST_BASELINE["balanced_accuracy"],
    }

    all_summary = [
        xgb_entry,
        {k: v for k, v in m_ce.items() if k not in ("per_class_report", "confusion_matrix")},
        {k: v for k, v in m_fl.items() if k not in ("per_class_report", "confusion_matrix")},
        {k: v for k, v in m_ae.items() if k not in ("per_class_report", "confusion_matrix")},
    ]

    _plot_global_comparison(all_summary, DL_REPORTS_DIR / "comparison_models.png")
    _plot_recall_per_class([m_ce, m_fl, m_ae], DL_REPORTS_DIR / "comparison_recall_per_class.png")
    _plot_confusion(
        m_ae["confusion_matrix"],
        "Matrice de confusion — Autoencoder + MLP (X_test)",
        DL_REPORTS_DIR / "ae_mlp_confusion_matrix.png",
    )

    report = {
        "baseline_xgboost": xgb_entry,
        "deep_learning_models": {
            "mlp_crossentropy": m_ce,
            "mlp_focal_loss": m_fl,
            "ae_mlp_focal_loss": m_ae,
        },
        "best_dl_model": best_dl_metrics["model_name"],
        "best_dl_f1_macro": best_dl_metrics["f1_macro"],
        "beats_xgboost_f1": bool(best_dl_metrics["f1_macro"] > XGBOOST_BASELINE["f1_macro"]),
    }

    out_path = DL_REPORTS_DIR / "comparison_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for item in [m_ce, m_fl, m_ae]:
        log_mlflow_run_safe(
            run_name=f"Compare_{item['model_name']}",
            params={"model": item["model_name"]},
            metrics={
                "accuracy": item["accuracy"],
                "precision_macro": item["precision_macro"],
                "recall_macro": item["recall_macro"],
                "f1_macro": item["f1_macro"],
                "balanced_accuracy": item["balanced_accuracy"],
            },
            artifacts=[out_path],
        )

    print(json.dumps(all_summary, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    run_model_comparison()
