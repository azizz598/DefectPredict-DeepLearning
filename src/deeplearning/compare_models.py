"""Comparaison expérimentale complète : XGBoost vs MLP vs Autoencoder + MLP.

- Le meilleur modèle Deep Learning est désigné par la validation croisée (`cross_val.py`).
- `X_test` sert une seule fois, à noter les modèles terminés. Les scores de test de tous
  les candidats sont affichés pour information : ils n'influencent aucun choix.

Génère dans `reports/deeplearning/` :
- `comparison_results.json`
- `comparison_models.png`
- `comparison_recall_per_class.png`
- `ae_mlp_confusion_matrix.png`
- `best_dl_confusion_matrix.png`
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.deeplearning.config import (
    DL_MODELS_DIR,
    DL_REPORTS_DIR,
    FAULT_CLASSES,
    MLP_CONFIG,
    XGBOOST_BASELINE,
)
from src.deeplearning.cross_val import load_or_run_cv, select_best_candidate
from src.deeplearning.data import encode_labels, load_train_test_dataframes
from src.deeplearning.training import CANDIDATES, fit_classifier, save_checkpoint
from src.deeplearning.utils import compute_classification_metrics, log_mlflow_run_safe


def _plot_global_comparison(models_summary: list[dict], out_path) -> None:
    names = [m["model_name"] for m in models_summary]
    acc = [m["accuracy"] for m in models_summary]
    rec = [m["recall_macro"] for m in models_summary]
    f1 = [m["f1_macro"] for m in models_summary]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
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
    w = 0.8 / len(dl_models)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    colors = ["#64748b", "#0284c7", "#10b981", "#f59e0b", "#f43f5e", "#8b5cf6"]

    for i, (m, col) in enumerate(zip(dl_models, colors)):
        recalls = [m["recall_per_class"][c] for c in FAULT_CLASSES]
        ax.bar(x + (i - (len(dl_models) - 1) / 2) * w, recalls, width=w, label=m["model_name"], color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(FAULT_CLASSES, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Recall par classe")
    ax.set_title("Sensibilité (Recall) par type de défaut — Modèles Deep Learning")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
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
    DL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Choix du modèle : validation croisée uniquement, avant de toucher au test
    cv_report = load_or_run_cv()
    best = select_best_candidate(cv_report)

    # 2. Entraînement final sur X_train, puis évaluation unique sur X_test
    X_train, y_train_s, X_test, y_test_s = load_train_test_dataframes()
    y_train, y_test = encode_labels(y_train_s), encode_labels(y_test_s)
    metrics: dict[str, dict] = {}
    for name, spec in CANDIDATES.items():
        result = fit_classifier(name, X_train, y_train, seed=MLP_CONFIG["seed"])
        m = compute_classification_metrics(y_test, result.predict(X_test), spec["label"])
        cv_f1 = cv_report["models"][name]["summary"]["f1_macro"]
        m["cv_f1_macro_mean"], m["cv_f1_macro_std"] = cv_f1["mean"], cv_f1["std"]
        m["best_epoch"] = result.best_epoch
        metrics[name] = m
        if name == best:
            save_checkpoint(DL_MODELS_DIR / "best_dl_model.pt", name, result, m)

    hidden = ("per_class_report", "confusion_matrix")
    summary = [dict(XGBOOST_BASELINE)] + [
        {k: v for k, v in m.items() if k not in hidden} for m in metrics.values()
    ]

    _plot_global_comparison(summary, DL_REPORTS_DIR / "comparison_models.png")
    _plot_recall_per_class(list(metrics.values()), DL_REPORTS_DIR / "comparison_recall_per_class.png")
    ae_metrics = metrics["ae_mlp_focal_balanced"]
    for m, filename in (
        (ae_metrics, "ae_mlp_confusion_matrix.png"),
        (metrics[best], "best_dl_confusion_matrix.png"),
    ):
        _plot_confusion(
            m["confusion_matrix"],
            f"Matrice de confusion — {m['model_name']} (X_test)",
            DL_REPORTS_DIR / filename,
        )

    report = {
        "selection": "F1 macro moyen en validation croisée (X_test non utilisé)",
        "baseline_xgboost": XGBOOST_BASELINE,
        "deep_learning_models": metrics,
        "best_candidate": best,
        "best_dl_model": metrics[best]["model_name"],
        "best_dl_cv_f1_macro": metrics[best]["cv_f1_macro_mean"],
        "best_dl_test_f1_macro": metrics[best]["f1_macro"],
        "beats_xgboost_cv_f1": bool(
            metrics[best]["cv_f1_macro_mean"] > XGBOOST_BASELINE["cv_f1_macro_mean"]
        ),
        "beats_xgboost_test_f1": bool(metrics[best]["f1_macro"] > XGBOOST_BASELINE["f1_macro"]),
    }
    out_path = DL_REPORTS_DIR / "comparison_results.json"
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )

    for name, m in metrics.items():
        log_mlflow_run_safe(
            run_name=f"Compare_{name}",
            params={"model": name, "best_epoch": m["best_epoch"], "selected": name == best},
            metrics={
                k: m[k]
                for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro",
                          "balanced_accuracy", "cv_f1_macro_mean")
            },
            artifacts=[out_path],
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Meilleur modèle Deep Learning (validation croisée) : {best}")
    return report


if __name__ == "__main__":
    run_model_comparison()
