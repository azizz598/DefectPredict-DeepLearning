"""Entraînement et comparaison de DefectMLP (CrossEntropy vs Focal Loss) vs XGBoost.

Le nombre d'époques et le meilleur des deux MLP sont choisis sur une validation interne
tirée de `X_train` (voir `training.py`). `X_test` ne sert qu'à noter les modèles terminés.

Génère dans `reports/deeplearning/` :
- `mlp_results.json` (métriques test, comparaison avec XGB_Reg_27_SqrtBalanced)
- `mlp_learning_curves.png` (train et validation interne)
- `mlp_vs_xgboost.png`
- `mlp_focal_confusion_matrix.png`

Sauvegarde le meilleur checkpoint PyTorch dans `models/deeplearning/mlp_best.pt`.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from src.deeplearning.config import (
    DL_MODELS_DIR,
    DL_REPORTS_DIR,
    FAULT_CLASSES,
    MLP_CONFIG,
    XGBOOST_BASELINE,
)
from src.deeplearning.data import encode_labels, load_train_test_dataframes
from src.deeplearning.training import CANDIDATES, fit_classifier, get_device, save_checkpoint
from src.deeplearning.utils import compute_classification_metrics


def _save_plots(
    ce_loss: tuple[list[float], list[float]],
    fl_loss: tuple[list[float], list[float]],
    ce_metrics: dict,
    fl_metrics: dict,
    fl_preds: np.ndarray,
    y_test_np: np.ndarray,
) -> None:
    DL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Courbes de perte
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (tr, va), title in zip(
        axes,
        [ce_loss, fl_loss],
        ["MLP — CrossEntropyLoss", "MLP — Focal Loss (pondérée)"],
    ):
        ax.plot(tr, label="Train loss", linewidth=2)
        ax.plot(va, label="Validation interne", linewidth=2, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Époque")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.25)
        ax.legend()
    plt.tight_layout()
    plt.savefig(DL_REPORTS_DIR / "mlp_learning_curves.png", dpi=140)
    plt.close()

    # 2. Comparaison Deep Learning vs XGBoost baseline
    labels = ["Accuracy", "Macro Recall", "Macro F1"]
    xgb_vals = [XGBOOST_BASELINE["accuracy"], XGBOOST_BASELINE["recall_macro"], XGBOOST_BASELINE["f1_macro"]]
    ce_vals = [ce_metrics["accuracy"], ce_metrics["recall_macro"], ce_metrics["f1_macro"]]
    fl_vals = [fl_metrics["accuracy"], fl_metrics["recall_macro"], fl_metrics["f1_macro"]]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(x - w, xgb_vals, w, label="XGBoost (baseline)", color="#0284c7")
    ax.bar(x, ce_vals, w, label="MLP (CrossEntropy)", color="#6366f1")
    ax.bar(x + w, fl_vals, w, label="MLP (Focal Loss)", color="#f43f5e")
    for i in range(len(labels)):
        ax.text(x[i] - w, xgb_vals[i] + 0.01, f"{xgb_vals[i]:.3f}", ha="center", fontsize=8)
        ax.text(x[i], ce_vals[i] + 0.01, f"{ce_vals[i]:.3f}", ha="center", fontsize=8)
        ax.text(x[i] + w, fl_vals[i] + 0.01, f"{fl_vals[i]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("DefectPredict — Deep Learning (PyTorch MLP) vs XGBoost")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(DL_REPORTS_DIR / "mlp_vs_xgboost.png", dpi=140)
    plt.close()

    # 3. Matrice de confusion MLP Focal Loss
    cm = confusion_matrix(y_test_np, fl_preds)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(FAULT_CLASSES)))
    ax.set_yticks(range(len(FAULT_CLASSES)))
    ax.set_xticklabels(FAULT_CLASSES, rotation=35, ha="right")
    ax.set_yticklabels(FAULT_CLASSES)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                    color="white" if cm[r, c] > cm.max() / 2 else "#0f172a", fontsize=9)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title("Matrice de confusion — DefectMLP (Focal Loss)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(DL_REPORTS_DIR / "mlp_focal_confusion_matrix.png", dpi=140)
    plt.close()


def run_mlp_experiment() -> dict:
    X_train, y_train_s, X_test, y_test_s = load_train_test_dataframes()
    y_train, y_test = encode_labels(y_train_s), encode_labels(y_test_s)

    fits, metrics, preds = {}, {}, {}
    for name in ("mlp_ce", "mlp_focal_sqrt"):
        fits[name] = fit_classifier(name, X_train, y_train, seed=MLP_CONFIG["seed"])
        preds[name] = fits[name].predict(X_test)
        metrics[name] = compute_classification_metrics(y_test, preds[name], CANDIDATES[name]["label"])
        metrics[name]["best_epoch"] = fits[name].best_epoch
        metrics[name]["inner_val_f1_macro"] = fits[name].inner_val_f1

    # Choix sur la validation interne, pas sur le test
    best = max(fits, key=lambda name: fits[name].inner_val_f1)
    save_checkpoint(DL_MODELS_DIR / "mlp_best.pt", best, fits[best], metrics[best])

    ce, fl = fits["mlp_ce"], fits["mlp_focal_sqrt"]
    _save_plots(
        (ce.train_losses, ce.inner_val_losses),
        (fl.train_losses, fl.inner_val_losses),
        metrics["mlp_ce"], metrics["mlp_focal_sqrt"], preds["mlp_focal_sqrt"], y_test,
    )

    hidden = ("per_class_report", "confusion_matrix")
    summary = {
        "device": str(get_device()),
        "best_mlp": best,
        "selection": "F1 macro sur la validation interne",
        "xgboost_baseline": XGBOOST_BASELINE,
        **{name: {k: v for k, v in m.items() if k not in hidden} for name, m in metrics.items()},
    }
    (DL_REPORTS_DIR / "mlp_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_mlp_experiment()
