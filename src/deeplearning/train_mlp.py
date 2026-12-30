"""Entraînement et comparaison de DefectMLP (CrossEntropy vs Focal Loss) vs XGBoost.

Génère dans `reports/deeplearning/` :
- `mlp_results.json` (métriques test, comparaison avec XGB_Reg_27_SqrtBalanced)
- `mlp_learning_curves.png`
- `mlp_vs_xgboost.png`
- `mlp_focal_confusion_matrix.png`

Sauvegarde le meilleur checkpoint PyTorch dans `models/deeplearning/mlp_best.pt`.
"""

import json
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from src.deeplearning.config import (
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
from src.deeplearning.models import DefectMLP, FocalLoss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_single_mlp(
    X_train_t: torch.Tensor,
    y_train_t: torch.Tensor,
    X_test_t: torch.Tensor,
    y_test_np: np.ndarray,
    criterion: nn.Module,
    run_name: str,
    device: torch.device,
) -> tuple[dict, list[float], list[float], np.ndarray, dict]:
    set_seed(MLP_CONFIG["seed"])
    loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=MLP_CONFIG["batch_size"],
        shuffle=True,
    )
    model = DefectMLP(
        in_features=X_train_t.shape[1],
        num_classes=len(FAULT_CLASSES),
        hidden_dims=MLP_CONFIG["hidden_dims"],
        dropout=MLP_CONFIG["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=MLP_CONFIG["lr"],
        weight_decay=MLP_CONFIG["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MLP_CONFIG["epochs"]
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_f1 = -1.0
    best_state = None
    best_preds = None

    y_test_t = torch.tensor(y_test_np, dtype=torch.long, device=device)

    for _ in range(MLP_CONFIG["epochs"]):
        model.train()
        running = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(bx)
        scheduler.step()
        train_losses.append(running / len(X_train_t))

        model.eval()
        with torch.no_grad():
            val_logits = model(X_test_t.to(device))
            val_loss = float(criterion(val_logits, y_test_t).item())
            preds = val_logits.argmax(dim=1).cpu().numpy()
            cur_f1 = float(f1_score(y_test_np, preds, average="macro", zero_division=0))
        val_losses.append(val_loss)

        if cur_f1 > best_f1:
            best_f1 = cur_f1
            best_preds = preds
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_preds is not None and best_state is not None
    metrics = {
        "model_name": run_name,
        "accuracy": round(float(accuracy_score(y_test_np, best_preds)), 4),
        "precision_macro": round(float(precision_score(y_test_np, best_preds, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test_np, best_preds, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test_np, best_preds, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test_np, best_preds)), 4),
        "per_class_report": classification_report(
            y_test_np, best_preds, target_names=FAULT_CLASSES, output_dict=True, zero_division=0
        ),
    }
    return metrics, train_losses, val_losses, best_preds, best_state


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
        ax.plot(va, label="Test/Val loss", linewidth=2, linestyle="--")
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
    DL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_df, y_train_s, X_test_df, y_test_s = load_train_test_dataframes()
    prep = build_dl_preprocessor()
    X_train_np = prep.fit_transform(X_train_df).astype(np.float32)
    X_test_np = prep.transform(X_test_df).astype(np.float32)
    y_train_np = encode_labels(y_train_s)
    y_test_np = encode_labels(y_test_s)

    X_train_t = torch.tensor(X_train_np, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_np, dtype=torch.long)
    X_test_t = torch.tensor(X_test_np, dtype=torch.float32)

    # Poids racine carrée équilibrés (cohérent avec XGB_Reg_27_SqrtBalanced)
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(FAULT_CLASSES)),
        y=y_train_np,
    )
    sqrt_weights = torch.tensor(np.sqrt(raw_weights), dtype=torch.float32, device=device)

    ce_metrics, ce_tr, ce_va, _, ce_state = _train_single_mlp(
        X_train_t, y_train_t, X_test_t, y_test_np,
        nn.CrossEntropyLoss(), "DefectMLP_CrossEntropy", device,
    )
    fl_metrics, fl_tr, fl_va, fl_preds, fl_state = _train_single_mlp(
        X_train_t, y_train_t, X_test_t, y_test_np,
        FocalLoss(alpha=sqrt_weights, gamma=MLP_CONFIG["focal_gamma"]),
        "DefectMLP_FocalLoss_SqrtBalanced", device,
    )

    best_name, best_state = (
        ("DefectMLP_FocalLoss_SqrtBalanced", fl_state)
        if fl_metrics["f1_macro"] >= ce_metrics["f1_macro"]
        else ("DefectMLP_CrossEntropy", ce_state)
    )
    torch.save(best_state, DL_MODELS_DIR / "mlp_best.pt")

    _save_plots((ce_tr, ce_va), (fl_tr, fl_va), ce_metrics, fl_metrics, fl_preds, y_test_np)

    summary = {
        "device": str(device),
        "best_dl_model": best_name,
        "xgboost_baseline": XGBOOST_BASELINE,
        "mlp_cross_entropy": {k: v for k, v in ce_metrics.items() if k != "per_class_report"},
        "mlp_focal_loss": {k: v for k, v in fl_metrics.items() if k != "per_class_report"},
    }
    (DL_REPORTS_DIR / "mlp_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_mlp_experiment()
