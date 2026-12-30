"""Utilitaires partagés pour l'entraînement, l'évaluation et le suivi MLflow Deep Learning."""

from __future__ import annotations

import random
from pathlib import Path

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

from src.deeplearning.config import FAULT_CLASSES
from src.deeplearning.models import DefectAutoencoder


def set_seed(seed: int) -> None:
    """Fixe les graines aléatoires pour la reproductibilité PyTorch/NumPy."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_class_weights(y_train: np.ndarray, device: torch.device) -> torch.Tensor:
    """Calcule les poids de classe équilibrés sur le jeu d'entraînement uniquement."""
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(FAULT_CLASSES)),
        y=y_train,
    )
    return torch.tensor(weights, dtype=torch.float32, device=device)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> dict:
    """Calcule toutes les métriques de classification multiclasse demandées."""
    per_class = classification_report(
        y_true, y_pred, target_names=FAULT_CLASSES, output_dict=True, zero_division=0
    )
    recall_per_class = {
        cls: round(float(per_class[cls]["recall"]), 4) for cls in FAULT_CLASSES
    }
    return {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "recall_per_class": recall_per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "per_class_report": per_class,
    }


def train_autoencoder_model(
    model: DefectAutoencoder,
    x_train_np: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> list[float]:
    """Entraîne un DefectAutoencoder uniquement sur les données d'entraînement."""
    loader = DataLoader(
        TensorDataset(torch.tensor(x_train_np, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    losses: list[float] = []
    for _ in range(epochs):
        model.train()
        running = 0.0
        for (bx,) in loader:
            bx = bx.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), bx)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(bx)
        losses.append(running / len(x_train_np))
    return losses


def train_classifier_model(
    model: nn.Module,
    x_train_np: np.ndarray,
    y_train_np: np.ndarray,
    x_eval_np: np.ndarray,
    y_eval_np: np.ndarray,
    criterion: nn.Module,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> tuple[list[float], list[float], np.ndarray, dict]:
    """Entraîne un classifieur PyTorch et conserve le meilleur état selon le F1 macro."""
    x_train_t = torch.tensor(x_train_np, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_np, dtype=torch.long)
    x_eval_t = torch.tensor(x_eval_np, dtype=torch.float32, device=device)
    y_eval_t = torch.tensor(y_eval_np, dtype=torch.long, device=device)

    loader = DataLoader(
        TensorDataset(x_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_losses: list[float] = []
    eval_losses: list[float] = []
    best_f1 = -1.0
    best_preds: np.ndarray | None = None
    best_state: dict | None = None

    for _ in range(epochs):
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
        train_losses.append(running / len(x_train_np))

        model.eval()
        with torch.no_grad():
            eval_logits = model(x_eval_t)
            eval_loss = float(criterion(eval_logits, y_eval_t).item())
            preds = eval_logits.argmax(dim=1).cpu().numpy()
            cur_f1 = float(f1_score(y_eval_np, preds, average="macro", zero_division=0))
        eval_losses.append(eval_loss)

        if cur_f1 > best_f1:
            best_f1 = cur_f1
            best_preds = preds
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_preds is not None and best_state is not None
    return train_losses, eval_losses, best_preds, best_state


def log_mlflow_run_safe(
    run_name: str,
    params: dict,
    metrics: dict,
    artifacts: list[Path] | None = None,
    experiment_name: str = "DefectPredict-DeepLearning",
) -> bool:
    """Enregistre un run dans MLflow si le package est installé, sinon ignore proprement."""
    try:
        import mlflow
        from src.utils.mlflow_config import configure_mlflow, get_dataset_version_hash

        configure_mlflow(experiment_name=experiment_name)
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("dataset_version", get_dataset_version_hash())
            mlflow.set_tag("framework", "pytorch")
            for k, v in params.items():
                mlflow.log_param(k, v)
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, float(v))
            for path in artifacts or []:
                if path.exists():
                    mlflow.log_artifact(str(path))
        return True
    except Exception:
        return False
