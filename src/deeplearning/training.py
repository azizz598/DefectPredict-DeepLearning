"""Entraînement commun à tous les classifieurs Deep Learning, sans utiliser les données d'évaluation.

Pourquoi ce module ?
  Choisir la meilleure époque avec le jeu de test (ou avec le fold de validation croisée qui
  sert à noter le modèle) donne un score trop optimiste : on garde l'époque la plus
  chanceuse. Ici, `fit_classifier` ne reçoit QUE des données d'entraînement :

  1. une validation interne stratifiée est découpée dans ces données ;
  2. elle sert à choisir le nombre d'époques (meilleur F1 macro) ;
  3. le modèle est réentraîné depuis zéro sur toutes les données d'entraînement avec ce
     nombre d'époques, pour disposer d'autant de lignes que XGBoost.

  Le préprocesseur, les poids de classes et l'Autoencoder sont ajustés dans chaque phase
  sur les seules lignes d'entraînement de cette phase.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from src.deeplearning.config import (
    AE_CLASSIFIER_CONFIG,
    FAULT_CLASSES,
    INNER_VALIDATION_SIZE,
    MLP_CONFIG,
)
from src.deeplearning.data import build_dl_preprocessor
from src.deeplearning.models import AEClassifier, DefectAutoencoder, DefectMLP, FocalLoss
from src.deeplearning.utils import set_seed, train_autoencoder_model

# Candidats comparés. `weight_power` : 0 = aucun poids, 0.5 = racine carrée, 1 = équilibré.
CANDIDATES: dict[str, dict] = {
    "mlp_ce": {
        "label": "MLP (CrossEntropy)", "kind": "mlp", "loss": "ce", "weight_power": 0.0,
    },
    "mlp_ce_balanced": {
        "label": "MLP (CrossEntropy équilibrée)", "kind": "mlp", "loss": "ce", "weight_power": 1.0,
    },
    "mlp_focal_sqrt": {
        "label": "MLP (Focal, poids racine)", "kind": "mlp", "loss": "focal", "weight_power": 0.5,
    },
    "mlp_focal_balanced": {
        "label": "MLP (Focal équilibrée)", "kind": "mlp", "loss": "focal", "weight_power": 1.0,
    },
    # Gagnant de la recherche d'hyperparamètres (`tune_mlp.py`, config_29)
    "mlp_tuned": {
        "label": "MLP réglé", "kind": "mlp", "loss": "ce", "weight_power": 0.25,
        "params": {
            "hidden_dims": [512], "dropout": 0.4, "lr": 2e-3,
            "weight_decay": 1e-5, "batch_size": 32,
        },
    },
    "ae_mlp_focal_balanced": {
        "label": "Autoencoder + MLP (Focal équilibrée)",
        "kind": "ae_classifier", "loss": "focal", "weight_power": 1.0,
    },
}


@dataclass
class FitResult:
    """Modèle final et historique de la phase de choix de l'époque."""

    model: nn.Module
    preprocessor: ColumnTransformer
    best_epoch: int
    inner_val_f1: float
    train_losses: list[float]
    inner_val_losses: list[float]
    ae_final_train_mse: float | None = None

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return predict_classes(self.model, self.preprocessor.transform(X))

    def cpu_state(self) -> dict[str, torch.Tensor]:
        return {k: v.cpu().clone() for k, v in self.model.state_dict().items()}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_inner_validation(y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices (entraînement, validation interne), stratifiés et disjoints."""
    fit_idx, val_idx = train_test_split(
        np.arange(len(y)), test_size=INNER_VALIDATION_SIZE, random_state=seed, stratify=y
    )
    return fit_idx, val_idx


def predict_classes(model: nn.Module, x: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(np.asarray(x), dtype=torch.float32, device=device))
    return logits.argmax(dim=1).cpu().numpy()


def _config(spec: dict) -> dict:
    """Réglages du candidat ; `params` remplace les valeurs par défaut de `config.py`."""
    if spec["kind"] == "mlp":
        base = MLP_CONFIG
    else:
        base = {**AE_CLASSIFIER_CONFIG, "epochs": AE_CLASSIFIER_CONFIG["cls_epochs"]}
    return {**base, **spec.get("params", {})}


def _build_criterion(spec: dict, y: np.ndarray, gamma: float, device: torch.device) -> nn.Module:
    weights = None
    if spec["weight_power"] > 0:
        balanced = compute_class_weight(
            class_weight="balanced", classes=np.arange(len(FAULT_CLASSES)), y=y
        )
        weights = torch.tensor(
            balanced ** spec["weight_power"], dtype=torch.float32, device=device
        )
    if spec["loss"] == "focal":
        return FocalLoss(alpha=weights, gamma=gamma)
    return nn.CrossEntropyLoss(weight=weights)


def _build_model(
    spec: dict, x: np.ndarray, cfg: dict, freeze_encoder: bool, device: torch.device
) -> tuple[nn.Module, float | None]:
    """Construit le réseau ; pour l'approche hybride, pré-entraîne l'Autoencoder sur `x`."""
    if spec["kind"] == "mlp":
        model = DefectMLP(
            in_features=x.shape[1],
            num_classes=len(FAULT_CLASSES),
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
        )
        return model.to(device), None

    autoencoder = DefectAutoencoder(
        in_features=x.shape[1],
        hidden_dim=cfg["hidden_dim"],
        latent_dim=cfg["latent_dim"],
        dropout=0.10,
    ).to(device)
    losses = train_autoencoder_model(
        model=autoencoder,
        x_train_np=x,
        epochs=cfg["ae_epochs"],
        batch_size=cfg["batch_size"],
        lr=cfg["lr"],
        device=device,
    )
    model = AEClassifier(
        autoencoder=autoencoder,
        in_features=x.shape[1],
        hidden_dim=cfg["hidden_dim"],
        latent_dim=cfg["latent_dim"],
        classifier_dims=cfg["classifier_dims"],
        num_classes=len(FAULT_CLASSES),
        dropout=cfg["dropout"],
        freeze_encoder=freeze_encoder,
    )
    return model.to(device), float(losses[-1])


def _train_epochs(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    criterion: nn.Module,
    cfg: dict,
    n_epochs: int,
    device: torch.device,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """Entraîne `n_epochs` époques ; suit loss et F1 de validation interne si elle est fournie."""
    loader = DataLoader(
        TensorDataset(
            torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
        ),
        batch_size=cfg["batch_size"],
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    # T_max reste le nombre maximal d'époques : les deux phases suivent le même learning rate.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    train_losses: list[float] = []
    val_losses: list[float] = []
    val_f1: list[float] = []
    for _ in range(n_epochs):
        model.train()
        running = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(bx)
        scheduler.step()
        train_losses.append(running / len(x))

        if x_val is not None:
            model.eval()
            with torch.no_grad():
                logits = model(torch.tensor(x_val, dtype=torch.float32, device=device))
                targets = torch.tensor(y_val, dtype=torch.long, device=device)
                val_losses.append(float(criterion(logits, targets).item()))
            preds = logits.argmax(dim=1).cpu().numpy()
            val_f1.append(float(f1_score(y_val, preds, average="macro", zero_division=0)))
    return train_losses, val_losses, val_f1


def fit_classifier(
    candidate: str | dict,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    seed: int,
    freeze_encoder: bool | None = None,
    device: torch.device | None = None,
) -> FitResult:
    """Entraîne un candidat (nom ou description) en n'utilisant que `X_train` / `y_train`."""
    spec = CANDIDATES[candidate] if isinstance(candidate, str) else candidate
    cfg = _config(spec)
    device = device or get_device()
    freeze = AE_CLASSIFIER_CONFIG["freeze_encoder"] if freeze_encoder is None else freeze_encoder

    # Phase 1 : choix du nombre d'époques sur la validation interne
    fit_idx, val_idx = split_inner_validation(y_train, seed)
    prep = build_dl_preprocessor()
    x_fit = prep.fit_transform(X_train.iloc[fit_idx]).astype(np.float32)
    x_val = prep.transform(X_train.iloc[val_idx]).astype(np.float32)
    y_fit, y_val = y_train[fit_idx], y_train[val_idx]

    set_seed(seed)
    model, _ = _build_model(spec, x_fit, cfg, freeze, device)
    train_losses, val_losses, val_f1 = _train_epochs(
        model, x_fit, y_fit, _build_criterion(spec, y_fit, cfg["focal_gamma"], device),
        cfg, cfg["epochs"], device, x_val, y_val,
    )
    best_epoch = int(np.argmax(val_f1)) + 1

    # Phase 2 : réentraînement depuis zéro sur toutes les données d'entraînement
    prep = build_dl_preprocessor()
    x_all = prep.fit_transform(X_train).astype(np.float32)
    set_seed(seed)
    model, ae_mse = _build_model(spec, x_all, cfg, freeze, device)
    _train_epochs(
        model, x_all, y_train, _build_criterion(spec, y_train, cfg["focal_gamma"], device),
        cfg, best_epoch, device,
    )
    return FitResult(
        model=model,
        preprocessor=prep,
        best_epoch=best_epoch,
        inner_val_f1=round(val_f1[best_epoch - 1], 4),
        train_losses=train_losses,
        inner_val_losses=val_losses,
        ae_final_train_mse=None if ae_mse is None else round(ae_mse, 4),
    )


def save_checkpoint(path, candidate: str, result: FitResult, metrics: dict) -> None:
    """Format unique des checkpoints, celui que lit l'endpoint `/predict-dl`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_kind": CANDIDATES[candidate]["kind"],
            "candidate": candidate,
            "model_config": {
                k: v for k, v in _config(CANDIDATES[candidate]).items()
                if k in ("hidden_dims", "dropout", "hidden_dim", "latent_dim", "classifier_dims")
            },
            "model_state_dict": result.cpu_state(),
            "classes": FAULT_CLASSES,
            "best_epoch": result.best_epoch,
            "metrics": {k: v for k, v in metrics.items() if k != "per_class_report"},
        },
        path,
    )
