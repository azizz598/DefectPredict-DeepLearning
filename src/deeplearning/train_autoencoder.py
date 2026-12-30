"""Entraînement d'un Autoencoder PyTorch pour la détection d'anomalies et de Data Drift.

Complète la surveillance statistique (Evidently AI) par une approche Deep Learning
multivariée : l'Autoencoder est entraîné uniquement sur `X_train`, puis l'erreur de
reconstruction (MSE) est comparée entre `X_test` (données stables) et un lot drifté.

Sorties dans `reports/deeplearning/` :
- `autoencoder_drift_results.json`
- `autoencoder_mse_distribution.png`
- `autoencoder_roc.png`
"""

import json
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, TensorDataset

from src.deeplearning.config import (
    AUTOENCODER_CONFIG,
    DL_MODELS_DIR,
    DL_REPORTS_DIR,
)
from src.deeplearning.data import (
    build_dl_preprocessor,
    load_train_test_dataframes,
    simulate_drifted_features,
)
from src.deeplearning.models import DefectAutoencoder


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _reconstruction_mse(model: DefectAutoencoder, x_np: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        xt = torch.tensor(x_np, dtype=torch.float32, device=device)
        recon = model(xt)
        mse = ((xt - recon) ** 2).mean(dim=1).cpu().numpy()
    return mse


def run_autoencoder_drift_experiment() -> dict:
    _set_seed(AUTOENCODER_CONFIG["seed"])
    DL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_df, _, X_test_df, _ = load_train_test_dataframes()
    X_drift_df = simulate_drifted_features(X_test_df, seed=AUTOENCODER_CONFIG["seed"])

    prep = build_dl_preprocessor()
    X_train_np = prep.fit_transform(X_train_df).astype(np.float32)
    X_test_np = prep.transform(X_test_df).astype(np.float32)
    X_drift_np = prep.transform(X_drift_df).astype(np.float32)

    loader = DataLoader(
        TensorDataset(torch.tensor(X_train_np, dtype=torch.float32)),
        batch_size=AUTOENCODER_CONFIG["batch_size"],
        shuffle=True,
    )

    model = DefectAutoencoder(
        in_features=X_train_np.shape[1],
        hidden_dim=AUTOENCODER_CONFIG["hidden_dim"],
        latent_dim=AUTOENCODER_CONFIG["latent_dim"],
        dropout=AUTOENCODER_CONFIG["dropout"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=AUTOENCODER_CONFIG["lr"])
    criterion = nn.MSELoss()

    losses: list[float] = []
    for _ in range(AUTOENCODER_CONFIG["epochs"]):
        model.train()
        running = 0.0
        for (bx,) in loader:
            bx = bx.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), bx)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(bx)
        losses.append(running / len(X_train_np))

    torch.save(model.state_dict(), DL_MODELS_DIR / "autoencoder_drift.pt")

    mse_train = _reconstruction_mse(model, X_train_np, device)
    mse_clean = _reconstruction_mse(model, X_test_np, device)
    mse_drift = _reconstruction_mse(model, X_drift_np, device)

    threshold = float(np.quantile(mse_train, AUTOENCODER_CONFIG["threshold_quantile"]))
    clean_flagged_rate = float((mse_clean > threshold).mean())
    drift_flagged_rate = float((mse_drift > threshold).mean())

    y_true = np.concatenate([np.zeros(len(mse_clean)), np.ones(len(mse_drift))])
    y_score = np.concatenate([mse_clean, mse_drift])
    auc = float(roc_auc_score(y_true, y_score))
    fpr, tpr, _ = roc_curve(y_true, y_score)

    # 1. Distribution MSE : stable vs drift
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    cap = float(np.percentile(np.concatenate([mse_clean, mse_drift]), 98))
    ax.hist(np.clip(mse_clean, 0, cap), bins=35, alpha=0.65, label="X_test (stable)", color="#0284c7", density=True)
    ax.hist(np.clip(mse_drift, 0, cap), bins=35, alpha=0.65, label="Lot avec Data Drift simulé", color="#f43f5e", density=True)
    ax.axvline(threshold, color="#f59e0b", linestyle="--", linewidth=2, label=f"Seuil p95 = {threshold:.3f}")
    ax.set_title("Détection de Data Drift par Autoencoder (erreur de reconstruction MSE)")
    ax.set_xlabel("Erreur de reconstruction (MSE)")
    ax.set_ylabel("Densité")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(DL_REPORTS_DIR / "autoencoder_mse_distribution.png", dpi=140)
    plt.close()

    # 2. Courbe ROC de détection du drift
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot(fpr, tpr, color="#2563eb", linewidth=2.4, label=f"Autoencoder (ROC-AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs (détection drift)")
    ax.set_title("Courbe ROC — Détection de Data Drift (Deep Learning)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(DL_REPORTS_DIR / "autoencoder_roc.png", dpi=140)
    plt.close()

    summary = {
        "device": str(device),
        "final_train_mse": round(losses[-1], 4),
        "threshold_p95_train": round(threshold, 4),
        "mean_mse_clean_test": round(float(mse_clean.mean()), 4),
        "mean_mse_drifted": round(float(mse_drift.mean()), 4),
        "clean_flagged_pct": round(clean_flagged_rate * 100, 2),
        "drift_flagged_pct": round(drift_flagged_rate * 100, 2),
        "drift_detection_roc_auc": round(auc, 4),
    }
    (DL_REPORTS_DIR / "autoencoder_drift_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_autoencoder_drift_experiment()
