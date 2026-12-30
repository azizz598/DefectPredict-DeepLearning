"""Visualisation 2D des représentations latentes (embeddings) par PCA et t-SNE.

Extrait l'espace latent (dimension 8) de `DefectAutoencoder` entraîné sur `X_train`
et projette `X_test` en 2D via PCA et t-SNE pour analyser la séparabilité des 7 défauts.

Sorties dans `reports/deeplearning/` :
- `embeddings_pca.png`
- `embeddings_tsne.png`
- `embeddings_summary.json`
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from src.deeplearning.config import (
    AUTOENCODER_CONFIG,
    DL_MODELS_DIR,
    DL_REPORTS_DIR,
    FAULT_CLASSES,
)
from src.deeplearning.data import (
    build_dl_preprocessor,
    encode_labels,
    load_train_test_dataframes,
)
from src.deeplearning.models import DefectAutoencoder
from src.deeplearning.utils import set_seed, train_autoencoder_model


def _plot_2d_embeddings(
    coords: np.ndarray,
    labels: np.ndarray,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    cmap = plt.get_cmap("tab10")
    for idx, cls_name in enumerate(FAULT_CLASSES):
        mask = labels == idx
        if not np.any(mask):
            continue
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            label=f"{cls_name} ({int(mask.sum())})",
            alpha=0.78,
            s=38,
            color=cmap(idx % 10),
            edgecolors="white",
            linewidths=0.4,
        )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(title="Type de défaut", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def run_embeddings_visualization() -> dict:
    """Calcule et trace les projections PCA et t-SNE des embeddings latents."""
    set_seed(AUTOENCODER_CONFIG["seed"])
    DL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_df, _, X_test_df, y_test_s = load_train_test_dataframes()
    y_test_np = encode_labels(y_test_s)

    prep = build_dl_preprocessor()
    X_train_np = prep.fit_transform(X_train_df).astype(np.float32)
    X_test_np = prep.transform(X_test_df).astype(np.float32)

    ae = DefectAutoencoder(
        in_features=X_train_np.shape[1],
        hidden_dim=AUTOENCODER_CONFIG["hidden_dim"],
        latent_dim=AUTOENCODER_CONFIG["latent_dim"],
        dropout=AUTOENCODER_CONFIG["dropout"],
    ).to(device)

    ckpt = DL_MODELS_DIR / "autoencoder_drift.pt"
    if ckpt.exists():
        ae.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    else:
        train_autoencoder_model(
            model=ae,
            x_train_np=X_train_np,
            epochs=AUTOENCODER_CONFIG["epochs"],
            batch_size=AUTOENCODER_CONFIG["batch_size"],
            lr=AUTOENCODER_CONFIG["lr"],
            device=device,
        )

    ae.eval()
    with torch.no_grad():
        latent_test = ae.encode(torch.tensor(X_test_np, dtype=torch.float32, device=device)).cpu().numpy()

    pca = PCA(n_components=2, random_state=AUTOENCODER_CONFIG["seed"])
    pca_2d = pca.fit_transform(latent_test)
    explained_var = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    perplexity = min(30, max(5, len(latent_test) // 10))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=AUTOENCODER_CONFIG["seed"],
        init="pca",
        learning_rate="auto",
    )
    tsne_2d = tsne.fit_transform(latent_test)

    _plot_2d_embeddings(
        coords=pca_2d,
        labels=y_test_np,
        title="Embeddings Autoencoder (espace latent 8D) — Projection PCA (X_test)",
        xlabel=f"PC1 ({explained_var[0] * 100:.1f}% var.)",
        ylabel=f"PC2 ({explained_var[1] * 100:.1f}% var.)",
        output_path=DL_REPORTS_DIR / "embeddings_pca.png",
    )
    _plot_2d_embeddings(
        coords=tsne_2d,
        labels=y_test_np,
        title="Embeddings Autoencoder (espace latent 8D) — Projection t-SNE (X_test)",
        xlabel="t-SNE 1",
        ylabel="t-SNE 2",
        output_path=DL_REPORTS_DIR / "embeddings_tsne.png",
    )

    sil_raw = float(silhouette_score(X_test_np, y_test_np))
    sil_latent = float(silhouette_score(latent_test, y_test_np))

    summary = {
        "latent_dim": int(latent_test.shape[1]),
        "test_samples": int(len(latent_test)),
        "pca_explained_variance_ratio": explained_var,
        "silhouette_raw_27d": round(sil_raw, 4),
        "silhouette_latent_8d": round(sil_latent, 4),
    }
    (DL_REPORTS_DIR / "embeddings_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_embeddings_visualization()
