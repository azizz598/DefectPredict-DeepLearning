"""Architectures PyTorch pour DefectPredict DeepLearning (MLP, Focal Loss, Autoencoder)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss multiclasse pondérée pour mieux apprendre les classes rares (`Dirtiness`, `Stains`)."""

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce_loss)
        focal = ((1.0 - pt) ** self.gamma) * ce_loss
        return focal.mean()


class DefectMLP(nn.Module):
    """Réseau MLP régularisé (BatchNorm + SiLU + Dropout) pour la classification des 7 défauts."""

    def __init__(
        self,
        in_features: int = 27,
        num_classes: int = 7,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        dims = hidden_dims or [128, 64, 32]
        layers: list[nn.Module] = []
        prev = in_features
        for h in dims:
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.BatchNorm1d(h),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class DefectAutoencoder(nn.Module):
    """Autoencoder symétrique pour la détection d'anomalies et de Data Drift (MSE)."""

    def __init__(
        self,
        in_features: int = 27,
        hidden_dim: int = 20,
        latent_dim: int = 8,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_features),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


class AEClassifier(nn.Module):
    """Classifieur Autoencoder + MLP : exploite l'espace latent de DefectAutoencoder."""

    def __init__(
        self,
        autoencoder: DefectAutoencoder | None = None,
        in_features: int = 27,
        hidden_dim: int = 20,
        latent_dim: int = 8,
        classifier_dims: list[int] | None = None,
        num_classes: int = 7,
        dropout: float = 0.25,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.autoencoder = autoencoder or DefectAutoencoder(
            in_features=in_features,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            dropout=0.10,
        )
        if freeze_encoder:
            for param in self.autoencoder.encoder.parameters():
                param.requires_grad = False

        dims = classifier_dims or [32, 16]
        layers: list[nn.Module] = []
        prev = latent_dim
        for h in dims:
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.BatchNorm1d(h),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev = h
        self.classifier = nn.Sequential(*layers)
        self.head = nn.Linear(prev, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.autoencoder.encode(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.autoencoder.encode(x)
        return self.head(self.classifier(z))
