"""Tests unitaires pour le module Deep Learning (DefectPredict-DL)."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.deeplearning.config import FAULT_CLASSES, FEATURE_COLUMNS
from src.deeplearning.data import build_dl_preprocessor
from src.deeplearning.models import (
    AEClassifier,
    DefectAutoencoder,
    DefectMLP,
    FocalLoss,
)


def _synthetic_dataframe(n_rows: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = rng.normal(loc=10.0, scale=2.0, size=(n_rows, len(FEATURE_COLUMNS)))
    df = pd.DataFrame(data, columns=FEATURE_COLUMNS)
    df["TypeOfSteel_A300"] = rng.integers(0, 2, size=n_rows)
    df["TypeOfSteel_A400"] = 1 - df["TypeOfSteel_A300"]
    return df


def test_defect_mlp_forward_shape():
    model = DefectMLP(in_features=27, num_classes=len(FAULT_CLASSES))
    x = torch.randn(8, 27)
    logits = model(x)
    assert logits.shape == (8, len(FAULT_CLASSES))


def test_defect_autoencoder_shapes():
    ae = DefectAutoencoder(in_features=27, hidden_dim=20, latent_dim=8)
    x = torch.randn(8, 27)
    z = ae.encode(x)
    recon = ae(x)
    assert z.shape == (8, 8)
    assert recon.shape == (8, 27)


def test_ae_classifier_forward_and_freeze():
    ae = DefectAutoencoder(in_features=27, hidden_dim=20, latent_dim=8)
    clf = AEClassifier(autoencoder=ae, in_features=27, latent_dim=8, freeze_encoder=True)
    for p in clf.autoencoder.encoder.parameters():
        assert p.requires_grad is False
    x = torch.randn(8, 27)
    logits = clf(x)
    assert logits.shape == (8, len(FAULT_CLASSES))


def test_focal_loss_scalar_and_positive():
    criterion = FocalLoss(gamma=2.0)
    logits = torch.randn(10, len(FAULT_CLASSES), requires_grad=True)
    targets = torch.randint(0, len(FAULT_CLASSES), (10,))
    loss = criterion(logits, targets)
    assert loss.ndim == 0
    assert float(loss.item()) >= 0.0
    loss.backward()


def test_preprocessor_no_leakage_and_output_shape():
    df_train = _synthetic_dataframe(30)
    df_test = _synthetic_dataframe(10)
    prep = build_dl_preprocessor()
    x_tr = prep.fit_transform(df_train)
    x_te = prep.transform(df_test)
    assert x_tr.shape == (30, 27)
    assert x_te.shape == (10, 27)
    assert not np.isnan(x_tr).any()
    assert not np.isnan(x_te).any()
