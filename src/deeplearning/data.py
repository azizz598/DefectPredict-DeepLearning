"""Chargement et préparation sans fuite de données pour PyTorch (DefectPredict-DL)."""

from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.deeplearning.config import (
    BINARY_FEATURES,
    CONTINUOUS_FEATURES,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    FAULT_CLASSES,
    FEATURE_COLUMNS,
    LOG_FEATURES,
    SPLIT_RANDOM_STATE,
    SPLIT_TEST_SIZE,
    TARGET_COLUMN,
    UCI_DATASET_URL,
)


def _safe_log1p(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(x, a_min=0.0, a_max=None))


def build_dl_preprocessor() -> ColumnTransformer:
    """Reproduit la recette `params.yaml` (médiane + log1p + StandardScaler).

    A ajuster UNIQUEMENT sur `X_train` pour éviter toute fuite de données.
    """
    log_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(_safe_log1p, validate=False)),
            ("scale", StandardScaler()),
        ]
    )
    num_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    bin_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("log_num", log_pipe, LOG_FEATURES),
            ("num", num_pipe, CONTINUOUS_FEATURES),
            ("bin", bin_pipe, BINARY_FEATURES),
        ],
        remainder="drop",
    )


def download_uci_if_needed(raw_path: Path | None = None) -> Path:
    if raw_path is None:
        raw_path = DATA_RAW_DIR / "Faults.NNA"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        resp = requests.get(UCI_DATASET_URL, timeout=60)
        resp.raise_for_status()
        raw_path.write_bytes(resp.content)
    return raw_path


def load_train_test_dataframes() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Charge `X_train/X_test` DVC si présents, sinon télécharge UCI et refait le split 80/20."""
    x_train_path = DATA_PROCESSED_DIR / "X_train.csv"
    x_test_path = DATA_PROCESSED_DIR / "X_test.csv"
    y_train_path = DATA_PROCESSED_DIR / "y_train.csv"
    y_test_path = DATA_PROCESSED_DIR / "y_test.csv"

    if all(p.exists() for p in (x_train_path, x_test_path, y_train_path, y_test_path)):
        X_train = pd.read_csv(x_train_path)[FEATURE_COLUMNS]
        X_test = pd.read_csv(x_test_path)[FEATURE_COLUMNS]
        y_train = pd.read_csv(y_train_path)[TARGET_COLUMN]
        y_test = pd.read_csv(y_test_path)[TARGET_COLUMN]
        return X_train, y_train, X_test, y_test

    raw_path = download_uci_if_needed()
    df = pd.read_csv(raw_path, sep=r"\s+", header=None, names=FEATURE_COLUMNS + FAULT_CLASSES)
    df[TARGET_COLUMN] = df[FAULT_CLASSES].idxmax(axis=1)
    df = df.drop(columns=FAULT_CLASSES)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=SPLIT_TEST_SIZE, random_state=SPLIT_RANDOM_STATE, stratify=y
    )
    return (
        X_train.reset_index(drop=True),
        y_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def encode_labels(y: pd.Series) -> np.ndarray:
    """Encode les classes selon l'ordre officiel `FAULT_CLASSES` (0..6)."""
    mapping = {name: idx for idx, name in enumerate(FAULT_CLASSES)}
    return y.map(mapping).to_numpy(dtype=np.int64)


def simulate_drifted_features(df: pd.DataFrame, seed: int = SPLIT_RANDOM_STATE) -> pd.DataFrame:
    """Simule un Data Drift industriel identique à `src/monitoring/simulate_drift.py`."""
    rng = np.random.default_rng(seed)
    drifted = df.copy()
    if "Pixels_Areas" in drifted.columns:
        new_areas = np.maximum(1, np.round(drifted["Pixels_Areas"] * 2.1)).astype(int)
        drifted["Pixels_Areas"] = new_areas
        if "LogOfAreas" in drifted.columns:
            drifted["LogOfAreas"] = np.log10(new_areas).round(4)
    if "X_Perimeter" in drifted.columns:
        drifted["X_Perimeter"] = np.maximum(1, np.round(drifted["X_Perimeter"] * 1.65)).astype(int)
    if "Y_Perimeter" in drifted.columns:
        drifted["Y_Perimeter"] = np.maximum(1, np.round(drifted["Y_Perimeter"] * 1.55)).astype(int)
    if "Luminosity_Index" in drifted.columns:
        drifted["Luminosity_Index"] = np.clip(drifted["Luminosity_Index"] + 0.38, -1.0, 1.0)
    if "Steel_Plate_Thickness" in drifted.columns:
        drifted["Steel_Plate_Thickness"] = np.maximum(
            1, np.round(drifted["Steel_Plate_Thickness"] + 45)
        ).astype(int)
    if "Orientation_Index" in drifted.columns:
        drifted["Orientation_Index"] = np.clip(drifted["Orientation_Index"] * -0.9 + 0.25, -1.0, 1.0)
    if "Edges_Index" in drifted.columns:
        drifted["Edges_Index"] = np.clip(drifted["Edges_Index"] * 0.55, 0.0, 1.0)
    if "TypeOfSteel_A300" in drifted.columns and "TypeOfSteel_A400" in drifted.columns:
        flip_mask = rng.random(len(drifted)) < 0.40
        drifted.loc[flip_mask, "TypeOfSteel_A300"] = 1 - drifted.loc[flip_mask, "TypeOfSteel_A300"]
        drifted["TypeOfSteel_A400"] = 1 - drifted["TypeOfSteel_A300"]
    return drifted
