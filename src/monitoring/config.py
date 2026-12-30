"""Configuration centralisée du module de monitoring DefectPredict (Sandra Aifa).

Alignée sur :
- Le contrat de données (`docs/data_contract.md` v1.0.1 & `src/data/schema.py`)
- La référence ML officielle (`models/best_model/monitoring_reference.json`)
  du modèle retenu `XGB_Reg_27_SqrtBalanced` (`dvc:2df48cdc8392`)
"""

import json
from pathlib import Path

# Répertoires principaux (relatifs à la racine du dépôt DefectPredict)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MONITORING_DIR = PROJECT_ROOT / "monitoring"
REPORTS_DIR = MONITORING_DIR / "reports"
BEST_MODEL_DIR = PROJECT_ROOT / "models" / "best_model"

# Fichiers de référence ML produits par le module d'entraînement
MONITORING_REFERENCE_JSON = BEST_MODEL_DIR / "monitoring_reference.json"
MODEL_METADATA_JSON = BEST_MODEL_DIR / "metadata.json"

# Source officielle UCI (même URL que params.yaml)
UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00198/Faults.NNA"
)
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip"
)

# Paramètres de split alignés sur params.yaml
SPLIT_TEST_SIZE = 0.2
SPLIT_RANDOM_STATE = 42

# Variable cible et 7 classes dans l'ordre officiel UCI (K_Scatch sans « r »)
TARGET_COLUMN = "Fault_Type"
FAULT_CLASSES = [
    "Pastry",
    "Z_Scratch",
    "K_Scatch",
    "Stains",
    "Dirtiness",
    "Bumps",
    "Other_Faults",
]

# Schéma exact aligné sur src/data/schema.py (import direct si présent dans le repo)
try:
    from src.data.schema import (  # type: ignore
        BINARY_FEATURES as CATEGORICAL_FEATURES,
        CONTINUOUS_FEATURES as NUMERIC_FEATURES,
        FEATURES as FEATURE_COLUMNS,
        INTEGER_FEATURES,
        RANGES as PHYSICAL_RANGES,
    )
except ImportError:
    FEATURE_COLUMNS = [
        "X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum",
        "Pixels_Areas", "X_Perimeter", "Y_Perimeter",
        "Sum_of_Luminosity", "Minimum_of_Luminosity", "Maximum_of_Luminosity",
        "Length_of_Conveyer", "TypeOfSteel_A300", "TypeOfSteel_A400",
        "Steel_Plate_Thickness",
        "Edges_Index", "Empty_Index", "Square_Index", "Outside_X_Index",
        "Edges_X_Index", "Edges_Y_Index", "Outside_Global_Index",
        "LogOfAreas", "Log_X_Index", "Log_Y_Index",
        "Orientation_Index", "Luminosity_Index", "SigmoidOfAreas",
    ]
    INTEGER_FEATURES = FEATURE_COLUMNS[:14]
    CATEGORICAL_FEATURES = ["TypeOfSteel_A300", "TypeOfSteel_A400"]
    NUMERIC_FEATURES = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]
    PHYSICAL_RANGES = {
        "X_Minimum": (0, None), "X_Maximum": (0, None),
        "Y_Minimum": (0, None), "Y_Maximum": (0, None),
        "Pixels_Areas": (1, None), "X_Perimeter": (1, None), "Y_Perimeter": (1, None),
        "Sum_of_Luminosity": (0, None),
        "Minimum_of_Luminosity": (0, 255), "Maximum_of_Luminosity": (0, 255),
        "Length_of_Conveyer": (1, None), "Steel_Plate_Thickness": (1, None),
        "TypeOfSteel_A300": (0, 1), "TypeOfSteel_A400": (0, 1),
        "Edges_Index": (0, 1), "Empty_Index": (0, 1), "Square_Index": (0, 1),
        "Outside_X_Index": (0, 1), "Edges_X_Index": (0, 1), "Edges_Y_Index": (0, 1),
        "Outside_Global_Index": (0, 1), "SigmoidOfAreas": (0, 1),
        "LogOfAreas": (0, None), "Log_X_Index": (0, None), "Log_Y_Index": (0, None),
        "Orientation_Index": (-1, 1), "Luminosity_Index": (-1, 1),
    }

# Colonnes surveillées en priorité pour le Data Drift (incluant les redondances documentées)
KEY_DRIFT_FEATURES = [
    "Pixels_Areas",
    "LogOfAreas",
    "X_Perimeter",
    "Y_Perimeter",
    "Luminosity_Index",
    "Steel_Plate_Thickness",
    "Orientation_Index",
    "TypeOfSteel_A300",
    "TypeOfSteel_A400",
]

# Lignes à luminosité incohérente déjà connues et conservées (train uniquement)
KNOWN_INCONSISTENT_ROW_IDS = [518, 591]

# Référence ML réelle (`models/best_model/monitoring_reference.json`, fallback embarqué pour Colab)
_DEFAULT_MODEL_REFERENCE = {
    "model_name": "XGB_Reg_27_SqrtBalanced",
    "dataset_version": "dvc:2df48cdc8392",
    "baseline_metrics_test": {
        "accuracy": 0.7995,
        "precision_macro": 0.8296,
        "precision_weighted": 0.8035,
        "recall_macro": 0.8251,
        "recall_weighted": 0.7995,
        "f1_macro": 0.8266,
        "f1_weighted": 0.8011,
        "balanced_accuracy": 0.8251,
    },
    "suggested_alert_thresholds": {
        "accuracy_drop_warning": 0.05,
        "f1_macro_drop_warning": 0.05,
        "recall_macro_drop_warning": 0.05,
    },
}


def load_model_reference() -> dict:
    """Charge `monitoring_reference.json` si présent, sinon utilise la copie embarquée."""
    if MONITORING_REFERENCE_JSON.exists():
        try:
            return json.loads(MONITORING_REFERENCE_JSON.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return _DEFAULT_MODEL_REFERENCE


MODEL_REFERENCE = load_model_reference()
MODEL_NAME = str(MODEL_REFERENCE.get("model_name", "XGB_Reg_27_SqrtBalanced"))
DATASET_VERSION = str(MODEL_REFERENCE.get("dataset_version", "dvc:2df48cdc8392"))
BASELINE_METRICS = MODEL_REFERENCE.get(
    "baseline_metrics_test", _DEFAULT_MODEL_REFERENCE["baseline_metrics_test"]
)
_SUGGESTED_DROPS = MODEL_REFERENCE.get(
    "suggested_alert_thresholds", _DEFAULT_MODEL_REFERENCE["suggested_alert_thresholds"]
)

# Objectifs initiaux du projet (affichés à titre de référence métier)
TARGET_GOALS = {
    "accuracy": 0.90,
    "recall_macro": 0.85,
    "f1_macro": 0.85,
    "balanced_accuracy": 0.85,
}

# Seuils d'alerte calibrés sur le vrai modèle (chute de 0.05 = warning, 0.10 = critical)
_ACC_BASE = float(BASELINE_METRICS["accuracy"])
_REC_BASE = float(BASELINE_METRICS["recall_macro"])
_F1_BASE = float(BASELINE_METRICS["f1_macro"])
_ACC_DROP = float(_SUGGESTED_DROPS.get("accuracy_drop_warning", 0.05))
_REC_DROP = float(_SUGGESTED_DROPS.get("recall_macro_drop_warning", 0.05))
_F1_DROP = float(_SUGGESTED_DROPS.get("f1_macro_drop_warning", 0.05))

THRESHOLDS = {
    "accuracy_warning": round(_ACC_BASE - _ACC_DROP, 4),      # 0.7495
    "accuracy_critical": round(_ACC_BASE - 2 * _ACC_DROP, 4), # 0.6995
    "recall_warning": round(_REC_BASE - _REC_DROP, 4),        # 0.7751
    "recall_critical": round(_REC_BASE - 2 * _REC_DROP, 4),   # 0.7251
    "f1_warning": round(_F1_BASE - _F1_DROP, 4),              # 0.7766
    "f1_critical": round(_F1_BASE - 2 * _F1_DROP, 4),         # 0.7266
    "latency_seconds_max": 2.0,
    "error_rate_warning": 0.02,
    "error_rate_critical": 0.05,
    "availability_min": 0.99,
    "drift_share_warning": 0.25,
    "drift_share_critical": 0.50,
}

# Fichiers officiels produits par `dvc repro`
X_TRAIN_CSV = DATA_PROCESSED_DIR / "X_train.csv"
X_TEST_CSV = DATA_PROCESSED_DIR / "X_test.csv"
Y_TRAIN_CSV = DATA_PROCESSED_DIR / "y_train.csv"
Y_TEST_CSV = DATA_PROCESSED_DIR / "y_test.csv"
SPLIT_INDEX_CSV = DATA_PROCESSED_DIR / "split_index.csv"

# Fichiers utilisés par le monitoring (X_train = référence, X_test = courant stable)
DEFAULT_REFERENCE_CSV = DATA_PROCESSED_DIR / "reference_data.csv"
DEFAULT_CURRENT_CLEAN_CSV = DATA_PROCESSED_DIR / "current_data_clean.csv"
DEFAULT_CURRENT_DRIFT_CSV = DATA_PROCESSED_DIR / "current_data_drifted.csv"
