"""Configuration du module Deep Learning — DefectPredict DeepLearning (local).

Alignée sur le contrat de données officiel (`docs/data_contract.md` v1.0.1) et
la baseline XGBoost (`models/best_model/monitoring_reference.json`).
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DL_MODELS_DIR = PROJECT_ROOT / "models" / "deeplearning"
DL_REPORTS_DIR = PROJECT_ROOT / "reports" / "deeplearning"

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00198/Faults.NNA"
)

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

LOG_FEATURES = ["Pixels_Areas", "X_Perimeter", "Y_Perimeter", "Sum_of_Luminosity"]
BINARY_FEATURES = ["TypeOfSteel_A300", "TypeOfSteel_A400"]
CONTINUOUS_FEATURES = [
    c for c in FEATURE_COLUMNS if c not in BINARY_FEATURES and c not in LOG_FEATURES
]

# Split officiel identique à params.yaml
SPLIT_TEST_SIZE = 0.2
SPLIT_RANDOM_STATE = 42

# Baseline officielle du modèle ML (`XGB_Reg_27_SqrtBalanced`)
XGBOOST_BASELINE = {
    "model_name": "XGB_Reg_27_SqrtBalanced",
    "accuracy": 0.7995,
    "precision_macro": 0.8296,
    "recall_macro": 0.8251,
    "f1_macro": 0.8266,
    "balanced_accuracy": 0.8251,
    # Mêmes 5 folds (reports/ml/tuning/tuning_comparison.csv)
    "cv_f1_macro_mean": 0.8172,
    "cv_f1_macro_std": 0.0228,
}

# Hyperparamètres par défaut (rapides sur CPU ou GPU Colab)
MLP_CONFIG = {
    "hidden_dims": [128, 64, 32],
    "dropout": 0.30,
    "epochs": 80,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "focal_gamma": 2.0,
    "seed": 42,
}

AUTOENCODER_CONFIG = {
    "hidden_dim": 20,
    "latent_dim": 8,
    "dropout": 0.10,
    "epochs": 80,
    "batch_size": 64,
    "lr": 1e-3,
    "threshold_quantile": 0.95,
    "seed": 42,
}

AE_CLASSIFIER_CONFIG = {
    "hidden_dim": 20,
    "latent_dim": 8,
    "classifier_dims": [32, 16],
    "dropout": 0.25,
    "ae_epochs": 60,
    "cls_epochs": 80,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "freeze_encoder": False,
    "focal_gamma": 2.0,
    "seed": 42,
}

# Part des données d'entraînement réservée au choix du nombre d'époques (jamais le test)
INNER_VALIDATION_SIZE = 0.15

CV_CONFIG = {
    "n_splits": 5,
    "shuffle": True,
    "random_state": 42,
}

# Graines d'entraînement : chaque fold est entraîné une fois par graine, puis moyenné
CV_SEEDS = [42, 142, 242]
