from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response

from src.api.schemas import FEATURES, PlateFeatures
from src.monitoring.metrics import (
    PredictionTimer,
    export_metrics,
    record_api_request,
    record_error,
    record_prediction,
)

CLASSES = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]
MODEL_VERSION = "XGB_Reg_27_SqrtBalanced"
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "best_model" / "model.joblib"

model = joblib.load(MODEL_PATH)
app = FastAPI(title="DefectPredict API")


@app.middleware("http")
async def count_requests(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in ("/health", "/predict"):
        record_api_request(request.url.path, request.method, response.status_code)
    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(plate: PlateFeatures):
    try:
        with PredictionTimer() as timer:
            data = pd.DataFrame([plate.model_dump()], columns=FEATURES)
            probabilities = model.predict_proba(data)[0]
            index = int(probabilities.argmax())
    except Exception:
        record_error()
        raise HTTPException(status_code=500, detail="Erreur pendant la prédiction")

    record_prediction(CLASSES[index], timer.elapsed, MODEL_VERSION)
    return {
        "predicted_index": index,
        "predicted_label": CLASSES[index],
        "probabilities": {name: float(p) for name, p in zip(CLASSES, probabilities)},
    }


@app.get("/metrics")
def metrics():
    content, content_type = export_metrics()
    return Response(content=content, media_type=content_type)


@app.post("/predict-dl")
def predict_dl(plate: PlateFeatures):
    """Prédiction via le meilleur modèle Deep Learning PyTorch (si entraîné et disponible)."""
    dl_dir = Path(__file__).resolve().parents[2] / "models" / "deeplearning"
    ckpt_path = dl_dir / "best_dl_model.pt"
    if not ckpt_path.exists():
        ckpt_path = dl_dir / "mlp_best.pt"
    if not ckpt_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Modèle Deep Learning non entraîné (exécutez src.deeplearning.compare_models).",
        )

    try:
        import torch
        from src.deeplearning.config import AE_CLASSIFIER_CONFIG, MLP_CONFIG
        from src.deeplearning.data import build_dl_preprocessor, load_train_test_dataframes
        from src.deeplearning.models import AEClassifier, DefectMLP

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model_kind = ckpt.get("model_kind", "mlp")
        # Architecture enregistrée avec le modèle (réglages par défaut pour un ancien checkpoint)
        default_cfg = AE_CLASSIFIER_CONFIG if model_kind == "ae_classifier" else MLP_CONFIG
        cfg = {**default_cfg, **ckpt.get("model_config", {})}
        if model_kind == "ae_classifier":
            dl_model = AEClassifier(
                in_features=len(FEATURES),
                hidden_dim=cfg["hidden_dim"],
                latent_dim=cfg["latent_dim"],
                classifier_dims=cfg["classifier_dims"],
                num_classes=len(CLASSES),
                dropout=cfg["dropout"],
            )
        else:
            dl_model = DefectMLP(
                in_features=len(FEATURES),
                num_classes=len(CLASSES),
                hidden_dims=cfg["hidden_dims"],
                dropout=cfg["dropout"],
            )
        dl_model.load_state_dict(ckpt["model_state_dict"])
        dl_model.eval()

        X_train_df, _, _, _ = load_train_test_dataframes()
        prep = build_dl_preprocessor().fit(X_train_df)
        row = pd.DataFrame([plate.model_dump()], columns=FEATURES)
        x_t = torch.tensor(prep.transform(row), dtype=torch.float32)

        with torch.no_grad():
            probs = torch.softmax(dl_model(x_t), dim=1)[0].numpy()
        index = int(probs.argmax())
    except HTTPException:
        raise
    except Exception:
        record_error()
        raise HTTPException(status_code=500, detail="Erreur pendant la prédiction Deep Learning")

    return {
        "model_kind": model_kind,
        "predicted_index": index,
        "predicted_label": CLASSES[index],
        "probabilities": {name: float(p) for name, p in zip(CLASSES, probs)},
    }