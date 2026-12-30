# API DefectPredict

Responsable : Roudaina Mdoukhi

## Endpoints

| Méthode | Chemin | Rôle |
|---|---|---|
| GET | /health | Vérifie que l'API tourne |
| POST | /predict | Prédit le défaut à partir des 27 variables |
| POST | /predict-dl | Même entrée, prédiction par le meilleur réseau de neurones (en local, avec `requirements-dl.txt`) |
| GET | /metrics | Mesures pour Prometheus |

Un exemple d'entrée et de sortie se trouve dans `models/best_model/sample_io.json`.
Une variable manquante, en trop ou non numérique donne une erreur 422.

## Lancer en local

```
pip install -r requirements.txt
pip install -r requirements-ml.txt
uvicorn src.api.main:app --reload
```

Documentation interactive : http://127.0.0.1:8000/docs

## Lancer avec Docker

```
docker build -t defectpredict-api .
docker run --rm -p 8000:8000 defectpredict-api
```
