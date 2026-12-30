# Stratégie de Surveillance, Fiabilité & Maintenance — DefectPredict

**Responsable :** Sandra Aifa — *Reliability & Monitoring Lead*
**Alignement :** `docs/data_contract.md` v1.0.1 · `models/best_model/monitoring_reference.json` (`XGB_Reg_27_SqrtBalanced`, `dvc:2df48cdc8392`) · `src/api/main.py`

---

## 1. Sources de référence (alignées sur `main`)

| Ensemble | Fichier | Lignes | Rôle dans le monitoring |
| :--- | :--- | ---: | :--- |
| **Référence** | `data/processed/X_train.csv` + `y_train.csv` | **1 552** | Distribution de référence (80 %, stratifié, `random_state=42`) |
| **Test stable** | `data/processed/X_test.csv` + `y_test.csv` | **389** | Vérification de base : **aucun drift réel attendu** |
| **Drift simulé** | `data/processed/current_data_drifted.csv` | **389** | Validation des alertes (dérive réaliste respectant les 47 règles physiques) |
| **Baseline ML** | `models/best_model/monitoring_reference.json` | — | Métriques réelles de `XGB_Reg_27_SqrtBalanced` et seuils de chute `-0.05` |

### Points d'attention issus des rapports qualité & ML
* **2 lignes incohérentes connues dans le train** (`row_id` **518** et **591**, classe `K_Scatch`) : conservées et signalées — aucune dans le test.
* **Déséquilibre important (rapport ≈ 12,2)** : `Other_Faults` (538 train) vs `Dirtiness` (**11** en test) et `Stains` (**14** en test). Une seule erreur sur ces classes rares fait varier leur rappel de **7 à 9 points**.
* **9 variables redondantes** (ex. `LogOfAreas = log10(Pixels_Areas)`, `TypeOfSteel_A400 = 1 - TypeOfSteel_A300`).
* **47 règles physiques (`src/data/schema.py`)** : vérifiées automatiquement par `src/monitoring/quality_check.py`.

---

## 2. Indicateurs surveillés (KPI) et seuils calibrés sur le modèle réel

La baseline réelle de `XGB_Reg_27_SqrtBalanced` sur `X_test` (`n=389`) est :
`Accuracy = 0.7995` · `Macro Recall = 0.8251` · `Macro F1 = 0.8266` *(objectifs initiaux indicatifs : 0.90 / 0.85 / 0.85)*.
Conformément à `monitoring_reference.json`, les seuils d'alerte sont fixés en **chute relative** : **`-0.05` = WARNING**, **`-0.10` = CRITICAL**.

| Catégorie | Métrique | Source | Baseline (`X_test`) | Warning | Critical |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Qualité données** | Violations schéma (47 règles + NaN) | `quality_check.py` | `0` | — | `> 0` violation |
| **Data Drift** | Part des features en dérive | Evidently AI | `< 25 %` | `≥ 25 %` | `≥ 50 %` |
| **Performance ML** | Accuracy globale | `monitoring_reference.json` / MLflow | `0.7995` | `< 0.7495` | `< 0.6995` |
| **Performance ML** | **Macro Recall** *(prioritaire)* | `monitoring_reference.json` / MLflow | `0.8251` | `< 0.7751` | `< 0.7251` |
| **Performance ML** | Macro F1-score | `monitoring_reference.json` / MLflow | `0.8266` | `< 0.7766` | `< 0.7266` |
| **Système / API** | Latence de prédiction (p95) | Prometheus (`Histogram`) | — | `> 2.0 s` | `> 5.0 s` |
| **Système / API** | Taux d'erreur `/predict` | Prometheus (`Counter`) | — | `> 2 %` | `> 5 %` |
| **Système / API** | Disponibilité de l'API | Prometheus (`up`) | — | — | `up == 0` (> 1 min) |

---

## 3. État d'intégration sur `main` (au 28/12/2026)

| Module | État sur `main` | Intégration monitoring |
| :--- | :---: | :--- |
| **Data & Pipeline (`src/data/`, DVC)** | ✅ Fusionné | Aligné à 100 % (`config.py`, `quality_check.py`, `simulate_drift.py`) |
| **ML & MLflow (`models/best_model/`, `src/models/`)** | ✅ Fusionné (PR #7) | Aligné sur `monitoring_reference.json` (`XGB_Reg_27_SqrtBalanced`) |
| **Serving & CI/CD (`src/api/main.py`, Docker, CI)** | ✅ Fusionné (PR #2–#6) | `src/api/main.py` importe déjà `export_metrics` et `record_api_request` depuis `src.monitoring.metrics` |
| **Reliability & Monitoring (`src/monitoring/`, `monitoring/`)** | ✅ Fusionné (PR #1) | Mise à jour finale calibrée sur la baseline réelle + Dashboard v2.0 |

### Points d'attention restants côté API / Docker (non bloquants pour le monitoring)
* `src/api/main.py` : `/predict` renvoie encore `503 Modèle non disponible` — à brancher sur `models/best_model/model.joblib` puis appeler `record_prediction(...)` et `PredictionTimer()`.
* `requirements-api.txt` : ajouter `prometheus-client>=0.20.0` (nécessaire pour l'import `src.monitoring.metrics` dans l'image Docker).
* `Dockerfile` : corriger la ligne `WORKDIR /appdocker run --rm -p 8000:8000 defectpredict-api` en `WORKDIR /app`.
