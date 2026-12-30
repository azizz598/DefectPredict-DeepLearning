# Script d'installation et d'exécution locale (Windows PowerShell) — Sandra Aifa
# Usage : .\setup_local.ps1
# Mode hors-ligne : .\setup_local.ps1 -Synthetic

param(
    [switch]$Synthetic
)

$ErrorActionPreference = "Stop"

Write-Host "=== DefectPredict — Monitoring (Sandra Aifa) ===" -ForegroundColor Cyan

# 1. Vérifie que Python est installé
$pythonCmd = Get-Command py -ErrorAction SilentlyContinue
if (-not $pythonCmd) {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
}
if (-not $pythonCmd) {
    Write-Host "Python n'est pas installé. Lance d'abord :" -ForegroundColor Red
    Write-Host "  winget install -e --id Python.Python.3.12" -ForegroundColor Yellow
    exit 1
}

# 2. Crée et active l'environnement virtuel
if (-not (Test-Path ".venv")) {
    Write-Host "[1/4] Création de l'environnement virtuel .venv..." -ForegroundColor Green
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.12 -m venv .venv
    } else {
        python -m venv .venv
    }
}

$venvPython = ".\.venv\Scripts\python.exe"

# 3. Installe les dépendances
Write-Host "[2/4] Installation des dépendances..." -ForegroundColor Green
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements-monitoring.txt

# 4. Exécute les tests unitaires
Write-Host "[3/4] Lancement des tests unitaires pytest..." -ForegroundColor Green
& $venvPython -m pytest tests/test_monitoring.py -v

# 5. Exécute le pipeline complet de monitoring (Evidently AI + Alertes + Synthèse)
Write-Host "[4/4] Exécution du pipeline complet de monitoring..." -ForegroundColor Green
if ($Synthetic) {
    & $venvPython -m src.monitoring.run_pipeline --synthetic
} else {
    & $venvPython -m src.monitoring.run_pipeline
}

Write-Host "`nTerminé ! Ouvre monitoring/reports/ pour voir les rapports HTML, JSON et Markdown." -ForegroundColor Cyan
