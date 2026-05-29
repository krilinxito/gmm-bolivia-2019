#!/bin/bash
set -e

echo "=== Proyecto GMM Bolivia 2019 ==="

echo ""
echo "[1/4] Activando entorno conda..."
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gmm-bolivia

echo ""
echo "[2/4] Descargando datos..."
python download_data.py

echo ""
echo "[3/4] Ejecutando análisis en notebook..."
jupyter nbconvert \
    --to notebook \
    --execute analisis_gmm_bolivia.ipynb \
    --output analisis_gmm_bolivia_ejecutado.ipynb \
    --ExecutePreprocessor.timeout=600

echo ""
echo "[4/4] Iniciando servidor Flask..."
echo "Dashboard disponible en http://localhost:5000"
cd app && python app.py
