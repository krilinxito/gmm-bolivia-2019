# GMM Bolivia 2019 — Detección de Anomalías Electorales

Proyecto de minería de datos que aplica **Gaussian Mixture Models (GMM)** para detectar anomalías estadísticas en las actas de las elecciones generales de Bolivia 2019, comparando los datos del TREP (conteo rápido) con el cómputo oficial.

---

## Requisitos

- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) o Anaconda
- Conexión a Internet (para la descarga de datos reales)
- `unrar` o `7z` instalado (opcional, solo para Fuente 3)

---

## Instalación

```bash
# Clonar/descomprimir el proyecto y entrar al directorio
cd gmm-bolivia-2019

# Crear el entorno conda
conda env create -f environment.yml

# Activar el entorno
conda activate gmm-bolivia
```

---

## Uso

### Opción A — Script completo (recomendado)

```bash
chmod +x run.sh
./run.sh
```

Este script ejecuta en orden: activar entorno → descargar datos → ejecutar notebook → iniciar Flask.

### Opción B — Paso a paso

```bash
conda activate gmm-bolivia

# 1. Descargar datos
python download_data.py

# 2. Ejecutar notebook (análisis + gráficos)
jupyter nbconvert --to notebook --execute analisis_gmm_bolivia.ipynb \
    --output analisis_gmm_bolivia_ejecutado.ipynb

# 3. Iniciar dashboard Flask
cd app && python app.py
```

Abrir en el navegador: **http://localhost:5000**

### Opción C — Notebook interactivo

```bash
conda activate gmm-bolivia
jupyter notebook analisis_gmm_bolivia.ipynb
```

---

## Fuentes de datos

El script `download_data.py` intenta las siguientes fuentes en orden de prioridad:

| # | Fuente | Descripción |
|---|--------|-------------|
| 1 | [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/SGOFSC) | Dataset OAS/Nooruddin (23 MB, TSV) |
| 2 | [GitHub ViscidKonrad](https://github.com/ViscidKonrad/Bolivia-Elections-2019) | XLSX TREP + cómputo (merge por NumMesa) |
| 3 | GitHub RAR | Archivos originales OEP (48 MB, requiere unrar) |
| 4 | Dataverse listing | Fallback al listado completo del dataset |
| 5 | Sintético | Generado con distribuciones realistas (34.555 mesas) |

---

## Estructura del proyecto

```
gmm-bolivia-2019/
├── environment.yml                    ← Entorno conda
├── download_data.py                   ← Script de descarga de datos
├── analisis_gmm_bolivia.ipynb         ← Notebook principal
├── analisis_gmm_bolivia_ejecutado.ipynb  ← Generado al ejecutar
├── run.sh                             ← Script de ejecución completo
├── README.md
├── data/
│   ├── raw/                           ← Datos crudos descargados
│   └── outputs/                       ← Resultados del análisis
│       ├── actas_con_anomalias.csv
│       ├── resultados_gmm.json
│       ├── scatter_anomalias.html
│       ├── distribucion_departamentos.html
│       ├── log_prob_distribucion.html
│       ├── timeline_computo.html
│       └── heatmap_features.html
└── app/
    ├── app.py                         ← Servidor Flask
    └── templates/
        └── index.html                 ← Dashboard interactivo
```

---

## Notas académicas

- GMM detecta **anomalías estadísticas**, no fraude electoral.
- El umbral del percentil 5 clasifica por definición al ~5% de actas como atípicas.
- El debate OEA vs. CEPR sobre las elecciones bolivianas de 2019 sigue siendo objeto de discusión académica.
- Para análisis reproducible, se recomienda usar los datos del Harvard Dataverse (Fuente 1).
