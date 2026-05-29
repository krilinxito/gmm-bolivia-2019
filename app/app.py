import os
import json

import pandas as pd
from flask import Flask, abort, jsonify, render_template, send_from_directory
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "outputs"))

GRAFICOS_PERMITIDOS = {
    "scatter_anomalias",
    "distribucion_departamentos",
    "log_prob_distribucion",
    "timeline_computo",
    "heatmap_features",
}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/resultados")
def resultados():
    path = os.path.join(BASE, "resultados_gmm.json")
    if not os.path.exists(path):
        return jsonify({"error": "Ejecute el notebook primero para generar resultados."}), 404
    with open(path, encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/anomalias")
def anomalias():
    path = os.path.join(BASE, "actas_con_anomalias.csv")
    if not os.path.exists(path):
        return jsonify({"error": "Archivo no encontrado. Ejecute el notebook primero."}), 404
    df = pd.read_csv(path, low_memory=False)
    cols = ["mesa_id", "departamento", "municipio", "diff_MAS", "diff_CC", "pct_MAS", "log_prob"]
    cols_ok = [c for c in cols if c in df.columns]
    mask = df["es_anomalia"].astype(bool) if "es_anomalia" in df.columns else pd.Series(False, index=df.index)
    registros = df[mask][cols_ok].head(500).to_dict(orient="records")
    return jsonify(registros)


@app.route("/api/todas")
def todas():
    path = os.path.join(BASE, "actas_con_anomalias.csv")
    if not os.path.exists(path):
        return jsonify({"error": "Archivo no encontrado."}), 404
    df = pd.read_csv(path, low_memory=False)
    muestra = df.sample(min(2000, len(df)), random_state=42)
    return jsonify(muestra.to_dict(orient="records"))


@app.route("/graficos/<nombre>")
def graficos(nombre):
    nombre_sin_ext = nombre.replace(".html", "")
    if nombre_sin_ext not in GRAFICOS_PERMITIDOS:
        abort(404)
    fname = nombre_sin_ext + ".html"
    fpath = os.path.join(BASE, fname)
    if not os.path.exists(fpath):
        return f"<h2 style='font-family:sans-serif;color:#888'>Gráfico no disponible.<br>Ejecute el notebook primero.</h2>", 200
    return send_from_directory(BASE, fname)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
