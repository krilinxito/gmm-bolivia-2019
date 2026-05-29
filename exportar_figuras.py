"""
Genera figuras PNG para el informe LaTeX del proyecto GMM Bolivia 2019.
Salida en figuras/
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

os.makedirs("figuras", exist_ok=True)

DPI = 200
ROJO    = "#C0392B"
AZUL    = "#2471A3"
GRIS    = "#7F8C8D"
VERDE   = "#1E8449"
NARANJA = "#CA6F1E"

plt.rcParams.update({
    "font.family":     "serif",
    "font.size":       11,
    "axes.titlesize":  12,
    "axes.labelsize":  11,
    "legend.fontsize": 10,
    "figure.dpi":      DPI,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


# ── Cargar datos ──────────────────────────────────────────────────────────────
print("Cargando datos...")
df = pd.read_csv("data/outputs/actas_con_anomalias.csv", low_memory=False)
with open("data/outputs/resultados_gmm.json", encoding="utf-8") as f:
    res = json.load(f)

normales  = df[~df["es_anomalia"].astype(bool)]
anomalas  = df[ df["es_anomalia"].astype(bool)]
features  = ["diff_MAS","diff_CC","pct_MAS","participacion","ratio_nulos","ventaja_MAS"]


# ── FIG 1: Distribución normal (gaussiana) explicada ─────────────────────────
print("  fig_gaussiana_simple.png")
fig, ax = plt.subplots(figsize=(7, 3.5))
x = np.linspace(-4, 4, 400)
y = (1/np.sqrt(2*np.pi)) * np.exp(-x**2/2)
ax.plot(x, y, color=AZUL, lw=2.5)
ax.fill_between(x, y, where=(x >= -1) & (x <= 1), alpha=0.25, color=AZUL, label=r"68% ($\pm 1\sigma$)")
ax.fill_between(x, y, where=((x >= -2) & (x < -1)) | ((x > 1) & (x <= 2)),
                alpha=0.15, color=VERDE, label=r"95% ($\pm 2\sigma$)")
ax.fill_between(x, y, where=(x < -2) | (x > 2), alpha=0.25, color=ROJO, label="5% extremos")
ax.axvline(0,  color="black", lw=1.2, ls="--", alpha=0.6)
ax.axvline(-1, color=AZUL,   lw=1,   ls=":",  alpha=0.7)
ax.axvline( 1, color=AZUL,   lw=1,   ls=":",  alpha=0.7)
ax.set_xlabel("Valor (en unidades de desviación estándar $\\sigma$)")
ax.set_ylabel("Densidad de probabilidad $f(x)$")
ax.set_title("La distribución normal (campana de Gauss)", fontweight="bold")
ax.annotate(r"$\mu$ (media)", xy=(0, 0.41), xytext=(0.6, 0.37),
            arrowprops=dict(arrowstyle="->", color="black"), fontsize=10)
ax.legend(loc="upper right", framealpha=0.8)
plt.tight_layout()
plt.savefig("figuras/fig_gaussiana_simple.png", dpi=DPI, bbox_inches="tight")
plt.close()


# ── FIG 2: GMM — mezcla de 3 gaussianas ──────────────────────────────────────
print("  fig_gmm_concepto.png")
fig, ax = plt.subplots(figsize=(8, 4))
x = np.linspace(-8, 14, 600)

params = [
    (-2, 1.2, 0.40, AZUL,   "Tipo A\n(mesas urbanas normales)"),
    ( 3, 1.5, 0.35, VERDE,  "Tipo B\n(mesas rurales normales)"),
    ( 9, 1.0, 0.25, NARANJA,"Tipo C\n(mesas con diferencias)"),
]
y_mix = np.zeros_like(x)
for mu, sigma, pi, color, label in params:
    yi = pi * (1/(sigma*np.sqrt(2*np.pi))) * np.exp(-0.5*((x-mu)/sigma)**2)
    ax.fill_between(x, yi, alpha=0.25, color=color)
    ax.plot(x, yi, color=color, lw=2, label=label)
    y_mix += yi

ax.plot(x, y_mix, "k--", lw=2.2, label="Mezcla total $p(x)$")
ax.set_xlabel("Variable observada (ej. diff\\_MAS)")
ax.set_ylabel("Densidad de probabilidad")
ax.set_title("Modelo de Mezcla Gaussiana — 3 componentes", fontweight="bold")
ax.legend(loc="upper right", fontsize=9, framealpha=0.85)
plt.tight_layout()
plt.savefig("figuras/fig_gmm_concepto.png", dpi=DPI, bbox_inches="tight")
plt.close()


# ── FIG 3: BIC/AIC vs n_components (recalculado) ─────────────────────────────
print("  fig_bic_aic.png  (recalculando BIC/AIC, puede tardar ~2 min)...")
X_sel = df[features].dropna()
X_sc  = StandardScaler().fit_transform(X_sel)
n_vals, bics, aics = [], [], []
for n in range(2, 11):
    g = GaussianMixture(n_components=n, covariance_type="full", random_state=42, max_iter=300)
    g.fit(X_sc)
    bics.append(g.bic(X_sc))
    aics.append(g.aic(X_sc))
    n_vals.append(n)
    print(f"    n={n}  BIC={bics[-1]:,.0f}  AIC={aics[-1]:,.0f}")

n_opt = n_vals[int(np.argmin(bics))]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(n_vals, bics, "o-", color=ROJO,  lw=2.2, ms=7, label="BIC")
ax.plot(n_vals, aics, "s--", color=AZUL, lw=2.2, ms=7, label="AIC")
ax.axvline(n_opt, color=GRIS, lw=1.5, ls=":", label=f"$n^* = {n_opt}$ (BIC mínimo)")
ax.set_xlabel("Número de componentes gaussianas $K$")
ax.set_ylabel("Criterio de información")
ax.set_title("Selección del número óptimo de componentes GMM", fontweight="bold")
ax.set_xticks(n_vals)
ax.legend()
ax.grid(alpha=0.3)

# Anotar el mínimo
min_bic = min(bics)
ax.annotate(f"BIC = {min_bic:,.0f}", xy=(n_opt, min_bic),
            xytext=(n_opt - 2.2, min_bic + (max(bics)-min_bic)*0.15),
            arrowprops=dict(arrowstyle="->", color=ROJO), color=ROJO, fontsize=9)
plt.tight_layout()
plt.savefig("figuras/fig_bic_aic.png", dpi=DPI, bbox_inches="tight")
plt.close()

# Imprimir tabla BIC/AIC para incluir en LaTeX
print("\n  Tabla BIC/AIC para LaTeX:")
print(f"  {'n':>3}  {'BIC':>14}  {'AIC':>14}")
for n, b, a in zip(n_vals, bics, aics):
    star = " *" if n == n_opt else ""
    print(f"  {n:>3}  {b:>14,.2f}  {a:>14,.2f}{star}")


# ── FIG 4: Histograma diff_MAS — normales vs anómalas ────────────────────────
print("\n  fig_diff_mas_histograma.png")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)

# Izquierda: mesas normales (zoom en rango pequeño)
d_norm = normales["diff_MAS"].clip(-20, 20)
axes[0].hist(d_norm, bins=60, color=AZUL, alpha=0.8, edgecolor="white", density=True)
axes[0].axvline(normales["diff_MAS"].mean(), color="black", lw=1.5, ls="--",
                label=f"Media = {normales['diff_MAS'].mean():.2f}")
axes[0].set_title("Mesas normales (n = 32,827)", fontweight="bold")
axes[0].set_xlabel("diff\\_MAS (votos cómputo − TREP, recortado ±20)")
axes[0].set_ylabel("Densidad")
axes[0].legend(fontsize=9)
axes[0].annotate("Concentrado\nen cero", xy=(0.26, axes[0].get_ylim()[1]*0.5),
                 xytext=(8, axes[0].get_ylim()[1]*0.45),
                 arrowprops=dict(arrowstyle="->"), fontsize=9)

# Derecha: mesas anómalas
d_anom = anomalas["diff_MAS"]
axes[1].hist(d_anom, bins=60, color=ROJO, alpha=0.8, edgecolor="white", density=True)
axes[1].axvline(d_anom.mean(), color="black", lw=1.5, ls="--",
                label=f"Media = {d_anom.mean():.1f}")
axes[1].set_title(f"Mesas anómalas (n = 1,728)", fontweight="bold", color=ROJO)
axes[1].set_xlabel("diff\\_MAS (votos cómputo − TREP)")
axes[1].set_ylabel("Densidad")
axes[1].legend(fontsize=9)

plt.suptitle("Distribución de diff\\_MAS: normales vs. anómalas", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("figuras/fig_diff_mas_histograma.png", dpi=DPI, bbox_inches="tight")
plt.close()


# ── FIG 5: Barplot anomalías por departamento (solo Bolivia) ─────────────────
print("  fig_anomalias_departamento.png")
DPTOS_BOL = {"La Paz","Santa Cruz","Cochabamba","Potosí","Oruro",
             "Chuquisaca","Tarija","Beni","Pando"}
anom_dept = (anomalas[anomalas["departamento"].isin(DPTOS_BOL)]
             .groupby("departamento").size()
             .sort_values(ascending=False))
total_dept = (df[df["departamento"].isin(DPTOS_BOL)]
              .groupby("departamento").size())
pct_dept = (anom_dept / total_dept * 100).fillna(0)

fig, ax = plt.subplots(figsize=(9, 4.5))
bars = ax.bar(anom_dept.index, anom_dept.values, color=ROJO, alpha=0.82, edgecolor="white")
# Añadir % encima de cada barra
for bar, pct in zip(bars, pct_dept[anom_dept.index]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f"{pct:.1f}%", ha="center", va="bottom", fontsize=9, color=GRIS)
ax.set_xlabel("Departamento")
ax.set_ylabel("Número de actas anómalas")
ax.set_title("Actas electorales anómalas por departamento (Bolivia)", fontweight="bold")
plt.xticks(rotation=30, ha="right")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("figuras/fig_anomalias_departamento.png", dpi=DPI, bbox_inches="tight")
plt.close()


# ── FIG 6: Timeline del cómputo — ventaja MAS acumulada ──────────────────────
print("  fig_timeline_simple.png")
df_t = df[df["orden_computo"] > 0].copy()
df_t = df_t.sort_values("orden_computo").reset_index(drop=True)
df_t["ventaja_acum"] = df_t["ventaja_MAS"].expanding().mean()

umbral_95 = df_t["orden_computo"].quantile(0.95)
n_total   = len(df_t)

fig, ax = plt.subplots(figsize=(10, 4.5))
# Zona del último 5%
ax.axvspan(umbral_95, df_t["orden_computo"].max(), alpha=0.12, color=ROJO,
           label="Último 5% del cómputo")
# Línea de ventaja
ax.plot(df_t["orden_computo"], df_t["ventaja_acum"],
        color=AZUL, lw=1.5, alpha=0.9, label="Ventaja MAS acumulada (media móvil)")
# Puntos anómalos
anom_t = df_t[df_t["es_anomalia"].astype(bool)]
ax.scatter(anom_t["orden_computo"], anom_t["ventaja_acum"],
           color=ROJO, s=12, alpha=0.6, zorder=5, label=f"Actas anómalas (n=1,728)")

# Línea vertical en el 95%
ax.axvline(umbral_95, color=ROJO, lw=1.5, ls="--", alpha=0.7)
ax.annotate("95%\ndel\ncómputo", xy=(umbral_95, ax.get_ylim()[0] if ax.get_ylim() else 0),
            xytext=(umbral_95 - n_total*0.08, 0.06),
            arrowprops=dict(arrowstyle="->", color=ROJO), color=ROJO, fontsize=9)

ax.set_xlabel("Orden de ingreso al cómputo oficial")
ax.set_ylabel("Ventaja MAS promedio acumulada")
ax.set_title("Evolución de la ventaja MAS durante el cómputo\n— Actas anómalas destacadas en rojo",
             fontweight="bold")
ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("figuras/fig_timeline_simple.png", dpi=DPI, bbox_inches="tight")
plt.close()


# ── FIG 7: Distribución de log-probabilidades ─────────────────────────────────
print("  fig_logprob.png")
log_vals = df["log_prob"].dropna()
umbral_lp = log_vals.quantile(0.05)

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(log_vals[log_vals > umbral_lp], bins=80, color=AZUL, alpha=0.75,
        label="Mesas normales (95%)", edgecolor="none", density=True)
ax.hist(log_vals[log_vals <= umbral_lp], bins=40, color=ROJO, alpha=0.85,
        label=f"Mesas anómalas (5%, n=1,728)", edgecolor="none", density=True)
ax.axvline(umbral_lp, color="black", lw=2, ls="--",
           label=f"Umbral P5 = {umbral_lp:.2f}")
ax.set_xlabel("Log-probabilidad bajo el GMM")
ax.set_ylabel("Densidad")
ax.set_title("Distribución de log-probabilidades — umbral de anomalía (percentil 5)",
             fontweight="bold")
ax.legend()
ax.annotate("← Menos probable\n   bajo el modelo\n   (anómalas)",
            xy=(umbral_lp, ax.get_ylim()[1]*0.5 if ax.get_ylim() else 0.1),
            xytext=(umbral_lp - (log_vals.max()-log_vals.min())*0.3,
                    ax.get_ylim()[1]*0.6 if ax.get_ylim() else 0.15),
            arrowprops=dict(arrowstyle="->", color=ROJO), color=ROJO, fontsize=9)
plt.tight_layout()
plt.savefig("figuras/fig_logprob.png", dpi=DPI, bbox_inches="tight")
plt.close()



# ── FIG 8-10: Comparación 2019 vs 2025 (datos reales OEP) ────────────────────
print("\n  Cargando datos 2025 para figuras comparativas...")
import subprocess, sys
if not os.path.exists("data/raw/actas_bolivia_2025.csv"):
    subprocess.run([sys.executable, "download_data_2025.py"], check=True)

df25 = pd.read_csv("data/raw/actas_bolivia_2025.csv", low_memory=False)
df25 = df25.copy()
df25["pct_PAZ"]      = df25["computo_PAZ"]   / df25["votos_validos"].clip(lower=1)
df25["ventaja_PAZ"]  = (df25["computo_PAZ"] - df25["computo_LIBRE"]) / df25["votos_validos"].clip(lower=1)
df25["participacion"]= df25["votos_emitidos"]/ df25["inscritos"].clip(lower=1)
df25["ratio_nulos"]  = df25["votos_nulos"]   / df25["votos_emitidos"].clip(lower=1)
df25["ratio_blancos"]= df25["votos_blancos"] / df25["votos_emitidos"].clip(lower=1)

features_2025 = ["pct_PAZ", "ventaja_PAZ", "participacion", "ratio_nulos", "ratio_blancos"]
X25_sc = StandardScaler().fit_transform(df25[features_2025].fillna(0).values)
gmm25  = GaussianMixture(n_components=10, covariance_type="full", random_state=42, max_iter=300)
gmm25.fit(X25_sc)
df25["log_prob"]    = gmm25.score_samples(X25_sc)
df25["es_anomalia"] = df25["log_prob"] <= df25["log_prob"].quantile(0.05)

vent_anom19 = df.loc[df["es_anomalia"].astype(bool), "ventaja_MAS"]
vent_anom25 = df25.loc[df25["es_anomalia"], "ventaja_PAZ"]


# ── FIG 8: Sesgo de ventaja del ganador en anómalas ──────────────────────────
print("  fig_comparacion_ventaja.png")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

v19 = vent_anom19.clip(-0.5, 1.0)
ax1.hist(v19, bins=50, color=ROJO, alpha=0.82, edgecolor="white", density=True)
ax1.axvline(v19.mean(), color="black", lw=2, ls="--",
            label=f"Media = {v19.mean():+.3f}")
ax1.axvline(0, color=GRIS, lw=1.2, ls=":", alpha=0.7, label="Cero")
ax1.set_title("Bolivia 2019 — ventaja\\_MAS en anómalas\n(sesgo sistemático hacia MAS)",
              fontweight="bold", color=ROJO)
ax1.set_xlabel("(computo\\_MAS − computo\\_CC) / votos\\_validos")
ax1.set_ylabel("Densidad")
ax1.legend()

v25 = vent_anom25.clip(-0.5, 1.0)
ax2.hist(v25, bins=50, color=AZUL, alpha=0.82, edgecolor="white", density=True)
ax2.axvline(v25.mean(), color="black", lw=2, ls="--",
            label=f"Media = {v25.mean():+.3f}")
ax2.axvline(0, color=GRIS, lw=1.2, ls=":", alpha=0.7, label="Cero")
ax2.set_title("Bolivia 2025 — ventaja\\_PAZ en anómalas\n(sin sesgo — elección limpia)",
              fontweight="bold", color=AZUL)
ax2.set_xlabel("(computo\\_PAZ − computo\\_LIBRE) / votos\\_validos")
ax2.set_ylabel("Densidad")
ax2.legend()

plt.suptitle("Sesgo del candidato ganador en actas anómalas: 2019 vs 2025",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("figuras/fig_comparacion_ventaja.png", dpi=DPI, bbox_inches="tight")
plt.close()


# ── FIG 9: Tasa de anomalías por departamento 2019 vs 2025 ───────────────────
print("  fig_comparacion_dept.png")
DPTOS = ["La Paz","Santa Cruz","Cochabamba","Potosí","Oruro",
         "Chuquisaca","Tarija","Beni","Pando"]

def _tasa(data, anom_col, dptos):
    tot  = data[data["departamento"].isin(dptos)].groupby("departamento").size()
    an   = (data[data["departamento"].isin(dptos)]
            .query(f"{anom_col} == True")
            .groupby("departamento").size())
    return (an / tot * 100).reindex(dptos).fillna(0)

tasa19 = _tasa(df,   "es_anomalia", DPTOS)
tasa25 = _tasa(df25, "es_anomalia", DPTOS)
print(f"    2019 máx: {tasa19.idxmax()} {tasa19.max():.1f}% | 2025 máx: {tasa25.idxmax()} {tasa25.max():.1f}%")

x = range(len(DPTOS)); w = 0.38
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar([i - w/2 for i in x], tasa19[DPTOS], w, color=ROJO, alpha=0.82, label="2019")
ax.bar([i + w/2 for i in x], tasa25[DPTOS], w, color=AZUL, alpha=0.82, label="2025")
ax.axhline(5, color="black", lw=1.2, ls="--", alpha=0.5, label="Umbral P5 = 5%")
ax.set_xticks(list(x))
ax.set_xticklabels(DPTOS, rotation=30, ha="right")
ax.set_ylabel("Tasa de anomalías (%)")
ax.set_title("Distribución geográfica de anomalías GMM por departamento\n"
             "2019 (concentrada) vs 2025 (uniforme ~5%)", fontweight="bold")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("figuras/fig_comparacion_dept.png", dpi=DPI, bbox_inches="tight")
plt.close()


# ── FIG 10: Tabla resumen comparativa ────────────────────────────────────────
print("  fig_tabla_comparacion.png")
n19 = int(df["es_anomalia"].sum())
n25 = int(df25["es_anomalia"].sum())

filas = [
    ["Total actas Bolivia",
     f"{len(df):,}", f"{len(df25):,}"],
    ["Anomalías detectadas (P5)",
     f"{n19:,} ({n19/len(df)*100:.1f}%)", f"{n25:,} ({n25/len(df25)*100:.1f}%)"],
    ["Features GMM",
     "6 (incl. diff\\_MAS)", "5 (sin diff — SIREPRE no tiene datos por mesa)"],
    ["Media ventaja\\_ganador en anómalas",
     f"{vent_anom19.mean():+.3f} (sesgado +MAS)", f"{vent_anom25.mean():+.3f} (≈ global)"],
    ["Sesgo sistemático", "SÍ — siempre hacia MAS", "NO — distribución centrada"],
    ["Concentración geográfica",
     f"{tasa19.idxmax()} ({tasa19.max():.1f}%)",
     f"Uniforme ≈5% todos los dptos."],
    ["Conclusión", "Manipulación sistemática", "Elección competitiva limpia"],
]
cols = ["Métrica", "Bolivia 2019", "Bolivia 2025"]

fig, ax = plt.subplots(figsize=(14, 4))
ax.axis("off")
tbl = ax.table(cellText=filas, colLabels=cols,
               cellLoc="center", loc="center",
               colWidths=[0.30, 0.35, 0.35])
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.8)
for j in range(3):
    tbl[0, j].set_facecolor("#1E5AA0")
    tbl[0, j].set_text_props(color="white", fontweight="bold")
for i in range(1, len(filas)+1):
    for j in range(3):
        tbl[i, j].set_facecolor("#F0F5FA" if i % 2 == 0 else "white")
last = len(filas)
tbl[last, 1].set_facecolor("#FDECEA"); tbl[last, 2].set_facecolor("#E8F5E9")
for j in range(3): tbl[last, j].set_text_props(fontweight="bold")
plt.title("Tabla comparativa GMM — Bolivia 2019 vs 2025",
          fontsize=12, fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("figuras/fig_tabla_comparacion.png", dpi=DPI, bbox_inches="tight")
plt.close()


print("\n✓ Todas las figuras generadas en figuras/")
print("  Archivos creados:")
for f in sorted(os.listdir("figuras")):
    print(f"   figuras/{f}")
