"""
Carga datos oficiales de la segunda vuelta (ballotage) Bolivia 2025.

Fuente: CSV oficial del OEP descargado manualmente desde computo2025-2v.oep.org.bo
  - Archivo: EG2025_2v_*.csv en data/raw/
  - 34,026 actas de Bolivia (CodigoPais == 32)
  - Candidatos: PDC (Paz Pereira) vs LIBRE (Quiroga)

Nota sobre el SIREPRE:
  El portal sirepre2025-1v.oep.org.bo expone una API REST (POST
  /api/v1/resultados/presidente/nacional) que acepta filtros por
  idDepartamento e idCircunscripcion, pero el nivel más granular disponible
  es la circunscripción (~70 unidades). No existe endpoint por mesa ni
  municipio, por lo que es imposible calcular diff_PAZ = computo - sirepre
  a nivel de acta. El análisis GMM se realiza únicamente sobre el cómputo
  oficial usando 5 features (sin diff).

Schema de salida:
  mesa_id, departamento, municipio, inscritos,
  computo_PAZ, computo_LIBRE,
  votos_nulos, votos_blancos, votos_emitidos, votos_validos,
  es_rural
"""

import glob
import os
import pandas as pd

os.makedirs("data/raw", exist_ok=True)
OUTPUT_CSV = "data/raw/actas_bolivia_2025.csv"

URBANOS = {
    "La Paz", "El Alto", "Santa Cruz de la Sierra",
    "Cochabamba", "Oruro", "Sucre", "Tarija", "Trinidad", "Cobija",
}


def cargar_eg2025_2v() -> pd.DataFrame:
    patron = "data/raw/EG2025_2v_*.csv"
    archivos = glob.glob(patron)
    if not archivos:
        raise FileNotFoundError(
            f"No se encontró ningún archivo {patron}. "
            "Descargá el CSV de segunda vuelta desde computo2025-2v.oep.org.bo "
            "y ponelo en data/raw/."
        )
    ruta = sorted(archivos)[-1]
    print(f"Leyendo: {ruta}")

    raw = pd.read_csv(ruta, low_memory=False)
    print(f"  Filas totales: {len(raw):,} | Bolivia: {(raw['CodigoPais'] == 32).sum():,}")

    bol = raw[raw["CodigoPais"] == 32].copy()

    df = pd.DataFrame({
        "mesa_id":       bol["CodigoMesa"].astype(str),
        "departamento":  bol["NombreDepartamento"],
        "municipio":     bol["NombreMunicipio"],
        "inscritos":     bol["InscritosHabilitados"],
        "computo_PAZ":   bol["PDC"],
        "computo_LIBRE": bol["LIBRE"],
        "votos_validos": bol["VotoValido"],
        "votos_blancos": bol["VotoBlanco"],
        "votos_nulos":   bol["TotalVotoNulo"],
        "votos_emitidos":bol["VotoEmitido"],
    })

    df["es_rural"] = ~df["municipio"].isin(URBANOS)

    int_cols = ["inscritos", "computo_PAZ", "computo_LIBRE",
                "votos_validos", "votos_blancos", "votos_nulos", "votos_emitidos"]
    for c in int_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    # Garantizar votos_validos > 0
    mask = df["votos_validos"] <= 0
    df.loc[mask, "votos_validos"] = (
        df.loc[mask, "votos_emitidos"]
        - df.loc[mask, "votos_nulos"]
        - df.loc[mask, "votos_blancos"]
    ).clip(lower=1)

    return df.reset_index(drop=True)


def main():
    df = cargar_eg2025_2v()
    df.to_csv(OUTPUT_CSV, index=False)

    total_paz  = df["computo_PAZ"].sum()
    total_lib  = df["computo_LIBRE"].sum()
    total_val  = df["votos_validos"].sum()

    print(f"\n✓ Guardado en {OUTPUT_CSV}")
    print(f"  Actas:          {len(df):,}")
    print(f"  PDC  (Paz):     {total_paz:,}  ({total_paz/total_val*100:.2f}%)")
    print(f"  LIBRE (Quiroga):{total_lib:,}  ({total_lib/total_val*100:.2f}%)")
    print(f"  Participación:  {df['votos_emitidos'].sum()/df['inscritos'].sum()*100:.1f}%")
    print(f"  Nulos:          {df['votos_nulos'].sum()/df['votos_emitidos'].sum()*100:.1f}%")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
