"""
Descarga datos de actas electorales Bolivia 2019.
Intenta fuentes reales en orden de prioridad antes de generar datos sintéticos.
"""

import os
import sys
import subprocess
import requests
import numpy as np
import pandas as pd

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/outputs", exist_ok=True)

OUTPUT_CSV = "data/raw/actas_bolivia_2019.csv"

DEPARTAMENTOS = [
    "La Paz", "Santa Cruz", "Cochabamba", "Potosí",
    "Oruro", "Chuquisaca", "Tarija", "Beni", "Pando"
]

DEPT_PROPS = [0.30, 0.25, 0.17, 0.09, 0.05, 0.05, 0.04, 0.03, 0.02]

MUNICIPIOS = {
    "La Paz":      ["La Paz", "El Alto", "Viacha", "Achacachi", "Batallas", "Caranavi", "Coroico"],
    "Santa Cruz":  ["Santa Cruz de la Sierra", "Warnes", "Montero", "Cotoca", "La Guardia", "Portachuelo"],
    "Cochabamba":  ["Cochabamba", "Quillacollo", "Sacaba", "Colcapirhua", "Punata", "Cliza"],
    "Potosí":      ["Potosí", "Uyuni", "Villazón", "Tupiza", "Llallagua", "Betanzos"],
    "Oruro":       ["Oruro", "Huanuni", "Caracollo", "El Choro", "Challapata"],
    "Chuquisaca":  ["Sucre", "Camargo", "Monteagudo", "Villa Serrano", "Zudáñez"],
    "Tarija":      ["Tarija", "Yacuiba", "Bermejo", "Villamontes", "Entre Ríos"],
    "Beni":        ["Trinidad", "Riberalta", "Guayaramerín", "San Borja", "Rurrenabaque"],
    "Pando":       ["Cobija", "Porvenir", "Filadelfia", "Puerto Rico"],
}


def normalizar_schema(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Normaliza cualquier fuente al schema estándar del proyecto."""
    cols_req = [
        "mesa_id", "departamento", "municipio", "inscritos",
        "trep_MAS", "trep_CC", "trep_otros",
        "computo_MAS", "computo_CC", "computo_otros",
        "votos_nulos", "votos_blancos", "votos_emitidos", "votos_validos",
        "orden_computo", "es_rural",
    ]
    for col in cols_req:
        if col not in df.columns:
            df[col] = 0

    # Derivar votos_validos si falta o es cero
    mask_val = df["votos_validos"] <= 0
    df.loc[mask_val, "votos_validos"] = (
        df.loc[mask_val, "votos_emitidos"]
        - df.loc[mask_val, "votos_nulos"]
        - df.loc[mask_val, "votos_blancos"]
    ).clip(lower=1)

    # es_rural: heurística por departamento/municipio
    urbanos = {
        "La Paz", "El Alto", "Santa Cruz de la Sierra",
        "Cochabamba", "Oruro", "Sucre", "Tarija", "Trinidad", "Cobija",
    }
    if "es_rural" not in df.columns or df["es_rural"].dtype == object:
        df["es_rural"] = ~df["municipio"].isin(urbanos)

    df = df[cols_req].copy()
    df["mesa_id"] = df["mesa_id"].astype(str)
    for c in ["inscritos", "trep_MAS", "trep_CC", "trep_otros",
              "computo_MAS", "computo_CC", "computo_otros",
              "votos_nulos", "votos_blancos", "votos_emitidos", "votos_validos"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    df["orden_computo"] = pd.to_numeric(df["orden_computo"], errors="coerce").fillna(0)
    df["es_rural"] = df["es_rural"].astype(bool)
    print(f"[OK] Fuente: {source} | Filas: {len(df)} | Columnas: {list(df.columns)}")
    print(df.head(3).to_string())
    return df


# ─────────────────────────────────────────────────────────────────
# FUENTE 1: Harvard Dataverse — OAS analysis TAB file (23.2 MB)
# ─────────────────────────────────────────────────────────────────
def _limpiar_nombres(s: pd.Series) -> pd.Series:
    """
    Limpia nombres bolivianos con caracteres U+FFFD (corrupción en fuente Dataverse).
    Usa detección por prefijo porque el resto del nombre es ASCII.
    """
    mapa = {
        r"^Potos": "Potosí",
        r"^Oruro$": "Oruro",
        r"^Tarija$": "Tarija",
        r"^Chuquisaca$": "Chuquisaca",
        r"^Beni$": "Beni",
        r"^Pando$": "Pando",
    }
    limpio = s.astype(str).str.strip()
    # Reemplazar U+FFFD con la letra correcta para casos conocidos
    limpio = limpio.str.replace(r"Potos[�]+", "Potosí", regex=True)
    limpio = limpio.str.replace(r"San Jos[�]+", "San José", regex=True)
    limpio = limpio.str.replace(r"Mart[�]+n", "Martín", regex=True)
    limpio = limpio.str.replace(r"M[�]+xico", "México", regex=True)
    limpio = limpio.str.replace(r"Bogot[�]+", "Bogotá", regex=True)
    return limpio


def _col(df: pd.DataFrame, *names: str) -> pd.Series | None:
    """Buscar columna por nombre exacto (case-insensitive). Devuelve None si no existe."""
    cols_lower = {c.lower(): c for c in df.columns}
    for name in names:
        if name.lower() in cols_lower:
            return df[cols_lower[name.lower()]]
    return None


def _to_int(s) -> pd.Series:
    if s is None:
        return pd.Series(0)
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)


def _parse_nooruddin_tab(df: pd.DataFrame) -> pd.DataFrame | None:
    """
    Convierte el dataset Nooruddin/OAS (Harvard Dataverse TAB) al schema estándar.
    Columnas confirmadas: num_mesa_computo, dep, muni, inscritos_computo,
      mas_trep, cc_trep, mas_computo, cc_computo, nulos_computo, blancos_computo,
      emitidos_computo, validos_computo, NEWcum_ps_natl_share_computo.
    """
    print(f"    Columnas disponibles: {list(df.columns)}")

    mesa_s = _col(df, "num_mesa_computo", "num_mesa_trep")
    if mesa_s is None:
        print("    Columna de mesa no encontrada.")
        return None

    mas_c = _col(df, "mas_computo")
    cc_c  = _col(df, "cc_computo")
    if mas_c is None or cc_c is None:
        print("    Columnas de cómputo (mas_computo / cc_computo) no encontradas.")
        return None

    # Votos de otros partidos en TREP
    trep_others = sum(
        [_to_int(_col(df, p)) for p in
         ["fpv_trep","mts_trep","ucs_trep","x21f_trep","pdc_trep","mnr_trep","pan_bol_trep"]
         if _col(df, p) is not None],
        pd.Series(0, index=df.index)
    )
    # Votos de otros partidos en cómputo
    comp_others = sum(
        [_to_int(_col(df, p)) for p in
         ["fpv_computo","mts_computo","ucs_computo","_21f_computo","pdc_computo","mnr_computo","pan_bol_computo"]
         if _col(df, p) is not None],
        pd.Series(0, index=df.index)
    )

    inscritos_s = _col(df, "inscritos_computo", "inscritos_trep")
    emitidos_s  = _col(df, "emitidos_computo", "emitidos_reales_trep")
    validos_s   = _col(df, "validos_computo", "validos_en_acta_trep")
    nulos_s     = _col(df, "nulos_computo", "nulos_trep")
    blancos_s   = _col(df, "blancos_computo", "blancos_trep")
    dep_s       = _col(df, "dep")
    muni_s      = _col(df, "muni")

    # orden_computo: fracción acumulada del cómputo → rango entero 1..N
    cum_s = _col(df, "NEWcum_ps_natl_share_computo", "cum_ps_natl_share_computo",
                 "OLDcum_ps_natl_share", "cum_ps_natl_share")
    if cum_s is not None:
        orden = pd.to_numeric(cum_s, errors="coerce").rank(method="first").fillna(0).astype(int)
    else:
        orden = pd.Series(range(1, len(df) + 1), index=df.index)

    df2 = pd.DataFrame(index=df.index)
    df2["mesa_id"]       = mesa_s.astype(str)
    df2["departamento"]  = _limpiar_nombres(dep_s)  if dep_s  is not None else pd.Series("Desconocido", index=df.index)
    df2["municipio"]     = _limpiar_nombres(muni_s) if muni_s is not None else pd.Series("Desconocido", index=df.index)
    df2["inscritos"]     = _to_int(inscritos_s)
    df2["trep_MAS"]      = _to_int(_col(df, "mas_trep"))
    df2["trep_CC"]       = _to_int(_col(df, "cc_trep"))
    df2["trep_otros"]    = trep_others.reset_index(drop=True) if hasattr(trep_others, "reset_index") else trep_others
    df2["computo_MAS"]   = _to_int(mas_c)
    df2["computo_CC"]    = _to_int(cc_c)
    df2["computo_otros"] = comp_others.reset_index(drop=True) if hasattr(comp_others, "reset_index") else comp_others
    df2["votos_nulos"]   = _to_int(nulos_s)
    df2["votos_blancos"] = _to_int(blancos_s)
    df2["votos_emitidos"]= _to_int(emitidos_s)
    df2["votos_validos"] = _to_int(validos_s)
    df2["orden_computo"] = orden.values

    return df2.reset_index(drop=True)


def fuente1_dataverse() -> pd.DataFrame | None:
    print("\n[1/5] Intentando Harvard Dataverse (OAS analysis file)...")
    url = "https://dataverse.harvard.edu/api/access/datafile/4095380"
    local = "data/raw/nooruddin_oas.tab"
    try:
        # Reusar archivo ya descargado si existe
        if not os.path.exists(local):
            r = requests.get(url, allow_redirects=True, timeout=120, stream=True)
            r.raise_for_status()
            with open(local, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        df = pd.read_csv(local, sep="\t", low_memory=False, encoding="utf-8")
        return _parse_nooruddin_tab(df)
    except Exception as e:
        print(f"    ERROR Fuente 1: {e}")
        return None


# ─────────────────────────────────────────────────────────────────
# FUENTE 2: GitHub XLSX — TREP + cómputo (merge por NumMesa)
# ─────────────────────────────────────────────────────────────────
def fuente2_github_xlsx() -> pd.DataFrame | None:
    print("\n[2/5] Intentando GitHub ViscidKonrad XLSX (TREP + cómputo)...")
    base = "https://github.com/ViscidKonrad/Bolivia-Elections-2019/raw/master/"
    files = {
        "trep":    ("acta.2019.10.20.19.40.57.xlsx",  "data/raw/acta_trep.xlsx"),
        "computo": ("acta.2019.10.25.21.09.30.xlsx",  "data/raw/acta_computo.xlsx"),
    }
    dfs = {}
    for key, (fname, local) in files.items():
        try:
            r = requests.get(base + fname, allow_redirects=True, timeout=180, stream=True)
            r.raise_for_status()
            with open(local, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            df = pd.read_excel(local, dtype=str)
            print(f"    {key}: {df.shape} columnas={list(df.columns[:10])}")
            dfs[key] = df
        except Exception as e:
            print(f"    ERROR descargando {key}: {e}")

    if len(dfs) < 2:
        print("    No se pudieron descargar ambos archivos XLSX.")
        return None

    try:
        return _merge_trep_computo(dfs["trep"], dfs["computo"])
    except Exception as e:
        print(f"    ERROR en merge XLSX: {e}")
        return None


def _merge_trep_computo(df_trep: pd.DataFrame, df_computo: pd.DataFrame) -> pd.DataFrame:
    """Fusiona archivos TREP y cómputo en el schema estándar."""
    def prep(df, label):
        df = df.copy()
        df.columns = df.columns.str.strip()
        # Filtrar presidencial
        if "Ele" in df.columns:
            df = df[df["Ele"].astype(str).str.contains("Pres", na=False, case=False)]
        if "Est" in df.columns:
            df = df[df["Est"].astype(str).str.contains("Ver|Comput", na=False, case=False)]
        # Convertir NumMesa a numérico
        df["NumMesa"] = pd.to_numeric(df.get("NumMesa", pd.Series(dtype=float)), errors="coerce")
        df = df.dropna(subset=["NumMesa"])
        df["NumMesa"] = df["NumMesa"].astype(int)
        # Detectar columnas de partidos (entre CC e Ins, según Stata: CC-Ins)
        party_cols = [c for c in df.columns if c in {"MAS", "CC", "PANBOL", "p21F", "PDC", "PAN-BOL"}]
        for c in party_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        num_cols = ["Bla", "Nul", "Ins", "Emit"]
        for c in num_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        return df

    t = prep(df_trep,   "trep")
    c = prep(df_computo, "computo")

    merged = pd.merge(c, t, on="NumMesa", suffixes=("_computo", "_trep"), how="inner")

    df2 = pd.DataFrame()
    df2["mesa_id"] = merged["NumMesa"].astype(str)

    def get(col, suffix=""):
        cname = col + suffix
        if cname in merged.columns:
            return merged[cname]
        if col in merged.columns:
            return merged[col]
        return pd.Series(0, index=merged.index)

    df2["departamento"] = get("Dep", "_computo").astype(str).str.strip()
    df2["municipio"]    = get("Muni", "_computo").astype(str).str.strip()
    df2["inscritos"]    = pd.to_numeric(get("Ins", "_computo"), errors="coerce").fillna(0).astype(int)

    df2["trep_MAS"]    = pd.to_numeric(get("MAS", "_trep"),    errors="coerce").fillna(0).astype(int)
    df2["trep_CC"]     = pd.to_numeric(get("CC",  "_trep"),    errors="coerce").fillna(0).astype(int)
    df2["trep_otros"]  = pd.to_numeric(get("PANBOL", "_trep"), errors="coerce").fillna(0).astype(int)

    df2["computo_MAS"]   = pd.to_numeric(get("MAS", "_computo"),    errors="coerce").fillna(0).astype(int)
    df2["computo_CC"]    = pd.to_numeric(get("CC",  "_computo"),    errors="coerce").fillna(0).astype(int)
    df2["computo_otros"] = pd.to_numeric(get("PANBOL", "_computo"), errors="coerce").fillna(0).astype(int)

    df2["votos_nulos"]   = pd.to_numeric(get("Nul", "_computo"), errors="coerce").fillna(0).astype(int)
    df2["votos_blancos"] = pd.to_numeric(get("Bla", "_computo"), errors="coerce").fillna(0).astype(int)
    df2["votos_emitidos"]= pd.to_numeric(get("Emit", "_computo"), errors="coerce").fillna(0).astype(int)
    df2["votos_validos"] = (df2["votos_emitidos"] - df2["votos_nulos"] - df2["votos_blancos"]).clip(lower=1)

    # orden_computo por timestamp de registro en cómputo
    fecha_col = None
    for cname in ["FechaReg_computo", "FechaReg", "VerificadorDate_computo"]:
        if cname in merged.columns:
            fecha_col = cname
            break
    if fecha_col:
        df2["orden_computo"] = pd.to_datetime(merged[fecha_col], errors="coerce").rank(method="first").fillna(0)
    else:
        df2["orden_computo"] = range(1, len(df2) + 1)

    return df2


# ─────────────────────────────────────────────────────────────────
# FUENTE 3: GitHub RAR — archivos OEP originales (48 MB)
# ─────────────────────────────────────────────────────────────────
def fuente3_github_rar() -> pd.DataFrame | None:
    print("\n[3/5] Intentando GitHub RAR (datos_trep_computo_eg2019.rar, 48 MB)...")
    url   = "https://github.com/ViscidKonrad/Bolivia-Elections-2019/raw/master/datos_trep_computo_eg2019.rar"
    local = "data/raw/datos_trep_computo_eg2019.rar"
    dest  = "data/raw/rar_extraido"
    try:
        r = requests.get(url, allow_redirects=True, timeout=300, stream=True)
        r.raise_for_status()
        with open(local, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                f.write(chunk)
        print(f"    RAR descargado ({os.path.getsize(local)//1024//1024} MB)")

        os.makedirs(dest, exist_ok=True)
        extracted = False
        # Intentar con patool
        try:
            import patoollib
            patoollib.extract_archive(local, outdir=dest)
            extracted = True
        except Exception:
            pass
        # Intentar con unrar
        if not extracted:
            result = subprocess.run(
                ["unrar", "e", "-y", local, dest + "/"],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                extracted = True
        # Intentar con 7z
        if not extracted:
            result = subprocess.run(
                ["7z", "e", "-y", local, f"-o{dest}"],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                extracted = True

        if not extracted:
            print("    No se pudo extraer el RAR (unrar/7z/patool no disponibles).")
            return None

        # Buscar los Excel dentro del directorio extraído
        xlsx_files = []
        for root, _, files in os.walk(dest):
            for f in files:
                if f.endswith(".xlsx"):
                    xlsx_files.append(os.path.join(root, f))
        print(f"    XLSX encontrados: {xlsx_files}")

        trep_file    = next((f for f in xlsx_files if "TREP" in f.upper() or "trep" in f), None)
        computo_file = next((f for f in xlsx_files if "Recepcion" in f or "computo" in f.lower()), None)

        if not trep_file or not computo_file:
            print("    No se encontraron archivos TREP/cómputo dentro del RAR.")
            return None

        df_trep    = pd.read_excel(trep_file,    dtype=str)
        df_computo = pd.read_excel(computo_file, dtype=str)
        return _merge_trep_computo(df_trep, df_computo)

    except Exception as e:
        print(f"    ERROR Fuente 3: {e}")
        return None


# ─────────────────────────────────────────────────────────────────
# FUENTE 4: Dataverse dataset listing (fallback)
# ─────────────────────────────────────────────────────────────────
def fuente4_dataverse_listing() -> pd.DataFrame | None:
    print("\n[4/5] Intentando listado completo de Dataverse...")
    api = "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/SGOFSC"
    try:
        meta = requests.get(api, timeout=30).json()
        files = meta["data"]["latestVersion"]["files"]
        for f in files:
            fname = f["dataFile"]["filename"]
            fid   = f["dataFile"]["id"]
            if fname.endswith(".tab") or fname.endswith(".csv"):
                print(f"    Intentando descargar: {fname} (id={fid})")
                r = requests.get(
                    f"https://dataverse.harvard.edu/api/access/datafile/{fid}",
                    allow_redirects=True, timeout=180, stream=True
                )
                if r.status_code == 200:
                    local = f"data/raw/{fname}"
                    with open(local, "wb") as fh:
                        for chunk in r.iter_content(8192):
                            fh.write(chunk)
                    sep = "\t" if fname.endswith(".tab") else ","
                    df = pd.read_csv(local, sep=sep, low_memory=False, encoding="utf-8")
                    if len(df) > 100:
                        print(f"    Descargado: {fname} → {df.shape}")
                        # Intentar parsear con el mapeo conocido del dataset Nooruddin
                        parsed = _parse_nooruddin_tab(df)
                        if parsed is not None:
                            return parsed
    except Exception as e:
        print(f"    ERROR Fuente 4: {e}")
    return None


# ─────────────────────────────────────────────────────────────────
# FUENTE 5: Datos sintéticos (último recurso)
# ─────────────────────────────────────────────────────────────────
def fuente5_sinteticos() -> pd.DataFrame:
    print("\n[5/5] Generando datos sintéticos realistas (34,555 mesas)...")
    np.random.seed(42)
    N = 34555

    depts = np.random.choice(DEPARTAMENTOS, size=N, p=DEPT_PROPS)
    municipios = np.array([
        np.random.choice(MUNICIPIOS[d]) for d in depts
    ])

    inscritos = np.random.normal(150, 30, N).clip(50, 250).astype(int)
    participacion = np.random.beta(8, 2, N)  # media ~0.8
    votos_emitidos = (inscritos * participacion).astype(int).clip(10)

    nulos_pct   = np.random.beta(1.5, 30, N)
    blancos_pct = np.random.beta(1, 40, N)
    votos_nulos   = (votos_emitidos * nulos_pct).astype(int)
    votos_blancos = (votos_emitidos * blancos_pct).astype(int)
    votos_validos = (votos_emitidos - votos_nulos - votos_blancos).clip(1)

    # Distribución real: MAS 47%, CC 37%, otros 16%
    noise_mas = np.random.normal(0, 0.05, N)
    noise_cc  = np.random.normal(0, 0.05, N)
    pct_mas = (0.47 + noise_mas).clip(0.1, 0.9)
    pct_cc  = (0.37 + noise_cc).clip(0.1, 0.85)
    # Normalizar para que sumen <= 1
    total = pct_mas + pct_cc
    pct_mas = pct_mas / total * np.random.uniform(0.80, 0.95, N)
    pct_cc  = pct_cc  / total * np.random.uniform(0.80, 0.95, N)

    computo_MAS   = (votos_validos * pct_mas).astype(int)
    computo_CC    = (votos_validos * pct_cc).astype(int)
    computo_otros = (votos_validos - computo_MAS - computo_CC).clip(0)

    trep_MAS   = computo_MAS.copy()
    trep_CC    = computo_CC.copy()
    trep_otros = computo_otros.copy()

    orden_computo = np.arange(1, N + 1)
    np.random.shuffle(orden_computo)

    # Inyectar anomalías en el último 5% del cómputo
    umbral_anomalia = int(N * 0.95)
    idx_anomalia = np.where(orden_computo > umbral_anomalia)[0]
    extras = np.random.randint(3, 9, size=len(idx_anomalia))
    computo_MAS[idx_anomalia] += extras

    urbanos = {"La Paz", "El Alto", "Santa Cruz de la Sierra",
               "Cochabamba", "Oruro", "Sucre", "Tarija", "Trinidad", "Cobija"}
    es_rural = np.array([m not in urbanos for m in municipios])

    df = pd.DataFrame({
        "mesa_id":       [f"M{i:05d}" for i in range(1, N + 1)],
        "departamento":  depts,
        "municipio":     municipios,
        "inscritos":     inscritos,
        "trep_MAS":      trep_MAS,
        "trep_CC":       trep_CC,
        "trep_otros":    trep_otros,
        "computo_MAS":   computo_MAS,
        "computo_CC":    computo_CC,
        "computo_otros": computo_otros,
        "votos_nulos":   votos_nulos,
        "votos_blancos": votos_blancos,
        "votos_emitidos":votos_emitidos,
        "votos_validos": votos_validos,
        "orden_computo": orden_computo,
        "es_rural":      es_rural,
    })
    return df


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────
def main():
    df = None
    source_name = None

    for fuente, nombre in [
        (fuente1_dataverse,      "Harvard Dataverse TAB"),
        (fuente2_github_xlsx,    "GitHub XLSX (TREP+cómputo)"),
        (fuente3_github_rar,     "GitHub RAR"),
        (fuente4_dataverse_listing, "Dataverse listing fallback"),
    ]:
        try:
            result = fuente()
            if result is not None and len(result) > 100:
                df = result
                source_name = nombre
                break
        except Exception as e:
            print(f"    Error inesperado en {nombre}: {e}")

    if df is None:
        df = fuente5_sinteticos()
        source_name = "Datos sintéticos"

    df = normalizar_schema(df, source_name)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✓ Datos guardados en {OUTPUT_CSV}")
    print(f"  Filas: {len(df)} | Columnas: {len(df.columns)}")
    print(f"  Fuente utilizada: {source_name}")


if __name__ == "__main__":
    main()
