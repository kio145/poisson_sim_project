#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import statsmodels.api as sm
from sklearn.preprocessing import OneHotEncoder

# ----------------------- Config (editables) -----------------------
OBJ_A = "jorge-quiroga"   # candidato A
OBJ_B = "rodrigo-paz"     # candidato B
LIKERT_HINTS = ["interes","confianza","firmeza","importancia","apoyo","satisfaccion",
                "econom","seguridad","corrup","empleo","educacion","salud"]
DATE_HINTS   = ["fecha","date","ola"]
CAND_HINTS   = ["candidat","voto","prefer","intencion"]
SEG_HINTS    = ["estrato","situacion","educa","genero","sexo","depto","depart",
                "internet","vivienda","ocupac","trabajo"]

# -------------------- Helpers: IO & naming -----------------------
def norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    return df

def find_col_by_hints(cols, hints):
    found = [c for c in cols if any(h in c for h in hints)]
    return found[0] if found else None

def coerce_date(s: pd.Series) -> pd.Series:
    for fmt in ("%Y-%m-%d","%d/%m/%Y","%Y/%m/%d","%d-%m-%Y","%Y-%m-%d %H:%M","%d/%m/%Y %H:%M"):
        try:
            return pd.to_datetime(s, format=fmt, errors="raise")
        except Exception:
            pass
    return pd.to_datetime(s, errors="coerce")

def map_candidate_series(s: pd.Series) -> pd.Series:
    s2 = (s.astype(str).str.lower().str.strip().str.replace(r"\s+","-", regex=True))
    m = {
        "jorge-tuto-quiroga": OBJ_A,
        "tuto-quiroga": OBJ_A,
        "quiroga": OBJ_A,
        OBJ_A: OBJ_A,
        "rodrigo-paz-pereira": OBJ_B,
        OBJ_B: OBJ_B,
        "paz": OBJ_B,
    }
    return s2.map(lambda x: m.get(x, x))

def safe_to_csv(df: pd.DataFrame, path: Path):
    """Guarda CSV y si está bloqueado (Excel), crea versión alternativa con timestamp."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_csv(path, index=False)
    except PermissionError:
        alt = path.with_name(path.stem + f"_{int(time.time())}" + path.suffix)
        df.to_csv(alt, index=False)
        print(f"[AVISO] {path.name} está en uso. Guardado como {alt.name}")

# ----------------------- Data prep -------------------------------
def load_and_prepare(csv_path: Path) -> tuple[pd.DataFrame, str]:
    df = pd.read_csv(csv_path)
    if df.shape[1] == 1:
        try:
            df = pd.read_csv(csv_path, sep=";")
        except Exception:
            pass
    df = norm_cols(df)

    cand_col = find_col_by_hints(df.columns, CAND_HINTS)
    if cand_col is None:
        raise ValueError("No se encontró columna de candidato (contenga: candidat, voto, prefer, intencion).")
    df[cand_col] = map_candidate_series(df[cand_col])

    date_col = find_col_by_hints(df.columns, DATE_HINTS)
    if date_col:
        df["ola_dt"] = coerce_date(df[date_col])
        df["ola"] = df["ola_dt"].dt.strftime("%Y-%m-%d %H:%M:%S").fillna("sin_fecha")
    else:
        df["ola_dt"] = pd.NaT
        df["ola"] = pd.Series(["base"] * len(df), dtype="string")

    df = df[df[cand_col].isin([OBJ_A, OBJ_B])].copy()
    df["y_ab"] = (df[cand_col] == OBJ_A).astype(int)

    for c in df.columns:
        if c not in ("y_ab","ola","ola_dt"):
            try:
                df[c] = pd.to_numeric(df[c])
            except Exception:
                pass

    return df, cand_col

# ------------------- Segmentation & Aggregation ------------------
def choose_segment_cols(df: pd.DataFrame):
    cats = [c for c in df.columns if df[c].dtype == "object" or pd.api.types.is_string_dtype(df[c])]
    seg_cols = [c for c in cats if any(h in c for h in SEG_HINTS)]
    seg_cols = seg_cols[:3] if len(seg_cols) > 3 else seg_cols
    return seg_cols

def build_agg_counts(df: pd.DataFrame, cand_col: str, seg_cols):
    if seg_cols:
        df["segment"] = df[seg_cols].astype(str).agg("|".join, axis=1)
    else:
        df["segment"] = "all"

    g = df.groupby(["ola","segment", cand_col], dropna=False).size().rename("n").reset_index()
    wide = g.pivot_table(index=["ola","segment"], columns=cand_col, values="n", fill_value=0).reset_index()
    if OBJ_A not in wide.columns: wide[OBJ_A] = 0
    if OBJ_B not in wide.columns: wide[OBJ_B] = 0
    wide["total"] = wide[OBJ_A] + wide[OBJ_B]
    return wide

# ---------------------- Modeling (Poisson/NB) --------------------
def prepare_design_matrix(df_agg: pd.DataFrame):
    X = df_agg[["segment","total"]].copy()
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore", drop="first")
    Z = ohe.fit_transform(X[["segment"]])
    zcols = [f"seg_{i}" for i in range(Z.shape[1])]
    Zdf = pd.DataFrame(Z, columns=zcols, index=X.index)
    offset = np.log(np.where(X["total"]>0, X["total"], 1.0))
    return Zdf, offset, ohe

def fit_glm_counts(df_agg: pd.DataFrame, Zdf: pd.DataFrame, offset: np.ndarray, which="A"):
    y = df_agg[OBJ_A if which=="A" else OBJ_B].astype(float).values
    family = sm.families.Poisson()
    model = sm.GLM(y, sm.add_constant(Zdf), family=family, offset=offset)
    res = model.fit()
    pearson_chi2 = res.pearson_chi2
    df_resid = res.df_resid if res.df_resid>0 else 1
    phi = pearson_chi2 / df_resid
    if phi > 2.0:
        nb = sm.families.NegativeBinomial(alpha=max((phi-1)/max(y.mean(),1e-6), 0.001))
        model = sm.GLM(y, sm.add_constant(Zdf), family=nb, offset=offset)
        res = model.fit()
    return res

def predict_rates(resA, resB, Zdf, offset):
    etaA = (sm.add_constant(Zdf).values @ resA.params.values) + offset
    etaB = (sm.add_constant(Zdf).values @ resB.params.values) + offset
    muA = np.exp(etaA)
    muB = np.exp(etaB)
    return muA, muB

# -------------------------- SED Events ---------------------------
def build_default_events(unique_olas):
    events = {i: {"multA":1.0,"multB":1.0} for i in range(len(unique_olas))}
    for i in range(1, min(4, len(unique_olas))):
        events[i]["multA"] = 1.06
    for i in range(max(0,len(unique_olas)-3), len(unique_olas)):
        events[i]["multB"] = 1.05
    return events

def apply_events(muA, muB, events):
    muA2, muB2 = muA.copy(), muB.copy()
    for t in range(len(muA)):
        multA = events.get(t, {}).get("multA", 1.0)
        multB = events.get(t, {}).get("multB", 1.0)
        muA2[t] *= multA
        muB2[t] *= multB
    return muA2, muB2

# ------------------------- Plot helpers --------------------------
def plot_series(olas, pA_series, out_fig):
    plt.figure(figsize=(9,4))
    ax = plt.gca()
    try:
        x = pd.to_datetime(olas)
        is_date = not x.isna().all()
    except Exception:
        is_date = False

    if is_date:
        ax.plot(x, pA_series, "o-", label="A (Tuto)")
        ax.plot(x, 1.0 - pA_series, "s-", label="B (Paz)")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b %H:%M"))
    else:
        ax.plot(range(len(olas)), pA_series, "o-", label="A (Tuto)")
        ax.plot(range(len(olas)), 1.0 - pA_series, "s-", label="B (Paz)")
        ax.set_xticks(range(len(olas)))
        ax.set_xticklabels(olas, rotation=45, ha="right")

    plt.xlabel("Periodo (todas las encuestas registradas)")
    plt.ylabel("Porcentaje")
    plt.title("Evolución de la intención de voto (todas las encuestas)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_fig, dpi=180)
    plt.close()

# ------------------------------ Main -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Simulación electoral Poisson completa (todas las encuestas).")
    ap.add_argument("--csv", required=True, help="Ruta al CSV exportado de la encuesta web.")
    ap.add_argument("--out", default="outputs", help="Carpeta de salida (tablas, figuras).")
    args = ap.parse_args()

    out_dir = Path(args.out)
    (out_dir/"figuras").mkdir(parents=True, exist_ok=True)
    (out_dir/"tablas").mkdir(parents=True, exist_ok=True)

    df, cand_col = load_and_prepare(Path(args.csv))
    seg_cols = choose_segment_cols(df)

    # Agrupar todos los datos (sin limitar fechas)
    agg = build_agg_counts(df, cand_col, seg_cols)
    safe_to_csv(agg, out_dir/"tablas"/"01_agg_counts.csv")

    # Diseño y modelos
    Zdf, offset, _ = prepare_design_matrix(agg)
    resA = fit_glm_counts(agg, Zdf, offset, which="A")
    resB = fit_glm_counts(agg, Zdf, offset, which="B")

    muA_full, muB_full = predict_rates(resA, resB, Zdf, offset)

    # 🔹 No colapsar: mantener todos los periodos en orden original
    muA_period = muA_full
    muB_period = muB_full
    uniq_olas = list(agg["ola"])

    events = build_default_events(uniq_olas)
    muA_ev, muB_ev = apply_events(muA_period, muB_period, events)

    total = muA_ev + muB_ev
    pA = np.where(total>0, muA_ev/total, 0.5)

    out_t = pd.DataFrame({"periodo": uniq_olas, "muA": muA_ev, "muB": muB_ev, "pA": pA, "pB": 1.0-pA})
    safe_to_csv(out_t, out_dir/"tablas"/"02_trayectoria_sed.csv")

    # 🔹 Gráfico completo de TODAS las encuestas
    plot_series(uniq_olas, pA, out_dir/"figuras"/"01_evolucion_completa.png")

    with open(out_dir/"tablas"/"00_resumen.txt","w",encoding="utf-8") as f:
        f.write(f"Figuras y tablas generadas correctamente.\nTotal de encuestas: {len(df)}\n")

    print("✅ Gráfica completa generada. Revisa la carpeta 'outputs/figuras'.")

if __name__ == "__main__":
    main()
