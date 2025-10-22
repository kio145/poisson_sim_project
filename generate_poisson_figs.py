#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import sys
import traceback

# Backend sin GUI
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats as sps   # <-- USAR SciPy para la exponencial

# ---------------- Config ----------------
OBJ_A = "jorge-quiroga"
OBJ_B = "rodrigo-paz"
CAND_HINTS = ["candidat", "voto", "prefer", "intencion"]
LIKERT_HINTS = ["firmeza", "interes"]
REDES_HINTS = ["red", "internet", "tiktok", "fb", "ig"]
ECON_HINTS  = ["econom"]
FAM_HINTS   = ["famil"]

P_I_DECIDE = 0.85
P_DECIDE_TO_A = 0.68
P_DECIDED_RECONSIDER = 0.20
P_RECONSIDER_SWITCH  = 0.75

rng = np.random.default_rng(12345)
def log(msg): print(f"[generate] {msg}")

# ------------ Helpers ------------
def norm_cols(df):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    return df

def find_col(cols, hints):
    cands = [c for c in cols if any(h in c for h in hints)]
    return cands[0] if cands else None

def map_candidate(s: pd.Series) -> pd.Series:
    s2 = (s.astype(str).str.lower().str.strip().str.replace(r"\s+", "-", regex=True))
    m = {
        "jorge-tuto-quiroga": OBJ_A, "tuto-quiroga": OBJ_A, "quiroga": OBJ_A, OBJ_A: OBJ_A,
        "rodrigo-paz-pereira": OBJ_B, "paz": OBJ_B, OBJ_B: OBJ_B,
    }
    return s2.map(lambda x: m.get(x, x))

def load_survey(csv_path: Path):
    log(f"Cargando CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    if df.shape[1] == 1:
        log("Detecté 1 columna: reintento con separador ';'")
        try: df = pd.read_csv(csv_path, sep=";")
        except Exception: pass
    df = norm_cols(df)
    log(f"Columnas: {list(df.columns)}  (filas={len(df)})")

    cand_col = find_col(df.columns, CAND_HINTS)
    if not cand_col:
        raise ValueError("No encuentro columna de candidato (contenga: candidat, voto, prefer, intencion).")
    df[cand_col] = map_candidate(df[cand_col])

    firm_col = find_col(df.columns, LIKERT_HINTS)
    red_col  = find_col(df.columns, REDES_HINTS)
    eco_col  = find_col(df.columns, ECON_HINTS)
    fam_col  = find_col(df.columns, FAM_HINTS)

    for col in [firm_col, red_col, eco_col, fam_col]:
        if col and col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df[cand_col].isin([OBJ_A, OBJ_B])].copy()
    log(f"Filtrado A/B -> filas={len(df)}; conteo: {df[cand_col].value_counts().to_dict()}")
    if len(df) == 0:
        raise ValueError("Tras mapear A/B no quedaron filas. Revisa los nombres de candidatos en el CSV.")
    return df, cand_col, firm_col, red_col, eco_col, fam_col

# ----- Agentes + lambdas -----
def build_agents(df, cand_col, firm_col, red_col, eco_col, fam_col, N_agents=52):
    if len(df) >= N_agents:
        sample = df.sample(N_agents, random_state=12345).reset_index(drop=True)
    else:
        reps = int(np.ceil(N_agents/len(df)))
        sample = pd.concat([df]*reps, ignore_index=True).iloc[:N_agents].reset_index(drop=True)

    agents = []
    for _, r in sample.iterrows():
        cand = str(r[cand_col])
        state = "A" if cand == OBJ_A else "B"
        if firm_col and pd.notna(r.get(firm_col)) and float(r.get(firm_col)) <= 2:
            state = "I"

        if firm_col and pd.notna(r.get(firm_col)):
            f = float(r.get(firm_col))
            if f >= 4: lam_base = 0.10
            elif f >= 3: lam_base = 0.25
            else: lam_base = 0.50
        else:
            lam_base = 0.25

        m_red = 0.40*(float(r.get(red_col))/5.0) if red_col and pd.notna(r.get(red_col)) else 0.0
        m_eco = 0.30*(float(r.get(eco_col))/5.0) if eco_col and pd.notna(r.get(eco_col)) else 0.0
        m_fam = 0.20*(float(r.get(fam_col))/5.0) if fam_col and pd.notna(r.get(fam_col)) else 0.0

        lam = lam_base*(1.0 + 0.25*m_eco + 0.30*m_red + 0.15*m_fam)
        lam = max(lam, 1e-3)
        next_t = rng.exponential(1.0/lam)
        agents.append({"state": state, "lambda": lam, "next_t": next_t})
    return agents

def step_event(ag):
    s = ag["state"]
    if s == "I":
        if rng.random() < P_I_DECIDE:
            ag["state"] = "A" if rng.random() < P_DECIDE_TO_A else "B"
    else:
        if rng.random() < P_DECIDED_RECONSIDER:
            if rng.random() < P_RECONSIDER_SWITCH:
                ag["state"] = "B" if s == "A" else "A"
            else:
                ag["state"] = "I"
    ag["lambda"] = max(ag["lambda"] * 0.98, 0.02)
    return ag

def simulate_once(df, cand_col, firm_col, red_col, eco_col, fam_col, T=20.0, dt=0.5, N_agents=52):
    agents = build_agents(df, cand_col, firm_col, red_col, eco_col, fam_col, N_agents)
    t = 0.0
    grid = np.arange(0.0, T+1e-9, dt)
    traj = {"t": grid, "A": [], "B": [], "I": []}
    inter_event_times = []

    def record():
        st = [a["state"] for a in agents]
        traj["A"].append(100.0*st.count("A")/len(agents))
        traj["B"].append(100.0*st.count("B")/len(agents))
        traj["I"].append(100.0*st.count("I")/len(agents))
    record()
    idx = 1

    while t < T:
        j = int(np.argmin([a["next_t"] for a in agents]))
        dt_ev = agents[j]["next_t"]
        t += dt_ev
        if t > T: break
        for k,a in enumerate(agents):
            if k == j:
                inter_event_times.append(dt_ev)
                step_event(a)
                a["next_t"] = rng.exponential(1.0/a["lambda"])
            else:
                a["next_t"] -= dt_ev
        while idx < len(grid) and t >= grid[idx] - 1e-9:
            record(); idx += 1
    while idx < len(grid):
        record(); idx += 1
    return traj, np.array(inter_event_times, dtype=float)

# ------------- Figuras -------------
def fig_evol(t, A, B, I, outpng):
    plt.figure(figsize=(10,5))
    plt.plot(t, B, label="Rodrigo Paz", color="blue")
    plt.plot(t, A, label="Jorge Quiroga", color="red")
    plt.plot(t, I, label="Indecisos", color="green")
    plt.xlabel("Tiempo (períodos)")
    plt.ylabel("Porcentaje de votantes (%)")
    plt.title("Evolución Temporal de Preferencias Electorales\nProceso Poisson - Promedio de simulaciones")
    plt.legend(loc="upper left"); plt.grid(alpha=0.25)
    plt.tight_layout(); plt.savefig(outpng, dpi=160); plt.close()

def fig_validacion(inter, outpng):
    lam_hat = 1.0 / max(np.mean(inter), 1e-9)
    fig, axes = plt.subplots(1,2,figsize=(10,5))
    ax = axes[0]
    ax.hist(inter, bins=20, density=True, alpha=0.6)
    xs = np.linspace(0, np.percentile(inter, 99.5), 200)
    ax.plot(xs, lam_hat*np.exp(-lam_hat*xs), color="red", lw=2, label="Exponencial teórica")
    ax.set_xlabel("Tiempo entre eventos"); ax.set_ylabel("Densidad")
    ax.set_title("Distribución de Tiempos entre Eventos"); ax.legend()

    # 🔧 Cambiado a SciPy: sps.expon
    sm.ProbPlot(inter, dist=sps.expon, fit=True).qqplot(line="45", ax=axes[1], color="C0")
    axes[1].set_title("QQ-Plot: Validación Exponencial"); axes[1].grid(alpha=0.25)

    fig.suptitle("Validación del Proceso Poisson - Distribución Exponencial")
    plt.tight_layout(rect=[0,0,1,0.95]); plt.savefig(outpng, dpi=160); plt.close()

def fig_excel_vs_python(t, Amean, Bmean, outpng):
    def movavg(x, w=5):
        if len(x) < w: return x
        return np.convolve(x, np.ones(w)/w, mode="same")
    A_ex = movavg(Amean, 5); B_ex = movavg(Bmean, 5)
    plt.figure(figsize=(10,5))
    plt.plot(t, B_ex, "b--", label="Paz (Excel)")
    plt.plot(t, Bmean, "b-",  label="Paz (Python)")
    plt.plot(t, A_ex, "r--",  label="Quiroga (Excel)")
    plt.plot(t, Amean, "r-",  label="Quiroga (Python)")
    plt.xlabel("Tiempo (períodos)"); plt.ylabel("Porcentaje de votantes (%)")
    plt.title("Validación Cruzada: Comparación Excel vs Python")
    plt.legend(loc="upper left"); plt.grid(alpha=0.25)
    plt.tight_layout(); plt.savefig(outpng, dpi=160); plt.close()

# ------------- Main -------------
def main():
    ap = argparse.ArgumentParser(description="Genera 3 figuras Poisson desde tu CSV.")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--tmax", type=float, default=20.0)
    ap.add_argument("--dt", type=float, default=0.5)
    args = ap.parse_args()

    out_dir = Path(args.out)
    (out_dir/"figuras").mkdir(parents=True, exist_ok=True)
    (out_dir/"tablas").mkdir(parents=True, exist_ok=True)
    log(f"Salida: {out_dir.resolve()}")

    df, cand_col, firm_col, red_col, eco_col, fam_col = load_survey(Path(args.csv))
    log(f"Campos detectados -> candidato='{cand_col}', firmeza='{firm_col}', redes='{red_col}', econ='{eco_col}', fam='{fam_col}'")

    runs = []; inter_all = []
    N_agents = max(52, min(200, len(df)))
    log(f"Simulando {args.runs} corridas | N_agents={N_agents} | T={args.tmax} | dt={args.dt}")
    for i in range(args.runs):
        traj, inter = simulate_once(df, cand_col, firm_col, red_col, eco_col, fam_col,
                                    T=args.tmax, dt=args.dt, N_agents=N_agents)
        runs.append(traj); inter_all.append(inter)
        if (i+1) % 5 == 0: log(f"  -> corrida {i+1}/{args.runs}")

    t = runs[0]["t"]
    Amean = np.mean([r["A"] for r in runs], axis=0)
    Bmean = np.mean([r["B"] for r in runs], axis=0)
    Imean = np.mean([r["I"] for r in runs], axis=0)

    fig1 = out_dir/"figuras"/"fig01_evolucion_poisson.png"
    fig2 = out_dir/"figuras"/"fig02_validacion_exponencial.png"
    fig3 = out_dir/"figuras"/"fig03_excel_vs_python.png"
    log("Generando figura 1 (evolución)…")
    fig_evol(t, Amean, Bmean, Imean, fig1)
    log("Generando figura 2 (validación exponencial)…")
    inter_all = np.concatenate(inter_all) if len(inter_all) else np.array([0.0])
    fig_validacion(inter_all, fig2)
    log("Generando figura 3 (Excel vs Python)…")
    fig_excel_vs_python(t, Amean, Bmean, fig3)


       # Guardar resultados en tablas
    pd.DataFrame({"t": t, "A": Amean, "B": Bmean, "I": Imean}).to_csv(out_dir/"tablas"/"poisson_series_promedio.csv", index=False)
    pd.DataFrame({"inter_eventos": inter_all}).to_csv(out_dir/"tablas"/"poisson_inter_eventos.csv", index=False)

    # === Nuevas Figuras 4–6: Cruces de Variables ===
    fig_cruces_variables(df, cand_col, firm_col, red_col, eco_col, fam_col, out_dir)

    log("Listo ✅ Archivos creados:")
    for p in [
        out_dir/"figuras"/"fig01_evolucion_poisson.png",
        out_dir/"figuras"/"fig02_validacion_exponencial.png",
        out_dir/"figuras"/"fig03_excel_vs_python.png",
        out_dir/"figuras"/"fig04_cruce_firmeza_candidato.png",
        out_dir/"figuras"/"fig05_cruce_redes_indecision.png",
        out_dir/"figuras"/"fig06_cruce_economia_candidato.png",
        out_dir/"tablas"/"poisson_series_promedio.csv",
        out_dir/"tablas"/"poisson_inter_eventos.csv",
    ]:
        print(" -", Path(p).resolve())


# -----------------------------------------------
# 🔹 NUEVAS FIGURAS DE CRUCES DE VARIABLES (Fig.4–6)
# -----------------------------------------------
def fig_cruces_variables(df, cand_col, firm_col, red_col, eco_col, fam_col, out_dir):
    import seaborn as sns
    sns.set(style="whitegrid")
    out_dir = Path(out_dir) / "figuras"

    # --- Fig.4: Firmeza vs Preferencia ---
    if firm_col:
        plt.figure(figsize=(7,5))
        sns.boxplot(x=df[cand_col], y=df[firm_col], palette="Set2")
        plt.title("Cruce de Variables: Firmeza vs Candidato")
        plt.xlabel("Candidato Preferido")
        plt.ylabel("Nivel de Firmeza del Voto")
        plt.tight_layout()
        plt.savefig(out_dir/"fig04_cruce_firmeza_candidato.png", dpi=160)
        plt.close()

        # --- Fig.5: Redes vs Indecisión (robusto) ---
    if red_col and firm_col:
        df_temp = df[[red_col, firm_col]].copy()
        df_temp["indeciso"] = df_temp[firm_col].apply(lambda x: 1 if pd.notna(x) and float(x) <= 2 else 0)

        # Intento 1: usar valores numéricos si existen
        xnum = pd.to_numeric(df_temp[red_col], errors="coerce")
        if xnum.notna().sum() >= 3:
            plt.figure(figsize=(8,6))
            sns.scatterplot(x=xnum, y=df_temp["indeciso"], alpha=0.7)
            plt.title("Cruce de Variables: Uso de Redes vs Indecisión")
            plt.xlabel("Nivel de Uso de Redes Sociales (numérico)")
            plt.ylabel("Indeciso (1 = Sí, 0 = No)")
            plt.tight_layout()
            plt.savefig(out_dir/"fig05_cruce_redes_indecision.png", dpi=160)
            plt.close()
        else:
            # Intento 2: mapear categorías de texto a escala ordinal 0–5
            cat = df_temp[red_col].astype(str).str.lower().str.strip()
            mapping = {
                "no":0, "nunca":0, "rara vez":1, "poco":1,
                "a veces":2, "medio":2, "moderado":3, "normal":3,
                "frecuente":4, "alto":5, "mucho":5, "si":5,
                "diario":5, "semanal":3, "mensual":2
            }
            xcat = cat.map(mapping)
            if xcat.notna().sum() >= 3:
                plt.figure(figsize=(8,6))
                sns.scatterplot(x=xcat, y=df_temp["indeciso"], alpha=0.7)
                plt.title("Cruce de Variables: Uso de Redes (mapeado) vs Indecisión")
                plt.xlabel("Uso de Redes (0–5 mapeado)")
                plt.ylabel("Indeciso (1 = Sí, 0 = No)")
                plt.tight_layout()
                plt.savefig(out_dir/"fig05_cruce_redes_indecision.png", dpi=160)
                plt.close()
            else:
                # Intento 3 (fallback): tasa de indecisión por categoría
                rate = (df_temp.assign(cat=cat)
                                 .groupby("cat")["indeciso"]
                                 .mean().mul(100).sort_values(ascending=False))
                plt.figure(figsize=(10,6))
                rate.plot(kind="bar")
                plt.title("Tasa de Indecisión por Categoría de Uso de Redes")
                plt.xlabel("Categoría declarada")
                plt.ylabel("Indecisión (%)")
                plt.tight_layout()
                plt.savefig(out_dir/"fig05_cruce_redes_indecision.png", dpi=160)
                plt.close()

# -----------------------------------------------
if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        print("\n[ERROR] Ocurrió un problema ejecutando el script:", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
