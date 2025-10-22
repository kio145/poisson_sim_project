# Poisson Electoral Simulation (SED)

Run a second-round electoral simulation using **Poisson / NegBin regression** + **agenda of events (SED)**.

## Quick start
```bash
# 1) Create a virtual env (optional)
python -m venv .venv && . .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Run (replace with your CSV path)
python main.py --csv "/path/to/your_encuesta.csv" --out outputs
```
Outputs are saved in `outputs/figuras` and `outputs/tablas`.

## CSV assumptions
- Contains demographic/socioeconomic/attitudinal columns (any names).
- Has a **candidate** column (any name including keywords: candidat, voto, prefer, intencion).
- Optional **date/ola** column (any name including: fecha, date, ola).
- Numeric Likert-like drivers are auto-detected (keywords: interes, confianza, firmeza, econom, etc.).

## What it does
1. Load & clean the CSV, normalize column names (lowercase, underscores).
2. Detect candidate column → map to two runoff labels: `jorge-quiroga` (A) vs `rodrigo-paz` (B).
3. Build segment features and aggregate counts by (segment, period).
4. Fit **Poisson** (fallback to **Negative Binomial** if over-dispersion).
5. Build an **event agenda (SED)** that perturbs rates over time.
6. Simulate counts per period, recompute shares, and plot:
   - Intention over time (%A vs %B)
   - Sensitivity on the top numeric driver
   - Crosstabs by key variables (if present)
7. Export tables (CSV) and figures (PNG).

## Notes
- If your variance >> mean, model will auto-switch to Negative Binomial.
- You can edit the event agenda inside `main.py` (function `build_default_events`).
