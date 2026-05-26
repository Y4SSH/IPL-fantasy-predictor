# T20 Cricket Player Performance & Quantile Fantasy Points Forecaster

Overview
- Purpose: Ball-by-ball T20 forecaster producing point estimates and calibrated quantile intervals for player fantasy points.
- Key features: leakage-safe features, three quantile LightGBM models (10/50/90), split-conformal calibration (target ~80%), drift detection, scheduled retraining with alerting, Streamlit app for inference, and SHAP artifacts for explainability.

Repository layout
- src/processing/: data ingestion & feature engineering wrappers (`data_pipeline.py`, `feature_factory.py`, `data_drift.py`, `calibrate_quantiles.py`, ...)
- src/models/: training & tuning wrappers (`train.py`, `optuna_tune.py`, `mlflow_integration.py`)
- src/app/: Streamlit apps (`app.py`, `drift_dashboard.py`, `eval_dashboard.py`)
- src/utils/: helpers (`shap_utils.py`, `alerting.py`, `prediction_logger.py`, `evaluate_benchmarks.py`)
- src/ops/: operational entrypoints (retraining, SHAP generation)
- data/: raw and processed CSVs (not checked in large binary data)
- eval_reports/: evaluation artifacts, SHAP outputs, calibration.json
- tests/: unit tests
- notebooks/: exploratory notebooks

Quickstart (reproducible)
1. Create Python 3.10 venv and activate.
2. Install deps: `pip install -r requirements.txt`.
3. Ingest raw CSVs: `python data_pipeline.py` (produces `all_matches.csv` in `data/`).
4. Build features: `python feature_factory.py` (produces engineered snapshots in `data/`).
5. Train models: `python train.py` (saves `models/model_10.pkl`, `models/model_50.pkl`, `models/model_90.pkl`).
6. Calibrate quantiles: `python calibrate_quantiles.py` (writes `eval_reports/calibration.json`).
7. Run evaluation: `python evaluate_benchmarks.py`.
8. Generate SHAP artifacts (optional): `python generate_shap.py` (writes to `eval_reports/`).
9. Serve UI: `streamlit run app.py` (select teams/venue and score players).

Monitoring & Ops
- Scheduled retraining: `retrain_pipeline.py` checks drift and triggers retrain + alerting.
- Alerting: Slack webhook or SMTP (fallback to `alerts.log`). Configure env vars in `.env`.

Developer notes
- Top-level modules are still present for backwards compatibility; the `src/*` packages expose them under clearer namespaces (e.g., `from src.models import train`).
- If you move/rename files further, update import paths in `tests/` and wrappers in `src/` packages.
- Large raw `csv data/` should be kept out of git; add `data/` to `.gitignore` for cleaner repo.

Troubleshooting
- SHAP plotting: ensure `matplotlib` and `shap` are installed; if you hit type errors, regenerate SHAP via `generate_shap.py` after installing deps.
- MLflow optional: runs locally under `./mlruns` if MLflow is installed and available.

License & Contact
- This repo is provided as a demonstration for interviews and internal evaluation.
# T20 Fantasy Forecaster

This repository contains a pipeline to ingest IPL ball-by-ball data, engineer leakage-safe features, train LightGBM quantile models, and serve predictions via Streamlit.

Quick start (local):

1. Create a Python venv and activate it.

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt
```

2. Regenerate artifacts (if needed):

```bash
python feature_factory.py
python train.py
```

3. Run Streamlit app:

```bash
streamlit run app.py --server.port 8501
```

Run evaluation reports:

```bash
python evaluate_benchmarks.py
python eval_dashboard.py
```

Docker:

```bash
docker build -t t20-forecaster .
docker run -p 8501:8501 t20-forecaster
```
