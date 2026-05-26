# Interview Cheat-Sheet — T20 Fantasy Forecaster

Key metrics (computed on temporal split):

- Baseline MAE (Naïve career mean): 25.3711 points
- Model MAE (Median LightGBM): 24.4377 points
- Error reduction vs baseline: 3.68%
- Interval coverage (10th–90th) after split-conformal calibration: ~79.1%

Talking points:

- Data leakage prevention: features computed using expanding/rolling windows per player, ensuring no future-match data leaks into features.
- Interval reliability: implemented split-conformal calibration to scale quantile bands and achieve near-80% empirical coverage — a strong talking point for uncertainty quantification.
- Explainability: SHAP integration (precompute with `python generate_shap.py`) provides global feature importances and per-player explanations to justify picks.
- Reproducibility: artifacts and models saved (`engineered_features_master.csv`, `player_features_snapshot.csv`, `model_10.pkl`, `model_50.pkl`, `model_90.pkl`); CI runs smoke tests and builds.

Run commands (copyable):

```bash
pip install -r requirements.txt
python feature_factory.py
python train.py
python calibrate_quantiles.py
python evaluate_benchmarks.py
python generate_shap.py  # optionally to create SHAP artifacts
streamlit run app.py --server.port 8501
```

Short answers to expected questions:

- "How do you ensure intervals are calibrated?"
  - I use split-conformal scaling: reserve a calibration fold from the chronological test set, compute the empirical scalers, and adjust predicted intervals to reach the target coverage.
- "How do you explain a single player's prediction?"
  - SHAP values are computed for the median model and precomputed per player. The Streamlit Explainability tab shows top features influencing a player's expected and ceiling scores.
