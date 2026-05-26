from __future__ import annotations

from pathlib import Path
import sys

import joblib
import pandas as pd

from src.explainability import shap_utils


def main():
    if not shap_utils.shap_available():
        print('SHAP is not installed in the environment. Install with: pip install shap')
        raise SystemExit(1)

    base = Path('.')
    from src.models import train as train_mod

    snapshot_path = train_mod.PLAYER_SNAPSHOT_PATH
    if not snapshot_path.exists():
        print('player_features_snapshot.csv missing; run feature_factory.py')
        raise SystemExit(1)

    snapshot = pd.read_csv(snapshot_path)

    feature_cols = [c for c in train_mod.CATEGORICAL_COLUMNS + train_mod.NUMERIC_COLUMNS if c in snapshot.columns]
    X = snapshot[feature_cols].copy()

    model = joblib.load(train_mod.MODEL_50_PATH)

    try:
        preprocessor = model.named_steps['preprocessor']
        estimator = model.named_steps['model']
    except Exception:
        preprocessor = None
        estimator = model

    if preprocessor is not None:
        X_trans = preprocessor.transform(X)
    else:
        X_trans = X.values

    import shap

    explainer = shap.Explainer(estimator)
    shap_vals = explainer(X_trans)

    out_dir = base / 'eval_reports'
    try:
        vals = shap_vals.values
        feat_names = shap_vals.feature_names
    except Exception:
        vals = shap_vals
        feat_names = feature_cols

    players = snapshot['player_name'].astype(str).tolist()

    shap_utils.save_shap_summary(vals, feat_names, out_dir)
    shap_utils.save_shap_values(vals, feat_names, players, out_dir)

    print('SHAP summary and per-player values written to', out_dir)


if __name__ == '__main__':
    main()
