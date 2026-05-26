from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error

from src.models import train as train


def main() -> None:
    frame = train.ensure_features()
    train_frame, test_frame = train.temporal_split(frame)
    df_test = test_frame.copy()
    df_test = df_test.loc[df_test[train.TARGET_COLUMN].notna()].copy()

    available_categoricals = [c for c in train.CATEGORICAL_COLUMNS if c in df_test.columns]
    available_numerics = [c for c in train.NUMERIC_COLUMNS if c in df_test.columns]
    feature_columns = available_categoricals + available_numerics

    X_test = df_test[feature_columns].copy()
    y_test = pd.to_numeric(df_test[train.TARGET_COLUMN], errors="coerce")

    model_50 = joblib.load(train.MODEL_50_PATH)
    model_10 = joblib.load(train.MODEL_10_PATH)
    model_90 = joblib.load(train.MODEL_90_PATH)

    y_pred_ml = model_50.predict(X_test)
    y_pred_baseline = train.career_mean_baseline(frame).loc[df_test.index].to_numpy()

    mae_ml = mean_absolute_error(y_test, y_pred_ml)
    mae_baseline = mean_absolute_error(y_test, y_pred_baseline)
    pct_improvement = ((mae_baseline - mae_ml) / mae_baseline) * 100 if mae_baseline > 0 else np.nan

    print("=" * 50)
    print("             MODEL EVALUATION METRICS             ")
    print("=" * 50)
    print(f"Naïve Baseline (Career Average) MAE : {mae_baseline:.4f} points")
    print(f"Quantile LightGBM (50th Pctl) MAE   : {mae_ml:.4f} points")
    print(f"Programmatic Error Reduction        : {pct_improvement:.2f}%")
    print("=" * 50)

    y_pred_10 = model_10.predict(X_test)
    y_pred_90 = model_90.predict(X_test)
    calib_file = Path('calibration.json')
    if calib_file.exists():
        import json

        meta = json.loads(calib_file.read_text())
        scaler = float(meta.get('scaler', 1.0))
        m = (y_pred_90 + y_pred_10) / 2.0
        h = (y_pred_90 - y_pred_10) / 2.0
        y_pred_10 = m - scaler * h
        y_pred_90 = m + scaler * h

    in_bounds = np.sum((y_test >= y_pred_10) & (y_test <= y_pred_90)) / len(y_test) * 100
    print(f"Empirical Interval Coverage (Goal ~80%): {in_bounds:.2f}%")
    print("=" * 50)


if __name__ == "__main__":
    main()
