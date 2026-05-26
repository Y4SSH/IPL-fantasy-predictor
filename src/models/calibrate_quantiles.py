from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from src.models import train


def compute_scaler(y_cal, q10_cal, q90_cal, target_coverage: float = 0.80) -> float:
    # center and half-width
    m = (q90_cal + q10_cal) / 2.0
    h = (q90_cal - q10_cal) / 2.0
    # avoid zero half-width
    h_safe = np.where(h == 0, 1e-6, h)
    r = np.abs(y_cal - m) / h_safe
    # desired quantile for r
    q = np.quantile(r, target_coverage)
    return float(q)


def main(cal_frac: float = 0.5, target_coverage: float = 0.80) -> None:
    base = Path('.')
    frame = train.ensure_features()
    _, test_frame = train.temporal_split(frame)
    test_frame = test_frame.loc[test_frame[train.TARGET_COLUMN].notna()].copy()

    if len(test_frame) < 10:
        raise SystemExit('Not enough test rows for calibration')

    # split calibration vs eval within test_frame (chronological)
    test_frame = test_frame.sort_values('date')
    n = len(test_frame)
    split_idx = int(n * cal_frac)
    cal = test_frame.iloc[:split_idx]
    hold = test_frame.iloc[split_idx:]

    available = [c for c in train.CATEGORICAL_COLUMNS + train.NUMERIC_COLUMNS if c in test_frame.columns]
    Xcal = cal[available].copy()
    Xhold = hold[available].copy()
    ycal = pd.to_numeric(cal[train.TARGET_COLUMN], errors='coerce').to_numpy()
    yhold = pd.to_numeric(hold[train.TARGET_COLUMN], errors='coerce').to_numpy()

    # load models
    m10 = joblib.load(train.MODEL_10_PATH)
    m50 = joblib.load(train.MODEL_50_PATH)
    m90 = joblib.load(train.MODEL_90_PATH)

    q10_cal = m10.predict(Xcal)
    q50_cal = m50.predict(Xcal)
    q90_cal = m90.predict(Xcal)

    scaler = compute_scaler(ycal, q10_cal, q90_cal, target_coverage=target_coverage)

    # Evaluate on holdout
    q10_hold = m10.predict(Xhold)
    q50_hold = m50.predict(Xhold)
    q90_hold = m90.predict(Xhold)

    m_hold = (q90_hold + q10_hold) / 2.0
    h_hold = (q90_hold - q10_hold) / 2.0
    q10_adj = m_hold - scaler * h_hold
    q90_adj = m_hold + scaler * h_hold

    in_bounds = np.sum((yhold >= q10_adj) & (yhold <= q90_adj)) / len(yhold) * 100

    out = {
        'scaler': scaler,
        'calibration_fraction': cal_frac,
        'target_coverage': target_coverage,
        'hold_coverage_percent': float(in_bounds),
        'calibration_rows': int(len(cal)),
        'hold_rows': int(len(hold)),
    }

    (base / 'calibration.json').write_text(json.dumps(out, indent=2))
    print('Calibration saved to calibration.json')
    print('Scaler:', scaler)
    print(f'Holdout empirical coverage: {in_bounds:.2f}% (target {target_coverage*100:.0f}%)')


if __name__ == '__main__':
    main()
