"""Data drift checker copied into src.processing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd
import numpy as np
from scipy import stats


def check_drift(baseline_path: str | Path, current_path: str | Path, out_path: str | Path = 'drift_report.json') -> Dict:
    baseline = pd.read_csv(baseline_path)
    current = pd.read_csv(current_path)
    numeric = baseline.select_dtypes(include=[np.number]).columns.intersection(current.select_dtypes(include=[np.number]).columns)

    report = {'n_baseline': len(baseline), 'n_current': len(current), 'features': {}}
    for col in numeric:
        a = baseline[col].dropna()
        b = current[col].dropna()
        if len(a) < 10 or len(b) < 10:
            report['features'][col] = {'status': 'insufficient_data'}
            continue
        try:
            stat, pvalue = stats.ks_2samp(a, b)
            report['features'][col] = {'ks_stat': float(stat), 'p_value': float(pvalue), 'drift': bool(pvalue < 0.01)}
        except Exception as exc:
            report['features'][col] = {'status': 'error', 'error': str(exc)}

    Path(out_path).write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--current', required=True)
    parser.add_argument('--out', default='drift_report.json')
    args = parser.parse_args()
    r = check_drift(args.baseline, args.current, args.out)
    print('Drift report written to', args.out)
