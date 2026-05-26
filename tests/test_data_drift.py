import json
from pathlib import Path
import pandas as pd

from src.processing.data_drift import check_drift


def test_check_drift(tmp_path):
    a = pd.DataFrame({'x': range(100), 'y': [0.5]*100})
    b = pd.DataFrame({'x': range(100,200), 'y': [0.5]*100})
    a_file = tmp_path / 'a.csv'
    b_file = tmp_path / 'b.csv'
    a.to_csv(a_file, index=False)
    b.to_csv(b_file, index=False)
    out = tmp_path / 'report.json'
    report = check_drift(a_file, b_file, out)
    assert 'features' in report
    # x should show drift
    assert 'x' in report['features']
