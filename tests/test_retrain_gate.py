import json
from pathlib import Path

from src.models import train


def test_retrain_skips_when_no_drift(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    # create placeholder baseline/current files
    baseline = tmp_path / 'player_features_snapshot.csv'
    current = tmp_path / 'engineered_features_master.csv'
    baseline.write_text('a\n1\n')
    current.write_text('a\n1\n')
    monkeypatch.setattr(train, 'PLAYER_SNAPSHOT_PATH', baseline)
    monkeypatch.setattr(train, 'ENGINEERED_PATH', current)

    # fake drift report: no feature drift
    def fake_check(baseline, current, out_path):
        report = {'n_baseline': 1, 'n_current': 1, 'features': {'x': {'drift': False}}}
        Path(out_path).write_text(json.dumps(report))
        return report

    monkeypatch.setattr('src.processing.data_drift.check_drift', fake_check)

    # monkeypatch train functions so retrain would be a no-op
    monkeypatch.setattr(train, 'ensure_features', lambda: None)
    monkeypatch.setattr(train, 'train_quantile_models', lambda: None)

    from src.ops import retrain_pipeline

    res = retrain_pipeline.run_retrain()
    assert res.get('skipped') is True
    assert res.get('reason') == 'no_drift_detected'
