import json
from pathlib import Path

from src.models import train
import sys
from pathlib import Path as _P
# Ensure repo root is importable even after chdir in tests
repo_root = _P(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))


def test_retrain_triggers_alert(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    baseline = tmp_path / 'player_features_snapshot.csv'
    current = tmp_path / 'engineered_features_master.csv'
    baseline.write_text('a\n1\n')
    current.write_text('a\n2\n')
    monkeypatch.setattr(train, 'PLAYER_SNAPSHOT_PATH', baseline)
    monkeypatch.setattr(train, 'ENGINEERED_PATH', current)

    # fake drift report: show drift True
    def fake_check(baseline, current, out_path):
        report = {'n_baseline': 1, 'n_current': 1, 'features': {'x': {'drift': True}}}
        Path(out_path).write_text(json.dumps(report))
        return report

    called = {'sent': False}

    def fake_send(message, slack_webhook=None, email_config=None):
        called['sent'] = True
        return True

    monkeypatch.setattr('src.processing.data_drift.check_drift', fake_check)
    monkeypatch.setattr('src.ops.alerting.send_alert', fake_send)

    # monkeypatch train functions so retrain would be a no-op
    monkeypatch.setattr(train, 'ensure_features', lambda: None)
    monkeypatch.setattr(train, 'train_quantile_models', lambda: None)

    from src.ops import retrain_pipeline

    res = retrain_pipeline.run_retrain()
    assert called['sent'] is True
    assert 'model_10' in res
