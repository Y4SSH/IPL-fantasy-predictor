"""Operational retrain pipeline under src.ops."""
from __future__ import annotations

import json
from pathlib import Path
import logging
import os

from src.models import train
from src.processing import data_drift
from src.ops import alerting

logging.basicConfig(level=logging.INFO)


def run_retrain(force: bool = False) -> dict:
    logging.info('Checking for data drift...')
    baseline = train.PLAYER_SNAPSHOT_PATH
    current = train.ENGINEERED_PATH
    drift_out = Path('eval_reports') / 'drift_report.json'
    drift_out.parent.mkdir(parents=True, exist_ok=True)

    report = {}
    if not force:
        if baseline.exists() and current.exists():
            try:
                drift = data_drift.check_drift(baseline, current, drift_out)
                report['drift_report'] = drift
            except Exception as exc:  # pragma: no cover - best-effort
                logging.warning('Drift check failed: %s', exc)
                report['drift_error'] = str(exc)
        else:
            report['drift_error'] = 'baseline_or_current_missing'

    need_retrain = force
    if not need_retrain and 'drift_report' in report:
        feats = report['drift_report'].get('features', {})
        for v in feats.values():
            if isinstance(v, dict) and v.get('drift') is True:
                need_retrain = True
                break

    results = {}
    if not need_retrain:
        results['skipped'] = True
        results['reason'] = 'no_drift_detected'
        results.update(report)
        try:
            msg = 'Retrain skipped: no data drift detected.'
            alerting.send_alert(msg, slack_webhook=None)
        except Exception:
            pass
        out = Path('retrain_report.json')
        out.write_text(json.dumps(results, indent=2))
        logging.info('No retrain needed; report written to %s', out)
        return results

    logging.info('Drift detected or force==True; ensuring features...')
    try:
        summary = 'Drift detected: retraining initiated.'
        alerting.send_alert(summary, slack_webhook=None)
    except Exception:
        pass
    frame = train.ensure_features()

    logging.info('Starting training of quantile models...')
    for alpha in (0.1, 0.5, 0.9):
        logging.info('Training model alpha=%s', alpha)
        # Note: train.fit_and_save_model signature differs; callers may adapt as needed
        # Here we call the higher-level train.train_quantile_models instead for simplicity
        try:
            train.train_quantile_models()
            results[f'model_{int(alpha*100)}'] = 'trained'
        except Exception as exc:
            logging.warning('Training failed: %s', exc)

    results.update(report)
    out = Path('retrain_report.json')
    out.write_text(json.dumps(results, indent=2))
    logging.info('Retrain finished; report written to %s', out)
    return results


if __name__ == '__main__':
    FORCE = os.environ.get('FORCE_RETRAIN', '0') in ('1', 'true', 'True')
    run_retrain(force=FORCE)
