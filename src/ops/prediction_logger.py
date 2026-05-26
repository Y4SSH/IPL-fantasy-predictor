from __future__ import annotations

from pathlib import Path
import csv
from datetime import datetime
from prometheus_client import Counter, start_http_server

PRED_LOG = Path('prediction_logs.csv')
PRED_COUNTER = Counter('predictions_total', 'Number of predictions made')


def log_prediction(player_name: str, predicted_points: float, model: str = 'model_50') -> None:
    new = not PRED_LOG.exists()
    with PRED_LOG.open('a', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        if new:
            writer.writerow(['timestamp', 'player_name', 'predicted_points', 'model'])
        writer.writerow([datetime.utcnow().isoformat(), player_name, predicted_points, model])
    PRED_COUNTER.inc()


def start_metrics_server(port: int = 8000):
    start_http_server(port)
    print(f'Prometheus metrics available on :{port}')
