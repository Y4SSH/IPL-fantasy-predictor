from __future__ import annotations

import mlflow
from pathlib import Path


def log_model_run(pipeline, metrics: dict, params: dict, run_name: str = None):
    mlflow.set_tracking_uri('file://' + str(Path('mlruns').resolve()))
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, artifact_path='model')
    print('Logged run to local MLflow at ./mlruns')
