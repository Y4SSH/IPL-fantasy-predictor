from __future__ import annotations

import json
from pathlib import Path
import optuna
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib

from src.models import train


def objective(trial):
    frame = train.ensure_features()
    train_frame, test_frame = train.temporal_split(frame)
    available = [c for c in train.CATEGORICAL_COLUMNS + train.NUMERIC_COLUMNS if c in train_frame.columns]
    X = train_frame[available].copy()
    y = pd.to_numeric(train_frame[train.TARGET_COLUMN], errors='coerce')

    Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.2, random_state=42)

    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000, step=100),
        'learning_rate': trial.suggest_loguniform('learning_rate', 0.01, 0.2),
        'num_leaves': trial.suggest_int('num_leaves', 16, 128),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_loguniform('reg_alpha', 1e-3, 10.0),
        'reg_lambda': trial.suggest_loguniform('reg_lambda', 1e-3, 10.0),
    }

    pipeline = train.build_pipeline([c for c in train.CATEGORICAL_COLUMNS if c in Xtr.columns], [c for c in train.NUMERIC_COLUMNS if c in Xtr.columns], 0.5)
    pipeline.named_steps['model'].set_params(**params)
    pipeline.fit(Xtr, ytr)
    preds = pipeline.predict(Xval)
    mae = mean_absolute_error(yval, preds)
    return mae


def main(trials: int = 20):
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=trials)
    best = study.best_params
    Path('best_params.json').write_text(json.dumps(best, indent=2))
    print('Best params saved to best_params.json')


if __name__ == '__main__':
    main()
