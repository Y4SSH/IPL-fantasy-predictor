import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error

from src.models import train as train_mod


def run():
    base = Path('.')
    df = pd.read_csv(train_mod.ENGINEERED_PATH)
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    test = df[df['date'] > '2024-12-31'].copy()
    test = test.loc[test['total_fantasy_points'].notna()]

    available_cats = [c for c in ['venue','venue_surface_type','team','opp_team'] if c in test.columns]
    available_nums = [c for c in ['batting_form_metric','avg_fantasy_points_recent'] if c in test.columns]
    X = test[available_cats + available_nums].copy()
    y = pd.to_numeric(test['total_fantasy_points'], errors='coerce')

    m50 = joblib.load(train_mod.MODEL_50_PATH)
    yhat = m50.predict(X)

    resid = y - yhat
    out_dir = base / 'eval_reports'
    out_dir.mkdir(exist_ok=True)

    mae = mean_absolute_error(y, yhat)
    with open(out_dir / 'metrics.json','w') as f:
        json.dump({'MAE': mae}, f)

    plt.figure(figsize=(6,4))
    plt.hist(resid.dropna(), bins=60)
    plt.title('Residuals (y - y_pred)')
    plt.savefig(out_dir / 'residuals_hist.png', bbox_inches='tight')

    samp = test.sample(n=min(2000, len(test)), random_state=1)
    available_cats = [c for c in available_cats if c in samp.columns]
    Xs = samp[available_cats + available_nums]
    ys = pd.to_numeric(samp['total_fantasy_points'], errors='coerce')
    yhs = m50.predict(Xs)
    plt.figure(figsize=(6,6))
    plt.scatter(ys, yhs, alpha=0.4, s=8)
    plt.plot([ys.min(), ys.max()], [ys.min(), ys.max()], color='red')
    plt.xlabel('Actual Points')
    plt.ylabel('Predicted Points')
    plt.savefig(out_dir / 'pred_vs_actual.png', bbox_inches='tight')

    print('Wrote eval reports to', out_dir)


if __name__ == '__main__':
    run()
