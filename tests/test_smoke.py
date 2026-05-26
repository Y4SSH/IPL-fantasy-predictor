import os
import subprocess
import sys
import joblib
import pandas as pd


def test_artifacts_exist():
    root = os.path.dirname(os.path.dirname(__file__))
    files = [
        os.path.join(root, 'data_processed', 'engineered_features_master.csv'),
        os.path.join(root, 'data_processed', 'player_features_snapshot.csv'),
        os.path.join(root, 'artifacts', 'models', 'model_50.pkl'),
        os.path.join(root, 'artifacts', 'models', 'model_10.pkl'),
        os.path.join(root, 'artifacts', 'models', 'model_90.pkl'),
    ]
    for f in files:
        assert os.path.exists(f), f"Missing artifact: {f}"


def test_models_load():
    root = os.path.dirname(os.path.dirname(__file__))
    m50 = joblib.load(os.path.join(root, 'artifacts', 'models', 'model_50.pkl'))
    assert m50 is not None


def test_engineered_has_rows():
    root = os.path.dirname(os.path.dirname(__file__))
    df = pd.read_csv(os.path.join(root, 'data_processed', 'engineered_features_master.csv'))
    assert len(df) > 0
