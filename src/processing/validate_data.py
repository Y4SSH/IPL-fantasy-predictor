from pathlib import Path
import pandas as pd

from src.processing.feature_factory import ENGINEERED_PATH

REQUIRED_COLUMNS = [
    'match_id', 'player_name', 'date', 'team', 'venue', 'total_fantasy_points'
]


def run_checks():
    src = ENGINEERED_PATH
    if not src.exists():
        raise SystemExit('engineered_features_master.csv not found')
    df = pd.read_csv(src)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f'Missing required columns: {missing}')
    df['date_parsed'] = pd.to_datetime(df['date'], errors='coerce')
    if df['date_parsed'].isna().any():
        print('Warning: some dates could not be parsed')
    print('Rows:', len(df))
    print('Sample venues:', df['venue'].dropna().unique()[:10])


if __name__ == '__main__':
    run_checks()
