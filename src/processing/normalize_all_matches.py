import pandas as pd
from pathlib import Path

from src.processing.feature_factory import ALL_MATCHES_PATH

def normalize_all_matches(path: Path = ALL_MATCHES_PATH) -> Path:
    backup = path.with_suffix('.csv.bak')
    if not path.exists():
        print('all_matches.csv not found in cwd:', Path.cwd())
        raise SystemExit(1)

    if not backup.exists():
        backup.write_bytes(path.read_bytes())
        print('Backup written to', backup)

    print('Reading all_matches.csv...')
    df = pd.read_csv(path, dtype=str)

    mapping = {
        'Rising Pune Supergiants': 'Rising Pune Supergiant',
        'Rising Pune Supergiants ': 'Rising Pune Supergiant',
        'Rising Pune Supergiant(s)': 'Rising Pune Supergiant',
        'Rising Pune Supergiant(s) ': 'Rising Pune Supergiant',
        'Rising Pune Supergiant ': 'Rising Pune Supergiant',
    }

    cols_to_fix = [c for c in ['team_1', 'team_2', 'winner'] if c in df.columns]
    if cols_to_fix:
        for col in cols_to_fix:
            df[col] = df[col].astype(str)
            for k, v in mapping.items():
                df[col] = df[col].str.replace(k, v, regex=False)
    else:
        for col in df.select_dtypes(include=['object']).columns:
            for k, v in mapping.items():
                df[col] = df[col].str.replace(k, v, regex=False)

    for col in df.columns:
        if df[col].dtype == object:
            for k, v in mapping.items():
                df[col] = df[col].str.replace(k, v, regex=False)

    path.write_text(df.to_csv(index=False))
    print('Wrote normalized all_matches.csv')
    return path


if __name__ == '__main__':
    normalize_all_matches()
