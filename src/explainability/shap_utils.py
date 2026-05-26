from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd


def shap_available() -> bool:
    try:
        import shap  # type: ignore

        return True
    except Exception:
        return False


def save_shap_summary(shap_vals: np.ndarray, feature_names: list[str], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    mean_abs = np.nanmean(np.abs(shap_vals), axis=0)
    df = pd.DataFrame({'feature': feature_names, 'mean_abs_shap': mean_abs})
    df = df.sort_values('mean_abs_shap', ascending=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / 'shap_feature_importance.csv', index=False)

    plt.figure(figsize=(8, 6))
    top = df.iloc[:20][::-1]
    widths = top['mean_abs_shap'].astype(float).values
    labels = top['feature'].astype(str).values
    y_pos = range(len(labels))
    plt.barh(list(y_pos), widths, align='center')
    plt.yticks(list(y_pos), labels)
    plt.xlabel('mean |SHAP|')
    plt.title('Top 20 SHAP feature importance (mean |SHAP|)')
    plt.tight_layout()
    plt.savefig(out_dir / 'shap_summary.png', bbox_inches='tight')


def save_shap_values(shap_vals: np.ndarray, feature_names: list[str], players: list[str], out_dir: Path) -> None:
    df = pd.DataFrame(shap_vals, columns=feature_names)
    df.insert(0, 'player_name', players)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / 'shap_values_by_player.csv', index=False)
