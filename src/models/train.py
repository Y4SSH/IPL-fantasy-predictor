"""Train module copied under src.models."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.processing import feature_factory as feature_factory


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data_processed"
MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
ENGINEERED_PATH = DATA_DIR / "engineered_features_master.csv"
PLAYER_SNAPSHOT_PATH = DATA_DIR / "player_features_snapshot.csv"
MODEL_10_PATH = MODELS_DIR / "model_10.pkl"
MODEL_50_PATH = MODELS_DIR / "model_50.pkl"
MODEL_90_PATH = MODELS_DIR / "model_90.pkl"

TRAIN_CUTOFF = pd.Timestamp("2024-12-31")

TARGET_COLUMN = "total_fantasy_points"

CATEGORICAL_COLUMNS = [
    "venue",
    "venue_surface_type",
    "team",
    "opp_team",
    "batting_team",
    "bowling_team",
    "tactical_role_index",
]

NUMERIC_COLUMNS = [
    "batting_form_metric",
    "bowling_economy_5m",
    "avg_fantasy_points_recent",
    "venue_avg_score_prior",
    "player_vs_opp_strike_rate",
    "player_vs_opp_batting_sr",
    "player_vs_opp_bowling_economy",
    "days_since_last_match",
    "matches_played_prior",
    "career_runs_prior",
    "career_wickets_prior",
    "career_balls_faced_prior",
    "career_balls_bowled_prior",
]

DROP_COLUMNS = {
    "match_id",
    "player_name",
    "date",
    "season",
    "runs_scored",
    "balls_faced",
    "wickets",
    "balls_bowled",
    "overs_bowled",
    "runs_conceded",
    "economy",
    "maidens",
    "batting_points",
    "bowling_points",
    "first_ball_faced_index",
    "last_ball_faced_index",
    "fours",
    "sixes",
    "dismissed_rows",
    "duck_out",
    "match_total_score",
}


def ensure_features() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not ENGINEERED_PATH.exists() or not PLAYER_SNAPSHOT_PATH.exists():
        feature_factory.build_engineered_features()
    frame = pd.read_csv(ENGINEERED_PATH)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["season"] = pd.to_numeric(frame["season"], errors="coerce")
    return frame


def build_feature_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    working = frame.copy()
    working["date"] = pd.to_datetime(working["date"], errors="coerce")
    working = working.sort_values(["date", "match_id", "player_name"]).reset_index(drop=True)
    working = working.loc[working[TARGET_COLUMN].notna()].copy()

    available_categoricals = [column for column in CATEGORICAL_COLUMNS if column in working.columns]
    available_numerics = [column for column in NUMERIC_COLUMNS if column in working.columns]

    feature_columns = available_categoricals + available_numerics
    missing = [column for column in feature_columns if column not in working.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    X = working[feature_columns].copy()
    y = pd.to_numeric(working[TARGET_COLUMN], errors="coerce")
    return X, y


def temporal_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_mask = frame["date"] <= TRAIN_CUTOFF
    test_mask = frame["date"] > TRAIN_CUTOFF
    train_frame = frame.loc[train_mask].copy()
    test_frame = frame.loc[test_mask].copy()
    if train_frame.empty:
        raise ValueError("Training split is empty. Verify that engineered_features_master.csv contains pre-2025 matches.")
    if test_frame.empty:
        raise ValueError("Testing split is empty. Verify that engineered_features_master.csv contains 2025 and 2026 matches.")
    return train_frame, test_frame


def build_preprocessor(categorical_columns: list[str], numeric_columns: list[str]) -> ColumnTransformer:
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, categorical_columns),
            ("numeric", numeric_pipeline, numeric_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model(alpha: float) -> LGBMRegressor:
    return LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=0.1,
        min_child_samples=20,
        random_state=42,
        n_jobs=-1,
    )


def build_pipeline(categorical_columns: list[str], numeric_columns: list[str], alpha: float) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(categorical_columns, numeric_columns)),
            ("model", build_model(alpha)),
        ]
    )


def fit_and_save_model(X_train: pd.DataFrame, y_train: pd.Series, alpha: float, output_path: Path) -> Pipeline:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    categorical_columns = [column for column in CATEGORICAL_COLUMNS if column in X_train.columns]
    numeric_columns = [column for column in NUMERIC_COLUMNS if column in X_train.columns]
    pipeline = build_pipeline(categorical_columns, numeric_columns, alpha)
    pipeline.fit(X_train, y_train)
    with output_path.open("wb") as handle:
        pickle.dump(pipeline, handle)
    return pipeline


def career_mean_baseline(frame: pd.DataFrame) -> pd.Series:
    sorted_frame = frame.sort_values(["player_name", "date", "match_id"]).copy()
    baseline = sorted_frame.groupby("player_name", dropna=False)[TARGET_COLUMN].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )
    global_mean = float(sorted_frame.loc[sorted_frame["date"] <= TRAIN_CUTOFF, TARGET_COLUMN].mean())
    baseline = baseline.fillna(global_mean)
    return baseline.reindex(frame.index)


def evaluate_models(full_frame: pd.DataFrame, test_frame: pd.DataFrame, model_50: Pipeline) -> pd.DataFrame:
    y_test = pd.to_numeric(test_frame[TARGET_COLUMN], errors="coerce")
    X_test = test_frame[[column for column in CATEGORICAL_COLUMNS + NUMERIC_COLUMNS if column in test_frame.columns]].copy()

    median_predictions = model_50.predict(X_test)
    baseline_predictions = career_mean_baseline(full_frame).loc[test_frame.index].to_numpy()

    model_mae = mean_absolute_error(y_test, median_predictions)
    baseline_mae = mean_absolute_error(y_test, baseline_predictions)
    improvement = ((baseline_mae - model_mae) / baseline_mae * 100.0) if baseline_mae > 0 else np.nan

    summary = pd.DataFrame(
        [
            {"Model": "Naive Career Mean Baseline", "MAE": baseline_mae, "Improvement vs Baseline (%)": 0.0},
            {"Model": "LightGBM Quantile Median (alpha=0.50)", "MAE": model_mae, "Improvement vs Baseline (%)": improvement},
        ]
    )
    return summary


def train_quantile_models() -> None:
    features = ensure_features()
    train_frame, test_frame = temporal_split(features)

    available_categoricals = [column for column in CATEGORICAL_COLUMNS if column in features.columns]
    available_numerics = [column for column in NUMERIC_COLUMNS if column in features.columns]
    feature_columns = available_categoricals + available_numerics

    X_train = train_frame[feature_columns].copy()
    y_train = pd.to_numeric(train_frame[TARGET_COLUMN], errors="coerce")
    X_test = test_frame[feature_columns].copy()

    model_10 = fit_and_save_model(X_train, y_train, 0.10, MODEL_10_PATH)
    model_50 = fit_and_save_model(X_train, y_train, 0.50, MODEL_50_PATH)
    model_90 = fit_and_save_model(X_train, y_train, 0.90, MODEL_90_PATH)

    evaluation = evaluate_models(features, test_frame, model_50)
    evaluation["MAE"] = evaluation["MAE"].round(4)
    evaluation["Improvement vs Baseline (%)"] = evaluation["Improvement vs Baseline (%)"].round(2)

    print("\nTemporal validation split:")
    print(f"- Train rows: {len(train_frame):,}")
    print(f"- Test rows:  {len(test_frame):,}")
    print("\nModel performance comparison:")
    print(evaluation.to_string(index=False))
    if not np.isnan(evaluation.loc[evaluation["Model"].str.contains("Median"), "Improvement vs Baseline (%)"].iloc[0]):
        improvement = evaluation.loc[evaluation["Model"].str.contains("Median"), "Improvement vs Baseline (%)"].iloc[0]
        print(f"\nMedian model improvement over baseline: {improvement:.2f}%")

    print("\nSaved model artifacts:")
    print(f"- {MODEL_10_PATH}")
    print(f"- {MODEL_50_PATH}")
    print(f"- {MODEL_90_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM quantile fantasy models.")
    parser.parse_args()
    train_quantile_models()


if __name__ == "__main__":
    main()
