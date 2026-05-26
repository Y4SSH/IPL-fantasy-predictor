"""Feature engineering module copied into src.processing."""
from __future__ import annotations

import argparse
from pathlib import Path

import difflib
import numpy as np
import pandas as pd

from src.processing import data_pipeline as data_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data_processed"
HISTORICAL_PATH = DATA_DIR / "historical_fantasy_performances.csv"
ALL_MATCHES_PATH = DATA_DIR / "all_matches.csv"
ENGINEERED_PATH = DATA_DIR / "engineered_features_master.csv"
PLAYER_SNAPSHOT_PATH = DATA_DIR / "player_features_snapshot.csv"
VENUE_LOOKUP_PATH = DATA_DIR / "venue_surface_lookup.csv"

TRAIN_CUTOFF = pd.Timestamp("2024-12-31")


def ensure_canonical_inputs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not HISTORICAL_PATH.exists() or not ALL_MATCHES_PATH.exists():
        data_pipeline.export_canonical_artifacts()


def load_source_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_canonical_inputs()
    historical = pd.read_csv(HISTORICAL_PATH)
    matches = pd.read_csv(ALL_MATCHES_PATH)
    historical["date"] = pd.to_datetime(historical["date"], errors="coerce")
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    historical["season"] = pd.to_numeric(historical["season"], errors="coerce")
    matches["season"] = pd.to_numeric(matches["season"], errors="coerce")
    return historical, matches


def build_venue_lookup(matches: pd.DataFrame) -> pd.DataFrame:
    venue_scores = matches[["venue", "date", "match_total_score"]].copy()
    venue_scores = venue_scores.sort_values(["venue", "date"]).reset_index(drop=True)

    training_scores = venue_scores.loc[venue_scores["date"] <= TRAIN_CUTOFF].copy()
    venue_means = training_scores.groupby("venue", as_index=False)["match_total_score"].mean().rename(
        columns={"match_total_score": "venue_average_score"}
    )
    if venue_means.empty:
        fallback_mean = float(matches["match_total_score"].mean()) if not matches.empty else 0.0
        fallback_std = float(matches["match_total_score"].std(ddof=0)) if len(matches) > 1 else 0.0
        lower_threshold = fallback_mean - fallback_std
        upper_threshold = fallback_mean + fallback_std
        venue_means = matches[["venue"]].drop_duplicates().copy()
        venue_means["venue_average_score"] = fallback_mean
    else:
        lower_threshold = float(venue_means["venue_average_score"].quantile(1 / 3))
        upper_threshold = float(venue_means["venue_average_score"].quantile(2 / 3))

    overall_median = float(venue_means["venue_average_score"].median())

    def classify(score: float) -> str:
        if np.isnan(score):
            return "Neutral"
        if score <= lower_threshold:
            return "Spin-Friendly"
        if score >= upper_threshold:
            return "Batting-Heavy"
        return "Neutral"

    venue_means["venue_surface_type"] = venue_means["venue_average_score"].apply(classify)

    full_lookup = matches[["venue"]].drop_duplicates().merge(venue_means, on="venue", how="left")
    if full_lookup["venue_average_score"].isna().any():
        full_lookup["venue_average_score"] = full_lookup["venue_average_score"].fillna(overall_median)
        full_lookup["venue_surface_type"] = full_lookup["venue_surface_type"].fillna(
            full_lookup["venue_average_score"].apply(classify)
        )

    full_lookup = full_lookup.sort_values("venue").reset_index(drop=True)
    full_lookup.to_csv(VENUE_LOOKUP_PATH, index=False)
    return full_lookup


def _build_normalization_map(values: list[str], cutoff: float = 0.85) -> dict[str, str]:
    values = [v for v in values if v is not None and str(v).strip() != ""]
    if not values:
        return {}
    counts = {}
    for v in values:
        key = str(v).strip()
        counts[key] = counts.get(key, 0) + 1
    unique = list(counts.keys())
    mapping: dict[str, str] = {}
    for name in unique:
        if name in mapping:
            continue
        matches = difflib.get_close_matches(name, unique, n=50, cutoff=cutoff)
        if not matches:
            mapping[name] = name
            continue
        canonical = max(matches, key=lambda x: counts.get(x, 0))
        for m in matches:
            mapping[m] = canonical
    return mapping


def _apply_normalization(df: pd.DataFrame, columns: list[str], mapping: dict[str, str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = df[col].astype("string").fillna("").apply(lambda x: mapping.get(str(x).strip(), x))
    return df


def rolling_mean_prior(frame: pd.DataFrame, group_cols: list[str], value_col: str, window: int) -> pd.Series:
    return frame.groupby(group_cols, dropna=False)[value_col].transform(
        lambda series: series.shift(1).rolling(window=window, min_periods=1).mean()
    )


def rolling_median_prior(frame: pd.DataFrame, group_cols: list[str], value_col: str) -> pd.Series:
    return frame.groupby(group_cols, dropna=False)[value_col].transform(
        lambda series: series.shift(1).expanding(min_periods=1).median()
    )


def rolling_sum_prior(frame: pd.DataFrame, group_cols: list[str], value_col: str) -> pd.Series:
    return frame.groupby(group_cols, dropna=False)[value_col].transform(
        lambda series: series.shift(1).expanding(min_periods=1).sum()
    )


def build_engineered_features() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    historical, matches = load_source_frames()

    if "match_total_score" not in matches.columns:
        raise ValueError(
            "all_matches.csv is missing match_total_score. Re-run data_pipeline.py to rebuild canonical artifacts."
        )

    all_team_names = []
    for col in ["team_1", "team_2"]:
        if col in matches.columns:
            all_team_names.extend(matches[col].dropna().astype(str).tolist())
    for col in ["team", "opp_team", "batting_team", "bowling_team"]:
        if col in historical.columns:
            all_team_names.extend(historical[col].dropna().astype(str).tolist())

    team_map = _build_normalization_map(all_team_names, cutoff=0.86)
    if team_map:
        matches = _apply_normalization(matches, ["team_1", "team_2"], team_map)
        historical = _apply_normalization(historical, ["team", "opp_team", "batting_team", "bowling_team"], team_map)

    all_venues = matches["venue"].dropna().astype(str).tolist() + historical["venue"].dropna().astype(str).tolist()
    venue_map = _build_normalization_map(all_venues, cutoff=0.88)
    if venue_map:
        matches = _apply_normalization(matches, ["venue", "team_1", "team_2"], venue_map)
        historical = _apply_normalization(historical, ["venue"], venue_map)

    venue_lookup = build_venue_lookup(matches)
    lookup_map = venue_lookup[["venue", "venue_surface_type", "venue_average_score"]].copy()

    master = historical.merge(matches[["match_id", "date", "season", "venue", "match_total_score", "team_1", "team_2"]], on=["match_id", "date", "season", "venue"], how="left")
    master = master.sort_values(["date", "match_id", "player_name"]).reset_index(drop=True)

    master["venue_surface_type"] = master["venue"].map(dict(zip(lookup_map["venue"], lookup_map["venue_surface_type"])))
    master["venue_avg_score_prior"] = master.groupby("venue", dropna=False)["match_total_score"].transform(
        lambda series: series.shift(1).expanding(min_periods=1).mean()
    )

    master["batting_form_metric"] = rolling_mean_prior(master, ["player_name"], "runs_scored", 3)
    master["bowling_economy_5m"] = rolling_mean_prior(master, ["player_name"], "economy", 5)
    master["avg_fantasy_points_recent"] = rolling_mean_prior(master, ["player_name"], "total_fantasy_points", 3)
    master["career_fantasy_points_prior"] = rolling_mean_prior(master, ["player_name"], "total_fantasy_points", len(master))
    master["days_since_last_match"] = master.groupby("player_name", dropna=False)["date"].transform(
        lambda series: series.diff().dt.days
    )

    first_ball_history = master["first_ball_faced_index"].where(master["first_ball_faced_index"] > 0, np.nan)
    master["tactical_role_median_ball"] = first_ball_history.groupby(master["player_name"], dropna=False).transform(
        lambda series: series.shift(1).expanding(min_periods=1).median()
    )
    master["tactical_role_index"] = np.select(
        [master["tactical_role_median_ball"] < 36, master["tactical_role_median_ball"] > 90],
        ["Opener", "Death Finisher"],
        default="Middle Order",
    )

    player_opp_groups = ["player_name", "opp_team"]
    batting_runs_prior = rolling_sum_prior(master, player_opp_groups, "runs_scored")
    batting_balls_prior = rolling_sum_prior(master, player_opp_groups, "balls_faced")
    bowling_runs_prior = rolling_sum_prior(master, player_opp_groups, "runs_conceded")
    bowling_balls_prior = rolling_sum_prior(master, player_opp_groups, "balls_bowled")

    master["player_vs_opp_batting_sr"] = np.where(
        batting_balls_prior > 0,
        (batting_runs_prior / batting_balls_prior) * 100.0,
        np.nan,
    )
    master["player_vs_opp_bowling_economy"] = np.where(
        bowling_balls_prior > 0,
        bowling_runs_prior / (bowling_balls_prior / 6.0),
        np.nan,
    )
    master["player_vs_opp_strike_rate"] = master["player_vs_opp_batting_sr"].combine_first(
        master["player_vs_opp_bowling_economy"]
    )

    master["matches_played_prior"] = master.groupby("player_name", dropna=False).cumcount()
    master["career_runs_prior"] = rolling_sum_prior(master, ["player_name"], "runs_scored")
    master["career_wickets_prior"] = rolling_sum_prior(master, ["player_name"], "wickets")
    master["career_balls_faced_prior"] = rolling_sum_prior(master, ["player_name"], "balls_faced")
    master["career_balls_bowled_prior"] = rolling_sum_prior(master, ["player_name"], "balls_bowled")

    numeric_columns = [
        "batting_form_metric",
        "bowling_economy_5m",
        "avg_fantasy_points_recent",
        "venue_avg_score_prior",
        "player_vs_opp_strike_rate",
        "player_vs_opp_batting_sr",
        "player_vs_opp_bowling_economy",
        "days_since_last_match",
        "tactical_role_median_ball",
        "matches_played_prior",
        "career_runs_prior",
        "career_wickets_prior",
        "career_balls_faced_prior",
        "career_balls_bowled_prior",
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
        "total_fantasy_points",
    ]
    for column in numeric_columns:
        if column in master.columns:
            master[column] = pd.to_numeric(master[column], errors="coerce")

    master = master.sort_values(["date", "match_id", "player_name"]).reset_index(drop=True)
    engineered_columns = [
        "match_id",
        "player_name",
        "date",
        "season",
        "venue",
        "venue_surface_type",
        "team",
        "opp_team",
        "batting_team",
        "bowling_team",
        "tactical_role_index",
        "tactical_role_median_ball",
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
        "total_fantasy_points",
        "first_ball_faced_index",
        "last_ball_faced_index",
        "fours",
        "sixes",
        "dismissed_rows",
        "duck_out",
        "match_total_score",
    ]
    engineered = master[engineered_columns].copy()
    engineered.to_csv(ENGINEERED_PATH, index=False)

    snapshot = engineered.sort_values(["date", "match_id"]).groupby("player_name", dropna=False).tail(1).copy()
    snapshot = snapshot.sort_values(["team", "player_name"]).reset_index(drop=True)
    snapshot.to_csv(PLAYER_SNAPSHOT_PATH, index=False)

    return engineered, snapshot, venue_lookup


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-safe fantasy feature matrix.")
    parser.parse_args()
    engineered, snapshot, venue_lookup = build_engineered_features()
    print(f"Engineered features written to: {ENGINEERED_PATH}")
    print(f"Player snapshot written to: {PLAYER_SNAPSHOT_PATH}")
    print(f"Venue lookup written to: {VENUE_LOOKUP_PATH}")
    print(f"Engineered rows: {len(engineered):,}")
    print(f"Snapshot rows: {len(snapshot):,}")
    print(f"Venue lookup rows: {len(venue_lookup):,}")


if __name__ == "__main__":
    main()
