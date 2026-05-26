"""
Copied data_pipeline module now under src.processing.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data_raw"
LEGACY_RAW_DATA_DIR = PROJECT_ROOT / "csv data"
OUTPUT_DIR = PROJECT_ROOT / "data_processed"

REQUIRED_BALL_COLUMNS = [
    "match_id",
    "season",
    "start_date",
    "venue",
    "innings",
    "ball",
    "batting_team",
    "bowling_team",
    "striker",
    "non_striker",
    "bowler",
    "runs_off_bat",
    "extras",
    "wides",
    "noballs",
    "byes",
    "legbyes",
    "penalty",
    "wicket_type",
    "player_dismissed",
    "other_wicket_type",
    "other_player_dismissed",
]

ALLOWED_WICKET_TYPES = {
    "caught",
    "bowled",
    "lbw",
    "stumped",
    "caught and bowled",
    "hit wicket",
}


def _coerce_int(value: object, default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, (int, np.integer)):
        return int(value)
    text = str(value).strip()
    if text == "":
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def discover_match_files(data_dir: Path) -> list[tuple[int, Path, Path]]:
    info_files = sorted(data_dir.glob("*_info.csv"))
    discovered: list[tuple[int, Path, Path]] = []
    for info_path in info_files:
        match_id_match = re.search(r"(\d+)_info\.csv$", info_path.name)
        if match_id_match is None:
            continue
        match_id = int(match_id_match.group(1))
        ball_path = info_path.with_name(f"{match_id}.csv")
        if ball_path.exists():
            discovered.append((match_id, info_path, ball_path))
    if not discovered:
        raise FileNotFoundError(
            f"No match file pairs were found under {data_dir}. Expected *_info.csv and matching .csv files."
        )
    return discovered


def parse_match_info(info_path: Path, match_id: int) -> dict[str, object]:
    metadata: dict[str, object] = {
        "match_id": match_id,
        "match_file": info_path.name,
    }
    teams: list[str] = []
    rosters: list[tuple[str, str]] = []
    with info_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            record_type = row[0].strip().lower()
            if record_type == "version":
                metadata["version"] = row[1].strip() if len(row) > 1 else None
            elif record_type == "info" and len(row) >= 3:
                key = row[1].strip()
                values = [entry.strip() for entry in row[2:] if entry is not None and str(entry).strip() != ""]
                if key == "team" and values:
                    teams.append(values[0])
                elif key == "player" and len(values) >= 2:
                    rosters.append((values[0], values[1]))
                elif len(values) == 1:
                    metadata[key] = values[0]
                elif len(values) > 1:
                    metadata[key] = " | ".join(values)
            elif record_type == "registry":
                continue

    metadata["team_1"] = teams[0] if len(teams) > 0 else None
    metadata["team_2"] = teams[1] if len(teams) > 1 else None
    metadata["roster_size"] = len(rosters)
    metadata["player_roster"] = " | ".join(f"{team}:{player}" for team, player in rosters)
    return metadata


def load_ball_file(ball_path: Path, match_id: int) -> pd.DataFrame:
    frame = pd.read_csv(ball_path)
    frame["match_id"] = _coerce_int(match_id)
    missing_columns = [column for column in REQUIRED_BALL_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Ball file {ball_path.name} is missing required columns: {missing_columns}")

    for column in ["runs_off_bat", "extras", "wides", "noballs", "byes", "legbyes", "penalty"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0).astype(float)
    frame["season"] = pd.to_numeric(frame["season"], errors="coerce").astype("Int64")
    frame["innings"] = pd.to_numeric(frame["innings"], errors="coerce").astype("Int64")
    frame["ball"] = pd.to_numeric(frame["ball"], errors="coerce")
    frame["start_date"] = pd.to_datetime(frame["start_date"], errors="coerce")

    text_columns = [
        "venue",
        "batting_team",
        "bowling_team",
        "striker",
        "non_striker",
        "bowler",
        "wicket_type",
        "player_dismissed",
        "other_wicket_type",
        "other_player_dismissed",
    ]
    for column in text_columns:
        frame[column] = frame[column].astype("string").fillna("").str.strip()

    frame["is_legal_delivery"] = ((frame["wides"] == 0) & (frame["noballs"] == 0)).astype(int)
    frame["is_balls_faced"] = (frame["wides"] == 0).astype(int)
    frame["delivery_over"] = np.floor(frame["ball"].fillna(0)).astype(int)
    frame["ball_in_over"] = ((frame["ball"].fillna(0) - frame["delivery_over"]) * 10).round().astype(int)
    frame["adjusted_runs_off_bat"] = np.where(frame["wides"] > 0, 0.0, frame["runs_off_bat"])
    frame["bowler_runs_conceded"] = frame["adjusted_runs_off_bat"] + frame["wides"] + frame["noballs"]
    frame["is_valid_wicket"] = frame["wicket_type"].str.lower().isin(ALLOWED_WICKET_TYPES) & frame["player_dismissed"].ne("")
    frame["is_lbw_or_bowled"] = frame["wicket_type"].str.lower().isin({"lbw", "bowled"}).astype(int)
    frame["is_four"] = (frame["adjusted_runs_off_bat"] == 4).astype(int)
    frame["is_six"] = (frame["adjusted_runs_off_bat"] == 6).astype(int)
    return frame


def build_all_matches(raw_pairs: Sequence[tuple[int, Path, Path]]) -> pd.DataFrame:
    records = [parse_match_info(info_path, match_id) for match_id, info_path, _ in raw_pairs]
    matches = pd.DataFrame(records)
    if "date" not in matches.columns:
        raise ValueError("Match metadata could not be parsed because the date field is missing.")
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    matches["season"] = pd.to_numeric(matches.get("season"), errors="coerce").astype("Int64")
    for column in ["winner_runs", "winner_wickets", "match_number", "balls_per_over", "roster_size"]:
        if column in matches.columns:
            matches[column] = pd.to_numeric(matches[column], errors="coerce").astype("Int64")
    matches = matches.sort_values(["date", "match_id"]).reset_index(drop=True)
    return matches


def build_all_deliveries(raw_pairs: Sequence[tuple[int, Path, Path]]) -> pd.DataFrame:
    frames = [load_ball_file(ball_path, match_id) for match_id, _, ball_path in raw_pairs]
    deliveries = pd.concat(frames, ignore_index=True)
    deliveries = deliveries.sort_values(["match_id", "innings", "ball", "striker", "bowler"]).reset_index(drop=True)
    return deliveries


def filter_truncated_matches(deliveries: pd.DataFrame) -> pd.DataFrame:
    delivery_counts = deliveries.groupby("match_id", as_index=False).size().rename(columns={"size": "delivery_lines"})
    valid_match_ids = delivery_counts.loc[delivery_counts["delivery_lines"] >= 144, "match_id"]
    filtered = deliveries.loc[deliveries["match_id"].isin(valid_match_ids)].copy()
    return filtered


def _batting_bonus(runs: pd.Series) -> pd.Series:
    bonus = pd.Series(np.zeros(len(runs), dtype=float), index=runs.index)
    bonus = bonus + np.where((runs >= 30) & (runs < 50), 4.0, 0.0)
    bonus = bonus + np.where((runs >= 50) & (runs < 100), 8.0, 0.0)
    bonus = bonus + np.where(runs >= 100, 16.0, 0.0)
    return bonus


def aggregate_batting_scores(deliveries: pd.DataFrame, match_lookup: pd.DataFrame) -> pd.DataFrame:
    batting_rows = deliveries.copy()
    batting_rows["player_name"] = batting_rows["striker"].astype("string")
    batting_rows["credited_runs"] = batting_rows["adjusted_runs_off_bat"]

    summary = (
        batting_rows.groupby(["match_id", "player_name"], dropna=False)
        .agg(
            batting_team=("batting_team", "first"),
            bowling_team=("bowling_team", "first"),
            venue=("venue", "first"),
            innings=("innings", "max"),
            runs_scored=("credited_runs", "sum"),
            balls_faced=("is_balls_faced", "sum"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
            dismissed_rows=("is_valid_wicket", "sum"),
            first_ball_faced_index=("ball", "min"),
            last_ball_faced_index=("ball", "max"),
        )
        .reset_index()
    )
    summary["dismissed_rows"] = summary["dismissed_rows"].fillna(0).astype(int)
    summary["duck_out"] = ((summary["runs_scored"] == 0) & (summary["dismissed_rows"] > 0)).astype(int)
    summary["batting_points"] = (
        summary["runs_scored"]
        + summary["fours"]
        + (2 * summary["sixes"])
        + _batting_bonus(summary["runs_scored"])
        - (2 * summary["duck_out"])
    )
    summary["first_ball_faced_index"] = summary["first_ball_faced_index"].fillna(np.nan)
    summary = summary.merge(
        match_lookup[["match_id", "date", "season", "team_1", "team_2", "venue"]],
        on=["match_id", "venue"],
        how="left",
        suffixes=("", "_match"),
    )
    summary["team"] = np.where(
        summary["batting_team"].notna() & (summary["batting_team"] != ""),
        summary["batting_team"],
        summary["bowling_team"],
    )
    summary["opp_team"] = np.where(summary["team"] == summary["team_1"], summary["team_2"], summary["team_1"])
    summary["total_fantasy_points"] = summary["batting_points"]
    return summary


def aggregate_bowling_scores(deliveries: pd.DataFrame, match_lookup: pd.DataFrame) -> pd.DataFrame:
    bowling_rows = deliveries.copy()
    bowling_rows["player_name"] = bowling_rows["bowler"].astype("string")

    maiden_overs = (
        bowling_rows.groupby(["match_id", "bowler", "innings", "delivery_over"], dropna=False)["bowler_runs_conceded"]
        .sum()
        .reset_index(name="over_runs_conceded")
    )
    maiden_overs["is_maiden_over"] = (maiden_overs["over_runs_conceded"] == 0).astype(int)
    maiden_summary = maiden_overs.groupby(["match_id", "bowler"], dropna=False)["is_maiden_over"].sum().reset_index(name="maidens")

    summary = (
        bowling_rows.groupby(["match_id", "player_name"], dropna=False)
        .agg(
            bowling_team=("bowling_team", "first"),
            batting_team=("batting_team", "first"),
            venue=("venue", "first"),
            wickets=("is_valid_wicket", "sum"),
            lbw_bowled_wickets=("is_lbw_or_bowled", "sum"),
            balls_bowled=("is_legal_delivery", "sum"),
            runs_conceded=("bowler_runs_conceded", "sum"),
        )
        .reset_index()
    )
    summary = summary.merge(maiden_summary, left_on=["match_id", "player_name"], right_on=["match_id", "bowler"], how="left")
    summary["maidens"] = summary["maidens"].fillna(0).astype(int)
    summary.drop(columns=["bowler"], inplace=True)
    summary["overs_bowled"] = summary["balls_bowled"] / 6.0
    summary["economy"] = np.where(summary["overs_bowled"] > 0, summary["runs_conceded"] / summary["overs_bowled"], np.nan)
    summary["wicket_bonus"] = summary["lbw_bowled_wickets"] * 8.0
    summary["wickets_points"] = summary["wickets"] * 25.0 + summary["wicket_bonus"]
    summary["wicket_milestone_bonus"] = np.where(summary["wickets"] >= 5, 16.0, np.where(summary["wickets"] == 4, 8.0, np.where(summary["wickets"] == 3, 4.0, 0.0)))
    summary["maiden_points"] = summary["maidens"] * 12.0
    summary["bowling_points"] = summary["wickets_points"] + summary["wicket_milestone_bonus"] + summary["maiden_points"]
    summary = summary.merge(
        match_lookup[["match_id", "date", "season", "team_1", "team_2", "venue"]],
        on=["match_id", "venue"],
        how="left",
        suffixes=("", "_match"),
    )
    summary["team"] = np.where(
        summary["bowling_team"].notna() & (summary["bowling_team"] != ""),
        summary["bowling_team"],
        summary["batting_team"],
    )
    summary["opp_team"] = np.where(summary["team"] == summary["team_1"], summary["team_2"], summary["team_1"])
    return summary


def build_historical_performance_table(batting: pd.DataFrame, bowling: pd.DataFrame) -> pd.DataFrame:
    batting_view = batting[[
        "match_id",
        "player_name",
        "team",
        "opp_team",
        "venue",
        "date",
        "season",
        "batting_team",
        "bowling_team",
        "runs_scored",
        "balls_faced",
        "fours",
        "sixes",
        "dismissed_rows",
        "duck_out",
        "batting_points",
        "first_ball_faced_index",
        "last_ball_faced_index",
    ]].copy()
    bowling_view = bowling[[
        "match_id",
        "player_name",
        "team",
        "opp_team",
        "venue",
        "date",
        "season",
        "batting_team",
        "bowling_team",
        "wickets",
        "lbw_bowled_wickets",
        "balls_bowled",
        "overs_bowled",
        "runs_conceded",
        "economy",
        "maidens",
        "bowling_points",
    ]].copy()

    merged = pd.merge(
        batting_view,
        bowling_view,
        on=["match_id", "player_name", "team", "opp_team", "venue", "date", "season"],
        how="outer",
        suffixes=("_bat", "_bowl"),
    )

    merged["batting_team"] = merged["batting_team_bat"].combine_first(merged["batting_team_bowl"])
    merged["bowling_team"] = merged["bowling_team_bat"].combine_first(merged["bowling_team_bowl"])

    numeric_fill_zero = [
        "runs_scored",
        "balls_faced",
        "fours",
        "sixes",
        "dismissed_rows",
        "duck_out",
        "first_ball_faced_index",
        "last_ball_faced_index",
        "wickets",
        "lbw_bowled_wickets",
        "balls_bowled",
        "overs_bowled",
        "runs_conceded",
        "economy",
        "maidens",
    ]
    for column in numeric_fill_zero:
        if column in merged.columns:
            merged[column] = pd.to_numeric(merged[column], errors="coerce").fillna(0.0)

    merged["batting_points"] = pd.to_numeric(merged["batting_points"], errors="coerce").fillna(0.0)
    merged["bowling_points"] = pd.to_numeric(merged["bowling_points"], errors="coerce").fillna(0.0)
    merged["total_fantasy_points"] = merged["batting_points"] + merged["bowling_points"]
    merged["date"] = pd.to_datetime(merged["date"], errors="coerce")
    merged = merged.sort_values(["date", "match_id", "player_name"]).reset_index(drop=True)
    return merged


def export_canonical_artifacts(data_dir: Path = RAW_DATA_DIR, output_dir: Path = OUTPUT_DIR) -> dict[str, Path]:
    if not data_dir.exists() and LEGACY_RAW_DATA_DIR.exists():
        data_dir = LEGACY_RAW_DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_pairs = discover_match_files(data_dir)
    matches = build_all_matches(raw_pairs)
    deliveries = build_all_deliveries(raw_pairs)
    deliveries = filter_truncated_matches(deliveries)

    valid_match_ids = set(deliveries["match_id"].unique())
    matches = matches.loc[matches["match_id"].isin(valid_match_ids)].copy()

    batting_scores = aggregate_batting_scores(deliveries, matches)
    bowling_scores = aggregate_bowling_scores(deliveries, matches)
    historical = build_historical_performance_table(batting_scores, bowling_scores)

    match_totals = deliveries.groupby("match_id", as_index=False).agg(
        match_total_runs=("runs_off_bat", "sum"),
        match_total_extras=("extras", "sum"),
        valid_delivery_count=("is_legal_delivery", "sum"),
        delivery_lines=("match_id", "size"),
    )
    matches = matches.merge(match_totals, on="match_id", how="left")
    matches["match_total_score"] = matches["match_total_runs"].fillna(0.0) + matches["match_total_extras"].fillna(0.0)
    matches["match_total_runs"] = matches["match_total_runs"].fillna(0.0)
    matches["match_total_extras"] = matches["match_total_extras"].fillna(0.0)
    matches["valid_delivery_count"] = matches["valid_delivery_count"].fillna(0).astype(int)
    matches["delivery_lines"] = matches["delivery_lines"].fillna(0).astype(int)

    all_matches_path = output_dir / "all_matches.csv"
    all_deliveries_path = output_dir / "all_117_overs.csv"
    historical_path = output_dir / "historical_fantasy_performances.csv"

    matches.to_csv(all_matches_path, index=False)
    deliveries.to_csv(all_deliveries_path, index=False)
    historical.to_csv(historical_path, index=False)

    return {
        "all_matches": all_matches_path,
        "all_117_overs": all_deliveries_path,
        "historical_fantasy_performances": historical_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical IPL fantasy data artifacts.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR, help="Directory containing raw cricket CSV files.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory to write canonical CSV artifacts.")
    args = parser.parse_args()

    artifacts = export_canonical_artifacts(args.data_dir, args.output_dir)
    print("Exported canonical artifacts:")
    for name, path in artifacts.items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
