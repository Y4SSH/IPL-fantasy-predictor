from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_10_PATH = PROJECT_ROOT / "artifacts" / "models" / "model_10.pkl"
MODEL_50_PATH = PROJECT_ROOT / "artifacts" / "models" / "model_50.pkl"
MODEL_90_PATH = PROJECT_ROOT / "artifacts" / "models" / "model_90.pkl"
PLAYER_SNAPSHOT_PATH = PROJECT_ROOT / "data_processed" / "player_features_snapshot.csv"
VENUE_LOOKUP_PATH = PROJECT_ROOT / "data_processed" / "venue_surface_lookup.csv"
ALL_MATCHES_PATH = PROJECT_ROOT / "data_processed" / "all_matches.csv"


st.set_page_config(
    page_title="T20 Fantasy Forecaster",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_artifacts() -> tuple[object, object, object, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not MODEL_10_PATH.exists() or not MODEL_50_PATH.exists() or not MODEL_90_PATH.exists():
        raise FileNotFoundError(
            "Model pickle files are missing. Run train.py to generate model_10.pkl, model_50.pkl, and model_90.pkl."
        )
    if not PLAYER_SNAPSHOT_PATH.exists():
        raise FileNotFoundError(
            "player_features_snapshot.csv is missing. Run feature_factory.py or train.py to generate the snapshot."
        )
    if not VENUE_LOOKUP_PATH.exists():
        raise FileNotFoundError(
            "venue_surface_lookup.csv is missing. Run feature_factory.py to generate the venue mapping."
        )

    with MODEL_10_PATH.open("rb") as handle:
        model_10 = pickle.load(handle)
    with MODEL_50_PATH.open("rb") as handle:
        model_50 = pickle.load(handle)
    with MODEL_90_PATH.open("rb") as handle:
        model_90 = pickle.load(handle)

    snapshot = pd.read_csv(PLAYER_SNAPSHOT_PATH)
    venue_lookup = pd.read_csv(VENUE_LOOKUP_PATH)
    if ALL_MATCHES_PATH.exists():
        all_matches = pd.read_csv(ALL_MATCHES_PATH)
    else:
        all_matches = pd.DataFrame()
    return model_10, model_50, model_90, snapshot, venue_lookup, all_matches


def resolve_venue_surface_type(venue: str, venue_lookup: pd.DataFrame) -> str:
    if venue_lookup.empty:
        return "Neutral"
    match = venue_lookup.loc[venue_lookup["venue"] == venue]
    if match.empty:
        return "Neutral"
    value = match.iloc[0].get("venue_surface_type", "Neutral")
    if pd.isna(value) or value == "":
        return "Neutral"
    return str(value)


def build_ranked_team_options(all_matches: pd.DataFrame, snapshot: pd.DataFrame) -> list[str]:
    if not all_matches.empty and {"team_1", "team_2"}.issubset(all_matches.columns):
        counts = pd.concat(
            [
                all_matches["team_1"].dropna().astype(str),
                all_matches["team_2"].dropna().astype(str),
            ],
            ignore_index=True,
        ).value_counts()
        options = counts.index.tolist()
    else:
        options = snapshot["team"].dropna().astype(str).value_counts().index.tolist()
    return options


def build_ranked_venue_options(all_matches: pd.DataFrame, snapshot: pd.DataFrame, venue_lookup: pd.DataFrame) -> list[str]:
    if not all_matches.empty and "venue" in all_matches.columns:
        counts = all_matches["venue"].dropna().astype(str).value_counts()
        options = counts.index.tolist()
    else:
        options = snapshot["venue"].dropna().astype(str).value_counts().index.tolist()

    grouped: dict[str, str] = {}
    for venue in options:
        base = venue.split(",")[0].strip()
        current = grouped.get(base)
        if current is None:
            grouped[base] = venue
            continue
        current_is_long = "," in current
        venue_is_long = "," in venue
        if venue_is_long and not current_is_long:
            grouped[base] = venue
            continue
        if venue_is_long == current_is_long:
            current_count = counts.get(current, 0) if not all_matches.empty else snapshot["venue"].value_counts().get(current, 0)
            venue_count = counts.get(venue, 0) if not all_matches.empty else snapshot["venue"].value_counts().get(venue, 0)
            if venue_count > current_count:
                grouped[base] = venue

    ranked = list(grouped.values())
    ranked.sort(key=lambda v: (- (counts.get(v, 0) if not all_matches.empty else snapshot["venue"].value_counts().get(v, 0)), v))
    return ranked


def build_inference_frame(snapshot: pd.DataFrame, batting_team: str, bowling_team: str, venue: str, venue_surface_type: str) -> pd.DataFrame:
    active = snapshot.loc[snapshot["team"].isin([batting_team, bowling_team])].copy()
    if active.empty:
        return active

    active["venue"] = venue
    active["venue_surface_type"] = venue_surface_type
    active["opp_team"] = np.where(active["team"] == batting_team, bowling_team, batting_team)
    active["batting_team"] = np.where(active["team"] == batting_team, batting_team, bowling_team)
    active["bowling_team"] = np.where(active["team"] == batting_team, bowling_team, batting_team)
    active["match_context"] = f"{batting_team} vs {bowling_team}"
    return active


def score_players(model_10: object, model_50: object, model_90: object, inference_frame: pd.DataFrame) -> pd.DataFrame:
    floor_predictions = np.asarray(model_10.predict(inference_frame), dtype=float)
    median_predictions = np.asarray(model_50.predict(inference_frame), dtype=float)
    ceiling_predictions = np.asarray(model_90.predict(inference_frame), dtype=float)

    ranked = pd.DataFrame(
        {
            "Player Name": inference_frame["player_name"].values,
            "Predicted Point Floor (10th Pctl)": floor_predictions,
            "Expected Points (50th Pctl)": median_predictions,
            "Predicted Point Ceiling (90th Pctl)": ceiling_predictions,
        }
    ).sort_values("Expected Points (50th Pctl)", ascending=False)
    return ranked.head(11).reset_index(drop=True)


def main() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>T20 Cricket Player Performance &amp; Quantile Fantasy Forecaster</h1>
            <p>Rank players by expected fantasy output and use the 10th/50th/90th percentile bands to manage risk on draft day.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_10, model_50, model_90, snapshot, venue_lookup, all_matches = load_artifacts()

    if snapshot.empty:
        st.error("The player snapshot is empty. Regenerate the feature artifacts before using the app.")
        st.stop()

    team_options = build_ranked_team_options(all_matches, snapshot)
    venue_options = build_ranked_venue_options(all_matches, snapshot, venue_lookup)

    col1, col2, col3 = st.columns(3)
    with col1:
        batting_team = st.selectbox("Select Batting Team", options=team_options)
    with col2:
        bowling_team = st.selectbox("Select Bowling Team", options=team_options)
    with col3:
        venue = st.selectbox("Select Match Venue", options=venue_options)

    if batting_team == bowling_team:
        st.error("Select two different teams for a valid match setup.")
        st.stop()

    venue_surface_type = resolve_venue_surface_type(venue, venue_lookup)

    st.caption(f"Venue surface cluster: {venue_surface_type}")

    if st.button("Generate Optimal Fantasy Lineup", type="primary"):
        inference_frame = build_inference_frame(snapshot, batting_team, bowling_team, venue, venue_surface_type)
        if inference_frame.empty:
            st.warning("No players were found for the selected teams in the snapshot.")
            st.stop()

        with st.spinner('Scoring players and generating lineup...'):
            ranked = score_players(model_10, model_50, model_90, inference_frame)
        st.success('Lineup generated')

        left, right = st.columns([1.15, 0.85])
        with left:
            st.subheader("Top 11 Fantasy Players")
            st.dataframe(ranked, use_container_width=True, hide_index=True)
        with right:
            st.subheader("Risk Guidance")
            st.markdown(
                """
                The floor estimate shows the downside if a player underperforms, the median estimate is the most stable central projection,
                and the ceiling estimate captures match-winning upside. In fantasy drafts, this interval lets you blend safe points with
                high-variance ceiling picks instead of relying on a single brittle prediction.
                """
            )
            st.metric("Selected Venue", venue)
            st.metric("Venue Cluster", venue_surface_type)
            st.metric("Eligible Players", len(inference_frame))
            if 'Predicted Point Ceiling (90th Pctl)' in ranked.columns:
                st.metric("Top Expected Points", float(ranked['Expected Points (50th Pctl)'].iloc[0]))


if __name__ == "__main__":
    main()
