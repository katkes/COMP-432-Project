"""Load, merge, and engineer leakage-safe NHL game features.

This module contains the data-facing helpers used by the submission notebook
and the command-line pipeline. It combines the Kaggle and MoneyPuck tables,
creates one row per game, and builds season and momentum features without
future leakage.

Example:
    from nhl_data_pipeline import (
        get_feature_sets,
        prepare_submission_tables,
        build_split_tables,
        resolve_data_file,
    )

    kaggle_csv = resolve_data_file("kaggle_data.csv")
    moneypuck_csv = resolve_data_file("moneypuck_all_teams.csv")
    tables = prepare_submission_tables(kaggle_csv, moneypuck_csv)
    feature_sets = get_feature_sets()
    all_features = sorted(
        {column for columns in feature_sets.values() for column in columns}
    )
    splits = build_split_tables(tables.model_df, all_features)
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd


RANDOM_STATE = 42
MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent

TEAM_NAME_TO_CODE = {
    "Anaheim Ducks": "ANA",
    "Arizona Coyotes": "ARI",
    "Atlanta Thrashers": "ATL",
    "Boston Bruins": "BOS",
    "Buffalo Sabres": "BUF",
    "Calgary Flames": "CGY",
    "Carolina Hurricanes": "CAR",
    "Chicago Blackhawks": "CHI",
    "Colorado Avalanche": "COL",
    "Columbus Blue Jackets": "CBJ",
    "Dallas Stars": "DAL",
    "Detroit Red Wings": "DET",
    "Edmonton Oilers": "EDM",
    "Florida Panthers": "FLA",
    "Los Angeles Kings": "LAK",
    "Minnesota Wild": "MIN",
    "Montreal Canadiens": "MTL",
    "Nashville Predators": "NSH",
    "New Jersey Devils": "NJD",
    "New York Islanders": "NYI",
    "New York Rangers": "NYR",
    "Ottawa Senators": "OTT",
    "Philadelphia Flyers": "PHI",
    "Phoenix Coyotes": "ARI",
    "Pittsburgh Penguins": "PIT",
    "San Jose Sharks": "SJS",
    "Seattle Kraken": "SEA",
    "St. Louis Blues": "STL",
    "Tampa Bay Lightning": "TBL",
    "Toronto Maple Leafs": "TOR",
    "Utah Hockey Club": "UTA",
    "Vancouver Canucks": "VAN",
    "Vegas Golden Knights": "VGK",
    "Washington Capitals": "WSH",
    "Winnipeg Jets": "WPG",
}

MONEYPUCK_ALIAS_TO_CODE = {
    "T.B": "TBL",
    "L.A": "LAK",
    "N.J": "NJD",
    "S.J": "SJS",
}


@dataclass
class TeamHistory:
    """Mutable season state for one team.

    Attributes:
        games_played:
            Number of completed games available before the current date.
        wins:
            Historical wins before the current date.
        goals_for_total:
            Cumulative goals scored in the current season.
        goals_against_total:
            Cumulative goals conceded in the current season.
        recent_results:
            Binary outcomes from the trailing games.
        recent_goal_diffs:
            Goal differential values from the trailing games.
        recent_xg_shares:
            MoneyPuck xGoalsPercentage values from the trailing games.

    Example:
        >>> state = TeamHistory()
        >>> state.games_played
        0
    """

    games_played: int = 0
    wins: int = 0
    goals_for_total: float = 0.0
    goals_against_total: float = 0.0
    recent_results: deque[int] = field(default_factory=lambda: deque(maxlen=5))
    recent_goal_diffs: deque[float] = field(
        default_factory=lambda: deque(maxlen=5))
    recent_xg_shares: deque[float] = field(
        default_factory=lambda: deque(maxlen=5))


@dataclass
class SubmissionTables:
    """Container for cleaned and engineered project tables.

    Attributes:
        kaggle_games:
            Cleaned Kaggle game table.
        moneypuck_team_games:
            Cleaned MoneyPuck team-level table.
        merged_games:
            One-row-per-game table formed by merging Kaggle and MoneyPuck.
        merge_report:
            Compact summary of merge coverage and mismatches.
        unmatched_games:
            Kaggle games dropped because no MoneyPuck match was found.
        score_mismatches:
            Rows where Kaggle and MoneyPuck final scores differ.
        feature_df:
            Full leakage-safe feature table before the 5-game history filter.
        model_df:
            Final modeling table shared by all feature sets.
        integrity_report:
            Summary of chronology and leakage checks.
        history_report:
            Summary of the history filter and class balance.
    """

    kaggle_games: pd.DataFrame
    moneypuck_team_games: pd.DataFrame
    merged_games: pd.DataFrame
    merge_report: pd.DataFrame
    unmatched_games: pd.DataFrame
    score_mismatches: pd.DataFrame
    feature_df: pd.DataFrame
    model_df: pd.DataFrame
    integrity_report: pd.DataFrame
    history_report: pd.DataFrame


@dataclass
class SplitTables:
    """Container for chronological train, validation, and test splits."""

    train_df: pd.DataFrame
    validation_df: pd.DataFrame
    test_df: pd.DataFrame
    split_summary: pd.DataFrame
    class_balance_summary: pd.DataFrame
    missing_feature_report: pd.DataFrame


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """Set Python and NumPy seeds.

    Args:
        seed:
            Integer seed shared by Python's ``random`` module and NumPy.

    Returns:
        None

    Example:
        >>> set_global_seed(42)
    """

    random.seed(seed)
    np.random.seed(seed)


def resolve_data_file(relative_path: str) -> Path:
    """Resolve a dataset file in local or Colab-style working directories.

    Args:
        relative_path:
            Relative filename or path to search for.

    Returns:
        Path:
            Existing path to the requested file.

    Example:
        >>> resolve_data_file("kaggle_data.csv").name
        'kaggle_data.csv'
    """

    relative = Path(relative_path)
    if relative.is_absolute() and relative.exists():
        return relative

    candidates = [
        relative,
        Path.cwd() / relative,
        PROJECT_ROOT / relative,
        PROJECT_ROOT.parent / relative,
        Path("/content") / relative,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find {relative_path}. Place it in the working directory, "
        "the repository root, or /content in Colab."
    )


def infer_season_start(game_date: pd.Timestamp) -> int:
    """Return the NHL season start year for a game date.

    Args:
        game_date:
            Calendar date of an NHL game.

    Returns:
        int:
            Starting year of the NHL season containing that game.

    Example:
        >>> infer_season_start(pd.Timestamp("2024-01-05"))
        2023
    """

    return int(game_date.year if game_date.month >= 9 else game_date.year - 1)


def load_kaggle_games(csv_path: Path | str) -> pd.DataFrame:
    """Load and clean the Kaggle NHL games table.

    Args:
        csv_path:
            Path to ``kaggle_data.csv``.

    Returns:
        pd.DataFrame:
            One-row-per-game regular-season Kaggle table.

    Example:
        >>> df = load_kaggle_games("kaggle_data.csv")
        >>> {"Date", "Home", "Away", "target"}.issubset(df.columns)
        True
    """

    usecols = [
        "Date",
        "Home",
        "Away",
        "HomeGoals",
        "AwayGoals",
        "Result",
        "Type"]
    games = pd.read_csv(csv_path, usecols=usecols)
    games["Date"] = pd.to_datetime(games["Date"], errors="coerce")
    games["HomeGoals"] = pd.to_numeric(games["HomeGoals"], errors="coerce")
    games["AwayGoals"] = pd.to_numeric(games["AwayGoals"], errors="coerce")

    games = games.dropna(
        subset=["Date", "Home", "Away", "HomeGoals", "AwayGoals"]
    ).copy()
    games["season_start"] = games["Date"].map(infer_season_start)
    games = games[games["season_start"].between(2008, 2025)].copy()
    games = games[games["Result"].fillna("Full Time") == "Full Time"].copy()
    games = games[games["Type"].fillna("") == "Regular Season"].copy()

    games["home_team"] = games["Home"].map(TEAM_NAME_TO_CODE)
    games["away_team"] = games["Away"].map(TEAM_NAME_TO_CODE)
    games["target"] = (games["HomeGoals"] > games["AwayGoals"]).astype(int)

    missing_names = games[games["home_team"].isna() |
                          games["away_team"].isna()]
    if not missing_names.empty:
        raise ValueError(
            "Some Kaggle team names are missing from the mapping.")

    return games.sort_values(["Date", "Home", "Away"]).reset_index(drop=True)


def load_moneypuck_team_games(csv_path: Path | str) -> pd.DataFrame:
    """Load and clean the MoneyPuck team-level table.

    Args:
        csv_path:
            Path to ``moneypuck_all_teams.csv``.

    Returns:
        pd.DataFrame:
            MoneyPuck rows filtered to team-level, all-situations, regular season.

    Example:
        >>> df = load_moneypuck_team_games("moneypuck_all_teams.csv")
        >>> "gameId" in df.columns
        True
    """

    usecols = [
        "gameId",
        "gameDate",
        "team",
        "opposingTeam",
        "home_or_away",
        "position",
        "situation",
        "xGoalsPercentage",
        "corsiPercentage",
        "fenwickPercentage",
        "goalsFor",
        "goalsAgainst",
        "playoffGame",
    ]
    games = pd.read_csv(csv_path, usecols=usecols)
    games = games[(games["position"] == "Team Level")
                  & (games["situation"] == "all")].copy()
    games = games[games["playoffGame"] == 0].copy()
    games["gameDate"] = pd.to_datetime(
        games["gameDate"].astype(str),
        format="%Y%m%d",
        errors="coerce",
    )
    games = games.dropna(subset=["gameDate", "team", "opposingTeam"]).copy()

    games["team"] = games["team"].replace(MONEYPUCK_ALIAS_TO_CODE)
    games["opposingTeam"] = games["opposingTeam"].replace(
        MONEYPUCK_ALIAS_TO_CODE
    )

    numeric_cols = [
        "xGoalsPercentage",
        "corsiPercentage",
        "fenwickPercentage",
        "goalsFor",
        "goalsAgainst",
    ]
    for column in numeric_cols:
        games[column] = pd.to_numeric(games[column], errors="coerce")

    games = games.rename(columns={"opposingTeam": "opponentTeam"})
    keep_cols = [
        "gameId",
        "gameDate",
        "team",
        "opponentTeam",
        "home_or_away",
        "xGoalsPercentage",
        "corsiPercentage",
        "fenwickPercentage",
        "goalsFor",
        "goalsAgainst",
    ]
    return (
        games[keep_cols]
        .sort_values(["gameDate", "gameId", "home_or_away"])
        .reset_index(drop=True)
    )


def merge_game_sources(
    kaggle_games: pd.DataFrame,
    moneypuck_team_games: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Merge Kaggle games with MoneyPuck team-level rows.

    Args:
        kaggle_games:
            Cleaned Kaggle one-row-per-game table.
        moneypuck_team_games:
            Cleaned MoneyPuck one-row-per-team table.

    Returns:
        tuple:
            ``(merged_games, merge_report, unmatched_games, score_mismatches)``.

    Example:
        >>> merged_games, report, unmatched, mismatches = merge_game_sources(
        ...     load_kaggle_games("kaggle_data.csv"),
        ...     load_moneypuck_team_games("moneypuck_all_teams.csv"),
        ... )
        >>> "gameId" in merged_games.columns
        True
    """

    home_rows = (
        moneypuck_team_games[moneypuck_team_games["home_or_away"] == "HOME"]
        .rename(
            columns={
                "gameDate": "Date",
                "team": "home_team",
                "opponentTeam": "away_team",
                "xGoalsPercentage": "home_xGoalsPercentage",
                "corsiPercentage": "home_corsiPercentage",
                "fenwickPercentage": "home_fenwickPercentage",
                "goalsFor": "home_goalsFor_mp",
                "goalsAgainst": "home_goalsAgainst_mp",
            }
        )
        .drop(columns=["home_or_away"])
    )

    away_rows = (
        moneypuck_team_games[moneypuck_team_games["home_or_away"] == "AWAY"]
        .rename(
            columns={
                "gameDate": "Date",
                "team": "away_team",
                "opponentTeam": "home_team",
                "xGoalsPercentage": "away_xGoalsPercentage",
                "corsiPercentage": "away_corsiPercentage",
                "fenwickPercentage": "away_fenwickPercentage",
                "goalsFor": "away_goalsFor_mp",
                "goalsAgainst": "away_goalsAgainst_mp",
            }
        )
        .drop(columns=["home_or_away"])
    )

    moneypuck_games = home_rows.merge(
        away_rows,
        on=["gameId", "Date", "home_team", "away_team"],
        how="inner",
    )

    coverage_check = kaggle_games.merge(
        moneypuck_games[["Date", "home_team", "away_team", "gameId"]],
        on=["Date", "home_team", "away_team"],
        how="left",
        indicator=True,
    )
    unmatched_games = (
        coverage_check[coverage_check["_merge"] != "both"][
            ["Date", "Home", "Away", "season_start", "home_team", "away_team"]
        ]
        .sort_values(["Date", "Home", "Away"])
        .reset_index(drop=True)
    )

    merged_games = kaggle_games.merge(
        moneypuck_games,
        on=["Date", "home_team", "away_team"],
        how="inner",
    ).sort_values(["Date", "gameId", "Home", "Away"]).reset_index(drop=True)

    score_mismatches = merged_games[
        (merged_games["HomeGoals"] != merged_games["home_goalsFor_mp"])
        | (merged_games["AwayGoals"] != merged_games["away_goalsFor_mp"])
    ][
        [
            "Date",
            "Home",
            "Away",
            "HomeGoals",
            "AwayGoals",
            "home_goalsFor_mp",
            "home_goalsAgainst_mp",
            "away_goalsFor_mp",
            "away_goalsAgainst_mp",
        ]
    ].reset_index(drop=True)

    merge_report = pd.DataFrame(
        {
            "metric": [
                "Kaggle regular-season games (2008-2025 seasons)",
                "MoneyPuck team-level rows after filtering",
                "Games matched across both sources",
                "Kaggle games dropped due to no MoneyPuck match",
                "Source score mismatches kept for advanced stats only",
                "Merge coverage",
            ],
            "value": [
                len(kaggle_games),
                len(moneypuck_team_games),
                len(merged_games),
                len(unmatched_games),
                len(score_mismatches),
                f"{len(merged_games) / len(kaggle_games):.2%}",
            ],
        }
    )
    return merged_games, merge_report, unmatched_games, score_mismatches


def rolling_mean(history: deque[float], window: int) -> float:
    """Return the trailing mean of a deque.

    Args:
        history:
            Deque containing ordered numeric values.
        window:
            Number of recent values to average.

    Returns:
        float:
            Trailing-window mean, or ``np.nan`` if no history exists.

    Example:
        >>> rolling_mean(deque([1, 2, 3, 4], maxlen=5), 3)
        3.0
    """

    values = list(history)[-window:]
    return float(np.mean(values)) if values else np.nan


def build_feature_dataset(merged_games: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-safe season and momentum features.

    Args:
        merged_games:
            One-row-per-game merged Kaggle + MoneyPuck table.

    Returns:
        pd.DataFrame:
            Feature table where each row represents a future game.

    Example:
        >>> merged = merge_game_sources(
        ...     load_kaggle_games("kaggle_data.csv"),
        ...     load_moneypuck_team_games("moneypuck_all_teams.csv"),
        ... )[0]
        >>> features = build_feature_dataset(merged)
        >>> "home_momentum5_win_pct" in features.columns
        True
    """

    states: dict[tuple[int, str], TeamHistory] = defaultdict(TeamHistory)
    feature_rows: list[dict[str, Any]] = []
    game_number = 0

    for _, games_on_date in merged_games.groupby("Date", sort=True):
        daily_updates: list[pd.Series] = []

        for _, game in games_on_date.iterrows():
            home_key = (int(game["season_start"]), game["home_team"])
            away_key = (int(game["season_start"]), game["away_team"])
            home_state = states[home_key]
            away_state = states[away_key]

            feature_rows.append(
                {
                    "game_number": game_number,
                    "Date": game["Date"],
                    "gameId": str(game["gameId"]),
                    "season_start": int(game["season_start"]),
                    "Home": game["Home"],
                    "Away": game["Away"],
                    "home_team": game["home_team"],
                    "away_team": game["away_team"],
                    "target": int(game["target"]),
                    "home_games_played": home_state.games_played,
                    "away_games_played": away_state.games_played,
                    "home_season_win_pct": (
                        home_state.wins / home_state.games_played
                        if home_state.games_played
                        else np.nan
                    ),
                    "away_season_win_pct": (
                        away_state.wins / away_state.games_played
                        if away_state.games_played
                        else np.nan
                    ),
                    "home_season_avg_goals_for": (
                        home_state.goals_for_total / home_state.games_played
                        if home_state.games_played
                        else np.nan
                    ),
                    "away_season_avg_goals_for": (
                        away_state.goals_for_total / away_state.games_played
                        if away_state.games_played
                        else np.nan
                    ),
                    "home_season_avg_goals_against": (
                        home_state.goals_against_total / home_state.games_played
                        if home_state.games_played
                        else np.nan
                    ),
                    "away_season_avg_goals_against": (
                        away_state.goals_against_total / away_state.games_played
                        if away_state.games_played
                        else np.nan
                    ),
                    "home_momentum3_win_pct": rolling_mean(
                        home_state.recent_results, 3
                    ),
                    "away_momentum3_win_pct": rolling_mean(
                        away_state.recent_results, 3
                    ),
                    "home_momentum3_goal_diff": rolling_mean(
                        home_state.recent_goal_diffs, 3
                    ),
                    "away_momentum3_goal_diff": rolling_mean(
                        away_state.recent_goal_diffs, 3
                    ),
                    "home_momentum3_xGoalsPercentage": rolling_mean(
                        home_state.recent_xg_shares, 3
                    ),
                    "away_momentum3_xGoalsPercentage": rolling_mean(
                        away_state.recent_xg_shares, 3
                    ),
                    "home_momentum5_win_pct": rolling_mean(
                        home_state.recent_results, 5
                    ),
                    "away_momentum5_win_pct": rolling_mean(
                        away_state.recent_results, 5
                    ),
                    "home_momentum5_goal_diff": rolling_mean(
                        home_state.recent_goal_diffs, 5
                    ),
                    "away_momentum5_goal_diff": rolling_mean(
                        away_state.recent_goal_diffs, 5
                    ),
                    "home_momentum5_xGoalsPercentage": rolling_mean(
                        home_state.recent_xg_shares, 5
                    ),
                    "away_momentum5_xGoalsPercentage": rolling_mean(
                        away_state.recent_xg_shares, 5
                    ),
                }
            )
            daily_updates.append(game)
            game_number += 1

        for game in daily_updates:
            home_key = (int(game["season_start"]), game["home_team"])
            away_key = (int(game["season_start"]), game["away_team"])
            home_state = states[home_key]
            away_state = states[away_key]

            home_win = int(game["HomeGoals"] > game["AwayGoals"])
            away_win = 1 - home_win
            goal_diff = float(game["HomeGoals"] - game["AwayGoals"])

            home_state.games_played += 1
            home_state.wins += home_win
            home_state.goals_for_total += float(game["HomeGoals"])
            home_state.goals_against_total += float(game["AwayGoals"])
            home_state.recent_results.append(home_win)
            home_state.recent_goal_diffs.append(goal_diff)
            home_state.recent_xg_shares.append(
                float(game["home_xGoalsPercentage"]))

            away_state.games_played += 1
            away_state.wins += away_win
            away_state.goals_for_total += float(game["AwayGoals"])
            away_state.goals_against_total += float(game["HomeGoals"])
            away_state.recent_results.append(away_win)
            away_state.recent_goal_diffs.append(-goal_diff)
            away_state.recent_xg_shares.append(
                float(game["away_xGoalsPercentage"]))

    feature_df = pd.DataFrame(feature_rows)
    feature_df["enough_history_5"] = (
        (feature_df["home_games_played"] >= 5)
        & (feature_df["away_games_played"] >= 5)
    )
    return (
        feature_df.sort_values(["Date", "gameId", "Home", "Away"])
        .reset_index(drop=True)
    )


def summarize_prior_team_games(
    prior_games: pd.DataFrame,
    team_code: str,
) -> dict[str, float]:
    """Recompute a team's historical statistics from prior rows only.

    Args:
        prior_games:
            Chronologically earlier merged-game rows.
        team_code:
            Abbreviated team code such as ``NYR`` or ``TOR``.

    Returns:
        dict:
            Season and momentum statistics recomputed from the provided rows.

    Example:
        >>> merged = merge_game_sources(
        ...     load_kaggle_games("kaggle_data.csv"),
        ...     load_moneypuck_team_games("moneypuck_all_teams.csv"),
        ... )[0]
        >>> summary = summarize_prior_team_games(merged.iloc[:10], merged.iloc[0]["home_team"])
        >>> "games_played" in summary
        True
    """

    wins: list[int] = []
    goals_for: list[float] = []
    goals_against: list[float] = []
    goal_diffs: list[float] = []
    xg_shares: list[float] = []

    for game in prior_games.itertuples(index=False):
        if game.home_team == team_code:
            wins.append(int(game.target))
            goals_for.append(float(game.HomeGoals))
            goals_against.append(float(game.AwayGoals))
            goal_diffs.append(float(game.HomeGoals - game.AwayGoals))
            xg_shares.append(float(game.home_xGoalsPercentage))
        elif game.away_team == team_code:
            wins.append(1 - int(game.target))
            goals_for.append(float(game.AwayGoals))
            goals_against.append(float(game.HomeGoals))
            goal_diffs.append(float(game.AwayGoals - game.HomeGoals))
            xg_shares.append(float(game.away_xGoalsPercentage))

    def safe_avg(values: list[float]) -> float:
        return float(np.mean(values)) if values else np.nan

    return {
        "games_played": float(len(wins)),
        "season_win_pct": safe_avg(wins),
        "season_avg_goals_for": safe_avg(goals_for),
        "season_avg_goals_against": safe_avg(goals_against),
        "momentum3_win_pct": safe_avg(wins[-3:]),
        "momentum3_goal_diff": safe_avg(goal_diffs[-3:]),
        "momentum3_xGoalsPercentage": safe_avg(xg_shares[-3:]),
        "momentum5_win_pct": safe_avg(wins[-5:]),
        "momentum5_goal_diff": safe_avg(goal_diffs[-5:]),
        "momentum5_xGoalsPercentage": safe_avg(xg_shares[-5:]),
    }


def values_match(left: float, right: float, tolerance: float = 1e-12) -> bool:
    """Check whether two values match, including shared NaNs.

    Args:
        left:
            First scalar value.
        right:
            Second scalar value.
        tolerance:
            Absolute tolerance for floating-point comparisons.

    Returns:
        bool:
            ``True`` when the two values match.
    """

    if pd.isna(left) and pd.isna(right):
        return True
    return bool(np.isclose(left, right, atol=tolerance, rtol=0.0))


def run_integrity_checks(
    feature_df: pd.DataFrame,
    merged_games: pd.DataFrame,
) -> pd.DataFrame:
    """Verify chronology, uniqueness, and leakage-safe feature construction.

    Args:
        feature_df:
            Engineered feature table.
        merged_games:
            Chronologically sorted merged-game table.

    Returns:
        pd.DataFrame:
            Summary of the integrity checks.

    Example:
        >>> tables = prepare_submission_tables("kaggle_data.csv", "moneypuck_all_teams.csv")
        >>> bool(tables.integrity_report["status"].all())
        True
    """

    sample_count = min(20, len(feature_df))
    sampled_indices = np.linspace(
        0,
        len(feature_df) - 1,
        num=sample_count,
        dtype=int)
    leaked_rows: list[dict[str, Any]] = []

    for idx in sampled_indices:
        current = feature_df.iloc[idx]
        prior_games = merged_games[merged_games["Date"] < current["Date"]]
        prior_games = prior_games[
            prior_games["season_start"] == current["season_start"]
        ]

        home_summary = summarize_prior_team_games(
            prior_games, current["home_team"])
        away_summary = summarize_prior_team_games(
            prior_games, current["away_team"])

        comparisons = [
            ("home_games_played",
             home_summary["games_played"]),
            ("away_games_played",
             away_summary["games_played"]),
            ("home_season_win_pct",
             home_summary["season_win_pct"]),
            ("away_season_win_pct",
             away_summary["season_win_pct"]),
            ("home_season_avg_goals_for",
             home_summary["season_avg_goals_for"]),
            ("away_season_avg_goals_for",
             away_summary["season_avg_goals_for"]),
            ("home_season_avg_goals_against",
                home_summary["season_avg_goals_against"],
             ),
            ("away_season_avg_goals_against",
                away_summary["season_avg_goals_against"],
             ),
            ("home_momentum3_win_pct",
             home_summary["momentum3_win_pct"]),
            ("away_momentum3_win_pct",
             away_summary["momentum3_win_pct"]),
            ("home_momentum3_goal_diff",
             home_summary["momentum3_goal_diff"]),
            ("away_momentum3_goal_diff",
             away_summary["momentum3_goal_diff"]),
            ("home_momentum3_xGoalsPercentage",
                home_summary["momentum3_xGoalsPercentage"],
             ),
            ("away_momentum3_xGoalsPercentage",
                away_summary["momentum3_xGoalsPercentage"],
             ),
            ("home_momentum5_win_pct",
             home_summary["momentum5_win_pct"]),
            ("away_momentum5_win_pct",
             away_summary["momentum5_win_pct"]),
            ("home_momentum5_goal_diff",
             home_summary["momentum5_goal_diff"]),
            ("away_momentum5_goal_diff",
             away_summary["momentum5_goal_diff"]),
            ("home_momentum5_xGoalsPercentage",
                home_summary["momentum5_xGoalsPercentage"],
             ),
            ("away_momentum5_xGoalsPercentage",
                away_summary["momentum5_xGoalsPercentage"],
             ),
        ]

        for feature_name, expected_value in comparisons:
            if not values_match(current[feature_name], expected_value):
                leaked_rows.append(
                    {
                        "game_number": int(current["game_number"]),
                        "feature": feature_name,
                        "observed": current[feature_name],
                        "expected": expected_value,
                    }
                )

    if leaked_rows:
        leaked_df = pd.DataFrame(leaked_rows)
        raise AssertionError(
            "Leakage or feature-history mismatch detected. Sample mismatches:\n" +
            leaked_df.head().to_string(
                index=False))

    return pd.DataFrame(
        {
            "check": [
                "Merged games are unique by date/home/away",
                "Feature rows remain chronologically sorted",
                "Sampled history rows match leakage-safe recomputation with same-date games excluded",
            ],
            "status": [
                merged_games.duplicated(
                    subset=[
                        "Date",
                        "Home",
                        "Away"]).sum() == 0,
                feature_df["Date"].is_monotonic_increasing,
                len(leaked_rows) == 0,
            ],
        })


def get_feature_sets() -> dict[str, list[str]]:
    """Return the three feature sets used in the project.

    Returns:
        dict:
            Mapping from feature-set name to list of column names.

    Example:
        >>> feature_sets = get_feature_sets()
        >>> "Baseline + Momentum (5)" in feature_sets
        True
    """

    baseline_features = [
        "home_season_win_pct",
        "away_season_win_pct",
        "home_season_avg_goals_for",
        "away_season_avg_goals_for",
        "home_season_avg_goals_against",
        "away_season_avg_goals_against",
    ]
    momentum3_features = baseline_features + [
        "home_momentum3_win_pct",
        "away_momentum3_win_pct",
        "home_momentum3_goal_diff",
        "away_momentum3_goal_diff",
        "home_momentum3_xGoalsPercentage",
        "away_momentum3_xGoalsPercentage",
    ]
    momentum5_features = baseline_features + [
        "home_momentum5_win_pct",
        "away_momentum5_win_pct",
        "home_momentum5_goal_diff",
        "away_momentum5_goal_diff",
        "home_momentum5_xGoalsPercentage",
        "away_momentum5_xGoalsPercentage",
    ]

    return {
        "Baseline": baseline_features,
        "Baseline + Momentum (3)": momentum3_features,
        "Baseline + Momentum (5)": momentum5_features,
    }


def chronological_split(
    frame: pd.DataFrame,
    train_frac: float = 0.70,
    validation_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a chronologically sorted table on whole-date boundaries.

    Args:
        frame:
            Chronologically sorted modeling table.
        train_frac:
            Fraction of dates assigned to training.
        validation_frac:
            Fraction of dates assigned to validation.

    Returns:
        tuple:
            ``(train_df, validation_df, test_df)``.

    Example:
        >>> tables = prepare_submission_tables("kaggle_data.csv", "moneypuck_all_teams.csv")
        >>> train_df, val_df, test_df = chronological_split(tables.model_df)
        >>> len(train_df) + len(val_df) + len(test_df) == len(tables.model_df)
        True
    """

    unique_dates = np.array(sorted(frame["Date"].drop_duplicates()))
    train_end = max(1, int(len(unique_dates) * train_frac))
    validation_end = max(
        train_end + 1,
        int(len(unique_dates) * (train_frac + validation_frac)),
    )
    validation_end = min(validation_end, len(unique_dates) - 1)

    train_cutoff = unique_dates[train_end - 1]
    validation_cutoff = unique_dates[validation_end - 1]

    train_df = frame[frame["Date"] <= train_cutoff].copy()
    validation_df = frame[
        (frame["Date"] > train_cutoff) & (frame["Date"] <= validation_cutoff)
    ].copy()
    test_df = frame[frame["Date"] > validation_cutoff].copy()
    return train_df, validation_df, test_df


def prepare_submission_tables(
    kaggle_csv: Path | str,
    moneypuck_csv: Path | str,
) -> SubmissionTables:
    """Load, merge, engineer, and validate the project tables.

    Args:
        kaggle_csv:
            Path to the Kaggle CSV.
        moneypuck_csv:
            Path to the MoneyPuck CSV.

    Returns:
        SubmissionTables:
            Dataclass containing all cleaned tables and summary reports.

    Example:
        >>> tables = prepare_submission_tables("kaggle_data.csv", "moneypuck_all_teams.csv")
        >>> len(tables.model_df) > 0
        True
    """

    kaggle_games = load_kaggle_games(kaggle_csv)
    moneypuck_team_games = load_moneypuck_team_games(moneypuck_csv)
    merged_games, merge_report, unmatched_games, score_mismatches = merge_game_sources(
        kaggle_games, moneypuck_team_games, )
    feature_df = build_feature_dataset(merged_games)
    model_df = feature_df[feature_df["enough_history_5"]
                          ].reset_index(drop=True)
    integrity_report = run_integrity_checks(feature_df, merged_games)

    history_report = pd.DataFrame(
        {
            "metric": [
                "Merged games before history filter",
                "Games kept after common 5-game history filter",
                "Games dropped because one team lacked 5 prior games",
                "Modeling date range",
                "Home-win rate in modeling data",
            ],
            "value": [
                len(feature_df),
                len(model_df),
                len(feature_df) - len(model_df),
                f"{model_df['Date'].min().date()} to {model_df['Date'].max().date()}",
                f"{model_df['target'].mean():.3f}",
            ],
        }
    )

    return SubmissionTables(
        kaggle_games=kaggle_games,
        moneypuck_team_games=moneypuck_team_games,
        merged_games=merged_games,
        merge_report=merge_report,
        unmatched_games=unmatched_games,
        score_mismatches=score_mismatches,
        feature_df=feature_df,
        model_df=model_df,
        integrity_report=integrity_report,
        history_report=history_report,
    )


def build_split_tables(
    model_df: pd.DataFrame,
    all_model_features: list[str],
) -> SplitTables:
    """Create chronological splits and summary tables.

    Args:
        model_df:
            Final modeling table shared by all feature sets.
        all_model_features:
            Union of all numeric feature columns used by the models.

    Returns:
        SplitTables:
            Dataclass with split DataFrames and summary reports.
    """

    train_df, validation_df, test_df = chronological_split(model_df)
    if not (train_df["Date"].max() <
            validation_df["Date"].min() < test_df["Date"].min()):
        raise AssertionError("Chronological split boundaries are invalid.")

    split_summary = pd.DataFrame(
        {
            "split": ["Train", "Validation", "Test"],
            "rows": [len(train_df), len(validation_df), len(test_df)],
            "start_date": [
                train_df["Date"].min().date(),
                validation_df["Date"].min().date(),
                test_df["Date"].min().date(),
            ],
            "end_date": [
                train_df["Date"].max().date(),
                validation_df["Date"].max().date(),
                test_df["Date"].max().date(),
            ],
        }
    )

    class_balance_summary = pd.DataFrame(
        {
            "split": ["Train", "Validation", "Test"],
            "home_win_rate": [
                train_df["target"].mean(),
                validation_df["target"].mean(),
                test_df["target"].mean(),
            ],
            "home_loss_rate": [
                1 - train_df["target"].mean(),
                1 - validation_df["target"].mean(),
                1 - test_df["target"].mean(),
            ],
        }
    )

    missing_feature_report = pd.DataFrame(
        {
            "metric": [
                "Missing engineered values after 5-game history filter",
                "Any duplicated modeling rows",
            ],
            "value": [
                int(model_df[all_model_features].isna().sum().sum()),
                int(model_df.duplicated(subset=["Date", "Home", "Away"]).sum()),
            ],
        }
    )

    return SplitTables(
        train_df=train_df,
        validation_df=validation_df,
        test_df=test_df,
        split_summary=split_summary,
        class_balance_summary=class_balance_summary,
        missing_feature_report=missing_feature_report,
    )
