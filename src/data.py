"""Pull and assemble the modeling tables.

Two outputs, both cached to data/processed/ so that re-running costs nothing:

  team_season_table(seasons) -> one row per (season, team) with EVERY stat in
      STAT_REGISTRY computed. Deliberately computes all of them, not just the
      ones in config.features.stats, so that changing the config never forces a
      re-assembly. That is what makes the mix-and-match loop fast.

  game_table(seasons) -> one row per game with canonical team names, a signed
      location indicator, and the winner.

features.py joins these two.

A note on the modeling universe: CBBD's /stats/team/season returns every team a
D-I school played, including ~336 non-D-I opponents per season that have as few
as one game and no conference. Those are filtered out here -- both from the team
table and from the game table -- because a team with 1 game has meaningless
season aggregates and would poison both training and imputation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import cbbd_client as api
from . import names
from . import ratings as ratings_mod
from .config import PROCESSED_DIR, Config

# Bump when STAT_REGISTRY gains or loses a column. It is part of every cache
# filename, so a schema change produces new files instead of silently serving a
# parquet that predates the new stats.
SCHEMA_VERSION = "v2"

# Ridge penalty for our own adjusted efficiency. Not a guess: tuned by
# maximizing correlation against CBBD's published whole-season ratings, which
# peaked at r=0.995 for net rating. See src/ratings.py.
RIDGE_ALPHA = 100.0

# ---------------------------------------------------------------------------
# STAT REGISTRY
# Maps the stable names you use in config.features.stats to their source.
# ("stats"|"adj"|"srs", column) reads a column directly; ("derived", fn) computes.
# Add a row here to expose a new stat to the config knob.
# ---------------------------------------------------------------------------
_FF = "four_factors"

STAT_REGISTRY: dict[str, tuple[str, object]] = {
    # --- opponent-adjusted efficiency (whole-season; LEAKS, see README
    # "Leakage -- found, measured, fixed"; prefer the rs_adj_* stats below)
    "adj_off_rating": ("adj", "offensive_rating"),
    "adj_def_rating": ("adj", "defensive_rating"),
    "adj_net_rating": ("adj", "net_rating"),
    # --- opponent-adjusted efficiency, REGULAR SEASON ONLY (leak-free).
    # Computed by src/ratings.py from per-game box scores rather than read from
    # /ratings/adjusted, which has no season_type parameter and therefore
    # includes a team's own tournament games. CBBD files conference tournaments
    # under `regular`, so these contain exactly what was knowable on Selection
    # Sunday. Prefer these over adj_* for any backtest you intend to believe.
    "rs_adj_off_rating": ("rs", "adj_off"),
    "rs_adj_def_rating": ("rs", "adj_def"),
    "rs_adj_net_rating": ("rs", "adj_net"),
    # --- SRS
    "srs_rating": ("srs", "rating"),
    # --- tempo
    "pace": ("stats", "pace"),
    # --- raw (unadjusted) efficiency, points per 100 possessions
    "off_rating": ("stats", "team_stats_rating"),
    "def_rating": ("stats", "opponent_stats_rating"),
    # --- four factors, offense (what the team did)
    "off_efg_pct": ("stats", f"team_stats_{_FF}_effective_field_goal_pct"),
    "off_turnover_ratio": ("stats", f"team_stats_{_FF}_turnover_ratio"),
    "off_oreb_pct": ("stats", f"team_stats_{_FF}_offensive_rebound_pct"),
    "off_ft_rate": ("stats", f"team_stats_{_FF}_free_throw_rate"),
    # --- four factors, defense (what opponents did against them; lower = better)
    "def_efg_pct": ("stats", f"opponent_stats_{_FF}_effective_field_goal_pct"),
    "def_turnover_ratio": ("stats", f"opponent_stats_{_FF}_turnover_ratio"),
    "def_oreb_pct": ("stats", f"opponent_stats_{_FF}_offensive_rebound_pct"),
    "def_ft_rate": ("stats", f"opponent_stats_{_FF}_free_throw_rate"),
    # --- shooting
    "off_true_shooting": ("stats", "team_stats_true_shooting"),
    "def_true_shooting": ("stats", "opponent_stats_true_shooting"),
    "off_three_pt_pct": ("stats", "team_stats_three_point_field_goals_pct"),
    "def_three_pt_pct": ("stats", "opponent_stats_three_point_field_goals_pct"),
    "off_two_pt_pct": ("stats", "team_stats_two_point_field_goals_pct"),
    "def_two_pt_pct": ("stats", "opponent_stats_two_point_field_goals_pct"),
    "off_ft_pct": ("stats", "team_stats_free_throws_pct"),
    # --- three-point volume (rate of FGA that are threes)
    "off_three_pt_rate": (
        "derived",
        lambda d: d["team_stats_three_point_field_goals_attempted"]
        / d["team_stats_field_goals_attempted"].replace(0, np.nan),
    ),
    "def_three_pt_rate": (
        "derived",
        lambda d: d["opponent_stats_three_point_field_goals_attempted"]
        / d["opponent_stats_field_goals_attempted"].replace(0, np.nan),
    ),
    # --- counting stats, normalized per 100 possessions so pace does not
    #     masquerade as skill
    "off_assists": ("derived", lambda d: _per100(d, "team_stats_assists")),
    "off_blocks": ("derived", lambda d: _per100(d, "team_stats_blocks")),
    "off_steals": ("derived", lambda d: _per100(d, "team_stats_steals")),
    "off_oreb": ("derived", lambda d: _per100(d, "team_stats_rebounds_offensive")),
    "off_dreb": ("derived", lambda d: _per100(d, "team_stats_rebounds_defensive")),
    "off_fouls": ("derived", lambda d: _per100(d, "team_stats_fouls_total")),
    "off_points_in_paint": (
        "derived",
        lambda d: _per100(d, "team_stats_points_in_paint"),
    ),
    "off_fast_break_points": (
        "derived",
        lambda d: _per100(d, "team_stats_points_fast_break"),
    ),
    # --- record
    "win_pct": (
        "derived",
        lambda d: d["wins"] / (d["wins"] + d["losses"]).replace(0, np.nan),
    ),
    "games_played": ("stats", "games"),
}


def _per100(d: pd.DataFrame, col: str) -> pd.Series:
    """Counting stat per 100 possessions."""
    poss = d["team_stats_possessions"].replace(0, np.nan)
    return d[col] / poss * 100.0


def available_stats() -> list[str]:
    """Every name you may put in config.features.stats."""
    return sorted(STAT_REGISTRY)


class UnknownStatError(ValueError):
    pass


def validate_stats(stats: list[str]) -> None:
    """Raise a helpful error if the config names a stat that does not exist."""
    unknown = [s for s in stats if s not in STAT_REGISTRY]
    if unknown:
        raise UnknownStatError(
            f"config.features.stats contains unknown stat(s): {unknown}\n"
            f"Available stats ({len(STAT_REGISTRY)}):\n  "
            + "\n  ".join(available_stats())
        )


# ---------------------------------------------------------------------------
# Team-season table
# ---------------------------------------------------------------------------
def _d1_teams(season: int) -> set[str]:
    """Canonical names of the D-I teams for a season, per CBBD's /teams."""
    teams = api.get_teams(season)
    col = "school" if "school" in teams.columns else "team"
    return set(names.canonical_series(teams[col]))


def _regular_season_ratings(season: int) -> pd.DataFrame:
    """Leak-free adjusted efficiency for `season`, from regular-season games.

    Returns an empty frame (rather than raising) if the box scores are not
    available for a season -- check_stat_coverage() then reports it as a dead
    stat with an actionable message, which is the same treatment srs_rating gets.
    """
    box = api.get_game_team_stats(season, "regular")
    if box.empty:
        return pd.DataFrame()
    return ratings_mod.adjusted_efficiency(
        box, d1_teams=_d1_teams(season), alpha=RIDGE_ALPHA
    )


def build_team_season(season: int, min_games: int = 10) -> pd.DataFrame:
    """One row per D-I team for `season`, with every registry stat computed."""
    stats = api.get_team_season_stats(season, "regular")
    adj = api.get_adjusted_efficiency(season)
    srs = api.get_srs(season)

    if stats.empty:
        return pd.DataFrame()

    # Our own leak-free adjusted efficiency. Note this reads the box scores
    # directly rather than going through game_table(), which would be circular:
    # game_table() calls team_season_table(), which calls this function.
    rs = _regular_season_ratings(season)

    stats = stats.copy()
    stats["team_key"] = names.canonical_series(stats["team"])

    # Restrict to the D-I universe and to teams with a meaningful sample.
    d1 = _d1_teams(season)
    before = len(stats)
    stats = stats[stats["team_key"].isin(d1)]
    stats = stats[stats["games"] >= min_games]
    dropped = before - len(stats)

    out = pd.DataFrame(
        {
            "season": season,
            "team_key": stats["team_key"].to_numpy(),
            "team": stats["team"].to_numpy(),
            "conference": stats["conference"].to_numpy(),
            "games": stats["games"].to_numpy(),
        }
    )

    # Ratings frames are keyed by team name too. Either can come back EMPTY for
    # a given season -- CBBD publishes no SRS for the in-progress/most recent
    # season, for instance -- so guard rather than KeyError. The resulting all-NaN
    # column is then caught by check_stat_coverage() with an actionable message.
    def _key_index(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or "team" not in df.columns:
            return pd.DataFrame()
        df = df.copy()
        df["team_key"] = names.canonical_series(df["team"])
        return df.drop_duplicates("team_key").set_index("team_key")

    adj = _key_index(adj)
    srs = _key_index(srs)
    # Already keyed by canonical team_key, so it skips _key_index.
    rs = rs.set_index("team_key") if not rs.empty else pd.DataFrame()

    sidx = stats.set_index("team_key")

    for name, (source, spec) in STAT_REGISTRY.items():
        if source == "stats":
            out[name] = sidx[spec].to_numpy() if spec in sidx.columns else np.nan
        elif source == "adj":
            out[name] = (
                adj[spec].reindex(out["team_key"]).to_numpy()
                if spec in adj.columns
                else np.nan
            )
        elif source == "srs":
            out[name] = (
                srs[spec].reindex(out["team_key"]).to_numpy()
                if spec in srs.columns
                else np.nan
            )
        elif source == "rs":
            out[name] = (
                rs[spec].reindex(out["team_key"]).to_numpy()
                if spec in rs.columns
                else np.nan
            )
        elif source == "derived":
            out[name] = np.asarray(spec(sidx), dtype=float)
        else:  # pragma: no cover - registry is authored, not user input
            raise ValueError(f"bad registry source {source!r} for {name!r}")

    # Collision guard: two DISTINCT source names must never share a canonical
    # key. This caught "Boston College" and "Boston University" both collapsing
    # to "boston", which silently gave both schools identical ratings.
    collided = (
        out.groupby("team_key")["team"]
        .nunique()
        .loc[lambda s: s > 1]
    )
    if len(collided):
        detail = {
            k: sorted(out.loc[out["team_key"] == k, "team"].unique())
            for k in collided.index
        }
        raise ValueError(
            f"Team-name collision in season {season}: distinct schools share a "
            f"canonical key, which would merge their stats.\n  {detail}\n"
            "Fix the normalization rules in src/names.py or add an explicit "
            "disambiguation to data/inputs/aliases.csv."
        )

    out.attrs["dropped_non_d1_or_small"] = dropped
    return out.reset_index(drop=True)


def team_season_table(
    seasons: list[int], min_games: int = 10, rebuild: bool = False
) -> pd.DataFrame:
    """Team-season stats for many seasons, cached to data/processed/."""
    tag = f"{SCHEMA_VERSION}_{min(seasons)}_{max(seasons)}_{len(seasons)}_{min_games}"
    path = PROCESSED_DIR / f"team_seasons_{tag}.parquet"
    if path.exists() and not rebuild:
        return pd.read_parquet(path)

    frames = [build_team_season(s, min_games) for s in seasons]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(path, index=False)
    return df


# ---------------------------------------------------------------------------
# Game table
# ---------------------------------------------------------------------------
def build_games(season: int, include_postseason: bool = True) -> pd.DataFrame:
    """One row per completed game for `season`.

    Columns: season, season_type, date, tournament, game_notes,
             home_key, away_key, home_points, away_points, neutral_site,
             home_won, home_seed, away_seed.
    """
    frames = [api.get_games(season, "regular")]
    if include_postseason:
        post = api.get_games(season, "postseason")
        if not post.empty:
            frames.append(post)
    games = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if games.empty:
        return games

    # Completed games only: a scheduled/cancelled game has no winner to learn from.
    games = games[games["home_points"].notna() & games["away_points"].notna()]
    games = games[games["home_points"] != games["away_points"]]  # no ties in CBB

    out = pd.DataFrame(
        {
            "game_id": games["id"].to_numpy(),
            "season": games["season"].to_numpy(),
            "season_type": games["season_type"].astype("string").to_numpy(),
            "date": pd.to_datetime(games["start_date"], errors="coerce", utc=True),
            "tournament": games["tournament"].astype("string").to_numpy(),
            "game_notes": games.get("game_notes", pd.Series(index=games.index, dtype="string"))
            .astype("string")
            .to_numpy(),
            "home_key": names.canonical_series(games["home_team"]).to_numpy(),
            "away_key": names.canonical_series(games["away_team"]).to_numpy(),
            "home_points": games["home_points"].to_numpy(),
            "away_points": games["away_points"].to_numpy(),
            "neutral_site": games["neutral_site"].fillna(False).astype(bool).to_numpy(),
            "home_seed": pd.to_numeric(games.get("home_seed"), errors="coerce").to_numpy()
            if "home_seed" in games.columns
            else np.nan,
            "away_seed": pd.to_numeric(games.get("away_seed"), errors="coerce").to_numpy()
            if "away_seed" in games.columns
            else np.nan,
        }
    )
    out["home_won"] = (out["home_points"] > out["away_points"]).astype(int)
    out["is_ncaa"] = out["tournament"].str.contains("NCAA", na=False)
    return out.reset_index(drop=True)


def game_table(
    seasons: list[int], min_games: int = 10, rebuild: bool = False
) -> pd.DataFrame:
    """Games across seasons, restricted to matchups where BOTH teams are in the
    D-I team-season table (so every game has features on both sides)."""
    tag = f"{SCHEMA_VERSION}_{min(seasons)}_{max(seasons)}_{len(seasons)}_{min_games}"
    path = PROCESSED_DIR / f"games_{tag}.parquet"
    if path.exists() and not rebuild:
        return pd.read_parquet(path)

    ts = team_season_table(seasons, min_games=min_games, rebuild=rebuild)
    valid = set(zip(ts["season"], ts["team_key"]))

    frames = []
    for s in seasons:
        g = build_games(s)
        if g.empty:
            continue
        keep = [
            (se, h) in valid and (se, a) in valid
            for se, h, a in zip(g["season"], g["home_key"], g["away_key"])
        ]
        frames.append(g[pd.Series(keep, index=g.index)])
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(path, index=False)
    return df


class StatCoverageError(ValueError):
    pass


def check_stat_coverage(
    team_seasons: pd.DataFrame, cfg: Config, raise_on_missing: bool = True
) -> pd.DataFrame:
    """Verify every configured stat actually exists in every season it is needed.

    This exists because of a real trap: CBBD publishes no SRS ratings for the
    most recent season, so `srs_rating` is entirely NaN for season_predict. With
    na_strategy=impute that would silently become "every 2026 team has exactly
    league-average SRS" -- a dead feature that quietly degrades the bracket
    instead of failing. Catch it loudly instead.

    Returns a coverage table (stat x season -> fraction present).
    """
    stats = cfg.features.active_stats()
    seasons = cfg.all_seasons
    rows = []
    for s in seasons:
        sub = team_seasons[team_seasons["season"] == s]
        if sub.empty:
            continue
        for st in stats:
            rows.append(
                {"season": s, "stat": st, "coverage": float(sub[st].notna().mean())}
            )
    cov = pd.DataFrame(rows).pivot(index="stat", columns="season", values="coverage")

    dead = {}
    for st in stats:
        empty_seasons = [s for s in cov.columns if cov.loc[st, s] == 0.0]
        if empty_seasons:
            dead[st] = empty_seasons

    if dead:
        lines = [
            f"  {st}: NO DATA in season(s) {ss}" for st, ss in sorted(dead.items())
        ]
        msg = (
            "Configured stats are entirely missing for some seasons:\n"
            + "\n".join(lines)
            + "\n\nImputing these would replace a real signal with a constant, so this "
            "is refused. Fix by removing the stat from config.features.stats, or by "
            "excluding the affected season.\n"
            f"(Predicting season {cfg.season_predict}.)"
        )
        if raise_on_missing:
            raise StatCoverageError(msg)
        print("WARNING: " + msg)
    return cov


def load_all(
    cfg: Config, rebuild: bool = False, check_coverage: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience: (games, team_seasons) for every season the config needs."""
    validate_stats(cfg.features.stats)
    seasons = cfg.all_seasons
    ts = team_season_table(seasons, cfg.min_games, rebuild)
    g = game_table(seasons, cfg.min_games, rebuild)
    if check_coverage and not ts.empty:
        check_stat_coverage(ts, cfg)
    return g, ts
