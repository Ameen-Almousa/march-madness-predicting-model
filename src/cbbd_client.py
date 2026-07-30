"""CBBD API wrapper with an aggressive disk cache and a live-call counter.

The free CBBD tier allows 1,000 calls per MONTH, so the cache is not an
optimization here -- it is the thing that makes the project possible. Every
response is written to data/raw/ keyed by a hash of (endpoint, sorted params).
Nothing hits the network if a cache file exists.

Two details that matter:

1. /games and /games/teams return only the FIRST 3000 matching rows. Division I
   plays roughly 5,800 regular-season games a season, so a naive
   `get_games(season=2025)` silently truncates and you would never notice.
   `get_games` therefore chunks by month and concatenates.

2. Call accounting is global and printed on demand via report_calls(), so you
   always know what a run cost you.

Usage:
    from src import cbbd_client as api
    games = api.get_games(2025, "regular")
    api.report_calls()
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from dotenv import load_dotenv

from .config import PROJECT_ROOT, RAW_DIR

_HOST = "https://api.collegebasketballdata.com"

# --- live call accounting ------------------------------------------------
LIVE_CALLS: int = 0
CACHE_HITS: int = 0
_CALL_LOG: list[str] = []


class MissingAPIKeyError(RuntimeError):
    pass


def reset_counters() -> None:
    global LIVE_CALLS, CACHE_HITS
    LIVE_CALLS = 0
    CACHE_HITS = 0
    _CALL_LOG.clear()


def report_calls(verbose: bool = False) -> dict[str, int]:
    """Print and return this run's cache hits vs. live API calls."""
    print(
        f"[cbbd] live API calls this run: {LIVE_CALLS}   "
        f"(cache hits: {CACHE_HITS})   budget: 1000/month"
    )
    if verbose and _CALL_LOG:
        for line in _CALL_LOG:
            print(f"       {line}")
    return {"live_calls": LIVE_CALLS, "cache_hits": CACHE_HITS}


def get_api_key() -> str:
    """Read CBBD_API_KEY from .env (or the environment). Never hardcoded."""
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.getenv("CBBD_API_KEY", "").strip()
    if not key or key == "paste_your_key_here":
        raise MissingAPIKeyError(
            "CBBD_API_KEY is not set.\n"
            f"  1. Get a free key at https://collegebasketballdata.com/key\n"
            f"  2. Copy {PROJECT_ROOT / '.env.example'} to {PROJECT_ROOT / '.env'}\n"
            "  3. Paste the key in as CBBD_API_KEY=..."
        )
    return key


def _client():
    """Build a configured cbbd ApiClient. Imported lazily so that modules which
    only read the cache do not require the package or a key."""
    import cbbd

    configuration = cbbd.Configuration(host=_HOST)
    configuration.access_token = get_api_key()
    return cbbd.ApiClient(configuration)


# --- cache ---------------------------------------------------------------
def _cache_key(endpoint: str, params: dict) -> str:
    """Stable hash of endpoint + params. Sorted so key order never matters."""
    payload = json.dumps({"endpoint": endpoint, "params": params}, sort_keys=True, default=str)
    digest = hashlib.sha1(payload.encode()).hexdigest()[:16]
    safe = endpoint.replace("/", "_").strip("_")
    return f"{safe}__{digest}"


def _cache_path(endpoint: str, params: dict) -> Path:
    return RAW_DIR / f"{_cache_key(endpoint, params)}.parquet"


_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _snake_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename camelCase API columns to snake_case.

    cbbd models expose snake_case *attributes* but `.to_dict()` emits the API's
    camelCase serialization names ("homeTeam", "neutralSite"). Normalizing once
    here means every downstream module can rely on snake_case, and applying it
    on cache reads too keeps files written before this existed valid.
    """
    if df.empty:
        return df
    return df.rename(columns=lambda c: _CAMEL_RE.sub("_", str(c)).lower())


def _models_to_frame(models: list[Any]) -> pd.DataFrame:
    """Flatten a list of cbbd pydantic models into a flat DataFrame.

    Nested objects (team_stats.four_factors.*) become underscore-joined
    columns via json_normalize. List-valued columns (period points) are
    JSON-encoded so parquet stays happy.
    """
    if not models:
        return pd.DataFrame()
    records = []
    for m in models:
        if hasattr(m, "to_dict"):
            records.append(m.to_dict())
        elif isinstance(m, dict):
            records.append(m)
        else:
            records.append(dict(m))
    df = pd.json_normalize(records, sep="_")
    for col in df.columns:
        if df[col].map(lambda v: isinstance(v, (list, dict))).any():
            df[col] = df[col].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    return df


def cached_call(
    endpoint: str,
    fn: Callable[..., Any],
    params: dict | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Return a DataFrame for one API call, reading the disk cache first.

    Args:
        endpoint: logical name, e.g. "games" -- used in the cache filename.
        fn: the bound cbbd method to call.
        params: kwargs passed to `fn` AND used to build the cache key.
        force_refresh: bypass the cache and spend a live call.
    """
    global LIVE_CALLS, CACHE_HITS
    params = params or {}
    path = _cache_path(endpoint, params)

    if path.exists() and not force_refresh:
        CACHE_HITS += 1
        return _snake_columns(pd.read_parquet(path))

    models = fn(**params)
    LIVE_CALLS += 1
    _CALL_LOG.append(
        f"{datetime.now(timezone.utc):%H:%M:%S} {endpoint} {params} -> {len(models)} rows"
    )

    df = _snake_columns(_models_to_frame(models))
    # Empty results are cached too: a season with no data should not be
    # re-requested on every run.
    df.to_parquet(path, index=False)
    return df


# --- season date helpers -------------------------------------------------
def season_month_windows(season: int) -> list[tuple[str, str]]:
    """Month-sized [start, end) windows covering a CBBD season.

    CBBD labels a season by the year it ENDS, so season 2026 spans
    Nov 2025 through Apr 2026. Chunking is required because /games caps at
    3000 rows and a full D-I regular season is ~5,800 games.
    """
    windows = [
        (f"{season - 1}-10-01", f"{season - 1}-12-01"),  # Nov (+ early Oct exhibitions)
        (f"{season - 1}-12-01", f"{season}-01-01"),      # Dec
        (f"{season}-01-01", f"{season}-02-01"),          # Jan
        (f"{season}-02-01", f"{season}-03-01"),          # Feb
        (f"{season}-03-01", f"{season}-04-01"),          # Mar
        (f"{season}-04-01", f"{season}-05-01"),          # Apr
    ]
    return windows


# --- endpoint wrappers ---------------------------------------------------
def get_games(
    season: int, season_type: str = "regular", force_refresh: bool = False
) -> pd.DataFrame:
    """All games for a season, month-chunked to defeat the 3000-row cap.

    Costs up to 6 live calls for `regular`, 1 for `postseason` (the postseason
    is small enough to fetch whole).
    """
    import cbbd

    with _client() as api_client:
        games_api = cbbd.GamesApi(api_client)

        if season_type == "postseason":
            df = cached_call(
                "games",
                games_api.get_games,
                {"season": season, "season_type": "postseason"},
                force_refresh,
            )
            return _tidy_games(df)

        frames = []
        for start, end in season_month_windows(season):
            chunk = cached_call(
                "games",
                games_api.get_games,
                {
                    "season": season,
                    "season_type": season_type,
                    "start_date_range": f"{start}T00:00:00.000Z",
                    "end_date_range": f"{end}T00:00:00.000Z",
                },
                force_refresh,
            )
            if not chunk.empty:
                frames.append(chunk)

    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    # Windows are half-open but the API's boundary handling is not guaranteed,
    # so dedupe on game id.
    if "id" in df.columns:
        df = df.drop_duplicates(subset="id", keep="first").reset_index(drop=True)
    return _tidy_games(df)


def _tidy_games(df: pd.DataFrame) -> pd.DataFrame:
    """Light typing on the games frame; leaves column names untouched."""
    if df.empty:
        return df
    if "start_date" in df.columns:
        df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce", utc=True)
    for col in ("home_points", "away_points", "home_seed", "away_seed"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def get_team_season_stats(
    season: int, season_type: str = "regular", force_refresh: bool = False
) -> pd.DataFrame:
    """Team season stats. Defaults to season_type='regular' so postseason
    results never leak into the features used to predict the postseason."""
    import cbbd

    with _client() as api_client:
        stats_api = cbbd.StatsApi(api_client)
        return cached_call(
            "stats_team_season",
            stats_api.get_team_season_stats,
            {"season": season, "season_type": season_type},
            force_refresh,
        )


def get_game_team_stats(
    season: int, season_type: str = "regular", force_refresh: bool = False
) -> pd.DataFrame:
    """Per-game team box scores, month-chunked to defeat the 3000-row cap.

    This is the leak-free alternative to /ratings/adjusted: unlike that
    endpoint, this one DOES take season_type, so ratings computed from it can be
    restricted to what was knowable before the NCAA tournament. Note that CBBD
    labels conference tournaments as `regular`, so season_type="regular" is
    exactly the Selection Sunday information set.

    One row per (game, team) -- so ~11,600 rows for a full regular season, which
    is why this chunks by month just like get_games. Costs up to 6 live calls
    for `regular`, 1 for `postseason`.

    Key columns (after snake-casing): game_id, team, opponent, is_home,
    neutral_site, season_type, tournament, pace, team_stats_points_total,
    team_stats_possessions, team_stats_rating (points per 100 possessions).
    """
    import cbbd

    with _client() as api_client:
        games_api = cbbd.GamesApi(api_client)

        if season_type == "postseason":
            df = cached_call(
                "games_teams",
                games_api.get_game_teams,
                {"season": season, "season_type": "postseason"},
                force_refresh,
            )
            _assert_not_truncated(df, "postseason")
            return _tidy_game_teams(df)

        frames = []
        for start, end in season_month_windows(season):
            frames.extend(
                _fetch_game_teams_window(
                    games_api, season, season_type, start, end, force_refresh
                )
            )

    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    # Same half-open-window caveat as get_games, but the natural key here is
    # (game, team) because each game contributes two rows.
    if {"game_id", "team"} <= set(df.columns):
        df = df.drop_duplicates(subset=["game_id", "team"], keep="first").reset_index(drop=True)
    return _tidy_game_teams(df)


ROW_CAP = 3000
_MAX_SPLIT_DEPTH = 5


def _assert_not_truncated(df: pd.DataFrame, window: str) -> None:
    if len(df) >= ROW_CAP:
        raise RuntimeError(
            f"/games/teams returned {len(df)} rows for {window}, at or above the "
            f"{ROW_CAP}-row cap -- the response is truncated and the missing games "
            "would silently corrupt any rating computed from it."
        )


def _fetch_game_teams_window(
    games_api,
    season: int,
    season_type: str,
    start: str,
    end: str,
    force_refresh: bool,
    depth: int = 0,
) -> list[pd.DataFrame]:
    """Fetch one date window, halving it if the response hits the row cap.

    /games/teams emits TWO rows per game, so windows sized for get_games (which
    emits one) truncate here: the Oct-Dec window of a real season comes back at
    exactly 3000. Rather than hand-tuning window sizes -- which would silently
    rot if CBBD's volume changed -- split adaptively and pay for extra calls
    only where they are actually needed.
    """
    df = cached_call(
        "games_teams",
        games_api.get_game_teams,
        {
            "season": season,
            "season_type": season_type,
            "start_date_range": f"{start}T00:00:00.000Z",
            "end_date_range": f"{end}T00:00:00.000Z",
        },
        force_refresh,
    )
    if len(df) < ROW_CAP:
        return [df]

    if depth >= _MAX_SPLIT_DEPTH:
        _assert_not_truncated(df, f"{start}..{end} (max split depth reached)")

    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    mid = lo + (hi - lo) / 2
    if (hi - lo) <= pd.Timedelta(days=1):
        _assert_not_truncated(df, f"{start}..{end} (cannot split below one day)")
    mid_s = mid.strftime("%Y-%m-%d")
    return _fetch_game_teams_window(
        games_api, season, season_type, start, mid_s, force_refresh, depth + 1
    ) + _fetch_game_teams_window(
        games_api, season, season_type, mid_s, end, force_refresh, depth + 1
    )


def _tidy_game_teams(df: pd.DataFrame) -> pd.DataFrame:
    """Light typing on the per-game box score frame."""
    if df.empty:
        return df
    if "start_date" in df.columns:
        df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce", utc=True)
    for col in (
        "team_stats_points_total",
        "team_stats_possessions",
        "team_stats_rating",
        "opponent_stats_points_total",
        "opponent_stats_possessions",
        "pace",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("is_home", "neutral_site"):
        if col in df.columns:
            df[col] = df[col].fillna(False).astype(bool)
    return df


def get_adjusted_efficiency(season: int, force_refresh: bool = False) -> pd.DataFrame:
    """Adjusted offensive/defensive/net efficiency.

    NOTE: this endpoint takes no season_type parameter, so these ratings are
    whole-season and DO include a team's own tournament games. See the README
    section "Leakage -- found, measured, fixed". get_game_team_stats() is the
    leak-free path.
    """
    import cbbd

    with _client() as api_client:
        ratings_api = cbbd.RatingsApi(api_client)
        return cached_call(
            "ratings_adjusted",
            ratings_api.get_adjusted_efficiency,
            {"season": season},
            force_refresh,
        )


def get_srs(season: int, force_refresh: bool = False) -> pd.DataFrame:
    """Simple Rating System ratings for a season."""
    import cbbd

    with _client() as api_client:
        ratings_api = cbbd.RatingsApi(api_client)
        return cached_call(
            "ratings_srs", ratings_api.get_srs, {"season": season}, force_refresh
        )


def get_rankings(season: int, force_refresh: bool = False) -> pd.DataFrame:
    """AP and Coaches poll results, one row per team per poll per week.

    Used only as a PUBLIC-ATTENTION signal for the ownership proxy, never as a
    model feature. Columns include season_type, week, poll_type, ranking,
    points, first_place_votes.

    Callers must filter to season_type == "regular" and take the last week.
    Postseason polls are published after tournament games have been played, so
    using them would reintroduce exactly the leak that src/ratings.py exists to
    remove -- and it would be a worse leak here, because a poll voted after the
    Final Four knows the answer outright.
    """
    import cbbd

    with _client() as api_client:
        rankings_api = cbbd.RankingsApi(api_client)
        return cached_call(
            "rankings", rankings_api.get_rankings, {"season": season}, force_refresh
        )


def get_teams(season: int, force_refresh: bool = False) -> pd.DataFrame:
    """Team directory for a season (names, conferences, ids)."""
    import cbbd

    with _client() as api_client:
        teams_api = cbbd.TeamsApi(api_client)
        return cached_call(
            "teams", teams_api.get_teams, {"season": season}, force_refresh
        )


def cache_status() -> pd.DataFrame:
    """What is already cached on disk, so you can see your budget position."""
    rows = []
    for p in sorted(RAW_DIR.glob("*.parquet")):
        endpoint = p.stem.split("__")[0]
        try:
            n = len(pd.read_parquet(p))
        except Exception:
            n = -1
        rows.append(
            {"file": p.name, "endpoint": endpoint, "rows": n, "kb": round(p.stat().st_size / 1024, 1)}
        )
    return pd.DataFrame(rows)
