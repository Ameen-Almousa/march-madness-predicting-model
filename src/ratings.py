"""Opponent-adjusted efficiency computed from per-game box scores.

WHY THIS EXISTS. CBBD's /ratings/adjusted takes no season_type parameter, so
its ratings are whole-season: for a season whose tournament has already been
played, they already encode who went deep. Since adj_off_rating and
adj_def_rating carry most of the model's weight, every backtest number was
inflated by an unmeasurable amount. This module recomputes the same quantity
from game-level data, which CAN be restricted by season type.

CBBD labels conference tournaments as `regular`, so fitting on regular-season
games reproduces exactly the information available on Selection Sunday -- not
an approximation of it.

THE MODEL. One row per (game, team). For team i playing opponent j:

    points_per_100_ig  ~  mu + off_i - def_j + hca * location_ig

fit by ridge regression. `off` and `def` are identified only up to a common
additive shift (adding c to every off_i and every def_j leaves the fit
unchanged), which the ridge penalty resolves by centring them.

Rows are weighted by possessions: a 90-possession game carries more evidence
about a team than a 60-possession one.

Non-D-I opponents are pooled into ONE synthetic replacement-level team. Giving
each its own coefficient would be worse than useless -- a team with a single
game gets a heavily shrunk coefficient near the league mean, so a 40-point
blowout of it reads as "beat an average team by 40" and inflates the winner.

Output uses CBBD's sign convention so the two are directly comparable:
    adj_off  points scored per 100 vs an average opponent (higher = better)
    adj_def  points allowed per 100 vs an average opponent (LOWER = better)
    adj_net  adj_off - adj_def
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import Ridge

from . import names

NON_D1_KEY = "__non_d1__"

# Columns the box-score frame must supply.
_REQUIRED = [
    "team",
    "opponent",
    "is_home",
    "neutral_site",
    "team_stats_possessions",
    "team_stats_rating",
]


class RatingsError(ValueError):
    pass


def _prepare(box: pd.DataFrame, d1_teams: set[str] | None) -> pd.DataFrame:
    """Canonicalize names, pool non-D-I, drop unusable rows."""
    missing = [c for c in _REQUIRED if c not in box.columns]
    if missing:
        raise RatingsError(f"box score frame is missing columns: {missing}")

    df = pd.DataFrame(
        {
            "team_key": names.canonical_series(box["team"]).to_numpy(),
            "opp_key": names.canonical_series(box["opponent"]).to_numpy(),
            "poss": pd.to_numeric(box["team_stats_possessions"], errors="coerce").to_numpy(),
            "rating": pd.to_numeric(box["team_stats_rating"], errors="coerce").to_numpy(),
            "is_home": box["is_home"].fillna(False).astype(bool).to_numpy(),
            "neutral": box["neutral_site"].fillna(False).astype(bool).to_numpy(),
        }
    )

    # A game with no possessions or no efficiency figure teaches nothing, and a
    # zero-possession row would make the weight meaningless.
    df = df[df["poss"].notna() & (df["poss"] > 0) & df["rating"].notna()]
    if df.empty:
        raise RatingsError("no usable rows after dropping missing possessions/ratings")

    if d1_teams is not None:
        df["team_key"] = np.where(df["team_key"].isin(d1_teams), df["team_key"], NON_D1_KEY)
        df["opp_key"] = np.where(df["opp_key"].isin(d1_teams), df["opp_key"], NON_D1_KEY)
        # A game between two non-D-I teams says nothing about the D-I universe
        # and would only pull the replacement-level coefficient around.
        df = df[(df["team_key"] != NON_D1_KEY) | (df["opp_key"] != NON_D1_KEY)]

    df["location"] = np.where(df["neutral"], 0.0, np.where(df["is_home"], 1.0, -1.0))
    return df.reset_index(drop=True)


def adjusted_efficiency(
    box: pd.DataFrame,
    d1_teams: set[str] | None = None,
    alpha: float = 50.0,
    min_games: int = 1,
) -> pd.DataFrame:
    """Fit opponent-adjusted efficiency for ONE season's box scores.

    Args:
        box: per-(game, team) rows from cbbd_client.get_game_team_stats.
            Filter it to the season types you want BEFORE calling -- that
            filtering is the entire point of this module.
        d1_teams: canonical keys of the D-I universe. Everything outside it is
            pooled into a single replacement-level opponent. None disables
            pooling (every team gets its own coefficient).
        alpha: ridge penalty. Higher shrinks thin-sample teams harder toward
            average. Tune against CBBD's published ratings, don't guess.
        min_games: teams with fewer games than this are omitted from the
            output (their coefficients are mostly prior, not signal).

    Returns:
        DataFrame[team_key, adj_off, adj_def, adj_net, games] for D-I teams,
        sorted by adj_net descending. The replacement-level pseudo-team is
        never returned.
    """
    df = _prepare(box, d1_teams)

    teams = pd.Index(sorted(set(df["team_key"]) | set(df["opp_key"])), name="team_key")
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    m = len(df)

    off_i = df["team_key"].map(idx).to_numpy()
    def_j = df["opp_key"].map(idx).to_numpy()

    # Sparse design: [off_0..off_{n-1} | def_0..def_{n-1} | hca]
    rows = np.concatenate([np.arange(m), np.arange(m), np.arange(m)])
    cols = np.concatenate([off_i, n + def_j, np.full(m, 2 * n)])
    vals = np.concatenate([np.ones(m), -np.ones(m), df["location"].to_numpy()])
    X = sp.csr_matrix((vals, (rows, cols)), shape=(m, 2 * n + 1))

    y = df["rating"].to_numpy(dtype=float)
    w = df["poss"].to_numpy(dtype=float)

    fit = Ridge(alpha=alpha, fit_intercept=True, solver="sparse_cg", max_iter=5000)
    fit.fit(X, y, sample_weight=w)

    mu = float(fit.intercept_)
    off = fit.coef_[:n]
    dfn = fit.coef_[n : 2 * n]

    out = pd.DataFrame(
        {
            "team_key": teams,
            # mu + off_i: points this team scores per 100 against an average
            # opponent on a neutral floor.
            "adj_off": mu + off,
            # mu - def_i: points it ALLOWS. Lower is better, matching CBBD.
            "adj_def": mu - dfn,
        }
    )
    out["adj_net"] = out["adj_off"] - out["adj_def"]
    out["games"] = out["team_key"].map(df["team_key"].value_counts()).fillna(0).astype(int)
    out.attrs["home_court_advantage"] = float(fit.coef_[2 * n])
    out.attrs["intercept"] = mu
    out.attrs["alpha"] = alpha
    out.attrs["n_rows"] = m

    out = out[out["team_key"] != NON_D1_KEY]
    out = out[out["games"] >= min_games]
    return out.sort_values("adj_net", ascending=False).reset_index(drop=True)
