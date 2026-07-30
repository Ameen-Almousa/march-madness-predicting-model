"""Leakage guards.

The project's worst bug was a leak: CBBD's /ratings/adjusted has no season_type
parameter, so its ratings include the tournament being predicted, and every
backtest was inflated. These tests pin the two things that keep it fixed --
which endpoints are fetched regular-season-only, and which stats the config is
allowed to use.

They are cheap and they guard the most expensive class of mistake in the repo:
one that makes the numbers look BETTER.
"""

from __future__ import annotations

import inspect

import pytest

from src import cbbd_client as api
from src import data

# Stats sourced from an endpoint with no season_type parameter. Every one of
# these is whole-season and therefore encodes the tournament for a completed
# season. If you add a new "ratings" stat, it belongs here, and the config must
# not use it.
WHOLE_SEASON_SOURCES = {"adj", "srs"}


def test_team_season_stats_defaults_to_regular():
    """The box-score features come from here. If this default ever flips to
    whole-season, every box-score stat silently starts leaking."""
    default = inspect.signature(api.get_team_season_stats).parameters["season_type"].default
    assert default == "regular"


def test_game_team_stats_defaults_to_regular():
    """src/ratings.py builds rs_adj_* from these box scores."""
    default = inspect.signature(api.get_game_team_stats).parameters["season_type"].default
    assert default == "regular"


def test_regular_season_ratings_requests_regular_only(monkeypatch):
    """rs_adj_* is only leak-free if the box scores it is fit on are."""
    seen = {}

    def fake_get_game_team_stats(season, season_type="regular", force_refresh=False):
        seen["season_type"] = season_type
        import pandas as pd

        return pd.DataFrame()          # empty -> _regular_season_ratings returns early

    monkeypatch.setattr(data.api, "get_game_team_stats", fake_get_game_team_stats)
    data._regular_season_ratings(2019)
    assert seen["season_type"] == "regular"


def test_registry_marks_the_leaky_sources_exactly():
    """A tripwire. If someone adds a stat from a whole-season endpoint, this
    fails and forces a decision instead of a silent leak."""
    leaky = {name for name, (source, _) in data.STAT_REGISTRY.items()
             if source in WHOLE_SEASON_SOURCES}
    assert leaky == {"adj_off_rating", "adj_def_rating", "adj_net_rating", "srs_rating"}


def test_configured_features_are_leak_free(cfg):
    """The guard that matters in practice: whatever config.yaml currently says,
    it must not be using a whole-season rating."""
    offenders = [
        s for s in cfg.features.active_stats()
        if data.STAT_REGISTRY[s][0] in WHOLE_SEASON_SOURCES
    ]
    assert not offenders, (
        f"config.features.stats uses whole-season rating(s) {offenders}, which "
        "include the tournament being predicted. Use the rs_adj_* equivalents."
    )


def test_rs_adj_stats_come_from_the_recomputed_source(cfg):
    """rs_adj_* must be OUR ratings, not a relabelling of CBBD's."""
    for name in ("rs_adj_off_rating", "rs_adj_def_rating", "rs_adj_net_rating"):
        source, _ = data.STAT_REGISTRY[name]
        assert source == "rs", f"{name} should come from src/ratings.py, got {source!r}"


def test_no_elo_stat_in_the_registry():
    """CBBD's Elo leaks harder than adj_* -- its residual against rs_adj_net
    tracks tournament wins from -12 Elo at 0 wins to +155 at 6 -- and a
    regular-season-only rebuild scores significantly WORSE than the default.
    It is excluded on purpose; see README "The feature set is not a lever"."""
    assert not [s for s in data.STAT_REGISTRY if "elo" in s.lower()]


def test_postseason_polls_are_never_a_feature():
    """get_rankings exists only as an ownership attention signal. A poll voted
    after the Final Four knows the answer outright."""
    assert not [s for s in data.STAT_REGISTRY if "rank" in s.lower()
                or "poll" in s.lower()]


def test_tournament_rows_are_a_minority_of_training(ctx, cfg):
    """Sanity anchor for the headline metric's premise: the honest number is
    computed on tournament games, which are rare, so a metric dominated by
    regular-season rows is the optimistic one."""
    ncaa = ctx.diff_table["is_ncaa"].mean()
    assert 0.0 < ncaa < 0.05, f"tournament share is {ncaa:.3f}, expected a few percent"
