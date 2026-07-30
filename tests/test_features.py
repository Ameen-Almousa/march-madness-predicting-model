"""Feature construction: mirroring, the NaN policy, and imputation hygiene.

Mirroring is what makes antisymmetry structural rather than approximate, so it
is tested at the table level here and again at the model level in test_model.py.
The NaN rules exist because a silently zero-filled feature is indistinguishable
from a real measurement of zero.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import data as data_mod
from src import features as feat_mod
from src.features import NaNPolicyError


# --- mirroring --------------------------------------------------------------
def test_every_game_appears_in_both_orientations(ctx):
    counts = ctx.diff_table.groupby("game_id").size()
    assert set(counts.unique()) == {2}, "mirrored table must hold each game twice"


def test_mirrored_pair_negates_diffs_and_flips_the_target(ctx):
    """The core identity the whole antisymmetry argument rests on."""
    dt = ctx.diff_table
    two = dt[dt["game_id"] == dt["game_id"].iloc[0]]
    assert len(two) == 2
    a, b = two.iloc[0], two.iloc[1]

    assert a["y"] + b["y"] == 1, "the target must flip between orientations"
    assert a["location"] == -b["location"], "location must negate"
    assert a["team_a"] == b["team_b"] and a["team_b"] == b["team_a"]

    diff_cols = [c for c in dt.columns if c.startswith("diff_")]
    va = a[diff_cols].to_numpy(dtype=float)
    vb = b[diff_cols].to_numpy(dtype=float)
    both = ~(np.isnan(va) | np.isnan(vb))
    assert np.allclose(va[both], -vb[both]), "stat differentials must negate"


def test_target_is_exactly_balanced(ctx):
    """Mirroring is what buys this, and a fit_intercept=False model needs it."""
    assert ctx.diff_table["y"].mean() == pytest.approx(0.5, abs=1e-12)


def test_diff_table_has_a_column_per_registry_stat(ctx):
    """The mix-and-match workflow depends on the table being wide: selecting a
    feature set must be a column selection, never a re-assembly."""
    have = {c[len("diff_"):] for c in ctx.diff_table.columns if c.startswith("diff_")}
    assert have == set(data_mod.available_stats())


def test_schema_version_is_in_the_cache_filename():
    """Adding a stat to the registry must yield a NEW cache file. Without this,
    a stale parquet missing the new diff_ column is served silently."""
    src = (feat_mod.PROCESSED_DIR / "x").parent  # touch the constant
    assert src is not None
    import inspect

    body = inspect.getsource(feat_mod.build_diff_table)
    assert "SCHEMA_VERSION" in body, (
        "the diff-table cache path must include data.SCHEMA_VERSION so that "
        "registry changes invalidate it"
    )


# --- NaN policy -------------------------------------------------------------
def test_all_nan_column_raises_instead_of_filling_zero():
    """The failure this project explicitly refuses: a dead stat becoming a
    constant 0 that looks like a measurement."""
    X = pd.DataFrame({"diff_a": [1.0, 2.0, 3.0], "diff_dead": [np.nan] * 3})
    with pytest.raises(NaNPolicyError, match="entirely NaN"):
        feat_mod._apply_na_policy(X, "impute", np.ones(3, dtype=bool))


def test_impute_uses_fit_rows_only():
    """Imputing from all rows would leak test-set information into training."""
    X = pd.DataFrame({"diff_a": [0.0, 0.0, 0.0, 100.0, np.nan]})
    fit = np.array([True, True, True, False, False])
    out, keep, fills = feat_mod._apply_na_policy(X, "impute", fit)
    assert fills["diff_a"] == 0.0, "median must come from the fit rows (0,0,0)"
    assert out["diff_a"].iloc[-1] == 0.0


def test_provided_fill_values_are_reused():
    """Prediction must impute with the values fitted at training time, not with
    values recomputed from the rows being predicted."""
    X = pd.DataFrame({"diff_a": [1.0, np.nan]})
    fills = pd.Series({"diff_a": 7.0})
    out, _, used = feat_mod._apply_na_policy(
        X, "impute", np.zeros(2, dtype=bool), fill_values=fills
    )
    assert out["diff_a"].iloc[1] == 7.0, "must use the supplied fill, not the local median"
    assert used["diff_a"] == 7.0


def test_unknown_na_strategy_raises():
    X = pd.DataFrame({"diff_a": [1.0]})
    with pytest.raises(NaNPolicyError, match="na_strategy"):
        feat_mod._apply_na_policy(X, "zero_fill", np.ones(1, dtype=bool))


def test_drop_strategy_reports_a_keep_mask():
    X = pd.DataFrame({"diff_a": [1.0, np.nan, 3.0]})
    _, keep, _ = feat_mod._apply_na_policy(X, "drop", np.ones(3, dtype=bool))
    assert keep.tolist() == [True, False, True]


def test_no_nans_survive_the_real_matrix(ctx, cfg):
    fm, _ = feat_mod.build_matrix(ctx.diff_table, cfg, fit_seasons=cfg.seasons_train)
    assert not fm.X.isna().to_numpy().any()


# --- shape ------------------------------------------------------------------
def test_matrix_columns_are_the_configured_stats_plus_location(ctx, cfg):
    fm, _ = feat_mod.build_matrix(ctx.diff_table, cfg, fit_seasons=cfg.seasons_train)
    expected = [f"diff_{s}" for s in cfg.features.active_stats()]
    if cfg.features.include_location:
        expected.append("location")
    assert list(fm.X.columns) == expected


def test_missing_diff_column_is_named(ctx, cfg):
    with pytest.raises(ValueError, match="missing columns"):
        feat_mod.build_matrix(
            ctx.diff_table.drop(columns=["diff_rs_adj_off_rating"]), cfg,
            stats=["rs_adj_off_rating"],
        )


def test_season_mask_and_subset_agree(ctx, cfg):
    fm, _ = feat_mod.build_matrix(ctx.diff_table, cfg, fit_seasons=cfg.seasons_train)
    mask = fm.season_mask(cfg.test_season)
    sub = fm.subset(mask)
    assert len(sub) == int(mask.sum())
    assert set(sub.meta["season"].unique()) == {cfg.test_season}
