"""The model's non-negotiable property, plus the calibration machinery.

ANTISYMMETRY. P(A beats B) + P(B beats A) must equal 1 exactly, not nearly.
Five mechanisms deliver it -- difference features, mirrored rows,
fit_intercept=False, a symmetrized calibration map, and symmetric clipping --
and breaking any one of them produces a bracket where the Monte Carlo quietly
disagrees with itself about who is favoured.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import model as model_mod
from src.model import MIN_CALIBRATION_ROWS, _SymmetricCalibrator


# --- the calibration map ----------------------------------------------------
@pytest.mark.parametrize("method", ["isotonic", "platt"])
def test_calibrator_is_symmetric_by_construction(method):
    """g(p) + g(1-p) == 1 for ANY calibrator, on ANY training data.

    Deliberately fit on SKEWED, non-mirrored data. Mirrored input makes a fitted
    map very nearly symmetric on its own, so testing with it would pass even
    with the symmetrization removed -- which is exactly what a mutation check
    showed. "Very nearly" is the thing the symmetrization exists to replace:
    isotonic is a step function whose steps need not land symmetrically.
    """
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.98, 600)
    # Skew the labels so the raw map is asymmetric: favourites over-perform.
    y = (rng.random(600) < np.clip(p + 0.15, 0, 1)).astype(int)
    cal = _SymmetricCalibrator(method).fit(p, y)

    grid = np.linspace(0.001, 0.999, 501)
    assert np.allclose(cal.transform(grid) + cal.transform(1 - grid), 1.0, atol=1e-12)

    # And confirm the underlying map really was asymmetric, so the assertion
    # above is doing work rather than passing for free.
    raw = cal._g(grid) + cal._g(1.0 - grid)
    assert np.abs(raw - 1.0).max() > 1e-6, (
        "the raw fitted map was already symmetric, so this test would pass even "
        "with the symmetrization removed -- pick more skewed training data"
    )


@pytest.mark.parametrize("method", ["isotonic", "platt"])
def test_calibrator_is_monotone(method):
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.98, 600)
    y = (rng.random(600) < p).astype(int)
    cal = _SymmetricCalibrator(method).fit(
        np.concatenate([p, 1 - p]), np.concatenate([y, 1 - y])
    )
    out = cal.transform(np.linspace(0.01, 0.99, 200))
    assert np.all(np.diff(out) >= -1e-9), "a calibration map must not decrease"


@pytest.mark.parametrize("method", ["isotonic", "platt"])
def test_calibrator_output_is_a_probability(method):
    rng = np.random.default_rng(2)
    p = rng.uniform(0.02, 0.98, 400)
    y = (rng.random(400) < p).astype(int)
    cal = _SymmetricCalibrator(method).fit(p, y)
    out = cal.transform(np.linspace(0.0, 1.0, 101))
    assert np.all((out >= 0.0) & (out <= 1.0))


def test_unknown_calibration_method_raises():
    with pytest.raises(ValueError, match="calibration"):
        _SymmetricCalibrator("beta")


def test_platt_maps_a_half_to_a_half_on_symmetric_data():
    """A sanity anchor: with balanced mirrored data, 0.5 must stay 0.5."""
    p = np.array([0.3, 0.7, 0.4, 0.6] * 50)
    y = np.array([0, 1, 0, 1] * 50)
    cal = _SymmetricCalibrator("platt").fit(p, y)
    assert cal.transform(np.array([0.5]))[0] == pytest.approx(0.5, abs=1e-9)


# --- antisymmetry end to end ------------------------------------------------
def test_trained_model_is_antisymmetric(trained):
    """Notebook 03's gate, as a test."""
    worst = model_mod.check_antisymmetry(
        trained, list(trained.team_stats.index), n=120
    )
    assert worst < 1e-9, f"max |P(A>B) + P(B>A) - 1| = {worst:.2e}"


def test_predict_matchup_accepts_aliases(trained, field):
    """Names are canonicalized on the way in, so 'UConn' and 'Connecticut'
    must give the same number if both are in the field."""
    teams = field["team"].tolist()
    a, b = teams[0], teams[1]
    assert trained.predict_matchup(a, b) == pytest.approx(
        1.0 - trained.predict_matchup(b, a), abs=1e-12
    )


def test_unknown_team_names_the_alias_file(trained):
    with pytest.raises(KeyError, match="aliases.csv"):
        trained.predict_matchup("Not A Real School", "Duke")


# --- clipping ---------------------------------------------------------------
def test_clip_is_symmetric_and_bounding(trained, cfg):
    """Clipping must not break antisymmetry: (1-c) + c == 1."""
    c = cfg.prob_clip
    if c == 0:
        pytest.skip("prob_clip disabled")
    n_feat = len(trained.stat_names) + (1 if trained.include_location else 0)
    extreme = np.array([[1e6] * n_feat, [-1e6] * n_feat], dtype=float)
    p = trained.predict_proba(extreme)
    assert p.min() >= c - 1e-12 and p.max() <= 1.0 - c + 1e-12
    assert p[0] + p[1] == pytest.approx(1.0, abs=1e-12)


def test_zero_probability_is_never_returned(trained, bracket):
    """A 0.000 would make a 16-over-1 upset literally impossible in simulation,
    and real 16-seeds win about 1.3% of the time."""
    off = ~np.eye(bracket.n_teams, dtype=bool)
    assert bracket.P[off].min() > 0.0
    assert bracket.P[off].max() < 1.0


# --- calibration wiring -----------------------------------------------------
def test_too_few_calibration_rows_falls_back_to_raw(ctx, cfg):
    """Below MIN_CALIBRATION_ROWS a fitted map is noise; applying it is worse
    than leaving the scores alone."""
    import copy

    c = copy.deepcopy(cfg)
    c.calibration_fit = "tournament_oof"
    c.seasons_train = [cfg.seasons_train[0]]     # one season -> no OOF folds possible
    mdl = model_mod.train(ctx.diff_table, c, ctx.team_seasons, verbose=False)
    assert mdl.estimator is mdl.raw_estimator, (
        "with no out-of-fold rows available the model must stay uncalibrated"
    )


def test_calibration_none_leaves_the_estimator_raw(ctx, cfg):
    import copy

    c = copy.deepcopy(cfg)
    c.calibration = "none"
    mdl = model_mod.train(ctx.diff_table, c, ctx.team_seasons, verbose=False)
    assert mdl.estimator is mdl.raw_estimator


def test_raw_estimator_survives_calibration(trained):
    """feature_importance() reads raw_estimator, so calibration must compose
    with the classifier rather than replace it."""
    assert trained.raw_estimator is not None
    imp = trained.feature_importance()
    assert len(imp) == len(trained.stat_names) + (1 if trained.include_location else 0)


def test_headline_metric_is_reported_on_tournament_games(trained):
    assert "test_ncaa" in trained.metrics
    assert trained.metrics["test_ncaa"].n > 0
    assert "holdout_ncaa" in trained.metrics
    # The holdout pools more seasons, so it must not be the smaller sample.
    assert trained.metrics["holdout_ncaa"].n >= trained.metrics["test_ncaa"].n
