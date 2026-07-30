"""Ownership: the marginal-vs-weight category error, and what fixes it.

`pick_pct` is a MARGINAL ("x% of entries have this team reaching the E8"), but
simulate_field consumes ownership as a per-matchup WEIGHT, p = w_i/(w_i+w_j).
Feeding the marginal straight in shipped for a while: the simulated field put
19.7% of entries on Duke to win the 2026 title against a stated 15.0%, 3-seeds
came out 3x off, and the error was large enough to reverse the leverage ranking.

The fix has two halves, and both are tested here: weights are conditional
survival ODDS, and anything shown to a user comes from implied_pick_pct() -- an
exact propagation of those same weights -- rather than from the stated input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import ownership as own_mod
from src import pool as PL
from src.bracket import REACH_LABELS
from src.ownership import TEAMS_REACHING, OwnershipError


# --- the contract -----------------------------------------------------------
def test_rounds_are_the_expected_labels(ownership):
    assert list(ownership.columns) == list(own_mod.OWNERSHIP_ROUNDS)


def test_per_round_totals_match_the_number_of_survivors(ownership):
    """32 teams reach the R32, so pick shares must total 3200%."""
    for rnd, n in TEAMS_REACHING.items():
        assert ownership[rnd].sum() == pytest.approx(n * 100.0, rel=1e-6), rnd


def test_ownership_is_monotone_across_rounds(ownership):
    """Nobody can be picked to reach the E8 more often than the S16."""
    arr = ownership[list(own_mod.OWNERSHIP_ROUNDS)].to_numpy(dtype=float)
    assert np.all(np.diff(arr, axis=1) <= 1e-9)


def test_no_team_exceeds_one_hundred_percent(ownership):
    assert ownership.to_numpy().max() <= 100.0


def test_unknown_round_label_is_rejected(field):
    raw = pd.DataFrame({"team": [field["team"].iloc[0]], "round": ["QUARTERS"],
                        "pick_pct": [50.0]})
    with pytest.raises(OwnershipError, match="round"):
        own_mod.normalize_ownership(raw, field, warn_unmatched=False)


def test_missing_teams_become_zero_not_nan(field):
    """A team nobody picked is 0%, which is meaningful; NaN is not."""
    one = field["team"].iloc[0]
    raw = pd.DataFrame({
        "team": [one] * 5,
        "round": ["R32", "S16", "E8", "F4", "CHAMP"],
        "pick_pct": [90.0, 70.0, 50.0, 30.0, 15.0],
    })
    with pytest.warns(UserWarning):
        wide = own_mod.normalize_ownership(raw, field)
    assert not wide.isna().to_numpy().any()
    assert (wide["R32"] == 0.0).sum() == len(field) - 1


def test_proxy_differentiates_within_a_seed_line(field, cfg):
    """Seed alone made all four 1-seeds identical, which meant leverage was
    largely measuring the proxy's own flatness."""
    if not cfg.ownership_tilt:
        pytest.skip("ownership_tilt is 0, so the proxy is seed-only by design")
    att = own_mod.public_attention(cfg.season_predict, field)
    if att is None:
        pytest.skip("no poll data cached for this season")
    wide = own_mod.normalize_ownership(
        own_mod.proxy_ownership(field, attention=att, tilt=cfg.ownership_tilt), field,
        warn_unmatched=False,
    )
    ones = field.loc[field["seed"] == 1, "team_key"]
    champ = wide.loc[ones, "CHAMP"]
    assert champ.nunique() > 1, "the four 1-seeds must not share one title share"
    assert champ.max() / max(champ.min(), 1e-9) > 1.5, \
        "the spread inside the 1-line should be substantial, not cosmetic"


def test_tilt_zero_restores_seed_only_behaviour(field):
    wide = own_mod.normalize_ownership(
        own_mod.proxy_ownership(field, attention=None, tilt=0.0), field,
        warn_unmatched=False,
    )
    ones = field.loc[field["seed"] == 1, "team_key"]
    assert wide.loc[ones, "CHAMP"].nunique() == 1


# --- marginals -> weights ---------------------------------------------------
def test_weights_are_odds_not_marginals(bracket, ownership):
    """The bug itself. If weights were the marginals, w would be bounded by 1;
    conditional-survival odds are not."""
    w = PL._ownership_weights(bracket, ownership)
    m = PL._ownership_marginals(bracket, ownership)
    assert w.shape == m.shape
    assert w.max() > 1.0, "odds for a near-certain R32 advance must exceed 1"
    assert (w > 0).all(), "a zero weight would make a team impossible to pick"


def test_implied_pick_pct_is_a_valid_distribution(bracket, ownership):
    implied = PL.implied_pick_pct(bracket, ownership)
    assert implied.to_numpy().min() >= 0.0
    assert implied.to_numpy().max() <= 100.0 + 1e-9
    for lab, n in zip(REACH_LABELS, [32, 16, 8, 4, 2, 1]):
        assert implied[lab].sum() == pytest.approx(n * 100.0, abs=1e-6), lab


def test_implied_matches_the_simulated_field(bracket, ownership):
    """THE regression test. implied_pick_pct must describe the field that
    simulate_field actually produces -- these were ~5 percentage points apart
    before the fix, which reversed the leverage ranking."""
    n_brackets = 20000
    rng = np.random.default_rng(12345)
    sims = PL.simulate_field(bracket, ownership, n_brackets, rng)
    implied = PL.implied_pick_pct(bracket, ownership)

    worst = 0.0
    for r, lab in enumerate(REACH_LABELS):
        w = sims[r]
        for i, key in enumerate(bracket.teams):
            realized = float((w == i).any(axis=1).mean()) * 100.0
            worst = max(worst, abs(realized - float(implied.loc[key, lab])))
    # Monte Carlo error at 20k brackets is a few tenths of a point; a systematic
    # mismatch of the kind this test exists to catch was several points.
    assert worst < 1.0, f"implied vs simulated differ by up to {worst:.2f}pp"


def test_deep_round_shares_of_mid_seeds_are_not_crushed(bracket, ownership, field):
    """The shape of the original bug, pinned.

    Do NOT test "implied is close to stated" -- measured, the buggy
    marginals-as-weights version is CLOSER on mean absolute error (1.45pp vs
    3.26pp), because that average is dominated by the R32 round where 1-seeds
    sit near 99%. Such a test would reward the bug.

    What actually broke was the deep-round representation of mid seeds, and it
    broke badly: as a fraction of the stated CHAMP share, 3-seeds came out at
    0.36x, 4-seeds 0.11x and 5-seeds 0.03x. With conditional-survival odds those
    are 0.66x, 0.53x and 0.42x. The threshold below separates them cleanly.
    """
    implied = PL.implied_pick_pct(bracket, ownership)
    seed_of = dict(zip(field["team_key"], field["seed"]))
    for seed in (3, 4, 5):
        keys = [k for k in implied.index if seed_of.get(k) == seed]
        if not keys:
            continue
        stated = float(ownership.loc[keys, "CHAMP"].mean())
        got = float(implied.loc[keys, "CHAMP"].mean())
        if stated < 1e-6:
            continue
        assert got / stated > 0.25, (
            f"{seed}-seeds hold {got / stated:.2f}x their stated title share in "
            "the simulated field. Weights are probably marginals rather than "
            "conditional-survival odds."
        )


def test_leverage_table_requires_a_bracket(ownership, field):
    """Made required on purpose: an optional argument let two call sites in one
    notebook print different numbers for the same quantity."""
    with pytest.raises(TypeError):
        PL.leverage_table(pd.DataFrame(), ownership, field)


def test_leverage_uses_implied_not_stated(bracket, ownership, field, cfg):
    """The reported pick share must be what the field does, not the target."""
    from src import bracket as B

    summary = B.simulate(bracket, n_sims=2000, random_seed=cfg.random_seed).summary()
    lev = PL.leverage_table(summary, ownership, field, bracket=bracket)
    implied = PL.implied_pick_pct(bracket, ownership)
    key_of = dict(zip(field["team"], field["team_key"]))

    champ = lev[lev["round"] == "CHAMP"]
    for _, row in champ.head(10).iterrows():
        k = key_of[row["team"]]
        assert row["pick_pct"] == pytest.approx(
            round(float(implied.loc[k, "CHAMP"]), 2), abs=0.01
        )


def test_leverage_is_true_minus_picked(bracket, ownership, field, cfg):
    from src import bracket as B

    summary = B.simulate(bracket, n_sims=2000, random_seed=cfg.random_seed).summary()
    lev = PL.leverage_table(summary, ownership, field, bracket=bracket)
    assert np.allclose(lev["leverage"], lev["true_pct"] - lev["pick_pct"], atol=0.02)
