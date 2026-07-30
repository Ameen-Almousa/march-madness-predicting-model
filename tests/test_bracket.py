"""Bracket structure and the Monte Carlo.

The tree is reconstructed from seeds and regions with nothing hardcoded, so the
structural invariants (64 slots, four regions of 16, Final Four pairing honoured)
are what make a future season work without edits.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import bracket as B
from src.bracket import REACH_LABELS, BracketError


def test_sixty_four_slots(bracket):
    assert len(bracket.slots) == 64


def test_four_regions_of_sixteen(bracket):
    assert len(bracket.regions) == 4
    for k in range(4):
        block = bracket.slots[16 * k: 16 * (k + 1)]
        assert len(block) == 16


def test_region_blocks_are_contiguous_and_ordered(bracket):
    """render.plot_bracket's quadrant mapping depends on this: slots[16k:16k+16]
    must be region k, in bracket.regions order."""
    for k, region in enumerate(bracket.regions):
        for entry in bracket.slots[16 * k: 16 * (k + 1)]:
            if isinstance(entry, tuple):     # a play-in slot
                team_id = bracket.play_in[entry[1]][0]
            else:
                team_id = entry
            assert bracket.region_of(int(team_id)) == region


def test_probability_matrix_is_exactly_antisymmetric(bracket):
    """Notebook 04's gate. attach_probabilities enforces it against drift."""
    err = float(np.abs(bracket.P + bracket.P.T - 1.0).max())
    assert err < 1e-12, f"max |P + P.T - 1| = {err:.2e}"


def test_diagonal_is_one_half(bracket):
    assert np.allclose(np.diag(bracket.P), 0.5)


def test_build_bracket_rejects_a_malformed_field(field):
    """A seed line with three teams is a data error, not something to average.

    Two is legal -- that is a First Four slot -- so the test has to push a line
    to three.
    """
    import pandas as pd

    template = field.iloc[0]
    extras = []
    for i in range(2):
        row = template.to_dict()
        row["team_key"] = f"impossible school {i}"
        row["team"] = f"Impossible School {i}"
        extras.append(row)
    bad = pd.concat([field, pd.DataFrame(extras)], ignore_index=True)
    with pytest.raises(BracketError, match="expected 1"):
        B.build_bracket(bad)


def test_build_bracket_rejects_a_short_field(field):
    with pytest.raises(BracketError):
        B.build_bracket(field.iloc[:40].copy())


def test_final_four_pairing_is_respected(bracket, cfg):
    """Round 4 pairs regions 0-1 and 2-3, so the pairing has to be encoded in
    the region ORDER, not applied afterwards."""
    ffp = B.final_four_pairing_from_api(cfg.season_predict)
    if not ffp:
        pytest.skip("no Final Four pairing available for this season")
    flat = [r for pair in ffp for r in pair]
    if sorted(flat) != sorted(bracket.regions):
        pytest.skip("pairing does not cover the field's regions")
    assert bracket.regions[:2] == list(ffp[0])
    assert bracket.regions[2:] == list(ffp[1])


# --- simulation -------------------------------------------------------------
@pytest.fixture(scope="module")
def sim(bracket, cfg):
    return B.simulate(bracket, n_sims=2000, random_seed=cfg.random_seed)


def test_round_shapes(sim):
    assert [w.shape[1] for w in sim.winners] == [32, 16, 8, 4, 2, 1]


def test_champ_column_sums_to_one(sim):
    """Somebody wins every tournament."""
    total = sim.summary()["CHAMP"].sum()
    assert total == pytest.approx(1.0, abs=1e-9)


def test_every_round_column_sums_to_the_number_of_survivors(sim):
    summary = sim.summary()
    expected = {"R32": 32, "S16": 16, "E8": 8, "F4": 4, "NCG": 2, "CHAMP": 1}
    for lab, n in expected.items():
        assert summary[lab].sum() == pytest.approx(n, abs=1e-6), lab


def test_advancement_is_monotone_per_team(sim):
    """A team cannot reach the Elite 8 more often than the Sweet 16."""
    summary = sim.summary()
    arr = summary[list(REACH_LABELS)].to_numpy()
    assert np.all(np.diff(arr, axis=1) <= 1e-9)


def test_winners_are_drawn_from_the_previous_round(sim):
    """Structural consistency: you cannot win round r+1 without winning round r."""
    for r in range(5):
        prev = sim.winners[r]
        nxt = sim.winners[r + 1]
        for s in range(0, min(50, prev.shape[0])):
            assert set(nxt[s]).issubset(set(prev[s]))


def test_simulate_requires_probabilities(field, cfg):
    br = B.build_bracket(field)
    with pytest.raises(BracketError, match="attach_probabilities"):
        B.simulate(br, n_sims=10)


# --- chalk ------------------------------------------------------------------
def test_chalk_shapes_match_a_simulation(chalk):
    assert [w.shape for w in chalk] == [(1, 32), (1, 16), (1, 8), (1, 4), (1, 2), (1, 1)]


def test_chalk_picks_the_favourite_in_every_game(bracket, chalk):
    """By definition -- and it is the baseline the pool optimizer is measured
    against, so a bug here would move every Phase 2 number."""
    cur = np.array(
        [bracket.play_in[e[1]][0] if isinstance(e, tuple) else e
         for e in bracket.slots]
    )
    # Resolve play-ins the same way chalk_bracket does.
    pi = [a if bracket.P[a, b] >= 0.5 else b for a, b in bracket.play_in]
    cur = np.array([pi[e[1]] if isinstance(e, tuple) else e for e in bracket.slots])
    for r in range(6):
        a, b = cur[0::2], cur[1::2]
        expected = np.where(bracket.P[a, b] >= 0.5, a, b)
        assert np.array_equal(chalk[r][0], expected), f"round {r}"
        cur = expected


def test_actual_results_is_none_when_results_are_incomplete(bracket, monkeypatch):
    """The live-March path: a partially played tournament must return None so
    callers can skip the backtest, rather than scoring against half a bracket.

    _ncaa_games is monkeypatched rather than asking for a real uncached season,
    which would reach for the network and spend budget.
    """
    real = B._ncaa_games(bracket.field["season"].iloc[0]
                         if "season" in bracket.field else 2026)
    partial = real.iloc[: len(real) // 3]
    monkeypatch.setattr(B, "_ncaa_games", lambda season: partial)
    assert B.actual_results(2026, bracket) is None
