"""Bracket rendering: the game-level table and the figure.

The subtle one here is the play-in caveat. A picks list does NOT determine the
First Four -- picks[0] holds the 32 R64 winners, so a play-in winner that then
lost in the R64 is unrecoverable. bracket_games re-resolves play-ins with the
favourite rule, which is exact for chalk_bracket and pool._force_bracket but
wrong for a bracket sampled from the model.
"""

from __future__ import annotations

import numpy as np
import pytest
import matplotlib

matplotlib.use("Agg")            # no display in a test run

from src import bracket as B
from src import render as R
from src.bracket import BracketError
from src.config import ROUNDS


@pytest.fixture(scope="module")
def games(bracket, chalk):
    return R.bracket_games(bracket, chalk)


def test_one_row_per_game_plus_the_first_four(games, bracket):
    assert len(games) == 63 + len(bracket.play_in)


def test_per_round_counts(games):
    counts = games[games["round"] != "FF"].groupby("round").size()
    for rnd, n in zip(ROUNDS, R.ROUND_GAMES):
        assert counts[rnd] == n, rnd


def test_pick_is_always_one_of_the_two_entrants(games):
    assert (games["pick"] == games["top"]).sum() + \
           (games["pick"] == games["bottom"]).sum() == len(games)


def test_each_round_winners_are_the_next_round_entrants(games):
    for played, nxt in zip(ROUNDS[:-1], ROUNDS[1:]):
        winners = sorted(games[games["round"] == played]["pick"])
        entrants = sorted(
            list(games[games["round"] == nxt]["top"])
            + list(games[games["round"] == nxt]["bottom"])
        )
        assert winners == entrants, f"{played} -> {nxt}"


def test_probability_is_the_picks_own_win_probability(games, bracket):
    """p must be P(pick beats the team it actually played), not P(top wins)."""
    assert (games["p"] > 0).all() and (games["p"] < 1).all()
    # For the championship game we can check the number directly.
    final = games[games["round"] == "CHAMP"].iloc[0]
    name_of = dict(zip(bracket.field["team"], bracket.field["team_key"]))
    idx = {t: i for i, t in enumerate(bracket.teams)}
    pick = idx[name_of[final["pick"]]]
    other = idx[name_of[final["bottom"] if final["pick"] == final["top"]
                        else final["top"]]]
    assert final["p"] == pytest.approx(float(bracket.P[pick, other]), abs=1e-9)


def test_both_round_naming_systems_are_emitted(games):
    """games PLAYED vs rounds REACHED are two different vocabularies in this
    project, and conflating them is an easy mistake."""
    assert {"round", "reaches"}.issubset(games.columns)
    r64 = games[games["round"] == "R64"]
    assert set(r64["reaches"]) == {"R32"}


def test_hit_is_empty_without_results(games):
    """The live-March path -- an unplayed season must render, not raise."""
    assert (games["hit"] == "").all()


def test_hit_is_filled_when_results_exist(bracket, chalk, cfg):
    actual = B.actual_results(cfg.season_predict, bracket)
    if actual is None:
        pytest.skip(f"{cfg.season_predict} has not been played")
    g = R.bracket_games(bracket, chalk, actual=actual)
    real = g[g["round"] != "FF"]
    assert set(real["hit"]) <= {"Y", "N"}
    n_hit = (real["hit"] == "Y").sum()
    assert 0 < n_hit <= 63
    # Cross-check against the independent backtest in bracket.actual_results.
    by_round = {ROUNDS[r]: {int(t) for t in np.atleast_2d(actual[r])[0]}
                for r in range(6)}
    idx = {t: i for i, t in enumerate(bracket.teams)}
    key_of = dict(zip(bracket.field["team"], bracket.field["team_key"]))
    manual = sum(
        1 for _, row in real.iterrows()
        if idx[key_of[row["pick"]]] in by_round[row["round"]]
    )
    assert manual == n_hit


def test_inconsistent_picks_fail_loudly(bracket, chalk):
    """A picks list that does not match the tree must not draw a wrong bracket
    quietly -- it must name the game and the teams involved."""
    bad = [a.copy() for a in chalk]
    stranger = int(chalk[0][0][7])            # a team that never reached the final
    bad[5] = np.array([[stranger]])
    with pytest.raises(BracketError, match="did not play"):
        R.bracket_games(bracket, bad)


def test_wrong_round_count_is_rejected(bracket, chalk):
    with pytest.raises(BracketError, match="rounds"):
        R.bracket_games(bracket, chalk[:5])


def test_wrong_winner_count_is_rejected(bracket, chalk):
    bad = [a.copy() for a in chalk]
    bad[0] = bad[0][:, :31]
    with pytest.raises(BracketError, match="winners"):
        R.bracket_games(bracket, bad)


def test_play_in_winners_can_be_supplied(bracket, chalk):
    """A sampled bracket resolves its play-ins randomly, so the caller must be
    able to pass them rather than have the favourite rule assumed."""
    if not bracket.play_in:
        pytest.skip("no First Four games in this field")
    forced = [b for _, b in bracket.play_in]          # take every underdog
    g = R.bracket_games(bracket, chalk, play_in_winners=forced)
    ff = g[g["round"] == "FF"]
    name_of = dict(zip(bracket.field["team_key"], bracket.field["team"]))
    assert list(ff["pick"]) == [name_of[bracket.teams[b]] for b in forced]


def test_figure_renders_with_and_without_results(bracket, chalk, cfg):
    fig = R.plot_bracket(bracket, chalk, season=cfg.season_predict, actual=None)
    # 64 entrants + 4 region titles + 60 in-region winners + 2 F4 + champion
    # (2 text objects) + the First Four annotation.
    n_text = len(fig.axes[0].texts)
    assert n_text >= 130, f"only {n_text} labels drawn"
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_highlight_reports_zero_when_the_brackets_agree(bracket, chalk, cfg):
    """_force_bracket with nothing forced IS chalk, so nothing may differ."""
    import matplotlib.pyplot as plt
    from src import pool as PL

    fig = R.plot_bracket(bracket, PL._force_bracket(bracket, {}),
                         season=cfg.season_predict, highlight=chalk)
    assert "0 boxed games differ" in fig.axes[0].get_title()
    plt.close(fig)


def test_highlight_counts_exactly_the_differing_games(bracket, chalk, cfg):
    """highlight is how notebook 05 shows where the optimized bracket leaves
    chalk, so the count in the title must be the real number of differences --
    not a stale or hardcoded number."""
    import matplotlib.pyplot as plt
    from src import pool as PL

    # Force a champion the chalk bracket does not have, which necessarily
    # changes at least the title game.
    chalk_champ = int(chalk[5][0][0])
    other = next(i for i in range(bracket.n_teams) if i != chalk_champ)
    forced = PL._force_bracket(bracket, {other: 5})

    expected = sum(
        1 for r in range(6) for g in range(R.ROUND_GAMES[r])
        if int(np.atleast_2d(forced[r])[0][g]) != int(np.atleast_2d(chalk[r])[0][g])
    )
    assert expected > 0, "forcing a different champion must change something"

    fig = R.plot_bracket(bracket, forced, season=cfg.season_predict,
                         highlight=chalk)
    assert f"{expected} boxed games differ" in fig.axes[0].get_title()
    plt.close(fig)
