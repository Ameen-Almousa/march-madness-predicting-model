"""Draw a filled-in bracket as a bracket.

WHY THIS EXISTS. Both phases produce a complete set of 63 picks, but nothing in
the project could show you one. `pool.bracket_to_frame` lists who survives each
round and `bracket.chalk_bracket` returns raw team ids; neither records who
played whom, so the one artifact the whole pipeline exists to produce was the one
thing you could not look at.

Everything here is driven by the `Bracket` object -- region names, seeds, team
names, the number of First Four games, and the Final Four pairing all come from
the field, so running it against a future season needs no edits. For a season
that has not been played, `bracket.actual_results` returns None, `hit` stays
empty and nothing is coloured; that is the normal March path, not an error.

    games = render.bracket_games(br, chalk)          # one row per game
    render.plot_bracket(br, chalk, season=2026)      # the figure

GEOMETRY. `build_bracket` lays the 64 R64 slots out one region block at a time
(`slots[16k:16k+16]` is region k) and orders `bracket.regions` so the Final Four
pairing is respected. Round 4 therefore pairs regions 0-1 and regions 2-3, which
forces regions 0 and 1 onto the same side of the figure -- the quadrant mapping
is a consequence of the tree, not a choice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bracket import REACH_LABELS, Bracket, BracketError
from .config import PROCESSED_DIR, ROUNDS

# Games per round, R64 first. Also the shape every `picks` list must have.
ROUND_GAMES = [32, 16, 8, 4, 2, 1]

# Entrant rows in one region block, and the blank rows between the two regions
# stacked on one side of the figure.
_BLOCK = 16
_GAP = 3


# ---------------------------------------------------------------------------
# Walking the tree
# ---------------------------------------------------------------------------
def _play_in_winners(bracket: Bracket, given=None) -> list[int]:
    """Resolve the First Four.

    A picks list does not determine this: `picks[0]` holds the 32 R64 winners,
    so a play-in winner that then lost in the R64 is unrecoverable. With `given`
    omitted we use the favourite rule, which is exactly what both producers use
    (`bracket.chalk_bracket` and `pool._force_bracket`), so it is exact for the
    brackets notebooks 04 and 05 build. A bracket from `bracket.sample_brackets`
    draws its play-ins randomly and must pass `SimResult.play_in_winners[i]`.
    """
    if given is not None:
        return [int(w) for w in np.asarray(given).ravel()]
    P = bracket.P
    return [int(a) if P[a, b] >= 0.5 else int(b) for a, b in bracket.play_in]


def _walk(bracket: Bracket, picks, play_in_winners=None):
    """(play-in winners, the 64 R64 slot occupants, winners per round)."""
    if bracket.P is None:
        raise BracketError("call attach_probabilities(bracket, model) first")
    if len(picks) != 6:
        raise BracketError(f"picks has {len(picks)} rounds, expected 6")

    pi = _play_in_winners(bracket, play_in_winners)
    slots = np.array(
        [pi[e[1]] if isinstance(e, tuple) else e for e in bracket.slots], dtype=int
    )
    if len(slots) != 64:
        raise BracketError(f"bracket has {len(slots)} R64 slots, expected 64")

    rounds = []
    for r in range(6):
        w = np.atleast_2d(np.asarray(picks[r]))[0].astype(int)
        if len(w) != ROUND_GAMES[r]:
            raise BracketError(
                f"picks[{r}] has {len(w)} winners, expected {ROUND_GAMES[r]}"
            )
        rounds.append(w)
    return pi, slots, rounds


def _entrants(slots: np.ndarray, rounds: list[np.ndarray], r: int) -> np.ndarray:
    """Who plays in round r: the slot occupants, or the previous round's winners."""
    return slots if r == 0 else rounds[r - 1]


def _pick_p(bracket: Bracket, pick: int, a: int, b: int) -> float:
    """P(pick wins) x 1000, for the compact `.847` label form."""
    loser = b if int(pick) == int(a) else a
    return float(bracket.P[int(pick), int(loser)]) * 1000.0


# ---------------------------------------------------------------------------
# One row per game
# ---------------------------------------------------------------------------
def bracket_games(
    bracket: Bracket,
    picks,
    play_in_winners=None,
    actual: list[np.ndarray] | None = None,
) -> pd.DataFrame:
    """Every game in the bracket, with who played, who you have winning, and P.

    `round` names the round PLAYED (config.ROUNDS, plus "FF" for the First Four)
    and `reaches` the round the winner REACHES (bracket.REACH_LABELS). Both are
    emitted because the project uses two naming systems and confusing them is an
    easy mistake -- `pool.bracket_to_frame` carries the same pair of columns.

    `hit` is filled only when `actual` is given (from bracket.actual_results).
    It is set membership in that round's winners, not a positional compare:
    actual_results returns each round's winners in DataFrame order rather than
    slot order. For a fixed tree the two are equivalent, since the round-r
    winner set is exactly the set of teams that won their round-r slot game.
    """
    pi, slots, rounds = _walk(bracket, picks, play_in_winners)

    name_of = dict(zip(bracket.field["team_key"], bracket.field["team"]))
    nm = lambda i: name_of.get(bracket.teams[int(i)], bracket.teams[int(i)])
    sd = lambda i: bracket.seed_of(int(i))
    won = None if actual is None else [
        {int(t) for t in np.atleast_2d(np.asarray(a))[0]} for a in actual
    ]

    def row(rnd, reaches, region, g, a, b, pick):
        a, b, pick = int(a), int(b), int(pick)
        if pick not in (a, b):
            raise BracketError(
                f"{rnd} game {g + 1}: pick {nm(pick)!r} did not play in it "
                f"({nm(a)!r} vs {nm(b)!r}) -- the picks list does not match "
                "this bracket's tree"
            )
        loser = b if pick == a else a
        return {
            "round": rnd, "reaches": reaches, "region": region, "game": g + 1,
            "top": nm(a), "top_seed": sd(a),
            "bottom": nm(b), "bottom_seed": sd(b),
            "pick": nm(pick), "pick_seed": sd(pick),
            "p": float(bracket.P[pick, loser]),
            "hit": "" if won is None else ("Y" if pick in won[_HIT_ROUND[rnd]] else "N"),
        }

    rows = []
    for k, (a, b) in enumerate(bracket.play_in):
        rows.append(row("FF", "R64", bracket.region_of(int(a)), k, a, b, pi[k]))
    for r in range(6):
        cur = _entrants(slots, rounds, r)
        for g, pick in enumerate(rounds[r]):
            a, b = cur[2 * g], cur[2 * g + 1]
            # Rounds 0-3 are inside one region; the Final Four crosses them.
            region = bracket.region_of(int(a)) if r <= 3 else ""
            rows.append(row(ROUNDS[r], REACH_LABELS[r], region, g, a, b, pick))
    return pd.DataFrame(rows)


# The First Four feeds the R64, so its winners are judged against round 0.
_HIT_ROUND = {"FF": 0, **{lab: r for r, lab in enumerate(ROUNDS)}}


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------
def plot_bracket(
    bracket: Bracket,
    picks,
    season: int | None = None,
    actual: list[np.ndarray] | None = None,
    highlight=None,
    play_in_winners=None,
    ax=None,
    save: bool | str = False,
    figsize: tuple[float, float] = (22.0, 13.0),
):
    """The standard printed-bracket layout: four regions flowing to the centre.

    actual    from bracket.actual_results(season, bracket); colours each pick
              green if it won that game and red if it lost. None (an unplayed
              season) draws the bracket uncoloured.
    highlight a second picks list; games where the two disagree get boxed. This
              is how notebook 05 shows where the optimized bracket leaves chalk.
    save      True writes data/processed/bracket_<season>.png, or pass a path.

    Returns the Figure.
    """
    import matplotlib.pyplot as plt

    pi, slots, rounds = _walk(bracket, picks, play_in_winners)
    name_of = dict(zip(bracket.field["team_key"], bracket.field["team"]))
    nm = lambda i: name_of.get(bracket.teams[int(i)], bracket.teams[int(i)])
    sd = lambda i: bracket.seed_of(int(i))
    won = None if actual is None else [
        {int(t) for t in np.atleast_2d(np.asarray(a))[0]} for a in actual
    ]
    other = None if highlight is None else _walk(bracket, highlight, play_in_winners)[2]

    # --- geometry ----------------------------------------------------------
    n_col = 6                       # 16 entrants -> R64 -> R32 -> S16 -> E8 -> F4
    col_w = 1.0
    centre_w = 1.7
    span = n_col * col_w            # one side, entrants at 0
    x_max = 2 * span + centre_w
    total_rows = 2 * _BLOCK + _GAP  # two regions stacked per side
    pad = 0.12 * col_w

    def block_top(region_k: int) -> float:
        """Top row of a region block; regions 0,2 on top and 1,3 beneath."""
        return (region_k % 2) * (_BLOCK + _GAP)

    def side_of(region_k: int) -> int:
        return region_k // 2        # 0 = left, 1 = right

    def row_of(region_k: int, r: int, j: int) -> float:
        """Row of the round-r winner j inside region_k; r=-1 means entrant j.

        A winner sits exactly halfway between the two entries it came from,
        which is the whole reason the picture reads as a tree.
        """
        local = float(j) if r < 0 else 2.0 ** (r + 1) * j + 2.0 ** r - 0.5
        return block_top(region_k) + local

    def geom(side: int, col: int):
        """(text anchor x, line start, line end, alignment) for a label slot."""
        if side == 0:
            x = col * col_w
            return x, x, x + col_w - pad, "left"
        x = x_max - col * col_w
        return x, x, x - col_w + pad, "right"

    # --- canvas ------------------------------------------------------------
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # Font size from the widest label this field can produce, so a season with
    # longer team names shrinks the type instead of overflowing the column.
    widest = max(len(f"{sd(i):>2}  {nm(i)}  .999") for i in range(bracket.n_teams))
    col_in = fig.get_size_inches()[0] * (col_w / x_max)
    fs = float(np.clip(col_in * 72.0 / (0.58 * widest), 4.5, 9.0))

    ink, rule = "0.15", "0.55"
    green, red = "#1a7f37", "#c1121f"

    def label(side, col, rowv, text, colour=ink, boxed=False):
        x, x0, x1, ha = geom(side, col)
        ax.plot([x0, x1], [rowv, rowv], lw=0.7, color=rule, zorder=1)
        ax.text(x, rowv - 0.12, text, ha=ha, va="bottom", fontsize=fs,
                color=colour, zorder=3,
                bbox=dict(boxstyle="round,pad=0.15", fc="none", ec=colour, lw=0.8)
                if boxed else None)

    # --- entrants ----------------------------------------------------------
    for k in range(len(bracket.regions)):
        side = side_of(k)
        for i in range(_BLOCK):
            t = slots[k * _BLOCK + i]
            label(side, 0, row_of(k, -1, i), f"{sd(t):>2}  {nm(t)}")
        # Region name above its block.
        x, _, _, ha = geom(side, 0)
        ax.text(x, block_top(k) - 1.4, bracket.regions[k].upper(), ha=ha,
                va="bottom", fontsize=fs + 2.5, color=ink, weight="bold")

    # --- rounds inside the regions -----------------------------------------
    for r in range(4):
        per_region = 8 >> r
        cur = _entrants(slots, rounds, r)
        for g, pick in enumerate(rounds[r]):
            k, j = divmod(g, per_region)
            side = side_of(k)
            a, b = int(cur[2 * g]), int(cur[2 * g + 1])
            r_a, r_b = row_of(k, r - 1, 2 * j), row_of(k, r - 1, 2 * j + 1)
            rowv = row_of(k, r, j)

            # The vertical joining the two entrants, at the far edge of their column.
            _, _, x_join, _ = geom(side, r)
            ax.plot([x_join, x_join], [r_a, r_b], lw=0.7, color=rule, zorder=1)

            colour = ink if won is None else (green if pick in won[r] else red)
            boxed = other is not None and int(other[r][g]) != int(pick)
            label(side, r + 1, rowv, f"{sd(pick):>2}  {nm(pick)}  .{_pick_p(bracket, pick, a, b):03.0f}",
                  colour, boxed)

    # --- Final Four and the title game -------------------------------------
    mid = x_max / 2.0
    f4_row = {}
    for g, pick in enumerate(rounds[4]):
        k_top, k_bot = 2 * g, 2 * g + 1          # regions 0,1 then 2,3
        side = side_of(k_top)
        a, b = int(rounds[3][k_top]), int(rounds[3][k_bot])
        r_a, r_b = row_of(k_top, 3, 0), row_of(k_bot, 3, 0)
        _, _, x_join, _ = geom(side, 4)
        ax.plot([x_join, x_join], [r_a, r_b], lw=0.7, color=rule, zorder=1)

        rowv = (r_a + r_b) / 2.0
        f4_row[side] = rowv
        colour = ink if won is None else (green if int(pick) in won[4] else red)
        boxed = other is not None and int(other[4][g]) != int(pick)
        label(side, 5, rowv, f"{sd(pick):>2}  {nm(pick)}  .{_pick_p(bracket, pick, a, b):03.0f}",
              colour, boxed)

    champ = int(rounds[5][0])
    a, b = int(rounds[4][0]), int(rounds[4][1])
    title_row = (f4_row.get(0, total_rows / 2) + f4_row.get(1, total_rows / 2)) / 2.0
    x_l = geom(0, 5)[2]
    x_r = geom(1, 5)[2]
    ax.plot([x_l, x_r], [title_row, title_row], lw=0.7, color=rule, zorder=1)
    colour = ink if won is None else (green if champ in won[5] else red)
    boxed = other is not None and int(other[5][0]) != champ
    ax.text(mid, title_row - 1.9,
            f"{nm(champ)}  ({sd(champ)})\n.{_pick_p(bracket, champ, a, b):03.0f}",
            ha="center", va="bottom", fontsize=fs + 4, color=colour, weight="bold",
            zorder=3,
            bbox=dict(boxstyle="round,pad=0.4", fc="none",
                      ec=colour if boxed else rule, lw=1.4 if boxed else 0.8))
    ax.text(mid, title_row - 3.2, "NATIONAL CHAMPION", ha="center", va="bottom",
            fontsize=fs + 0.5, color=rule, weight="bold")

    # --- First Four --------------------------------------------------------
    if len(bracket.play_in):
        bits = []
        for k, (pa, pb) in enumerate(bracket.play_in):
            w = pi[k]
            lose = pb if w == int(pa) else pa
            bits.append(f"{nm(w)} over {nm(lose)} (.{_pick_p(bracket, w, pa, pb):03.0f})")
        ax.text(mid, total_rows + 1.0,
                "FIRST FOUR:   " + "     ".join(bits),
                ha="center", va="bottom", fontsize=fs, color=rule)

    # --- frame -------------------------------------------------------------
    head = "Bracket" if season is None else f"{season} bracket"
    note = []
    if won is not None:
        n_hit = sum(
            1 for r in range(6) for g, p in enumerate(rounds[r]) if int(p) in won[r]
        )
        note.append(f"{n_hit} of 63 correct")
    if other is not None:
        n_diff = sum(
            1 for r in range(6) for g in range(ROUND_GAMES[r])
            if int(other[r][g]) != int(rounds[r][g])
        )
        note.append(f"{n_diff} boxed games differ from the comparison bracket")
    ax.set_title(head + ("     " + " · ".join(note) if note else ""),
                 fontsize=fs + 5, color=ink, pad=14)

    ax.set_xlim(-0.4, x_max + 0.4)
    ax.set_ylim(total_rows + 2.6, -3.4)   # inverted: row 0 at the top
    ax.set_axis_off()
    fig.tight_layout()

    if save:
        path = (PROCESSED_DIR / f"bracket_{season or 'x'}.png"
                if save is True else save)
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"[render] wrote {path}")
    return fig

