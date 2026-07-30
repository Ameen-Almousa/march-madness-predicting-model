"""Pool optimization: maximize P(finish first), not expected points.

The distinction is the whole point of Phase 2. Expected points is maximized by
picking the favourite in every game -- and so is everyone else's bracket, which
is exactly why the chalk bracket rarely wins a large pool. Winning requires
being right in ways the field is wrong, so the objective here is

    P(my bracket finishes first) ,

estimated by simulating, many times over, BOTH a plausible field of opponent
brackets AND a plausible tournament outcome, then scoring everyone together.

How contrarian to be is never a knob. It falls out of the arithmetic: in a
small pool with a flat payout you only need to beat a few people, so chalk is
usually fine; in a large winner-take-all pool you must beat 99 others at once,
which requires owning outcomes they do not. Change pool.size or pool.payout and
the recommended bracket moves on its own.

Bracket representation matches bracket.py exactly: a list of 6 arrays, one per
round, each holding the winning team id per game slot. That lets a candidate
bracket, an opponent bracket, and a simulated outcome all be scored by the same
code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import bracket as bracket_mod
from .bracket import REACH_LABELS, Bracket
from .config import ROUNDS, Config

_ROUND_GAMES = [32, 16, 8, 4, 2, 1]


# ---------------------------------------------------------------------------
# Leverage
# ---------------------------------------------------------------------------
def leverage_table(
    sim_summary: pd.DataFrame,
    ownership: pd.DataFrame,
    field: pd.DataFrame,
    bracket: Bracket,
) -> pd.DataFrame:
    """True odds vs. public ownership, per team per round.

    `leverage` is (true odds) - (pick share). Positive means the public is
    under-picking a team relative to its real chances: that is where pool equity
    comes from. Negative means over-owned chalk -- picking it buys you nothing
    because everyone else already has it.

    `bracket` is required, not optional. Pick share is scored against the field
    the optimizer ACTUALLY plays -- implied_pick_pct() propagates the same
    weights simulate_field samples from -- because the stated ownership can
    differ sharply: for 2026 the stated proxy put 15.0% of entries on Duke to win
    the title while the simulated field put 19.7% there, and 3-seeds came out 3x
    off. That gap reversed the leverage ranking, making Duke look like the
    biggest edge when Illinois was. An optional argument here would let two call
    sites in the same notebook print different numbers for the same quantity.
    """
    ownership = implied_pick_pct(bracket, ownership)
    key_of = dict(zip(field["team"], field["team_key"]))
    rows = []
    for _, r in sim_summary.iterrows():
        k = key_of.get(r["team"])
        if k is None or k not in ownership.index:
            continue
        for lab in REACH_LABELS:
            true_p = float(r[lab]) * 100.0
            own = float(ownership.loc[k, lab])
            rows.append(
                {
                    "team": r["team"],
                    "seed": r["seed"],
                    "region": r["region"],
                    "round": lab,
                    "true_pct": round(true_p, 2),
                    "pick_pct": round(own, 2),
                    "leverage": round(true_p - own, 2),
                    # Ratio is the intuitive "how many times more likely than
                    # picked". Guarded against a zero denominator.
                    "ratio": round(true_p / own, 2) if own > 0.05 else np.inf,
                }
            )
    return pd.DataFrame(rows)


def leverage_summary(lev: pd.DataFrame, round_label: str = "CHAMP", top: int = 10) -> pd.DataFrame:
    """The most under- and over-owned teams for one round."""
    sub = lev[lev["round"] == round_label].sort_values("leverage", ascending=False)
    return pd.concat([sub.head(top), sub.tail(top)])


# ---------------------------------------------------------------------------
# Field simulation
# ---------------------------------------------------------------------------
def _ownership_marginals(bracket: Bracket, ownership: pd.DataFrame) -> np.ndarray:
    """m[r, team] = stated pick_pct (as a fraction) for reaching round r."""
    m = np.zeros((6, bracket.n_teams), dtype=float)
    for r, lab in enumerate(REACH_LABELS):
        for i, key in enumerate(bracket.teams):
            m[r, i] = float(ownership.loc[key, lab]) / 100.0 if key in ownership.index else 0.0
    return m


def _ownership_weights(bracket: Bracket, ownership: pd.DataFrame) -> np.ndarray:
    """weights[r, team] = CONDITIONAL SURVIVAL ODDS at round r.

    Ownership is stated as a marginal ("x% of entries have this team reaching
    the Elite 8"), but simulate_field consumes weights as p = w_i / (w_i + w_j).
    Feeding the marginal in directly is a category error, and a large one: it
    made the simulated field pick Duke to win the 2026 title 19.7% of the time
    against a stated 15.0%, while 3-seeds came out 3x lower than stated.

    Converting to the odds of surviving round r GIVEN arrival at round r-1 makes
    p = w_i/(w_i+w_j) the standard odds-ratio combination of the two teams'
    conditional rates.

    Be precise about what that buys, because the headline average is misleading:
    on mean absolute error against the stated marginals the raw-marginal version
    is actually CLOSER (1.45pp vs 3.26pp). That average is dominated by the R32
    round, where 1-seeds sit near 99% and a point of error is meaningless. What
    the odds fix is the deep rounds and the mid seeds -- the part leverage is
    computed from. As a fraction of stated CHAMP share:

        seed line     3        4        5
        marginals   0.36x    0.11x    0.03x
        odds        0.66x    0.53x    0.42x

    A 5-seed at 0.03x of its stated title share is not a rounding difference;
    it means the simulated field essentially never picks one, so any leverage
    computed against it is fiction.

    It cannot track them exactly, and that is a property of the input rather
    than of this function: marginal reach rates are not a self-consistent
    specification of a bracket-filling process, since two teams meeting in a
    game have conditional rates that need not be compatible. Report
    implied_pick_pct(), not the stated input, whenever the number is shown to a
    user.
    """
    m = _ownership_marginals(bracket, ownership)
    w = np.zeros_like(m)
    prev = np.ones(bracket.n_teams, dtype=float)
    for r in range(6):
        q = np.divide(m[r], prev, out=np.zeros_like(prev), where=prev > 1e-12)
        q = np.clip(q, 1e-4, 1.0 - 1e-4)
        w[r] = q / (1.0 - q)
        prev = np.maximum(m[r], 1e-12)
    # A floor keeps a 0%-owned team from being impossible to pick, which would
    # make the field unrealistically uniform in the lower seeds.
    return np.maximum(w, 1e-9)


def implied_pick_pct(bracket: Bracket, ownership: pd.DataFrame) -> pd.DataFrame:
    """What the simulated field ACTUALLY does, per team per round, in percent.

    Exact bracket propagation of the same weights simulate_field samples from,
    so this is the honest answer to "how much of the field is on this team" --
    the stated ownership is only a target, and an infeasible one in general.

    Every entry is a probability and each round sums to the number of teams that
    survive it (R32 -> 3200%, CHAMP -> 100%) by construction, with no
    renormalization anywhere.
    """
    w = _ownership_weights(bracket, ownership)
    n = bracket.n_teams

    cur = np.zeros((64, n))
    for s, entry in enumerate(bracket.slots):
        if isinstance(entry, tuple) and entry[0] == "PLAYIN":
            a, b = bracket.play_in[entry[1]]
            tot = w[0, a] + w[0, b]
            cur[s, a], cur[s, b] = w[0, a] / tot, w[0, b] / tot
        else:
            cur[s, entry] = 1.0

    out = np.zeros((6, n))
    for r in range(6):
        nxt = np.zeros((cur.shape[0] // 2, n))
        for g in range(nxt.shape[0]):
            A, Bv = cur[2 * g], cur[2 * g + 1]
            ai, bj = np.nonzero(A)[0], np.nonzero(Bv)[0]
            if not len(ai) or not len(bj):
                continue
            wa, wb = w[r][ai][:, None], w[r][bj][None, :]
            pij = wa / (wa + wb)
            nxt[g, ai] += A[ai] * (Bv[bj][None, :] * pij).sum(axis=1)
            nxt[g, bj] += Bv[bj] * (A[ai][:, None] * (1.0 - pij)).sum(axis=0)
        out[r] = nxt.sum(axis=0)
        cur = nxt

    return pd.DataFrame(100.0 * out.T, index=list(bracket.teams), columns=list(REACH_LABELS))


def _seed_array(bracket: Bracket) -> np.ndarray:
    return bracket.field["seed"].to_numpy(dtype=float)


def _initial_slots(bracket: Bracket, n: int, rng: np.random.Generator,
                   weights: np.ndarray | None = None,
                   P: np.ndarray | None = None) -> np.ndarray:
    """Resolve the First Four into 64 R64 slots for n brackets."""
    n_pi = len(bracket.play_in)
    if n_pi:
        a = np.array([p[0] for p in bracket.play_in])
        b = np.array([p[1] for p in bracket.play_in])
        if weights is not None:
            wa, wb = weights[0, a], weights[0, b]
            p = (wa / (wa + wb))[None, :]
        else:
            p = P[a, b][None, :]
        pi = np.where(rng.random((n, n_pi)) < p, a[None, :], b[None, :])
    else:
        pi = np.zeros((n, 0), dtype=int)

    slots = np.empty((n, 64), dtype=np.int32)
    for s, entry in enumerate(bracket.slots):
        if isinstance(entry, tuple) and entry[0] == "PLAYIN":
            slots[:, s] = pi[:, entry[1]]
        else:
            slots[:, s] = entry
    return slots


def simulate_field(
    bracket: Bracket,
    ownership: pd.DataFrame,
    n_brackets: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate `n_brackets` opponent brackets consistent with ownership.

    Each bracket is built by walking the real tree, so it is internally
    consistent by construction: a team can only be picked to win in round r+1 if
    this same bracket already had it winning in round r. At each game the winner
    is sampled proportional to the two teams' ownership AT THE ROUND BEING
    PLAYED, which reproduces the public's round-by-round preferences.
    """
    weights = _ownership_weights(bracket, ownership)
    cur = _initial_slots(bracket, n_brackets, rng, weights=weights)

    out = []
    for r in range(6):
        a, b = cur[:, 0::2], cur[:, 1::2]
        wa, wb = weights[r][a], weights[r][b]
        p = wa / (wa + wb)
        w = np.where(rng.random(a.shape) < p, a, b)
        out.append(w.astype(np.int32))
        cur = w
    return out


def simulate_outcomes(
    bracket: Bracket, n: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Sample `n` true tournament outcomes from the Phase 1 model."""
    cur = _initial_slots(bracket, n, rng, P=bracket.P)
    P = bracket.P
    out = []
    for _ in range(6):
        a, b = cur[:, 0::2], cur[:, 1::2]
        w = np.where(rng.random(a.shape) < P[a, b], a, b)
        out.append(w.astype(np.int32))
        cur = w
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _upset_bonus_per_game(
    bracket: Bracket, outcomes: list[np.ndarray], initial: np.ndarray, cfg: Config
) -> list[np.ndarray]:
    """Bonus attached to each correctly-picked game, per outcome.

    bonus = (winner_seed - loser_seed) * factor, and only when the winner is the
    lower-ranked seed (a genuine upset).
    """
    if not cfg.pool.upset_bonus.enabled:
        return [np.zeros_like(o, dtype=float) for o in outcomes]
    seeds = _seed_array(bracket)
    factor = cfg.pool.upset_bonus.factor
    bonuses = []
    prev = initial
    for r, o in enumerate(outcomes):
        a, b = prev[:, 0::2], prev[:, 1::2]
        winner = o
        loser = np.where(winner == a, b, a)
        diff = seeds[winner] - seeds[loser]
        bonuses.append(np.maximum(diff, 0.0) * factor)
        prev = o
    return bonuses


def score_brackets(
    picks: list[np.ndarray],
    outcome: list[np.ndarray],
    cfg: Config,
    bonuses: list[np.ndarray] | None = None,
    outcome_index: int | slice | None = None,
) -> np.ndarray:
    """Points for each bracket in `picks` against one outcome.

    picks[r] has shape (n_brackets, games_r); outcome[r] has shape (1, games_r)
    or is indexed by `outcome_index`. Returns shape (n_brackets,).
    """
    total = None
    for r in range(6):
        o = outcome[r]
        if outcome_index is not None:
            o = o[outcome_index]
        o = np.atleast_2d(o)
        correct = (picks[r] == o).astype(float)
        pts = correct * cfg.pool.scoring[ROUNDS[r]]
        if bonuses is not None:
            b = bonuses[r]
            if outcome_index is not None:
                b = np.atleast_2d(b[outcome_index])
            pts = pts + correct * b
        s = pts.sum(axis=1)
        total = s if total is None else total + s
    return total


# ---------------------------------------------------------------------------
# Pool evaluation
# ---------------------------------------------------------------------------
def _payout_shares(my_score: np.ndarray, opp_scores: np.ndarray, cfg: Config) -> dict:
    """Given my score and the opponents' scores per simulation, compute results.

    Ties are handled explicitly: a k-way tie for first counts as 1/k of a win
    and splits the prize, rather than being silently awarded or discarded.
    """
    n_sims = len(my_score)
    beat = (opp_scores > my_score[:, None]).sum(axis=1)   # opponents strictly ahead
    tied = (opp_scores == my_score[:, None]).sum(axis=1)  # opponents level with me

    outright = (beat == 0) & (tied == 0)
    shared = (beat == 0) & (tied > 0)
    win_credit = outright.astype(float) + shared / (tied + 1.0)

    if cfg.pool.payout == "winner_take_all":
        payout = win_credit.copy()
    else:
        n = cfg.pool.top_n_n
        split = np.array(cfg.pool.top_n_split, dtype=float)
        payout = np.zeros(n_sims)
        rank = beat  # 0-indexed rank ignoring ties
        for i in range(n_sims):
            if rank[i] >= n:
                continue
            # Share the prize money of every place the tied group spans.
            group = int(min(tied[i] + 1, n - rank[i]))
            places = np.arange(rank[i], min(rank[i] + tied[i] + 1, n))
            if len(places) == 0:
                continue
            payout[i] = split[places].sum() / (tied[i] + 1.0)

    return {
        "p_win": float(win_credit.mean()),
        "p_outright": float(outright.mean()),
        "expected_payout": float(payout.mean()),
        "mean_score": float(my_score.mean()),
        "mean_rank": float((beat + 1 + tied / 2.0).mean()),
    }


@dataclass
class PoolEvaluation:
    p_win: float
    p_outright: float
    expected_payout: float
    mean_score: float
    mean_rank: float
    label: str = ""

    def as_row(self) -> dict:
        return {
            "bracket": self.label,
            "P(win pool)": round(self.p_win, 4),
            "P(outright)": round(self.p_outright, 4),
            "E[payout share]": round(self.expected_payout, 4),
            "mean score": round(self.mean_score, 1),
            "mean rank": round(self.mean_rank, 2),
        }


class PoolSimulator:
    """Holds the paired (field, outcome) draws so many candidates share them.

    Reusing the same draws across candidates is what makes the comparison fair:
    every bracket faces the identical fields and identical tournaments, so
    differences in P(win) are real rather than simulation noise.
    """

    def __init__(self, bracket: Bracket, ownership: pd.DataFrame, cfg: Config,
                 n_sims: int | None = None, batch: int = 250):
        self.bracket = bracket
        self.ownership = ownership
        self.cfg = cfg
        self.n_sims = n_sims or cfg.pool.n_field_sims
        self.batch = batch
        self.n_opp = cfg.pool.size - 1
        self._prepare()

    def _prepare(self) -> None:
        rng = np.random.default_rng(self.cfg.random_seed)
        b = self.bracket

        # True outcomes, one per simulation.
        self.outcomes = simulate_outcomes(b, self.n_sims, rng)
        init = _initial_slots(b, self.n_sims, np.random.default_rng(self.cfg.random_seed), P=b.P)
        self.bonuses = _upset_bonus_per_game(b, self.outcomes, init, self.cfg)

        # Opponent field. Generating a pool of distinct opponent brackets once
        # and sampling n_opp of them per simulation keeps memory bounded while
        # still giving every simulation a fresh, independent-looking field.
        pool_size = max(4 * self.n_opp, 2000)
        self.opp_pool = simulate_field(b, self.ownership, pool_size, rng)
        self.opp_idx = rng.integers(0, pool_size, size=(self.n_sims, self.n_opp))

        # Opponent scores against each outcome, computed once and reused for
        # every candidate bracket we later evaluate.
        self.opp_scores = self._score_opponents()

    def _score_opponents(self) -> np.ndarray:
        out = np.empty((self.n_sims, self.n_opp), dtype=float)
        for start in range(0, self.n_sims, self.batch):
            end = min(start + self.batch, self.n_sims)
            idx = self.opp_idx[start:end]                     # (b, n_opp)
            total = np.zeros(idx.shape, dtype=float)
            for r in range(6):
                picks = self.opp_pool[r][idx]                 # (b, n_opp, games)
                truth = self.outcomes[r][start:end][:, None, :]
                correct = (picks == truth).astype(float)
                pts = correct * self.cfg.pool.scoring[ROUNDS[r]]
                if self.cfg.pool.upset_bonus.enabled:
                    pts = pts + correct * self.bonuses[r][start:end][:, None, :]
                total += pts.sum(axis=2)
            out[start:end] = total
        return out

    def evaluate(self, picks: list[np.ndarray], label: str = "") -> PoolEvaluation:
        """Evaluate ONE candidate bracket against every stored (field, outcome)."""
        my = np.zeros(self.n_sims, dtype=float)
        for r in range(6):
            p = np.atleast_2d(picks[r])
            if p.shape[0] == 1:
                p = np.repeat(p, self.n_sims, axis=0)
            correct = (p == self.outcomes[r]).astype(float)
            pts = correct * self.cfg.pool.scoring[ROUNDS[r]]
            if self.cfg.pool.upset_bonus.enabled:
                pts = pts + correct * self.bonuses[r]
            my += pts.sum(axis=1)
        res = _payout_shares(my, self.opp_scores, self.cfg)
        return PoolEvaluation(label=label, **res)


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------
def _force_bracket(bracket: Bracket, forced: dict[int, int] | None = None) -> list[np.ndarray]:
    """Favourite-picks bracket, except `forced` maps team_id -> deepest round.

    A forced team wins every game up to and including `round`, which is how a
    contrarian candidate is built around a specific champion or Final Four team.
    """
    P = bracket.P
    forced = forced or {}

    n_pi = len(bracket.play_in)
    pi = np.zeros((1, n_pi), dtype=np.int32)
    for k, (a, b) in enumerate(bracket.play_in):
        if a in forced:
            pi[0, k] = a
        elif b in forced:
            pi[0, k] = b
        else:
            pi[0, k] = a if P[a, b] >= 0.5 else b

    slots = np.empty((1, 64), dtype=np.int32)
    for s, entry in enumerate(bracket.slots):
        if isinstance(entry, tuple) and entry[0] == "PLAYIN":
            slots[:, s] = pi[:, entry[1]]
        else:
            slots[:, s] = entry

    out = []
    cur = slots
    for r in range(6):
        a, b = cur[:, 0::2], cur[:, 1::2]
        w = np.where(P[a, b] >= 0.5, a, b)
        # Override with any forced team still entitled to advance this round.
        for team, depth in forced.items():
            if r <= depth:
                w = np.where(a == team, a, w)
                w = np.where(b == team, b, w)
        out.append(w.astype(np.int32))
        cur = w
    return out


def generate_candidates(
    bracket: Bracket,
    sim_summary: pd.DataFrame,
    lev: pd.DataFrame,
    cfg: Config,
    n_sampled: int | None = None,
) -> dict[str, list[np.ndarray]]:
    """Build the candidate bracket pool.

    The full space is 2^63 brackets, so this never brute-forces. Three families:
      1. the chalk bracket (the field's default),
      2. brackets sampled from the model's own probabilities,
      3. contrarian brackets built around each high-leverage champion and
         Final Four team.
    """
    cands: dict[str, list[np.ndarray]] = {}
    name_of = dict(zip(bracket.field["team_key"], bracket.field["team"]))

    cands["chalk"] = bracket_mod.chalk_bracket(bracket)

    n_sampled = n_sampled if n_sampled is not None else cfg.pool.n_candidates
    if n_sampled > 0:
        sampled = bracket_mod.sample_brackets(bracket, n_sampled, random_seed=cfg.random_seed + 7)
        for i in range(n_sampled):
            cands[f"sampled_{i}"] = [w[i: i + 1] for w in sampled]

    # Contrarian: force each of the most under-owned title candidates to win it all.
    champ_lev = lev[lev["round"] == "CHAMP"].sort_values("leverage", ascending=False)
    key_of = dict(zip(bracket.field["team"], bracket.field["team_key"]))
    idx_of = {t: i for i, t in enumerate(bracket.teams)}
    for _, row in champ_lev.head(12).iterrows():
        k = key_of.get(row["team"])
        if k is None or k not in idx_of:
            continue
        i = idx_of[k]
        if float(row["true_pct"]) < 0.5:  # no real equity; not worth a slot
            continue
        cands[f"champ_{name_of.get(k, k)}"] = _force_bracket(bracket, {i: 5})

    # Contrarian Final Four legs.
    f4_lev = lev[lev["round"] == "F4"].sort_values("leverage", ascending=False)
    for _, row in f4_lev.head(8).iterrows():
        k = key_of.get(row["team"])
        if k is None or k not in idx_of:
            continue
        if float(row["true_pct"]) < 2.0:
            continue
        cands[f"f4_{name_of.get(k, k)}"] = _force_bracket(bracket, {idx_of[k]: 3})

    return _dedupe(cands)


def _dedupe(cands: dict[str, list[np.ndarray]]) -> dict[str, list[np.ndarray]]:
    """Drop candidates identical to one already present.

    Forcing a team that the chalk bracket already advances reproduces chalk
    exactly, which otherwise fills the results table with duplicate rows at
    identical scores. "chalk" is inserted first, so it always wins the name.
    """
    seen: dict[bytes, str] = {}
    out: dict[str, list[np.ndarray]] = {}
    for label, b in cands.items():
        sig = b"".join(np.ascontiguousarray(np.atleast_2d(w)[0], dtype=np.int32).tobytes() for w in b)
        if sig in seen:
            continue
        seen[sig] = label
        out[label] = b
    return out


def optimize(
    bracket: Bracket,
    ownership: pd.DataFrame,
    sim_summary: pd.DataFrame,
    cfg: Config,
    extra_candidates: dict[str, list[np.ndarray]] | None = None,
    verbose: bool = True,
) -> tuple[str, list[np.ndarray], pd.DataFrame, PoolSimulator]:
    """Search the candidate pool for the bracket maximizing P(win pool).

    Returns (best_label, best_bracket, results_table, simulator).
    """
    field = bracket.field
    lev = leverage_table(sim_summary, ownership, field, bracket=bracket)
    cands = generate_candidates(bracket, sim_summary, lev, cfg)
    if extra_candidates:
        cands.update(extra_candidates)

    sim = PoolSimulator(bracket, ownership, cfg)
    if verbose:
        print(f"[pool] evaluating {len(cands)} candidates over {sim.n_sims} "
              f"paired (field, outcome) simulations, pool size {cfg.pool.size}, "
              f"payout {cfg.pool.payout}")

    rows = []
    for label, b in cands.items():
        ev = sim.evaluate(b, label=label)
        row = ev.as_row()
        row["champion"] = _champion_name(bracket, b)
        rows.append(row)

    res = pd.DataFrame(rows).sort_values("P(win pool)", ascending=False).reset_index(drop=True)
    best_label = res.iloc[0]["bracket"]
    return best_label, cands[best_label], res, sim


def _champion_name(bracket: Bracket, picks: list[np.ndarray]) -> str:
    i = int(np.atleast_2d(picks[5])[0, 0])
    k = bracket.teams[i]
    m = bracket.field["team_key"] == k
    return bracket.field.loc[m, "team"].iloc[0] if m.any() else k


def explain(
    bracket: Bracket,
    picks: list[np.ndarray],
    ownership: pd.DataFrame,
    sim_summary: pd.DataFrame,
    cfg: Config,
    sim: PoolSimulator | None = None,
) -> pd.DataFrame:
    """Show WHY a bracket wins: which picks are leverage plays vs. the field.

    Compares each of the bracket's deep-run picks against how often the public
    picks that team, and prints its P(win pool) beside the chalk bracket's.
    """
    lev = leverage_table(sim_summary, ownership, bracket.field, bracket=bracket)
    name_of = dict(zip(bracket.field["team_key"], bracket.field["team"]))

    rows = []
    for r, lab in enumerate(REACH_LABELS):
        for i in np.atleast_2d(picks[r])[0]:
            team = name_of.get(bracket.teams[int(i)], bracket.teams[int(i)])
            m = (lev["team"] == team) & (lev["round"] == lab)
            if not m.any():
                continue
            row = lev[m].iloc[0]
            rows.append(
                {
                    "round": lab,
                    "team": team,
                    "seed": int(row["seed"]),
                    "true_pct": row["true_pct"],
                    "pick_pct": row["pick_pct"],
                    "leverage": row["leverage"],
                }
            )
    df = pd.DataFrame(rows)

    if sim is not None:
        chalk = bracket_mod.chalk_bracket(bracket)
        ev_mine = sim.evaluate(picks, "recommended")
        ev_chalk = sim.evaluate(chalk, "chalk")
        baseline = 1.0 / cfg.pool.size
        print("=" * 74)
        print(f"POOL: {cfg.pool.size} entrants, payout={cfg.pool.payout}")
        print(f"  random-entry baseline P(win) = {baseline:.4f}")
        print(f"  chalk bracket   P(win) = {ev_chalk.p_win:.4f}  "
              f"({ev_chalk.p_win / baseline:.2f}x baseline)  champion: {_champion_name(bracket, chalk)}")
        print(f"  RECOMMENDED     P(win) = {ev_mine.p_win:.4f}  "
              f"({ev_mine.p_win / baseline:.2f}x baseline)  champion: {_champion_name(bracket, picks)}")
        edge = ev_mine.p_win - ev_chalk.p_win
        print(f"  edge over chalk = {edge:+.4f} "
              f"({edge / ev_chalk.p_win * 100:+.1f}% relative)" if ev_chalk.p_win > 0 else "")
        print("=" * 74)

    deep = df[df["round"].isin(["E8", "F4", "NCG", "CHAMP"])]
    if len(deep):
        print("\nLeverage in the deep rounds (positive = field under-picks this team):")
        print(deep.sort_values("leverage", ascending=False).to_string(index=False))
    return df


def bracket_to_frame(bracket: Bracket, picks: list[np.ndarray]) -> pd.DataFrame:
    """Human-readable bracket: who you have winning each game."""
    name_of = dict(zip(bracket.field["team_key"], bracket.field["team"]))
    seed_of = dict(zip(bracket.field["team_key"], bracket.field["seed"]))
    rows = []
    for r, lab in enumerate(REACH_LABELS):
        for slot, i in enumerate(np.atleast_2d(picks[r])[0]):
            k = bracket.teams[int(i)]
            rows.append({"round": ROUNDS[r], "reaches": lab, "slot": slot,
                         "team": name_of.get(k, k), "seed": seed_of.get(k)})
    return pd.DataFrame(rows)
