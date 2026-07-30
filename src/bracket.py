"""Bracket construction and Monte Carlo simulation (Phase 1 output).

The field is never hardcoded. `build_field_from_api()` reconstructs any year's
68-team field -- teams, seeds, regions, and First Four flags -- directly from
CBBD's postseason games, whose `game_notes` carry both the region and the round
("... - South Region - 1st Round"). `load_field()` reads the resulting CSV, so
you can also hand-edit or supply your own for a future season.

The simulation is vectorized: rather than looping n_simulations times in
Python, all simulations advance through each round together as numpy arrays.
10,000 tournaments take well under a second, which matters because Phase 2
scores thousands of candidate brackets against these outcomes.

Round indices used throughout:
    0 = R64 game  (winner reaches R32)
    1 = R32 game  (winner reaches S16)
    2 = S16 game  (winner reaches E8)
    3 = E8  game  (winner reaches F4)
    4 = F4  game  (winner reaches the title game, "NCG")
    5 = title game (winner is CHAMP)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field as dc_field

import numpy as np
import pandas as pd

from . import cbbd_client as api
from . import names
from .config import INPUTS_DIR, PROCESSED_DIR, ROUNDS, Config

# Standard first-round seed ladder. Adjacent pairs are R64 games, and folding
# the list in half repeatedly reproduces the real bracket tree.
SEED_ORDER = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]

# "reached" labels, one per round of games (index-aligned with the rounds above)
REACH_LABELS = ["R32", "S16", "E8", "F4", "NCG", "CHAMP"]


class BracketError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Field construction
# ---------------------------------------------------------------------------
def _ncaa_games(season: int) -> pd.DataFrame:
    post = api.get_games(season, "postseason")
    if post.empty:
        raise BracketError(f"no postseason games cached for {season}")
    n = post[post["tournament"].astype("string").str.contains("NCAA", na=False)].copy()
    if n.empty:
        raise BracketError(f"no NCAA tournament games found for {season}")
    n["notes"] = n["game_notes"].astype("string").fillna("")
    n["round_label"] = n["notes"].str.extract(r"-\s*([^-]+)$")[0].str.strip()
    n["region"] = (
        n["notes"].str.extract(r"-\s*(\w[\w\s]*?)\s+Region\s*-")[0].str.strip()
    )
    return n


def build_field_from_api(season: int, save: bool = True) -> pd.DataFrame:
    """Reconstruct the 68-team field for `season` from CBBD postseason games.

    Returns columns: team, seed, region, play_in_flag.
    The First Four teams share a (region, seed) slot with their opponent and are
    flagged, so the simulation can play the play-in game rather than assuming a
    winner.
    """
    n = _ncaa_games(season)

    rows = []
    for _, g in n.iterrows():
        rnd, region = g["round_label"], g["region"]
        if rnd not in ("1st Round", "First Four"):
            continue
        play_in = 1 if rnd == "First Four" else 0
        for side in ("home", "away"):
            rows.append(
                {
                    "team": g[f"{side}_team"],
                    "seed": int(g[f"{side}_seed"]) if pd.notna(g[f"{side}_seed"]) else None,
                    "region": region,
                    "play_in_flag": play_in,
                }
            )

    df = pd.DataFrame(rows)

    # A First Four winner also appears in a 1st Round game. Keep the play-in
    # flag for those teams and drop the duplicate row.
    df["_pi"] = df.groupby("team")["play_in_flag"].transform("max")
    df = df.drop_duplicates(subset="team", keep="first").copy()
    df["play_in_flag"] = df["_pi"]
    df = df.drop(columns="_pi")

    df = df.sort_values(["region", "seed", "team"]).reset_index(drop=True)

    if len(df) != 68:
        print(f"WARNING: reconstructed field has {len(df)} teams, expected 68")

    if save:
        path = INPUTS_DIR / f"field_{season}.csv"
        df.to_csv(path, index=False)
        print(f"[bracket] wrote {path} ({len(df)} teams)")
    return df


def final_four_pairing_from_api(season: int) -> list[tuple[str, str]] | None:
    """Which regions met in the Final Four, read from the actual games.

    The NCAA re-pairs regions each year, so this is not a fixed convention. For
    a season that has been played we can just look it up; for a future season
    the caller must supply it.
    """
    n = _ncaa_games(season)
    ff = n[n["round_label"] == "Final Four"]
    if len(ff) != 2:
        return None
    region_of = {}
    r64 = n[n["round_label"].isin(["1st Round", "First Four"])]
    for _, g in r64.iterrows():
        for side in ("home", "away"):
            region_of[names.canonical(g[f"{side}_team"])] = g["region"]
    out = []
    for _, g in ff.iterrows():
        a = region_of.get(names.canonical(g["home_team"]))
        b = region_of.get(names.canonical(g["away_team"]))
        if a is None or b is None:
            return None
        out.append((a, b))
    return out


def load_field(path, season: int | None = None) -> pd.DataFrame:
    """Load and validate a field CSV (team, seed, region, play_in_flag)."""
    import pathlib

    path = pathlib.Path(path)
    if not path.exists():
        raise BracketError(
            f"field file not found: {path}\n"
            f"Generate one with bracket.build_field_from_api({season or 'SEASON'})."
        )
    df = pd.read_csv(path)
    required = {"team", "seed", "region"}
    missing = required - set(df.columns)
    if missing:
        raise BracketError(f"{path} is missing column(s): {sorted(missing)}")
    if "play_in_flag" not in df.columns:
        df["play_in_flag"] = 0

    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").astype("Int64")
    if df["seed"].isna().any():
        bad = df.loc[df["seed"].isna(), "team"].tolist()
        raise BracketError(f"non-numeric seed for: {bad}")
    df["team_key"] = names.canonical_series(df["team"])
    df["play_in_flag"] = df["play_in_flag"].fillna(0).astype(int)

    dupes = df["team_key"][df["team_key"].duplicated()].tolist()
    if dupes:
        raise BracketError(f"duplicate teams in field: {dupes}")

    regions = sorted(df["region"].dropna().unique())
    if len(regions) != 4:
        raise BracketError(f"expected 4 regions, found {len(regions)}: {regions}")

    for r in regions:
        sub = df[df["region"] == r]
        seeds = sorted(sub["seed"].tolist())
        if sorted(set(seeds)) != list(range(1, 17)):
            raise BracketError(
                f"region {r!r} does not contain seeds 1-16 (got {sorted(set(seeds))})"
            )
        extra = len(sub) - 16
        if extra:
            pi = sub[sub["play_in_flag"] == 1]
            if len(pi) != extra * 2:
                raise BracketError(
                    f"region {r!r} has {len(sub)} teams but its play-in flags do not "
                    f"account for the {extra} extra slot(s)"
                )
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Bracket structure
# ---------------------------------------------------------------------------
@dataclass
class Bracket:
    """The tournament tree for one field, plus a win-probability matrix."""

    field: pd.DataFrame
    teams: list[str]                     # canonical keys, index == team id
    regions: list[str]
    play_in: list[tuple[int, int]]       # (team_a_id, team_b_id) pairs
    play_in_slot: list[tuple[int, int]]  # (slot index in R64 order) for each play-in
    slots: list[object]                  # 64 entries: team id, or play-in index
    P: np.ndarray = dc_field(default=None)  # P[i, j] = P(i beats j), neutral court

    @property
    def n_teams(self) -> int:
        return len(self.teams)

    def team_name(self, i: int) -> str:
        return self.teams[i]

    def seed_of(self, i: int) -> int:
        return int(self._seed_arr[i])

    def region_of(self, i: int) -> str:
        return self._region_arr[i]


def build_bracket(
    field: pd.DataFrame,
    final_four_pairing: list[tuple[str, str]] | None = None,
) -> Bracket:
    """Assemble the bracket tree from seeds and regions.

    Region order is chosen so that the Final Four pairing is respected: regions
    [0] plays [1] and [2] plays [3].
    """
    regions = sorted(field["region"].dropna().unique())
    if final_four_pairing:
        flat = [r for pair in final_four_pairing for r in pair]
        if sorted(flat) == sorted(regions):
            regions = list(flat)

    teams = field["team_key"].tolist()
    idx_of = {t: i for i, t in enumerate(teams)}

    play_in: list[tuple[int, int]] = []
    play_in_slot: list[tuple[int, int]] = []
    slots: list[object] = []

    for region in regions:
        sub = field[field["region"] == region]
        by_seed: dict[int, list[int]] = {}
        for _, row in sub.iterrows():
            by_seed.setdefault(int(row["seed"]), []).append(idx_of[row["team_key"]])

        for seed in SEED_ORDER:
            entrants = by_seed.get(seed, [])
            if len(entrants) == 1:
                slots.append(entrants[0])
            elif len(entrants) == 2:
                # A First Four slot: record the play-in, put a placeholder in
                # the R64 slot so the winner fills it during simulation.
                pi_index = len(play_in)
                play_in.append((entrants[0], entrants[1]))
                play_in_slot.append((len(slots), pi_index))
                slots.append(("PLAYIN", pi_index))
            else:
                raise BracketError(
                    f"region {region} seed {seed} has {len(entrants)} teams; "
                    "expected 1, or 2 for a First Four slot"
                )

    if len(slots) != 64:
        raise BracketError(f"bracket has {len(slots)} R64 slots, expected 64")

    b = Bracket(
        field=field,
        teams=teams,
        regions=regions,
        play_in=play_in,
        play_in_slot=play_in_slot,
        slots=slots,
    )
    b._seed_arr = field["seed"].to_numpy()
    b._region_arr = field["region"].to_numpy()
    return b


def attach_probabilities(bracket: Bracket, model, batch: int = 4096) -> Bracket:
    """Fill bracket.P with P(i beats j) on a neutral court for every pair."""
    n = bracket.n_teams
    pairs = [(a, b) for a in range(n) for b in range(n)]
    names_pairs = [(bracket.teams[a], bracket.teams[b]) for a, b in pairs]

    probs = np.empty(len(pairs), dtype=float)
    for start in range(0, len(names_pairs), batch):
        chunk = names_pairs[start: start + batch]
        probs[start: start + len(chunk)] = model.predict_matchups(chunk, neutral=True)

    P = probs.reshape(n, n)
    np.fill_diagonal(P, 0.5)
    # Enforce exact antisymmetry against floating-point drift.
    P = (P + (1.0 - P.T)) / 2.0
    np.fill_diagonal(P, 0.5)
    bracket.P = P
    return bracket


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------
@dataclass
class SimResult:
    """Raw simulated outcomes plus the summary table.

    `winners[r]` has shape (n_sims, n_games_in_round_r) and holds team ids.
    Phase 2 consumes the raw arrays, not just the marginals, because scoring a
    pool requires the joint outcome of a whole bracket, not per-team averages.
    """

    bracket: Bracket
    winners: list[np.ndarray]
    play_in_winners: np.ndarray
    n_sims: int

    def summary(self) -> pd.DataFrame:
        b = self.bracket
        n = b.n_teams
        rows = {lab: np.zeros(n) for lab in REACH_LABELS}
        for r, lab in enumerate(REACH_LABELS):
            counts = np.bincount(self.winners[r].ravel(), minlength=n)
            rows[lab] = counts / self.n_sims
        df = pd.DataFrame(rows)
        df.insert(0, "team", [b.field.loc[b.field["team_key"] == t, "team"].iloc[0] for t in b.teams])
        df.insert(1, "seed", b._seed_arr)
        df.insert(2, "region", b._region_arr)
        return df.sort_values("CHAMP", ascending=False).reset_index(drop=True)


def simulate(
    bracket: Bracket, n_sims: int = 10000, random_seed: int = 42
) -> SimResult:
    """Run `n_sims` tournaments. Every game is a Bernoulli draw on P."""
    if bracket.P is None:
        raise BracketError("call attach_probabilities(bracket, model) first")
    rng = np.random.default_rng(random_seed)
    P = bracket.P

    # --- First Four -----------------------------------------------------
    n_pi = len(bracket.play_in)
    if n_pi:
        a = np.array([p[0] for p in bracket.play_in])
        b = np.array([p[1] for p in bracket.play_in])
        p = P[a, b][None, :]
        draw = rng.random((n_sims, n_pi))
        pi_winners = np.where(draw < p, a[None, :], b[None, :])
    else:
        pi_winners = np.zeros((n_sims, 0), dtype=int)

    # --- seed the 64 R64 slots -----------------------------------------
    slots = np.empty((n_sims, 64), dtype=int)
    for s, entry in enumerate(bracket.slots):
        if isinstance(entry, tuple) and entry[0] == "PLAYIN":
            slots[:, s] = pi_winners[:, entry[1]]
        else:
            slots[:, s] = entry

    # --- six rounds, all simulations advancing together ------------------
    winners: list[np.ndarray] = []
    cur = slots
    while cur.shape[1] > 1:
        a = cur[:, 0::2]
        b = cur[:, 1::2]
        p = P[a, b]
        w = np.where(rng.random(a.shape) < p, a, b)
        winners.append(w)
        cur = w

    return SimResult(bracket=bracket, winners=winners, play_in_winners=pi_winners, n_sims=n_sims)


def chalk_bracket(bracket: Bracket) -> list[np.ndarray]:
    """The 'most likely' bracket: pick the favourite in every game.

    Returned in the same shape as SimResult.winners (one array per round) so it
    can be scored by exactly the same code.
    """
    if bracket.P is None:
        raise BracketError("call attach_probabilities(bracket, model) first")
    P = bracket.P

    n_pi = len(bracket.play_in)
    pi_winners = np.zeros((1, n_pi), dtype=int)
    for k, (a, b) in enumerate(bracket.play_in):
        pi_winners[0, k] = a if P[a, b] >= 0.5 else b

    slots = np.empty((1, 64), dtype=int)
    for s, entry in enumerate(bracket.slots):
        if isinstance(entry, tuple) and entry[0] == "PLAYIN":
            slots[:, s] = pi_winners[:, entry[1]]
        else:
            slots[:, s] = entry

    out = []
    cur = slots
    while cur.shape[1] > 1:
        a, b = cur[:, 0::2], cur[:, 1::2]
        w = np.where(P[a, b] >= 0.5, a, b)
        out.append(w)
        cur = w
    return out


def sample_brackets(
    bracket: Bracket, n: int, random_seed: int = 0
) -> list[np.ndarray]:
    """n brackets sampled from the model's own probabilities (for Phase 2)."""
    res = simulate(bracket, n_sims=n, random_seed=random_seed)
    return res.winners


def actual_results(season: int, bracket: Bracket) -> list[np.ndarray] | None:
    """The real outcome of `season`, shaped like SimResult.winners.

    Used to backtest: score the model's bracket against what actually happened.
    Returns None if the season's games are not all present.
    """
    n = _ncaa_games(season)
    idx_of = {t: i for i, t in enumerate(bracket.teams)}

    label_to_round = {
        "1st Round": 0,
        "2nd Round": 1,
        "Sweet 16": 2,
        "Elite 8": 3,
        "Final Four": 4,
        "National Championship": 5,
    }
    expected = [32, 16, 8, 4, 2, 1]
    by_round: dict[int, list[int]] = {r: [] for r in range(6)}

    for _, g in n.iterrows():
        r = label_to_round.get(g["round_label"])
        if r is None:
            continue
        win_name = g["home_team"] if g["home_points"] > g["away_points"] else g["away_team"]
        key = names.canonical(win_name)
        if key not in idx_of:
            return None
        by_round[r].append(idx_of[key])

    out = []
    for r in range(6):
        if len(by_round[r]) != expected[r]:
            return None
        out.append(np.array(by_round[r], dtype=int)[None, :])
    return out


def save_results(res: SimResult, cfg: Config, tag: str = "") -> dict:
    """Persist the summary and the raw draws for Phase 2."""
    suffix = f"_{tag}" if tag else ""
    summary_path = PROCESSED_DIR / f"sim_summary_{cfg.season_predict}{suffix}.csv"
    raw_path = PROCESSED_DIR / f"sim_winners_{cfg.season_predict}{suffix}.npz"
    res.summary().to_csv(summary_path, index=False)
    np.savez_compressed(
        raw_path,
        **{f"round_{i}": w for i, w in enumerate(res.winners)},
        play_in=res.play_in_winners,
        teams=np.array(res.bracket.teams, dtype=object),
    )
    print(f"[bracket] wrote {summary_path.name} and {raw_path.name}")
    return {"summary": summary_path, "raw": raw_path}
