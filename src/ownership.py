"""Public pick distribution (ownership) -- the input that makes Phase 2 possible.

Ownership is what the FIELD picks, which is a completely different question from
what is likely to happen. CBBD has no ownership data, so everything routes
through one CSV contract:

    team,round,pick_pct
    Houston,R32,96.2

SEMANTICS: pick_pct is the percentage of entries that have `team` REACHING
`round`. Rounds are R32, S16, E8, F4, NCG, CHAMP, where CHAMP means "wins the
title" and NCG means "plays in the title game". That is one label per round of
games. ESPN's Who Picked Whom publishes exactly these columns.

Three sources, one interface:
    proxy -- estimate ownership from seed alone, using historical chalk
             patterns. Works in the off-season with no live data, which is what
             makes the whole Phase 2 pipeline runnable today.
    espn  -- scrape ESPN's Who Picked Whom. Only live during March.
    csv   -- your own file, dropped in from ESPN, Yahoo, or anywhere else.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import cbbd_client as api
from . import names
from .config import INPUTS_DIR, OWNERSHIP_ROUNDS, Config

# How much weight first-place votes get relative to normalized poll points when
# scoring public attention. Points saturate near the top of the poll, so without
# this the consensus favourite is indistinguishable from the fourth 1-seed.
_FPV_WEIGHT = 0.6

# Number of teams that actually reach each round. Used to normalize the proxy:
# summed across the field, "reached the Final Four" must total 4 teams' worth of
# picks (400%), not whatever the raw seed curve happens to produce.
TEAMS_REACHING = {"R32": 32, "S16": 16, "E8": 8, "F4": 4, "NCG": 2, "CHAMP": 1}

# Historical-ish public pick rates by seed, in percent. The shape is what
# matters: heavy chalk on 1-2 seeds, a steep drop after, and a long thin tail.
# These are normalized per round before use, so only the relative pattern counts.
_SEED_CURVE: dict[int, dict[str, float]] = {
    1:  {"R32": 97.0, "S16": 87.0, "E8": 70.0, "F4": 50.0, "NCG": 33.0, "CHAMP": 20.0},
    2:  {"R32": 93.0, "S16": 75.0, "E8": 48.0, "F4": 25.0, "NCG": 13.0, "CHAMP": 7.0},
    3:  {"R32": 88.0, "S16": 62.0, "E8": 32.0, "F4": 14.0, "NCG": 6.0,  "CHAMP": 3.0},
    4:  {"R32": 82.0, "S16": 50.0, "E8": 20.0, "F4": 8.0,  "NCG": 3.0,  "CHAMP": 1.5},
    5:  {"R32": 68.0, "S16": 33.0, "E8": 12.0, "F4": 4.0,  "NCG": 1.5,  "CHAMP": 0.7},
    6:  {"R32": 65.0, "S16": 28.0, "E8": 9.0,  "F4": 3.0,  "NCG": 1.0,  "CHAMP": 0.4},
    7:  {"R32": 58.0, "S16": 20.0, "E8": 6.0,  "F4": 2.0,  "NCG": 0.6,  "CHAMP": 0.25},
    8:  {"R32": 48.0, "S16": 10.0, "E8": 3.0,  "F4": 1.0,  "NCG": 0.3,  "CHAMP": 0.12},
    9:  {"R32": 52.0, "S16": 9.0,  "E8": 2.5,  "F4": 0.8,  "NCG": 0.25, "CHAMP": 0.10},
    10: {"R32": 42.0, "S16": 12.0, "E8": 3.0,  "F4": 0.8,  "NCG": 0.20, "CHAMP": 0.08},
    11: {"R32": 35.0, "S16": 11.0, "E8": 3.0,  "F4": 0.9,  "NCG": 0.20, "CHAMP": 0.08},
    12: {"R32": 32.0, "S16": 9.0,  "E8": 2.0,  "F4": 0.5,  "NCG": 0.10, "CHAMP": 0.04},
    13: {"R32": 18.0, "S16": 4.0,  "E8": 0.8,  "F4": 0.2,  "NCG": 0.05, "CHAMP": 0.02},
    14: {"R32": 12.0, "S16": 2.0,  "E8": 0.4,  "F4": 0.1,  "NCG": 0.03, "CHAMP": 0.01},
    15: {"R32": 7.0,  "S16": 1.0,  "E8": 0.2,  "F4": 0.05, "NCG": 0.01, "CHAMP": 0.005},
    16: {"R32": 3.0,  "S16": 0.4,  "E8": 0.1,  "F4": 0.02, "NCG": 0.005, "CHAMP": 0.002},
}


class OwnershipError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
def public_attention(season: int, field: pd.DataFrame) -> pd.Series | None:
    """Per-team public-attention score from the final regular-season AP poll.

    WHY A POLL AND NOT OUR OWN RATINGS. Leverage is (true odds - public pick
    share). If the public share were derived from our model's odds, leverage
    would collapse into a deterministic function of those odds and the entire
    Phase 2 edge would be an artifact of whatever transform we chose. The
    attention signal has to be independent of the model, and the AP poll is:
    for 2026 it ranks Duke > Arizona > Michigan > Florida while the model ranks
    Duke > Michigan > Arizona > Florida.

    Two components, because poll POINTS saturate at the top -- Duke's 1418 and
    Florida's 1221 are only 1.16x apart, which cannot explain why one gets
    picked to win the title several times more often. First-place votes are the
    consensus-favourite signal (Duke 50, Arizona 7, Michigan 0, Florida 0), and
    that is precisely the question a champion pick asks.

    Returns a z-scored Series indexed by team_key, or None if the season has no
    usable poll (the caller then falls back to seed-only).
    """
    try:
        rk = api.get_rankings(season)
    except Exception as e:  # network, auth, or an absent poll
        print(f"[ownership] no rankings available ({e}); proxy falls back to seed only")
        return None
    if rk.empty or "season_type" not in rk.columns:
        return None

    reg = rk[rk["season_type"] == "regular"]
    ap = reg[reg["poll_type"].astype(str).str.contains("AP", case=False, na=False)]
    if ap.empty:
        ap = reg
    if ap.empty:
        return None
    ap = ap[ap["week"] == ap["week"].max()]

    keys = names.canonical_series(ap["team"])
    pts = pd.Series(pd.to_numeric(ap["points"], errors="coerce").fillna(0.0).to_numpy(),
                    index=keys).groupby(level=0).max()
    fpv = pd.Series(pd.to_numeric(ap.get("first_place_votes", 0), errors="coerce")
                    .fillna(0.0).to_numpy(), index=keys).groupby(level=0).max()

    fk = field["team_key"]
    p = fk.map(pts).fillna(0.0).to_numpy(dtype=float)
    f = fk.map(fpv).fillna(0.0).to_numpy(dtype=float)
    if p.max() <= 0:
        return None
    raw = p / p.max() + _FPV_WEIGHT * (f / f.sum() if f.sum() > 0 else f)

    sd = raw.std(ddof=0)
    z = (raw - raw.mean()) / sd if sd > 0 else np.zeros_like(raw)
    return pd.Series(z, index=fk.to_numpy())


# Ceiling on any single pick share. Not 100: a team at exactly 100% would mean
# no entry anywhere picked its opponent, and real pools always have a couple of
# percent on even a 16-seed. It also keeps the conditional-survival odds that
# pool._ownership_weights derives from these numbers finite and sane.
_MAX_PICK_PCT = 99.5


def _renormalize_capped(df: pd.DataFrame, iters: int = 25) -> pd.DataFrame:
    """Scale each round to its correct total while respecting the pick cap.

    A plain rescale can push a heavily-picked 1-seed past 100%, which is
    meaningless -- no team is on more brackets than there are brackets.
    Alternating scale-then-clip converges on the closest feasible allocation.
    """
    for rnd, n_reaching in TEAMS_REACHING.items():
        m = (df["round"] == rnd).to_numpy()
        v = df.loc[m, "pick_pct"].to_numpy(dtype=float)
        target = 100.0 * n_reaching
        for _ in range(iters):
            total = v.sum()
            if total <= 0:
                break
            v = np.clip(v * (target / total), 0.0, _MAX_PICK_PCT)
            if abs(v.sum() - target) < 1e-6 or np.all(v >= _MAX_PICK_PCT - 1e-9):
                break
        df.loc[m, "pick_pct"] = v
    return df


def proxy_ownership(
    field: pd.DataFrame,
    attention: pd.Series | None = None,
    tilt: float = 0.0,
    normalize: bool = True,
) -> pd.DataFrame:
    """Estimate ownership from seed, optionally differentiated within seed lines.

    The seed curve alone makes every 1-seed identical, which is the proxy's worst
    flaw: in 2026 it gave Duke and Florida the same 15.0% title share against
    true odds of 24.5% and 7.4%. Real pools differentiate heavily inside a seed
    line, and `attention` (see public_attention) is what does it here.

    The tilt is applied to CONDITIONAL survival, not to the cumulative curve, so
    a single per-round nudge compounds across six rounds. That reproduces the
    shape real pools have -- R32 stays flat and near-universal for 1-seeds
    (everyone advances them past a 16), while champion picks spread widely.
    """
    z = None if attention is None else attention
    rows = []
    for _, r in field.iterrows():
        seed = int(r["seed"])
        curve = _SEED_CURVE.get(seed)
        if curve is None:
            raise OwnershipError(f"no proxy curve for seed {seed}")

        c = np.array([curve[x] for x in OWNERSHIP_ROUNDS], dtype=float) / 100.0
        if z is not None and tilt:
            zi = float(z.get(r["team_key"], 0.0)) if hasattr(z, "get") else 0.0
            prev = np.concatenate([[1.0], c[:-1]])
            q = np.clip(np.divide(c, prev, out=np.zeros_like(c), where=prev > 0),
                        1e-9, 1 - 1e-9)
            q = 1.0 / (1.0 + np.exp(-(np.log(q / (1 - q)) + tilt * zi)))
            c = np.cumprod(q)

        # Play-in teams are picked far less: half the field's entries do not
        # even know who won the First Four when they fill the bracket.
        if int(r.get("play_in_flag", 0)) == 1:
            c = c * 0.5
        for lab, v in zip(OWNERSHIP_ROUNDS, c):
            rows.append({"team": r["team"], "round": lab, "pick_pct": 100.0 * v})

    df = pd.DataFrame(rows)
    if normalize:
        df = _renormalize_capped(df)
    return df


def scrape_espn_ownership(year: int, timeout: int = 20) -> pd.DataFrame:
    """Scrape ESPN's Who Picked Whom page.

    UNVERIFIED OUT OF SEASON. ESPN takes this page down between tournaments
    (it 404s right now), and it is a JavaScript app whose numbers arrive from an
    internal JSON endpoint, so the exact shape cannot be confirmed until March.
    Written to the same CSV contract as the other sources and isolated here, so
    a failure costs you nothing but a fallback to `proxy`.
    """
    import json
    import re

    import requests
    from bs4 import BeautifulSoup

    url = f"https://fantasy.espn.com/games/tournament-challenge-bracket-{year}/whopickedwhom"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; march-madness-model/1.0)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    if resp.status_code != 200:
        raise OwnershipError(
            f"ESPN returned HTTP {resp.status_code} for {url}.\n"
            "This page is only live during the tournament (roughly mid-March to "
            "early April). Use ownership_source: proxy out of season, or drop in "
            "a CSV you exported yourself."
        )

    soup = BeautifulSoup(resp.text, "html.parser")

    # ESPN embeds the data as JSON in a <script> tag; the visible table is
    # rendered client-side. Try the JSON first, fall back to any real table.
    for script in soup.find_all("script"):
        txt = script.string or ""
        m = re.search(r"(\{.*?whoPickedWhom.*?\})\s*;?\s*$", txt, re.DOTALL | re.IGNORECASE)
        if m:
            try:
                blob = json.loads(m.group(1))
                return _parse_espn_json(blob)
            except (json.JSONDecodeError, KeyError):
                continue

    tables = pd.read_html(resp.text)
    if not tables:
        raise OwnershipError(
            "Could not find pick data on the ESPN page. Its markup has probably "
            "changed. Export the numbers by hand into a CSV (team,round,pick_pct) "
            "and set ownership_source: csv."
        )
    return _parse_espn_table(tables[0])


def _parse_espn_json(blob: dict) -> pd.DataFrame:
    """Best-effort mapping of ESPN's JSON into the standard contract."""
    rows = []
    label_map = {
        "round2": "R32", "round3": "S16", "round4": "E8",
        "round5": "F4", "round6": "NCG", "round7": "CHAMP",
        "r64": "R32", "r32": "S16", "s16": "E8", "e8": "F4",
        "f4": "NCG", "ncg": "CHAMP",
    }
    for entry in blob.get("teams", blob.get("whoPickedWhom", [])):
        team = entry.get("name") or entry.get("team")
        for k, v in entry.items():
            lab = label_map.get(str(k).lower())
            if lab and isinstance(v, (int, float)):
                rows.append({"team": team, "round": lab, "pick_pct": float(v)})
    if not rows:
        raise OwnershipError("ESPN JSON present but no recognizable round fields")
    return pd.DataFrame(rows)


def _parse_espn_table(tbl: pd.DataFrame) -> pd.DataFrame:
    """Map a wide ESPN HTML table (one column per round) into long form."""
    tbl = tbl.rename(columns={c: str(c).strip() for c in tbl.columns})
    team_col = next((c for c in tbl.columns if "team" in c.lower()), tbl.columns[0])
    label_map = {
        "2nd": "R32", "round of 32": "R32", "sweet": "S16", "elite": "E8",
        "final four": "F4", "championship": "NCG", "champion": "CHAMP",
    }
    rows = []
    for c in tbl.columns:
        if c == team_col:
            continue
        lab = next((v for k, v in label_map.items() if k in c.lower()), None)
        if not lab:
            continue
        for _, r in tbl.iterrows():
            val = pd.to_numeric(str(r[c]).replace("%", ""), errors="coerce")
            if pd.notna(val):
                rows.append({"team": r[team_col], "round": lab, "pick_pct": float(val)})
    if not rows:
        raise OwnershipError("no round columns recognized in the ESPN table")
    return pd.DataFrame(rows)


def load_csv_ownership(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise OwnershipError(
            f"ownership CSV not found: {path}\n"
            "Either set ownership_source: proxy, or create the file with columns "
            "team,round,pick_pct."
        )
    df = pd.read_csv(path, comment="#")
    need = {"team", "round", "pick_pct"}
    missing = need - set(c.lower() for c in df.columns)
    if missing:
        raise OwnershipError(f"{path} is missing column(s): {sorted(missing)}")
    df.columns = [c.lower() for c in df.columns]
    return df[["team", "round", "pick_pct"]]


# ---------------------------------------------------------------------------
# Normalization / validation
# ---------------------------------------------------------------------------
def _interpolate_ncg(wide: pd.DataFrame) -> pd.DataFrame:
    """Fill a missing NCG column geometrically between F4 and CHAMP.

    The spec's 5 labels leave a gap: with F4 and CHAMP but no NCG there is no
    ownership for the title game, which is the single highest-value game in the
    pool. Advancement decays roughly multiplicatively round to round, so the
    geometric mean of the neighbours is the natural fill.
    """
    if "NCG" in wide.columns and wide["NCG"].notna().any():
        return wide
    f4 = wide.get("F4")
    ch = wide.get("CHAMP")
    if f4 is None or ch is None:
        raise OwnershipError("cannot interpolate NCG without both F4 and CHAMP")
    wide["NCG"] = np.sqrt(f4.clip(lower=0) * ch.clip(lower=0))
    print("[ownership] NCG column absent -- interpolated as sqrt(F4 * CHAMP)")
    return wide


def normalize_ownership(
    raw: pd.DataFrame, field: pd.DataFrame, warn_unmatched: bool = True
) -> pd.DataFrame:
    """Canonicalize names, align to the field, fill NCG, and validate.

    Returns a wide frame indexed by team_key with one column per round, in
    percent. Teams in the field but missing from the ownership source get 0
    (nobody picked them), which is meaningful rather than missing.
    """
    df = raw.copy()
    df["team_key"] = names.canonical_series(df["team"])
    df["round"] = df["round"].astype(str).str.strip().str.upper()

    bad_rounds = sorted(set(df["round"]) - set(OWNERSHIP_ROUNDS))
    if bad_rounds:
        raise OwnershipError(
            f"unrecognized round label(s): {bad_rounds}. Expected {OWNERSHIP_ROUNDS}."
        )

    field_keys = field["team_key"].tolist()
    src_keys = df["team_key"].unique().tolist()
    _, unmatched_src, _ = names.reconcile(
        src_keys, field_keys, label="ownership vs field", warn=warn_unmatched
    )

    wide = df.pivot_table(
        index="team_key", columns="round", values="pick_pct", aggfunc="mean"
    )
    wide = _interpolate_ncg(wide)
    wide = wide.reindex(columns=OWNERSHIP_ROUNDS)

    missing_teams = [k for k in field_keys if k not in wide.index]
    if missing_teams and warn_unmatched:
        warnings.warn(
            f"\n{len(missing_teams)} field team(s) had no ownership data and were set "
            f"to 0%: {sorted(missing_teams)[:10]}"
            + (" ..." if len(missing_teams) > 10 else ""),
            stacklevel=2,
        )
    wide = wide.reindex(field_keys).fillna(0.0)

    # Advancement is cumulative: a team cannot be picked to reach the Elite 8
    # more often than to reach the Sweet 16. Sources occasionally violate this
    # by a rounding point; enforce it rather than let it corrupt the field sim.
    arr = wide[OWNERSHIP_ROUNDS].to_numpy(dtype=float)
    arr = np.minimum.accumulate(arr, axis=1)
    wide[OWNERSHIP_ROUNDS] = np.clip(arr, 0.0, 100.0)
    return wide


def load_ownership(
    cfg: Config, field: pd.DataFrame, source: str | None = None
) -> pd.DataFrame:
    """Load ownership from the configured source and normalize it."""
    source = source or cfg.ownership_source
    if source == "proxy":
        att = public_attention(cfg.season_predict, field) if cfg.ownership_tilt else None
        raw = proxy_ownership(field, attention=att, tilt=cfg.ownership_tilt)
    elif source == "espn":
        try:
            raw = scrape_espn_ownership(cfg.season_predict)
        except Exception as e:
            raise OwnershipError(
                f"ESPN scrape failed: {e}\nFall back with ownership_source: proxy."
            ) from e
    elif source == "csv":
        raw = load_csv_ownership(cfg.ownership_path)
    else:
        raise OwnershipError(f"unknown ownership_source {source!r}")
    return normalize_ownership(raw, field)


def save_ownership_csv(wide: pd.DataFrame, field: pd.DataFrame, path) -> Path:
    """Write a wide ownership frame back out in the long CSV contract."""
    path = Path(path)
    name_of = dict(zip(field["team_key"], field["team"]))
    rows = [
        {"team": name_of.get(k, k), "round": rnd, "pick_pct": round(float(v), 3)}
        for k, row in wide.iterrows()
        for rnd, v in row.items()
    ]
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"[ownership] wrote {path} ({len(df)} rows)")
    return path
