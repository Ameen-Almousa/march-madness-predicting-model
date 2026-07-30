"""Team-name normalization.

Three data sources disagree about team names: CBBD says "Connecticut", ESPN
says "UConn", and your hand-typed field.csv might say either. Silently failing
to join those is the single most likely way to get a quietly wrong bracket, so
this module normalizes aggressively and *warns loudly* about anything it
cannot match rather than dropping it.

Canonical form is whatever CBBD calls the team, because CBBD is the source of
the stats that drive the model.

Usage:
    from src import names
    names.canonical("St. Peter's")        -> "Saint Peters"
    names.reconcile(mine, cbbd, "field")  -> (mapping, unmatched_left, unmatched_right)
"""

from __future__ import annotations

import re
import unicodedata
import warnings
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .config import INPUTS_DIR

ALIAS_PATH = INPUTS_DIR / "aliases.csv"

# Applied to the *normalized* key, so write both sides lowercase and spaceless-ish.
# These are the abbreviation-style collisions that simple string cleanup cannot
# fix, because the two names share no common form.
_BUILTIN_ALIASES: dict[str, str] = {
    "uconn": "connecticut",
    "ole miss": "mississippi",
    "unc": "north carolina",
    "pitt": "pittsburgh",
    "usc": "southern california",
    "smu": "southern methodist",
    "lsu": "louisiana state",
    "tcu": "texas christian",
    "vcu": "virginia commonwealth",
    "byu": "brigham young",
    "ucf": "central florida",
    "utep": "texas el paso",
    "utsa": "texas san antonio",
    "unlv": "nevada las vegas",
    "uab": "alabama birmingham",
    "umbc": "maryland baltimore county",
    "uic": "illinois chicago",
    "umass": "massachusetts",
    "ucsb": "california santa barbara",
    "uncw": "north carolina wilmington",
    "unc wilmington": "north carolina wilmington",
    "unc greensboro": "north carolina greensboro",
    "unc asheville": "north carolina asheville",
    "miami": "miami fl",
    "miami florida": "miami fl",
    "miami hurricanes": "miami fl",
    "miami ohio": "miami oh",
    "miami redhawks": "miami oh",
    "st johns": "saint johns",
    "st peters": "saint peters",
    "st marys": "saint marys",
    "st marys ca": "saint marys",
    "saint marys ca": "saint marys",
    "st bonaventure": "saint bonaventure",
    "st josephs": "saint josephs",
    "st louis": "saint louis",
    "st thomas": "saint thomas",
    "st francis": "saint francis",
    "mt st marys": "mount saint marys",
    "mount st marys": "mount saint marys",
    "loyola chicago": "loyola chicago",
    "loyola il": "loyola chicago",
    "loyola marymount": "loyola marymount",
    "csu fullerton": "cal state fullerton",
    "csu northridge": "cal state northridge",
    "cal st fullerton": "cal state fullerton",
    "cal baptist": "california baptist",
    "n c state": "north carolina state",
    "nc state": "north carolina state",
    "nc central": "north carolina central",
    "nc at": "north carolina at",
    "north carolina a t": "north carolina at",
    "texas a m": "texas am",
    "texas a m corpus christi": "texas am corpus christi",
    "am corpus christi": "texas am corpus christi",
    "florida a m": "florida am",
    "prairie view a m": "prairie view am",
    "alabama a m": "alabama am",
    "grambling st": "grambling state",
    "ualr": "arkansas little rock",
    "little rock": "arkansas little rock",
    "detroit": "detroit mercy",
    "penn": "pennsylvania",
    "southern miss": "southern mississippi",
    "middle tennessee state": "middle tennessee",
    "central connecticut state": "central connecticut",
    "fdu": "fairleigh dickinson",
    "fgcu": "florida gulf coast",
    "fiu": "florida international",
    "etsu": "east tennessee state",
    "siue": "siu edwardsville",
    "southeast missouri state": "southeast missouri",
    "arkansas pine bluff": "arkansas pine bluff",
    "queens": "queens nc",
    "sam houston state": "sam houston",
    "seattle": "seattle u",
}

# NOTE: do NOT strip trailing "College"/"University". Several D-I schools are
# distinguished by exactly that word -- Boston College vs Boston University,
# St. Francis College vs St. Francis University -- so stripping it collapses two
# real teams into one key. That bug silently gave both schools the same ratings
# before it was caught. Any genuine suffix mismatch belongs in aliases.csv.


def _strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)
    )


@lru_cache(maxsize=1)
def _load_alias_file() -> dict[str, str]:
    """User-editable aliases from data/inputs/aliases.csv (raw_name,canonical_name).

    File entries win over the built-ins, so you can always override behaviour
    without touching this module.
    """
    if not ALIAS_PATH.exists():
        return {}
    # comment='#' so the file can carry inline documentation for the user.
    df = pd.read_csv(ALIAS_PATH, comment="#", skip_blank_lines=True)
    cols = {c.lower().strip(): c for c in df.columns}
    if "raw_name" not in cols or "canonical_name" not in cols:
        warnings.warn(
            f"{ALIAS_PATH} must have columns 'raw_name,canonical_name' -- ignoring it."
        )
        return {}
    out = {}
    for _, row in df.iterrows():
        raw = _basic_clean(str(row[cols["raw_name"]]))
        canon = _basic_clean(str(row[cols["canonical_name"]]))
        if raw and canon:
            out[raw] = canon
    return out


def _basic_clean(name: str) -> str:
    """Lowercase, de-accent, drop punctuation, collapse whitespace, expand St."""
    if name is None:
        return ""
    s = _strip_accents(str(name)).lower().strip()
    # "St" is ambiguous and position decides it:
    #   trailing  -> State  ("Grambling St.", "Iowa St")
    #   otherwise -> Saint  ("St. Peter's", "Mount St. Mary's")
    # Order matters: resolve the trailing case before the general one.
    s = re.sub(r"\bst\.?\s*$", " state", s)
    s = re.sub(r"\bst\.\s*", "saint ", s)
    # Single-letter ampersand pairs collapse: "A&M" -> "am", "A&T" -> "at".
    # Any other "&" becomes " and ".
    s = re.sub(r"\b([a-z])\s*&\s*([a-z])\b", r"\1\2", s)
    s = s.replace("&", " and ")
    # Apostrophes are DELETED, not spaced: "St. John's" -> "saint johns",
    # never "saint john s". Everything else becomes a space.
    s = re.sub(r"['‘’ʼ`]", "", s)
    s = re.sub(r"[^\w\s]", " ", s)  # remaining punctuation -> space
    s = re.sub(r"\s+", " ", s).strip()
    return s


@lru_cache(maxsize=4096)
def canonical(name: str) -> str:
    """Return the canonical key for a team name.

    Idempotent and safe to call on already-canonical names.
    """
    key = _basic_clean(name)
    if not key:
        return ""
    # File aliases take priority over built-ins.
    file_aliases = _load_alias_file()
    for _ in range(3):  # follow short alias chains, guard against cycles
        if key in file_aliases:
            new = file_aliases[key]
        elif key in _BUILTIN_ALIASES:
            new = _BUILTIN_ALIASES[key]
        else:
            break
        if new == key:
            break
        key = new
    return key


def canonical_series(s: pd.Series) -> pd.Series:
    """Vectorized `canonical` for a pandas Series."""
    return s.astype("string").fillna("").map(canonical)


def reconcile(
    left: list[str],
    right: list[str],
    label: str = "",
    warn: bool = True,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Match two name lists through their canonical forms.

    Returns (mapping left_name -> right_name, unmatched_left, unmatched_right).

    Never drops anything silently: unmatched names on BOTH sides are returned
    and, by default, warned about with the actual names printed so you can add
    them to data/inputs/aliases.csv.
    """
    right_by_key: dict[str, str] = {}
    for r in right:
        right_by_key.setdefault(canonical(r), r)

    mapping: dict[str, str] = {}
    unmatched_left: list[str] = []
    for l in left:
        k = canonical(l)
        if k in right_by_key:
            mapping[l] = right_by_key[k]
        else:
            unmatched_left.append(l)

    matched_keys = {canonical(v) for v in mapping.values()}
    unmatched_right = [r for r in right if canonical(r) not in matched_keys]

    if warn and unmatched_left:
        tag = f" [{label}]" if label else ""
        warnings.warn(
            f"\nNAME MISMATCH{tag}: {len(unmatched_left)} name(s) had no counterpart.\n"
            f"  unmatched: {sorted(unmatched_left)}\n"
            f"  Fix by adding rows to {ALIAS_PATH} (raw_name,canonical_name).\n"
            f"  Nearest available candidates were NOT guessed -- nothing was dropped "
            f"silently, but these teams will be missing downstream.",
            stacklevel=2,
        )
    return mapping, unmatched_left, unmatched_right


def clear_cache() -> None:
    """Call after editing aliases.csv so changes take effect in a live session."""
    _load_alias_file.cache_clear()
    canonical.cache_clear()
