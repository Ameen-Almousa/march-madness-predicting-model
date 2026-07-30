"""Team-name normalization.

Three sources disagree about team names, and the failure mode is silent: an
unmatched name means a team quietly drops out of the field, or -- worse -- two
different schools collapse onto one key and share ratings. Both have happened.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src import names


@pytest.mark.parametrize(
    "raw,expected_suffix",
    [("Grambling St.", "state"), ("Iowa St", "state"), ("Michigan State", "state")],
)
def test_trailing_st_means_state(raw, expected_suffix):
    assert names.canonical(raw).endswith(expected_suffix)


@pytest.mark.parametrize("raw", ["St. John's", "St. Peter's", "Mount St. Mary's"])
def test_leading_st_means_saint(raw):
    assert names.canonical(raw).startswith("saint") or "saint" in names.canonical(raw)


def test_st_is_resolved_by_position_not_globally():
    """The same token means different things at each end of the name."""
    assert names.canonical("St. John's") == "saint johns"
    assert names.canonical("Grambling St.") == "grambling state"


def test_college_and_university_are_not_stripped():
    """Boston College and Boston University are different schools. Collapsing
    them gave both the same ratings until a collision guard caught it."""
    bc, bu = names.canonical("Boston College"), names.canonical("Boston University")
    assert bc != bu, f"Boston College and Boston University both map to {bc!r}"


def test_apostrophes_are_deleted_not_spaced():
    """'St. John's' must not become 'saint john s'."""
    assert names.canonical("St. John's") == "saint johns"
    assert " s" not in names.canonical("Saint Mary's")


def test_single_letter_ampersand_pairs_collapse():
    assert names.canonical("Texas A&M") == names.canonical("Texas AM")
    assert names.canonical("Prairie View A&M") == names.canonical("Prairie View AM")


def test_accents_are_stripped():
    assert names.canonical("Hawai'i") == names.canonical("Hawaii")


def test_canonical_is_idempotent():
    """Called twice on the same name it must not drift -- half this codebase
    canonicalizes defensively and may do so more than once."""
    for raw in ["UConn", "St. John's", "Grambling St.", "Texas A&M", "Hawai'i",
                "Boston College", "North Carolina State"]:
        once = names.canonical(raw)
        assert names.canonical(once) == once, f"{raw!r} -> {once!r} is not stable"


def test_empty_and_none_are_safe():
    assert names.canonical("") == ""
    assert names.canonical(None) == ""


def test_known_alias_resolves():
    """The canonical example: CBBD says Connecticut, ESPN says UConn."""
    assert names.canonical("UConn") == names.canonical("Connecticut")


def test_canonical_series_matches_scalar():
    raw = ["UConn", "St. John's", "Grambling St.", None]
    out = names.canonical_series(pd.Series(raw)).tolist()
    assert out == [names.canonical(r) for r in raw]


def test_reconcile_reports_unmatched_rather_than_dropping(recwarn):
    """A silent drop loses a team from the bracket; reconcile must say so."""
    left = ["duke", "a nonexistent school"]
    right = ["duke", "florida"]
    matched, unmatched_left, unmatched_right = names.reconcile(
        left, right, label="test", warn=True
    )
    assert "duke" in matched
    assert "a nonexistent school" in unmatched_left
    assert "florida" in unmatched_right
    assert any("nonexistent" in str(w.message) for w in recwarn), \
        "the unmatched name itself must appear in the warning"


def test_no_two_distinct_field_teams_share_a_key(field):
    """The collision guard, applied to the real field."""
    keys = field["team_key"].tolist()
    assert len(keys) == len(set(keys)), "two field teams canonicalize to one key"
