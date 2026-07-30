"""Shared fixtures.

The expensive objects (assembled tables, a trained model, a bracket with its
probability matrix) are built ONCE per session and shared, because every one of
them takes seconds and none of the tests mutate them.

Nothing here touches the network. Everything reads data/raw/, which is already
cached, and an autouse fixture fails the whole session if a live API call
happens -- the budget is 1,000 calls a month and a test suite that quietly
spends it would be worse than no test suite.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import analysis, bracket as bracket_mod, cbbd_client as api  # noqa: E402
from src import model as model_mod  # noqa: E402
from src.config import load_config  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _no_live_api_calls():
    """The suite must run entirely from cache."""
    api.reset_counters()
    yield
    spent = api.report_calls()["live_calls"]
    assert spent == 0, (
        f"the test suite made {spent} live API call(s). Tests must run from "
        "data/raw/; a suite that spends the monthly budget cannot be run freely."
    )


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def ctx():
    """Assembled games / team-seasons / wide diff table."""
    return analysis.load_context()


@pytest.fixture(scope="session")
def trained(ctx):
    return model_mod.train(
        ctx.diff_table, ctx.cfg, ctx.team_seasons, verbose=False
    )


@pytest.fixture(scope="session")
def field(cfg):
    return bracket_mod.load_field(cfg.field_path, cfg.season_predict)


@pytest.fixture(scope="session")
def bracket(field, cfg, trained):
    """The real bracket for season_predict, with P filled in."""
    br = bracket_mod.build_bracket(
        field, final_four_pairing=bracket_mod.final_four_pairing_from_api(
            cfg.season_predict)
    )
    return bracket_mod.attach_probabilities(br, trained)


@pytest.fixture(scope="session")
def chalk(bracket):
    return bracket_mod.chalk_bracket(bracket)


@pytest.fixture(scope="session")
def ownership(cfg, field):
    from src import ownership as own_mod

    return own_mod.load_ownership(cfg, field)


BASE_CONFIG = """
seasons_train: [2015, 2016, 2017]
calibration_season: 2018
test_season: 2019
season_predict: 2022
features:
  stats:
    - rs_adj_off_rating
    - rs_adj_def_rating
  include_location: true
  mirror: true
  exclude_adjusted: false
na_strategy: impute
min_games: 10
model: logistic
calibration: platt
calibration_fit: tournament_oof
prob_clip: 0.01
n_simulations: 10000
random_seed: 42
pool:
  size: 100
  payout: winner_take_all
  top_n:
    n: 3
    split: [0.6, 0.3, 0.1]
  scoring: {R64: 10, R32: 20, S16: 40, E8: 80, F4: 160, CHAMP: 320}
  upset_bonus: {enabled: false, factor: 1.0}
  n_field_sims: 2000
  n_candidates: 300
ownership_source: proxy
ownership_tilt: 0.35
ownership_csv: data/inputs/ownership_2026.csv
field_csv: data/inputs/field_2026.csv
"""


@pytest.fixture
def write_config(tmp_path):
    """Write a config.yaml with `edits` applied, and return its path.

    `edits` takes dotted keys, e.g. write_config(**{"features.stats": [...]}),
    so a test can change exactly one thing and leave a valid document around it.
    `_delete` takes a list of dotted keys to remove, which is how the
    "required key missing" paths get exercised.

    Deletion is a separate argument rather than a sentinel value because pytest
    imports conftest as its own module: a sentinel compared with `is` across
    that boundary is not the same object, and it ends up serialized into the
    YAML instead of removing the key.
    """
    import yaml

    def _write(_delete=(), **edits):
        doc = yaml.safe_load(BASE_CONFIG)

        def walk(dotted):
            node, parts = doc, dotted.split(".")
            for p in parts[:-1]:
                node = node[p]
            return node, parts[-1]

        for dotted, value in edits.items():
            node, leaf = walk(dotted)
            node[leaf] = value
        for dotted in _delete:
            node, leaf = walk(dotted)
            node.pop(leaf, None)

        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(doc), encoding="utf-8")
        return path

    return _write
