"""Loads and validates config.yaml.

The whole project reads its settings from one YAML file so that experiments
(especially feature-set experiments) never require a code edit. This module
turns that YAML into typed dataclasses and fails loudly, with the offending
key named, when something is wrong -- a bad config should blow up at load
time, not produce a silently wrong model three steps later.

Usage:
    from src.config import load_config
    cfg = load_config()               # finds config.yaml at the project root
    cfg.features.stats                # -> list[str]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Project root == parent of src/. Everything else is resolved relative to this
# so notebooks work regardless of the directory they were launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INPUTS_DIR = PROJECT_ROOT / "data" / "inputs"

ROUNDS = ["R64", "R32", "S16", "E8", "F4", "CHAMP"]
# Ownership uses "reached round X" semantics, so its labels are shifted one
# step relative to the scoring rounds above: everybody reaches R64, and CHAMP
# means "won the title" rather than "played in the title game". NCG fills the
# gap between F4 and CHAMP.
OWNERSHIP_ROUNDS = ["R32", "S16", "E8", "F4", "NCG", "CHAMP"]


class ConfigError(ValueError):
    """Raised when config.yaml is malformed. Message names the bad key."""


def _require(d: dict, key: str, ctx: str = "") -> Any:
    where = f"{ctx}.{key}" if ctx else key
    if key not in d:
        raise ConfigError(f"config.yaml is missing required key: '{where}'")
    return d[key]


def _check_choice(value: Any, allowed: list, where: str) -> Any:
    if value not in allowed:
        raise ConfigError(
            f"config.yaml '{where}' must be one of {allowed}, got {value!r}"
        )
    return value


@dataclass
class FeatureConfig:
    stats: list[str]
    include_location: bool = True
    mirror: bool = True
    exclude_adjusted: bool = False

    # Both the leaky CBBD ratings (adj_*) and our leak-free ones (rs_adj_*) are
    # "adjusted efficiency" for the purposes of exclude_adjusted. Matching only
    # the "adj_" prefix would silently turn the flag into a no-op for a config
    # using rs_adj_*, which is exactly the kind of quiet failure this codebase
    # otherwise refuses to allow.
    _ADJUSTED_PREFIXES = ("adj_", "rs_adj_")

    def active_stats(self) -> list[str]:
        """The stat list actually used, honouring exclude_adjusted."""
        if self.exclude_adjusted:
            return [
                s for s in self.stats if not s.startswith(self._ADJUSTED_PREFIXES)
            ]
        return list(self.stats)


@dataclass
class UpsetBonusConfig:
    enabled: bool = False
    factor: float = 1.0


@dataclass
class PoolConfig:
    size: int
    payout: str
    scoring: dict[str, float]
    top_n_n: int = 3
    top_n_split: list[float] = field(default_factory=lambda: [0.6, 0.3, 0.1])
    upset_bonus: UpsetBonusConfig = field(default_factory=UpsetBonusConfig)
    n_field_sims: int = 2000
    n_candidates: int = 300


@dataclass
class Config:
    seasons_train: list[int]
    calibration_season: int
    test_season: int
    season_predict: int
    features: FeatureConfig
    na_strategy: str
    min_games: int
    model: str
    calibration: str
    calibration_fit: str
    prob_clip: float
    n_simulations: int
    random_seed: int
    pool: PoolConfig
    ownership_source: str
    ownership_tilt: float
    ownership_csv: str
    field_csv: str

    # --- resolved paths -------------------------------------------------
    @property
    def field_path(self) -> Path:
        return PROJECT_ROOT / self.field_csv

    @property
    def ownership_path(self) -> Path:
        return PROJECT_ROOT / self.ownership_csv

    @property
    def all_seasons(self) -> list[int]:
        """Every season that must be present in the cache."""
        seasons = set(self.seasons_train) | {
            self.calibration_season,
            self.test_season,
            self.season_predict,
        }
        return sorted(seasons)


def load_config(path: str | Path | None = None) -> Config:
    """Read config.yaml, validate it, and return a typed Config.

    Raises ConfigError with the offending key named on any problem.
    """
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    if not path.exists():
        raise ConfigError(f"config.yaml not found at {path}")

    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} did not parse into a mapping")

    # --- seasons --------------------------------------------------------
    seasons_train = _require(raw, "seasons_train")
    if not isinstance(seasons_train, list) or not seasons_train:
        raise ConfigError("'seasons_train' must be a non-empty list of years")
    if not all(isinstance(s, int) for s in seasons_train):
        raise ConfigError("'seasons_train' must contain integers only")

    calibration_season = int(_require(raw, "calibration_season"))
    test_season = int(_require(raw, "test_season"))
    season_predict = int(_require(raw, "season_predict"))

    # The test season must never appear in training -- that would invalidate
    # every metric the project reports.
    if test_season in seasons_train:
        raise ConfigError(
            f"'test_season' ({test_season}) also appears in 'seasons_train'. "
            "The test season must be held out completely."
        )
    # Calibrating on the test season would leak just as badly.
    if calibration_season == test_season:
        raise ConfigError(
            "'calibration_season' must differ from 'test_season', otherwise the "
            "calibrator is fit on the data used to report metrics."
        )

    # --- features -------------------------------------------------------
    fraw = _require(raw, "features")
    stats = _require(fraw, "stats", "features")
    if not isinstance(stats, list) or not stats:
        raise ConfigError(
            "'features.stats' must be a non-empty list. If you commented every "
            "stat out, uncomment at least one."
        )
    dupes = {s for s in stats if stats.count(s) > 1}
    if dupes:
        raise ConfigError(f"'features.stats' contains duplicates: {sorted(dupes)}")

    features = FeatureConfig(
        stats=list(stats),
        include_location=bool(fraw.get("include_location", True)),
        mirror=bool(fraw.get("mirror", True)),
        exclude_adjusted=bool(fraw.get("exclude_adjusted", False)),
    )
    if not features.active_stats():
        raise ConfigError(
            "'features.exclude_adjusted' is true but every configured stat is an "
            "adj_* stat, leaving no features at all."
        )

    # --- data handling / model -----------------------------------------
    na_strategy = _check_choice(
        raw.get("na_strategy", "impute"), ["impute", "drop"], "na_strategy"
    )
    model = _check_choice(raw.get("model", "logistic"), ["logistic", "gbm"], "model")
    calibration = _check_choice(
        raw.get("calibration", "isotonic"), ["isotonic", "platt", "none"], "calibration"
    )
    calibration_fit = _check_choice(
        raw.get("calibration_fit", "tournament_oof"),
        ["tournament_oof", "holdout_season"],
        "calibration_fit",
    )
    # Under holdout_season the calibrator is fit on calibration_season's rows,
    # so that season must be genuinely held out. If it is also a training
    # season the calibrator sees in-sample predictions -- exactly where a
    # model's overconfidence is invisible -- and silently does nothing useful.
    # tournament_oof does not use calibration_season at all.
    if calibration_fit == "holdout_season" and calibration_season in seasons_train:
        raise ConfigError(
            f"'calibration_season' ({calibration_season}) is also in "
            "'seasons_train', so the calibrator would be fit on data the "
            "classifier already trained on. Remove it from 'seasons_train', "
            "pick a different calibration season, or use "
            "'calibration_fit: tournament_oof'."
        )

    prob_clip = float(raw.get("prob_clip", 0.01))
    if not 0.0 <= prob_clip < 0.5:
        raise ConfigError(f"'prob_clip' must be in [0, 0.5), got {prob_clip}")

    n_simulations = int(raw.get("n_simulations", 10000))
    if n_simulations < 100:
        raise ConfigError(f"'n_simulations' must be >= 100, got {n_simulations}")

    # --- pool -----------------------------------------------------------
    praw = _require(raw, "pool")
    size = int(_require(praw, "size", "pool"))
    if size < 2:
        raise ConfigError(f"'pool.size' must be >= 2, got {size}")

    payout = _check_choice(
        _require(praw, "payout", "pool"), ["winner_take_all", "top_n"], "pool.payout"
    )

    scoring = _require(praw, "scoring", "pool")
    missing = [r for r in ROUNDS if r not in scoring]
    if missing:
        raise ConfigError(f"'pool.scoring' is missing rounds: {missing}")
    scoring = {r: float(scoring[r]) for r in ROUNDS}

    top_n_raw = praw.get("top_n", {}) or {}
    top_n_n = int(top_n_raw.get("n", 3))
    top_n_split = [float(x) for x in top_n_raw.get("split", [0.6, 0.3, 0.1])]
    if payout == "top_n":
        if len(top_n_split) != top_n_n:
            raise ConfigError(
                f"'pool.top_n.split' has {len(top_n_split)} entries but "
                f"'pool.top_n.n' is {top_n_n}; they must match."
            )
        if abs(sum(top_n_split) - 1.0) > 1e-6:
            raise ConfigError(
                f"'pool.top_n.split' must sum to 1.0, got {sum(top_n_split):.6f}"
            )
        if top_n_n >= size:
            raise ConfigError(
                f"'pool.top_n.n' ({top_n_n}) must be smaller than 'pool.size' ({size})"
            )

    ub_raw = praw.get("upset_bonus", {}) or {}
    upset_bonus = UpsetBonusConfig(
        enabled=bool(ub_raw.get("enabled", False)),
        factor=float(ub_raw.get("factor", 1.0)),
    )

    pool = PoolConfig(
        size=size,
        payout=payout,
        scoring=scoring,
        top_n_n=top_n_n,
        top_n_split=top_n_split,
        upset_bonus=upset_bonus,
        n_field_sims=int(praw.get("n_field_sims", 2000)),
        n_candidates=int(praw.get("n_candidates", 300)),
    )

    # --- ownership ------------------------------------------------------
    ownership_tilt = float(raw.get("ownership_tilt", 0.35))
    if not 0.0 <= ownership_tilt <= 2.0:
        raise ConfigError(
            f"'ownership_tilt' must be in [0, 2], got {ownership_tilt}. "
            "0 disables the poll signal (seed-only proxy); values much above 1 "
            "make the public an implausibly sharp forecaster."
        )

    ownership_source = _check_choice(
        raw.get("ownership_source", "proxy"),
        ["proxy", "espn", "csv"],
        "ownership_source",
    )

    cfg = Config(
        seasons_train=[int(s) for s in seasons_train],
        calibration_season=calibration_season,
        test_season=test_season,
        season_predict=season_predict,
        features=features,
        na_strategy=na_strategy,
        min_games=int(raw.get("min_games", 10)),
        model=model,
        calibration=calibration,
        calibration_fit=calibration_fit,
        prob_clip=prob_clip,
        n_simulations=n_simulations,
        random_seed=int(raw.get("random_seed", 42)),
        pool=pool,
        ownership_source=ownership_source,
        ownership_tilt=ownership_tilt,
        ownership_csv=raw.get("ownership_csv", "data/inputs/ownership_2026.csv"),
        field_csv=raw.get("field_csv", "data/inputs/field_2026.csv"),
    )

    for d in (RAW_DIR, PROCESSED_DIR, INPUTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    return cfg
