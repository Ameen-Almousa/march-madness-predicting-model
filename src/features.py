"""Matchup feature engineering.

Every feature is a DIFFERENCE between the two teams' season stats
(teamA_stat - teamB_stat), plus a signed location indicator. The target is
"did team A win".

Two design points worth understanding:

ANTISYMMETRY. A matchup model must satisfy P(A beats B) == 1 - P(B beats A).
Difference features give you that for free *if* the training data does not
prefer one orientation. Rather than randomizing which team is "A" (which
balances the target only on average and injects run-to-run variance), each game
is emitted TWICE, once in each orientation, with the location indicator negated.
Both copies always land in the same season, and splits are by season, so no
game ever straddles the train/test boundary. Set features.mirror=false in the
config to fall back to randomization.

LOCATION. Encoded from A's perspective as +1 home / 0 neutral / -1 away, a
single ordinal column. Under mirroring it negates cleanly, which a 3-way
categorical would not. Tournament predictions set it to 0.

The wide diff table is built once with EVERY registry stat, so selecting a
feature subset is just picking columns -- which is what makes
analysis.evaluate_feature_set() fast enough to loop over.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data as data_mod
from .config import PROCESSED_DIR, Config


class NaNPolicyError(ValueError):
    pass


@dataclass
class FeatureMatrix:
    """X/y plus the metadata needed to split by season and slice to tournament."""

    X: pd.DataFrame
    y: np.ndarray
    meta: pd.DataFrame

    def __len__(self) -> int:
        return len(self.X)

    def season_mask(self, seasons: list[int] | int) -> np.ndarray:
        if isinstance(seasons, int):
            seasons = [seasons]
        return self.meta["season"].isin(seasons).to_numpy()

    def subset(self, mask: np.ndarray) -> "FeatureMatrix":
        return FeatureMatrix(
            X=self.X.loc[mask].reset_index(drop=True),
            y=self.y[mask],
            meta=self.meta.loc[mask].reset_index(drop=True),
        )


def build_diff_table(
    games: pd.DataFrame,
    team_seasons: pd.DataFrame,
    mirror: bool = True,
    random_seed: int = 42,
    rebuild: bool = False,
    cache_tag: str | None = None,
) -> pd.DataFrame:
    """Wide table: one row per (game, orientation) with diff_<stat> for ALL stats.

    Returns columns: meta columns, `location`, `y`, and diff_<stat> for every
    stat in data.STAT_REGISTRY.
    """
    if cache_tag:
        # SCHEMA_VERSION is in the filename so that adding a stat to the
        # registry yields a new cache file rather than serving a stale one that
        # is missing the new diff_ columns.
        path = (
            PROCESSED_DIR
            / f"diff_{cache_tag}_{data_mod.SCHEMA_VERSION}_{'mir' if mirror else 'rnd'}.parquet"
        )
        if path.exists() and not rebuild:
            return pd.read_parquet(path)

    stat_cols = data_mod.available_stats()
    ts = team_seasons.set_index(["season", "team_key"])[stat_cols]

    # Attach both teams' stats to each game.
    home_idx = pd.MultiIndex.from_arrays([games["season"], games["home_key"]])
    away_idx = pd.MultiIndex.from_arrays([games["season"], games["away_key"]])
    home_stats = ts.reindex(home_idx).to_numpy(dtype=float)
    away_stats = ts.reindex(away_idx).to_numpy(dtype=float)

    meta_cols = ["game_id", "season", "season_type", "is_ncaa", "date"]
    base_meta = games[meta_cols].reset_index(drop=True)

    # Orientation 1: home team is A.
    loc_home = np.where(games["neutral_site"].to_numpy(), 0.0, 1.0)
    rows_a = pd.DataFrame(home_stats - away_stats, columns=[f"diff_{c}" for c in stat_cols])
    rows_a["location"] = loc_home
    rows_a["y"] = games["home_won"].to_numpy()
    rows_a["team_a"] = games["home_key"].to_numpy()
    rows_a["team_b"] = games["away_key"].to_numpy()
    rows_a["orientation"] = "home_as_a"
    rows_a = pd.concat([base_meta, rows_a], axis=1)

    if mirror:
        # Orientation 2: away team is A. Diffs and location both negate; the
        # target flips. This is what guarantees exact antisymmetry.
        rows_b = pd.DataFrame(
            away_stats - home_stats, columns=[f"diff_{c}" for c in stat_cols]
        )
        rows_b["location"] = -loc_home
        rows_b["y"] = 1 - games["home_won"].to_numpy()
        rows_b["team_a"] = games["away_key"].to_numpy()
        rows_b["team_b"] = games["home_key"].to_numpy()
        rows_b["orientation"] = "away_as_a"
        rows_b = pd.concat([base_meta, rows_b], axis=1)
        out = pd.concat([rows_a, rows_b], ignore_index=True)
    else:
        # Randomize orientation per game so the target is balanced on average.
        rng = np.random.default_rng(random_seed)
        flip = rng.random(len(games)) < 0.5
        diff_cols = [f"diff_{c}" for c in stat_cols]
        out = rows_a.copy()
        out.loc[flip, diff_cols] = -out.loc[flip, diff_cols].to_numpy()
        out.loc[flip, "location"] = -out.loc[flip, "location"].to_numpy()
        out.loc[flip, "y"] = 1 - out.loc[flip, "y"].to_numpy()
        a = out.loc[flip, "team_a"].to_numpy().copy()
        out.loc[flip, "team_a"] = out.loc[flip, "team_b"].to_numpy()
        out.loc[flip, "team_b"] = a

    out["y"] = out["y"].astype(int)
    if cache_tag:
        out.to_parquet(path, index=False)
    return out


def _apply_na_policy(
    X: pd.DataFrame,
    strategy: str,
    fit_mask: np.ndarray,
    fill_values: pd.Series | None = None,
    verbose: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Handle NaNs explicitly. Never lets a NaN silently become 0.

    Returns (X, keep_mask, fill_values). For 'impute', fill values are the
    MEDIAN of the fit rows only (the training seasons), so no test-set
    information leaks into imputation.
    """
    n_missing = int(X.isna().to_numpy().sum())
    keep = np.ones(len(X), dtype=bool)

    if strategy == "drop":
        keep = X.notna().all(axis=1).to_numpy()
        return X, keep, pd.Series(dtype=float)

    if strategy != "impute":
        raise NaNPolicyError(f"unknown na_strategy {strategy!r}")

    if fill_values is None:
        fit_rows = X.loc[fit_mask]
        if len(fit_rows) == 0:
            raise NaNPolicyError("no rows available to fit imputation values")
        fill_values = fit_rows.median(numeric_only=True)

    # A column that is entirely NaN has no median; filling it with 0 would be
    # exactly the silent-zero failure the spec calls out. Refuse instead.
    all_nan = [c for c in X.columns if X[c].isna().all()]
    if all_nan:
        raise NaNPolicyError(
            f"These feature columns are entirely NaN and cannot be imputed: {all_nan}. "
            "Remove them from config.features.stats or fix the source data. "
            "(Refusing to fill them with 0.)"
        )
    missing_fill = [c for c in X.columns if c not in fill_values.index or pd.isna(fill_values.get(c))]
    if missing_fill:
        raise NaNPolicyError(
            f"No imputation value could be computed for: {missing_fill}. "
            "(Refusing to fill with 0.)"
        )

    X = X.fillna(fill_values)
    if X.isna().to_numpy().any():  # pragma: no cover - defensive
        raise NaNPolicyError("NaNs survived imputation")
    if n_missing and verbose:
        print(f"[features] imputed {n_missing} missing value(s) using training-season medians")
    return X, keep, fill_values


def build_matrix(
    diff_table: pd.DataFrame,
    cfg: Config,
    stats: list[str] | None = None,
    fit_seasons: list[int] | None = None,
    fill_values: pd.Series | None = None,
    verbose: bool = False,
) -> tuple[FeatureMatrix, pd.Series]:
    """Select the configured features out of the wide diff table.

    Args:
        diff_table: output of build_diff_table (all stats).
        cfg: config, supplying na_strategy and the location flag.
        stats: override for cfg.features.active_stats() -- this is the hook
            analysis.evaluate_feature_set() uses to sweep feature sets without
            re-assembling anything.
        fit_seasons: seasons whose rows may inform imputation (training only).
        fill_values: reuse previously fitted imputation values (for prediction).

    Returns (FeatureMatrix, fill_values).
    """
    stats = list(stats) if stats is not None else cfg.features.active_stats()
    data_mod.validate_stats(stats)

    cols = [f"diff_{s}" for s in stats]
    missing = [c for c in cols if c not in diff_table.columns]
    if missing:
        raise ValueError(f"diff table is missing columns: {missing}")

    X = diff_table[cols].copy()
    if cfg.features.include_location:
        X["location"] = diff_table["location"].to_numpy()

    meta_cols = ["game_id", "season", "season_type", "is_ncaa", "date", "team_a", "team_b", "orientation"]
    meta = diff_table[[c for c in meta_cols if c in diff_table.columns]].reset_index(drop=True)
    y = diff_table["y"].to_numpy()

    fit_seasons = fit_seasons if fit_seasons is not None else cfg.seasons_train
    fit_mask = meta["season"].isin(fit_seasons).to_numpy()

    X, keep, fill_values = _apply_na_policy(
        X, cfg.na_strategy, fit_mask, fill_values, verbose=verbose
    )
    if not keep.all() and verbose:
        dropped = int((~keep).sum())
        print(f"[features] dropped {dropped} row(s) containing NaNs (na_strategy=drop)")
        X, y, meta = X.loc[keep], y[keep], meta.loc[keep]

    fm = FeatureMatrix(
        X=X.reset_index(drop=True).astype(float),
        y=np.asarray(y, dtype=int),
        meta=meta.reset_index(drop=True),
    )
    return fm, fill_values


def matchup_row(
    stats_a: pd.Series,
    stats_b: pd.Series,
    stat_names: list[str],
    include_location: bool,
    location: float = 0.0,
) -> np.ndarray:
    """Build a single feature row for A vs B. Used by predict_matchup.

    location defaults to 0 (neutral), which is correct for every tournament game.
    """
    vals = [float(stats_a[s]) - float(stats_b[s]) for s in stat_names]
    if include_location:
        vals.append(float(location))
    return np.asarray(vals, dtype=float)
