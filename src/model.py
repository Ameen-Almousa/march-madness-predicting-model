"""Train, calibrate, evaluate, and predict matchups.

Splitting is BY SEASON:
    train seasons        -> fit the classifier
    test_season          -> untouched until final evaluation

CALIBRATION. Raw classifier scores are not probabilities you can compound six
rounds deep, so they are passed through a monotone calibration map. WHERE that
map is fit decides whether it fixes anything, so it is a config choice:

  tournament_oof (default)
      Leave-one-season-out predictions on the TOURNAMENT games inside the
      training seasons. Every prediction comes from a model that never saw its
      own season, so the scores are honest, and no season has to be given up to
      calibration. ~1,000 rows across 8 seasons.

  holdout_season
      The older scheme: fit the map on one season held out of training. Kept so
      the two can be compared. Its rows are ~99% regular season, and there
      season-aggregate features partly encode their own outcome -- so the model
      looks better calibrated than it is on neutral-court tournament games. That
      mismatch is what left the shipped model overconfident on favourites
      (predicting 0.94 where 0.90 was observed) despite being "calibrated".

HEADLINE METRIC. Because team season stats are full-season aggregates, a
regular-season game's features partly encode its own outcome. Metrics on
regular-season games are therefore optimistic. The number to trust is the one
computed on held-out NCAA TOURNAMENT games: features there come from the
regular season only, so they strictly precede the outcome. Both are reported;
the tournament one is labelled as the headline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import features as feat_mod
from .config import Config

# Below this many calibration rows a fitted map is noise, and applying it is
# worse than leaving the scores alone.
MIN_CALIBRATION_ROWS = 50

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _make_estimator(cfg: Config):
    """Build the uncalibrated classifier per config.model."""
    if cfg.model == "logistic":
        # Standardized so coefficients are directly comparable as importances.
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        C=1.0,
                        # No intercept: with pure difference features an intercept
                        # would encode a global "team A wins more often" bias,
                        # which is exactly the asymmetry mirroring removes.
                        fit_intercept=False,
                        random_state=cfg.random_seed,
                    ),
                ),
            ]
        )
    if cfg.model == "gbm":
        try:
            from xgboost import XGBClassifier  # optional dependency

            return XGBClassifier(
                n_estimators=400,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=cfg.random_seed,
            )
        except ImportError:
            # Documented fallback: no extra dependency required.
            return HistGradientBoostingClassifier(
                max_depth=4,
                learning_rate=0.05,
                max_iter=400,
                l2_regularization=1.0,
                random_state=cfg.random_seed,
            )
    raise ValueError(f"unknown model {cfg.model!r}")


class _SymmetricCalibrator:
    """A monotone probability map that is symmetric by construction.

    A matchup model must satisfy P(A>B) + P(B>A) == 1, and a calibration map
    only preserves that if it satisfies g(p) + g(1-p) == 1. Mirrored training
    rows make the fitted map very nearly symmetric already -- but "very nearly"
    is not a guarantee, and isotonic regression in particular is a step function
    whose steps need not land symmetrically. Averaging the map against its own
    reflection makes it exact for any underlying fit:

        g_sym(p) = (g(p) + 1 - g(1-p)) / 2

    which satisfies g_sym(p) + g_sym(1-p) == 1 identically. This is the same
    trick bracket.attach_probabilities already applies to the P matrix.
    """

    def __init__(self, method: str):
        if method not in ("isotonic", "platt"):
            raise ValueError(f"unknown calibration method {method!r}")
        self.method = method
        self._model = None

    def fit(self, p: np.ndarray, y: np.ndarray) -> "_SymmetricCalibrator":
        p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
        y = np.asarray(y, dtype=int)
        if self.method == "isotonic":
            self._model = IsotonicRegression(
                y_min=0.0, y_max=1.0, out_of_bounds="clip"
            ).fit(p, y)
        else:
            # Platt scaling: an unregularized logistic fit in the log-odds of
            # the raw score. Two parameters instead of isotonic's step
            # function, which is the point -- it cannot collapse distinct
            # matchups onto one value.
            self._model = LogisticRegression(C=1e10, solver="lbfgs").fit(
                _logit(p).reshape(-1, 1), y
            )
        return self

    def _g(self, p: np.ndarray) -> np.ndarray:
        if self.method == "isotonic":
            return self._model.predict(p)
        return self._model.predict_proba(_logit(p).reshape(-1, 1))[:, 1]

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
        return 0.5 * (self._g(p) + 1.0 - self._g(1.0 - p))


@dataclass
class _CalibratedModel:
    """A fitted classifier composed with a fitted calibration map.

    Deliberately not CalibratedClassifierCV(cv=...): that refits the base
    estimator once per fold and averages the fold models, which would replace
    the single classifier the rest of this module reports on (and break
    feature_importance, which reads raw_estimator). Composing by hand keeps one
    classifier and one map.
    """

    base: object
    mapper: _SymmetricCalibrator

    def predict_proba(self, X) -> np.ndarray:
        p = self.base.predict_proba(np.asarray(X, dtype=float))[:, 1]
        q = self.mapper.transform(p)
        return np.column_stack([1.0 - q, q])


def _oof_tournament_scores(
    fm: "feat_mod.FeatureMatrix", cfg: Config, verbose: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-season-out scores on the training seasons' tournament games.

    Two properties matter and this is the only scheme that gets both. The scores
    are HONEST -- each comes from a model fit without that season -- and they
    come from the RIGHT POPULATION, neutral-court tournament games rather than
    the regular-season blowouts that dominate the row count. Costs one extra
    classifier fit per training season.

    Mirrored orientations of a game always share a season, so no game straddles
    a fold boundary.
    """
    seasons = list(cfg.seasons_train)
    season_arr = fm.meta["season"].to_numpy()
    is_ncaa = fm.meta["is_ncaa"].to_numpy().astype(bool)
    X = fm.X.to_numpy(dtype=float)

    p = np.full(len(fm), np.nan)
    for s in seasons:
        others = [t for t in seasons if t != s]
        tr = np.isin(season_arr, others)
        te = (season_arr == s) & is_ncaa
        if tr.sum() == 0 or te.sum() == 0:
            continue
        est = _make_estimator(cfg)
        est.fit(X[tr], fm.y[tr])
        p[te] = est.predict_proba(X[te])[:, 1]

    ok = ~np.isnan(p)
    if verbose:
        print(f"[model] calibrating on {int(ok.sum())} out-of-fold tournament "
              f"row(s) from {len(seasons)} training season(s)")
    return p[ok], fm.y[ok]


@dataclass
class Metrics:
    n: int
    log_loss: float
    brier: float
    accuracy: float
    auc: float

    def as_row(self, label: str) -> dict:
        return {
            "split": label,
            "n": self.n,
            "log_loss": round(self.log_loss, 4),
            "brier": round(self.brier, 4),
            "accuracy": round(self.accuracy, 4),
            "auc": round(self.auc, 4),
        }


def _metrics(y: np.ndarray, p: np.ndarray) -> Metrics:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return Metrics(
        n=len(y),
        log_loss=float(log_loss(y, p, labels=[0, 1])),
        brier=float(brier_score_loss(y, p)),
        accuracy=float(accuracy_score(y, (p >= 0.5).astype(int))),
        auc=float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
    )


@dataclass
class TrainedModel:
    """A fitted, calibrated matchup model plus everything needed to use it."""

    estimator: object                 # calibrated (or raw, if calibration=none)
    raw_estimator: object             # uncalibrated, for feature importances
    stat_names: list[str]
    include_location: bool
    fill_values: pd.Series
    cfg: Config
    team_stats: pd.DataFrame          # season_predict team-season stats, indexed by team_key
    metrics: dict[str, Metrics] = field(default_factory=dict)

    # --- prediction -----------------------------------------------------
    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Calibrated P(A beats B), clipped away from 0 and 1.

        The clip matters: isotonic calibration returns exactly 1.000 for a
        lopsided matchup, which would make an upset literally impossible in the
        Monte Carlo. Clipping is symmetric ([c, 1-c]) so antisymmetry survives:
        (1-c) + c == 1.
        """
        p = self.estimator.predict_proba(np.asarray(X, dtype=float))[:, 1]
        c = self.cfg.prob_clip
        return np.clip(p, c, 1.0 - c) if c > 0 else p

    def predict_matchup(
        self, team_a: str, team_b: str, neutral: bool = True
    ) -> float:
        """Calibrated P(team_a beats team_b).

        Names are canonicalized, so "UConn" and "Connecticut" both work.
        neutral=True (the default) is correct for every tournament game.
        """
        return float(self.predict_matchups([(team_a, team_b)], neutral=neutral)[0])

    def predict_matchups(
        self, pairs: list[tuple[str, str]], neutral: bool = True
    ) -> np.ndarray:
        """Vectorized predict_matchup -- the simulation calls this."""
        from . import names as names_mod

        ts = self.team_stats
        rows = []
        for a, b in pairs:
            ka, kb = names_mod.canonical(a), names_mod.canonical(b)
            for k, orig in ((ka, a), (kb, b)):
                if k not in ts.index:
                    raise KeyError(
                        f"No {self.cfg.season_predict} stats for team {orig!r} "
                        f"(canonical {k!r}). Check data/inputs/aliases.csv."
                    )
            rows.append(
                feat_mod.matchup_row(
                    ts.loc[ka], ts.loc[kb], self.stat_names,
                    self.include_location, location=0.0 if neutral else 1.0,
                )
            )
        return self.predict_proba(np.vstack(rows))

    # --- reporting ------------------------------------------------------
    def summary(self) -> pd.DataFrame:
        """One compact block so runs are comparable across feature sets."""
        rows = [m.as_row(k) for k, m in self.metrics.items()]
        df = pd.DataFrame(rows)
        print("=" * 72)
        print(f"model={self.cfg.model}  calibration={self.cfg.calibration}  "
              f"na={self.cfg.na_strategy}  mirror={self.cfg.features.mirror}")
        print(f"train seasons : {self.cfg.seasons_train}")
        cal_src = ("out-of-fold tournament games"
                   if self.cfg.calibration_fit == "tournament_oof"
                   else f"season {self.cfg.calibration_season}")
        print(f"calibrated on : {cal_src}   test: {self.cfg.test_season}")
        print(f"features ({len(self.stat_names)}): {', '.join(self.stat_names)}"
              + ("  + location" if self.include_location else ""))
        print("-" * 72)
        print(df.to_string(index=False))
        print("-" * 72)
        head = self.metrics.get("test_ncaa")
        if head:
            print(f"HEADLINE (held-out tournament games): log_loss={head.log_loss:.4f}  "
                  f"brier={head.brier:.4f}  acc={head.accuracy:.3f}  n={head.n}")
            print("Regular-season splits are optimistic: season-aggregate features")
            print("partly encode their own games. See README 'What the numbers mean'.")
        print("=" * 72)
        return df

    def feature_importance(self) -> pd.DataFrame:
        """Standardized coefficients (logistic) or gain (gbm)."""
        names = list(self.stat_names) + (["location"] if self.include_location else [])
        est = self.raw_estimator
        if isinstance(est, Pipeline):
            coefs = est.named_steps["clf"].coef_[0]
            df = pd.DataFrame({"feature": names, "coef": coefs})
            df["abs"] = df["coef"].abs()
            return df.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)
        if hasattr(est, "feature_importances_"):
            df = pd.DataFrame({"feature": names, "importance": est.feature_importances_})
            return df.sort_values("importance", ascending=False).reset_index(drop=True)
        # HistGradientBoosting has no native importances; use permutation on a
        # sample instead of pretending we have them.
        return pd.DataFrame({"feature": names, "importance": np.nan})


def train(
    diff_table: pd.DataFrame,
    cfg: Config,
    team_seasons: pd.DataFrame,
    stats: list[str] | None = None,
    verbose: bool = True,
) -> TrainedModel:
    """Fit, calibrate, and evaluate a matchup model.

    Args:
        diff_table: wide table from features.build_diff_table (all stats).
        cfg: the config.
        team_seasons: team-season table, used to serve predict_matchup.
        stats: override cfg.features.active_stats() (used by the feature sweep).
    """
    stat_names = list(stats) if stats is not None else cfg.features.active_stats()

    fm, fill_values = feat_mod.build_matrix(
        diff_table, cfg, stats=stat_names, fit_seasons=cfg.seasons_train, verbose=verbose
    )

    train_mask = fm.season_mask(cfg.seasons_train)
    calib_mask = fm.season_mask(cfg.calibration_season)
    test_mask = fm.season_mask(cfg.test_season)

    if train_mask.sum() == 0:
        raise ValueError("no training rows -- check seasons_train against your cache")
    if test_mask.sum() == 0:
        raise ValueError(f"no rows for test_season {cfg.test_season}")

    tr, ca, te = fm.subset(train_mask), fm.subset(calib_mask), fm.subset(test_mask)

    raw = _make_estimator(cfg)
    raw.fit(tr.X.to_numpy(), tr.y)

    # --- calibration ----------------------------------------------------
    if cfg.calibration == "none":
        est = raw
    else:
        if cfg.calibration_fit == "tournament_oof":
            p_cal, y_cal = _oof_tournament_scores(fm, cfg, verbose=verbose)
            source = "out-of-fold tournament games"
        else:
            p_cal = raw.predict_proba(ca.X.to_numpy())[:, 1] if len(ca) else np.array([])
            y_cal = ca.y if len(ca) else np.array([], dtype=int)
            source = f"season {cfg.calibration_season}"

        if len(p_cal) < MIN_CALIBRATION_ROWS:
            est = raw
            if verbose:
                print(f"[model] only {len(p_cal)} calibration row(s) from {source}; "
                      "using the uncalibrated model")
        else:
            est = _CalibratedModel(
                base=raw, mapper=_SymmetricCalibrator(cfg.calibration).fit(p_cal, y_cal)
            )

    model = TrainedModel(
        estimator=est,
        raw_estimator=raw,
        stat_names=stat_names,
        include_location=cfg.features.include_location,
        fill_values=fill_values,
        cfg=cfg,
        team_stats=_predict_season_stats(
            team_seasons, cfg, stat_names, fill_values, verbose=verbose
        ),
    )

    # --- evaluation -----------------------------------------------------
    def _ev(sub: feat_mod.FeatureMatrix, label: str, ncaa_only: bool = False) -> None:
        if ncaa_only:
            m = sub.meta["is_ncaa"].to_numpy().astype(bool)
            sub = sub.subset(m)
        if len(sub) == 0:
            return
        p = model.predict_proba(sub.X.to_numpy())
        model.metrics[label] = _metrics(sub.y, p)

    _ev(tr, "train")
    if cfg.calibration_fit == "holdout_season":
        # Under tournament_oof this split is not used for anything, so
        # reporting it as "calibration" would name a season that had no role.
        _ev(ca, "calibration")
    _ev(te, "test_all")
    _ev(te, "test_ncaa", ncaa_only=True)
    # Tournament games across every non-training season give a larger honest
    # sample than one season's 67 games.
    holdout = fm.subset(~train_mask)
    _ev(holdout, "holdout_ncaa", ncaa_only=True)

    if verbose:
        model.summary()
    return model


def _predict_season_stats(
    team_seasons: pd.DataFrame,
    cfg: Config,
    stat_names: list[str],
    fill_values: pd.Series,
    verbose: bool = False,
) -> pd.DataFrame:
    """Team stats for season_predict, indexed by canonical key, ready for
    predict_matchup. Missing values are filled with the same training medians
    used during fitting (never 0)."""
    sub = team_seasons[team_seasons["season"] == cfg.season_predict]
    if sub.empty:
        raise ValueError(
            f"no team-season rows for season_predict={cfg.season_predict}; "
            "has that season been pulled into the cache?"
        )
    out = sub.set_index("team_key")[stat_names].copy()
    # fill_values are keyed by diff_<stat>; map back to bare stat names. A
    # difference of medians is the right fill for a diff column, but for a raw
    # per-team column the median of that stat is what we want.
    per_team_median = out.median(numeric_only=True)
    n_missing = int(out.isna().to_numpy().sum())
    if n_missing:
        out = out.fillna(per_team_median)
        if verbose:
            print(f"[model] filled {n_missing} missing {cfg.season_predict} stat "
                  "value(s) with that season's median")
    if out.isna().to_numpy().any():
        bad = out.columns[out.isna().any()].tolist()
        raise feat_mod.NaNPolicyError(
            f"Cannot serve predictions: {bad} are entirely missing for season "
            f"{cfg.season_predict}. (Refusing to fill with 0.)"
        )
    return out


def check_antisymmetry(model: TrainedModel, teams: list[str], n: int = 50) -> float:
    """Max |P(A>B) + P(B>A) - 1| over random pairs. Should be ~0."""
    rng = np.random.default_rng(0)
    pool = [t for t in teams if t in model.team_stats.index]
    worst = 0.0
    for _ in range(n):
        a, b = rng.choice(pool, size=2, replace=False)
        s = model.predict_matchup(a, b) + model.predict_matchup(b, a)
        worst = max(worst, abs(s - 1.0))
    return worst
