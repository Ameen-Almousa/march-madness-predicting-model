"""Feature exploration: correlations, importances, and fast feature-set sweeps.

This is the module behind the mix-and-match workflow. The expensive parts of
the pipeline (API pulls, team-season assembly, the wide diff table) are all
done once and cached; selecting a feature subset is only a column selection, so
sweeping dozens of feature sets is a matter of seconds, not minutes.

Typical loop in notebook 02:

    base = analysis.load_context()                    # once
    analysis.stat_correlations(base)                  # which stats matter alone
    analysis.evaluate_feature_set(base, ["adj_net_rating"])
    analysis.compare_feature_sets(base, {
        "adj only":   ["adj_off_rating", "adj_def_rating"],
        "four factors": ["off_efg_pct", "off_turnover_ratio", ...],
        "config":     None,                           # None = whatever config.yaml says
    })
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data as data_mod
from . import features as feat_mod
from . import model as model_mod
from .config import Config, load_config


@dataclass
class Context:
    """Everything the sweep needs, assembled once."""

    cfg: Config
    games: pd.DataFrame
    team_seasons: pd.DataFrame
    diff_table: pd.DataFrame


def load_context(cfg: Config | None = None, rebuild: bool = False) -> Context:
    """Assemble (and cache) the tables every experiment shares."""
    cfg = cfg or load_config()
    games, ts = data_mod.load_all(cfg, rebuild=rebuild)
    dt = feat_mod.build_diff_table(
        games,
        ts,
        mirror=cfg.features.mirror,
        random_seed=cfg.random_seed,
        cache_tag="main",
        rebuild=rebuild,
    )
    return Context(cfg=cfg, games=games, team_seasons=ts, diff_table=dt)


def available_stats() -> list[str]:
    """Every stat name you can put in config.features.stats."""
    return data_mod.available_stats()


# ---------------------------------------------------------------------------
# Individual stat signal
# ---------------------------------------------------------------------------
def stat_correlations(ctx: Context, seasons: list[int] | None = None) -> pd.DataFrame:
    """Correlation of each stat DIFFERENTIAL with winning.

    Uses the mirrored table, where the target is exactly balanced, so a
    correlation here is a clean measure of "does being better at this predict
    winning" with no orientation bias.
    """
    seasons = seasons or ctx.cfg.seasons_train
    sub = ctx.diff_table[ctx.diff_table["season"].isin(seasons)]
    y = sub["y"].to_numpy()

    rows = []
    for stat in available_stats():
        col = f"diff_{stat}"
        if col not in sub.columns:
            continue
        v = sub[col].to_numpy(dtype=float)
        ok = ~np.isnan(v)
        if ok.sum() < 100 or np.nanstd(v) == 0:
            rows.append({"stat": stat, "corr": np.nan, "abs_corr": np.nan, "n": int(ok.sum())})
            continue
        r = float(np.corrcoef(v[ok], y[ok])[0, 1])
        rows.append({"stat": stat, "corr": r, "abs_corr": abs(r), "n": int(ok.sum())})

    df = pd.DataFrame(rows).sort_values("abs_corr", ascending=False, na_position="last")
    return df.reset_index(drop=True)


def correlation_matrix(ctx: Context, stats: list[str] | None = None) -> pd.DataFrame:
    """Correlations AMONG stat differentials -- reveals redundant features.

    Useful before adding a stat: if it is 0.95 correlated with one you already
    have, it will not buy you much.
    """
    stats = stats or ctx.cfg.features.active_stats()
    cols = [f"diff_{s}" for s in stats]
    sub = ctx.diff_table[ctx.diff_table["season"].isin(ctx.cfg.seasons_train)][cols]
    m = sub.corr()
    m.index = [c.replace("diff_", "") for c in m.index]
    m.columns = [c.replace("diff_", "") for c in m.columns]
    return m


def redundant_pairs(ctx: Context, threshold: float = 0.9, stats: list[str] | None = None) -> pd.DataFrame:
    """Stat pairs correlated above `threshold` -- candidates to drop."""
    m = correlation_matrix(ctx, stats)
    out = []
    cols = list(m.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = m.loc[a, b]
            if pd.notna(r) and abs(r) >= threshold:
                out.append({"stat_a": a, "stat_b": b, "corr": round(float(r), 4)})
    # An empty result is the common case for a well-chosen feature set, so return
    # a correctly-shaped empty frame rather than letting sort_values raise.
    if not out:
        return pd.DataFrame(columns=["stat_a", "stat_b", "corr"])
    return pd.DataFrame(out).sort_values("corr", key=abs, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Feature-set sweeps
# ---------------------------------------------------------------------------
def evaluate_feature_set(
    ctx: Context,
    stats: list[str] | None = None,
    label: str = "",
    verbose: bool = False,
) -> dict:
    """Train on one feature set and return its metrics as a flat dict.

    `stats=None` means "use config.features". This is the one-call helper for
    the tweak-config-and-compare loop; it reuses the cached diff table, so the
    only work is the fit itself.
    """
    stats = list(stats) if stats is not None else ctx.cfg.features.active_stats()
    mdl = model_mod.train(
        ctx.diff_table, ctx.cfg, ctx.team_seasons, stats=stats, verbose=verbose
    )
    head = mdl.metrics.get("test_ncaa")
    hold = mdl.metrics.get("holdout_ncaa")
    allm = mdl.metrics.get("test_all")
    return {
        "label": label or f"{len(stats)} stats",
        "n_features": len(stats) + (1 if ctx.cfg.features.include_location else 0),
        # Headline: held-out tournament games (features precede outcomes).
        "ncaa_log_loss": round(head.log_loss, 4) if head else np.nan,
        "ncaa_brier": round(head.brier, 4) if head else np.nan,
        "ncaa_acc": round(head.accuracy, 4) if head else np.nan,
        "holdout_ncaa_log_loss": round(hold.log_loss, 4) if hold else np.nan,
        "holdout_ncaa_acc": round(hold.accuracy, 4) if hold else np.nan,
        "holdout_ncaa_n": hold.n if hold else 0,
        # Optimistic, shown for contrast only.
        "all_log_loss": round(allm.log_loss, 4) if allm else np.nan,
        "stats": ",".join(stats),
    }


def compare_feature_sets(
    ctx: Context, sets: dict[str, list[str] | None], sort_by: str = "holdout_ncaa_log_loss"
) -> pd.DataFrame:
    """Evaluate several feature sets and return one comparison table.

    Sorted by held-out TOURNAMENT log loss by default, since that is the metric
    that reflects predicting an unseen bracket.
    """
    rows = [evaluate_feature_set(ctx, stats, label=name) for name, stats in sets.items()]
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c != "stats"] + ["stats"]
    return df[cols].sort_values(sort_by).reset_index(drop=True)


def greedy_forward_selection(
    ctx: Context,
    candidates: list[str] | None = None,
    max_features: int = 10,
    metric: str = "holdout_ncaa_log_loss",
    verbose: bool = True,
) -> pd.DataFrame:
    """Greedily add the stat that most improves `metric`, one at a time.

    Not exhaustive (that space is huge) but it is a fast, honest way to find a
    compact feature set. Lower is better for log-loss metrics.
    """
    candidates = list(candidates) if candidates else available_stats()
    chosen: list[str] = []
    history = []
    best_so_far = np.inf

    while len(chosen) < max_features and candidates:
        results = []
        for c in candidates:
            r = evaluate_feature_set(ctx, chosen + [c], label=c)
            results.append((r[metric], c, r))
        results.sort(key=lambda t: (np.inf if pd.isna(t[0]) else t[0]))
        score, stat, row = results[0]
        if score >= best_so_far:
            if verbose:
                print(f"stopping: no improvement over {best_so_far:.4f}")
            break
        best_so_far = score
        chosen.append(stat)
        candidates.remove(stat)
        history.append({"step": len(chosen), "added": stat, metric: round(score, 4),
                        "features": ",".join(chosen)})
        if verbose:
            print(f"  step {len(chosen)}: +{stat:<24} {metric}={score:.4f}")

    return pd.DataFrame(history)


# ---------------------------------------------------------------------------
# Model introspection
# ---------------------------------------------------------------------------
def feature_importance(ctx: Context, stats: list[str] | None = None) -> pd.DataFrame:
    """Fit once and return the model's own view of feature importance."""
    mdl = model_mod.train(ctx.diff_table, ctx.cfg, ctx.team_seasons, stats=stats, verbose=False)
    return mdl.feature_importance()


def reliability_table(
    ctx: Context,
    stats: list[str] | None = None,
    bins: list[float] | None = None,
    ncaa_only: bool = True,
    seasons: list[int] | None = None,
) -> pd.DataFrame:
    """Predicted vs. observed win rate on held-out games, in explicit bins.

    Differs from calibration_curve_data in exactly the two defaults that decide
    whether overconfidence is visible at all:

      * it scores TOURNAMENT games -- the population the bracket actually runs
        on -- rather than every game;
      * it scores EVERY held-out season, not test_season alone, because one
        season's tournament is 67 games and the confident bins end up holding
        three of them.

    Bins are explicit and wide at the top for the same reason. `gap` is
    predicted minus observed, so a positive gap means overconfident.
    """
    bins = list(bins) if bins else [0.0, 0.5, 0.7, 0.85, 0.95, 1.0]
    mdl = model_mod.train(
        ctx.diff_table, ctx.cfg, ctx.team_seasons, stats=stats, verbose=False
    )
    fm, _ = feat_mod.build_matrix(
        ctx.diff_table, ctx.cfg, stats=mdl.stat_names, fit_seasons=ctx.cfg.seasons_train
    )
    mask = (
        fm.season_mask(seasons)
        if seasons is not None
        else ~fm.season_mask(ctx.cfg.seasons_train)
    )
    sub = fm.subset(mask)
    if ncaa_only:
        sub = sub.subset(sub.meta["is_ncaa"].to_numpy().astype(bool))
    if len(sub) == 0:
        return pd.DataFrame(columns=["bin", "n", "predicted", "observed", "gap"])

    p = mdl.predict_proba(sub.X.to_numpy())
    idx = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
    rows = []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        pred, obs = float(p[m].mean()), float(sub.y[m].mean())
        rows.append(
            {
                "bin": f"{bins[b]:.2f}-{bins[b + 1]:.2f}",
                "n": int(m.sum()),
                "predicted": round(pred, 4),
                "observed": round(obs, 4),
                "gap": round(pred - obs, 4),
            }
        )
    return pd.DataFrame(rows)


# Reference only, NEVER a target: published 1985-2024 R64 upset rates, keyed by
# (favourite seed, underdog seed). They are quoted because they are what people
# compare a bracket model against, but they describe other eras and other fields.
# The arbiter is always the `observed` column -- this project's own held-out games.
HISTORICAL_R64_UPSET_RATE: dict[tuple[int, int], float] = {
    (1, 16): 0.013, (2, 15): 0.064, (3, 14): 0.147, (4, 13): 0.205,
    (5, 12): 0.353, (6, 11): 0.378, (7, 10): 0.391, (8, 9): 0.506,
}

# Seed-differential buckets used when r64_only=False.
_GAP_BINS = [0, 2, 4, 7, 10, 16]


def _wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson interval for an observed rate. Kept exact at small n, where
    the normal approximation is worst and these cells hold ~40 games."""
    if n == 0:
        return (float("nan"), float("nan"))
    z, ph = 1.96, k / n
    d = 1.0 + z * z / n
    centre = (ph + z * z / (2 * n)) / d
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def seed_matchup_table(
    ctx: Context,
    stats: list[str] | None = None,
    seasons: list[int] | None = None,
    r64_only: bool = True,
    loso: bool = True,
) -> pd.DataFrame:
    """Underdog win rate by seed matchup: predicted vs. what actually happened.

    Answers "does the model under-produce upsets", which is easy to get wrong by
    eye. Reading probabilities off ONE bracket and comparing them to all-time
    base rates conflates a model defect with an unusual field: 2026's mean
    tournament rating gap was 13.5 against ~10.6 pre-2025, so its 14-seeds
    genuinely deserved worse chances than a typical year's. Pool the seasons and
    the apparent compression disappears.
    See README "Upsets are not compressed".

    `loso=True` (default) fits one model per season with that season left out
    and scores its tournament games: ~620 games with distinct seeds, which is
    what it takes to resolve a 40-game cell. It costs a full fit per season, so
    expect tens of seconds. `loso=False` reuses the cheaper single-fit path that
    reliability_table uses (~134 games) -- too thin for a per-matchup rate, and
    exactly the view that pointed the wrong way twice in this project's history.

    `r64_only=True` groups by seed matchup and keeps first-round games only,
    identified by their seeds summing to 17. No later-round pairing can sum to
    17, so the round follows from the seeds themselves rather than from CBBD's
    round labels. Those are also the only matchups the published rates describe.
    `r64_only=False` groups every round by seed differential instead.

    `gap` is predicted minus observed, so positive means the model over-predicts
    the upset. `model_in_ci` is the column to read: "yes" means the model's own
    prediction is a plausible generator of what was observed.
    """
    cfg = ctx.cfg
    runs: list[tuple[feat_mod.FeatureMatrix, np.ndarray]] = []

    if loso:
        pool = list(seasons) if seasons is not None else list(cfg.all_seasons)
        for s in pool:
            c = copy.deepcopy(cfg)
            c.seasons_train = [t for t in pool if t != s]
            c.test_season = s
            if not c.seasons_train:
                continue
            mdl = model_mod.train(
                ctx.diff_table, c, ctx.team_seasons, stats=stats, verbose=False
            )
            fm, _ = feat_mod.build_matrix(
                ctx.diff_table, c, stats=mdl.stat_names, fit_seasons=c.seasons_train
            )
            keep = fm.season_mask(s) & fm.meta["is_ncaa"].to_numpy().astype(bool)
            sub = fm.subset(keep)
            if len(sub):
                runs.append((sub, mdl.predict_proba(sub.X.to_numpy())))
    else:
        mdl = model_mod.train(
            ctx.diff_table, cfg, ctx.team_seasons, stats=stats, verbose=False
        )
        fm, _ = feat_mod.build_matrix(
            ctx.diff_table, cfg, stats=mdl.stat_names, fit_seasons=cfg.seasons_train
        )
        mask = (
            fm.season_mask(seasons)
            if seasons is not None
            else ~fm.season_mask(cfg.seasons_train)
        )
        sub = fm.subset(mask)
        sub = sub.subset(sub.meta["is_ncaa"].to_numpy().astype(bool))
        if len(sub):
            runs.append((sub, mdl.predict_proba(sub.X.to_numpy())))

    cols = ["matchup", "n", "predicted", "observed", "gap",
            "ci_low", "ci_high", "model_in_ci", "p_value"]
    if not runs:
        return pd.DataFrame(columns=cols)

    # One row per GAME. Mirrored rows are the same game twice, so keeping both
    # would halve every interval; dedupe on game_id rather than filtering by
    # orientation, which is not meaningful when features.mirror is false.
    df = pd.concat(
        [
            pd.DataFrame({
                "game_id": sub.meta["game_id"].to_numpy(),
                "team_a": sub.meta["team_a"].to_numpy(),
                "p_a": p,
                "y_a": sub.y,
            })
            for sub, p in runs
        ],
        ignore_index=True,
    ).drop_duplicates("game_id").reset_index(drop=True)

    seeds = ctx.games[["game_id", "home_key", "away_key", "home_seed", "away_seed"]]
    df = df.merge(seeds, on="game_id", how="left")
    a_home = (df["team_a"].to_numpy() == df["home_key"].to_numpy())
    seed_a = np.where(a_home, df["home_seed"], df["away_seed"])
    seed_b = np.where(a_home, df["away_seed"], df["home_seed"])

    # Drop games without seeds on both sides, and play-in games, which pit equal
    # seeds against each other and so have no underdog.
    ok = ~(pd.isna(seed_a) | pd.isna(seed_b))
    ok &= np.where(ok, seed_a != seed_b, False)
    df, seed_a, seed_b = df[ok].reset_index(drop=True), seed_a[ok], seed_b[ok]
    if not len(df):
        return pd.DataFrame(columns=cols)
    seed_a, seed_b = seed_a.astype(int), seed_b.astype(int)

    dog_is_a = seed_a > seed_b
    out = pd.DataFrame({
        "fav_seed": np.where(dog_is_a, seed_b, seed_a),
        "dog_seed": np.where(dog_is_a, seed_a, seed_b),
        "p_dog": np.where(dog_is_a, df["p_a"], 1.0 - df["p_a"]),
        "y_dog": np.where(dog_is_a, df["y_a"], 1 - df["y_a"]),
    })

    if r64_only:
        out = out[out["fav_seed"] + out["dog_seed"] == 17]
        out["group"] = [f"{f} v {d}" for f, d
                        in zip(out["fav_seed"], out["dog_seed"])]
    else:
        labels = ["1-2", "3-4", "5-7", "8-10", "11-15"]
        out["group"] = pd.cut(out["dog_seed"] - out["fav_seed"],
                              _GAP_BINS, labels=labels)
        out = out.dropna(subset=["group"])
    if not len(out):
        return pd.DataFrame(columns=cols)

    from scipy import stats as sps  # core dependency; imported where it is used

    rows = []
    for key, grp in out.groupby("group", observed=True, sort=True):
        n = len(grp)
        pred, obs = float(grp["p_dog"].mean()), float(grp["y_dog"].mean())
        wins = int(grp["y_dog"].sum())
        lo, hi = _wilson(wins, n)
        row = {
            "matchup": str(key), "n": n,
            "predicted": round(pred, 3), "observed": round(obs, 3),
            "gap": round(pred - obs, 3),
            "ci_low": round(lo, 3), "ci_high": round(hi, 3),
            "model_in_ci": "yes" if lo <= pred <= hi else "NO",
            # Given the model's OWN probabilities for these games, how surprising
            # is the number of upsets that happened?
            "p_value": round(float(sps.binomtest(wins, n, min(max(pred, 1e-9), 1 - 1e-9)).pvalue), 3),
        }
        if r64_only:
            k = (int(grp["fav_seed"].iloc[0]), int(grp["dog_seed"].iloc[0]))
            row["historical"] = HISTORICAL_R64_UPSET_RATE.get(k, np.nan)
        rows.append(row)

    df_out = pd.DataFrame(rows)
    if r64_only:
        df_out = df_out.sort_values(
            "matchup", key=lambda s: s.str.split(" v ").str[0].astype(int)
        ).reset_index(drop=True)
    return df_out


def calibration_curve_data(
    ctx: Context, stats: list[str] | None = None, n_bins: int = 10, ncaa_only: bool = False
) -> pd.DataFrame:
    """Predicted vs. observed win rate on the held-out season, for plotting.

    A trustworthy model sits on the diagonal: games predicted at 70% should be
    won about 70% of the time.
    """
    mdl = model_mod.train(ctx.diff_table, ctx.cfg, ctx.team_seasons, stats=stats, verbose=False)
    fm, _ = feat_mod.build_matrix(
        ctx.diff_table, ctx.cfg, stats=mdl.stat_names, fit_seasons=ctx.cfg.seasons_train
    )
    mask = fm.season_mask(ctx.cfg.test_season)
    sub = fm.subset(mask)
    if ncaa_only:
        sub = sub.subset(sub.meta["is_ncaa"].to_numpy().astype(bool))
    p = mdl.predict_proba(sub.X.to_numpy())

    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append(
            {
                "bin_mid": (bins[b] + bins[b + 1]) / 2,
                "predicted": float(p[m].mean()),
                "observed": float(sub.y[m].mean()),
                "n": int(m.sum()),
            }
        )
    return pd.DataFrame(rows)
