# March Madness — bracket prediction and pool optimization

Two layers, built on NCAA Division I Men's basketball data.

**Phase 1 — prediction.** A calibrated per-game win-probability model over advanced
team stats, feeding a Monte Carlo simulation of the tournament. Output: each team's
probability of reaching each round and of winning the title. This is an accuracy
problem — be right about the world.

**Phase 2 — pool optimization.** In a pool you are scored against other people, not
against the truth, so the objective is **P(I finish first)**, not expected points.
Phase 2 takes the field's pick distribution (ownership) plus your pool's size, payout,
and scoring, and searches for the bracket that maximizes your probability of winning.

---

## Setup

### 1. Get a free API key

Go to <https://collegebasketballdata.com/key>, enter your email, and the key arrives
by email. No payment, no Patreon. Everything this project uses is free-tier.

### 2. Create `.env`

```bash
cp .env.example .env
```

Then edit `.env` so it contains one line — no quotes, no spaces around the `=`:

```
CBBD_API_KEY=your_key_here
```

`.env` is gitignored.

### 3. Install

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Run, in this order

```bash
jupyter notebook
```

| Notebook | What it does |
|---|---|
| `01_data_exploration.ipynb` | Confirms your key works, fills the cache, shows the raw tables |
| `02_feature_analysis.ipynb` | **The mix-and-match workflow** — which stats predict games |
| `03_model_training.ipynb` | Trains, calibrates, and evaluates the matchup model |
| `04_bracket_simulation.ipynb` | Phase 1 output: title odds + the chalk bracket |
| `05_pool_optimization.ipynb` | Phase 2 output: the bracket that maximizes P(win pool) |

Notebook 01 is the only one that spends API calls. Everything after it reads the cache.

---

## Your API budget

**The free tier allows 1,000 calls per month.** Every response is cached to
`data/raw/`, keyed by endpoint + parameters, and the cache is always consulted before
the network. A full 2015–2026 backfill costs about **100 calls, once**; re-running
anything afterwards costs **zero**.

```python
from src import cbbd_client as api
api.reset_counters()
...
api.report_calls()      # live API calls this run: 0   (cache hits: 13)
api.cache_status()      # what's on disk
```

Per season the cost is ~11 calls: 6 for regular-season games (chunked by month), 1 for
postseason, and one each for team stats, adjusted efficiency, SRS, and the team list.

`data/raw/` is gitignored because it is reproducible — but regenerating it spends real
calls, so **back it up rather than delete it**.

---

## config.yaml — the control panel

Everything you would want to tweak lives in `config.yaml`. You should never edit code
in `src/` to run an experiment.

The important knob is `features.stats`: a list of stat names. Comment lines out, add
them back, re-run. Call `analysis.available_stats()` to print all 37 valid names. An
unknown name raises an error listing the valid ones rather than failing obscurely.

Other settings: `seasons_train`, `calibration_season`, `test_season`, `season_predict`,
`na_strategy` (impute/drop), `model` (logistic/gbm), `calibration`
(isotonic/platt/none), `calibration_fit` (tournament_oof/holdout_season), `prob_clip`,
`n_simulations`, the whole `pool:` block (size, payout, scoring, upset bonus),
`ownership_source` (proxy/espn/csv), and `ownership_tilt`.

Config is validated on load: disjoint train/calibration/test seasons, `top_n.split`
summing to 1.0, a non-empty feature list, and so on — each error naming the bad key.
That includes refusing `calibration_fit: holdout_season` when `calibration_season` is
also in `seasons_train`, which would fit the calibrator on data the classifier had
already seen. That exact overlap shipped undetected for a while; see below.

---

## What the numbers mean

### Read the tournament metrics, not the regular-season ones

CBBD's team season stats are **full-season aggregates**. Attaching them to a
regular-season game means the features partly encode that game's own outcome, so
regular-season metrics are optimistic.

The honest number is the one computed on held-out **NCAA tournament** games. There the
features come from the regular season only (`seasonType=regular`), so they strictly
precede the outcome. `model.summary()` labels it `HEADLINE`, and reports
`holdout_ncaa` across every non-training season for a larger sample.

Current default config, held-out tournament games (n=268): **log loss 0.458,
accuracy 76.1%** — leak-free, see below. The default is only **two** features; see
*The feature set is not a lever*.

One caveat on that number: `holdout_ncaa` is 2025 + 2026, which is **134 games**. That
is small enough to move around on its own. Where a question turns on a difference of a
few thousandths, use the 10-season leave-one-season-out sweep (667 tournament games)
instead — it is 5× the sample, and the calibration work below exists because the
134-game view pointed the wrong way twice.

### Leakage — found, measured, fixed

CBBD's `/ratings/adjusted` takes no season-type parameter, so its adjusted efficiency
is whole-season. For a season whose tournament has **already been played**, those
ratings include the tournament — the model partly knows who went deep. Since
adjusted efficiency carries most of the model's weight, every backtest was inflated.

`src/ratings.py` recomputes the same quantity from per-game box scores, which *can*
be restricted by season type. CBBD files conference tournaments under `regular`, so
fitting on regular-season games reproduces exactly what was knowable on Selection
Sunday. These are the `rs_adj_*` stats, and they are now the default.

The reimplementation is validated against CBBD's own numbers: fit on the same
whole-season game set, it reproduces them at **r = 0.995** (net), 0.994 (off), 0.993
(def). Home-court advantage falls out at 2.5 points per 100 possessions, ≈3.5 points
per game.

Measured on the 2026 field:

| Ratings | held-out log loss | accuracy | correct picks | champion |
|---|---|---|---|---|
| `rs_adj_*` — regular season only | **0.458** | 76.1% | **48** / 63 | Duke ✗ |
| `adj_*` — CBBD whole-season | 0.422 | 80.6% | 52 / 63 | Michigan ✓ |
| neither — the 5 box-score stats | 0.676 | 60.5% | 25 / 63 | Arkansas ✗ |

**The first row is the honest one.** The leaky model looks better only because it
already knew Michigan went deep; stripped of that, the model prefers Duke.

The old version of this section compared rows 2 and 3 and implied the leak was worth
the whole gap. That was wrong, because removing `adj_*` entirely also removes all the
*legitimate* schedule-strength signal. Decomposed properly:

- adjusted efficiency is worth **0.218** of log loss legitimately (0.676 → 0.458)
- leakage accounted for only **0.035** on top of that (0.458 → 0.422)

So ~86% of what adjusted efficiency was contributing is real. **In live use the two
sources are equivalent** — in March the tournament has not been played, so CBBD's
ratings contain only regular-season and conference-tournament games. `rs_adj_*` is
strictly better as a default: identical live, honest in backtests, and it has
complete coverage (1.000 every season, vs 0.989–0.994 for `adj_*` in older seasons).

### The feature set is not a lever

The default is `rs_adj_off_rating` and `rs_adj_def_rating`. That is the whole list, and
the shortness is a finding rather than laziness. Measured on 667 leave-one-season-out
tournament games, one row per game, paired per-game log loss:

| feature set | log loss | vs default |
|---|---|---|
| `rs_adj_off` + `rs_adj_def` *(default)* | 0.5414 | — |
| `rs_adj_net_rating` **alone** | 0.5413 | t=−0.38, p=0.71 |
| greedy's honest 8-stat pick | 0.5412 | t=−0.57, p=0.57 |
| the old 7-stat default | 0.5418 | t=+0.31, p=0.75 |

**One feature matches seven.** The fitted coefficients say the same thing: 1.07 and
−0.96 for the two ratings against ≤0.056 for every box-score stat, with `off_blocks` at
−0.006 *and the wrong sign*. Five stats were removed from the default because they were
collectively worth 0.0005 log loss; they are still in `config.yaml`, commented out.

Two traps worth recording. First, the old 7-stat list was credited to
`greedy_forward_selection()`, but that run had the leaky `adj_*` in its candidate pool
and picked `adj_net_rating` first — so the shipped feature set had been selected under
leakage. Re-running with `adj_*` excluded picks a *different* eight stats that perform
identically. Second, greedy improves 0.4449 → 0.4380 across its 7 added stats on the
268-game holdout, and **none of that survives on 667 games**: past step 1 it is fitting
noise in a small sample. That is the same trap the calibration work fell into twice.

Honest accounting of the switch: log loss on the 268-game holdout went 0.455 → 0.458 and
accuracy 77.6% → 76.1%, while correct 2026 picks went 47 → 48. Mixed and small in every
direction, which is what a tie looks like. The reason to prefer two features is not
accuracy — it is five fewer coverage and NaN failure modes, and a config that no longer
implies those stats are earning their place.

**Elo is deliberately absent.** `RatingsApi.get_elo` looks like a huge win (log loss
0.488 and 77.5% accuracy *alone*) and is pure leakage: like every CBBD ratings endpoint
it takes no `season_type`, so its end-of-season number already contains the tournament.
Regress it on `rs_adj_net` and the residual tracks tournament wins at r=+0.292,
monotonically from −12 Elo at 0 wins to **+155 at 6 wins**; the same residual test on
`rs_adj_net` gives r=+0.026, i.e. nothing. Rebuilt honestly from regular-season games
only, Elo scores **0.579** — significantly *worse* than the default (t=+2.68, p=0.008),
because Elo consumes only win/loss where adjusted efficiency consumes points per
possession. That residual-versus-outcome test is the reusable tool here: run it on any
new rating before believing it.

### Antisymmetry

A matchup model must satisfy `P(A beats B) = 1 − P(B beats A)`. This is guaranteed
structurally, not approximately:

- features are pure differences (`teamA_stat − teamB_stat`)
- each game is emitted **twice**, once per orientation, with location negated
- the logistic model is fit with `fit_intercept=False`
- the calibration map is symmetrized: `g(p) → (g(p) + 1 − g(1−p)) / 2`
- probability clipping is symmetric

Verified at `max |P(A>B) + P(B>A) − 1| ≈ 4e-16`.

The symmetrized map is worth a note. Mirrored training rows already make a fitted
calibrator very nearly symmetric, but "very nearly" is not a guarantee — isotonic
regression is a step function whose steps need not land symmetrically. Averaging the
map against its own reflection makes the property exact for *any* calibrator, at no
cost.

### Calibration — where you fit it matters more than which one you pick

The calibrator turns raw classifier scores into probabilities you can compound six
rounds deep. It used to be fit on one held-out season (`calibration_season`), which
was wrong twice over: those rows are ~99% **regular season**, where season-aggregate
features partly encode their own outcome — so the model looks well calibrated there —
and `calibration_season: 2024` was also *inside* `seasons_train`, so the calibrator
saw in-sample predictions, exactly where overconfidence is invisible.

The result was a model that was overconfident on favourites despite being
"calibrated": across 335 held-out tournament games it predicted 0.94 where 0.90 was
observed, and 0.78 where 0.72–0.75 was observed.

`calibration_fit: tournament_oof` fixes both. It fits the map on **leave-one-season-out
predictions of the tournament games inside the training seasons** — honest, because no
prediction comes from a model that saw its own season, and drawn from the population
the bracket actually runs on. That is ~1,000 rows, and it costs one extra classifier
fit per training season.

Measured over 10 seasons of held-out tournament games (667 games). The primary metric
is the count-weighted `|predicted − observed|` gap in the two most confident bins.

**Under the 7-stat feature set this project used to ship**, the arms separated clearly
and `tournament_oof` won: isotonic/oof 0.009, platt/oof 0.014, platt/holdout 0.025,
none 0.032, isotonic/holdout *(the old default)* 0.036. The old default was **worse than
no calibration at all**, which is what motivated the change.

**Under the current 2-stat default the arms converge to a statistical tie**, and the
honest thing is to say so:

| calibration | fit on | top-bin gap | 95% CI |
|---|---|---|---|
| **platt** | **out-of-fold tournament** *(current)* | **0.029** | [0.006, 0.069] |
| isotonic | out-of-fold tournament | 0.027 | [0.007, 0.067] |
| none | — | 0.021 | [0.005, 0.063] |
| isotonic | held-out season *(old default)* | 0.014 | [0.005, 0.060] |

A paired bootstrap over 667 games puts every difference against the current default
inside its confidence interval — P(better) runs 0.53 to 0.65, all CIs spanning zero. The
apparent reversal of the old ordering is noise; the spread here (0.015) is half the
±0.031 CI half-width the original bootstrap measured.

There is a mechanism behind the convergence, and it is not mysterious. Dropping five
near-zero features made the **raw** model better calibrated on its own — uncalibrated
top-bin gap fell from 0.032 to 0.021 — so there is simply less left for any map to fix,
and a map fit on ~1,000 tournament rows starts contributing more noise than correction.

`platt + tournament_oof` stays the default anyway, on the argument rather than the
scoreboard: fitting on out-of-fold predictions drawn from the population you actually
predict cannot be worse *in expectation*, it keeps the 63 bracket games on 63 distinct
probabilities (isotonic's steps collapsed them to 17), and it leaves the clip unbound.
If you prefer, `calibration: none` costs nothing measurable here.

Effect on the 2026 bracket: Duke's title odds are 24.9%, down from 30.2% under the old
isotonic/held-out-season setup. That is *reported*, never optimized — there is no ground
truth for what a 1-seed's title odds should be, and 2026 was a genuinely top-heavy field
(mean tournament rating gap 13.5 vs ~10.6 pre-2025). Tuning toward the oft-quoted 15–25%
band would be fitting a prior, not fixing a defect.

### Upsets are not compressed

A model that under-produces upsets would be a serious problem for a pool bracket,
and it *looks* like this one does. Read the 2026 bracket and its 14-seeds average
7.0% against a commonly cited ~15%, its 12-seeds 24.4% against ~35%.

That reading is wrong, and the error is instructive: it compares **one** field to a
40-year average. 2026 was genuinely top-heavy — mean tournament rating gap 13.5
against ~10.6 pre-2025 — so its 14-seeds deserved worse chances than a typical
year's. Pool all 11 seasons of held-out games and the compression disappears.
`analysis.seed_matchup_table(ctx)`, 320 first-round games:

| Matchup | n | predicted | observed | observed 95% CI | historical |
|---|---|---|---|---|---|
| 1 v 16 | 40 | 0.033 | 0.050 | [0.014, 0.165] | 0.013 |
| 2 v 15 | 40 | 0.073 | 0.075 | [0.026, 0.199] | 0.064 |
| 3 v 14 | 40 | 0.134 | 0.100 | [0.040, 0.231] | 0.147 |
| 4 v 13 | 40 | 0.202 | 0.150 | [0.071, 0.291] | 0.205 |
| 5 v 12 | 40 | 0.288 | 0.325 | [0.201, 0.480] | 0.353 |
| 6 v 11 | 40 | 0.381 | 0.525 | [0.375, 0.671] | 0.378 |
| 7 v 10 | 40 | 0.436 | 0.350 | [0.221, 0.505] | 0.391 |
| 8 v 9 | 40 | 0.485 | 0.625 | [0.470, 0.758] | 0.506 |

The model's prediction sits inside the observed interval in **all eight**, and
inside every seed-differential bucket across all rounds as well. Aggregated, given
the model's own probabilities: 620 tournament games, 176.1 expected underdog wins
against 172 actual (p=0.755); restricted to first-round games with a seed gap of 7
or more — the cells supposedly worst affected — 29.2 expected against 28 actual
(**p=0.920**).

So **seed-based blending toward historical base rates is declined on evidence**, not
just on principle. There is no error to correct, and injecting seed as an input the
model deliberately avoids would create one.

Two things worth keeping from this. The published rates are a *reference*, never a
target: `HISTORICAL_R64_UPSET_RATE` is a labelled constant precisely so nobody fits
to it. And run the diagnostic with its default `loso=True` — at `loso=False` each
cell holds 8 games, every observed rate is a multiple of 0.125, and the intervals
are ±0.32, which is how this looked like a defect in the first place.

### Probability clipping

Calibration can saturate — isotonic returns *exactly* 1.000 for a lopsided matchup,
which would make a 16-over-1 upset literally impossible in simulation. Real 16-seeds
win about 1.3% of the time, so `prob_clip: 0.01` bounds every probability to
`[0.01, 0.99]`. Under the current defaults it binds on **zero** of the 63 bracket games
(it bound on 5 under the old isotonic/held-out-season setup), so it is now a guard
rather than an active part of several predictions.

---

## Ownership (Phase 2)

CBBD has no ownership data, so everything routes through one CSV contract:

```csv
team,round,pick_pct
Houston,R32,96.2
Houston,CHAMP,18.9
```

`pick_pct` is **the percentage of entries with that team REACHING that round**. Rounds
are `R32, S16, E8, F4, NCG, CHAMP`, where `NCG` means "plays in the title game" and
`CHAMP` means "wins it". If `NCG` is absent it is interpolated as `sqrt(F4 × CHAMP)`.

Three sources, switched by `ownership_source`:

- **`proxy`** (default) — estimates ownership from seed, then differentiates *within*
  each seed line using the final regular-season AP poll. This is what lets the entire
  Phase 2 pipeline run today, in the off-season, with no live data. See below.
- **`espn`** — scrapes ESPN's Who Picked Whom. **Untested until March**: the page is
  taken down out of season (it 404s right now) and is a JavaScript app, so its exact
  shape cannot be confirmed yet. It is isolated behind the same interface, so a
  failure costs you nothing but a fallback to `proxy`.
- **`csv`** — your own file from ESPN, Yahoo, or anywhere else.

### Two things the proxy used to get wrong

**It was flat inside a seed line.** Seed alone gave all four 1-seeds identical pick
share at every round — for 2026, Duke and Florida both at 15.0% to win the title
against true odds of 24.9% and 7.0%. Leverage computed against that was largely
measuring the proxy's own flatness.

The fix tilts the proxy by a **public-attention** score from the final
regular-season AP poll: normalized poll points plus first-place votes, because points
saturate at the top (Duke's 1418 and Florida's 1221 are only 1.16× apart, which
cannot explain a several-fold difference in title picks) while first-place votes are
exactly the consensus-favourite signal a champion pick asks about. Strength is the
`ownership_tilt` knob; `0` restores seed-only. The tilt applies per round, so it
compounds — R32 stays flat and near-universal for 1-seeds while champion picks spread.

It has to be the *poll* and not our own ratings. Leverage is (true odds − pick share),
so deriving pick share from our model would collapse leverage into a deterministic
function of our own odds and make the whole Phase 2 edge an artifact of the transform.
The poll is genuinely independent: it orders the 2026 1-seeds Duke > Arizona >
Michigan > Florida, while the model says Duke > Michigan > Arizona > Florida.

**The reported number was not the number being simulated.** `pick_pct` is a *marginal*
("x% of entries have this team reaching the E8"), but `simulate_field` consumes
ownership as a per-matchup *weight*, `p = w_i/(w_i+w_j)`. Feeding a marginal in
directly is a category error: the simulated field put 19.7% of entries on Duke to win
the 2026 title against a stated 15.0%, and 3-seeds came out **3× lower** than stated.
That gap reversed the leverage ranking — Duke looked like the biggest edge when
Illinois was.

Two changes fix it. `_ownership_weights` now converts marginals to **conditional
survival odds**, so `p = w_i/(w_i+w_j)` is the odds-ratio combination of the two
teams' rates. And `leverage_table` reports `implied_pick_pct()` — exact bracket
propagation of those same weights — instead of the stated input. Implied now matches
the Monte-Carlo field to **0.05 percentage points** (it was ~5), every value is a
probability, and each round sums to the right number of teams with no renormalization.

Be precise about what the odds conversion buys, because the obvious summary
statistic points the wrong way. On *mean absolute error against the stated
marginals* the old raw-marginal version is closer (1.45pp vs 3.26pp) — that average
is dominated by the R32 round, where 1-seeds sit near 99% and a point of error means
nothing. What the odds fix is the deep rounds and the mid seeds, which is the only
part leverage is computed from. As a fraction of stated CHAMP share:

| Seed line | 3 | 4 | 5 |
|---|---|---|---|
| marginals *(bug)* | 0.36× | 0.11× | 0.03× |
| odds *(now)* | 0.66× | 0.53× | 0.42× |

A 5-seed at 0.03× of its stated title share means the simulated field essentially
never picks one, so any leverage computed against it is fiction. This is also why
the test suite pins the deep-round ratios and deliberately does **not** assert that
implied is close to stated — that assertion would have rewarded the bug.

Worth knowing: stated marginals can never be reproduced exactly, and that is a
property of the input, not a bug in the propagation. Marginal reach rates are not a
self-consistent specification of a bracket-filling process — two teams meeting in a
game have conditional rates that need not be compatible. So the honest thing to show a
user is what the field actually does, which is what the leverage table now shows.

---

## How the pool optimizer works

1. **Leverage** — compare each team's true odds (Phase 1) against its pick rate.
   Positive leverage means the public under-picks a team relative to its real chances;
   that is where equity comes from. Negative means over-owned chalk, which buys you
   nothing because everyone already has it.
2. **Field simulation** — generate `pool.size − 1` opponent brackets. Each is built by
   walking the real bracket tree, so it is internally consistent by construction: a
   team can only be picked to win in round r+1 if that same bracket already had it
   winning in round r. At each game the winner is sampled proportional to the two
   teams' ownership at the round being played.
3. **Outcome simulation** — sample true tournaments from the Phase 1 model.
4. **Scoring** — score you and every opponent against the *same* sampled outcome,
   using `pool.scoring` plus the optional upset bonus. Ties are handled explicitly: a
   k-way tie for first counts as 1/k of a win and splits the prize.
5. **Optimization** — the space is 2⁶³ brackets, so it never brute-forces. It builds a
   candidate pool (chalk, brackets sampled from the model, and contrarian brackets
   built around each high-leverage team), then evaluates every candidate against the
   *same* stored fields and outcomes so differences are real rather than noise.

### Contrarianism is not a knob

How contrarian to go falls out of the arithmetic — pool size, payout shape, and
scoring determine how many people you must beat at once. Measured on the 2026 field
with proxy ownership:

| Pool size | Best bracket | Champion | P(win) best | P(win) chalk | edge |
|---|---|---|---|---|---|
| 5 | `chalk` | Duke (1) | 0.421 | 0.421 | +0.000 |
| 20 | `champ_Michigan` | Michigan (1) | 0.134 | 0.131 | +0.003 |
| 50 | `f4_Louisville` | Michigan (1) | 0.069 | 0.057 | +0.012 |
| 100 | `champ_Illinois` | **Illinois (3)** | 0.054 | 0.029 | +0.025 |
| 500 | `champ_Illinois` | **Illinois (3)** | 0.021 | 0.009 | +0.012 |
| 1000 | `champ_Illinois` | **Illinois (3)** | 0.011 | 0.003 | +0.009 |
| 2000 | `champ_Louisville` | **Louisville (6)** | 0.010 | 0.002 | +0.008 |

Small pool → stay near chalk; at 5 entrants the optimizer *returns chalk itself* with an
edge of exactly zero, because beating four people needs no gimmick. Large
winner-take-all → it reaches further down the bracket, to a 3-seed with 4.8× leverage
(7.0% true odds vs 1.4% owned), and by 2000 entrants to a 6-seed. Nothing was configured
to make that happen; it is the arithmetic of having to beat everyone at once.

These numbers have moved three times now — the ratings leak, the ownership proxy, and
the feature-set trim — so treat any absolute figure here as tied to the current model
rather than as a standing fact. `notebooks/05` regenerates the table.

`pool.explain()` prints which leverage picks drove the recommendation and compares it
against chalk directly.

---

## Project layout

```
march-madness-model/
├── config.yaml              # the control panel
├── .env                     # your API key (gitignored)
├── data/
│   ├── raw/                 # cached API responses (gitignored, but back it up)
│   ├── processed/           # feature matrices, simulation output
│   └── inputs/              # field CSV, alias map, ownership CSV
├── src/
│   ├── config.py            # loads + validates config.yaml
│   ├── cbbd_client.py       # API wrapper, disk cache, live-call counter
│   ├── names.py             # team-name normalization + alias map
│   ├── data.py              # assembles games/stats/ratings; the STAT REGISTRY
│   ├── ratings.py           # leak-free adjusted efficiency (ridge on box scores)
│   ├── features.py          # difference features, mirroring, NaN policy
│   ├── model.py             # train, calibrate, evaluate, predict_matchup
│   ├── analysis.py          # correlations, importances, feature sweeps
│   ├── bracket.py           # field construction + Monte Carlo (Phase 1)
│   ├── ownership.py         # proxy / ESPN / CSV ownership (Phase 2)
│   └── pool.py              # field simulation + pool-win optimization (Phase 2)
└── notebooks/               # thin: they import from src/ and plot
```

All logic lives in `src/`. Notebooks only call it, so you can open any one and run it
top to bottom.

---

## Things that will bite you

**Team names.** Three sources disagree — CBBD says "Connecticut", ESPN says "UConn".
`names.canonical()` normalizes, and `names.reconcile()` **warns loudly with the actual
names** rather than silently dropping teams. Add fixes to `data/inputs/aliases.csv`,
then call `names.clear_cache()`.

Two traps already handled: `St.` means *Saint* at the front of a name but *State* at
the end (`Grambling St.`), and "College"/"University" must **not** be stripped —
Boston College and Boston University are different schools, and collapsing them
silently gave both the same ratings until a collision guard caught it.

**Non-D-I teams.** `/stats/team/season` returns every team a D-I school played,
including ~336 non-D-I opponents with as few as one game. These are filtered out by
`min_games` — a 1-game team has meaningless season aggregates.

**Missing stats.** `check_stat_coverage()` refuses to run if a configured stat is
entirely absent for a season you need. This is why `srs_rating` is commented out:
CBBD publishes no SRS for the most recent season, and imputing it would silently
replace a real signal with a constant. NaNs are never allowed to become zeros — the
imputer raises instead.

**Neutral courts.** Location is a signed feature (+1 home / 0 neutral / −1 away) and
every tournament prediction sets it to 0. Note that at neutral sites CBBD lists the
*higher seed* as the home team, which is why the neutral-site home win rate is 0.61
rather than 0.50 — that is seeding, not home advantage.

**The 3,000-row cap.** `/games` returns at most 3,000 rows per call and a D-I regular
season is ~5,800 games, so game pulls are chunked by month. An unchunked call
truncates silently.

---

## Predicting a future season

For a tournament that has not been played, CBBD has no postseason games, so
`build_field_from_api` cannot reconstruct the field. Create
`data/inputs/field_<year>.csv` by hand with columns `team, seed, region,
play_in_flag`, set `season_predict`, and pass the Final Four region pairing explicitly
to `build_bracket`. Everything else is unchanged.
