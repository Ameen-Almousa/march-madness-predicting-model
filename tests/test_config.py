"""config.yaml validation.

Every guard here exists because the corresponding mistake is silent. A config
that trains on the test season still produces a plausible-looking log loss; a
calibrator fit on training data still returns probabilities. The point of these
tests is that the failure stays loud, and that the message names the bad key so
the next person does not have to read src/config.py to understand it.
"""

from __future__ import annotations

import pytest

from src.config import ConfigError, load_config
from src.data import UnknownStatError


def test_base_config_is_valid(write_config):
    cfg = load_config(write_config())
    assert cfg.features.active_stats() == ["rs_adj_off_rating", "rs_adj_def_rating"]
    assert cfg.calibration_fit == "tournament_oof"


def test_test_season_in_training_is_rejected(write_config):
    """The mistake that would invalidate every metric the project reports."""
    path = write_config(seasons_train=[2015, 2016, 2019], test_season=2019)
    with pytest.raises(ConfigError, match="test_season"):
        load_config(path)


def test_calibration_season_equal_to_test_season_is_rejected(write_config):
    path = write_config(calibration_season=2019, test_season=2019)
    with pytest.raises(ConfigError, match="calibration_season"):
        load_config(path)


def test_holdout_calibration_inside_training_is_rejected(write_config):
    """This exact overlap shipped undetected: calibration_season was also a
    training season, so the calibrator saw in-sample predictions -- precisely
    where a model's overconfidence is invisible."""
    path = write_config(
        seasons_train=[2015, 2016, 2018],
        calibration_season=2018,
        calibration_fit="holdout_season",
    )
    with pytest.raises(ConfigError, match="seasons_train"):
        load_config(path)


def test_tournament_oof_ignores_the_overlap(write_config):
    """Same overlap is harmless under tournament_oof, which never reads
    calibration_season. The guard must not fire spuriously."""
    path = write_config(
        seasons_train=[2015, 2016, 2018],
        calibration_season=2018,
        calibration_fit="tournament_oof",
    )
    assert load_config(path).calibration_fit == "tournament_oof"


def test_empty_feature_list_is_rejected(write_config):
    with pytest.raises(ConfigError, match="features.stats"):
        load_config(write_config(**{"features.stats": []}))


def test_duplicate_features_are_rejected(write_config):
    path = write_config(**{"features.stats": ["rs_adj_off_rating", "rs_adj_off_rating"]})
    with pytest.raises(ConfigError, match="duplicate"):
        load_config(path)


def test_exclude_adjusted_leaving_no_features_is_rejected(write_config):
    """The default list is only the two rs_adj_* stats, so exclude_adjusted
    would empty it. Silently training on zero features would be far worse than
    failing here."""
    path = write_config(**{"features.exclude_adjusted": True})
    with pytest.raises(ConfigError, match="exclude_adjusted"):
        load_config(path)


def test_exclude_adjusted_is_fine_when_box_stats_remain(write_config):
    path = write_config(
        **{
            "features.stats": ["rs_adj_off_rating", "off_ft_rate"],
            "features.exclude_adjusted": True,
        }
    )
    assert load_config(path).features.active_stats() == ["off_ft_rate"]


def test_unknown_stat_names_the_valid_options(write_config):
    """An unknown stat must not fail obscurely deep in a merge."""
    path = write_config(**{"features.stats": ["rs_adj_off_rating", "nonsense_stat"]})
    cfg = load_config(path)          # config load does not validate stat names
    with pytest.raises(UnknownStatError) as e:
        from src import data

        data.validate_stats(cfg.features.stats)
    assert "nonsense_stat" in str(e.value)
    assert "rs_adj_off_rating" in str(e.value), "the error should list valid names"


@pytest.mark.parametrize("split", [[0.6, 0.3], [0.5, 0.3, 0.1], [1.0, 0.5]])
def test_top_n_split_must_sum_to_one(write_config, split):
    path = write_config(**{"pool.payout": "top_n", "pool.top_n": {"n": len(split),
                                                                 "split": split}})
    with pytest.raises(ConfigError):
        load_config(path)


@pytest.mark.parametrize("clip", [-0.1, 0.5, 0.9])
def test_prob_clip_range(write_config, clip):
    with pytest.raises(ConfigError, match="prob_clip"):
        load_config(write_config(prob_clip=clip))


def test_prob_clip_zero_is_allowed(write_config):
    assert load_config(write_config(prob_clip=0.0)).prob_clip == 0.0


@pytest.mark.parametrize(
    "key,bad",
    [("model", "randomforest"), ("calibration", "beta"),
     ("calibration_fit", "whatever"), ("na_strategy", "zero"),
     ("ownership_source", "yahoo")],
)
def test_choice_fields_reject_unknown_values(write_config, key, bad):
    with pytest.raises(ConfigError, match=key):
        load_config(write_config(**{key: bad}))


def test_missing_required_key_names_it(write_config):
    with pytest.raises(ConfigError, match="seasons_train"):
        load_config(write_config(_delete=["seasons_train"]))


def test_n_simulations_floor(write_config):
    with pytest.raises(ConfigError, match="n_simulations"):
        load_config(write_config(n_simulations=10))


@pytest.mark.parametrize("tilt", [-0.5, 2.5])
def test_ownership_tilt_range(write_config, tilt):
    with pytest.raises(ConfigError, match="ownership_tilt"):
        load_config(write_config(ownership_tilt=tilt))


def test_missing_file_is_reported_clearly(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "does_not_exist.yaml")
