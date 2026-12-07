"""Feature engineering: no leakage, correct labels."""
import pandas as pd

from src import config
from src.features import FeatureBuilder, feature_columns, make_dataset
from tests._data import MATCHES


def test_no_leakage_from_own_or_future_results():
    k = 300
    base = FeatureBuilder().build(MATCHES)
    altered = MATCHES.copy()
    altered.loc[k, "FTHG"] += 5                    # pretend the home side scored 5 more
    changed = FeatureBuilder().build(altered)
    # every match up to and INCLUDING k must be unaffected by k's result
    pd.testing.assert_frame_equal(base.iloc[: k + 1], changed.iloc[: k + 1])
    # later matches should be affected, proving the test is sensitive
    assert not base.iloc[k + 1:].equals(changed.iloc[k + 1:])


def test_dataset_shape_and_target():
    df, _ = make_dataset(MATCHES)
    feats = feature_columns(df)
    assert len(df) == len(MATCHES) and len(feats) > 20
    assert set(df["y"].unique()) == {0, 1, 2}
    assert not any(c in feats for c in ["FTHG", "FTAG", "FTR", "y"])


def test_stage_and_leg_labels():
    ko = MATCHES[MATCHES["is_knockout"] == 1]
    assert set(ko["stage"]) == set(config.KNOCKOUT_STAGES)
    assert set(ko[ko.stage == "final"]["leg"]) == {0}
    assert set(ko[ko.stage == "qf"]["leg"]) == {1, 2}
    assert (MATCHES[MATCHES.stage == "final"]["neutral"] == 1).all()


def test_missing_seasons_reset_stale_form():
    # drop 2024 and 2025 so 2023 is followed directly by the current season
    gap = MATCHES[~MATCHES["season"].isin([2024, 2025])].reset_index(drop=True)
    feats = FeatureBuilder().build(gap)
    new_season = gap["season"] == config.CURRENT_SEASON
    first_day = new_season & (gap["Date"] == gap.loc[new_season, "Date"].min())
    veterans = first_day & (feats["h_games"] > 0)           # clubs seen before the gap
    assert veterans.sum() > 0
    assert feats.loc[veterans, "h_gf5"].isna().all()         # old form was forgotten
