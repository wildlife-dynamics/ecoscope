from importlib.resources import files

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
import pytest
from shapely.geometry import LineString

from ecoscope.platform.mock_loaders import load_parquet
from ecoscope.platform.tasks.analysis._summary import (
    CoverageSummaryParam,
    NightDayRatioSummaryParam,
    RatioOperand,
    RatioSummaryParam,
    StatSummaryParam,
    UniqueSummaryParam,
    summarize_df,
)


@pytest.fixture
def sample_dataframe():
    data = {"A": [1, 2, 3, 4, 5], "B": [5, 4, 3, 2, 1], "C": [10, 20, 30, 40, 50]}
    return pd.DataFrame(data)


@pytest.fixture
def coverage_trajectories():
    # Two rangers, each with two overlapping LineString segments near the equator.
    return gpd.GeoDataFrame(
        {
            "ranger": ["A", "A", "B", "B"],
            "geometry": [
                LineString([(0.0, 0.0), (0.1, 0.0)]),
                LineString([(0.05, 0.0), (0.15, 0.0)]),  # overlaps the first
                LineString([(1.0, 1.0), (1.1, 1.0)]),
                LineString([(1.1, 1.0), (1.2, 1.0)]),
            ],
        },
        crs="EPSG:4326",
    )


@pytest.fixture
def trajectories():
    return load_parquet(
        files("ecoscope.platform.tasks.preprocessing") / "relocations-to-trajectory.example-return.parquet"
    )


def test_summarize_df_sum(sample_dataframe):
    summary_params = [
        StatSummaryParam(display_name="Sum of A", aggregator="sum", column="A"),
        StatSummaryParam(display_name="Min of A", aggregator="min", column="A"),
        StatSummaryParam(display_name="Max of A", aggregator="max", column="A"),
        StatSummaryParam(display_name="Mean of A", aggregator="mean", column="A"),
        StatSummaryParam(display_name="Median of A", aggregator="median", column="A"),
        StatSummaryParam(display_name="Count of A", aggregator="count", column="A"),
        StatSummaryParam(display_name="Sum of B", aggregator="sum", column="B"),
    ]
    result = summarize_df(sample_dataframe, summary_params)
    assert result.loc[0, "Sum of A"] == 15
    assert result.loc[0, "Min of A"] == 1
    assert result.loc[0, "Max of A"] == 5
    assert result.loc[0, "Mean of A"] == 3
    assert result.loc[0, "Median of A"] == 3
    assert result.loc[0, "Count of A"] == 5
    assert result.loc[0, "Sum of B"] == 15


def test_summarize_df_groupby(sample_dataframe):
    sample_dataframe["Group"] = ["X", "X", "Y", "Y", "Y"]
    summary_params = [StatSummaryParam(display_name="Sum of A", aggregator="sum", column="A")]
    result = summarize_df(sample_dataframe, summary_params, groupby_cols=["Group"])
    assert result.loc["X", "Sum of A"] == 3
    assert result.loc["Y", "Sum of A"] == 12


@pytest.mark.parametrize("groupby_cols", [["Group"], ["Group", "B"]])
@pytest.mark.parametrize("reset_index", [False, True])
def test_summarize_df_groupby_of_no_rows_has_the_shape_of_a_grouped_summary(
    sample_dataframe, groupby_cols, reset_index
):
    sample_dataframe["Group"] = ["X", "X", "Y", "Y", "Y"]
    summary_params = [
        StatSummaryParam(display_name="Sum of A", aggregator="sum", column="A"),
        StatSummaryParam(display_name="Count of A", aggregator="count", column="A"),
    ]
    full = summarize_df(sample_dataframe, summary_params, groupby_cols=groupby_cols, reset_index=reset_index)
    empty = summarize_df(sample_dataframe.iloc[0:0], summary_params, groupby_cols=groupby_cols, reset_index=reset_index)
    assert len(empty) == 0
    assert list(empty.columns) == list(full.columns) and list(empty.index.names) == list(full.index.names)


def test_summarize_df_with_units(sample_dataframe):
    summary_params = [
        StatSummaryParam(
            display_name="Sum of A",
            aggregator="sum",
            column="A",
            convert_units=True,
            original_unit="m",
            new_unit="km",
            decimal_places=3,
        )
    ]
    result = summarize_df(sample_dataframe, summary_params)
    assert result.loc[0, "Sum of A"] == 0.015


def test_summarize_df_unique(sample_dataframe):
    sample_dataframe["Group"] = ["X", "X", "Y", "Y", "Y"]
    summary_params = [UniqueSummaryParam(display_name="Groups", aggregator="unique", column="Group")]
    result = summarize_df(sample_dataframe, summary_params)
    assert result.loc[0, "Groups"] == "X, Y"


def test_summarize_df_unique_groupby(sample_dataframe):
    sample_dataframe["Group"] = ["X", "X", "Y", "Y", "Y"]
    summary_params = [UniqueSummaryParam(display_name="A Values", aggregator="unique", column="A")]
    result = summarize_df(sample_dataframe, summary_params, groupby_cols=["Group"])
    assert result.loc["X", "A Values"] == "1, 2"
    assert result.loc["Y", "A Values"] == "3, 4, 5"


def test_summarize_df_decimal_places_zero():
    df = pd.DataFrame({"A": [1, 2, 2]})
    summary_params = [StatSummaryParam(display_name="Mean of A", aggregator="mean", column="A", decimal_places=0)]
    result = summarize_df(df, summary_params)
    assert result.loc[0, "Mean of A"] == 2.0


def test_stat_summary_param_decimal_places_none_is_valid():
    param = StatSummaryParam(display_name="Start", aggregator="min", column="started_at", decimal_places=None)
    assert param.decimal_places is None


def test_summarize_df_decimal_places_none_skips_rounding():
    df = pd.DataFrame({"started_at": pd.to_datetime(["2024-01-01 08:00", "2024-01-02 09:00", "2024-01-03 10:00"])})
    summary_params = [
        StatSummaryParam(display_name="Start", aggregator="min", column="started_at", decimal_places=None),
        StatSummaryParam(display_name="End", aggregator="max", column="started_at", decimal_places=None),
    ]
    result = summarize_df(df, summary_params)
    assert result.loc[0, "Start"] == pd.Timestamp("2024-01-01 08:00")
    assert result.loc[0, "End"] == pd.Timestamp("2024-01-03 10:00")


def test_summarize_df_with_missing_column(sample_dataframe):
    with pytest.raises(ValueError):
        StatSummaryParam(display_name="Sum of A", aggregator="sum")


def test_summarize_df_with_missing_unit(sample_dataframe):
    with pytest.raises(ValueError):
        StatSummaryParam(display_name="Sum of A", aggregator="sum", column="A", convert_units=True, original_unit="m")


def test_units_without_convert_units_flag_still_convert():
    # specs written before the Convert Units checkbox pass units directly
    param = StatSummaryParam.model_validate(
        {"display_name": "Sum of A", "aggregator": "sum", "column": "A", "original_unit": "m", "new_unit": "km"}
    )
    assert param.convert_units
    assert param.original_unit is not None and param.new_unit is not None


def test_single_unit_without_convert_units_flag_raises():
    with pytest.raises(ValueError):
        StatSummaryParam.model_validate(
            {"display_name": "Sum of A", "aggregator": "sum", "column": "A", "original_unit": "m"}
        )


def test_summarize_df_night_day_ratio(trajectories):
    summary_params = [
        NightDayRatioSummaryParam(
            display_name="Night Day Ratio",
            aggregator="night_day_ratio",
            decimal_places=2,
        ),
        StatSummaryParam(
            display_name="Total Dist Km",
            aggregator="sum",
            column="dist_meters",
            convert_units=True,
            original_unit="m",
            new_unit="km",
            decimal_places=2,
        ),
    ]
    result = summarize_df(trajectories, summary_params)
    assert result.loc[0, "Total Dist Km"] == 2242.49
    assert result.loc[0, "Night Day Ratio"] == 1.02


def test_summarize_df_coverage_merged_le_unmerged(coverage_trajectories):
    summary_params = [
        CoverageSummaryParam(display_name="Merged", aggregator="coverage_area", merged=True, decimal_places=6),
        CoverageSummaryParam(display_name="Unmerged", aggregator="coverage_area", merged=False, decimal_places=6),
    ]
    result = summarize_df(coverage_trajectories, summary_params)
    assert result.loc[0, "Merged"] > 0
    assert result.loc[0, "Merged"] <= result.loc[0, "Unmerged"]


def test_summarize_df_coverage_scales_with_swath(coverage_trajectories):
    def unmerged(swath):
        params = [
            CoverageSummaryParam(
                display_name="Unmerged",
                aggregator="coverage_area",
                merged=False,
                swath_width_meters=swath,
                decimal_places=6,
            )
        ]
        return summarize_df(coverage_trajectories, params).loc[0, "Unmerged"]

    # Buffered-line area is dominated by length * width, so doubling the swath
    # roughly doubles the covered area.
    assert unmerged(1000.0) == pytest.approx(2 * unmerged(500.0), rel=0.05)


def test_summarize_df_ratio_with_scale():
    df = pd.DataFrame({"event_type": ["a", "b", "c", "d"], "timespan_seconds": [1800.0, 1800.0, 3600.0, 0.0]})
    summary_params = [
        RatioSummaryParam(
            display_name="Events per Hour",
            aggregator="ratio",
            numerator=RatioOperand(aggregator="count", column="event_type"),
            denominator=RatioOperand(aggregator="sum", column="timespan_seconds"),
            scale=3600.0,
        )
    ]
    result = summarize_df(df, summary_params)
    # 4 events over 7200 seconds -> 2 per hour
    assert result.loc[0, "Events per Hour"] == 2.0


def test_summarize_df_ratio_is_ratio_of_sums_per_group():
    df = pd.DataFrame(
        {
            "Group": ["X", "X", "Y"],
            "num": [2.0, 2.0, 1.0],
            "den": [1.0, 3.0, 2.0],
        }
    )
    summary_params = [
        RatioSummaryParam(
            display_name="Rate",
            aggregator="ratio",
            numerator=RatioOperand(aggregator="sum", column="num"),
            denominator=RatioOperand(aggregator="sum", column="den"),
        )
    ]
    result = summarize_df(df, summary_params, groupby_cols=["Group"])
    # sum(num)/sum(den), not the mean of per-row ratios (which would be 1.33 for X)
    assert result.loc["X", "Rate"] == 1.0
    assert result.loc["Y", "Rate"] == 0.5


def test_summarize_df_ratio_zero_denominator_is_na():
    df = pd.DataFrame({"Group": ["X", "Y"], "num": [1.0, 1.0], "den": [0.0, 2.0]})
    summary_params = [
        RatioSummaryParam(
            display_name="Rate",
            aggregator="ratio",
            numerator=RatioOperand(aggregator="sum", column="num"),
            denominator=RatioOperand(aggregator="sum", column="den"),
        )
    ]
    result = summarize_df(df, summary_params, groupby_cols=["Group"])
    assert pd.isna(result.loc["X", "Rate"])
    assert result.loc["Y", "Rate"] == 0.5


def test_summarize_df_ratio_sum_numerator_skips_nan_rows():
    df = pd.DataFrame(
        {
            "number_of_animals": [None, None, 2.0, 3.0],
            "timespan_seconds": [3600.0, 3600.0, None, None],
        }
    )
    summary_params = [
        RatioSummaryParam(
            display_name="Animals per Hour",
            aggregator="ratio",
            numerator=RatioOperand(aggregator="sum", column="number_of_animals"),
            denominator=RatioOperand(aggregator="sum", column="timespan_seconds"),
            scale=3600.0,
        )
    ]
    result = summarize_df(df, summary_params)
    assert result.loc[0, "Animals per Hour"] == 2.5


def test_summarize_df_coverage_groupby(coverage_trajectories):
    summary_params = [
        CoverageSummaryParam(display_name="Merged", aggregator="coverage_area", merged=True, decimal_places=6),
    ]
    result = summarize_df(coverage_trajectories, summary_params, groupby_cols=["ranger"])
    assert len(result) == 2  # one row per ranger
    assert (result["Merged"] > 0).all()


def test_summarize_df_sum_blank_if_all_nan():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [float("nan"), float("nan"), 2.0]})
    blank = StatSummaryParam(display_name="blank", aggregator="sum", column="v", blank_if_all_nan=True)
    zero = StatSummaryParam(display_name="zero", aggregator="sum", column="v")
    out = summarize_df(df, [blank, zero], groupby_cols=["g"])
    assert pd.isna(out.loc["a", "blank"]) and out.loc["a", "zero"] == 0.0
    assert out.loc["b", "blank"] == 2.0 and out.loc["b", "zero"] == 2.0
