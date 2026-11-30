import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from ecoscope.platform.indexes import Month, TemporalGrouper
from ecoscope.platform.tasks.groupby import split_groups
from ecoscope.platform.tasks.transformation import add_temporal_index
from ecoscope.platform.tasks.transformation._filter import (
    ComparisonOperator,
    filter_df,
)


@pytest.fixture
def df():
    return pd.DataFrame({"A": [1, 2, 3, 4, 5], "B": [5, 4, 3, 2, 1]})


def test_filter_equal(df):
    result = filter_df(df, "A", ComparisonOperator.EQUAL, 3)
    expected = df[df["A"] == 3]
    pd.testing.assert_frame_equal(result, expected)


def test_filter_ge(df):
    result = filter_df(df, "A", ComparisonOperator.GE, 3)
    expected = df[df["A"] >= 3]
    pd.testing.assert_frame_equal(result, expected)


def test_filter_gt(df):
    result = filter_df(df, "A", ComparisonOperator.GT, 3)
    expected = df[df["A"] > 3]
    pd.testing.assert_frame_equal(result, expected)


def test_filter_le(df):
    result = filter_df(df, "A", ComparisonOperator.LE, 3)
    expected = df[df["A"] <= 3]
    pd.testing.assert_frame_equal(result, expected)


def test_filter_ne(df):
    result = filter_df(df, "A", ComparisonOperator.NE, 3)
    expected = df[df["A"] != 3]
    pd.testing.assert_frame_equal(result, expected)


@pytest.fixture
def events():
    return gpd.GeoDataFrame(
        {
            "event_type": ["carcass", "snare", "carcass", "", None],
            "time": pd.to_datetime(
                ["2025-01-06 08:00", "2025-01-08 09:30", "2025-01-13 10:00", "2025-01-14 11:00", "2025-01-15 12:00"]
            ).tz_localize("UTC"),
            "dist_meters": [100.0, 250.5, 30.0, np.nan, 5.0],
            "is_collected": [True, False, True, False, True],
        },
        geometry=[Point(36.8, -1.3), Point(36.9, -1.4), Point(37.0, -1.5), Point(37.1, -1.6), None],
        crs="EPSG:4326",
    )


@pytest.mark.parametrize(
    "column, op, value, values, kept",
    [
        ("event_type", "is_any_of", "", ["snare", "carcass"], [0, 1, 2]),
        ("event_type", "is_none_of", "", ["carcass"], [1, 3, 4]),
        ("event_type", "is_any_of", "", None, []),
        ("event_type", "is_none_of", "", None, [0, 1, 2, 3, 4]),
        ("event_type", "is_empty", "", None, [3, 4]),
        ("event_type", "is_not_empty", "", None, [0, 1, 2]),
        ("dist_meters", "is_empty", "", None, [3]),
        ("geometry", "is_not_empty", "", None, [0, 1, 2, 3]),
        ("event_type", "equal", "snare", None, [1]),
        ("event_type", "ne", "carcass", None, [1, 3, 4]),
        ("dist_meters", "gt", "30", None, [0, 1]),
        ("dist_meters", "ge", "30.0", None, [0, 1, 2]),
        ("dist_meters", "ne", "30", None, [0, 1, 3, 4]),
        ("dist_meters", "is_any_of", "", ["5", "100"], [0, 4]),
        ("time", "ge", "2025-01-13", None, [2, 3, 4]),
        ("time", "equal", "2025-01-08T12:30:00+03:00", None, [1]),
        ("is_collected", "equal", "true", None, [0, 2, 4]),
        ("is_collected", "is_any_of", "", ["False"], [1, 3]),
    ],
)
def test_filter_reads_operands_as_the_column_type(events, column, op, value, values, kept):
    result = filter_df(events, column, ComparisonOperator(op), value, values=values)
    assert isinstance(result, gpd.GeoDataFrame)
    assert result.index.tolist() == kept


@pytest.mark.parametrize(
    "column, value, kind",
    [("dist_meters", "abc", "number"), ("time", "yesterday-ish", "date"), ("is_collected", "maybe", "boolean")],
)
def test_filter_operand_not_of_the_column_type_fails(events, column, value, kind):
    with pytest.raises(ValueError, match=rf"{value!r}.*{kind} column '{column}'"):
        filter_df(events, column, ComparisonOperator.EQUAL, value)


def test_filter_comparison_without_a_value_fails_on_a_number_column(events):
    with pytest.raises(ValueError, match="cannot compare value '' with number column 'dist_meters'"):
        filter_df(events, "dist_meters", ComparisonOperator.GT)


def test_filter_geometry_column_only_tests_emptiness(events):
    with pytest.raises(ValueError, match="geometry column 'geometry' can only be tested"):
        filter_df(events, "geometry", ComparisonOperator.EQUAL, "x")


@pytest.mark.parametrize(
    "op, value, kept",
    [
        (ComparisonOperator.NE, "x", ["y", None, "z"]),
        (ComparisonOperator.EQUAL, "y", ["y"]),
    ],
)
def test_filter_on_an_index_that_repeats_a_label(op, value, kept):
    frame = pd.DataFrame({"a": ["x", "y", None, "z"]}, index=[0, 0, 1, 1])
    assert filter_df(frame, "a", op, value)["a"].tolist() == kept
    assert filter_df(frame, "a", ComparisonOperator.IS_ANY_OF, values=["x", "z"])["a"].tolist() == ["x", "z"]


def test_filter_reads_an_operand_without_an_offset_in_the_column_time_zone():
    times = pd.to_datetime(["2025-01-01 12:00", "2025-01-02 00:00", "2025-01-02 02:00", "2025-01-02 12:00"])
    frame = pd.DataFrame({"time": times.tz_localize("Africa/Nairobi"), "n": [0, 1, 2, 3]})
    assert filter_df(frame, "time", ComparisonOperator.GE, "2025-01-02")["n"].tolist() == [1, 2, 3]
    assert filter_df(frame, "time", ComparisonOperator.EQUAL, "2025-01-02")["n"].tolist() == [1]
    # One with an offset is that instant: midnight UTC is 03:00 in Nairobi.
    assert filter_df(frame, "time", ComparisonOperator.GE, "2025-01-02T00:00:00Z")["n"].tolist() == [3]


@pytest.mark.parametrize(
    "column",
    [
        pd.Series([1, 2, 10, None], dtype=object),
        pd.Series(pd.Categorical([1, 2, 10, None])),
        pd.Series([1.0, 2.0, 10.0, None], dtype=object),
    ],
)
def test_filter_compares_numbers_held_as_objects_as_numbers(column):
    frame = pd.DataFrame({"a": column, "n": [0, 1, 2, 3]})
    assert filter_df(frame, "a", ComparisonOperator.GT, "5")["n"].tolist() == [2]
    assert filter_df(frame, "a", ComparisonOperator.LT, "9")["n"].tolist() == [0, 1]
    assert filter_df(frame, "a", ComparisonOperator.EQUAL, "1")["n"].tolist() == [0]
    assert filter_df(frame, "a", ComparisonOperator.IS_NONE_OF, values=["1", "2"])["n"].tolist() == [2, 3]


def test_filter_reset_index_renumbers_without_keeping_the_old_index():
    frame = pd.DataFrame({"a": [1, 2, 3, 4]}, index=[10, 11, 12, 13])
    result = filter_df(frame, "a", ComparisonOperator.GE, "3", reset_index=True)
    assert result.index.tolist() == [0, 1]
    assert result.columns.tolist() == ["a"]
    # Filtering again keeps working: before, each reset added a column ("index",
    # then "level_0") and the third one raised.
    for _ in range(3):
        result = filter_df(result, "a", ComparisonOperator.GE, "3", reset_index=True)
    assert result.columns.tolist() == ["a"]


def test_filter_reset_index_keeps_a_temporal_index_for_split_groups():
    # add_temporal_index moves the month into a named index level; resetting must keep it
    # (as a column) so split_groups can still group by it.
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2022-01-01", "2022-01-02", "2022-02-01", "2022-02-02"]),
            "value": [1, 2, 3, 4],
        }
    )
    groupers = [TemporalGrouper(temporal_index=Month())]
    month = groupers[0].index_name
    indexed = add_temporal_index(frame, time_col="timestamp", groupers=groupers)

    result = filter_df(indexed, "value", ComparisonOperator.GE, "2", reset_index=True)

    assert result.index.tolist() == [0, 1, 2]
    assert result.columns.tolist() == [month, "timestamp", "value"]
    groups = dict(split_groups(result, groupers=groupers))
    assert {key: part["value"].tolist() for key, part in groups.items()} == {
        ((month, "=", "January"),): [2],
        ((month, "=", "February"),): [3, 4],
    }


def test_filter_reset_index_keeps_named_levels_and_drops_unnamed_ones():
    index = pd.MultiIndex.from_tuples([(10, "a"), (11, "b"), (12, "c")], names=[None, "site"])
    frame = pd.DataFrame({"v": [1, 2, 3]}, index=index)
    result = filter_df(frame, "v", ComparisonOperator.GE, "2", reset_index=True)
    assert result.index.tolist() == [0, 1]
    assert result.columns.tolist() == ["site", "v"]
    assert result["site"].tolist() == ["b", "c"]


def test_filter_without_reset_index_keeps_the_old_index():
    frame = pd.DataFrame({"a": [1, 2, 3, 4]}, index=[10, 11, 12, 13])
    assert filter_df(frame, "a", ComparisonOperator.GE, "3").index.tolist() == [12, 13]


@pytest.mark.parametrize(
    "column, op, value, values, kept",
    [
        ("dist_meters", "gt", 30, None, [0, 1]),
        ("dist_meters", "ge", 30.0, None, [0, 1, 2]),
        ("is_collected", "equal", True, None, [0, 2, 4]),
        ("dist_meters", "is_any_of", "", [5, 100], [0, 4]),
        ("is_collected", "is_any_of", "", [False], [1, 3]),
    ],
)
def test_filter_operands_given_as_numbers_or_booleans(events, column, op, value, values, kept):
    result = filter_df(events, column, ComparisonOperator(op), value, values=values)
    assert result.index.tolist() == kept


def test_filter_boolean_operand_is_not_a_number(events):
    with pytest.raises(ValueError, match="cannot compare value True with number column 'dist_meters'"):
        filter_df(events, "dist_meters", ComparisonOperator.EQUAL, True)
