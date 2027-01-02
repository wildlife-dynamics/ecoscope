import base64
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from wt_registry.jsonschema import jsonschema_from_task_func

from ecoscope.platform.tasks.results._ecoplot import BarLayoutStyle, PlotlyJsonSpec
from ecoscope.platform.tasks.results._general_chart import (
    draw_general_chart,
    draw_general_pie_chart,
)
from ecoscope.platform.tasks.results._map_layers import NO_VALUE_LABEL

SERIES_DF = pd.DataFrame({"category": ["a", "b", "a"], "value": [2, 3, 5], "series": ["x", "y", "y"]})
CATEGORY_DF = SERIES_DF[["category", "value"]]
TIME_DF = pd.DataFrame(
    {
        "category": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-13"], utc=True),
        "value": [1, 2, 4],
    }
)


def _pie_values(**kwargs):
    """The pie's values from the json spec; plotly html carries them base64-encoded."""
    values = draw_general_pie_chart(output_type="json", **kwargs).model_dump()["data"][0]["values"]
    if isinstance(values, dict):
        return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"]).tolist()
    return list(values)


def test_bar_sums_value_per_category():
    plot = draw_general_chart(dataframe=CATEGORY_DF, chart_type="bar", statistic="sum")

    assert isinstance(plot, str)
    assert '"x":["a","b"]' in plot
    assert '"y":[7,3]' in plot
    assert '"type":"bar"' in plot
    assert '"name":"Sum"' in plot


def test_statistic_picks_the_aggregator_and_names_the_series():
    plot = draw_general_chart(dataframe=CATEGORY_DF, chart_type="bar", statistic="mean")

    assert '"y":[3.5,3.0]' in plot
    assert '"name":"Mean"' in plot


def test_the_statistic_counts_rows_by_default_and_needs_no_value_column():
    plot = draw_general_chart(dataframe=CATEGORY_DF[["category"]], chart_type="bar")

    assert '"x":["a","b"]' in plot
    assert '"y":[2,1]' in plot
    assert '"name":"Count"' in plot


def test_sum_without_a_value_column_names_the_field():
    with pytest.raises(ValueError, match="Value: choose a number column, or set Statistic to Count."):
        draw_general_chart(dataframe=CATEGORY_DF[["category"]], chart_type="bar", statistic="sum")


def test_a_series_column_splits_into_one_trace_per_value():
    plot = draw_general_chart(dataframe=SERIES_DF, chart_type="bar", statistic="sum")

    assert '"name":"x"' in plot
    assert '"name":"y"' in plot
    assert '"showlegend":true' in plot


def test_a_series_column_splits_a_count_too():
    spec = draw_general_chart(dataframe=SERIES_DF[["category", "series"]], chart_type="bar", output_type="json")

    assert [(trace["name"], list(trace["y"])) for trace in spec.model_dump()["data"]] == [("x", [1]), ("y", [1, 1])]


@pytest.mark.parametrize("dtype", ["object", "category"])
def test_rows_without_a_series_value_are_drawn_as_their_own_series(dtype):
    series = pd.Series(["x", None, None, None], dtype=dtype)
    df = pd.DataFrame({"category": ["a", "a", "b", "b"], "series": series})

    spec = draw_general_chart(dataframe=df, chart_type="bar", output_type="json")

    traces = [(trace["name"], list(trace["x"]), list(trace["y"])) for trace in spec.model_dump()["data"]]
    assert traces == [(NO_VALUE_LABEL, ["a", "b"], [1, 2]), ("x", ["a"], [1])]
    assert df["series"].isna().sum() == 3


def test_series_on_a_category_x_axis_keep_the_axis_in_sorted_order():
    df = pd.DataFrame(
        {
            "category": ["2026-02", "2026-03", "2026-01", "2026-02"],
            "value": [2, 4, 1, 3],
            "series": ["a", "a", "b", "b"],
        }
    )

    spec = draw_general_chart(dataframe=df, chart_type="line", statistic="sum", output_type="json").model_dump()

    assert [trace["x"] for trace in spec["data"]] == [["2026-02", "2026-03"], ["2026-01", "2026-02"]]
    assert spec["layout"]["xaxis"]["categoryorder"] == "category ascending"


def test_a_time_x_axis_is_bucketed_by_the_interval():
    plot = draw_general_chart(dataframe=TIME_DF, chart_type="line", statistic="sum", time_interval="week")

    assert '"y":[3,4]' in plot
    assert '"type":"scatter"' in plot


def test_a_time_x_axis_without_an_interval_keeps_raw_values():
    plot = draw_general_chart(dataframe=TIME_DF, chart_type="line", statistic="sum")

    assert '"y":[1,2,4]' in plot


def test_time_settings_are_ignored_on_a_category_x_axis():
    plot = draw_general_chart(dataframe=CATEGORY_DF, chart_type="bar", statistic="sum", time_interval="week")
    assert '"x":["a","b"]' in plot
    assert '"y":[7,3]' in plot


def test_time_settings_are_ignored_on_a_number_x_axis():
    df = pd.DataFrame({"category": [1, 2, 1], "value": [2, 3, 5]})

    plot = draw_general_chart(dataframe=df, chart_type="line", statistic="sum", time_interval="month")

    assert '"y":[7,3]' in plot


def test_a_single_series_has_no_legend():
    plot = draw_general_chart(dataframe=CATEGORY_DF, chart_type="bar")

    assert '"showlegend":false' in plot


def test_a_single_series_legend_override_keeps_the_other_layout_and_the_callers_object():
    layout_style = BarLayoutStyle(title="Sightings")

    plot = draw_general_chart(dataframe=CATEGORY_DF, chart_type="bar", layout_style=layout_style)

    assert '"showlegend":false' in plot
    assert "Sightings" in plot
    assert layout_style.showlegend is None


def test_rows_without_an_x_value_are_dropped():
    df = pd.concat([CATEGORY_DF, pd.DataFrame({"category": [None], "value": [100]})])

    plot = draw_general_chart(dataframe=df, chart_type="bar", statistic="sum")

    assert '"x":["a","b"]' in plot
    assert '"y":[7,3]' in plot


def test_json_output_type_returns_a_spec():
    spec = draw_general_chart(dataframe=CATEGORY_DF, chart_type="bar", output_type="json")

    assert isinstance(spec, PlotlyJsonSpec)


def test_the_form_lists_statistic_and_interval():
    schema = jsonschema_from_task_func(draw_general_chart)
    props = schema["properties"]

    assert set(props) - {"dataframe"} == {"statistic", "time_interval"}

    def options(prop):
        return [(o["const"], o["title"]) for o in prop["oneOf"]]

    assert props["statistic"]["title"] == "Statistic"
    assert options(props["statistic"]) == [
        ("sum", "Sum"),
        ("count", "Count"),
        ("mean", "Mean"),
        ("min", "Min"),
        ("max", "Max"),
        ("median", "Median"),
        ("nunique", "Unique count"),
    ]
    assert props["statistic"]["default"] == "count"
    assert props["time_interval"]["title"] == "Time Interval"
    assert options(props["time_interval"]) == [
        ("none", "None"),
        ("hour", "Hour"),
        ("day", "Day"),
        ("week", "Week"),
        ("month", "Month"),
        ("year", "Year"),
    ]
    assert props["time_interval"]["default"] == "none"


def test_the_pie_form_lists_statistic_slice_labels_and_palette():
    schema = jsonschema_from_task_func(draw_general_pie_chart)
    props = schema["properties"]

    assert set(props) - {"dataframe"} == {"statistic", "slice_labels", "palette"}
    assert props["statistic"]["default"] == "count"
    assert props["slice_labels"]["title"] == "Slice Labels"
    assert [(o["const"], o["title"]) for o in props["slice_labels"]["oneOf"]] == [
        ("value", "Value"),
        ("percent", "Percent"),
        ("value+percent", "Value and percent"),
    ]
    assert props["slice_labels"]["default"] == "value+percent"
    assert props["palette"]["title"] == "Color Palette"
    assert props["palette"]["default"] == "tab20b"
    assert [b["title"] for b in props["palette"]["anyOf"]] == ["Color Map", "Custom Colors"]


def test_pie_has_one_slice_per_category():
    plot = draw_general_pie_chart(dataframe=CATEGORY_DF, statistic="sum")

    assert isinstance(plot, str)
    assert '"labels":["a","b"]' in plot
    assert _pie_values(dataframe=CATEGORY_DF, statistic="sum") == [7, 3]
    assert '"textinfo":"value+percent"' in plot
    assert '"type":"pie"' in plot


def test_pie_slice_labels_set_the_text_info():
    plot = draw_general_pie_chart(dataframe=CATEGORY_DF, slice_labels="percent")

    assert '"textinfo":"percent"' in plot


def test_pie_colors_follow_the_palette():
    plot = draw_general_pie_chart(dataframe=CATEGORY_DF, palette=["#111111", "#222222"])

    assert '"colors":["#111111","#222222"]' in plot


def test_pie_cycles_custom_colors_over_more_slices():
    df = pd.DataFrame({"category": ["a", "b", "c", "d", "e"], "value": [1, 2, 3, 4, 5]})

    plot = draw_general_pie_chart(dataframe=df, palette=["#111111", "#222222"])

    assert '"colors":["#111111","#222222","#111111","#222222","#111111"]' in plot


def test_pie_counts_rows_by_default_without_a_value_column():
    plot = draw_general_pie_chart(dataframe=CATEGORY_DF[["category"]])

    assert '"labels":["a","b"]' in plot
    assert _pie_values(dataframe=CATEGORY_DF[["category"]]) == [2, 1]


def test_pie_sum_without_a_value_column_names_the_field():
    with pytest.raises(ValueError, match="Value: choose a number column, or set Statistic to Count."):
        draw_general_pie_chart(dataframe=CATEGORY_DF[["category"]], statistic="sum")


def test_pie_drops_rows_without_a_category():
    df = pd.concat([CATEGORY_DF, pd.DataFrame({"category": [None], "value": [100]})])

    plot = draw_general_pie_chart(dataframe=df, statistic="sum")

    assert '"labels":["a","b"]' in plot
    assert _pie_values(dataframe=df, statistic="sum") == [7, 3]


def test_pie_sorts_categories_by_their_text():
    df = pd.DataFrame({"category": ["b", "a", "c", "a"], "value": [1, 2, 3, 4]})

    plot = draw_general_pie_chart(dataframe=df, statistic="sum")

    assert '"labels":["a","b","c"]' in plot
    assert _pie_values(dataframe=df, statistic="sum") == [6, 1, 3]


ID_DF = pd.DataFrame(
    {
        "category": ["a", "a", "a", "b", "b", "b"],
        "value": ["e1", "e1", "e2", "e3", None, "e3"],
        "series": ["x", "y", "y", "x", "x", "y"],
    }
)
ID_TIME_DF = pd.DataFrame(
    {
        "category": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-06", "2026-01-13"], utc=True),
        "value": ["e1", "e1", "e2", "e2"],
    }
)


def _traces(**kwargs):
    spec = draw_general_chart(output_type="json", **kwargs)
    return [(trace["name"], list(trace["x"]), list(trace["y"])) for trace in spec.model_dump()["data"]]


@pytest.mark.parametrize("chart_type", ["bar", "line"])
def test_unique_count_counts_the_distinct_text_values_per_category(chart_type):
    traces = _traces(dataframe=ID_DF[["category", "value"]], chart_type=chart_type, statistic="nunique")

    assert traces == [("Unique count", ["a", "b"], [2, 1])]


def test_unique_count_splits_by_series():
    traces = _traces(dataframe=ID_DF, chart_type="bar", statistic="nunique")

    assert traces == [("x", ["a", "b"], [1, 1]), ("y", ["a", "b"], [2, 1])]


def test_unique_count_of_a_category_without_values_is_zero():
    df = pd.DataFrame({"category": ["a", "b", "b"], "value": ["e1", None, None]})

    assert _traces(dataframe=df, chart_type="bar", statistic="nunique") == [("Unique count", ["a", "b"], [1, 0])]


def test_unique_count_on_a_time_x_axis_counts_per_interval():
    traces = _traces(dataframe=ID_TIME_DF, chart_type="line", statistic="nunique", time_interval="week")

    assert [y for _, _, y in traces] == [[2, 1]]


def test_unique_count_on_a_time_x_axis_without_an_interval_counts_per_raw_value():
    traces = _traces(dataframe=ID_TIME_DF, chart_type="line", statistic="nunique")

    assert [y for _, _, y in traces] == [[1, 2, 1]]


@pytest.mark.parametrize(
    "values",
    [
        [True, False, True, True],
        pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-01", "2026-01-03"], utc=True),
        pd.Categorical(["u", "v", "u", "w"]),
        [["a", "b"], ["b"], ["a", "b"], None],
        [{"a": 1}, {"a": 2}, {"a": 1}, {"a": 3}],
        [np.array(["a", "b"]), np.array(["b"]), np.array(["a", "b"]), np.array(["c"])],
        [1, 2, 1, 3],
    ],
    ids=["boolean", "time", "category", "list", "dict", "array", "number"],
)
def test_unique_count_takes_any_kind_of_column(values):
    df = pd.DataFrame({"category": ["a", "a", "a", "b"], "value": values})
    last = 0 if values[-1] is None else 1

    assert _traces(dataframe=df, chart_type="bar", statistic="nunique") == [("Unique count", ["a", "b"], [2, last])]
    assert _pie_values(dataframe=df, statistic="nunique") == [2, last]


def test_pie_unique_count_counts_the_distinct_text_values_per_slice():
    assert _pie_values(dataframe=ID_DF[["category", "value"]], statistic="nunique") == [2, 1]


def test_unique_count_without_a_value_column_names_the_field():
    with pytest.raises(ValueError, match="Value: choose a column, or set Statistic to Count."):
        draw_general_chart(dataframe=ID_DF[["category"]], chart_type="bar", statistic="nunique")
    with pytest.raises(ValueError, match="Value: choose a column, or set Statistic to Count."):
        draw_general_pie_chart(dataframe=ID_DF[["category"]], statistic="nunique")


NOT_A_NUMBER = "Value: choose a number column, or set Statistic to Count or Unique count."


@pytest.mark.parametrize("statistic", ["sum", "mean", "min", "max", "median"])
@pytest.mark.parametrize(
    "values",
    [
        ["e1", "e1", "e2"],
        ["1", "2", "3"],
        [True, False, True],
        pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-01"], utc=True),
        [["a"], ["b"], ["a"]],
    ],
    ids=["text", "number text", "boolean", "time", "list"],
)
def test_a_number_statistic_of_a_column_that_is_not_a_number_names_the_fix(statistic, values):
    df = pd.DataFrame({"category": ["a", "a", "b"], "value": values})

    with pytest.raises(ValueError, match=NOT_A_NUMBER):
        draw_general_chart(dataframe=df, chart_type="bar", statistic=statistic)
    with pytest.raises(ValueError, match=NOT_A_NUMBER):
        draw_general_pie_chart(dataframe=df, statistic=statistic)


def test_count_ignores_a_value_column_that_is_not_a_number():
    assert _traces(dataframe=ID_DF[["category", "value"]], chart_type="bar") == [("Count", ["a", "b"], [3, 3])]
    assert _pie_values(dataframe=ID_DF[["category", "value"]]) == [3, 3]


@pytest.mark.parametrize(
    "values, maxima",
    [
        (pd.array([2, 3, 5], dtype="Int64"), [5, 3]),
        (pd.Series([2, 3, 5], dtype=object), [5, 3]),
        (pd.Series([2.0, None, 5.0], dtype=object), [5, None]),
        ([2.0, np.nan, 5.0], [5, None]),
    ],
    ids=["nullable", "object", "object with none", "float with nan"],
)
def test_a_number_statistic_takes_numbers_however_they_are_stored(values, maxima):
    df = pd.DataFrame({"category": ["a", "b", "a"], "value": values})

    assert _traces(dataframe=df, chart_type="bar", statistic="max") == [("Max", ["a", "b"], maxima)]


def test_a_number_statistic_of_a_value_column_without_values_draws_no_error():
    df = pd.DataFrame({"category": ["a", "b"], "value": [None, None]})

    assert [x for _, x, _ in _traces(dataframe=df, chart_type="bar", statistic="sum")] == [["a", "b"]]


@pytest.mark.parametrize("statistic", ["sum", "mean", "min", "max", "median"])
@pytest.mark.parametrize(
    "values",
    [pd.to_datetime([None, None], utc=True), pd.array([None, None], dtype="string")],
    ids=["time", "text"],
)
def test_a_number_statistic_of_a_time_or_text_column_without_values_names_the_fix(statistic, values):
    df = pd.DataFrame({"category": ["a", "b"], "value": values})

    with pytest.raises(ValueError, match=NOT_A_NUMBER):
        draw_general_chart(dataframe=df, chart_type="bar", statistic=statistic)
    with pytest.raises(ValueError, match=NOT_A_NUMBER):
        draw_general_pie_chart(dataframe=df, statistic=statistic)


def test_a_number_statistic_takes_object_numbers_under_a_repeated_index():
    df = pd.DataFrame({"category": ["a", "a", "b"], "value": [Decimal("1.5"), Decimal("2"), None]}, index=[0, 0, 1])

    assert _traces(dataframe=df, chart_type="bar", statistic="sum") == [("Sum", ["a", "b"], [3.5, 0])]
