import base64

import numpy as np
import pandas as pd
import pytest
from wt_registry.jsonschema import jsonschema_from_task_func

from ecoscope.platform.tasks.results._ecoplot import BarLayoutStyle, PlotlyJsonSpec
from ecoscope.platform.tasks.results._general_chart import (
    ChartCompares,
    draw_general_chart,
    draw_general_pie_chart,
)

CATEGORY_DF = pd.DataFrame({"category": ["a", "b", "a"], "value": [2, 3, 5], "series": ["x", "y", "y"]})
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
    plot = draw_general_chart(dataframe=CATEGORY_DF, chart_type="bar")

    assert isinstance(plot, str)
    assert '"x":["a","b"]' in plot
    assert '"y":[7,3]' in plot
    assert '"type":"bar"' in plot
    assert '"name":"Sum"' in plot


def test_statistic_picks_the_aggregator_and_names_the_series():
    plot = draw_general_chart(dataframe=CATEGORY_DF, chart_type="bar", statistic="mean")

    assert '"y":[3.5,3.0]' in plot
    assert '"name":"Mean"' in plot


def test_count_needs_no_value_column():
    plot = draw_general_chart(
        dataframe=CATEGORY_DF[["category"]],
        chart_type="bar",
        statistic="count",
    )

    assert '"x":["a","b"]' in plot
    assert '"y":[2,1]' in plot


def test_sum_without_a_value_column_names_the_field():
    with pytest.raises(ValueError, match="Value: choose a number column, or set Statistic to Count."):
        draw_general_chart(dataframe=CATEGORY_DF[["category"]], chart_type="bar")


def test_series_splits_into_one_trace_per_value():
    plot = draw_general_chart(
        dataframe=CATEGORY_DF,
        chart_type="bar",
        compares=ChartCompares(mode="series"),
    )

    assert '"name":"x"' in plot
    assert '"name":"y"' in plot
    assert '"showlegend":true' in plot


def test_series_on_a_category_x_axis_keep_the_axis_in_sorted_order():
    df = pd.DataFrame(
        {
            "category": ["2026-02", "2026-03", "2026-01", "2026-02"],
            "value": [2, 4, 1, 3],
            "series": ["a", "a", "b", "b"],
        }
    )

    spec = draw_general_chart(
        dataframe=df, chart_type="line", compares=ChartCompares(mode="series"), output_type="json"
    ).model_dump()

    assert [trace["x"] for trace in spec["data"]] == [["2026-02", "2026-03"], ["2026-01", "2026-02"]]
    assert spec["layout"]["xaxis"]["categoryorder"] == "category ascending"


def test_compares_can_be_given_as_a_dict():
    plot = draw_general_chart(dataframe=CATEGORY_DF, chart_type="bar", compares={"mode": "series"})  # type: ignore[arg-type]

    assert '"name":"x"' in plot
    assert '"name":"y"' in plot


def test_series_without_a_series_column_names_the_field():
    with pytest.raises(ValueError, match="Series: choose a category column, or set Compares to None."):
        draw_general_chart(
            dataframe=CATEGORY_DF[["category", "value"]],
            chart_type="bar",
            compares=ChartCompares(mode="series"),
        )


def test_a_time_x_axis_is_bucketed_by_the_interval():
    plot = draw_general_chart(dataframe=TIME_DF, chart_type="line", time_interval="week")

    assert '"y":[3,4]' in plot
    assert '"type":"scatter"' in plot


def test_a_time_x_axis_without_an_interval_keeps_raw_values():
    plot = draw_general_chart(dataframe=TIME_DF, chart_type="line")

    assert '"y":[1,2,4]' in plot


def test_a_time_period_comparison_overlays_the_periods():
    df = pd.DataFrame(
        {
            "category": pd.to_datetime(["2025-01-05", "2026-01-06", "2026-02-13"], utc=True),
            "value": [1, 2, 4],
        }
    )

    plot = draw_general_chart(
        dataframe=df,
        chart_type="line",
        time_interval="month",
        compares=ChartCompares(mode="time", unit="year"),
    )

    assert '"name":"2025"' in plot
    assert '"name":"2026"' in plot


def test_time_settings_are_ignored_on_a_category_x_axis():
    plot = draw_general_chart(dataframe=CATEGORY_DF, chart_type="bar", time_interval="week")
    assert '"x":["a","b"]' in plot
    assert '"y":[7,3]' in plot

    plot = draw_general_chart(
        dataframe=CATEGORY_DF,
        chart_type="bar",
        time_interval="week",
        compares=ChartCompares(mode="time", unit="year"),
    )
    assert '"x":["a","b"]' in plot
    assert '"y":[7,3]' in plot


def test_time_settings_are_ignored_on_a_number_x_axis():
    df = pd.DataFrame({"category": [1, 2, 1], "value": [2, 3, 5]})

    plot = draw_general_chart(
        dataframe=df,
        chart_type="line",
        time_interval="month",
        compares=ChartCompares(mode="time", unit="year"),
    )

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
    df = pd.concat([CATEGORY_DF, pd.DataFrame({"category": [None], "value": [100], "series": ["x"]})])

    plot = draw_general_chart(dataframe=df, chart_type="bar")

    assert '"x":["a","b"]' in plot
    assert '"y":[7,3]' in plot


def test_json_output_type_returns_a_spec():
    spec = draw_general_chart(dataframe=CATEGORY_DF, chart_type="bar", output_type="json")

    assert isinstance(spec, PlotlyJsonSpec)


def test_the_form_lists_statistic_interval_and_compares():
    schema = jsonschema_from_task_func(draw_general_chart)
    props = schema["properties"]

    assert set(props) - {"dataframe"} == {"statistic", "time_interval", "compares"}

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
    assert props["statistic"]["default"] == "sum"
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

    compares = props["compares"]
    assert compares["type"] == "object"
    mode = compares["properties"]["mode"]
    assert mode["title"] == "Compares"
    assert mode["default"] == "none"
    assert options(mode) == [("none", "None"), ("series", "Series"), ("time", "Time period")]
    unit = compares["allOf"][0]["then"]["properties"]["unit"]
    assert compares["allOf"][0]["if"] == {"properties": {"mode": {"const": "time"}}}
    assert unit["title"] == "Period"
    assert unit["default"] == "year"
    assert options(unit) == [("year", "Years"), ("month", "Months"), ("week", "Weeks"), ("day", "Days")]
    assert "must be smaller than the period compared here" in unit["description"]


def test_the_pie_form_lists_statistic_slice_labels_and_palette():
    schema = jsonschema_from_task_func(draw_general_pie_chart)
    props = schema["properties"]

    assert set(props) - {"dataframe"} == {"statistic", "slice_labels", "palette"}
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
    plot = draw_general_pie_chart(dataframe=CATEGORY_DF)

    assert isinstance(plot, str)
    assert '"labels":["a","b"]' in plot
    assert _pie_values(dataframe=CATEGORY_DF) == [7, 3]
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


def test_pie_counts_rows_without_a_value_column():
    plot = draw_general_pie_chart(dataframe=CATEGORY_DF[["category"]], statistic="count")

    assert '"labels":["a","b"]' in plot
    assert _pie_values(dataframe=CATEGORY_DF[["category"]], statistic="count") == [2, 1]


def test_pie_sum_without_a_value_column_names_the_field():
    with pytest.raises(ValueError, match="Value: choose a number column, or set Statistic to Count."):
        draw_general_pie_chart(dataframe=CATEGORY_DF[["category"]])


def test_pie_drops_rows_without_a_category():
    df = pd.concat([CATEGORY_DF, pd.DataFrame({"category": [None], "value": [100], "series": ["x"]})])

    plot = draw_general_pie_chart(dataframe=df)

    assert '"labels":["a","b"]' in plot
    assert _pie_values(dataframe=df) == [7, 3]


def test_pie_sorts_categories_by_their_text():
    df = pd.DataFrame({"category": ["b", "a", "c", "a"], "value": [1, 2, 3, 4]})

    plot = draw_general_pie_chart(dataframe=df)

    assert '"labels":["a","b","c"]' in plot
    assert _pie_values(dataframe=df) == [6, 1, 3]
