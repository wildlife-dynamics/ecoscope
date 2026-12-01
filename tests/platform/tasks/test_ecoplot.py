import json
from importlib.resources import files

import pandas as pd
import pydantic
import pytest

from ecoscope.platform.mock_loaders import load_parquet
from ecoscope.platform.tasks.results._ecoplot import (
    BarConfig,
    EcoplotConfig,
    ExportConfig,
    LayoutStyle,
    LineStyle,
    PlotCategoryStyle,
    PlotlyJsonSpec,
    PlotStyle,
    SmoothingConfig,
    draw_bar_chart,
    draw_ecoplot,
    draw_historic_timeseries,
    draw_line_chart,
    draw_pie_chart,
    draw_time_series_bar_chart,
)
from ecoscope.platform.tasks.results._sunburst import SunburstStyle, draw_sunburst_chart


@pytest.fixture
def sample_dataframe():
    """Fixture to provide a sample DataFrame for testing."""
    data = {
        "value": [500, 200, 300, 150, 400],
        "category": ["A", "B", "A", "B", "B"],
        "color_column": [
            (255, 0, 0, 255),
            (0, 0, 255, 255),
            (255, 0, 0, 255),
            (0, 0, 255, 255),
            (0, 0, 255, 255),
        ],
        "time": [
            pd.to_datetime("2024-06-01", utc=True),
            pd.to_datetime("2024-06-02", utc=True),
            pd.to_datetime("2024-06-03", utc=True),
            pd.to_datetime("2024-06-04", utc=True),
            pd.to_datetime("2024-06-05", utc=True),
        ],
    }

    return pd.DataFrame(data)


@pytest.fixture
def time_series_dataframe(time_interval):
    """Fixture to provide a sample DataFrame for testing."""
    data = {
        "category": ["A", "B", "A", "B", "B"],
        "color_column": [
            (255, 0, 0, 255),
            (0, 0, 255, 255),
            (255, 0, 0, 255),
            (0, 0, 255, 255),
            (0, 0, 255, 255),
        ],
    }
    match time_interval:
        case "year":
            data["time"] = [
                pd.to_datetime("2023-06-01 15:33:00", utc=True),
                pd.to_datetime("2023-06-01 15:34:00", utc=True),
                pd.to_datetime("2024-06-02 15:36:00", utc=True),
                pd.to_datetime("2024-06-02 15:37:00", utc=True),
                pd.to_datetime("2024-06-02 15:38:00", utc=True),
            ]
        case "month":
            data["time"] = [
                pd.to_datetime("2024-05-01 15:33:00", utc=True),
                pd.to_datetime("2024-05-01 15:34:00", utc=True),
                pd.to_datetime("2024-06-02 15:36:00", utc=True),
                pd.to_datetime("2024-06-02 15:37:00", utc=True),
                pd.to_datetime("2024-06-02 15:38:00", utc=True),
            ]
        case "week":
            data["time"] = [
                pd.to_datetime("2024-05-06 15:33:00", utc=True),
                pd.to_datetime("2024-05-06 15:34:00", utc=True),
                pd.to_datetime("2024-05-14 15:36:00", utc=True),
                pd.to_datetime("2024-05-14 15:37:00", utc=True),
                pd.to_datetime("2024-05-14 15:38:00", utc=True),
            ]
        case "day":
            data["time"] = [
                pd.to_datetime("2024-05-01 15:33:00", utc=True),
                pd.to_datetime("2024-05-01 15:34:00", utc=True),
                pd.to_datetime("2024-05-02 15:36:00", utc=True),
                pd.to_datetime("2024-05-02 15:37:00", utc=True),
                pd.to_datetime("2024-05-02 15:38:00", utc=True),
            ]
        case "hour":
            data["time"] = [
                pd.to_datetime("2024-05-01 15:33:00", utc=True),
                pd.to_datetime("2024-05-01 15:34:00", utc=True),
                pd.to_datetime("2024-05-01 16:36:00", utc=True),
                pd.to_datetime("2024-05-01 16:37:00", utc=True),
                pd.to_datetime("2024-05-01 16:38:00", utc=True),
            ]

    return pd.DataFrame(data)


@pytest.fixture
def pie_dataframe():
    """Fixture to provide a sample DataFrame for testing."""
    data = {
        "value": [500, 200, 300, 150, 400],
        "category": ["A", "B", "A", "B", "C"],
        "color_column": [
            (255, 0, 0, 255),
            (0, 0, 255, 255),
            (255, 0, 0, 255),
            (0, 0, 255, 255),
            (0, 255, 0, 255),
        ],
    }

    return pd.DataFrame(data)


@pytest.mark.parametrize("widget_id", ["THIS IS A TEST ID", None])
def test_draw_ecoplot(widget_id, sample_dataframe):
    ecoplot_config = EcoplotConfig(
        x_col="time",
        y_col="value",
        color_col="color_column",
        plot_style=PlotStyle(line_style=LineStyle(color="green")),
    )
    groupby = "category"

    plot = draw_ecoplot(
        sample_dataframe,
        group_by=groupby,
        ecoplot_configs=[ecoplot_config],
        widget_id=widget_id,
    )

    assert isinstance(plot, str)
    if widget_id:
        assert widget_id in plot


def test_draw_ecoplot_line_width_and_group_colors(sample_dataframe):
    sample_dataframe["category"] = sample_dataframe["category"].map({"A": "Habiba", "B": "Salif Keita"})
    plot = draw_ecoplot(
        sample_dataframe,
        group_by="category",
        ecoplot_configs=[
            EcoplotConfig(
                x_col="time",
                y_col="value",
                color_col="color_column",
                plot_style=PlotStyle(mode="lines", line=LineStyle(width=1.15)),
            )
        ],
    )

    assert '"width":1.15' in plot
    assert '"color":"rgba(255, 0, 0, 1.0)"' in plot
    assert '"color":"rgba(0, 0, 255, 1.0)"' in plot


@pytest.mark.parametrize("widget_id", ["THIS IS A TEST ID", None])
@pytest.mark.parametrize(
    "time_series_dataframe, time_interval",
    [
        ("year", "year"),
        ("month", "month"),
        ("week", "week"),
        ("day", "day"),
        ("hour", "hour"),
        ("year", "Not an interval"),
    ],
    indirect=["time_series_dataframe"],
)
def test_draw_time_series_bar_chart(time_series_dataframe, widget_id, time_interval):
    bar_chart_kwargs = {
        "dataframe": time_series_dataframe,
        "x_axis": "time",
        "y_axis": "category",
        "category": "category",
        "agg_function": "count",
        "time_interval": time_interval,
        "color_column": "color_column",
        "plot_style": None,
        "layout_style": LayoutStyle(title="Some Bars"),
        "widget_id": widget_id,
    }

    if time_interval == "Not an interval":
        with pytest.raises(NotImplementedError):
            draw_time_series_bar_chart(**bar_chart_kwargs)
    else:
        plot = draw_time_series_bar_chart(**bar_chart_kwargs)
        assert isinstance(plot, str)
        if widget_id:
            assert widget_id in plot


@pytest.mark.parametrize("widget_id", ["THIS IS A TEST ID", None])
def test_draw_line_chart(widget_id, sample_dataframe):
    plot = draw_line_chart(
        sample_dataframe,
        x_column="time",
        y_column="value",
    )

    assert isinstance(plot, str)

    plot = draw_line_chart(
        sample_dataframe,
        x_column="time",
        y_column="value",
        category_column="category",
        widget_id=widget_id,
    )

    assert isinstance(plot, str)
    if widget_id:
        assert widget_id in plot


def test_draw_line_chart_with_smoothing(sample_dataframe):
    smoothing = SmoothingConfig(method="spline", y_min=0, resolution=5)
    plot = draw_line_chart(
        sample_dataframe,
        x_column="time",
        y_column="value",
        smoothing=smoothing,
    )

    assert isinstance(plot, str)

    # Test with category
    plot = draw_line_chart(
        sample_dataframe,
        x_column="time",
        y_column="value",
        category_column="category",
        smoothing=smoothing,
    )

    assert isinstance(plot, str)


@pytest.mark.parametrize("widget_id", ["THIS IS A TEST ID", None])
def test_draw_bar_chart(widget_id, sample_dataframe):
    configs = [
        BarConfig(column="value", agg_func="mean", label="Mean"),
        BarConfig(column="value", agg_func="sum", label="Sum"),
    ]
    plot = draw_bar_chart(
        sample_dataframe,
        bar_chart_configs=configs,
        category="category",
        widget_id=widget_id,
    )

    assert isinstance(plot, str)
    if widget_id:
        assert widget_id in plot


@pytest.mark.parametrize("widget_id", ["THIS IS A TEST ID", None])
def test_draw_bar_chart_label(widget_id, sample_dataframe):
    configs = [
        BarConfig(
            column="value",
            agg_func="mean",
            label="Mean",
            show_label=True,
            style=PlotCategoryStyle(textposition="outside", texttemplate="%{text:.2f}"),
        ),
        BarConfig(column="value", agg_func="sum", label="Sum"),
    ]
    plot = draw_bar_chart(
        sample_dataframe,
        bar_chart_configs=configs,
        category="category",
        widget_id=widget_id,
    )

    assert isinstance(plot, str)
    if widget_id:
        assert widget_id in plot


@pytest.mark.parametrize("widget_id", ["THIS IS A TEST ID", None])
def test_draw_pie_chart(widget_id, pie_dataframe):
    plot = draw_pie_chart(
        pie_dataframe,
        value_column="value",
        label_column="category",
        color_column="color_column",
        plot_style=PlotStyle(
            textinfo="value",
        ),
        layout_style=LayoutStyle(font_color="orange", font_style="italic", font_size=20),
        widget_id=widget_id,
    )

    assert isinstance(plot, str)
    if widget_id:
        assert widget_id in plot


@pytest.fixture
def historic_dataframe():
    return load_parquet(files("ecoscope.platform.tasks.io") / "calculate-ndvi-range.example-return.parquet")


@pytest.mark.parametrize("widget_id", ["THIS IS A TEST ID", None])
def test_draw_historic_timeseries(widget_id, historic_dataframe):
    plot = draw_historic_timeseries(
        historic_dataframe,
        current_value_column="NDVI",
        current_value_title="NDVI",
        historic_min_column="min",
        historic_max_column="max",
        historic_mean_column="mean",
        widget_id=widget_id,
    )

    assert isinstance(plot, str)
    if widget_id:
        assert widget_id in plot


def _json_plot_calls(sample_dataframe, pie_dataframe, historic_dataframe):
    ts_dataframe = sample_dataframe.copy()
    return {
        "draw_ecoplot": lambda: draw_ecoplot(
            sample_dataframe,
            group_by="category",
            ecoplot_configs=[EcoplotConfig(x_col="time", y_col="value", color_col="color_column")],
            output_type="json",
        ),
        "draw_time_series_bar_chart": lambda: draw_time_series_bar_chart(
            ts_dataframe,
            x_axis="time",
            y_axis="category",
            category="category",
            agg_function="count",
            time_interval="month",
            color_column="color_column",
            output_type="json",
        ),
        "draw_bar_chart": lambda: draw_bar_chart(
            sample_dataframe,
            bar_chart_configs=[BarConfig(column="value", agg_func="sum", label="Sum")],
            category="category",
            output_type="json",
        ),
        "draw_line_chart": lambda: draw_line_chart(
            sample_dataframe, x_column="time", y_column="value", category_column="category", output_type="json"
        ),
        "draw_pie_chart": lambda: draw_pie_chart(
            pie_dataframe, value_column="value", label_column="category", output_type="json"
        ),
        "draw_historic_timeseries": lambda: draw_historic_timeseries(
            historic_dataframe,
            current_value_column="NDVI",
            current_value_title="NDVI",
            historic_min_column="min",
            historic_max_column="max",
            historic_mean_column="mean",
            output_type="json",
        ),
        "draw_sunburst_chart": lambda: draw_sunburst_chart(
            pie_dataframe, ring_columns=["category"], value_column="value", output_type="json"
        ),
    }


@pytest.mark.parametrize(
    "task_name",
    [
        "draw_ecoplot",
        "draw_time_series_bar_chart",
        "draw_bar_chart",
        "draw_line_chart",
        "draw_pie_chart",
        "draw_historic_timeseries",
        "draw_sunburst_chart",
    ],
)
def test_draw_plot_json_output(task_name, sample_dataframe, pie_dataframe, historic_dataframe):
    spec = _json_plot_calls(sample_dataframe, pie_dataframe, historic_dataframe)[task_name]()

    assert isinstance(spec, PlotlyJsonSpec)
    assert spec.data and all("type" in trace for trace in spec.data)
    assert isinstance(spec.layout, dict)
    assert spec.config == ExportConfig().model_dump()
    assert spec.config["displaylogo"] is False
    json.loads(spec.model_dump_json())


def test_draw_pie_chart_json_output_content(pie_dataframe):
    spec = draw_pie_chart(
        pie_dataframe,
        value_column="value",
        label_column="category",
        layout_style=LayoutStyle(title="Pies"),
        output_type="json",
    )

    assert spec.data[0]["type"] == "pie"
    assert spec.layout["title"]["text"] == "Pies"


def test_plotly_json_spec_rejects_bad_shape():
    with pytest.raises(pydantic.ValidationError):
        PlotlyJsonSpec.model_validate({"data": []})


def test_plotly_json_spec_allows_extra_keys():
    spec = PlotlyJsonSpec.model_validate({"data": [], "layout": {}, "frames": []})

    assert spec.config is None
    assert spec.model_dump()["frames"] == []


@pytest.mark.parametrize("widget_id", ["THIS IS A TEST ID", None])
def test_draw_sunburst_chart(widget_id, pie_dataframe):
    plot = draw_sunburst_chart(
        pie_dataframe,
        ring_columns=["category"],
        value_column="value",
        palette="Set2",
        top_n=2,
        plot_style=SunburstStyle(insidetextorientation="radial", maxdepth=2),
        layout_style=LayoutStyle(title="t"),
        widget_id=widget_id,
    )

    assert isinstance(plot, str)
    assert "sunburst" in plot
    if widget_id:
        assert widget_id in plot


def test_draw_sunburst_chart_color_column_wins_over_palette(pie_dataframe):
    plot = draw_sunburst_chart(
        pie_dataframe, ring_columns=["category"], color_column="color_column", palette=["#123456"]
    )

    assert "rgba(255, 0, 0, 1.0)" in plot
    assert "#123456" not in plot


def test_draw_sunburst_chart_expand_other(pie_dataframe):
    kwargs = dict(ring_columns=["category"], value_column="value", top_n=1)

    # B and C are merged; expanded, their names stay in the chart
    assert '"labels":["A","Other (2 values)","B","C"]' in draw_sunburst_chart(
        pie_dataframe, expand_other=True, **kwargs
    )
    assert '"labels":["A","Other (2 values)"]' in draw_sunburst_chart(pie_dataframe, **kwargs)


def test_draw_sunburst_chart_color_ring():
    df = pd.DataFrame({"inc": ["a", "a", "b"], "type": ["p", "q", "p"], "c": ["#ff0000", "#0000ff", "#ff0000"]})
    plot = draw_sunburst_chart(df, ring_columns=["inc", "type"], color_column="c", color_ring=1, palette=["#333333"])

    # incidents take the palette, event types their own colours
    assert '"marker":{"colors":["#333333","#333333","#ff0000","#0000ff","#ff0000"]}' in plot


def test_draw_sunburst_chart_leaf_opacity(pie_dataframe):
    plot = draw_sunburst_chart(pie_dataframe, ring_columns=["category"], plot_style=SunburstStyle(leaf_opacity=1))

    assert '"leaf":{"opacity":1' in plot


def test_sunburst_style_round_trip():
    style = SunburstStyle(rotation=90, sort=False)

    assert SunburstStyle.model_validate(style.model_dump()) == style
