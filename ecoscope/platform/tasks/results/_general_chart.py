from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema
from wt_registry import register

from ecoscope.platform.annotations import (
    CacheableModel,
    DataFrame,
    JsonSerializableDataFrameModel,
)
from ecoscope.platform.tasks.analysis._summary import StatSummaryParam, summarize_column
from ecoscope.platform.tasks.config.set_chart import (
    _DEFAULT_PALETTE,
    _FINER_INTERVAL_HINT,
    _one_of,
    _palette_schema,
)
from ecoscope.platform.tasks.results._chart import ChartFigure, _resolve_palette_colors, draw_chart
from ecoscope.platform.tasks.results._ecoplot import (
    BarLayoutStyle,
    PlotlyJsonSpec,
    PlotOutputType,
    PlotStyle,
    _render_figure,
)

Statistic = Literal["sum", "count", "mean", "min", "max", "median", "nunique"]

_STATISTIC_OPTIONS = (
    ("sum", "Sum"),
    ("count", "Count"),
    ("mean", "Mean"),
    ("min", "Min"),
    ("max", "Max"),
    ("median", "Median"),
    ("nunique", "Unique count"),
)
_STATISTIC_TITLES = dict(_STATISTIC_OPTIONS)

_TIME_INTERVAL_OPTIONS = (
    ("none", "None"),
    ("hour", "Hour"),
    ("day", "Day"),
    ("week", "Week"),
    ("month", "Month"),
    ("year", "Year"),
)

_SLICE_LABEL_OPTIONS = (
    ("value", "Value"),
    ("percent", "Percent"),
    ("value+percent", "Value and percent"),
)


class ChartCompares(BaseModel, CacheableModel):
    """What each series of a general chart represents."""

    mode: Literal["none", "series", "time"] = "none"
    unit: Literal["year", "month", "week", "day"] = "year"


def _compares_schema(schema: dict) -> None:
    """Flat allOf/if/then form schema for Compares: the period field is revealed
    only for mode "time" (see _flat_conditional_mode_schema for the rationale)."""
    schema.pop("anyOf", None)
    schema.pop("$ref", None)
    schema.update(
        {
            "type": "object",
            "title": "",
            "properties": {
                "mode": {
                    "type": "string",
                    "title": "Compares",
                    "default": "none",
                    "description": (
                        "What each series represents: a single series (None), one series per value of the "
                        "Series column, or one series per time period."
                    ),
                    "oneOf": [
                        {"const": "none", "title": "None"},
                        {"const": "series", "title": "Series"},
                        {"const": "time", "title": "Time period"},
                    ],
                },
            },
            "allOf": [
                {
                    "if": {"properties": {"mode": {"const": "time"}}},
                    "then": {
                        "properties": {
                            "unit": {
                                "type": "string",
                                "title": "Period",
                                "default": "year",
                                "description": "One series per period of this size. " + _FINER_INTERVAL_HINT,
                                "oneOf": [
                                    {"const": "year", "title": "Years"},
                                    {"const": "month", "title": "Months"},
                                    {"const": "week", "title": "Weeks"},
                                    {"const": "day", "title": "Days"},
                                ],
                            },
                        },
                    },
                },
            ],
        }
    )


def _statistic_param(statistic: Statistic, dataframe: pd.DataFrame) -> StatSummaryParam:
    if statistic == "count":
        column = "category"
    elif "value" in dataframe.columns:
        column = "value"
    else:
        raise ValueError("Value: choose a number column, or set Statistic to Count.")
    return StatSummaryParam(display_name=_STATISTIC_TITLES[statistic], aggregator=statistic, column=column)


@register()
def draw_general_chart(
    dataframe: DataFrame[JsonSerializableDataFrameModel],
    chart_type: Annotated[
        Literal["bar", "line"],
        Field(description="Draw the series as bars or as lines.", exclude=True),
    ],
    statistic: Annotated[
        Statistic,
        Field(
            default="sum",
            title="Statistic",
            description="How the Value column is summarized per x-axis bucket.",
            json_schema_extra=_one_of(*_STATISTIC_OPTIONS),
        ),
    ] = "sum",
    time_interval: Annotated[
        Literal["none", "hour", "day", "week", "month", "year"],
        Field(
            default="none",
            title="Time Interval",
            description="The time bucket for a time x axis. Ignored when the x axis is not a time column.",
            json_schema_extra=_one_of(*_TIME_INTERVAL_OPTIONS),
        ),
    ] = "none",
    compares: Annotated[
        ChartCompares | SkipJsonSchema[None],
        Field(default=None, json_schema_extra=_compares_schema),
    ] = None,
    barmode: Annotated[
        Literal["stack", "group"],
        Field(default="group", description="How to arrange bar series within each bucket.", exclude=True),
    ] = "group",
    palette: Annotated[
        str | list[str] | SkipJsonSchema[None],
        Field(default=None, description="Series colors.", exclude=True),
    ] = None,
    plot_style: Annotated[
        PlotStyle | SkipJsonSchema[None],
        Field(default=None, description="Additional style kwargs passed to each trace.", exclude=True),
    ] = None,
    layout_style: Annotated[
        BarLayoutStyle | SkipJsonSchema[None],
        Field(default=None, description="Additional kwargs passed to plotly.go.Figure(layout).", exclude=True),
    ] = None,
    output_type: Annotated[
        PlotOutputType,
        Field(description="Whether to return rendered HTML or a Plotly figure JSON spec.", exclude=True),
    ] = "html",
    widget_id: Annotated[
        str | SkipJsonSchema[None],
        Field(description="The id of the dashboard widget this chart belongs to.", exclude=True),
    ] = None,
) -> Annotated[str | PlotlyJsonSpec, Field()]:
    """
    Generates a bar or line chart of one statistic of the dataframe's value column.

    The dataframe holds the columns bound to the chart's slots: `category` (the
    x axis: a time, number or category column), and optionally `value` and `series`.
    Time settings are ignored when the x axis is not a time column.

    Args:
    dataframe (pd.DataFrame): The input dataframe.
    chart_type (str): Draw the series as bars or as lines.
    statistic (str): How the value column is summarized per x-axis bucket.
    time_interval (str): The time bucket for a time x axis; "none" plots the raw values.
    compares (ChartCompares): One series per value of the series column, or per time period.
    barmode (str): How to arrange bar series within each bucket.
    palette (str | list[str]): A named matplotlib colormap or a list of colors.
    plot_style (PlotStyle): Style arguments applied to every trace.
    layout_style (BarLayoutStyle): Additional kwargs passed to plotly.go.Figure(layout).
    widget_id (str): The id of the dashboard widget that this chart belongs to.

    Returns:
    The generated chart html as a string, or a PlotlyJsonSpec if output_type is "json"
    """
    if isinstance(compares, dict):
        compares = ChartCompares.model_validate(compares)
    mode = compares.mode if compares else "none"
    is_time = pd.api.types.is_datetime64_any_dtype(dataframe["category"])

    metric = _statistic_param(statistic, dataframe)
    series_column = None
    time_breakdown = None
    if mode == "series":
        if "series" not in dataframe.columns:
            raise ValueError("Series: choose a category column, or set Compares to None.")
        series_column = "series"
    elif mode == "time" and is_time:
        assert compares is not None
        time_breakdown = compares.unit

    if not is_time or time_interval == "none":
        interval = None
    else:
        interval = time_interval

    if series_column is None and time_breakdown is None:
        # a single series: its name is the statistic, so the legend adds nothing
        layout = layout_style.model_copy() if layout_style else BarLayoutStyle()
        if layout.showlegend is None:
            layout.showlegend = False
        layout_style = layout

    return draw_chart(
        dataframe=dataframe,
        x_axis="category",
        figures=[ChartFigure(metric=metric, chart_type=chart_type)],
        time_interval=interval,
        category=series_column,
        time_breakdown=time_breakdown,
        barmode=barmode,
        palette=palette,
        plot_style=plot_style,
        layout_style=layout_style,
        output_type=output_type,
        widget_id=widget_id,
        sort_categories=not is_time and not pd.api.types.is_numeric_dtype(dataframe["category"]),
    )


@register()
def draw_general_pie_chart(
    dataframe: DataFrame[JsonSerializableDataFrameModel],
    statistic: Annotated[
        Statistic,
        Field(
            default="sum",
            title="Statistic",
            description="How the Value column is summarized per slice.",
            json_schema_extra=_one_of(*_STATISTIC_OPTIONS),
        ),
    ] = "sum",
    slice_labels: Annotated[
        Literal["value", "percent", "value+percent"],
        Field(
            default="value+percent",
            title="Slice Labels",
            description="What each slice shows.",
            json_schema_extra=_one_of(*_SLICE_LABEL_OPTIONS),
        ),
    ] = "value+percent",
    palette: Annotated[
        str | list[str],
        Field(
            default=_DEFAULT_PALETTE,
            title="Color Palette",
            description="Slice colors: a named color map, or your own colors (e.g. #123456) cycled in slice order.",
            json_schema_extra=_palette_schema,
        ),
    ] = _DEFAULT_PALETTE,
    output_type: Annotated[
        PlotOutputType,
        Field(description="Whether to return rendered HTML or a Plotly figure JSON spec.", exclude=True),
    ] = "html",
    widget_id: Annotated[
        str | SkipJsonSchema[None],
        Field(description="The id of the dashboard widget this chart belongs to.", exclude=True),
    ] = None,
) -> Annotated[str | PlotlyJsonSpec, Field()]:
    """
    Generates a pie chart with one slice per category, holding one statistic of the value column.

    The dataframe holds the columns bound to the chart's slots: `category` and
    optionally `value`. Rows without a category are dropped.

    Args:
    dataframe (pd.DataFrame): The input dataframe.
    statistic (str): How the value column is summarized per slice.
    slice_labels (str): Whether slices show their value, their percentage, or both.
    palette (str | list[str]): A named matplotlib colormap or a list of colors.
    widget_id (str): The id of the dashboard widget that this chart belongs to.

    Returns:
    The generated chart html as a string, or a PlotlyJsonSpec if output_type is "json"
    """
    from ecoscope.plotting import pie_chart

    metric = _statistic_param(statistic, dataframe)
    dataframe = dataframe.loc[dataframe["category"].notna()]
    groups = sorted(dataframe.groupby("category"), key=lambda group: str(group[0]))
    slices = pd.DataFrame(
        {
            "label": [str(category) for category, _ in groups],
            "value": [summarize_column(group, metric) for _, group in groups],
        }
    )

    colors = _resolve_palette_colors(palette, len(slices))
    plot = pie_chart(
        data=slices,
        value_column="value",
        label_column="label",
        style_kwargs={
            "textinfo": slice_labels,
            "marker_colors": [colors[i % len(colors)] for i in range(len(slices))] if colors else None,
        },
    )
    return _render_figure(plot, output_type, widget_id)
