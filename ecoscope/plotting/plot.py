from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
import shapely
from pandas.core.groupby.generic import DataFrameGroupBy

import ecoscope
from ecoscope.analysis.smoothing import SmoothingConfig, apply_smoothing
from ecoscope.base.utils import color_tuple_to_css

try:
    import plotly.graph_objs as go  # type: ignore[import-untyped]
    from plotly.colors import qualitative  # type: ignore[import-untyped]
    from plotly.subplots import make_subplots  # type: ignore[import-untyped]
    from sklearn.neighbors import KernelDensity  # type: ignore[import-untyped]
except ModuleNotFoundError:
    raise ModuleNotFoundError(
        'Missing optional dependencies required by this module. \
         Please run pip install ecoscope["plotting"]'
    )


class EcoPlotData:
    def __init__(
        self,
        grouped: DataFrameGroupBy,
        x_col: str = "x",
        y_col: str = "y",
        color_col: str | None = None,
        groupby_style: dict | None = None,
        **style,
    ):
        self.grouped = grouped
        self.x_col = x_col
        self.y_col = y_col
        self.color_col = color_col
        self.groupby_style = {} if groupby_style is None else groupby_style
        self.style = style

        if color_col:
            for group, data in grouped:
                color = color_tuple_to_css(data[color_col].unique()[0])

                # The least significant 'group' are our categories. Grouping by a
                # single column gives scalar keys, where group[-1] would be the
                # key's last character rather than the key itself.
                category = group[-1] if isinstance(group, tuple) else group
                if not self.groupby_style.get(category):
                    self.groupby_style[category] = {"marker_color": color}
                else:
                    self.groupby_style[category]["marker_color"] = color

        # Plotting Defaults
        self.style["mode"] = self.style.get("mode", "lines+markers")


def ecoplot(
    data: list[EcoPlotData],
    title: str = "",
    out_path: str | None = None,
    subplot_height: int = 100,
    subplot_width: int = 700,
    vertical_spacing: float = 0.001,
    annotate_name_pos: Tuple[float, float] = (0.01, 0.99),
    y_title_2: str | None = None,
    layout_kwargs: dict | None = None,
    tickformat: str = "%b-%Y",
    **make_subplots_kwargs,
) -> go.Figure:
    groups = sorted(list(set.union(*[set(datum.grouped.groups.keys()) for datum in data])))  # type: ignore[type-var]
    datum_1 = data[0]
    datum_2 = None
    for datum in data[1:]:
        if datum.y_col != datum_1.y_col:
            datum_2 = datum
            break

    n = len(groups)

    fig = make_subplots(
        **{
            **dict(
                rows=n,
                cols=1,
                shared_xaxes="all",
                vertical_spacing=vertical_spacing,
                x_title=data[0].x_col,
                y_title=data[0].y_col,
                row_heights=list(np.repeat(subplot_height, n)),
                column_widths=[subplot_width],
                specs=[[{"secondary_y": datum_2 is not None}]] * len(groups),
            ),
            **make_subplots_kwargs,
        }
    )

    for i, name in enumerate(groups, 1):
        for datum in data:
            try:
                df = datum.grouped.get_group(name)
            except KeyError:
                continue

            timeseries = go.Scatter(
                x=df[datum.x_col],
                y=df[datum.y_col],
                name=name,
                **{**datum.style, **datum.groupby_style.get(name, {})},
            )
            fig.add_trace(
                timeseries,
                row=i,
                col=1,
                secondary_y=datum.y_col is not datum_1.y_col,
            )

    fig.update_xaxes(tickformat=tickformat)

    fig.layout.annotations[1]["font"]["color"] = datum_1.style.get("line", {}).get("color", "black")

    if datum_2 is not None:
        fig.layout.annotations = list(fig.layout.annotations) + [
            go.layout.Annotation(
                {
                    "font": {
                        "size": 16,
                        "color": datum_2.style.get("line", {}).get("color", "black"),
                    },
                    "showarrow": False,
                    "text": y_title_2 or datum_2.y_col,
                    "textangle": -90,
                    "x": 1,
                    "xanchor": "right",
                    "xref": "paper",
                    "xshift": +40,
                    "y": 0.5,
                    "yanchor": "middle",
                    "yref": "paper",
                },
            )
        ]

    fig["layout"].update(
        title={
            "text": title,
            "xanchor": "center",
            "x": 0.5,
        },
    )

    fig.update_layout(**{**dict(showlegend=False), **(layout_kwargs or {})})

    if annotate_name_pos is not None:
        for i, name in enumerate(groups, 1):
            fig.add_annotation(
                text=name,
                showarrow=False,
                xref="x domain",
                yref="y domain",
                x=annotate_name_pos[0],
                y=annotate_name_pos[1],
                row=i,
                col=1,
            )

    if out_path is not None:
        fig.write_image(out_path, height=n * subplot_height)

    return fig


def add_seasons(fig: go.Figure, season_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(figure=fig, specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=pd.concat([season_df.start, season_df.end]).sort_values(),
            y=season_df.season.repeat(2),
            fill="tozeroy",
            fillcolor="rgba(0,0,255,0.1)",
            mode="none",
        ),
        secondary_y=True,
    )
    fig.update_yaxes(categoryorder="array", categoryarray=["dry", "wet"])
    return fig


def mcp(relocations: ecoscope.Relocations) -> go.Figure:
    relocations.gdf.to_crs(relocations.gdf.estimate_utm_crs(), inplace=True)

    areas = []
    times = []
    total = shapely.geometry.GeometryCollection()
    for time, obs in relocations.gdf.groupby(pd.Grouper(key="fixtime", freq="1D"), as_index=False):
        if obs.size:
            total = total.union(obs.geometry.unary_union).convex_hull
            areas.append(total.area)
            times.append(time)

    areas_np = np.array(areas)
    times_np = np.array(times)
    times_np[0] = relocations.gdf["fixtime"].iat[0]
    times_np[-1] = relocations.gdf["fixtime"].iat[-1]

    fig = go.FigureWidget()

    fig.add_trace(go.Scatter(x=times_np, y=areas_np / (1000**2)))

    fig.update_layout(
        margin_b=15,
        margin_l=50,
        margin_r=10,
        margin_t=25,
        title="MCP Asymptote",
        yaxis_title="MCP Area (km^2)",
        showlegend=False,
    )

    return fig


def nsd(relocations: ecoscope.Relocations) -> go.Figure:
    relocations.gdf.to_crs(relocations.gdf.estimate_utm_crs(), inplace=True)

    times = relocations.gdf["fixtime"]
    distances = relocations.gdf.distance(relocations.gdf.geometry.iat[0]) ** 2

    fig = go.FigureWidget()

    fig.add_trace(go.Scatter(x=times, y=distances / (1000**2)))

    fig.update_layout(
        margin_b=15,
        margin_l=50,
        margin_r=10,
        margin_t=25,
        title="Net Square Displacement (NSD)",
        yaxis_title="NSD (km^2)",
        showlegend=False,
    )

    return fig


def speed(trajectory: ecoscope.Trajectory) -> go.Figure:
    times = np.column_stack(
        [
            trajectory.gdf["segment_start"],
            trajectory.gdf["segment_start"],
            trajectory.gdf["segment_end"],
            trajectory.gdf["segment_end"],
        ]
    ).flatten()
    speeds = np.column_stack(
        [
            np.zeros(len(trajectory.gdf)),
            trajectory.gdf["speed_kmhr"],
            trajectory.gdf["speed_kmhr"],
            np.zeros(len(trajectory.gdf)),
        ]
    ).flatten()

    fig = go.FigureWidget()

    fig.add_trace(go.Scatter(x=times, y=speeds))

    fig.update_layout(
        margin_b=15,
        margin_l=50,
        margin_r=10,
        margin_t=25,
        title="Speed",
        yaxis_title="Speed (km/h)",
        showlegend=False,
    )

    return fig


def plot_seasonal_dist(
    ndvi_vals: pd.Series, cuts: list[float], bandwidth: float = 0.05, output_file: str | None = None
) -> go.Figure:
    x = ndvi_vals.sort_values().to_numpy().reshape(-1, 1)
    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(x)
    dens = np.exp(kde.score_samples(x))
    fig = go.Figure(
        data=go.Scatter(
            x=x.ravel(),
            y=dens,
            fill=None,
            showlegend=False,
            mode="lines",
            line={
                "width": 1,
                "shape": "spline",
            },
        )
    )

    [
        fig.add_vline(
            x=i, line_width=3, line_dash="dash", line_color="red", annotation_text=" Cut Val: {:.2f}".format(i)
        )
        for i in cuts[1:-1]
    ]
    fig.update_layout(xaxis_title="NDVI")
    if output_file:
        fig.write_image(output_file)
    return fig


def stacked_bar_chart(
    data: EcoPlotData, agg_function: str, stack_column: str, layout_kwargs: dict | None = None
) -> go.Figure:
    """
    Creates a stacked bar chart from the provided EcoPlotData object
    Parameters
    ----------
    data: ecoscope.Plotting.EcoPlotData
        The data to plot, counts categorical data.y_col values for data.x_col
    agg_function: str
        The pandas.Dataframe.aggregate() function to run ie; 'count', 'sum'
    stack_column: str
        The name of the column in the data to build stacks from, should be categorical
    layout_kwargs: dict
        Additional kwargs passed to plotly.go.Figure(layout)
    Returns
    -------
    fig : plotly.graph_objects.Figure
        The plotly bar chart
    """
    # TODO cleanup EPD defaults
    data.style.pop("mode")

    fig = go.Figure(layout=layout_kwargs)

    x_axis_name = data.x_col
    y_axis_name = data.y_col

    agg = (
        data.grouped[y_axis_name]
        .agg(agg_function)
        .to_frame(agg_function)
        .unstack(fill_value=0)
        .stack(future_stack=True)
        .reset_index()
    )

    x = agg[x_axis_name].unique()
    for category in agg[stack_column].unique():
        fig.add_trace(
            go.Bar(
                x=x,
                y=list(agg[agg[stack_column] == category][agg_function]),
                name=str(category),
                **{**data.style, **(data.groupby_style.get(category) or {})},
            )
        )

    fig.update_layout(barmode="stack")
    return fig


@dataclass
class BarConfig:
    """
    A class to represent configs for an individual bar in a bar chart.
    Attributes:
    ----------
    column : str
        The name of the column to be used for the bar.
    agg_func : str
        The aggregation function to be applied to the column data.
    label : str
        The label for the bar.
    style : dict, optional
        A dictionary containing style options for the individual bar (default is None).
    show_label : bool, optional
        A boolean indicating whether to show the label on the bar (default is False).
    """

    column: str
    agg_func: str
    label: str
    style: dict | None = None
    show_label: bool = False


def bar_chart(
    data: pd.DataFrame,
    bar_configs: list[BarConfig],
    category: str,
    layout_kwargs: dict | None = None,
) -> go.Figure:
    """
    Creates a bar chart from the provided dataframe
    Parameters
    ----------
    data: pd.DataFrame
        The data to plot
    bar_configs: a list of BarConfigs
        Specification for the bar chart, including labels, columns, and functions for aggregation.
    category: str
        The column name in the dataframe to group by and use as the x-axis categories.
    layout_kwargs: dict
        Additional kwargs passed to plotly.go.Figure(layout)
    Returns
    -------
    fig : plotly.graph_objects.Figure
        The plotly bar chart
    """
    fig = go.Figure(layout=layout_kwargs)

    named_aggs = {x.label: (x.column, x.agg_func) for x in bar_configs}

    result_data = data.groupby(category).agg(**named_aggs).reset_index()  # type: ignore[call-overload]

    for x in bar_configs:
        trace_kwargs = x.style.copy() if x.style else {}
        if x.show_label:
            trace_kwargs["text"] = result_data[x.label]

        fig.add_trace(
            go.Bar(
                name=x.label,
                x=result_data[category],
                y=result_data[x.label],
                **trace_kwargs,
            )
        )

    return fig


def line_chart(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    category_column: str | None = None,
    line_kwargs: dict | None = None,
    layout_kwargs: dict | None = None,
    smoothing: SmoothingConfig | None = None,
):
    """
    Creates a line chart from the provided dataframe
    Parameters
    ----------
    data: pd.DataFrame
        The data to plot
    x_column: str
        The name of the dataframe column to pull x-axis values from
    y_column: str
        The name of the dataframe column to pull y-axis values from
    category_column: str
        The column name in the dataframe to group by and use as separate traces.
    line_kwargs: dict
        Line style kwargs passed to plotly.go.Scatter()
    layout_kwargs: dict
        Additional kwargs passed to plotly.go.Figure(layout)
    smoothing: SmoothingConfig
        Configuration for line smoothing. When set, creates two layers:
        a smoothed line and original data point markers.
    Returns
    -------
    fig : plotly.graph_objects.Figure
        The plotly line chart
    """
    fig = go.Figure(layout=layout_kwargs)

    groups = [(None, data)] if not category_column else data.groupby(category_column)
    default_colors = go.Figure().layout.template.layout.colorway or go.Layout().template.layout.colorway

    for i, (name, group_data) in enumerate(groups):
        x = np.asarray(group_data[x_column])
        y = np.asarray(group_data[y_column])

        if smoothing is not None:
            x_smooth, y_smooth = apply_smoothing(x, y, smoothing)
            color = (line_kwargs or {}).get("color") or default_colors[i % len(default_colors)]
            line_style = dict(line_kwargs or {}, color=color)
            # Layer 1: Smoothed line (no markers, no hover)
            fig.add_trace(
                go.Scatter(
                    x=x_smooth,
                    y=y_smooth,
                    mode="lines",
                    line=line_style,
                    name=name,
                    legendgroup=name,
                    showlegend=name is not None,
                    hoverinfo="skip",
                )
            )
            # Layer 2: Original data points (markers only, same color as line)
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="markers",
                    marker=dict(color=color),
                    name=name,
                    legendgroup=name,
                    showlegend=False,
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines+markers",
                    line=line_kwargs,
                    name=name,
                )
            )

    fig.update_layout(layout_kwargs)
    return fig


def pie_chart(
    data: pd.DataFrame,
    value_column: str,
    label_column: str | None = None,
    color_column: str | None = None,
    style_kwargs: dict | None = None,
    layout_kwargs: dict | None = None,
) -> go.Figure:
    """
    Creates a pie chart from the provided dataframe
    Parameters
    ----------
    data: pd.Dataframe
        The data to plot
    value_column: str
        The name of the dataframe column to pull slice values from
        If the column contains non-numeric values, it is assumed to be categorical
            and the pie slices will be a count of the occurrences of the category
    label_column: str
        The name of the dataframe column to label slices with, required if the data in value_column is numeric
    style_kwargs: dict
        Additional style kwargs passed to go.Pie()
    layout_kwargs: dict
        Additional kwargs passed to plotly.go.Figure(layout)
    Returns
    -------
    fig : plotly.graph_objects.Figure
        The plotly bar chart
    """
    if style_kwargs is None:
        style_kwargs = {}

    labels: np.typing.ArrayLike
    values: np.typing.ArrayLike
    if pd.api.types.is_numeric_dtype(data[value_column]):
        if label_column is not None:
            labels = data[label_column]
            values = data[value_column]
            if color_column:
                style_kwargs["marker_colors"] = [color_tuple_to_css(color) for color in data[color_column]]

        else:
            raise ValueError("numerical values require a label column to")
    else:  # assume categorical
        labels = data[value_column].unique()
        values = data[value_column].value_counts(sort=False)
        if color_column:
            style_kwargs["marker_colors"] = [color_tuple_to_css(color) for color in data[color_column].unique()]

    fig = go.Figure(data=go.Pie(labels=labels, values=values, **style_kwargs), layout=layout_kwargs)
    return fig


def _ring_label(value) -> str | None:
    """A ring value as slice text; missing or "" ends the path (None). 2020.0 -> "2020", since
    pandas stores a whole-number column that has a missing value as floats."""
    if pd.isna(value) or value == "":
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _lump_to_top_n(
    data: pd.DataFrame, parents: list[str], ring: str, size: pd.Series, top_n: int, pinned: set
) -> tuple[pd.Series, set[str]]:
    """The ring's values with all but the top_n largest per parent (pinned values aside) as
    "Other (k values)", and the "Other" labels made. A single leftover value keeps its own
    slice: an "Other" holding one value would hide its label without saving any room."""
    groups = [data[p] for p in parents] if parents else [pd.Series(0, index=data.index)]
    lumped, others = data[ring].copy(), set()
    for _, idx in data.groupby(groups, dropna=False).groups.items():
        sub = data.loc[idx, ring]
        totals = size.loc[idx].groupby(sub).sum()
        ranked = sorted((v for v in totals.index if v not in pinned), key=lambda v: (-totals[v], v))
        rest = ranked[top_n:]
        if len(rest) > 1:
            label = f"Other ({len(rest)} values)"
            lumped.loc[sub.index[sub.isin(rest)]] = label
            others.add(label)
    return lumped, others


def _path_id(path: tuple[str, ...]) -> str:
    """A slice id: the path joined by "/", with "/" (and "\\") inside values escaped so
    "x/y" and x -> y stay two slices."""
    return "/".join(part.replace("\\", "\\\\").replace("/", "\\/") for part in path)


def sunburst_chart(
    data: pd.DataFrame,
    ring_columns: list[str],
    value_column: str | None = None,
    color_column: str | None = None,
    palette: list[str] | None = None,
    top_n: int | None = None,
    pinned_values: list[str] | None = None,
    other_color: str = "#c9c7c0",
    expand_other: bool = False,
    color_ring: int = 0,
    style_kwargs: dict | None = None,
    layout_kwargs: dict | None = None,
) -> go.Figure:
    """
    Creates a sunburst chart from the provided dataframe
    Parameters
    ----------
    data: pd.Dataframe
        The data to plot, one row per record
    ring_columns: list[str]
        The columns drawn as rings, inside out. Values are shown as text, so 1 and "1" are
        one slice. A missing value (or "") ends that record's path: it adds no slice in
        that ring or any ring outside it
    value_column: str
        A numeric column summed for each slice's size; missing values count as 0.
        If not set, each record counts once
    color_column: str
        A column of colours for the values of ring color_ring, the inner ring by default (RGBA
        tuples or css strings); the first colour seen for a value is used. Outer slices take the
        colour of their color_ring value
    palette: list[str]
        Css colours cycled over the inner ring's values; ignored if color_column colours the inner ring
    top_n: int
        Keep the top_n largest slices within each parent and merge the rest into "Other (k values)",
        when two or more are left over
    pinned_values: list[str]
        Values never merged into "Other" and not counted towards top_n
    other_color: str
        The colour of "Other" slices
    expand_other: bool
        Keep the merged values inside "Other" instead of dropping their names: clicking "Other"
        shows them, each with its own outer rings. Inner-ring values inside "Other" take the next
        palette colours (largest first; plotly's default palette if none is given). Shows as many
        levels at once as there are rings (maxdepth), so a merged value's rings appear once "Other" is opened
    color_ring: int
        The ring (0 = inner) that color_column colours. Rings inside it take palette's colours, so
        e.g. incidents can share one colour while their event types keep the event-type colours
    style_kwargs: dict
        Additional style kwargs passed to go.Sunburst()
    layout_kwargs: dict
        Additional kwargs passed to plotly.go.Figure(layout)
    Returns
    -------
    fig : plotly.graph_objects.Figure
        The plotly sunburst chart
    """
    # a fresh index: top_n lumping looks rows up by index label, which a duplicated index breaks
    data = data.reset_index(drop=True)
    for ring in ring_columns:
        data[ring] = data[ring].map(_ring_label)
    data = data.dropna(subset=ring_columns[:1])
    if not 0 <= color_ring < len(ring_columns):
        raise ValueError(f"color_ring must be between 0 and {len(ring_columns) - 1}, got {color_ring}")
    if data.empty:
        return go.Figure(layout=layout_kwargs)
    ring_colors = _value_colors(data, ring_columns[color_ring], color_column) if color_column else {}

    size = data[value_column].fillna(0) if value_column else pd.Series(1, index=data.index)
    if expand_other and top_n is not None:
        slices = _expanded_slices(
            data, ring_columns, size, top_n, pinned_values, ring_colors, color_ring, palette, other_color
        )
        # "Other" adds a level; show only as many as there are rings, so the first view looks as usual
        return _sunburst_figure(*slices, {"maxdepth": len(ring_columns), **(style_kwargs or {})}, layout_kwargs)
    others: list[set[str]] = [set() for _ in ring_columns]
    if top_n is not None:
        pinned = {_ring_label(v) for v in pinned_values or []}  # compared as text, like the rings
        for depth, ring in enumerate(ring_columns):
            data[ring], others[depth] = _lump_to_top_n(data, ring_columns[:depth], ring, size, top_n, pinned)

    inner_colors: dict = {}
    if color_column and color_ring == 0:
        inner_colors = ring_colors
    elif palette:
        inner = data[ring_columns[0]].unique()
        inner_colors = {v: palette[i % len(palette)] for i, v in enumerate(inner)}

    ids, labels, parents, values, colors = [], [], [], [], []
    for depth in range(len(ring_columns)):
        path_columns = ring_columns[: depth + 1]
        rows = data[path_columns].notna().all(axis=1)
        totals = size[rows].groupby([data.loc[rows, c] for c in path_columns], sort=False).sum()
        for path, value in totals.items():
            path = path if isinstance(path, tuple) else (path,)
            ids.append(_path_id(path))
            parents.append(_path_id(path[:-1]))
            labels.append(path[-1])
            values.append(value)
            in_other = any(part in others[d] for d, part in enumerate(path))
            if in_other:
                colors.append(other_color)
            elif color_ring and depth >= color_ring:
                colors.append(ring_colors.get(path[color_ring], ""))
            else:
                colors.append(inner_colors.get(path[0], ""))

    return _sunburst_figure(ids, labels, parents, values, colors, style_kwargs, layout_kwargs)


def _value_colors(data: pd.DataFrame, ring: str, color_column: str) -> dict:
    """Each ring value's colour: the first one color_column gives it, as css."""
    firsts = data.groupby(ring, sort=False)[color_column].first()
    return {v: c if isinstance(c, str) else color_tuple_to_css(c) for v, c in firsts.items()}


def _sunburst_figure(ids, labels, parents, values, colors, style_kwargs, layout_kwargs) -> go.Figure:
    trace_kwargs = {
        "branchvalues": "total",
        "textinfo": "label+percent parent",
        "hovertemplate": "<b>%{label}</b><br>%{value}<br>%{percentParent:.1%} of %{parent}"
        "<br>%{percentRoot:.1%} of total<extra></extra>",
        **(style_kwargs or {}),
    }
    return go.Figure(
        data=go.Sunburst(ids=ids, labels=labels, parents=parents, values=values, marker_colors=colors, **trace_kwargs),
        layout=layout_kwargs,
    )


def _expanded_slices(
    data: pd.DataFrame,
    ring_columns: list[str],
    size: pd.Series,
    top_n: int,
    pinned_values: list[str] | None,
    ring_colors: dict,
    color_ring: int,
    palette: list[str] | None,
    other_color: str,
) -> tuple[list, list, list, list, list]:
    """Slices where each merged value sits under its "Other" instead of becoming it: a record's
    path is its ring values, with "Other (k values)" put in front of any value merged in its ring."""
    pinned = {_ring_label(v) for v in pinned_values or []}
    # ranked within each record's real parents, so the rings under a merged value are kept and lumped too
    lumped = [
        _lump_to_top_n(data, ring_columns[:d], ring, size, top_n, pinned)[0] for d, ring in enumerate(ring_columns)
    ]

    inner = data[ring_columns[0]]
    if ring_colors and color_ring == 0:
        inner_colors = ring_colors
    else:
        # largest first, so the kept values take the first colours and those inside Other the next ones
        totals = size.groupby(inner).sum()
        ranked = sorted(totals.index, key=lambda v: (-totals[v], v))
        colours = palette or qualitative.Plotly
        inner_colors = {v: colours[i % len(colours)] for i, v in enumerate(ranked)}

    values: dict[tuple, float] = {}
    colors: dict[tuple, str] = {}
    rings = [data[r].tolist() for r in ring_columns]
    for i, weight in enumerate(size.tolist()):
        path: list[str] = []
        for d in range(len(ring_columns)):
            value, merged = rings[d][i], str(lumped[d].iat[i])
            if value is None or pd.isna(value):
                break
            if merged != value:  # merged into "Other": keep the value, one level down
                path.append(merged)
                colors.setdefault(tuple(path), other_color)
            path.append(value)
            if color_ring and d >= color_ring:
                colors.setdefault(tuple(path), ring_colors.get(rings[color_ring][i], ""))
            else:
                colors.setdefault(tuple(path), inner_colors.get(rings[0][i], ""))
        for k in range(1, len(path) + 1):
            values[tuple(path[:k])] = values.get(tuple(path[:k]), 0) + weight

    ids = [_path_id(p) for p in values]
    parents = [_path_id(p[:-1]) for p in values]
    labels = [p[-1] for p in values]
    return ids, labels, parents, list(values.values()), [colors[p] for p in values]


def draw_historic_timeseries(
    df: pd.DataFrame,
    current_value_column: str,
    current_value_title: str,
    historic_min_column: str | None = None,
    historic_max_column: str | None = None,
    historic_band_title: str = "Historic Min-Max",
    historic_mean_column: str | None = None,
    historic_mean_title: str = "Historic Mean",
    layout_kwargs: dict | None = None,
    upper_lower_band_style: dict | None = None,
    historic_mean_style: dict | None = None,
    current_value_style: dict | None = None,
    time_column: str = "img_date",
) -> go.Figure:
    """
    Creates a timeseries plot compared with historical values
    Parameters
    ----------
    df: pd.Dataframe
        The data to plot
    current_value_column: str
        The name of the dataframe column to pull slice values from
    current_value_title: str
        The title shown in the plot legend for current value
    historic_min_column: str
        The name of the dataframe column to pull historic min values from.
        historic_min_column and historic_max_column should exist together.
    historic_max_column: str
        The name of the dataframe column to pull historic max values from.
        historic_min_column and historic_max_column should exist together.
    historic_band_title: str
        The title shown in the plot legend for historic band
    historic_mean_column: str
        The name of the dataframe column to pull historic mean values from
    historic_mean_title: str
        The title shown in the plot legend for historic mean values
    layout_kwargs: dict
        Additional kwargs passed to plotly.go.Figure(layout)
    time_column: str
        The time column. Default: "img_date"
    Returns
    -------
    fig : plotly.graph_objects.Figure
        The plotly bar chart
    """
    if upper_lower_band_style is None:
        upper_lower_band_style = {"mode": "lines", "line_color": "green"}
    if historic_mean_style is None:
        historic_mean_style = {"mode": "lines", "line": {"color": "green", "dash": "dot"}}
    if current_value_style is None:
        current_value_style = {"mode": "lines", "line_color": "navy"}

    fig = go.Figure(layout=layout_kwargs)

    if historic_max_column and historic_min_column:
        # add the upper bound
        fig.add_trace(
            go.Scatter(
                x=df[time_column],
                y=df[historic_max_column],
                fill=None,
                name="",
                showlegend=False,
                **upper_lower_band_style,
            )
        )

        # lower band
        fig.add_trace(
            go.Scatter(
                x=df[time_column],
                y=df[historic_min_column],
                fill="tonexty",
                name=historic_band_title,
                **upper_lower_band_style,
            )
        )

    if historic_mean_column:
        # add the historic mean
        fig.add_trace(
            go.Scatter(
                x=df[time_column],
                y=df[historic_mean_column],
                fill=None,
                name=historic_mean_title,
                **historic_mean_style,
            )
        )

    # add current values
    fig.add_trace(
        go.Scatter(
            x=df[time_column],
            y=df[current_value_column],
            fill=None,
            name=current_value_title,
            **current_value_style,
        )
    )

    return fig
