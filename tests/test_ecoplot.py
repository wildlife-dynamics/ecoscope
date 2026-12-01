import numpy as np
import pandas as pd
import pytest

from ecoscope import Trajectory
from ecoscope.analysis.classifier import apply_color_map
from ecoscope.analysis.smoothing import SmoothingConfig
from ecoscope.plotting.plot import (
    BarConfig,
    EcoPlotData,
    bar_chart,
    draw_historic_timeseries,
    ecoplot,
    line_chart,
    mcp,
    nsd,
    pie_chart,
    speed,
    stacked_bar_chart,
    sunburst_chart,
)


@pytest.fixture
def chart_df():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "category": ["A", "B", "B", "B"],
            "type": ["A", "B", "C", "D"],
            "value": [25, 40, 65, 150],
            "time": ["2024-07-22", "2024-07-22", "2024-07-22", "2024-07-21"],
        }
    )
    df.set_index("id", inplace=True)
    return df


def test_ecoplot(movebank_relocations):
    traj = Trajectory.from_relocations(movebank_relocations)
    epd = EcoPlotData(traj.gdf.groupby("groupby_col"), "segment_start", "speed_kmhr", line=dict(color="blue"))
    figure = ecoplot([epd], "EcoPlot")

    habiba = traj.gdf.loc[traj.gdf["groupby_col"] == "Habiba"]
    salif = traj.gdf.loc[traj.gdf["groupby_col"] == "Salif Keita"]

    assert len(figure.data) == 2

    assert figure.data[0].name == "Habiba"
    assert np.equal(figure.data[0].x, habiba["segment_start"].apply(lambda x: x.asm8)).all()
    assert np.equal(figure.data[0].y, habiba["speed_kmhr"].array).all()

    assert figure.data[1].name == "Salif Keita"
    assert np.equal(figure.data[1].x, salif["segment_start"].apply(lambda x: x.asm8)).all()
    assert np.equal(figure.data[1].y, salif["speed_kmhr"].array).all()


def test_ecoplot_color_col_single_column_groupby():
    # Multi-character names: with a single grouping column the keys are scalars,
    # so the colour must be keyed by the whole name, not its last character.
    df = pd.DataFrame(
        {
            "name": ["Habiba", "Habiba", "Salif Keita", "Salif Keita"],
            "time": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-02"]),
            "nsd": [0.0, 1.0, 0.0, 2.0],
            "colors": [(255, 0, 0, 255), (255, 0, 0, 255), (0, 0, 255, 255), (0, 0, 255, 255)],
        }
    )
    epd = EcoPlotData(df.groupby("name"), "time", "nsd", color_col="colors", mode="lines")
    assert set(epd.groupby_style) == {"Habiba", "Salif Keita"}

    figure = ecoplot([epd])
    colors = {trace.name: trace.marker.color for trace in figure.data}
    assert colors == {"Habiba": "rgba(255, 0, 0, 1.0)", "Salif Keita": "rgba(0, 0, 255, 1.0)"}


def test_ecoplot_color_col_multi_column_groupby():
    # With several grouping columns the least significant key is still the category.
    df = pd.DataFrame(
        {
            "site": ["North", "North", "South"],
            "name": ["Habiba", "Salif Keita", "Habiba"],
            "time": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-01"]),
            "nsd": [1.0, 2.0, 3.0],
            "colors": [(255, 0, 0, 255), (0, 0, 255, 255), (255, 0, 0, 255)],
        }
    )
    epd = EcoPlotData(df.groupby(["site", "name"]), "time", "nsd", color_col="colors")
    assert epd.groupby_style == {
        "Habiba": {"marker_color": "rgba(255, 0, 0, 1.0)"},
        "Salif Keita": {"marker_color": "rgba(0, 0, 255, 1.0)"},
    }


def test_mcp(movebank_relocations):
    figure = mcp(movebank_relocations)

    assert len(figure.data) == 1
    assert movebank_relocations.gdf["fixtime"].iat[0] == figure.data[0].x[0]
    assert movebank_relocations.gdf["fixtime"].iat[-1] == figure.data[0].x[-1]


def test_nsd(movebank_relocations):
    figure = nsd(movebank_relocations)

    assert len(figure.data) == 1
    assert len(figure.data[0].x) == len(movebank_relocations.gdf)
    assert len(figure.data[0].y) == len(movebank_relocations.gdf)


def test_speed(movebank_relocations):
    traj = Trajectory.from_relocations(movebank_relocations)
    figure = speed(traj)

    assert len(figure.data) == 1
    len(figure.data[0].x) == len(traj.gdf) * 4
    len(figure.data[0].y) == len(traj.gdf) * 4


def test_stacked_no_style(chart_df):
    gb = chart_df.groupby(["time", "category"])
    epd = EcoPlotData(gb, "time", "category", groupby_style=None)
    chart = stacked_bar_chart(epd, agg_function="count", stack_column="category")

    # we should have 2 categorical buckets
    assert len(chart.data) == 2
    assert chart.data[0].name == "A"
    assert chart.data[1].name == "B"
    # Should be the count of A and B for our 2 dates
    assert chart.data[0].y == (0, 1)
    assert chart.data[1].y == (1, 2)


def test_stacked_bar_chart_categorical(chart_df):
    style = {"marker_line_color": "black", "xperiodalignment": "middle"}
    layout_kwargs = {"plot_bgcolor": "gray", "xaxis_dtick": 86400000}

    chart_df = apply_color_map(chart_df, "category", cmap=["#FF0000", "#0000FF"], output_column_name="colors")

    gb = chart_df.groupby(["time", "category"])
    epd = EcoPlotData(gb, "time", "category", color_col="colors", **style)
    chart = stacked_bar_chart(epd, agg_function="count", stack_column="category", layout_kwargs=layout_kwargs)

    # we should have 2 categorical buckets
    assert len(chart.data) == 2
    assert chart.data[0].name == "A"
    assert chart.data[1].name == "B"
    # Should be the count of A and B for our 2 dates
    assert chart.data[0].y == (0, 1)
    assert chart.data[1].y == (1, 2)
    # validate style kwargs
    assert chart.layout.plot_bgcolor == "gray"
    assert chart.data[0].xperiodalignment == chart.data[1].xperiodalignment == "middle"
    assert chart.data[0].marker.line.color == chart.data[1].marker.line.color == "black"
    assert chart.data[0].marker.color == "rgba(255, 0, 0, 1.0)"
    assert chart.data[1].marker.color == "rgba(0, 0, 255, 1.0)"


def test_stacked_bar_chart_numerical(chart_df):
    groupby_style = {"A": {"marker_color": "yellow"}, "B": {"marker_color": "green"}}
    style = {"marker_line_color": "black", "xperiodalignment": "middle"}
    layout_kwargs = {"plot_bgcolor": "gray", "xaxis_dtick": 86400000}

    gb = chart_df.groupby(["time", "category"])
    epd = EcoPlotData(gb, "time", "value", groupby_style=groupby_style, **style)
    chart = stacked_bar_chart(epd, agg_function="sum", stack_column="category", layout_kwargs=layout_kwargs)

    # we should have 2 categorical buckets
    assert len(chart.data) == 2
    assert chart.data[0].name == "A"
    assert chart.data[1].name == "B"
    # Should be the the sum of values by A and B over time
    assert chart.data[0].y == (0, 25)
    assert chart.data[1].y == (150, 105)
    # validate style kwargs
    assert chart.layout.plot_bgcolor == "gray"
    assert chart.data[0].xperiodalignment == chart.data[1].xperiodalignment == "middle"
    assert chart.data[0].marker.line.color == chart.data[1].marker.line.color == "black"
    assert chart.data[1].marker.color == "green"


def test_bar_chart(chart_df):
    bar_configs = [
        BarConfig(
            column="value",
            agg_func="mean",
            label="Mean",
        ),
        BarConfig(
            column="value",
            agg_func="sum",
            label="Sum",
        ),
    ]
    chart = bar_chart(chart_df, bar_configs=bar_configs, category="category")

    assert chart.data[0].name == "Mean"
    assert (chart.data[0].x == ["A", "B"]).all()
    assert (chart.data[0].y == [25, 85]).all()

    assert chart.data[1].name == "Sum"
    assert (chart.data[1].x == ["A", "B"]).all()
    assert (chart.data[1].y == [25, 255]).all()


def test_bar_chart_with_label(chart_df):
    bar_configs = [
        BarConfig(
            column="value",
            agg_func="mean",
            label="Mean",
            show_label=True,
            style={"textposition": "outside", "texttemplate": "%{text:.2f}"},
        ),
        BarConfig(
            column="value",
            agg_func="sum",
            label="Sum",
            show_label=False,
        ),
    ]
    chart = bar_chart(chart_df, bar_configs=bar_configs, category="category")

    assert chart.data[0].name == "Mean"
    assert (chart.data[0].x == ["A", "B"]).all()
    assert (chart.data[0].y == [25, 85]).all()
    assert (chart.data[0].text == (25, 85)).all()

    assert chart.data[1].name == "Sum"
    assert (chart.data[1].x == ["A", "B"]).all()
    assert (chart.data[1].y == [25, 255]).all()


def test_line_chart(chart_df):
    chart = line_chart(chart_df, x_column="type", y_column="value")

    assert (chart.data[0].x == ["A", "B", "C", "D"]).all()
    assert (chart.data[0].y == [25, 40, 65, 150]).all()


def test_line_chart_with_category(chart_df):
    chart = line_chart(chart_df, x_column="type", y_column="value", category_column="category")

    assert chart.data[0].name == "A"
    assert (chart.data[0].x == ["A"]).all()
    assert (chart.data[0].y == [25]).all()

    assert chart.data[1].name == "B"
    assert (chart.data[1].x == ["B", "C", "D"]).all()
    assert (chart.data[1].y == [40, 65, 150]).all()


def test_line_chart_with_smoothing():
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [10.0, 0.5, 10.0, 0.5, 10.0],
        }
    )
    config = SmoothingConfig(method="spline", y_min=0, resolution=50)
    chart = line_chart(data=df, x_column="x", y_column="y", smoothing=config)

    # Should have 2 traces: smoothed line + original markers

    assert len(chart.data) == 2
    # First trace: smoothed line
    assert chart.data[0].mode == "lines"
    assert len(chart.data[0].x) == 250  # 5 * 50 interpolation points
    assert np.all(np.array(chart.data[0].y) >= 0)  # y_min clamping
    # Second trace: original markers
    assert chart.data[1].mode == "markers"
    assert len(chart.data[1].x) == 5


def test_line_chart_with_smoothing_and_category():
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [10.0, 0.5, 10.0, 0.5, 10.0, 5.0, 8.0, 3.0, 7.0, 4.0],
            "category": ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"],
        }
    )
    config = SmoothingConfig(method="spline", y_min=0)
    chart = line_chart(
        data=df,
        x_column="x",
        y_column="y",
        category_column="category",
        smoothing=config,
    )

    # Should have 4 traces: 2 categories x (smoothed line + markers)
    assert len(chart.data) == 4
    # Check traces for category A
    assert chart.data[0].name == "A"
    assert chart.data[0].mode == "lines"
    assert chart.data[1].name == "A"
    assert chart.data[1].mode == "markers"
    # Check traces for category B
    assert chart.data[2].name == "B"
    assert chart.data[2].mode == "lines"
    assert chart.data[3].name == "B"
    assert chart.data[3].mode == "markers"


def test_pie_chart_no_style(chart_df):
    chart = pie_chart(chart_df, value_column="category")

    assert (chart.data[0].labels == ["A", "B"]).all()
    assert (chart.data[0].values == [1, 3]).all()


def test_pie_chart_categorical(chart_df):
    layout = {}
    apply_color_map(chart_df, "category", cmap=["#FF0000", "#00FF00"], output_column_name="colors")
    style = {"marker_line_color": "#000000", "marker_line_width": 2, "textinfo": "value"}
    chart = pie_chart(
        chart_df, value_column="category", style_kwargs=style, color_column="colors", layout_kwargs=layout
    )

    assert (chart.data[0].labels == ["A", "B"]).all()
    assert (chart.data[0].values == [1, 3]).all()
    assert chart.data[0].marker.line.color == "#000000"
    assert chart.data[0].marker.line.width == 2
    assert chart.data[0].marker.colors == (
        "rgba(255, 0, 0, 1.0)",
        "rgba(0, 255, 0, 1.0)",
    )


def test_pie_chart_numerical():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "type": ["A", "B", "C", "D", "A"],
            "value": [25, 40, 65, 150, 50],
        }
    )
    layout = {}
    apply_color_map(df, "value", cmap=["#FF0000", "#00FF00", "#0000FF", "#FFFFFF"], output_column_name="colors")
    style = {"marker_line_color": "#000000", "marker_line_width": 2, "textinfo": "value"}
    chart = pie_chart(
        df,
        value_column="value",
        label_column="type",
        style_kwargs=style,
        color_column="colors",
        layout_kwargs=layout,
    )

    assert (chart.data[0].labels == ["A", "B", "C", "D", "A"]).all()
    assert (chart.data[0].values == [25, 40, 65, 150, 50]).all()
    assert chart.data[0].marker.line.color == "#000000"
    assert chart.data[0].marker.line.width == 2
    assert chart.data[0].marker.colors == (
        "rgba(255, 0, 0, 1.0)",
        "rgba(0, 255, 0, 1.0)",
        "rgba(0, 0, 255, 1.0)",
        "rgba(255, 255, 255, 1.0)",
        "rgba(255, 0, 0, 1.0)",
    )


def test_draw_historic_timeseries():
    df = pd.DataFrame(
        {
            "min": [0.351723, 0.351723, 0.303219, 0.303219, 0.342149, 0.342149],
            "max": [0.667335, 0.667335, 0.708183, 0.708183, 0.727095, 0.727095],
            "mean": [0.472017, 0.472017, 0.543062, 0.543062, 0.555547, 0.555547],
            "NDVI": [0.609656, 0.671868, 0.680008, 0.586662, 0.612170, np.nan],
            "img_date": pd.to_datetime(
                [
                    "2023-11-09",
                    "2023-11-25",
                    "2023-12-11",
                    "2023-12-27",
                    "2024-01-09",
                    "2024-01-25",
                ]
            ),
        }
    )

    chart = draw_historic_timeseries(
        df,
        current_value_column="NDVI",
        current_value_title="NDVI",
        historic_min_column="min",
        historic_max_column="max",
        historic_mean_column="mean",
    )

    assert len(chart.data) == 4
    assert chart.data[0].showlegend is False
    assert chart.data[1].name == "Historic Min-Max"
    assert chart.data[2].name == "Historic Mean"
    assert chart.data[3].name == "NDVI"


@pytest.fixture
def sunburst_df():
    return pd.DataFrame(
        {
            "cls": ["Illegal", "Illegal", "Illegal", "Natural", "Natural"],
            "cause": ["Snare", "Snare", "Gun", "Disease", None],
            "n": [1, 2, 3, 4, 5],
        }
    )


def _slices(fig):
    t = fig.data[0]
    return dict(zip(t.ids, t.values))


def test_sunburst_counts(sunburst_df):
    fig = sunburst_chart(sunburst_df, ring_columns=["cls", "cause"])

    assert _slices(fig) == {"Illegal": 3, "Natural": 2, "Illegal/Snare": 2, "Illegal/Gun": 1, "Natural/Disease": 1}
    t = fig.data[0]
    assert dict(zip(t.ids, t.parents))["Illegal/Gun"] == "Illegal"
    assert dict(zip(t.ids, t.labels))["Illegal/Gun"] == "Gun"
    assert t.branchvalues == "total"


def test_sunburst_value_column(sunburst_df):
    slices = _slices(sunburst_chart(sunburst_df, ring_columns=["cls", "cause"], value_column="n"))

    assert slices["Illegal"] == 6
    assert slices["Natural"] == 9
    assert slices["Natural/Disease"] == 4


def test_sunburst_value_column_nan_counts_as_zero():
    df = pd.DataFrame({"a": ["x", "x"], "b": ["p", "q"], "n": [2, None]})

    assert _slices(sunburst_chart(df, ring_columns=["a", "b"], value_column="n")) == {"x": 2, "x/p": 2, "x/q": 0}


def test_sunburst_missing_ends_path(sunburst_df):
    slices = _slices(sunburst_chart(sunburst_df, ring_columns=["cls", "cause"]))

    assert not [i for i in slices if i.startswith("Natural/") and i != "Natural/Disease"]
    assert slices["Natural"] == 2


def test_sunburst_same_label_two_parents():
    df = pd.DataFrame({"a": ["A", "B"], "b": ["Unknown", "Unknown"]})

    assert {"A/Unknown", "B/Unknown"} <= set(sunburst_chart(df, ring_columns=["a", "b"]).data[0].ids)


def test_sunburst_numeric_ring():
    df = pd.DataFrame({"year": [2023, 2024, 2024]})

    assert _slices(sunburst_chart(df, ring_columns=["year"])) == {"2023": 1, "2024": 2}


def test_sunburst_top_n():
    df = pd.DataFrame({"a": ["x"] * 15, "b": list("vvvvvwwwwyyyzzu")})
    labels = list(sunburst_chart(df, ring_columns=["a", "b"], top_n=2).data[0].labels)

    assert labels.count("Other (3 values)") == 1
    assert {"v", "w"} <= set(labels)
    assert not {"y", "z", "u"} & set(labels)


def test_sunburst_top_n_pinned():
    df = pd.DataFrame({"a": ["x"] * 10, "b": list("vvvwwyz") + ["(blank)"] * 3})
    labels = set(sunburst_chart(df, ring_columns=["a", "b"], top_n=2, pinned_values=["(blank)"]).data[0].labels)

    assert {"v", "w", "(blank)", "Other (2 values)"} <= labels


def test_sunburst_top_n_no_other(sunburst_df):
    labels = sunburst_chart(sunburst_df, ring_columns=["cls", "cause"], top_n=10).data[0].labels

    assert not [x for x in labels if x.startswith("Other")]


def test_sunburst_palette_inherits(sunburst_df):
    t = sunburst_chart(sunburst_df, ring_columns=["cls", "cause"], palette=["#111111", "#222222"]).data[0]
    colors = dict(zip(t.ids, t.marker.colors))

    assert colors["Illegal"] == colors["Illegal/Snare"] == "#111111"
    assert colors["Natural"] == colors["Natural/Disease"] == "#222222"


def test_sunburst_expand_other_keeps_values():
    df = pd.DataFrame({"inc": list("aaaabbcd"), "type": list("ppqrsstu")})
    t = sunburst_chart(df, ring_columns=["inc", "type"], top_n=1, expand_other=True).data[0]
    slices = dict(zip(t.ids, t.values))
    parents = dict(zip(t.ids, t.parents))

    assert slices["a"] == 4 and slices["Other (3 values)"] == 4
    assert slices["Other (3 values)/b"] == 2 and slices["Other (3 values)/c"] == 1
    assert parents["Other (3 values)/b"] == "Other (3 values)"
    assert dict(zip(t.ids, t.labels))["Other (3 values)/b"] == "b"
    # the next ring stays under each real value, lumped within it
    assert slices["Other (3 values)/b/s"] == 2
    assert slices["a/Other (2 values)/q"] == 1


def test_sunburst_expand_other_colours():
    df = pd.DataFrame({"inc": list("aaaabbcd"), "type": list("ppqrsstu")})
    palette = ["#111111", "#222222", "#333333", "#444444"]
    t = sunburst_chart(
        df, ring_columns=["inc", "type"], top_n=1, expand_other=True, palette=palette, other_color="#999999"
    ).data[0]
    colors = dict(zip(t.ids, t.marker.colors))

    assert colors["a"] == colors["a/p"] == "#111111"
    assert colors["Other (3 values)"] == colors["a/Other (2 values)"] == "#999999"
    # values inside Other take the next unused colours, largest first, and their children follow
    assert colors["Other (3 values)/b"] == colors["Other (3 values)/b/s"] == "#222222"
    assert {colors["Other (3 values)/c"], colors["Other (3 values)/d"]} == {"#333333", "#444444"}


def test_sunburst_expand_other_default_colours():
    df = pd.DataFrame({"inc": list("aaabbc")})
    t = sunburst_chart(df, ring_columns=["inc"], top_n=1, expand_other=True).data[0]
    colors = dict(zip(t.ids, t.marker.colors))

    assert len({colors["a"], colors["Other (2 values)/b"], colors["Other (2 values)/c"]}) == 3
    assert "" not in colors.values()


def test_sunburst_expand_other_maxdepth():
    df = pd.DataFrame({"inc": list("aaabbc"), "type": list("pqrstu")})

    assert sunburst_chart(df, ring_columns=["inc", "type"], top_n=1, expand_other=True).data[0].maxdepth == 2
    styled = sunburst_chart(df, ring_columns=["inc"], top_n=1, expand_other=True, style_kwargs={"maxdepth": 3})
    assert styled.data[0].maxdepth == 3


def _ring_df():
    # incidents a, b; event types p, q coloured per type, as apply_color_map gives them
    return pd.DataFrame(
        {
            "inc": list("aaabbc"),
            "type": list("ppqpqq"),
            "color": ["#ff0000", "#ff0000", "#0000ff", "#ff0000"] + ["#0000ff"] * 2,
        }
    )


def test_sunburst_color_ring_colours_outer_ring():
    t = sunburst_chart(
        _ring_df(), ring_columns=["inc", "type"], color_column="color", color_ring=1, palette=["#333333"]
    ).data[0]
    colors = dict(zip(t.ids, t.marker.colors))

    # the type keeps its colour under every incident; incidents take the palette
    assert colors["a/p"] == colors["b/p"] == "#ff0000"
    assert colors["a/q"] == colors["b/q"] == colors["c/q"] == "#0000ff"
    assert colors["a"] == colors["b"] == colors["c"] == "#333333"


def test_sunburst_color_ring_other_stays_grey():
    df = pd.DataFrame({"inc": ["a"] * 6, "type": list("ppqrst"), "color": ["#ff0000"] * 6})
    t = sunburst_chart(
        df, ring_columns=["inc", "type"], color_column="color", color_ring=1, top_n=1, other_color="#999999"
    ).data[0]

    assert dict(zip(t.labels, t.marker.colors))["Other (4 values)"] == "#999999"


def test_sunburst_color_ring_with_expand_other():
    df = pd.DataFrame(
        {
            "inc": list("aaabbc"),
            "type": list("ppqpqq"),
            "color": ["#ff0000"] * 2 + ["#0000ff", "#ff0000", "#0000ff", "#0000ff"],
        }
    )
    t = sunburst_chart(
        df,
        ring_columns=["inc", "type"],
        color_column="color",
        color_ring=1,
        top_n=1,
        expand_other=True,
        palette=["#333333"],
        other_color="#999999",
    ).data[0]
    colors = dict(zip(t.ids, t.marker.colors))

    assert colors["a"] == colors["Other (2 values)/b"] == "#333333"
    assert colors["Other (2 values)"] == "#999999"
    # event types inside the grouped incidents keep their own colours
    assert colors["Other (2 values)/b/p"] == colors["a/p"] == "#ff0000"
    assert colors["Other (2 values)/c/q"] == "#0000ff"


def test_sunburst_expand_other_inner_color_column():
    df = pd.DataFrame({"inc": list("aaabbc"), "color": ["#111111"] * 3 + ["#222222"] * 2 + ["#333333"]})
    t = sunburst_chart(df, ring_columns=["inc"], color_column="color", top_n=1, expand_other=True).data[0]
    colors = dict(zip(t.ids, t.marker.colors))

    # values inside Other keep their own color_column colours
    assert colors["a"] == "#111111"
    assert colors["Other (2 values)/b"] == "#222222" and colors["Other (2 values)/c"] == "#333333"


def test_sunburst_expand_other_missing_ends_path():
    df = pd.DataFrame({"inc": list("aaabbc"), "type": ["p", "p", "q", "r", None, "s"]})
    slices = dict(
        zip(
            *(lambda t: (t.ids, t.values))(
                sunburst_chart(df, ring_columns=["inc", "type"], top_n=1, expand_other=True).data[0]
            )
        )
    )

    # b's record with no type counts for b but adds no outer slice
    assert slices["Other (2 values)/b"] == 2
    assert slices["Other (2 values)/b/r"] == 1
    assert not [i for i in slices if i.startswith("Other (2 values)/b/") and i != "Other (2 values)/b/r"]


def test_sunburst_color_ring_out_of_range():
    with pytest.raises(ValueError):
        sunburst_chart(_ring_df(), ring_columns=["inc", "type"], color_column="color", color_ring=2)


def test_sunburst_expand_other_off_by_default():
    df = pd.DataFrame({"inc": list("aaabbc")})

    assert "Other (2 values)/b" not in sunburst_chart(df, ring_columns=["inc"], top_n=1).data[0].ids


def test_sunburst_other_color():
    df = pd.DataFrame({"a": list("vvwy")})
    t = sunburst_chart(df, ring_columns=["a"], top_n=1, palette=["#111111"], other_color="#999999").data[0]

    assert dict(zip(t.labels, t.marker.colors))["Other (2 values)"] == "#999999"


def test_sunburst_color_column(sunburst_df):
    sunburst_df["color"] = [(255, 0, 0, 255)] * 3 + [(0, 0, 255, 255)] * 2
    t = sunburst_chart(sunburst_df, ring_columns=["cls", "cause"], color_column="color").data[0]
    colors = dict(zip(t.ids, t.marker.colors))

    assert colors["Illegal"] == colors["Illegal/Gun"] == "rgba(255, 0, 0, 1.0)"
    assert colors["Natural/Disease"] == "rgba(0, 0, 255, 1.0)"


def test_sunburst_style_override(sunburst_df):
    t = sunburst_chart(
        sunburst_df, ring_columns=["cls", "cause"], style_kwargs={"textinfo": "label", "maxdepth": 2}
    ).data[0]

    assert t.textinfo == "label"
    assert t.maxdepth == 2


def test_sunburst_empty():
    df = pd.DataFrame({"a": pd.Series([], dtype=object), "b": pd.Series([], dtype=object)})

    assert len(sunburst_chart(df, ring_columns=["a", "b"]).data) == 0


def test_sunburst_all_missing_inner_ring():
    df = pd.DataFrame({"a": [None, None], "b": ["x", "y"]})

    assert len(sunburst_chart(df, ring_columns=["a", "b"]).data) == 0


def test_sunburst_other_children_take_other_color():
    df = pd.DataFrame({"a": list("vvwy"), "b": list("pqrs")})
    t = sunburst_chart(
        df, ring_columns=["a", "b"], top_n=1, palette=["#111111", "#222222"], other_color="#999999"
    ).data[0]

    assert dict(zip(t.ids, t.marker.colors))["Other (2 values)/r"] == "#999999"


def test_sunburst_top_n_duplicate_index():
    df = pd.DataFrame({"a": ["x", "y", "y", "y", "z"], "b": ["p", "q", "r", "r", "s"]}, index=[0, 0, 1, 1, 2])

    assert _slices(sunburst_chart(df, ring_columns=["a", "b"], top_n=1)) == {
        "y": 3,
        "Other (2 values)": 2,
        "y/r": 2,
        "y/q": 1,
        "Other (2 values)/p": 1,
        "Other (2 values)/s": 1,
    }


def test_sunburst_whole_number_floats_label_as_ints():
    df = pd.DataFrame({"year": [2020, 2021, None], "c": [1, None, 2.5]})

    assert set(sunburst_chart(df, ring_columns=["year", "c"]).data[0].ids) == {"2020", "2021", "2020/1"}


def test_sunburst_empty_string_ends_path():
    df = pd.DataFrame({"a": ["", "x"], "b": ["p", ""]})

    assert _slices(sunburst_chart(df, ring_columns=["a", "b"])) == {"x": 1}


def test_sunburst_slash_in_value_keeps_ids_distinct():
    df = pd.DataFrame({"a": ["x/y", "x"], "b": [None, "y"]})
    ids = list(sunburst_chart(df, ring_columns=["a", "b"]).data[0].ids)

    assert len(ids) == len(set(ids)) == 3


def test_sunburst_real_other_value_keeps_its_colour():
    df = pd.DataFrame({"a": ["Other (misc)", "v"]})
    t = sunburst_chart(df, ring_columns=["a"], palette=["#111111", "#222222"]).data[0]

    assert dict(zip(t.labels, t.marker.colors))["Other (misc)"] == "#111111"


def test_sunburst_top_n_keeps_single_leftover():
    df = pd.DataFrame({"a": ["x", "x", "y"]})

    assert set(sunburst_chart(df, ring_columns=["a"], top_n=1).data[0].labels) == {"x", "y"}


def test_sunburst_numeric_pinned_values():
    df = pd.DataFrame({"year": [2020, 2020, 2021, 2022, 2023]})
    labels = set(sunburst_chart(df, ring_columns=["year"], top_n=1, pinned_values=[2023]).data[0].labels)

    assert labels == {"2020", "2023", "Other (2 values)"}
