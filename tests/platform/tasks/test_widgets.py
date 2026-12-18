import re
from pathlib import Path

import pytest
from pydantic import TypeAdapter
from wt_task.skip import SKIP_SENTINEL

from ecoscope.platform.tasks.results import (
    create_files_single_view,
    create_map_v2_widget_single_view,
    create_map_widget_single_view,
    create_plot_v2_widget_single_view,
    create_plot_widget_single_view,
    create_single_value_widget_single_view,
    create_table_v2_widget_single_view,
    create_table_widget_single_view,
    create_text_widget_single_view,
    merge_file_views,
    merge_widget_views,
)
from ecoscope.platform.tasks.results._ecoplot import PlotlyJsonSpec
from ecoscope.platform.tasks.results._pydeck import DeckJsonSpec
from ecoscope.platform.tasks.results._table import TableConfig
from ecoscope.platform.tasks.results._widget_tasks import (
    GroupedWidget,
    WidgetSingleView,
    _fallback_to_empty_list,
)
from ecoscope.platform.tasks.results._widget_types import (
    FilesListSingleView,
    GroupedFiles,
    TableV2WidgetData,
    WidgetData,
)
from ecoscope.platform.tasks.transformation._unit import Quantity, Unit


def test_create_map_widget_single_view():
    title = "A Great Map"
    view = (("month", "=", "january"), ("year", "=", "2022"))
    data = "/path/to/precomputed/jan/2022/map.html"

    widget = create_map_widget_single_view(title, data, view)
    assert widget == WidgetSingleView(
        widget_type="map",
        title=title,
        data=data,
        view=view,
        is_filtered=True,
    )


def test_create_plot_widget_single_view():
    title = "A Great Plot"
    view = (("month", "=", "january"), ("year", "=", "2022"))
    data = "/path/to/precomputed/jan/2022/plot.html"

    widget = create_plot_widget_single_view(title, data, view)
    assert widget == WidgetSingleView(
        widget_type="graph",
        title=title,
        data=data,
        view=view,
        is_filtered=True,
    )


def test_create_text_widget_single_view():
    title = "A Great Text"
    view = (("month", "=", "january"), ("year", "=", "2022"))
    data = "This is some text."

    widget = create_text_widget_single_view(title, data, view)
    assert widget == WidgetSingleView(
        widget_type="text",
        title=title,
        data=data,
        view=view,
        is_filtered=True,
    )


def test_create_single_value_widget_single_view():
    title = "A Great Value"
    view = (("month", "=", "january"), ("year", "=", "2022"))
    data = Quantity(value=123.45)

    widget = create_single_value_widget_single_view(title, data, view)
    assert widget == WidgetSingleView(
        widget_type="stat",
        title=title,
        data="123.5",
        view=view,
        is_filtered=True,
    )


def test_create_single_value_widget_single_view_float():
    title = "A Great Value"
    view = (("month", "=", "january"), ("year", "=", "2022"))
    data = 123.45

    widget = create_single_value_widget_single_view(title, data, view)
    assert widget == WidgetSingleView(
        widget_type="stat",
        title=title,
        data="123.5",
        view=view,
        is_filtered=True,
    )


def test_create_single_value_widget_single_view_int():
    title = "A Great Value"
    view = (("month", "=", "january"), ("year", "=", "2022"))
    data = 123

    widget = create_single_value_widget_single_view(title, data, view)
    assert widget == WidgetSingleView(
        widget_type="stat",
        title=title,
        data="123",
        view=view,
        is_filtered=True,
    )


def test_create_single_value_widget_single_view_unit():
    title = "A Great Value"
    view = (("month", "=", "january"), ("year", "=", "2022"))
    data = Quantity(value=123.45, unit=Unit.HOUR)

    widget = create_single_value_widget_single_view(title, data, view)
    assert widget == WidgetSingleView(
        widget_type="stat",
        title=title,
        data="123.5 h",
        view=view,
        is_filtered=True,
    )


def test_create_single_value_widget_single_view_decimal_places():
    title = "A Great Value"
    view = (("month", "=", "january"), ("year", "=", "2022"))
    data = Quantity(value=123.45, unit=Unit.HOUR)

    widget = create_single_value_widget_single_view(title, data, view, decimal_places=3)
    assert widget == WidgetSingleView(
        widget_type="stat",
        title=title,
        data="123.450 h",
        view=view,
        is_filtered=True,
    )


def test_create_single_value_widget_single_view_takes_the_values_own_unit_text_and_decimals():
    data = Quantity(value=12, unit="animals", decimal_places=0)

    widget = create_single_value_widget_single_view("A Great Value", data)
    assert widget.data == "12 animals"


def test_create_table_widget_single_view():
    title = "A Great Table"
    view = (("month", "=", "january"), ("year", "=", "2022"))
    data = "/path/to/precomputed/jan/2022/table.html"

    widget = create_table_widget_single_view(title, data, view)
    assert widget == WidgetSingleView(
        widget_type="table",
        title=title,
        data=data,
        view=view,
        is_filtered=True,
    )


def test_create_map_v2_widget_single_view():
    title = "A Great V2 Map"
    view = (("month", "=", "january"), ("year", "=", "2022"))
    data = DeckJsonSpec(
        layers=[],
        initialViewState={"longitude": 0, "latitude": 0, "zoom": 1},
        views={"@@type": "MapView"},
    )

    widget = create_map_v2_widget_single_view(title, data, view)
    assert widget == WidgetSingleView(
        widget_type="map_v2",
        title=title,
        data=data,
        view=view,
        is_filtered=True,
    )


def test_grouped_widget_merge():
    widget1 = GroupedWidget(
        widget_type="map",
        title="A Great Map",
        views={
            ("month", "=", "january"): "/path/to/precomputed/jan/map.html",
            ("month", "=", "february"): "/path/to/precomputed/feb/map.html",
        },
        is_filtered=True,
    )
    widget2 = GroupedWidget(
        widget_type="map",
        title="A Great Map",
        views={
            ("month", "=", "march"): "/path/to/precomputed/mar/map.html",
            ("month", "=", "april"): "/path/to/precomputed/apr/map.html",
        },
        is_filtered=True,
    )
    widget1 |= widget2
    assert widget1 == GroupedWidget(
        widget_type="map",
        title="A Great Map",
        views={
            ("month", "=", "january"): "/path/to/precomputed/jan/map.html",
            ("month", "=", "february"): "/path/to/precomputed/feb/map.html",
            ("month", "=", "march"): "/path/to/precomputed/mar/map.html",
            ("month", "=", "april"): "/path/to/precomputed/apr/map.html",
        },
        is_filtered=True,
    )


def test_grouped_widget_incompatible_merge_raises():
    widget1 = GroupedWidget(
        widget_type="map",
        title="A Great Map",
        views={
            ("month", "=", "january"): "/path/to/precomputed/jan/map.html",
            ("month", "=", "february"): "/path/to/precomputed/feb/map.html",
        },
        is_filtered=True,
    )
    widget2 = GroupedWidget(
        widget_type="map",
        title="A Better Map",
        views={
            ("month", "=", "march"): "/path/to/precomputed/mar/map.html",
            ("month", "=", "april"): "/path/to/precomputed/apr/map.html",
        },
        is_filtered=True,
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Cannot merge GroupedWidgets with different merge keys: ('map', 'A Great Map') != ('map', 'A Better Map')"
        ),
    ):
        widget1 |= widget2


def test_single_view_widget_to_grouped_widget():
    widget = WidgetSingleView(
        widget_type="map",
        title="A Great Map",
        view=("month", "=", "january"),
        data="/path/to/precomputed/jan/map.html",
        is_filtered=True,
    )
    grouped = GroupedWidget.from_single_view(widget)
    assert grouped == GroupedWidget(
        widget_type="map",
        title="A Great Map",
        views={
            ("month", "=", "january"): "/path/to/precomputed/jan/map.html",
        },
        is_filtered=True,
    )


def test_merge_grouped_widget_views():
    view1 = WidgetSingleView(
        widget_type="map",
        title="A Great Map",
        view=("month", "=", "january"),
        data="/path/to/precomputed/jan/map.html",
        is_filtered=True,
    )
    view2 = WidgetSingleView(
        widget_type="map",
        title="A Great Map",
        view=("month", "=", "february"),
        data="/path/to/precomputed/feb/map.html",
        is_filtered=True,
    )
    merged = merge_widget_views([view1, view2])
    assert merged == [
        GroupedWidget(
            widget_type="map",
            title="A Great Map",
            views={
                ("month", "=", "january"): "/path/to/precomputed/jan/map.html",
                ("month", "=", "february"): "/path/to/precomputed/feb/map.html",
            },
            is_filtered=True,
        ),
    ]


def test_merge_grouped_widget_views_multiple_widgets():
    widget1_view1 = WidgetSingleView(
        widget_type="map",
        title="A Great Map",
        view=("month", "=", "january"),
        data="/path/to/precomputed/jan/map.html",
        is_filtered=True,
    )
    widget1_view2 = WidgetSingleView(
        widget_type="map",
        title="A Great Map",
        view=("month", "=", "february"),
        data="/path/to/precomputed/feb/map.html",
        is_filtered=True,
    )
    widget2_view1 = WidgetSingleView(
        widget_type="graph",
        title="Super Cool Plot",
        view=("month", "=", "january"),
        data="/path/to/precomputed/jan/plot.html",
        is_filtered=True,
    )
    widget2_view2 = WidgetSingleView(
        widget_type="graph",
        title="Super Cool Plot",
        view=("month", "=", "february"),
        data="/path/to/precomputed/feb/plot.html",
        is_filtered=True,
    )
    merged = merge_widget_views(
        [
            widget1_view1,
            widget1_view2,
            widget2_view1,
            widget2_view2,
        ],
    )
    assert merged == [
        GroupedWidget(
            widget_type="map",
            title="A Great Map",
            views={
                ("month", "=", "january"): "/path/to/precomputed/jan/map.html",
                ("month", "=", "february"): "/path/to/precomputed/feb/map.html",
            },
            is_filtered=True,
        ),
        GroupedWidget(
            widget_type="graph",
            title="Super Cool Plot",
            views={
                ("month", "=", "january"): "/path/to/precomputed/jan/plot.html",
                ("month", "=", "february"): "/path/to/precomputed/feb/plot.html",
            },
            is_filtered=True,
        ),
    ]


def test_grouped_widget_get_view():
    grouped = GroupedWidget(
        widget_type="map",
        title="A Great Map",
        views={
            ("month", "=", "january"): "/path/to/precomputed/jan/map.html",
            ("month", "=", "february"): "/path/to/precomputed/feb/map.html",
        },
        is_filtered=True,
    )
    view = grouped.get_view(("month", "=", "january"))
    assert view == WidgetSingleView(
        widget_type="map",
        title="A Great Map",
        view=("month", "=", "january"),
        data="/path/to/precomputed/jan/map.html",
        is_filtered=True,
    )


def test_grouped_widget_get_view_none():
    none_view = GroupedWidget(
        widget_type="map",
        title="A map with only one view and no groupers",
        views={
            None: "/path/to/precomputed/single/map.html",
        },
        is_filtered=False,
    )
    view = none_view.get_view(None)
    assert view == WidgetSingleView(
        widget_type="map",
        title="A map with only one view and no groupers",
        view=None,
        data="/path/to/precomputed/single/map.html",
        is_filtered=False,
    )


def test_merge_grouped_widget_views_multiple_widgets_with_none_views():
    widget1_view1 = WidgetSingleView(
        widget_type="map",
        title="A Great Map",
        view=("month", "=", "january"),
        data="/path/to/precomputed/jan/map.html",
        is_filtered=True,
    )
    widget1_view2 = WidgetSingleView(
        widget_type="map",
        title="A Great Map",
        view=("month", "=", "february"),
        data="/path/to/precomputed/feb/map.html",
        is_filtered=True,
    )
    widget2_only_view = WidgetSingleView(
        widget_type="map",
        title="A map with only one view and no groupers",
        view=None,
        data="/path/to/precomputed/single/map.html",
        is_filtered=False,
    )
    widget3_only_view = WidgetSingleView(
        widget_type="graph",
        title="A plot with only one view and no groupers",
        view=None,
        data="/path/to/precomputed/single/plot.html",
        is_filtered=False,
    )
    merged = merge_widget_views(
        [
            widget1_view1,
            widget1_view2,
            widget2_only_view,
            widget3_only_view,
        ],
    )
    assert merged == [
        GroupedWidget(
            widget_type="map",
            title="A Great Map",
            views={
                ("month", "=", "january"): "/path/to/precomputed/jan/map.html",
                ("month", "=", "february"): "/path/to/precomputed/feb/map.html",
            },
            is_filtered=True,
        ),
        GroupedWidget(
            widget_type="map",
            title="A map with only one view and no groupers",
            views={
                None: "/path/to/precomputed/single/map.html",
            },
            is_filtered=False,
        ),
        GroupedWidget(
            widget_type="graph",
            title="A plot with only one view and no groupers",
            views={
                None: "/path/to/precomputed/single/plot.html",
            },
            is_filtered=False,
        ),
    ]


def test_create_files_single_view():
    view = (("month", "=", "january"), ("year", "=", "2022"))
    files = [Path("/path/to/jan/2022/a.parquet"), Path("/path/to/jan/2022/b.parquet")]

    single_view = create_files_single_view(files, view)
    assert single_view == FilesListSingleView(files=files, view=view)


def test_create_files_single_view_single_path():
    # a single Path is normalized to a one-element list
    view = (("month", "=", "january"),)
    single_view = create_files_single_view(Path("/path/to/a.parquet"), view)
    assert single_view == FilesListSingleView(files=[Path("/path/to/a.parquet")], view=view)


def test_create_files_single_view_no_view():
    files = [Path("/path/to/a.parquet")]

    single_view = create_files_single_view(files)
    assert single_view == FilesListSingleView(files=files, view=None)


def test_fallback_to_empty_list():
    # a skipped upstream dependency falls back to an empty list
    assert _fallback_to_empty_list(SKIP_SENTINEL) == []
    # a real list passes through unchanged
    files = [Path("/path/to/a.parquet")]
    assert _fallback_to_empty_list(files) is files


def test_merge_file_views_distinct_keys():
    jan = (("month", "=", "january"),)
    feb = (("month", "=", "february"),)

    merged = merge_file_views(
        [
            FilesListSingleView(files=[Path("/jan.parquet")], view=jan),
            FilesListSingleView(files=[Path("/feb.parquet")], view=feb),
        ]
    )
    assert merged == GroupedFiles(
        views={
            jan: [Path("/jan.parquet")],
            feb: [Path("/feb.parquet")],
        }
    )


def test_merge_file_views_duplicate_keys_concatenate():
    jan = (("month", "=", "january"),)

    merged = merge_file_views(
        [
            FilesListSingleView(files=[Path("/jan_a.parquet")], view=jan),
            FilesListSingleView(files=[Path("/jan_b.parquet")], view=jan),
        ]
    )
    assert merged == GroupedFiles(views={jan: [Path("/jan_a.parquet"), Path("/jan_b.parquet")]})


def test_grouped_files_from_single_view():
    jan = (("month", "=", "january"),)
    single_view = FilesListSingleView(files=[Path("/jan.parquet")], view=jan)
    assert GroupedFiles.from_single_view(single_view) == GroupedFiles(views={jan: [Path("/jan.parquet")]})


def test_grouped_files_get_view():
    jan = (("month", "=", "january"),)
    feb = (("month", "=", "february"),)
    grouped = GroupedFiles(views={jan: [Path("/jan.parquet")]})
    assert grouped.get_view(jan) == [Path("/jan.parquet")]
    # a missing view returns an empty list rather than raising
    assert grouped.get_view(feb) == []


def test_grouped_files_ior_concatenates():
    jan = (("month", "=", "january"),)
    feb = (("month", "=", "february"),)
    grouped = GroupedFiles(views={jan: [Path("/jan_a.parquet")]})
    grouped |= GroupedFiles(views={jan: [Path("/jan_b.parquet")], feb: [Path("/feb.parquet")]})
    assert grouped == GroupedFiles(
        views={
            jan: [Path("/jan_a.parquet"), Path("/jan_b.parquet")],
            feb: [Path("/feb.parquet")],
        }
    )


def test_create_plot_v2_widget_single_view():
    data = PlotlyJsonSpec(data=[{"type": "bar"}], layout={}, config={"displaylogo": False})
    view = (("month", "=", "january"),)

    widget = create_plot_v2_widget_single_view("Plot", data, view)
    assert widget == WidgetSingleView(widget_type="graph_v2", title="Plot", data=data, view=view, is_filtered=True)


def test_create_plot_v2_widget_single_view_null_data():
    widget = create_plot_v2_widget_single_view("Plot", None)
    assert widget.widget_type == "graph_v2"
    assert widget.data is None


def test_create_table_v2_widget_single_view():
    config = TableConfig(enable_download=True, hide_header=True)

    widget = create_table_v2_widget_single_view("T", "gs://bucket/run/abc123.parquet", config)
    assert widget.widget_type == "table_v2"
    assert widget.is_filtered is False
    assert widget.data.model_dump() == {
        "url": "gs://bucket/run/abc123.parquet",
        "enable_sorting": True,
        "enable_filtering": False,
        "enable_download": True,
        "hide_header": True,
    }


def test_create_table_v2_widget_single_view_defaults():
    widget = create_table_v2_widget_single_view("T", "/tmp/out/abc.parquet")
    assert widget.data == TableV2WidgetData(url="/tmp/out/abc.parquet", **TableConfig().model_dump())


def test_create_table_v2_widget_single_view_null_data():
    widget = create_table_v2_widget_single_view("T", None, TableConfig(enable_download=True))
    assert widget.widget_type == "table_v2"
    assert widget.data is None


@pytest.mark.parametrize("path", ["/tmp/out/abc.csv", "gs://b/abc.json", "/tmp/out/abc"])
def test_create_table_v2_widget_rejects_non_parquet(path):
    with pytest.raises(ValueError, match="parquet"):
        create_table_v2_widget_single_view("T", path)


def test_table_v2_widget_data_defaults_match_table_config():
    assert TableV2WidgetData(url="x").model_dump(exclude={"url"}) == TableConfig().model_dump()


def test_widget_data_union_disambiguates_v2_payloads():
    adapter = TypeAdapter(WidgetData)
    assert isinstance(adapter.validate_python({"data": [], "layout": {}}), PlotlyJsonSpec)
    assert isinstance(adapter.validate_python({"url": "a.parquet"}), TableV2WidgetData)
    assert isinstance(adapter.validate_python({"layers": [], "initialViewState": {}, "views": {}}), DeckJsonSpec)


def test_merge_widget_views_v2():
    plot = PlotlyJsonSpec(data=[{"type": "pie"}], layout={})
    jan, feb = (("month", "=", "january"),), (("month", "=", "february"),)
    merged = merge_widget_views(
        [
            create_plot_v2_widget_single_view("P", plot, jan),
            create_plot_v2_widget_single_view("P", None, feb),
            create_table_v2_widget_single_view("T", "/r/a.parquet", None, jan),
            create_table_v2_widget_single_view("T", None, None, feb),
        ]
    )

    assert [(g.widget_type, len(g.views)) for g in merged] == [("graph_v2", 2), ("table_v2", 2)]
    assert merged[0].views == {jan: plot, feb: None}
    assert merged[1].views[feb] is None
    assert merged[1].views[jan].url == "/r/a.parquet"
