from pathlib import Path, PurePosixPath
from typing import Annotated, cast
from urllib.parse import urlparse

from pydantic import Field
from pydantic.json_schema import SkipJsonSchema
from wt_registry import register
from wt_task.skip import SkippedDependencyFallback, SkipSentinel

from ecoscope.platform.annotations import AdvancedField
from ecoscope.platform.indexes import CompositeFilter
from ecoscope.platform.tasks.results._table import TableConfig
from ecoscope.platform.tasks.results._widget_types import (
    FilesListSingleView,
    GroupedFiles,
    GroupedWidget,
    GroupedWidgetMergeKey,
    MapWidgetData,
    PlotV2WidgetData,
    PrecomputedHTMLWidgetData,
    TableV2WidgetData,
    TextWidgetData,
    WidgetData,
    WidgetSingleView,
)
from ecoscope.platform.tasks.transformation._unit import Quantity


def _fallback_to_none(obj: WidgetData | SkipSentinel) -> WidgetData | None:
    """Fallback function to convert SkipSentinel to None."""
    return None if isinstance(obj, SkipSentinel) else obj


def _fallback_to_empty_list(obj: Path | list[Path] | list[SkipSentinel] | SkipSentinel) -> Path | list[Path]:
    """Fallback function to convert SkipSentinel to an empty list."""
    if isinstance(obj, SkipSentinel) or (
        isinstance(obj, list) and all([isinstance(item, SkipSentinel) for item in obj])
    ):
        return []
    return cast(Path | list[Path], obj)


@register(
    deprecated=True,
    deprecation_message=(
        "The iframe path for maps is deprecated. Use draw_map(output_type='json') with "
        "create_map_v2_widget_single_view to render maps with the native map widget."
    ),
)
def create_map_widget_single_view(
    title: Annotated[str, Field(description="The title of the widget")],
    data: Annotated[
        PrecomputedHTMLWidgetData,
        Field(description="Path to precomputed HTML"),
        SkippedDependencyFallback(_fallback_to_none),
    ],
    view: Annotated[
        CompositeFilter | None,
        Field(description="If grouped, the view of the widget", exclude=True),
    ] = None,
) -> Annotated[WidgetSingleView, Field(description="The widget")]:
    """Create a map widget with a single view.

    Args:
        title: The title of the widget.
        data: Path to precomputed HTML.
        view: If grouped, the view of the widget.

    Returns:
        The widget.
    """
    return WidgetSingleView(
        widget_type="map",
        title=title,
        view=view,
        data=data,
        is_filtered=(view is not None),
    )


@register()
def create_map_v2_widget_single_view(
    title: Annotated[str, Field(description="The title of the widget")],
    data: Annotated[
        MapWidgetData,
        Field(description="A deck.gl JSON spec as a dict"),
        SkippedDependencyFallback(_fallback_to_none),
    ],
    view: Annotated[
        CompositeFilter | None,
        Field(description="If grouped, the view of the widget", exclude=True),
    ] = None,
) -> Annotated[WidgetSingleView, Field(description="The widget")]:
    """Create a map widget with a single view.

    Args:
        title: The title of the widget.
        data: A deck.gl JSON spec as a dict.
        view: If grouped, the view of the widget.

    Returns:
        The widget.
    """
    return WidgetSingleView(
        widget_type="map_v2",
        title=title,
        view=view,
        data=data,
        is_filtered=(view is not None),
    )


@register()
def create_plot_v2_widget_single_view(
    title: Annotated[str, Field(description="The title of the widget")],
    data: Annotated[
        PlotV2WidgetData,
        Field(description="A Plotly figure JSON spec"),
        SkippedDependencyFallback(_fallback_to_none),
    ],
    view: Annotated[
        CompositeFilter | None,
        Field(description="If grouped, the view of the widget", exclude=True),
    ] = None,
) -> Annotated[WidgetSingleView, Field(description="The widget")]:
    """Create a natively rendered plot widget with a single view.

    Args:
        title: The title of the widget.
        data: A Plotly figure JSON spec.
        view: If grouped, the view of the widget.

    Returns:
        The widget.
    """
    return WidgetSingleView(
        widget_type="graph_v2",
        title=title,
        view=view,
        data=data,
        is_filtered=(view is not None),
    )


@register()
def create_table_v2_widget_single_view(
    title: Annotated[str, Field(description="The title of the widget")],
    data: Annotated[
        str | None,
        Field(
            description=(
                "Path/URL of the persisted parquet table. Persist with `columns` that exclude geometry, "
                "which the native table cannot display."
            )
        ),
        SkippedDependencyFallback(_fallback_to_none),
    ],
    table_config: Annotated[
        TableConfig | SkipJsonSchema[None],
        AdvancedField(default=None, description="Configuration options for the table."),
    ] = None,
    view: Annotated[
        CompositeFilter | None,
        Field(description="If grouped, the view of the widget", exclude=True),
    ] = None,
) -> Annotated[WidgetSingleView, Field(description="The widget")]:
    """Create a natively rendered table widget with a single view.

    Args:
        title: The title of the widget.
        data: Path/URL of the table, as persisted by `persist_df(filetype="parquet")`.
        table_config: Configuration options for the table.
        view: If grouped, the view of the widget.

    Returns:
        The widget.
    """
    # The web loader only decodes parquet; fail here rather than as a blank widget.
    if data is not None and PurePosixPath(urlparse(data).path).suffix != ".parquet":
        raise ValueError(f"table_v2 widget data must be a .parquet file (persist_df filetype='parquet'), got {data!r}")
    return WidgetSingleView(
        widget_type="table_v2",
        title=title,
        view=view,
        data=(None if data is None else TableV2WidgetData(url=data, **(table_config or TableConfig()).model_dump())),
        is_filtered=(view is not None),
    )


@register()
def create_plot_widget_single_view(
    title: Annotated[str, Field(description="The title of the widget")],
    data: Annotated[
        PrecomputedHTMLWidgetData,
        Field(description="Path to precomputed HTML"),
        SkippedDependencyFallback(_fallback_to_none),
    ],
    view: Annotated[
        CompositeFilter | None,
        Field(description="If grouped, the view of the widget", exclude=True),
    ] = None,
) -> Annotated[WidgetSingleView, Field(description="The widget")]:
    """Create a plot widget with a single view.

    Args:
        title: The title of the widget.
        data: Path to precomputed HTML.
        view: If grouped, the view of the widget.

    Returns:
        The widget.
    """
    return WidgetSingleView(
        widget_type="graph",
        title=title,
        view=view,
        data=data,
        is_filtered=(view is not None),
    )


@register()
def create_text_widget_single_view(
    title: Annotated[str, Field(description="The title of the widget")],
    data: Annotated[
        TextWidgetData,
        Field(description="Text to display."),
        SkippedDependencyFallback(_fallback_to_none),
    ],
    view: Annotated[
        CompositeFilter | None,
        Field(description="If grouped, the view of the widget", exclude=True),
    ] = None,
) -> Annotated[WidgetSingleView, Field(description="The widget")]:
    """Create a text widget with a single view.

    Args:
        title: The title of the widget.
        data: Text to display.
        view: If grouped, the view of the widget.

    Returns:
        The widget.
    """
    return WidgetSingleView(
        widget_type="text",
        title=title,
        view=view,
        data=data,
        is_filtered=(view is not None),
    )


@register()
def create_single_value_widget_single_view(
    title: Annotated[str, Field(description="The title of the widget")],
    data: Annotated[
        Quantity | float | int | None,
        Field(description="Value to display."),
        SkippedDependencyFallback(_fallback_to_none),
    ],
    view: Annotated[
        CompositeFilter | None,
        Field(description="If grouped, the view of the widget", exclude=True),
    ] = None,
    decimal_places: Annotated[
        int,
        AdvancedField(default=1, description="The number of decimal places to display."),
    ] = 1,
) -> Annotated[WidgetSingleView, Field(description="The widget")]:
    """Create a single value widget with a single view.

    Args:
        title: The title of the widget.
        data: The value to display.
        view: If grouped, the view of the widget.
        decimal_places: The number of decimal places to display, unless the value sets its own.

    Returns:
        The widget.
    """
    data_str = ""
    if data is not None:
        if isinstance(data, Quantity):
            places = decimal_places if data.decimal_places is None else data.decimal_places
            data_str = f"{data.value:.{places}f} {data.unit or ''}".strip()
        elif isinstance(data, float):
            data_str = f"{data:.{decimal_places}f}"
        else:
            data_str = str(data)

    return WidgetSingleView(
        widget_type="stat",
        title=title,
        view=view,
        data=(data_str if data is not None else None),
        is_filtered=(view is not None),
    )


@register()
def create_table_widget_single_view(
    title: Annotated[str, Field(description="The title of the widget")],
    data: Annotated[
        PrecomputedHTMLWidgetData,
        Field(description="Path to precomputed HTML"),
        SkippedDependencyFallback(_fallback_to_none),
    ],
    view: Annotated[
        CompositeFilter | None,
        Field(description="If grouped, the view of the widget", exclude=True),
    ] = None,
) -> Annotated[WidgetSingleView, Field(description="The widget")]:
    """Create a table widget with a single view.

    Args:
        title: The title of the widget.
        data: Path to precomputed HTML.
        view: If grouped, the view of the widget.

    Returns:
        The widget.
    """
    return WidgetSingleView(
        widget_type="table",
        title=title,
        view=view,
        data=data,
        is_filtered=(view is not None),
    )


@register()
def merge_widget_views(
    widgets: Annotated[
        list[WidgetSingleView],
        Field(description="The widgets to merge", exclude=True),
    ],
) -> Annotated[list[GroupedWidget], Field(description="The merged widgets")]:
    """Merge widgets with the same `title` and `widget_type`.

    Args:
        widgets: The widgets to merge.

    Returns:
        The merged grouped widgets.
    """
    grouped_widgets = [GroupedWidget.from_single_view(w) for w in widgets]
    merged: dict[GroupedWidgetMergeKey, GroupedWidget] = {}
    for gw in grouped_widgets:
        if gw.merge_key not in merged:
            merged[gw.merge_key] = gw
        else:
            merged[gw.merge_key] |= gw
    return list(merged.values())


@register()
def create_files_single_view(
    files: Annotated[
        Path | list[Path],
        Field(description="A file, or list of files, for this view"),
        SkippedDependencyFallback(_fallback_to_empty_list),
    ],
    view: Annotated[
        CompositeFilter | None,
        Field(description="If grouped, the view of the files", exclude=True),
    ] = None,
) -> Annotated[FilesListSingleView, Field(description="The files for a single view")]:
    """Create the files associated with a single view.

    Args:
        files: A single file, or a list of files, for this view.
        view: If grouped, the view of the files.

    Returns:
        The files for a single view.
    """
    return FilesListSingleView(files=[files] if isinstance(files, Path) else files, view=view)


@register()
def merge_file_views(
    files: Annotated[
        list[FilesListSingleView],
        Field(description="The file views to merge", exclude=True),
    ],
) -> Annotated[GroupedFiles, Field(description="The merged grouped files")]:
    """Merge file single-views into a single `GroupedFiles`.

    Files for the same view are concatenated.

    Args:
        files: The file views to merge.

    Returns:
        The merged grouped files.
    """
    merged = GroupedFiles(views={})
    for f in files:
        merged |= GroupedFiles.from_single_view(f)
    return merged
