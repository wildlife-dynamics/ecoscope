import json
from typing import Annotated, cast

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
from pydantic import Field, ValidationError
from wt_registry import register

from ecoscope.platform.annotations import AnyDataFrameOrEmpty, AnyGeoDataFrameOrEmpty
from ecoscope.platform.column_roles import BUILTIN_COLUMNS, describe_frame
from ecoscope.platform.column_slots import resolve_slots
from ecoscope.platform.data_sets import (
    GENERIC_TABLE_TYPE,
    MANIFEST_FILENAME,
    DataSetManifest,
    DataSetSchemaError,
    read_table,
    table_to_frame,
    validate_table,
)
from ecoscope.platform.serde import _get_path

from ._sources import (
    BarChartTable,
    CategoryValueTable,
    DataSetTable,
    EventsTable,
    LineChartTable,
    PatrolEventsTable,
    PatrolLegsTable,
    PatrolTracksTable,
    PatrolTrajectoriesTable,
    PieChartTable,
    SpatialFeatureGroupsTable,
    SubjectDayNightTable,
    SubjectNsdTable,
    SubjectRelocationsTable,
    SubjectTrajectoriesTable,
    ValueTable,
    slots_of,
)


def _read_manifest(root: str, table_type: str | None = None) -> DataSetManifest:
    path, _ = _get_path(root, MANIFEST_FILENAME)
    subject = f"{table_type}: " if table_type else ""
    try:
        text = path.read_text()
    except FileNotFoundError as e:
        raise DataSetSchemaError(f"{subject}no data set manifest found at {root!r}") from e
    try:
        return DataSetManifest.model_validate_json(text)
    except ValidationError as e:
        raise DataSetSchemaError(f"{subject}invalid data set manifest at {root!r}: {e}") from e


@register()
def read_data_set_manifest(
    data_set_root: Annotated[str, Field(description="The data set results root", exclude=True)],
) -> Annotated[DataSetManifest, Field()]:
    """Read the manifest of a data set results folder.

    Args:
        data_set_root: The results folder of the data set workflow.

    Returns:
        The manifest describing the data set's tables.
    """
    return _read_manifest(data_set_root)


def _rename_to_slots(df: pd.DataFrame, resolved: dict[str, str]) -> pd.DataFrame:
    renames = {column: slot for slot, column in resolved.items() if column != slot}
    if not renames:
        return df
    taken = {str(c) for c in df.columns if c not in renames} | set(renames.values())
    for column in [c for c in df.columns if c in renames.values() and c not in renames]:
        n = 1
        while f"{column}_{n}" in taken:
            n += 1
        renames[column] = f"{column}_{n}"
        taken.add(renames[column])
    geometry = df.geometry.name if isinstance(df, gpd.GeoDataFrame) else None
    df = df.rename(columns=renames)
    if geometry is not None:
        # A column bound to a slot named like the active geometry becomes the active geometry;
        # otherwise the active geometry follows its own rename.
        took_name = (
            geometry in renames and geometry in df.columns and isinstance(df[geometry].dtype, gpd.array.GeometryDtype)
        )
        df = df.set_geometry(geometry if took_name else renames.get(geometry, geometry))  # type: ignore[operator]
    return df


def _resolve_table(
    data_set_roots: str, source: DataSetTable, name: str
) -> tuple[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, dict[str, str]]:
    """The table `source` names, its columns as they are, and the column bound to each slot of the input."""
    try:
        roots = json.loads(data_set_roots)
    except json.JSONDecodeError:
        roots = None
    if not isinstance(roots, dict) or not all(isinstance(v, str) for v in roots.values()):
        raise DataSetSchemaError("ECOSCOPE_WORKFLOWS_DATA_SETS is not a JSON object of data set id to results root")

    if type(source).OPTIONAL and not source.data_set and not source.table:
        return cast(AnyDataFrameOrEmpty, pd.DataFrame()), {}
    if not source.data_set or not source.table:
        raise DataSetSchemaError(f"{name}: no table chosen")
    if source.data_set not in roots:
        raise DataSetSchemaError(
            f"{name}: no data set {source.data_set!r} in ECOSCOPE_WORKFLOWS_DATA_SETS; "
            f"available: {', '.join(sorted(roots))}"
        )
    root, table_id = roots[source.data_set], source.table
    manifest = _read_manifest(root, name)
    if table_id not in manifest.tables:
        raise DataSetSchemaError(
            f"{name}: no table {table_id!r} in the data set at {root!r}; "
            f"available: {', '.join(sorted(manifest.tables))}"
        )
    entry = manifest.tables[table_id]
    try:
        table = read_table(root, entry.path)
        validate_table(table, entry.table_type, entry.schema_version)
    except DataSetSchemaError as e:
        raise DataSetSchemaError(f"{name}: {e}") from e
    frame = cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, table_to_frame(table, GENERIC_TABLE_TYPE))

    column_slots = slots_of(type(source))
    if not column_slots:
        return frame, {}
    chosen = {slot: column for slot, column in source.model_dump()["columns"].items() if column}
    declared = entry.columns or describe_frame(frame, BUILTIN_COLUMNS.get(entry.table_type, []))
    resolved, problems = resolve_slots(column_slots, declared, chosen)
    if problems:
        labels = {s.slot: s.label for s in column_slots}
        raise DataSetSchemaError(
            "\n".join(
                f"{name}: {labels[p.slot]} ({p.code}) in table {table_id} of {manifest.data_set}" for p in problems
            )
        )
    # Slots are resolved against the manifest; a column it names that the file lacks
    # fails here, not as a KeyError in a later task.
    absent = sorted({column for column in resolved.values() if column not in frame.columns})
    if absent:
        raise DataSetSchemaError(
            f"{name}: table {table_id} of {manifest.data_set} lacks {', '.join(absent)}, which its manifest lists"
        )
    return frame, resolved


def _read_table(
    data_set_roots: str, source: DataSetTable, name: str, only_slots: bool = False
) -> AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty:
    frame, resolved = _resolve_table(data_set_roots, source, name)
    renamed = _rename_to_slots(frame, resolved)
    if only_slots:
        renamed = pd.DataFrame(renamed[list(resolved)])
    return cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, renamed)


DataSetRoots = Annotated[str, Field(description="JSON map of data set id to its results root", exclude=True)]


@register()
def read_data_set_table(
    data_set_roots: DataSetRoots,
    source: Annotated[DataSetTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read a table of a data set, with its columns as they are.

    Which table is read is chosen in the form: `source` is `{"data_set": a data set's
    id, "table": the table's id there}`. Where each data set's results are is decided at
    run time, in the map: per data set id, its results root. Errors name this input
    `table`.

    The other `read_*_table` tasks read a table for an input that needs certain columns.
    Their `source` also has `columns`: per column slot of the input, the column chosen
    for it. A slot is filled from the chosen column, else its default, else the only
    column that fits, and each filled slot's column is renamed to the slot's name; a
    column already called that is kept under a suffixed name (`<name>_1`, ...).

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    return _read_table(data_set_roots, source, "table")


@register()
def read_category_value_table(
    data_set_roots: DataSetRoots,
    source: Annotated[CategoryValueTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read a table with a category column and a value column, its columns named after the input's slots.

    As `read_data_set_table`, with the slots of `CategoryValueTable`. Errors name this input
    `table`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    return _read_table(data_set_roots, source, "table")


# The three chart reads are alike; each exists because its source type gives the output its own form.
@register()
def read_bar_chart_table(
    data_set_roots: DataSetRoots,
    source: Annotated[BarChartTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty, Field()]:
    """Read a table for a bar chart, its bound columns named after the input's slots.

    As `read_data_set_table`, with the slots of `BarChartTable`. Errors name this input
    `table`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A DataFrame of only the columns bound to a slot, named after their slots, in slot
        order. An optional slot left unbound has no column.
    """
    return cast(AnyDataFrameOrEmpty, _read_table(data_set_roots, source, "table", only_slots=True))


@register()
def read_line_chart_table(
    data_set_roots: DataSetRoots,
    source: Annotated[LineChartTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty, Field()]:
    """Read a table for a line chart, its bound columns named after the input's slots.

    As `read_data_set_table`, with the slots of `LineChartTable`. Errors name this input
    `table`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A DataFrame of only the columns bound to a slot, named after their slots, in slot
        order. An optional slot left unbound has no column.
    """
    return cast(AnyDataFrameOrEmpty, _read_table(data_set_roots, source, "table", only_slots=True))


@register()
def read_pie_chart_table(
    data_set_roots: DataSetRoots,
    source: Annotated[PieChartTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty, Field()]:
    """Read a table for a pie chart, its bound columns named after the input's slots.

    As `read_data_set_table`, with the slots of `PieChartTable`. Errors name this input
    `table`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A DataFrame of only the columns bound to a slot, named after their slots, in slot
        order. An optional slot left unbound has no column.
    """
    return cast(AnyDataFrameOrEmpty, _read_table(data_set_roots, source, "table", only_slots=True))


@register()
def read_value_table(
    data_set_roots: DataSetRoots,
    source: Annotated[ValueTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty, Field()]:
    """Read a table for a single value, its bound column named after the input's slot.

    As `read_data_set_table`, with the slot of `ValueTable`. Errors name this input
    `table`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for the slot.

    Returns:
        A DataFrame of only the `value` column or, without a chosen column, of a `row`
        column that numbers the table's rows.
    """
    df = _read_table(data_set_roots, source, "table", only_slots=True)
    if not len(df.columns):
        # A frame without columns counts as empty, and loses its rows in the step cache.
        return cast(AnyDataFrameOrEmpty, pd.DataFrame({"row": range(len(df))}))
    return cast(AnyDataFrameOrEmpty, df)


@register()
def read_patrol_tracks_table(
    data_set_roots: DataSetRoots,
    source: Annotated[PatrolTracksTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read a table of patrol track segments, its columns named after the input's slots.

    As `read_data_set_table`, with the slots of `PatrolTracksTable`. Errors name this input
    `patrol_tracks`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    return _read_table(data_set_roots, source, "patrol_tracks")


@register()
def read_patrol_trajectories_table(
    data_set_roots: DataSetRoots,
    source: Annotated[PatrolTrajectoriesTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read a table of patrol track segments with their trajectory columns, its columns named after the slots.

    As `read_data_set_table`, with the slots of `PatrolTrajectoriesTable`. Errors name this input
    `patrol_tracks`. Use it over `read_patrol_tracks_table` when the frame goes to a task typed
    `TrajectoryGDF`, such as `add_spatial_index`: the extra slots (`groupby_col`, `speed_kmhr`,
    `heading`, `junk_status`) are the columns that schema requires.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    return _read_table(data_set_roots, source, "patrol_tracks")


@register()
def read_subject_relocations_table(
    data_set_roots: DataSetRoots,
    source: Annotated[SubjectRelocationsTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read a table of subject relocations, its columns named after the slots.

    As `read_data_set_table`, with the slots of `SubjectRelocationsTable`. Errors name this input
    `subject_relocations`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    return _read_table(data_set_roots, source, "subject_relocations")


@register()
def read_subject_trajectories_table(
    data_set_roots: DataSetRoots,
    source: Annotated[SubjectTrajectoriesTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read a table of subject trajectory segments, its columns named after the slots.

    As `read_data_set_table`, with the slots of `SubjectTrajectoriesTable`. Errors name this input
    `subject_trajectories`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    return _read_table(data_set_roots, source, "subject_trajectories")


@register()
def read_subject_day_night_table(
    data_set_roots: DataSetRoots,
    source: Annotated[SubjectDayNightTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read a table of subject trajectory segments with their day/night flag, its columns named after the slots.

    As `read_data_set_table`, with the slots of `SubjectDayNightTable`. Errors name this input
    `subject_trajectories`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    return _read_table(data_set_roots, source, "subject_trajectories")


@register()
def read_subject_nsd_table(
    data_set_roots: DataSetRoots,
    source: Annotated[SubjectNsdTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read a table of subject trajectory segments with their net squared displacement, columns named after the slots.

    As `read_data_set_table`, with the slots of `SubjectNsdTable`. Errors name this input
    `subject_trajectories`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    return _read_table(data_set_roots, source, "subject_trajectories")


@register()
def read_events_table(
    data_set_roots: DataSetRoots,
    source: Annotated[EventsTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read a table of events, its columns named after the input's slots.

    As `read_data_set_table`, with the slots of `EventsTable`. A patrol events table fills
    them too, keeping its other columns. Errors name this input `events`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    return _read_table(data_set_roots, source, "events")


@register()
def read_patrol_events_table(
    data_set_roots: DataSetRoots,
    source: Annotated[PatrolEventsTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read a table of patrol events, its columns named after the input's slots.

    As `read_data_set_table`, with the slots of `PatrolEventsTable`. Errors name this input
    `patrol_events`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    return _read_table(data_set_roots, source, "patrol_events")


@register()
def read_patrol_legs_table(
    data_set_roots: DataSetRoots,
    source: Annotated[PatrolLegsTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read a table of patrol legs, its columns named after the input's slots.

    As `read_data_set_table`, with the slots of `PatrolLegsTable`. Errors name this input
    `patrol_legs`.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    return _read_table(data_set_roots, source, "patrol_legs")


@register()
def read_spatial_feature_groups_table(
    data_set_roots: DataSetRoots,
    source: Annotated[SpatialFeatureGroupsTable, Field(title="")],
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read a table of spatial feature groups, its columns named after the input's slots.

    As `read_data_set_table`, with the slots of `SpatialFeatureGroupsTable`. Errors name this input
    `spatial_feature_groups`.

    The input is optional: with no data set and no table chosen, the read gives a table
    with no rows and no columns.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        source: The data set and table to read, and the column chosen for each slot.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    return _read_table(data_set_roots, source, "spatial_feature_groups")
