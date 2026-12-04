import json
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from pydantic import BeforeValidator, Field, WithJsonSchema
from typing_extensions import NotRequired, TypedDict
from wt_registry import register
from wt_task.skip import SkippedDependencyFallback, SkipSentinel

from ecoscope.platform.annotations import AnyDataFrameOrEmpty, AnyGeoDataFrameOrEmpty
from ecoscope.platform.column_roles import ColumnDescription, builtin_columns, describe_frame
from ecoscope.platform.data_sets import (
    GENERIC_TABLE_TYPE,
    MANIFEST_FILENAME,
    TABLE_TYPES,
    DataSetManifest,
    DataSetSchemaError,
    DataSetTable,
    frame_to_table,
    get_table_type,
    table_filename,
    write_table,
)
from ecoscope.platform.serde import _get_path, _persist_text
from ecoscope.platform.tasks.data_sets._derive import DerivedTables
from ecoscope.platform.tasks.data_sets._steps import _empty_frame


def _skipped_to_empty(df: Any) -> Any:
    return pd.DataFrame() if isinstance(df, SkipSentinel) else df


def _skipped_to_none(value: Any) -> Any:
    return None if isinstance(value, SkipSentinel) else value


class GatherTable(TypedDict):
    """One table of a data set: its registered type and the frame holding its rows."""

    table_type: str
    # A skipped step is written as an empty table. Both spellings: the task framework
    # reads the first, plain validation of the nested value the second.
    frame: Annotated[
        AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty,
        SkippedDependencyFallback(_skipped_to_empty),
        BeforeValidator(_skipped_to_empty),
    ]
    # Write the frame as a generic `table` when it does not fit `table_type`, as after
    # a processing step that aggregates it.
    allow_generic: NotRequired[bool]
    # Descriptions of the columns of a table that has no processing step.
    columns: NotRequired[list[dict[str, Any]]]


def _preview_columns(root_path: str, table_id: str, frame_has_columns: bool) -> list[ColumnDescription] | None:
    try:
        path, _ = _get_path(root_path, f"data_sets/preview/{table_id}.json")
        last = json.loads(path.read_text())["steps"][-1]
        if last.get("error"):
            return None
        columns = [ColumnDescription.model_validate(c) for c in last["columns"]]
    except Exception:
        return None
    return columns if columns or not frame_has_columns else None


def _reconcile(df: pd.DataFrame, declared: list[ColumnDescription], table_type: str) -> list[ColumnDescription]:
    if not declared:
        declared = builtin_columns(table_type)
    if len(df.columns) == 0:
        return declared
    return describe_frame(df, declared)


def _describe(root_path: str, table_id: str, entry: GatherTable) -> list[ColumnDescription]:
    df = entry["frame"]
    declared = _preview_columns(root_path, table_id, len(df.columns) > 0)
    if declared is None:
        declared = [ColumnDescription.model_validate(c) for c in entry.get("columns", [])]
    return _reconcile(df, declared, entry["table_type"])


# Tagged `no-cache`: the task exists for the files it writes into this run's results
# folder. A hit would return the manifest without writing them, and the manifest
# would name tables that are not there.
@register(tags=["no-cache"])
def gather_data_sets(
    data_set: Annotated[
        str,
        Field(description="The dataset output key (outputs/<key>.yaml), e.g. patrols", exclude=True),
    ],
    tables: Annotated[
        dict[str, GatherTable],
        Field(description="Table id to its table type and frame", exclude=True),
    ],
    root_path: Annotated[str, Field(exclude=True)],
    derived: Annotated[
        DerivedTables | None,
        # A skipped derive step is no derived tables. Both spellings, as `GatherTable.frame`.
        SkippedDependencyFallback(_skipped_to_none),
        BeforeValidator(_skipped_to_none),
        WithJsonSchema({"type": "object"}),
        Field(description="Derived tables and table names from `derive_data_set_tables`", exclude=True),
    ] = None,
) -> Annotated[DataSetManifest, Field()]:
    """Write each table as a typed Arrow IPC file plus a manifest into the results folder.

    Args:
        data_set: The dataset output key.
        tables: Mapping of table id to `{table_type, frame}`. Two tables may share a
            type; where a data set has one table of a type, name it after the type.
            With `allow_generic: true`, a frame that does not fit its type is written
            as a generic `table` and the manifest says so.
        root_path: The results folder.
        derived: Output of `derive_data_set_tables`. Each derived table is written as a
            generic `table` with the columns it carries and its name; each built-in
            table takes its name from `derived["names"]`. An id used by both `tables`
            and `derived` is an error.

    Returns:
        The manifest describing the written tables.
    """
    manifest_path, _ = _get_path(root_path, MANIFEST_FILENAME)
    derived_tables = derived["tables"] if derived else {}
    names = derived["names"] if derived else {}
    for table_id in derived_tables:
        table_filename(table_id)
        if table_id in tables:
            raise DataSetSchemaError(f"derived table id {table_id!r} is also a table of the data set")
    for table_id, entry in tables.items():
        table_filename(table_id)
        get_table_type(entry["table_type"])

    converted = {}
    written_as = {}
    for table_id, entry in tables.items():
        table_type = entry["table_type"]
        df: pd.DataFrame = entry["frame"]
        written_as[table_id] = table_type
        if len(df.columns) == 0:
            # A skipped table is written with every column its type declares, as
            # the table its processing steps would start from, so the manifest
            # describes the file and a widget reads an empty table, not a KeyError.
            df = _empty_frame(builtin_columns(table_type))
            if len(df.columns) == 0:
                converted[table_id] = TABLE_TYPES[table_type].schema.empty_table()
                continue
        try:
            converted[table_id] = frame_to_table(df, table_type)
        except DataSetSchemaError as e:
            if not entry.get("allow_generic"):
                raise
            try:
                converted[table_id] = frame_to_table(df, GENERIC_TABLE_TYPE)
            except DataSetSchemaError:
                raise e from None
            written_as[table_id] = GENERIC_TABLE_TYPE

    for table_id, derived_table in derived_tables.items():
        df = derived_table["frame"]
        if df.empty and len(df.columns) == 0:
            converted[table_id] = TABLE_TYPES[GENERIC_TABLE_TYPE].schema.empty_table()
        else:
            try:
                converted[table_id] = frame_to_table(df, GENERIC_TABLE_TYPE)
            except DataSetSchemaError as e:
                raise DataSetSchemaError(f"{derived_table['name'] or table_id}: {e}") from e
        written_as[table_id] = GENERIC_TABLE_TYPE

    entries = {}
    for table_id, table in converted.items():
        _, rows = write_table(table, root_path, table_id)
        table_type = written_as[table_id]
        if table_id in derived_tables:
            derived_table = derived_tables[table_id]
            declared = [ColumnDescription.model_validate(c) for c in derived_table["columns"]]
            columns = _reconcile(derived_table["frame"], declared, table_type)
            name: str | None = derived_table["name"]
        else:
            columns = _describe(root_path, table_id, tables[table_id])
            name = names.get(table_id)
        entries[table_id] = DataSetTable(
            table_type=table_type,
            path=table_filename(table_id),
            rows=rows,
            schema_version=TABLE_TYPES[table_type].schema_version,
            columns=columns,
            name=name,
        )

    manifest = DataSetManifest(data_set=data_set, tables=entries)
    if isinstance(manifest_path, Path):
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
    _persist_text(manifest.model_dump_json(), root_path, MANIFEST_FILENAME)
    return manifest
