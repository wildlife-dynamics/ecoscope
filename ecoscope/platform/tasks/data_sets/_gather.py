import json
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from pydantic import BeforeValidator, Field
from typing_extensions import NotRequired, TypedDict
from wt_registry import register
from wt_task.skip import SkippedDependencyFallback, SkipSentinel

from ecoscope.platform.annotations import AnyDataFrameOrEmpty, AnyGeoDataFrameOrEmpty
from ecoscope.platform.column_roles import BUILTIN_COLUMNS, ColumnDescription, describe_frame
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


def _skipped_to_empty(df: Any) -> Any:
    return pd.DataFrame() if isinstance(df, SkipSentinel) else df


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


def _describe(root_path: str, table_id: str, entry: GatherTable) -> list[ColumnDescription]:
    df = entry["frame"]
    declared = _preview_columns(root_path, table_id, len(df.columns) > 0)
    if declared is None:
        declared = [ColumnDescription.model_validate(c) for c in entry.get("columns", [])]
    if not declared:
        declared = [c.model_copy(deep=True) for c in BUILTIN_COLUMNS.get(entry["table_type"], [])]
    if len(df.columns) == 0:
        return declared
    return describe_frame(df, declared)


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
) -> Annotated[DataSetManifest, Field()]:
    """Write each table as a typed Arrow IPC file plus a manifest into the results folder.

    Args:
        data_set: The dataset output key.
        tables: Mapping of table id to `{table_type, frame}`. Two tables may share a
            type; where a data set has one table of a type, name it after the type.
            With `allow_generic: true`, a frame that does not fit its type is written
            as a generic `table` and the manifest says so.
        root_path: The results folder.

    Returns:
        The manifest describing the written tables.
    """
    manifest_path, _ = _get_path(root_path, MANIFEST_FILENAME)
    for table_id, entry in tables.items():
        table_filename(table_id)
        get_table_type(entry["table_type"])

    converted = {}
    written_as = {}
    for table_id, entry in tables.items():
        table_type, df = entry["table_type"], entry["frame"]
        written_as[table_id] = table_type
        if df.empty and len(df.columns) == 0:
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

    entries = {}
    for table_id, table in converted.items():
        _, rows = write_table(table, root_path, table_id)
        table_type = written_as[table_id]
        entries[table_id] = DataSetTable(
            table_type=table_type,
            path=table_filename(table_id),
            rows=rows,
            schema_version=TABLE_TYPES[table_type].schema_version,
            columns=_describe(root_path, table_id, tables[table_id]),
        )

    manifest = DataSetManifest(data_set=data_set, tables=entries)
    if isinstance(manifest_path, Path):
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
    _persist_text(manifest.model_dump_json(), root_path, MANIFEST_FILENAME)
    return manifest
