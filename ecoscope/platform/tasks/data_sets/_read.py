import json
from typing import Annotated, Any

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from pydantic.json_schema import SkipJsonSchema
from wt_registry import register

from ecoscope.platform.annotations import (
    AnyDataFrameOrEmpty,
    AnyGeoDataFrameOrEmpty,
    CacheableModel,
)
from ecoscope.platform.column_roles import BUILTIN_COLUMNS, describe_frame
from ecoscope.platform.column_slots import ColumnSlot, resolve_slots
from ecoscope.platform.data_sets import (
    GENERIC_TABLE_TYPE,
    MANIFEST_FILENAME,
    DataSetManifest,
    DataSetSchemaError,
    read_table,
    table_to_frame,
)
from ecoscope.platform.serde import _get_path

STUDIO_TABLE_KEYWORD = "ecoscope:studio_table"
STUDIO_COLUMNS_KEYWORD = "ecoscope:studio_columns"


class TableRef(BaseModel, CacheableModel):
    data_set: Annotated[str, Field(title="Data Set")]
    table_id: Annotated[str, Field(title="Table")]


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
        df = df.set_geometry(renames.get(geometry, geometry))  # type: ignore[operator]
    return df


@register()
def read_data_set_table(
    data_set_roots: Annotated[
        str,
        Field(description="JSON map of data set id to its results root", exclude=True),
    ],
    binding: Annotated[str, Field(description="The input's name, for error messages", exclude=True)],
    slots: Annotated[
        list[dict[str, Any]],
        Field(description="The column slots this widget needs filled", exclude=True),
    ] = [],  # noqa: B006
    table: Annotated[
        TableRef | SkipJsonSchema[None],
        Field(
            title="Table",
            description="The table this input reads.",
            json_schema_extra={STUDIO_TABLE_KEYWORD: True},
        ),
    ] = None,
    columns: Annotated[
        dict[str, str],
        Field(
            title="Columns",
            description="The column chosen for a slot, by slot name.",
            json_schema_extra={STUDIO_COLUMNS_KEYWORD: True},
        ),
    ] = {},  # noqa: B006
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read the table chosen for this step and name its columns after the widget's slots.

    A workflow names an input and the column slots it needs. Which table feeds it is
    chosen in the form: `table` is `{"data_set": a data set's id, "table_id": the
    table's id there}`, and `columns` is `{slot: column}` for the slots whose column was
    chosen. Where each data set's results are is decided at run time, in the map: per
    data set id, its results root. Each slot is filled from the chosen column, else its
    default, else the only column that fits. Each filled slot's column is renamed to the
    slot's name; a column already called that is kept under a suffixed name
    (`<name>_1`, ...).

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        binding: The input's name, used in error messages.
        slots: The column slots (`ColumnSlot` fields) the widget needs.
        table: The data set and table to read.
        columns: The chosen column of each slot, by slot name.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    try:
        roots = json.loads(data_set_roots)
    except json.JSONDecodeError:
        roots = None
    if not isinstance(roots, dict) or not all(isinstance(v, str) for v in roots.values()):
        raise DataSetSchemaError("ECOSCOPE_WORKFLOWS_DATA_SETS is not a JSON object of data set id to results root")

    if table is None:
        raise DataSetSchemaError(f"{binding}: no table chosen")
    if table.data_set not in roots:
        raise DataSetSchemaError(f"{binding}: no data set {table.data_set!r} bound; bound: {', '.join(sorted(roots))}")
    root, table_id = roots[table.data_set], table.table_id
    manifest = _read_manifest(root, binding)
    if table_id not in manifest.tables:
        raise DataSetSchemaError(
            f"{binding}: no table {table_id!r} in the data set at {root!r}; "
            f"available: {', '.join(sorted(manifest.tables))}"
        )
    entry = manifest.tables[table_id]
    try:
        arrow_table = read_table(root, entry.path)
    except DataSetSchemaError as e:
        raise DataSetSchemaError(f"{binding}: {e}") from e
    frame = table_to_frame(arrow_table, GENERIC_TABLE_TYPE)

    column_slots = [ColumnSlot.model_validate(s) for s in slots]
    if not column_slots:
        return frame  # type: ignore[return-value]
    builtin = [c.model_copy(deep=True) for c in BUILTIN_COLUMNS.get(entry.table_type, [])]
    resolved, problems = resolve_slots(column_slots, entry.columns or describe_frame(frame, builtin), columns)
    if problems:
        labels = {s.slot: s.label for s in column_slots}
        raise DataSetSchemaError(
            "\n".join(
                f"{binding}: {labels[p.slot]} ({p.code}) in table {table_id} of {manifest.data_set}" for p in problems
            )
        )
    return _rename_to_slots(frame, resolved)  # type: ignore[return-value]
