import json
from typing import Annotated, Any

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
from pydantic import Field, ValidationError
from wt_registry import register

from ecoscope.platform.annotations import AnyDataFrameOrEmpty, AnyGeoDataFrameOrEmpty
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
        Field(description="JSON map of binding name to the table bound to it", exclude=True),
    ],
    binding: Annotated[str, Field(description="The binding's name in the map", exclude=True)],
    slots: Annotated[
        list[dict[str, Any]],
        Field(description="The column slots this widget needs filled", exclude=True),
    ] = [],  # noqa: B006
) -> Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field()]:
    """Read the table bound to this step and name its columns after the widget's slots.

    A workflow names a binding and the column slots it needs. Which table of which data
    set feeds the binding is decided at run time, in the map: per binding name,
    `{"url": the data set's results root, "table_id": the table's id there, "columns":
    {slot: column}}` (`columns` optional: the columns the binding chose), or a bare root
    when the table's id is the binding's name. Each slot is filled from the chosen
    column, else its default, else the only column that fits. Each filled slot's column
    is renamed to the slot's name; a column already called that is kept under a
    suffixed name (`<name>_1`, ...).

    Args:
        data_set_roots: JSON map of binding names to bound tables.
        binding: The binding's name in the map.
        slots: The column slots (`ColumnSlot` fields) the widget needs.

    Returns:
        A GeoDataFrame when the table has a geometry column, otherwise a DataFrame.
    """
    try:
        roots = json.loads(data_set_roots)
    except json.JSONDecodeError:
        roots = None
    if not isinstance(roots, dict):
        raise DataSetSchemaError("ECOSCOPE_WORKFLOWS_DATA_SETS is not a JSON object")

    if binding not in roots:
        raise DataSetSchemaError(f"{binding}: no data set bound; bound: {', '.join(sorted(roots))}")

    bound = roots[binding]
    chosen: Any = {}
    if isinstance(bound, dict):
        root, table_id, chosen = bound.get("url"), bound.get("table_id", binding), bound.get("columns", {})
    else:
        root, table_id = bound, binding
    if (
        not isinstance(root, str)
        or not isinstance(table_id, str)
        or not isinstance(chosen, dict)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in chosen.items())
    ):
        raise DataSetSchemaError(f"{binding}: a binding is a results root or {{url, table_id}}, not {bound!r}")
    manifest = _read_manifest(root, binding)
    if table_id not in manifest.tables:
        raise DataSetSchemaError(
            f"{binding}: no table {table_id!r} in the data set at {root!r}; "
            f"available: {', '.join(sorted(manifest.tables))}"
        )
    entry = manifest.tables[table_id]
    try:
        table = read_table(root, entry.path)
    except DataSetSchemaError as e:
        raise DataSetSchemaError(f"{binding}: {e}") from e
    frame = table_to_frame(table, GENERIC_TABLE_TYPE)

    column_slots = [ColumnSlot.model_validate(s) for s in slots]
    if not column_slots:
        return frame  # type: ignore[return-value]
    builtin = [c.model_copy(deep=True) for c in BUILTIN_COLUMNS.get(entry.table_type, [])]
    columns = entry.columns or describe_frame(frame, builtin)
    resolved, problems = resolve_slots(column_slots, columns, chosen)
    if problems:
        labels = {s.slot: s.label for s in column_slots}
        raise DataSetSchemaError(
            "\n".join(
                f"{binding}: {labels[p.slot]} ({p.code}) in table {table_id} of {manifest.data_set}" for p in problems
            )
        )
    return _rename_to_slots(frame, resolved)  # type: ignore[return-value]
