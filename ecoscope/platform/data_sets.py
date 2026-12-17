import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import geoarrow.pyarrow as ga  # type: ignore[import-untyped]
import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
from pydantic import BaseModel, SerializerFunctionWrapHandler, field_serializer, model_serializer, model_validator

from ecoscope.platform.annotations import CacheableModel
from ecoscope.platform.codecs import (
    TREE_COLUMNS_KEY,
    UnencodableValue,
    decode_cell,
    encode_data_set_cell,
    object_series,
    tree_columns,
)
from ecoscope.platform.column_roles import ColumnDescription
from ecoscope.platform.serde import _get_path, _persist_bytes

MANIFEST_FILENAME = "data_sets/manifest.json"


_TABLE_ID = re.compile(r"[a-z0-9][a-z0-9_]*")


def download_stem(table_id: str) -> str:
    """Where a data set keeps the files of a table meant for a person to download, without the extension."""
    return f"data_sets/downloads/{table_id}"


def table_filename(table_id: str) -> str:
    """Where a data set keeps the table with this id; the id is the file's stem."""
    if not _TABLE_ID.fullmatch(table_id):
        raise DataSetSchemaError(f"table id {table_id!r} must be lowercase letters, digits and underscores")
    return f"data_sets/{table_id}.arrow"


class DataSetSchemaError(ValueError):
    pass


@dataclass(frozen=True)
class TableType:
    name: str
    schema_version: str
    schema: pa.Schema
    spatial: bool


# A key of `TABLE_TYPES`.
TableTypeName = str
# What one table is called inside its data set. Several tables of one data set may
# share a type; their ids tell them apart. Where a data set has one table of a type,
# the id is by convention the type's name.
TableId = str


class DataSetTable(BaseModel):
    table_type: TableTypeName
    path: str
    rows: int
    schema_version: str
    columns: list[ColumnDescription] = []
    name: str | None = None
    # The files written for a person to download, by format; paths relative to the root.
    downloads: dict[str, str] | None = None

    @model_serializer(mode="wrap")
    def _drop_unset(self, handler: SerializerFunctionWrapHandler) -> dict:
        data = handler(self)
        for key in ("name", "downloads"):
            if data.get(key) is None:
                data.pop(key, None)
        return data

    @field_serializer("columns")
    def _drop_unset_fields(self, columns: list[ColumnDescription]) -> list[dict]:
        return [c.model_dump(exclude_none=True) for c in columns]


class DataSetManifest(BaseModel, CacheableModel):
    """What a data set run wrote: one entry per table, keyed by table id.

    Each entry names its table type. The `TableType` itself is not here: its Arrow
    schema lives in `TABLE_TYPES`, the one definition writer and reader both import,
    and `schema_version` says which version of it the file was written with. Types
    are not checked against the registry, so a reader can take its table from a
    manifest that also lists a type it does not know yet.

    A manifest written before tables had ids is keyed by type name and its entries
    carry no `table_type`; such an entry is read as a table whose id is its type.
    """

    data_set: str
    tables: dict[TableId, DataSetTable]

    @model_validator(mode="before")
    @classmethod
    def _type_defaults_to_id(cls, data: object) -> object:
        if isinstance(data, dict) and isinstance(data.get("tables"), dict):
            data = {
                **data,
                "tables": {
                    table_id: {"table_type": table_id, **entry} if isinstance(entry, dict) else entry
                    for table_id, entry in data["tables"].items()
                },
            }
        return data


_STR = pa.string()
_TS = pa.timestamp("ns", tz="UTC")
_F64 = pa.float64()


def _geometry() -> pa.DataType:
    return ga.wkb().with_crs("EPSG:4326")


def _table_type(name: str, fields: list[tuple[str, pa.DataType]], spatial: bool) -> TableType:
    return TableType(name=name, schema_version="1", schema=pa.schema(fields), spatial=spatial)


_EVENT_FIELDS: list[tuple[str, pa.DataType]] = [
    ("event_type", _STR),
    ("time", _TS),
    ("geometry", _geometry()),
]

# The type of a table with no registered schema, such as one a data set's processing
# steps aggregated. Any frame can be written as one, and a reader asking for one is
# given a table of any type.
GENERIC_TABLE_TYPE = "table"

TABLE_TYPES: dict[str, TableType] = {
    t.name: t
    for t in [
        _table_type(GENERIC_TABLE_TYPE, [], spatial=False),
        _table_type(
            "patrol_tracks",
            [
                ("groupby_col", _STR),
                ("segment_start", _TS),
                ("segment_end", _TS),
                ("timespan_seconds", _F64),
                ("dist_meters", _F64),
                ("speed_kmhr", _F64),
                ("heading", _F64),
                ("junk_status", pa.bool_()),
                ("geometry", _geometry()),
                ("patrol_id", _STR),
                ("patrol_serial_number", _STR),
                ("patrol_type", _STR),
            ],
            spatial=True,
        ),
        _table_type("patrol_events", [*_EVENT_FIELDS, ("patrol_id", _STR)], spatial=True),
        _table_type(
            "patrol_legs",
            [
                ("patrol_id", _STR),
                ("patrol_serial_number", _STR),
                ("patrol_segment_id", _STR),
                ("patrol_type", _STR),
                ("patrol_subject", _STR),
                ("segment_start", _TS),
                ("segment_end", _TS),
                ("leg_active_seconds", _F64),
                ("leg_member_days", _F64),
                ("patrol_elapsed_seconds", _F64),
            ],
            spatial=False,
        ),
        _table_type(
            "spatial_feature_groups",
            [
                ("pk", _STR),
                ("name", _STR),
                ("short_name", _STR),
                ("feature_type", _STR),
                ("metadata", pa.struct([("id", _STR), ("display_name", _STR)])),
                ("geometry", _geometry()),
            ],
            spatial=True,
        ),
        _table_type("events", _EVENT_FIELDS, spatial=True),
        _table_type(
            "subject_relocations",
            [
                ("groupby_col", _STR),
                ("fixtime", _TS),
                ("subject_subtype", _STR),
                ("geometry", _geometry()),
            ],
            spatial=True,
        ),
        _table_type(
            "subject_trajectories",
            [
                ("groupby_col", _STR),
                ("segment_start", _TS),
                ("segment_end", _TS),
                ("timespan_seconds", _F64),
                ("dist_meters", _F64),
                ("speed_kmhr", _F64),
                ("subject_subtype", _STR),
                ("geometry", _geometry()),
            ],
            spatial=True,
        ),
    ]
}


def _is_compatible(expected: pa.DataType, found: pa.DataType) -> bool:
    if pa.types.is_null(found):
        return True
    if isinstance(expected, pa.ExtensionType):
        return isinstance(found, pa.ExtensionType) and found.extension_name.startswith("geoarrow.")
    if pa.types.is_timestamp(expected):
        return pa.types.is_timestamp(found) and found.tz is not None
    if pa.types.is_string(expected):
        return pa.types.is_string(found) or pa.types.is_large_string(found)
    if pa.types.is_struct(expected):
        return pa.types.is_struct(found) and all(
            found.get_field_index(f.name) >= 0 and _is_compatible(f.type, found.field(f.name).type) for f in expected
        )
    return expected == found


def get_table_type(table_type: str) -> TableType:
    if table_type not in TABLE_TYPES:
        raise DataSetSchemaError(f"unknown table type {table_type!r}; known: {sorted(TABLE_TYPES)}")
    return TABLE_TYPES[table_type]


def validate_table(table: pa.Table, table_type: str, schema_version: str | None = None) -> None:
    registered = get_table_type(table_type)
    if schema_version is not None and schema_version != registered.schema_version:
        raise DataSetSchemaError(
            f"{table_type}: schema_version mismatch, expected {registered.schema_version}, found {schema_version}"
        )

    missing = []
    mistyped = []
    for field in registered.schema:
        idx = table.schema.get_field_index(field.name)
        if idx < 0:
            missing.append(field.name)
        elif not _is_compatible(field.type, table.schema.field(idx).type):
            mistyped.append(f"{field.name} (expected {field.type}, found {table.schema.field(idx).type})")

    if missing or mistyped:
        problems = []
        if missing:
            problems.append(f"missing fields: {', '.join(missing)}")
        if mistyped:
            problems.append(f"mistyped fields: {', '.join(mistyped)}")
        raise DataSetSchemaError(
            f"{table_type} (schema_version {registered.schema_version}) failed validation; " + "; ".join(problems)
        )


def _plain(value: object) -> object:
    """A nested cell with numpy arrays as lists and numpy scalars as Python ones.

    Frames read back from Parquet or Arrow hold arrays where the source held lists
    (GeoJSON coordinates, for one). The step cache refuses them because it must hand
    back the same type; a data set table only has to carry the values.
    """
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_plain(v) for v in value)
    return value


def frame_to_table(df: pd.DataFrame | gpd.GeoDataFrame, table_type: str) -> pa.Table:
    """Convert a frame to the Arrow table of its type, index dropped.

    Columns beyond the registered schema that hold a `list`, `tuple` or `dict`, or
    mix scalar types, are stored as JSON text the way the step cache stores them
    (`codecs.encode_data_set_cell`), and named in the schema metadata so `table_to_frame`
    restores them; a numpy array inside such a cell is stored as a list. Arrow would
    otherwise infer a struct per column, which fails on conflicting value types and
    reads back as something other than what was written.
    """
    registered = get_table_type(table_type)
    trees = [name for name in tree_columns(df) if name not in registered.schema.names]  # type: ignore[arg-type]
    if trees:
        df = df.copy()
        for name in trees:
            try:
                df[name] = [encode_data_set_cell(_plain(v)) for v in df[name]]
            except UnencodableValue as e:
                raise DataSetSchemaError(f"{table_type}: cannot store column {name!r}: {e}") from e
    try:
        if isinstance(df, gpd.GeoDataFrame):
            table = pa.table(df.to_arrow(geometry_encoding="WKB", index=False))
        else:
            table = pa.Table.from_pandas(df, preserve_index=False)
    except pa.ArrowException as e:
        match = re.search(r"Conversion failed for column (\S+)", str(e))
        column = f" column {match.group(1)!r}" if match else ""
        raise DataSetSchemaError(f"{table_type}: cannot convert{column} to Arrow: {e}") from e
    if trees:
        table = table.replace_schema_metadata(
            {**(table.schema.metadata or {}), TREE_COLUMNS_KEY: json.dumps(trees).encode()}
        )
    validate_table(table, table_type)
    return table


def _has_geometry(table: pa.Table) -> bool:
    return any(
        isinstance(field.type, pa.ExtensionType) and field.type.extension_name.startswith("geoarrow.")
        for field in table.schema
    )


def table_to_frame(table: pa.Table, table_type: str) -> pd.DataFrame | gpd.GeoDataFrame:
    """The frame of a table: a GeoDataFrame for a spatial type, otherwise a DataFrame.

    A generic table is spatial when it has a geometry column.
    """
    spatial = _has_geometry(table) if table_type == GENERIC_TABLE_TYPE else TABLE_TYPES[table_type].spatial
    df = gpd.GeoDataFrame.from_arrow(table) if spatial else table.to_pandas()
    if (raw := (table.schema.metadata or {}).get(TREE_COLUMNS_KEY)) is not None:
        for name in json.loads(raw):
            df[name] = object_series([decode_cell(v) for v in df[name]], df.index)
    return df


def write_table(table: pa.Table, root_path: str, table_id: str) -> tuple[str, int]:
    filename = table_filename(table_id)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    write_path, _ = _get_path(root_path, filename)
    if isinstance(write_path, Path):
        write_path.parent.mkdir(parents=True, exist_ok=True)
    read_path = _persist_bytes(sink.getvalue().to_pybytes(), root_path, filename)
    return read_path, table.num_rows


def read_table(root_path: str, path: str) -> pa.Table:
    """Read one table; `path` is its manifest entry's, relative to the root."""
    if PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
        raise DataSetSchemaError(f"table path {path!r} leaves the data set root")
    write_path, _ = _get_path(root_path, path)
    try:
        data = write_path.read_bytes()
    except FileNotFoundError as e:
        raise DataSetSchemaError(f"no table file {path} at {root_path!r}") from e
    return pa.ipc.open_file(pa.BufferReader(data)).read_all()
