import re
from typing import Any, Literal

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
from pydantic import BaseModel

Kind = Literal["category", "multi_category", "boolean", "text", "number", "time", "geometry", "id", "other"]
Role = Literal[
    "event_id",
    "event_type",
    "patrol_id",
    "patrol_type",
    "subject_id",
    "subject_subtype",
    "subject_name",
    "nsd",
    "is_night",
    "distance",
    "duration",
    "time_bucket",
]
Unit = Literal["m", "km", "s", "d"]
Source = Literal["earthranger", "builtin", "step", "inferred"]
GeometryType = Literal["point", "line", "polygon"]

_GEOMETRY_TYPES: dict[str, GeometryType] = {
    "Point": "point",
    "MultiPoint": "point",
    "LineString": "line",
    "MultiLineString": "line",
    "Polygon": "polygon",
    "MultiPolygon": "polygon",
}

_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


class ColumnOption(BaseModel):
    value: str
    raw: str | None = None
    declared: bool = True


class ColumnDescription(BaseModel):
    name: str
    kind: Kind
    role: Role | None = None
    label: str
    key: str | None = None
    options: list[ColumnOption] | None = None
    geometry_type: GeometryType | None = None
    unit: Unit | None = None
    source: Source


def default_label(name: str) -> str:
    spaced = name.replace("_", " ")
    return spaced[:1].upper() + spaced[1:]


def _is_geometry(series: pd.Series) -> bool:
    return isinstance(series.dtype, gpd.array.GeometryDtype)


def _is_time(series: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(series)


def _is_boolean(series: pd.Series) -> bool:
    """A bool column, or an object column holding only booleans and nulls."""
    if pd.api.types.is_bool_dtype(series):
        return True
    if series.dtype != object:
        return False
    values = series.dropna()
    return bool(len(values)) and all(isinstance(v, (bool, np.bool_)) for v in values)


def infer_column(name: str, series: pd.Series) -> ColumnDescription:
    kind: Kind = "text"
    geometry_type: GeometryType | None = None
    options: list[ColumnOption] | None = None
    if _is_geometry(series):
        kind = "geometry"
        # A column that mixes points, lines and polygons has no one type, so no slot asking for one takes it.
        found = {_GEOMETRY_TYPES.get(t) for t in gpd.GeoSeries(series.dropna()).geom_type.unique()}
        if len(found) == 1:
            geometry_type = found.pop()
    elif _is_time(series):
        kind = "time"
    elif _is_boolean(series):
        kind = "boolean"
    elif pd.api.types.is_numeric_dtype(series):
        kind = "number"
    elif pd.api.types.is_timedelta64_dtype(series):
        kind = "other"
    elif series.dtype == object:
        values = series.dropna()
        if len(values) and isinstance(values.iloc[0], (list, dict)):
            kind = "other"
        elif pd.api.types.infer_dtype(values) == "string":
            kind = "id" if all(_UUID.fullmatch(v) for v in values.unique()) else "text"
        elif len(values):
            kind = "other"  # mixed values, such as numbers and text
    return ColumnDescription(
        name=name,
        kind=kind,
        label=default_label(name),
        options=options,
        geometry_type=geometry_type,
        source="inferred",
    )


def _agrees(declared: ColumnDescription, series: pd.Series) -> bool:
    if declared.kind == "number":
        return pd.api.types.is_numeric_dtype(series)
    if declared.kind == "time":
        return _is_time(series)
    if declared.kind == "geometry":
        return _is_geometry(series)
    if declared.kind == "boolean":
        return _is_boolean(series)
    return True


def option_text(value: Any) -> str:
    """A cell value as option text: booleans as `true`/`false`, whole numbers without a
    decimal point (100.0 as `100`, as `map_values` keys them), anything else as `str()`."""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value)).lower()
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value.item() if isinstance(value, np.generic) else value)


def describe_frame(df: pd.DataFrame, declared: list[ColumnDescription]) -> list[ColumnDescription]:
    by_name = {d.name: d for d in declared}
    out = []
    for name in df.columns:
        series = df[name]
        decl = by_name.get(str(name))
        if decl is None:
            out.append(infer_column(str(name), series))
            continue
        if series.notna().any() and not _agrees(decl, series):
            inferred = infer_column(str(name), series)
            out.append(inferred.model_copy(update={"label": decl.label, "key": decl.key}))
            continue
        decl = decl.model_copy(deep=True)
        if decl.kind == "category":
            options = decl.options or []
            known = {o.value for o in options}
            distinct: Any
            try:
                distinct = series.dropna().unique()
            except TypeError:
                distinct = []
            found = []
            for v in distinct:
                if isinstance(v, (list, dict)):
                    break
                text = option_text(v)
                if text not in known:
                    known.add(text)
                    found.append(text)
            options += [ColumnOption(value=text, declared=False) for text in sorted(found, key=str.casefold)]
            decl.options = options
        out.append(decl)
    return out


def _builtin(
    name: str,
    kind: Kind,
    role: Role | None = None,
    unit: Unit | None = None,
    geometry_type: GeometryType | None = None,
    options: list[ColumnOption] | None = None,
    label: str | None = None,
) -> ColumnDescription:
    return ColumnDescription(
        name=name,
        kind=kind,
        role=role,
        label=label or default_label(name),
        options=options,
        geometry_type=geometry_type,
        unit=unit,
        source="builtin",
    )


_PATROL_ID = _builtin("patrol_id", "id", "patrol_id")
_PATROL_IDENTITY = [
    _builtin("patrol_serial_number", "id"),
    _builtin("patrol_type", "category", "patrol_type"),
    _builtin("patrol_type__value", "category", label="Patrol Type ID"),
    _builtin("patrol_segment_id", "id"),
    _builtin("patrol_subject", "category"),
    _builtin("patrol_subject_id", "id", "subject_id", label="Patrol Subject ID"),
]
_SEGMENT_TIMES = [_builtin("segment_start", "time"), _builtin("segment_end", "time")]
_TRUE_FALSE = [ColumnOption(value="true"), ColumnOption(value="false")]
_SUBJECT_IDENTITY = [
    _builtin("groupby_col", "id", "subject_id", label="Subject ID"),
    _builtin("subject_name", "category", "subject_name"),
    _builtin("subject_subtype", "category", "subject_subtype"),
    _builtin("subject_sex", "category"),
    _builtin("is_night", "category", "is_night", options=_TRUE_FALSE),
    _builtin("junk_status", "category", options=_TRUE_FALSE),
]
_EVENT_COLUMNS = [
    _builtin("id", "id", "event_id"),
    _builtin("serial_number", "id"),
    _builtin("event_type", "category", "event_type"),
    _builtin("event_type__value", "category", label="Event Type ID"),
    _builtin("event_category", "category"),
    _builtin("event_category__value", "category", label="Event Category ID"),
    _builtin("priority", "category"),
    _builtin("priority_label", "category", label="Priority label"),
    _builtin("state", "category"),
    _builtin("time", "time", label="Event time"),
    _builtin("created_at", "time", label="Created at"),
    _builtin("updated_at", "time", label="Updated at"),
    _builtin("geometry", "geometry", geometry_type="point"),
]

BUILTIN_COLUMNS: dict[str, list[ColumnDescription]] = {
    "table": [],
    "patrol_tracks": [
        _PATROL_ID,
        *_PATROL_IDENTITY,
        *_SEGMENT_TIMES,
        _builtin("patrol_status", "category"),
        _builtin("subject_id", "id"),
        _builtin("geometry", "geometry", geometry_type="line"),
        _builtin("dist_meters", "number", "distance", "m"),
        _builtin("timespan_seconds", "number", "duration", "s"),
        _builtin("speed_kmhr", "number"),
        _builtin("heading", "number"),
        _builtin("junk_status", "boolean"),
        _builtin("groupby_col", "id"),
    ],
    "subject_relocations": [
        *_SUBJECT_IDENTITY,
        _builtin("fixtime", "time", label="Fix time"),
        _builtin("geometry", "geometry", geometry_type="point"),
    ],
    "subject_trajectories": [
        *_SUBJECT_IDENTITY,
        *_SEGMENT_TIMES,
        _builtin("dist_meters", "number", "distance", "m"),
        _builtin("timespan_seconds", "number", "duration", "s"),
        _builtin("speed_kmhr", "number"),
        _builtin("heading", "number"),
        _builtin("nsd", "number", "nsd", label="NSD"),
        _builtin("geometry", "geometry", geometry_type="line"),
    ],
    "patrol_events": [_PATROL_ID, *_PATROL_IDENTITY, *_EVENT_COLUMNS],
    "events": _EVENT_COLUMNS,
    "patrol_legs": [
        _PATROL_ID,
        *_PATROL_IDENTITY,
        *_SEGMENT_TIMES,
        _builtin("leg_active_seconds", "number", "duration", "s"),
        _builtin("patrol_elapsed_seconds", "number", "duration", "s"),
        _builtin("leg_member_days", "number", "duration", "d"),
    ],
    "spatial_feature_groups": [
        _builtin("pk", "id"),
        _builtin("name", "text"),
        _builtin("short_name", "text"),
        _builtin("feature_type", "category"),
        _builtin("metadata", "other"),
        _builtin("geometry", "geometry", geometry_type="polygon"),
    ],
}


def builtin_columns(table_type: str | None) -> list[ColumnDescription]:
    """Copies of the built-in column declarations of `table_type`, safe to change."""
    return [c.model_copy(deep=True) for c in BUILTIN_COLUMNS.get(table_type or "", [])]
