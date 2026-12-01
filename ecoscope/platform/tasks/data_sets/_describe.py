import logging
import time
from typing import Annotated, Any, cast

import pandas as pd
from pydantic import Field
from wt_registry import register
from wt_task.skip import SkippedDependencyFallback

from ecoscope.io.earthranger_utils import unwrap_legacy_choices
from ecoscope.platform.annotations import AnyDataFrameOrEmpty, AnyGeoDataFrameOrEmpty
from ecoscope.platform.column_roles import BUILTIN_COLUMNS, ColumnDescription, ColumnOption, Kind, describe_frame
from ecoscope.platform.connections import EarthRangerSource, as_backends
from ecoscope.platform.data_sets import get_table_type
from ecoscope.platform.tasks.data_sets._steps import _skipped_to_empty
from ecoscope.platform.tasks.filter import TimezoneInfo
from ecoscope.platform.tasks.io._earthranger import _event_type_schema
from ecoscope.platform.tasks.io._incidents import _events_by_ids

logger = logging.getLogger(__name__)

_OPTION_KINDS = ("text", "category", "multi_category")


def _field_kind(field: dict) -> Kind:
    field_type = field.get("type")
    if field.get("enumNames"):
        return "category"
    if field_type == "array":
        items = field.get("items")
        return "multi_category" if isinstance(items, dict) and items.get("enumNames") else "other"
    if field_type == "object":
        return "other"
    if field_type in ("number", "integer"):
        return "number"
    if field_type == "string" and field.get("format") in ("date", "date-time"):
        return "time"
    return "text"


def _field_options(field: dict) -> list[ColumnOption]:
    names = field.get("enumNames") or (field.get("items") or {}).get("enumNames") or {}
    return [ColumnOption(value=str(title), raw=str(const)) for const, title in names.items()]


def _unique_name(name: str, taken: set[str]) -> str:
    while name in taken:
        name = f"details_{name}"
    return name


def _column_name(title: str, taken: set[str], used: list[str]) -> str:
    name, n = title, 1
    while name in taken or name in used:
        n += 1
        name = f"{title} ({n})"
    return name


def _schema_or_empty(client: Any, event_type: str) -> dict:
    try:
        return _event_type_schema(client, event_type) or {}
    except Exception:
        return {}


_DETAIL_COLUMNS = ["event_details", "event_category", "reported_by"]


@register(tags=["io"])
def add_details_to_patrol_events(
    df: Annotated[
        AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, SkippedDependencyFallback(_skipped_to_empty), Field(exclude=True)
    ],
    client: EarthRangerSource,
) -> AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty:
    """Copy `event_details`, `event_category` and `reported_by` onto patrol events, fetched by event id."""
    if df.empty or "event_details" in df.columns or "id" not in df.columns:
        return cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, df)
    ids = list(dict.fromkeys(str(i) for i in df["id"].dropna()))
    started = time.monotonic()
    fetched = _events_by_ids(as_backends(client).api, ids)
    logger.info("Fetched %d of %d patrol events by id in %.1fs", len(fetched), len(ids), time.monotonic() - started)
    by_id = fetched.drop_duplicates("id").set_index("id")
    df = df.copy()
    for col in _DETAIL_COLUMNS:
        if col in by_id.columns:
            values = df["id"].map(by_id[col])
            df[col] = values.where(values.notna(), df[col]) if col in df.columns else values
    return cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, df)


@register(tags=["io"])
def describe_event_details(
    df: Annotated[AnyDataFrameOrEmpty, SkippedDependencyFallback(_skipped_to_empty), Field(exclude=True)],
    client: EarthRangerSource,
) -> list[dict[str, Any]]:
    """Describe one column per event detail field title of the event types in `df`, from their EarthRanger schemas."""
    backends = as_backends(client) if client is not None else None
    types = sorted(df["event_type"].dropna().unique().tolist()) if "event_type" in df.columns else []
    taken = {str(c) for c in df.columns if c != "event_details"}
    described: dict[str, ColumnDescription] = {}
    merged: dict[str, list[ColumnOption]] = {}
    keys: dict[str, dict[str, str]] = {}
    for event_type in types:
        schema = _schema_or_empty(backends, event_type)
        properties = schema.get("properties") or {}
        ordered = [k for k in schema.get("ordered_keys") or [] if k in properties]
        ordered += [k for k in properties if k not in ordered]
        used: list[str] = []
        for key in ordered:
            field = properties[key] or {}
            kind = _field_kind(field)
            name = _column_name(str(field.get("title") or key), taken, used)
            used.append(name)
            current = described.get(name)
            if current is None:
                described[name] = ColumnDescription(name=name, kind=kind, label=name, key=key, source="earthranger")
                merged[name] = []
                keys[name] = {}
            elif current.kind != kind:
                current.kind = "text"
            known = {o.value for o in merged[name]}
            merged[name] += [o for o in _field_options(field) if o.value not in known]
            keys[name][event_type] = key
    for name, d in described.items():
        options = sorted(merged[name], key=lambda o: o.value.casefold())
        d.options = options or None if d.kind in _OPTION_KINDS else None
    return [{**d.model_dump(exclude_none=True), "keys": keys[name]} for name, d in described.items()]


def _all_convert(series: pd.Series, converted: pd.Series) -> bool:
    return bool((converted.notna() == series.notna()).all())


def _convert(series: pd.Series, kind: str, timezone: TimezoneInfo | None) -> pd.Series:
    if kind == "number":
        converted = pd.to_numeric(series, errors="coerce")
    elif kind == "time":
        converted = pd.to_datetime(series, utc=True, errors="coerce")
        if timezone is not None:
            converted = converted.dt.tz_convert(timezone.utc_offset)
    else:
        return series
    return converted if _all_convert(series, converted) else series


def _title(value: Any, titles: dict[str, str]) -> Any:
    return titles.get(value, value) if isinstance(value, str) else value


@register()
def unpack_event_details(
    df: Annotated[
        AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, SkippedDependencyFallback(_skipped_to_empty), Field(exclude=True)
    ],
    columns: Annotated[list[dict[str, Any]], Field(exclude=True)],
    timezone: Annotated[TimezoneInfo | None, Field(exclude=True)] = None,
) -> AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty:
    """Replace `event_details` with one column per described field, its dates in `timezone` (UTC when not given)."""
    if len(df.columns) == 0:
        return cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, df)
    if "event_details" in df.columns:
        rows = [unwrap_legacy_choices(dict(d)) if isinstance(d, dict) else {} for d in df["event_details"]]
    else:
        rows = [{} for _ in range(len(df))]
    event_types = df["event_type"] if "event_type" in df.columns else pd.Series(None, index=df.index)
    out_columns: dict[str, pd.Series] = {}
    described_keys: set[str] = set()
    taken = {str(c) for c in df.columns if c != "event_details"}
    for c in columns:
        d = ColumnDescription.model_validate(c)
        key = d.key or d.name
        by_type = c.get("keys")
        described_keys.update(by_type.values() if by_type else [key])
        series = pd.Series(
            [r.get(by_type.get(t) if by_type else key) for r, t in zip(rows, event_types)], index=df.index, dtype=object
        )
        titles = {o.raw: o.value for o in d.options or [] if o.raw is not None}
        if d.kind == "category":
            series = series.map(lambda v: _title(v, titles))
        elif d.kind == "multi_category":
            series = series.map(lambda v: [_title(i, titles) for i in v] if isinstance(v, list) else v)
        else:
            series = _convert(series, d.kind, timezone)
        out_columns[d.name] = series
        taken.add(d.name)
    extra_keys = list(dict.fromkeys(k for r in rows for k in r if k not in described_keys))
    for key in extra_keys:
        name = _unique_name(str(key), taken)
        taken.add(name)
        out_columns[name] = pd.Series([r.get(key) for r in rows], index=df.index, dtype=object)
    out = df.drop(columns="event_details", errors="ignore")
    if not out_columns:
        return cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, out)
    return cast(
        AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty,
        pd.concat([out, pd.DataFrame(out_columns, index=df.index)], axis=1),
    )


def _type_options(api: Any, method: str, raw_column: str, display_column: str) -> list[ColumnOption]:
    try:
        types = getattr(api, method)(include_inactive=True)
        options = [
            ColumnOption(value=str(row[display_column]), raw=str(row[raw_column]))
            for _, row in types.iterrows()
            if pd.notna(row[raw_column]) and pd.notna(row[display_column])
        ]
        unique = {o.raw: o for o in reversed(options)}
        return sorted(unique.values(), key=lambda o: o.value.casefold())
    except Exception:
        return []


@register(tags=["io"])
def get_type_options(client: EarthRangerSource) -> dict[str, list[dict[str, Any]]]:
    """Read the patrol types and event types of EarthRanger as column options."""
    api = as_backends(client).api
    return {
        "patrol_type": [o.model_dump() for o in _type_options(api, "get_patrol_types", "value", "display")],
        "event_type": [o.model_dump() for o in _type_options(api, "get_event_types", "value", "display")],
    }


@register()
def describe_columns(
    df: Annotated[
        AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, SkippedDependencyFallback(_skipped_to_empty), Field(exclude=True)
    ],
    table_type: str,
    declared: Annotated[list[dict[str, Any]], Field(exclude=True)] = [],  # noqa: B006
    type_options: Annotated[dict[str, list[dict[str, Any]]], Field(exclude=True)] = {},  # noqa: B006
) -> list[dict[str, Any]]:
    """Describe every column of `df` from built-in roles, declared descriptions, then inference."""
    get_table_type(table_type)
    by_name = {d.name: d for d in BUILTIN_COLUMNS.get(table_type, [])}
    for role in ("patrol_type", "event_type"):
        builtin = by_name.get(role)
        options = type_options.get(role)
        if builtin is not None and builtin.role == role and options is not None:
            by_name[role] = builtin.model_copy(update={"options": [ColumnOption.model_validate(o) for o in options]})
    for d in declared:
        description = ColumnDescription.model_validate(d)
        by_name[description.name] = description
    return [d.model_dump(exclude_none=True) for d in describe_frame(df, list(by_name.values()))]
