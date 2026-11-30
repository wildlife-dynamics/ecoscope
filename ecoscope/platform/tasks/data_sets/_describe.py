from typing import Any

import pandas as pd
from wt_registry import register

from ecoscope.io.earthranger_utils import unwrap_legacy_choices
from ecoscope.platform.annotations import AnyDataFrameOrEmpty, AnyGeoDataFrameOrEmpty
from ecoscope.platform.column_roles import ColumnDescription, ColumnOption
from ecoscope.platform.connections import EarthRangerSource, as_backends
from ecoscope.platform.tasks.io._earthranger import _event_type_schema

_CATEGORICAL_KINDS = ("category", "multi_category")


def _field_kind(field: dict) -> str:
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


def _schema_or_empty(client: Any, event_type: str) -> dict:
    try:
        return _event_type_schema(client, event_type) or {}
    except Exception:
        return {}


@register(tags=["io"])
def describe_event_details(
    df: AnyDataFrameOrEmpty,
    client: EarthRangerSource,
    event_types: list[str] = [],  # noqa: B006
) -> list[dict[str, Any]]:
    """Describe one column per event detail field key, from each event type's EarthRanger schema."""
    backends = as_backends(client) if client is not None else None
    present = df["event_type"].dropna().unique().tolist() if "event_type" in df.columns else []
    types = sorted({*present, *event_types})
    taken = {str(c) for c in df.columns if c != "event_details"}
    described: dict[str, ColumnDescription] = {}
    for event_type in types:
        schema = _schema_or_empty(backends, event_type)
        properties = schema.get("properties") or {}
        keys = [k for k in schema.get("ordered_keys") or [] if k in properties]
        keys += [k for k in properties if k not in keys]
        for key in keys:
            field = properties[key] or {}
            kind = _field_kind(field)
            options = _field_options(field)
            current = described.get(key)
            if current is None:
                name = _unique_name(str(field.get("title") or key), taken)
                taken.add(name)
                described[key] = ColumnDescription(
                    name=name,
                    kind=kind,  # type: ignore[arg-type]
                    label=name,
                    key=key,
                    options=options if kind in _CATEGORICAL_KINDS else None,
                    source="earthranger",
                )
                continue
            if current.kind != kind:
                current.kind = "text"
                current.options = None
            elif current.options is not None:
                known = {o.raw for o in current.options}
                current.options += [o for o in options if o.raw not in known]
    return [d.model_dump(exclude_none=True) for d in described.values()]


def _all_convert(series: pd.Series, converted: pd.Series) -> bool:
    return bool((converted.notna() == series.notna()).all())


def _convert(series: pd.Series, kind: str) -> pd.Series:
    if kind == "number":
        converted = pd.to_numeric(series, errors="coerce")
    elif kind == "time":
        converted = pd.to_datetime(series, utc=True, errors="coerce")
    else:
        return series
    return converted if _all_convert(series, converted) else series


def _title(value: Any, titles: dict[str, str]) -> Any:
    return titles.get(value, value) if isinstance(value, str) else value


@register(tags=["io"])
def unpack_event_details(
    df: AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty,
    columns: list[dict[str, Any]],
) -> AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty:
    """Replace `event_details` with one column per described field key."""
    if "event_details" in df.columns:
        rows = [unwrap_legacy_choices(dict(d)) if isinstance(d, dict) else {} for d in df["event_details"]]
    else:
        rows = [{} for _ in range(len(df))]
    descriptions = [ColumnDescription.model_validate(c) for c in columns]
    out_columns: dict[str, pd.Series] = {}
    described_keys = set()
    taken = {str(c) for c in df.columns if c != "event_details"}
    for d in descriptions:
        key = d.key or d.name
        described_keys.add(key)
        series = pd.Series([r.get(key) for r in rows], index=df.index, dtype=object)
        titles = {o.raw: o.value for o in d.options or [] if o.raw is not None}
        if d.kind == "category":
            series = series.map(lambda v: _title(v, titles))
        elif d.kind == "multi_category":
            series = series.map(lambda v: [_title(i, titles) for i in v] if isinstance(v, list) else v)
        else:
            series = _convert(series, d.kind)
        out_columns[d.name] = series
        taken.add(d.name)
    extra_keys = list(dict.fromkeys(k for r in rows for k in r if k not in described_keys))
    for key in extra_keys:
        name = _unique_name(str(key), taken)
        taken.add(name)
        out_columns[name] = pd.Series([r.get(key) for r in rows], index=df.index, dtype=object)
    out = df.drop(columns="event_details", errors="ignore")
    if not out_columns:
        return out
    return pd.concat([out, pd.DataFrame(out_columns, index=df.index)], axis=1)
