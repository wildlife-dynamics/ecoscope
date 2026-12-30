import json
import logging
import re
import time
from collections import Counter
from typing import Annotated, Any, cast

import pandas as pd
from pydantic import Field
from wt_contracts import CodecRef
from wt_registry import register
from wt_task.skip import SkippedDependencyFallback

from ecoscope.io.earthranger_utils import unwrap_legacy_choices
from ecoscope.platform.annotations import AnyDataFrameOrEmpty, AnyGeoDataFrameOrEmpty
from ecoscope.platform.column_roles import (
    BUILTIN_COLUMNS,
    ColumnDescription,
    ColumnOption,
    Kind,
    describe_frame,
)
from ecoscope.platform.connections import EarthRangerSource, as_backends
from ecoscope.platform.data_sets import get_table_type
from ecoscope.platform.tasks.data_sets._steps import _skipped_to_empty
from ecoscope.platform.tasks.filter import TimezoneInfo
from ecoscope.platform.tasks.io._earthranger import (
    _SHARED_LEG_FORM_PATH,
    _event_type_schema,
    _patrol_form_schema,
    _patrol_type_form_path,
)
from ecoscope.platform.tasks.io._incidents import _events_by_ids

logger = logging.getLogger(__name__)

_OPTION_KINDS = ("text", "category", "multi_category")

# Descriptions follow EarthRanger's event type schemas, so their fields are not fixed,
# but they are plain JSON, which is what lets a run's step cache store them.
_PLAIN_JSON = CodecRef("wt_task.cache:JSON")
ColumnDescriptions = Annotated[list[dict[str, Any]], _PLAIN_JSON]
TypeOptions = Annotated[dict[str, list[dict[str, Any]]], _PLAIN_JSON]
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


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
    if field_type == "boolean":
        return "boolean"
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


_DETAIL_COLUMNS = ["event_details", "event_category", "reported_by", "priority_label"]


def _with_reporter_columns(df: Any) -> Any:
    missing = {c: None for c in ("event_category", "reported_by") if c not in df.columns}
    return df.assign(**missing) if missing and len(df.columns) else df


def _with_warehouse_categories(df: Any, client: EarthRangerSource) -> Any:
    """Warehouse patrol events carry no category; it is their event type's.

    `EventGDF` fills a missing `event_category` with the text "None" when the events are
    unpacked, so a column holding only that or nulls counts as no category.
    """
    if "event_category" in df.columns:
        current = df["event_category"]
        if not (current.isna() | (current == "None")).all():
            return df
    if (warehouse := as_backends(client).warehouse) is None:
        return df
    try:
        types = warehouse.get_event_types().to_pandas()
    except Exception:  # the events are still usable without their categories
        logger.warning("Could not read event types from the warehouse; patrol events have no category.", exc_info=True)
        return df
    categories = dict(zip(types["value"], types["category_value"]))
    return df.assign(event_category=[categories.get(t) for t in df["event_type"]])


@register(tags=["io"])
def add_details_to_patrol_events(
    df: Annotated[
        AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, SkippedDependencyFallback(_skipped_to_empty), Field(exclude=True)
    ],
    client: EarthRangerSource,
) -> AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty:
    """Copy `event_details`, `event_category`, `reported_by` and `priority_label` onto patrol events, fetched by id.

    Patrol events from the EarthRanger API come without their details; this fetches them
    50 ids a request. A frame that already has `event_details` (the warehouse path) is
    not fetched; its `event_category`, if missing or only the "None" that `EventGDF` fills
    in, is read from the event types, or left as it is if they cannot be read. A frame with
    columns always comes back with `event_category` and `reported_by`, null where unknown.
    """
    if not df.empty and {"event_details", "event_type"} <= set(df.columns):
        df = _with_warehouse_categories(df, client)
    if df.empty or "event_details" in df.columns or "id" not in df.columns:
        return cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, _with_reporter_columns(df))
    ids = list(dict.fromkeys(str(i) for i in df["id"].dropna()))
    started = time.monotonic()
    fetched = _events_by_ids(as_backends(client).api, ids, include_notes=False, include_related_events=False)
    logger.info("Fetched %d of %d patrol events by id in %.1fs", len(fetched), len(ids), time.monotonic() - started)
    by_id = fetched.drop_duplicates("id").set_index("id")
    df = df.copy()
    for col in _DETAIL_COLUMNS:
        if col in by_id.columns:
            values = df["id"].map(by_id[col])
            current = df[col] if col in df.columns else [None] * len(df)
            df[col] = [v if notna else c for v, notna, c in zip(values, values.notna(), current)]
    return cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, _with_reporter_columns(df))


@register()
def set_event_display_names(
    df: Annotated[
        AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, SkippedDependencyFallback(_skipped_to_empty), Field(exclude=True)
    ],
    type_options: Annotated[dict[str, list[dict[str, Any]]], Field(exclude=True)],
) -> AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty:
    """Name the event type and category of each event, keeping what was stored in a `__value` column.

    `event_type` and `event_category` take their display names from `type_options` (as `get_type_options`
    gives them); a value with no option keeps the value. `priority` keeps EarthRanger's number, and
    EarthRanger's `priority_label`, where the events carry one, is left as it is.
    """
    # A table with columns but no rows still gains the `__value` columns, so steps that
    # name them run when there are no events.
    if not {"event_type", "event_category"} & set(df.columns):
        return cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, df)
    df = df.copy()
    for column in ("event_type", "event_category"):
        if column in df.columns:
            names = {o["raw"]: o["value"] for o in type_options.get(column, []) if o.get("raw") is not None}
            if f"{column}__value" not in df.columns:
                df[f"{column}__value"] = df[column]
            df[column] = [names.get(v, v) if isinstance(v, str) else v for v in df[f"{column}__value"]]
    return cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, df)


@register(tags=["io"])
def describe_event_details(
    df: Annotated[AnyDataFrameOrEmpty, SkippedDependencyFallback(_skipped_to_empty), Field(exclude=True)],
    client: EarthRangerSource,
) -> ColumnDescriptions:
    """Describe one column per event detail field title of the event types in `df`, from their EarthRanger schemas.

    Fields with the same title across event types share one column; a second field with
    the same title in one type becomes `Title (2)`. Besides its description, each entry
    carries `keys` (event type -> field key) and `titles` (event type -> raw choice ->
    display title), which `unpack_event_details` uses to read and title each row.
    """
    backends = as_backends(client) if client is not None else None
    types = sorted(df["event_type"].dropna().unique().tolist()) if "event_type" in df.columns else []
    taken = {str(c) for c in df.columns if c != "event_details"}
    # {} when the schema cannot be read
    return _describe_forms([(t, _event_type_schema(backends, t)) for t in types], taken)


def _describe_forms(forms: list[tuple[str | None, dict]], taken: set[str]) -> list[dict[str, Any]]:
    """One description per field title of `forms`, each a (type, canonical schema) pair.

    Fields with the same title in different forms share one column. A form with no type
    (one every row answers) leaves `keys` and `titles` empty: its rows are read by the
    description's own `key` and options.
    """
    described: dict[str, ColumnDescription] = {}
    merged: dict[str, list[ColumnOption]] = {}
    keys: dict[str, dict[str, str]] = {}
    titles: dict[str, dict[str, dict[str, str]]] = {}
    for form_type, schema in forms:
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
                titles[name] = {}
            elif current.kind != kind:
                current.kind = "text"
            options = _field_options(field)
            known = {o.value for o in merged[name]}
            merged[name] += [o for o in options if o.value not in known]
            if form_type is not None:
                keys[name][form_type] = key
                if options:
                    titles[name][form_type] = {str(o.raw): o.value for o in options}
    for name, d in described.items():
        options = sorted(merged[name], key=lambda o: o.value.casefold())
        d.options = options or None if d.kind in _OPTION_KINDS else None
    return [
        {**d.model_dump(exclude_none=True), "keys": keys[name], "titles": titles[name]} for name, d in described.items()
    ]


def _all_convert(series: pd.Series, converted: pd.Series) -> bool:
    return bool((converted.notna() == series.notna()).all())


def _convert(series: pd.Series, kind: str, timezone: TimezoneInfo | None) -> pd.Series:
    if kind == "number":
        converted = pd.to_numeric(series, errors="coerce")
    elif kind == "time":
        tz = timezone.utc_offset if timezone is not None else "UTC"
        converted = pd.to_datetime(series, utc=True, errors="coerce", format="ISO8601").dt.tz_convert(tz)
        dates = series.map(lambda v: isinstance(v, str) and _DATE.fullmatch(v) is not None)
        if dates.any():  # a date-only value is that day in `tz`, not converted from UTC
            converted = converted.where(
                ~dates, pd.to_datetime(series[dates], errors="coerce", format="ISO8601").dt.tz_localize(tz)
            )
    elif kind == "boolean":
        # EarthRanger stores JSON booleans; a form may have saved "true"/"false".
        words = {"true": True, "false": False}
        converted = series.map(
            lambda v: v if isinstance(v, bool) else words.get(v.lower()) if isinstance(v, str) else None
        )
    else:
        return series
    return converted if _all_convert(series, converted) else series


def _title(value: Any, titles: dict[str, str]) -> Any:
    return titles.get(value, value) if isinstance(value, str) else value


def _key_for(key: str, by_type: dict[str, str], event_type: str | None) -> str | None:
    return by_type.get(event_type) if by_type and event_type is not None else key


@register()
def unpack_event_details(
    df: Annotated[
        AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, SkippedDependencyFallback(_skipped_to_empty), Field(exclude=True)
    ],
    columns: Annotated[list[dict[str, Any]], Field(exclude=True)],
    timezone: Annotated[TimezoneInfo | None, Field(exclude=True)] = None,
) -> AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty:
    """Replace `event_details` with one column per described field, its dates in `timezone` (UTC when not given).

    Detail keys that no description claims become columns of their own, named after the
    key (made unique against existing columns); `updates` is dropped.
    """
    if len(df.columns) == 0:
        return cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, df)
    if "event_details" in df.columns:
        rows = [unwrap_legacy_choices(dict(d)) if isinstance(d, dict) else {} for d in df["event_details"]]
    else:
        rows = [{} for _ in range(len(df))]
    types = [t if isinstance(t, str) else None for t in df.get("event_type", pd.Series(None, index=df.index))]
    taken = {str(c) for c in df.columns if c != "event_details"}
    out_columns = _detail_columns(rows, types, columns, timezone, taken, df.index)
    return _with_detail_columns(df.drop(columns="event_details", errors="ignore"), out_columns)


def _detail_columns(
    rows: list[dict],
    types: list[str | None],
    columns: list[dict[str, Any]],
    timezone: TimezoneInfo | None,
    taken: set[str],
    index: pd.Index,
) -> dict[str, pd.Series]:
    """One series per description in `columns`, then one per key of `rows` that none claims.

    `taken` gains every name given out.
    """
    specs = [(ColumnDescription.model_validate(c), c.get("keys") or {}, c.get("titles") or {}) for c in columns]
    claimed = {t: {_key_for(d.key or d.name, by_type, t) for d, by_type, _ in specs} for t in set(types)}
    out_columns: dict[str, pd.Series] = {}
    for d, by_type, by_title in specs:
        shared = {o.raw: o.value for o in d.options or [] if o.raw is not None}
        values = []
        for r, t in zip(rows, types):
            v = r.get(_key_for(d.key or d.name, by_type, t))
            titles = by_title.get(t, shared) if t is not None else shared
            if d.kind == "category":
                v = _title(v, titles)
            elif d.kind == "multi_category" and isinstance(v, list):
                v = [_title(i, titles) for i in v]
            values.append(v)
        series = pd.Series(values, index=index, dtype=object)
        if d.kind not in ("category", "multi_category"):
            series = _convert(series, d.kind, timezone)
        out_columns[d.name] = series
        taken.add(d.name)
    extra_keys = dict.fromkeys(k for r, t in zip(rows, types) for k in r if k not in claimed[t] and k != "updates")
    for key in extra_keys:
        name = _unique_name(str(key), taken)
        taken.add(name)
        out_columns[name] = pd.Series(
            [None if key in claimed[t] else r.get(key) for r, t in zip(rows, types)], index=index, dtype=object
        )
    return out_columns


def _with_detail_columns(out: Any, out_columns: dict[str, pd.Series]) -> Any:
    if not out_columns:
        return cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, out)
    return cast(
        AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty,
        pd.concat([out, pd.DataFrame(out_columns, index=out.index)], axis=1),
    )


# The shared leg form's answers first: a patrol type field with one of its titles is the `(2)`.
_PATROL_DETAILS = ("patrol_segment_details", "patrol_type_details")


def _patrol_type_values(df: Any) -> list[str | None]:
    """Each row's patrol type as EarthRanger stores it, which `add_patrol_type_display_names` keeps in `__value`."""
    column = "patrol_type__value" if "patrol_type__value" in df.columns else "patrol_type"
    if column not in df.columns:
        return [None] * len(df)
    return [t if isinstance(t, str) and t else None for t in df[column]]


@register(tags=["io"])
def describe_patrol_details(
    df: Annotated[AnyDataFrameOrEmpty, SkippedDependencyFallback(_skipped_to_empty), Field(exclude=True)],
    client: EarthRangerSource,
) -> ColumnDescriptions:
    """Describe one column per patrol detail field title of the legs or tracks in `df`, from EarthRanger's patrol forms.

    A leg answers two forms: the site's shared leg form, in `patrol_segment_details`, and
    its patrol type's form, in `patrol_type_details`. Fields with the same title across
    patrol types share one column; a patrol type field titled as a shared leg field, or a
    second field with the same title in one form, becomes `Title (2)`. Besides its
    description, each entry carries `column` (the details column it reads), `keys` (patrol
    type -> field key) and `titles` (patrol type -> raw choice -> display title), which
    `unpack_patrol_details` uses to read and title each row.

    A frame with neither details column (patrol forms not enabled on the site) has no
    descriptions, and a form that cannot be read describes nothing.
    """
    present = [c for c in _PATROL_DETAILS if c in df.columns]
    if not present:
        return []
    backends = as_backends(client)
    choices: dict[str, dict] = {}
    taken = {str(c) for c in df.columns if c not in _PATROL_DETAILS}
    described: list[dict[str, Any]] = []
    for column in present:
        if column == "patrol_segment_details":
            forms: list[tuple[str | None, dict]] = [
                (None, _patrol_form_schema(backends, _SHARED_LEG_FORM_PATH, choices))
            ]
        else:
            types = sorted({t for t in _patrol_type_values(df) if t is not None})
            forms = [(t, _patrol_form_schema(backends, _patrol_type_form_path(t), choices)) for t in types]
        entries = _describe_forms(forms, taken)
        taken |= {e["name"] for e in entries}
        described += [{**e, "column": column} for e in entries]
    return described


def _details_dicts(values: Any) -> list[dict]:
    """Each value as a dict: patrol details are JSON strings from EarthRanger's API and the warehouse alike."""
    parsed: dict[str, dict] = {}

    def as_dict(value: Any) -> dict:
        if isinstance(value, dict):
            return unwrap_legacy_choices(dict(value))
        if not isinstance(value, str):
            return {}
        if value not in parsed:
            try:
                loaded = json.loads(value)
            except ValueError:
                loaded = None
            parsed[value] = unwrap_legacy_choices(loaded) if isinstance(loaded, dict) else {}
        return parsed[value]

    return [as_dict(v) for v in values]


@register()
def unpack_patrol_details(
    df: Annotated[
        AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, SkippedDependencyFallback(_skipped_to_empty), Field(exclude=True)
    ],
    columns: Annotated[list[dict[str, Any]], Field(exclude=True)],
    timezone: Annotated[TimezoneInfo | None, Field(exclude=True)] = None,
) -> AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty:
    """Replace `patrol_segment_details` and `patrol_type_details` with one column per described field.

    `columns` is what `describe_patrol_details` gave for this frame; dates are in `timezone`
    (UTC when not given). Detail keys that no description claims become columns of their
    own, named after the key (made unique against existing columns); `updates` is dropped.
    A frame with neither details column is returned as it is.
    """
    if not set(_PATROL_DETAILS) & set(df.columns):
        return cast(AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, df)
    taken = {str(c) for c in df.columns if c not in _PATROL_DETAILS}
    out_columns: dict[str, pd.Series] = {}
    for column in _PATROL_DETAILS:
        described = [c for c in columns if c.get("column") == column]
        rows = _details_dicts(df[column]) if column in df.columns else [{} for _ in range(len(df))]
        types: list[str | None] = _patrol_type_values(df) if column == "patrol_type_details" else [None] * len(df)
        out_columns.update(_detail_columns(rows, types, described, timezone, taken, df.index))
    return _with_detail_columns(df.drop(columns=list(_PATROL_DETAILS), errors="ignore"), out_columns)


def _sorted_unique(options: list[ColumnOption]) -> list[ColumnOption]:
    """One option per raw value (the first given wins), sorted by display value."""
    unique = {o.raw: o for o in reversed(options)}
    return sorted(unique.values(), key=lambda o: o.value.casefold())


def _event_categories(api: Any) -> list[dict[str, Any]]:
    try:
        return list(api.get_event_categories(include_inactive=True))
    except Exception:
        return []


def _append_categories(categories_read: list[dict[str, Any]], types: pd.DataFrame, options: list[ColumnOption]) -> None:
    """Append " (<category>)" to display names shared by several types, as `append_category_names="duplicates"`."""
    clashing = {value for value, n in Counter(o.value for o in options).items() if n > 1}
    if not clashing:
        return
    try:
        displays = {c["value"]: c["display"] for c in categories_read}
        categories = {
            str(value): displays.get(c["value"] if isinstance(c, dict) else c)
            for value, c in zip(types["value"], types["category"])
        }
    except Exception:
        return
    for o in options:
        if o.value in clashing and categories.get(str(o.raw)):
            o.value = f"{o.value} ({categories[str(o.raw)]})"


def _category_options(categories: list[dict[str, Any]]) -> list[ColumnOption]:
    try:
        return _sorted_unique(
            [
                ColumnOption(value=str(c["display"]), raw=str(c["value"]))
                for c in categories
                if c.get("value") is not None and c.get("display") is not None
            ]
        )
    except Exception:
        return []


def _type_options(
    api: Any, method: str, raw_column: str, display_column: str, categories: list[dict[str, Any]] | None = None
) -> list[ColumnOption]:
    """The types `method` lists as options; with `categories`, clashing display names get their category."""
    try:
        types = getattr(api, method)(include_inactive=True)
        options = [
            ColumnOption(value=str(row[display_column]), raw=str(row[raw_column]))
            for _, row in types.iterrows()
            if pd.notna(row[raw_column]) and pd.notna(row[display_column])
        ]
        unique = list({o.raw: o for o in reversed(options)}.values())
        if categories is not None:
            _append_categories(categories, types, unique)
        return sorted(unique, key=lambda o: o.value.casefold())
    except Exception:
        return []


@register(tags=["io"])
def get_type_options(client: EarthRangerSource) -> TypeOptions:
    """Read the patrol types, event types and event categories of EarthRanger as column options."""
    api = as_backends(client).api
    categories = _event_categories(api)
    return {
        "patrol_type": [o.model_dump() for o in _type_options(api, "get_patrol_types", "value", "display")],
        "event_type": [o.model_dump() for o in _type_options(api, "get_event_types", "value", "display", categories)],
        "event_category": [o.model_dump() for o in _category_options(categories)],
    }


@register()
def describe_columns(
    df: Annotated[
        AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, SkippedDependencyFallback(_skipped_to_empty), Field(exclude=True)
    ],
    table_type: Annotated[str, Field(description="The table's registered type, e.g. `patrol_events`.")],
    declared: Annotated[list[dict[str, Any]], Field(exclude=True)] = [],  # noqa: B006
    type_options: Annotated[dict[str, list[dict[str, Any]]], Field(exclude=True)] = {},  # noqa: B006
) -> ColumnDescriptions:
    """Describe every column of `df` from built-in roles, declared descriptions, then inference.

    A later source wins for a column it describes: the built-in declarations of
    `table_type` (with `type_options` as the options of `patrol_type`, `event_type` and
    `event_category`), then `declared`. A column none of them describes is inferred.
    """
    get_table_type(table_type)
    by_name = {d.name: d for d in BUILTIN_COLUMNS.get(table_type, [])}
    for name in ("patrol_type", "event_type", "event_category"):
        builtin = by_name.get(name)
        options = type_options.get(name)
        if builtin is not None and options is not None:
            by_name[name] = builtin.model_copy(update={"options": [ColumnOption.model_validate(o) for o in options]})
    for d in declared:
        description = ColumnDescription.model_validate(d)
        by_name[description.name] = description
    return [d.model_dump(exclude_none=True) for d in describe_frame(df, list(by_name.values()))]
