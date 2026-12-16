import json
import logging
from collections.abc import Sequence
from datetime import datetime, tzinfo

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
import shapely.geometry
import shapely.wkb
from shapely.geometry import shape

from ecoscope.io.utils import clean_time_cols

logger = logging.getLogger(__name__)


def clean_kwargs(addl_kwargs: dict | None = None, **kwargs) -> dict:
    if addl_kwargs is None:
        addl_kwargs = {}

    for k in addl_kwargs.keys():
        print(f"Warning: {k} is a non-standard parameter. Results may be unexpected.")
    return {k: v for k, v in {**addl_kwargs, **kwargs}.items() if v is not None}


def select_active_patrol_type_values(selected: list[str], patrol_types: pd.DataFrame, site: str) -> list[str]:
    """Keep the selected patrol-type values that exist and are active; `[]` is the caller's "all active"."""
    selected = list(dict.fromkeys(selected))
    known: dict = {}
    if "value" in patrol_types.columns:
        # A missing or null is_active (older servers, sparse warehouse rows) counts as active, as it did before.
        active = patrol_types.get("is_active", pd.Series(True, index=patrol_types.index))
        active = active.astype(object).where(active.notna(), True).astype(bool)
        known = dict(zip(patrol_types["value"], active))

    unknown = [v for v in selected if v not in known]
    if unknown:
        raise ValueError(
            f"Patrol type(s) {', '.join(map(repr, unknown))} were not found on {site}. "
            "Re-select patrol types in your workflow."
        )

    kept = [v for v in selected if known[v]]
    dropped = [v for v in selected if not known[v]]
    if not kept:
        # Never fall through as []: that means all active types.
        raise ValueError(
            f"None of the selected patrol types are still active on {site}: {', '.join(map(repr, dropped))}. "
            "Re-select patrol types in your workflow."
        )
    if dropped:
        logger.warning("Skipping inactive patrol type(s) on %s: %s", site, ", ".join(map(repr, dropped)))
    return kept


def normalize_column(df: pd.DataFrame, col: str, sort_columns: bool = False) -> None:
    normalized = pd.json_normalize(df.pop(col).to_list(), sep="__").add_prefix(f"{col}__")

    new_cols = normalized.columns.tolist()
    if sort_columns:
        new_cols = sorted(new_cols)

    for k in new_cols:
        df[k] = normalized[k].values  # type: ignore[call-overload]


def decode_raw_event_details(df: pd.DataFrame, col: str = "event_details") -> None:
    """Decode a warehouse raw-JSON ``event_details`` column into dicts, in place.

    The warehouse serves ``event_details`` as a JSON string, where the ER API serves it
    parsed; every downstream consumer -- notably ``normalize_column``
    (``pd.json_normalize``) and the ``process_events_details`` task, which no-ops on
    anything that is not a ``dict`` -- depends on the parsed form, so decoding here keeps
    both paths' output identical. See ``_decode_event_details`` for per-value handling;
    malformed payloads are counted in a warning. No-ops when the column is absent.
    """
    if col not in df.columns:
        return

    decoded = [_decode_event_details(v) for v in df[col]]
    bad = sum(d is None for d in decoded)
    df[col] = pd.Series([{} if d is None else d for d in decoded], index=df.index, dtype=object)

    if bad:
        logger.warning("Could not decode %s of %s `%s` JSON payloads; used {} instead.", bad, len(df), col)


def _decode_event_details(value) -> dict | None:
    """Parse one warehouse ``event_details`` value; ``None`` means malformed.

    Null-likes and ``""`` become ``{}``, as the ER API serves an event without details.
    """
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or value == "":
        return {}
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError):
        return None
    if not isinstance(decoded, dict):
        return None
    # Substring check skips the unwrap pass for the common payload with no choice dicts.
    if '"value"' in value:
        unwrap_legacy_choices(decoded)
    return decoded


_CHOICE_KEYS = frozenset({"name", "value"})


def is_legacy_choice(value) -> bool:
    """True for a legacy ``{name, value}`` choice dict."""
    return isinstance(value, dict) and "value" in value and value.keys() <= _CHOICE_KEYS


def unwrap_legacy_choices(details: dict) -> dict:
    """Reduce legacy ``{name, value}`` choices to their ``value`` in place, as DAS's v2 read does.

    Like DAS, only top-level fields and the items of top-level lists unwrap; choices inside
    sub-form rows stay dicts. ``is_legacy_choice`` is inlined: this runs per decoded event.
    """
    for k, v in details.items():
        if k == "updates":
            continue
        if type(v) is dict:
            if "value" in v and v.keys() <= _CHOICE_KEYS:
                details[k] = v["value"]
        elif type(v) is list:
            details[k] = [x["value"] if type(x) is dict and "value" in x and x.keys() <= _CHOICE_KEYS else x for x in v]
    return details


def dataframe_to_dict_or_list(events: gpd.GeoDataFrame | pd.DataFrame | dict | list[dict]) -> dict | list[dict]:
    if isinstance(events, gpd.GeoDataFrame):
        events["location"] = pd.DataFrame({"longitude": events.geometry.x, "latitude": events.geometry.y}).to_dict(
            "records"
        )
        del events["geometry"]

    if isinstance(events, pd.DataFrame) or isinstance(events, gpd.GeoDataFrame):
        processed_events = events.to_dict("records")
    else:
        processed_events = events
    return processed_events


def to_gdf(df: pd.DataFrame) -> gpd.GeoDataFrame:
    longitude, latitude = (0, 1) if isinstance(df["location"].iat[0], list) else ("longitude", "latitude")
    return gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["location"].str[longitude], df["location"].str[latitude]),  # type: ignore[index]
        crs=4326,
    )


def format_iso_time(date_string: str) -> str:
    try:
        return pd.to_datetime(date_string).isoformat()
    except ValueError:
        raise ValueError(f"Failed to parse timestamp'{date_string}'")


def to_hex(val: str | None, default: str = "#ff0000") -> str:
    if val and not pd.isnull(val):
        return "#{:02X}{:02X}{:02X}".format(*[int(i) for i in val.split(",")])
    return default


def pack_columns(dataframe: pd.DataFrame, columns: list) -> pd.DataFrame:
    """This method would add all extra columns to single column"""
    metadata_cols = list(set(dataframe.columns).difference(set(columns)))

    # To prevent additional column from being dropped, name the column metadata (rename it back).
    if metadata_cols:
        dataframe["metadata"] = dataframe[metadata_cols].to_dict(orient="records")  # type: ignore[assignment]
        dataframe.drop(metadata_cols, inplace=True, axis=1)
        if "additional" in dataframe.columns:
            result = []
            for _, row in dataframe.iterrows():
                add_dict = row["additional"]
                meta_dict = row["metadata"]
                merged = {**add_dict, **meta_dict}
                result.append(merged)
            dataframe["additional"] = result  # type: ignore[assignment]
        else:
            dataframe.rename(columns={"metadata": "additional"}, inplace=True)
    return dataframe


def geometry_from_event_geojson(
    df: pd.DataFrame,
    geojson_column: str = "geojson",
    force_point_geometry: bool = True,
    drop_null_geometry: bool = True,
) -> gpd.GeoDataFrame:
    if df.empty:
        return gpd.GeoDataFrame()

    def shape_from_geojson(geojson):
        try:
            result = shape(geojson.get("geometry"))
        except Exception:
            return None

        return result.centroid if force_point_geometry else result

    df["geometry"] = df[geojson_column].apply(shape_from_geojson)
    if drop_null_geometry:
        df = df.dropna(subset="geometry").reset_index()

    return df


def drop_untyped_events(events_df: pd.DataFrame) -> pd.DataFrame:
    """Drop events with no event type, logging how many.

    The warehouse leaves event_type null when an event's type didn't resolve at
    ingestion; one such row would otherwise fail event schema validation for the
    whole frame.
    """
    untyped = events_df["event_type"].isna()
    if untyped.any():
        logger.warning("Dropping %d event(s) with no event type", untyped.sum())
        events_df = events_df[~untyped]
    return events_df


def unpack_events_from_patrols_df(
    patrols_df: pd.DataFrame,
    event_type: list[str] | None = None,
    force_point_geometry: bool = True,
    drop_null_geometry: bool = True,
    event_state: Sequence[str] | None = None,
) -> gpd.GeoDataFrame:
    events = []
    for _, row in patrols_df.iterrows():
        for segment in row.get("patrol_segments", []):
            for event in segment.get("events", []):
                # `None` and `[]` both mean "no filter".
                if (event_type is None or event_type == [] or event.get("event_type") in event_type) and (
                    event_state is None or event_state == [] or event.get("state") in event_state
                ):
                    event["patrol_id"] = row.get("id")
                    event["patrol_serial_number"] = row.get("serial_number")
                    event["patrol_segment_id"] = segment.get("id")
                    event["patrol_start_time"] = (segment.get("time_range") or {}).get("start_time")
                    event["patrol_type"] = segment.get("patrol_type")
                    event["patrol_subject"] = (segment.get("leader") or {}).get("name")
                    events.append(event)
    events_df = pd.DataFrame(events)
    if events_df.empty:
        return events_df

    events_df = geometry_from_event_geojson(
        events_df, force_point_geometry=force_point_geometry, drop_null_geometry=drop_null_geometry
    )
    events_df["time"] = events_df["geojson"].apply(
        lambda x: x.get("properties", {}).get("datetime") if isinstance(x, dict) else None
    )
    events_df = drop_untyped_events(events_df.dropna(subset="time")).reset_index()
    events_df = clean_time_cols(events_df)

    return gpd.GeoDataFrame(events_df, geometry="geometry", crs=4326)


_OPTIONAL_LEG_COLUMNS = {
    "team": "patrol_team",
    "members": "patrol_members",
    "assets": "patrol_assets",
    "segment_details": "patrol_segment_details",
    "type_details": "patrol_type_details",
}

LEG_COLUMNS = [
    "patrol_id",
    "patrol_serial_number",
    "patrol_segment_id",
    "patrol_type",
    "patrol_subject",
    "segment_start",
    "segment_end",
    "leg_active_seconds",
    "leg_member_days",
    "patrol_elapsed_seconds",
]


def patrol_segments_from_patrols_df(
    patrols_df: pd.DataFrame,
    since: datetime | None = None,
    until: datetime | None = None,
    open_leg_end: datetime | None = None,
    tz: tzinfo | None = None,
) -> pd.DataFrame:
    """Build a one-row-per-leg frame from the ``patrol_segments`` of ``patrols_df``.

    Pause legs and legs without a start time are skipped. Legs are clipped to
    ``[since, until]``. An open leg (no end time) ends at ``open_leg_end``, falling
    back to ``until``, and is skipped when neither is given. Legs left empty by
    clipping are dropped. ``patrol_elapsed_seconds`` (earliest start to latest end per
    patrol) is set on each patrol's earliest leg only. ``leg_member_days`` counts
    each member once per calendar day in ``tz`` (UTC when not given) per patrol: a
    patrol's distinct (member, day) pairs, split equally over the legs that hold each
    pair, so a patrol split into several legs on one day isn't counted once per leg. It
    is NaN when the leg has no ``members`` key. ``patrol_serial_number``
    is a string, matching the track frame's group key. ``patrol_segment_details`` and
    ``patrol_type_details`` are JSON strings so the frame can be written to parquet.
    An empty result still carries the base leg columns (``LEG_COLUMNS``).
    """
    since_ts = pd.Timestamp(since).tz_convert("UTC") if since is not None else None
    until_ts = pd.Timestamp(until).tz_convert("UTC") if until is not None else None
    open_end_ts = pd.Timestamp(open_leg_end).tz_convert("UTC") if open_leg_end is not None else until_ts

    rows = []
    for _, row in patrols_df.iterrows():
        for segment in row.get("patrol_segments", []):
            if segment.get("is_pause"):
                continue
            time_range = segment.get("time_range") or {}
            start_raw = time_range.get("start_time")
            if not start_raw:
                continue
            start = pd.to_datetime(start_raw, utc=True)
            end_raw = time_range.get("end_time")
            end = pd.to_datetime(end_raw, utc=True) if end_raw else open_end_ts
            if end is None:
                continue
            if since_ts is not None:
                start = max(start, since_ts)
            if until_ts is not None:
                end = min(end, until_ts)
            if end <= start:
                continue

            if "members" in segment:
                day_start, day_end = (start, end) if tz is None else (start.tz_convert(tz), end.tz_convert(tz))
                days = pd.date_range(day_start.normalize(), (day_end - pd.Timedelta(1, unit="ns")).normalize())
                member_day_pairs = {(_member_key(m), d.date()) for m in segment["members"] or [] for d in days}
            else:
                member_day_pairs = None

            serial_number = row.get("serial_number")
            leg = {
                "patrol_id": row.get("id"),
                "patrol_serial_number": str(serial_number) if serial_number is not None else None,
                "patrol_segment_id": segment.get("id"),
                "patrol_type": segment.get("patrol_type"),
                "patrol_subject": (segment.get("leader") or {}).get("name"),
                "segment_start": start,
                "segment_end": end,
                "leg_active_seconds": (end - start).total_seconds(),
                "leg_member_days": member_day_pairs,
            }
            for key, col in _OPTIONAL_LEG_COLUMNS.items():
                if key in segment:
                    value = segment[key]
                    # The ER API serves details as dicts; the warehouse already serves
                    # them as JSON strings, which must not be encoded a second time.
                    if key.endswith("_details") and value is not None and not isinstance(value, str):
                        value = json.dumps(value)
                    leg[col] = value
            rows.append(leg)

    if not rows:
        return pd.DataFrame(columns=LEG_COLUMNS)

    legs = pd.DataFrame(rows)
    legs["leg_member_days"] = _spread_member_days(legs)

    elapsed = legs.groupby("patrol_id")["segment_end"].transform("max") - legs.groupby("patrol_id")[
        "segment_start"
    ].transform("min")
    legs["patrol_elapsed_seconds"] = elapsed.dt.total_seconds()
    is_earliest = legs.index == legs.groupby("patrol_id")["segment_start"].transform("idxmin")
    legs.loc[~is_earliest, "patrol_elapsed_seconds"] = float("nan")
    return legs


def _member_key(member) -> object:
    """A member's identity: its id (or name) when served as a dict, else the value itself."""
    if isinstance(member, dict):
        return member.get("id") or member.get("name")
    return member


def _spread_member_days(legs: pd.DataFrame) -> pd.Series:
    """Member-days per leg from each leg's (member, local day) pairs.

    A patrol's member-days are its distinct (member, day) pairs, so a member on several
    legs of one patrol on the same day counts once. Each pair is split equally over the
    legs of that patrol that hold it, so the legs add up to the patrol's total.
    shortcut: a member's exploded share is the leg's value over its member count, exact
    when a patrol's legs on a day have the same members; per-member pairs would be needed
    to make it exact when they don't.
    """
    holders: dict = {}
    for patrol_id, pairs in zip(legs["patrol_id"], legs["leg_member_days"]):
        for pair in pairs or ():
            holders[(patrol_id, pair)] = holders.get((patrol_id, pair), 0) + 1
    return pd.Series(
        [
            float("nan") if pairs is None else float(sum(1 / holders[(patrol_id, pair)] for pair in pairs))
            for patrol_id, pairs in zip(legs["patrol_id"], legs["leg_member_days"])
        ],
        index=legs.index,
    )


def _reduce_warehouse_segment_refs(segment: dict) -> None:
    """Reduce a warehouse segment's resolved ``team`` / ``members`` / ``assets`` to ids, in place.

    Keys the warehouse did not serve are left absent, as on an ER site without the
    ``patrol_schemas`` flag; a null struct becomes ``None`` and a null roster an empty list.
    """
    if "team" in segment:
        team = segment["team"]
        segment["team"] = team.get("id") if isinstance(team, dict) else team
    for key in ("members", "assets"):
        if key in segment:
            segment[key] = [m.get("id") if isinstance(m, dict) else m for m in segment[key] or []]


def _synthesize_event_geojson(event: dict) -> dict:
    """Build an ER-native ``geojson`` Feature for a nested warehouse patrol event.

    Resurrects the logic removed from the io-core client (PR #24): builds
    ``{"type": "Feature", "geometry": ..., "properties": {"datetime": ...}}`` from
    the event's WKB ``geometry`` and ``event_time`` so ecoscope's
    ``unpack_events_from_patrols_df`` (which reads ``event["geojson"]`` and
    ``geojson["properties"]["datetime"]``) can consume it unchanged.

    ``geometry`` is ``None`` when the event has none; ``datetime`` is a tz-aware
    ISO string (or ``None``). ``event_time`` may be a (tz-aware) datetime/Timestamp
    or raw int64 nanoseconds-since-epoch (UTC by schema contract) -- both handled.
    """
    geometry_wkb = event.get("geometry")
    if geometry_wkb is not None:
        geometry = shapely.geometry.mapping(shapely.wkb.loads(geometry_wkb))
    else:
        geometry = None

    event_time = event.get("event_time")
    if event_time is None or pd.isna(event_time):
        datetime_str = None
    elif hasattr(event_time, "isoformat"):
        datetime_str = event_time.isoformat()
    else:
        datetime_str = pd.Timestamp(event_time, unit="ns", tz="UTC").isoformat()

    return {
        "type": "Feature",
        "geometry": geometry,
        "properties": {"datetime": datetime_str},
    }


def warehouse_patrols_table_to_patrols_df(table: pa.Table) -> pd.DataFrame:
    """Convert a warehouse nested-patrols ``pa.Table`` into the ER-native PatrolsDF.

    Takes the ``PATROLS_WITH_EVENTS_NESTED_SCHEMA_V1`` table returned by
    ``ERWarehouseClient.get_patrols`` (events nested under
    ``patrol_segments[].events[]``, event geometry = WKB) and reshapes it into the
    dict shape that ecoscope's ``unpack_events_from_patrols_df`` and
    ``get_patrol_observations_from_patrols_df`` already consume, so both downstream
    consumers work unchanged:

    - each event gets a synthesized ``geojson`` (see ``_synthesize_event_geojson``)
      and loses its raw WKB ``geometry`` and its ``event_time``, which
      ``unpack_events_from_patrols_df`` reads back from it as ``time``;
    - each segment gets ``time_range = {"start_time": <time_range_start>,
      "end_time": <time_range_end>}`` (the warehouse serves flat
      ``time_range_start``/``time_range_end`` fields);
    - ``patrol_type`` is already a flat segment field and is left as-is;
    - the warehouse serves the leader's ``leader_id`` and resolved ``leader_name``, so
      ``leader = {"id": <leader_id>, "name": <leader_name>}`` and ``patrol_subject``
      populates in ``unpack_events_from_patrols_df`` (``name`` is ``None`` when the
      leader is absent or unresolved);
    - the warehouse serves ``team`` as a resolved struct and ``members`` / ``assets``
      as lists of resolved subject structs, where the ER API serves bare ids; they are
      reduced to those ids so ``patrol_segments_from_patrols_df`` and the name-resolving
      tasks see one shape (``add_patrol_team_names`` otherwise fails hashing a dict);
    - each event's raw-JSON ``event_details`` is decoded as ``decode_raw_event_details``
      does for ``get_events``.
    """
    records = table.to_pylist()
    bad_details = 0
    for patrol in records:
        for segment in patrol.get("patrol_segments") or []:
            segment["time_range"] = {
                "start_time": segment.get("time_range_start"),
                "end_time": segment.get("time_range_end"),
            }
            segment["leader"] = {"id": segment.get("leader_id"), "name": segment.get("leader_name")}
            _reduce_warehouse_segment_refs(segment)
            for event in segment.get("events") or []:
                event["geojson"] = _synthesize_event_geojson(event)
                # The ER API serves no raw `geometry` or `event_time` on nested events.
                event.pop("geometry", None)
                event.pop("event_time", None)
                if "event_details" in event:
                    decoded = _decode_event_details(event["event_details"])
                    if decoded is None:
                        bad_details += 1
                        decoded = {}
                    event["event_details"] = decoded
    if bad_details:
        logger.warning("Could not decode %s patrol `event_details` JSON payloads; used {} instead.", bad_details)
    return pd.DataFrame(records)


def append_event_type_display_names(
    events_df: pd.DataFrame,
    event_types_table: pa.Table,
    *,
    append_category_names: str = "duplicates",
) -> pd.DataFrame:
    """Append an ``event_type_display`` column using a warehouse event-types table.

    Mirrors ``EarthRangerIO.get_event_type_display_names_from_events`` but resolves
    display names from a ``get_event_types()`` ``pa.Table`` (``EVENT_TYPES_SCHEMA_V1``:
    ``value``, ``display``, ``category_value``, ``category_display``) instead of the
    legacy API.

    Builds ``value -> display`` and ``value -> category`` maps, appends
    ``event_type_display``, and applies ``append_category_names`` semantics:

    - ``"never"``: never append a category.
    - ``"always"``: always append a category.
    - ``"duplicates"`` (default): append only for event types whose display names
      collide.

    The category name uses the warehouse ``category_display``, falling back to the
    category slug (``category_value``) when the display is null or an older API omits
    the column. Event types missing from the registry (orphans) fall back to their raw
    ``event_type`` value as the display.
    """
    assert "event_type" in events_df.columns

    event_types = event_types_table.to_pandas()
    display_lookup = dict(zip(event_types["value"], event_types["display"]))
    events_df["event_type_display"] = events_df["event_type"].map(display_lookup).fillna(events_df["event_type"])

    has_duplicates = len(events_df["event_type_display"].unique()) != len(events_df["event_type"].unique())
    do_append = append_category_names == "always" or (append_category_names == "duplicates" and has_duplicates)
    if not do_append:
        return events_df

    # Prefer the warehouse category_display; fall back to the category slug when the
    # display is null (or an older API omits the column).
    # Orphan event types (absent from the registry) have no category, so fall
    # back to the raw event_type value rather than letting a NaN propagate through
    # the string concat and null the whole event_type_display (which StrictEventsGDFSchema rejects).
    if "category_display" in event_types.columns:
        category = event_types["category_display"].fillna(event_types["category_value"])
    else:
        category = event_types["category_value"]
    category_lookup = dict(zip(event_types["value"], category))
    if append_category_names == "duplicates":
        is_duplicate_display = events_df.groupby("event_type_display")["event_type"].transform("nunique") > 1
        dup_event_types = events_df.loc[is_duplicate_display, "event_type"]
        category_display = dup_event_types.map(category_lookup).fillna(dup_event_types)
        events_df.loc[is_duplicate_display, "event_type_display"] = (
            events_df.loc[is_duplicate_display, "event_type_display"] + " (" + category_display + ")"
        )
    else:
        category_display = events_df["event_type"].map(category_lookup).fillna(events_df["event_type"])
        events_df["event_type_display"] = events_df["event_type_display"] + " (" + category_display + ")"

    return events_df
