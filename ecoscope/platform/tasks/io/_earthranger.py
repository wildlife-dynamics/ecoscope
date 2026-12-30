import json
import logging
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, cast

import numpy as np
import pandas as pd
from pydantic import AfterValidator, Field
from pydantic.json_schema import SkipJsonSchema
from tqdm import tqdm
from wt_registry import register
from wt_task import task
from wt_task.skip import SkippedDependencyFallback

from ecoscope.platform.annotations import AdvancedField, AnyDataFrame, AnyGeoDataFrame, EmptyDataFrame
from ecoscope.platform.connections import EarthRangerBackends, EarthRangerClient, EarthRangerSource, as_backends
from ecoscope.platform.indexes import CompositeFilter
from ecoscope.platform.jsonschema import labeled_literal_items
from ecoscope.platform.schemas import (
    EventGDF,
    EventsWithDisplayNamesGDF,
    PatrolObservationsGDF,
    PatrolsDF,
    RegionsGDF,
    SpatialFeaturesGroup,
    SubjectGroupObservationsGDF,
)
from ecoscope.platform.serde import _persist_bytes, _read_path_if_file_exists
from ecoscope.platform.tasks.filter._filter import TimeRange
from ecoscope.platform.tasks.io._arcgis import ESRI_EDIT_DATE, ESRI_GLOBALID, ESRI_SOURCE
from ecoscope.platform.tasks.io._persist import (
    _fallback_to_empty_grouped,
    _hash_grouper_key,
)

logger = logging.getLogger(__name__)


def _dwh_events_enabled() -> bool:
    """Whether tasks whose DWH read carries event data may use the warehouse.

    Kill switch (ERDW-233, ERDW-269, ERDW-249) for DWH-backed event data, now
    enabled by default: set ``DWH_EVENTS_ENABLED=false`` to make every task whose
    DWH read carries event data bypass the warehouse client and read from the
    EarthRanger API instead. Observation tasks are unaffected and always read
    from the DWH when the data source has one (`EarthRangerSource.warehouse`).

    `get_patrols` is covered because warehouse patrols nest their events:
    `ERWarehouseClient.get_patrols` always sends ``include_events=True`` and
    offers no way to turn it off, so DWH patrols cannot be toggled independently
    of DWH events. That also means the warehouse API this talks to must be new
    enough to honour ``include_events``: an older build answers with the
    patrol-only shape, whose missing ``patrol_segments`` column then fails
    PatrolsDFSchema. Turn this off when pointing at such a deployment.

    Read from the environment on every call so the switch can be flipped without
    re-importing this module.
    """
    return os.environ.get("DWH_EVENTS_ENABLED", "true").lower() == "true"


def _warehouse_patrol_type_values(
    backends: EarthRangerBackends, patrol_types: str | list[str] | None
) -> list[str] | None:
    """Apply the ER-API patrol-type rules to a warehouse read, which takes the values as given."""
    if not patrol_types:
        return patrol_types  # type: ignore[return-value]
    from ecoscope.io.earthranger_utils import select_active_patrol_type_values

    selected = [patrol_types] if isinstance(patrol_types, str) else patrol_types
    assert backends.warehouse is not None, "only called on the warehouse branches"
    site = getattr(backends.api, "server", None) or getattr(backends.api, "service_root", None) or "EarthRanger"
    return select_active_patrol_type_values(selected, backends.warehouse.get_patrol_types().to_pandas(), site)


def _sort_warehouse_relocations(gdf):
    """Return warehouse-sourced relocations in a stable, time-ordered layout.

    The warehouse API makes no row-order guarantee: its DuckDB query path has no
    ``ORDER BY`` and its parallel scan order varies between runs, whereas the
    EarthRanger API path is sorted by ``recorded_at``. `Trajectory.from_relocations`
    pairs adjacent rows via ``shift(-1)``, so unordered input yields segments built
    from unrelated fixes -- silently wrong output rather than an error. Sorting here
    also makes the persisted relocations download and its content-hash filename
    reproducible across runs.

    ``groupby_col`` and ``fixtime`` are required rather than best-effort: degrading to
    a partial sort on schema drift would silently reintroduce the corruption above.
    ``extra__source`` is an optional tie-break (one subject may have several sources
    reporting the same instant) so repeated runs over unchanged data agree.

    Note the sort is ``fixtime``-major within each group, matching the EarthRanger API
    path (which sorts on ``recorded_at`` alone); where a group spans several sources
    their fixes interleave, deliberately, for parity.
    """
    missing = {"groupby_col", "fixtime"} - set(gdf.columns)
    if missing:
        raise ValueError(f"Warehouse observations are missing required sort keys: {sorted(missing)}")
    sort_keys = ["groupby_col", "fixtime"]
    if "extra__source" in gdf.columns:
        sort_keys.append("extra__source")
    return gdf.sort_values(sort_keys, kind="stable", ignore_index=True)


def _strip_whitespace_from_list_items(v: list[str]):
    return [item.strip() for item in v]


@register()
def set_patrol_types(
    patrol_types: Annotated[
        list[str],
        Field(description="Specify the patrol type(s) to analyze (optional). Leave empty to analyze all patrol types."),
    ],
) -> Annotated[
    list[str],
    Field(description="Passthrough selected patrol types for use in downstream EarthRanger queries"),
]:
    return patrol_types


PatrolStatus = Literal["active", "overdue", "done", "cancelled"]
AppendCategorySelection = Literal["duplicates", "always", "never"]

ExclusionFilter = Literal[
    "none",  # no filtering: returns everything
    "clean",  # exclusion flag 0: passes back clean data
    "manually_filtered",  # exclusion flag 1: passes back manually filtered data
    "automatically_filtered",  # exclusion flag 2: passes back automatically filtered data
    "manually_and_automatically_filtered",  # exclusion flag 3: passes back both manual and automatically filtered data
]
_EXCLUSION_FILTER_TO_INT: dict[str, int | None] = {
    "none": None,
    "clean": 0,
    "manually_filtered": 1,
    "automatically_filtered": 2,
    "manually_and_automatically_filtered": 3,
}
PatrolStatusField = AdvancedField(
    default=["done"],
    title="Patrol Status",
    description=(
        "Choose to analyze patrols with a certain status. If left empty, patrols of all status will be analyzed"
    ),
    json_schema_extra={"uniqueItems": True, **labeled_literal_items(PatrolStatus)},
)
PatrolStatusAnnotation = Annotated[list[PatrolStatus] | SkipJsonSchema[None], PatrolStatusField]

EventState = Literal["new", "active", "resolved", "review"]
EventStateField = AdvancedField(
    default=None,
    title="Event State",
    description="Choose to analyze events with a certain state. If left empty, events of all states will be analyzed",
    json_schema_extra={"uniqueItems": True, **labeled_literal_items(EventState)},
)
EventStateAnnotation = Annotated[list[EventState] | SkipJsonSchema[None], EventStateField]
AppendCategorySelectionAnnotation = Annotated[AppendCategorySelection, AdvancedField(default="duplicates")]
TimeRangeAnnotation = Annotated[TimeRange, Field(description="Time range filter")]
PatrolTypesAnnotation = Annotated[
    list[str],
    AfterValidator(_strip_whitespace_from_list_items),
    Field(description="Specify the patrol type(s) to analyze (optional). Leave empty to analyze all patrol types."),
]
EventTypesAnnotation = Annotated[
    list[str],
    AfterValidator(_strip_whitespace_from_list_items),
    Field(
        description=(
            "Specify the event type(s) to analyze (optional). Leave this section empty to analyze all event types."
        ),
        title="Event Types",
    ),
]
IncludePatrolDetailsAnnotation = Annotated[bool, AdvancedField(default=True, description="Include patrol details")]
RaiseOnEmptyAnnotation = Annotated[
    bool,
    AdvancedField(
        default=False,
        description="Whether or not to abort the workflow if no data is returned from EarthRanger",
    ),
]
IncludeNullGeometryAnnotation = Annotated[
    bool,
    Field(
        default=True,
        title="Include Events Without a Geometry (point or polygon)",
    ),
]
TruncateToTimeRangeAnnotation = Annotated[
    bool,
    AdvancedField(
        default=True,
        description="""\
        Whether to truncate events to the time range. Defaults to True. If False,
        events outside the time range will be included, which may happen because
        the time range filters the query for `patrol_type`, but there may be events
        associated with those patrol types that are outside the time range. If False
        and events outside the time range are included, downstream processing may be
        affected.
        """,
    ),
]
SubPageSizeAnnotation = Annotated[
    int | SkipJsonSchema[None],
    AdvancedField(
        default=None,
        description="""\
        Manually set the page size for underlying ER API requests.
        If left as None, this will use the underlying client default value (4000)
        """,
    ),
]
IncludeDisplayValuesAnnotation = Annotated[
    bool,
    AdvancedField(
        default=True,
        description="Whether or not to include display values for event types",
    ),
]
PatrolsOverlapDateRangeAnnotation = Annotated[
    bool,
    AdvancedField(
        default=True,
        description="Whether or not to include patrols that start or end outside of the time range",
    ),
]


EventColumns = Literal[
    "id",
    "location",
    "time",
    "end_time",
    "message",
    "provenance",
    "event_type",
    "event_category",
    "priority",
    "priority_label",
    "attributes",
    "comment",
    "title",
    "reported_by",
    "state",
    "is_contained_in",
    "sort_at",
    "patrol_segments",
    "geometry",
    "updated_at",
    "created_at",
    "icon_id",
    "serial_number",
    "url",
    "image_url",
    "geojson",
    "is_collection",
    "event_details",
    "related_subjects",
    "patrols",
]
DefaultEventColumns: list[EventColumns] = [
    "id",
    "time",
    "event_type",
    "event_category",
    "title",
    "reported_by",
    "created_at",
    "serial_number",
    "is_collection",
    "event_details",
    "geometry",
]
EventColumnsAnnotation = Annotated[
    list[EventColumns] | SkipJsonSchema[None],
    Field(
        default=DefaultEventColumns,
        title="Event Columns",
        description="Choose the interested event columns. If none is chosen, all columns will be returned.",
        json_schema_extra={"uniqueItems": True},
    ),
]
IncludeDetailsAnnotation = Annotated[
    bool,
    AdvancedField(
        default=False,
        description="Whether or not to include event details",
    ),
]
IncludeUpdatesAnnotation = Annotated[
    bool,
    AdvancedField(
        default=False,
        description="Whether or not to include event updates",
    ),
]
IncludeRelatedEventsAnnotation = Annotated[
    bool,
    AdvancedField(
        default=False,
        description="Whether or not to include related events",
    ),
]
ForcePointGeometryAnnotation = Annotated[
    bool,
    AdvancedField(
        default=True,
        description=(
            "If True, polygon/multipolygon event geometries are reduced to their centroid."
            " Set False to preserve native geometry types."
        ),
    ),
]
AnalysisFieldAnnotation = Annotated[
    str,
    Field(
        title="Analysis Field - Numeric field to analyze",
        description=(
            "Select the numeric field the work will use for calculations,"
            " i.e. the sum of the field from all events in the workflow."
        ),
    ),
]
AnalysisFieldLabelAnnotation = Annotated[
    str,
    Field(
        title="Label for analysis data",
        description="The provided text will be used to label the analysis data in the outputs.",
    ),
]
AnalysisFieldUnitAnnotation = Annotated[
    str,
    Field(
        title="Units - What does the number represent?",
        description='Describe the unit or entity for the number,e.g., "elephants", "meters", "snares", "$USD."',
    ),
]
CategoryFieldAnnotation = Annotated[
    str,
    Field(
        title="Category Field - Choice field to categorize by",
        description=(
            "Differentiate events with the choices in a choice field."
            " Each choice will be represented by a different color in the outputs."
        ),
    ),
]
CategoryFieldLabelAnnotation = Annotated[
    str,
    Field(
        title="Label for category data",
        description="The provided text will be used to label the category data in the outputs.",
        default="",
    ),
]
SingleEventTypeAnnotation = Annotated[str, Field(title="Events Type")]


@dataclass
class CombinedPatrolAndEventsParams:
    client: str
    time_range: TimeRangeAnnotation
    patrol_types: PatrolTypesAnnotation
    event_types: EventTypesAnnotation
    status: PatrolStatusAnnotation | None = None
    event_states: EventStateAnnotation | None = None
    include_patrol_details: IncludePatrolDetailsAnnotation = True
    raise_on_empty: RaiseOnEmptyAnnotation = True
    include_null_geometry: IncludeNullGeometryAnnotation = True
    truncate_to_time_range: TruncateToTimeRangeAnnotation = True
    sub_page_size: SubPageSizeAnnotation = 100
    patrols_overlap_daterange: PatrolsOverlapDateRangeAnnotation = True

    def get_patrol_observations_params(self):
        return {
            "client": self.client,
            "time_range": self.time_range,
            "patrol_types": self.patrol_types,
            "status": self.status,
            "include_patrol_details": self.include_patrol_details,
            "raise_on_empty": self.raise_on_empty,
            "sub_page_size": self.sub_page_size,
            "patrols_overlap_daterange": self.patrols_overlap_daterange,
        }

    def get_patrol_events_params(self):
        return {
            "client": self.client,
            "time_range": self.time_range,
            "patrol_types": self.patrol_types,
            "event_types": self.event_types,
            "status": self.status,
            "event_states": self.event_states,
            "include_null_geometry": self.include_null_geometry,
            "truncate_to_time_range": self.truncate_to_time_range,
            "raise_on_empty": self.raise_on_empty,
            "sub_page_size": self.sub_page_size,
            "patrols_overlap_daterange": self.patrols_overlap_daterange,
        }

    def get_patrols_params(self):
        return {
            "client": self.client,
            "time_range": self.time_range,
            "patrol_types": self.patrol_types,
            "status": self.status,
            "raise_on_empty": self.raise_on_empty,
            "sub_page_size": self.sub_page_size,
            "patrols_overlap_daterange": self.patrols_overlap_daterange,
        }

    def get_patrol_observations_from_patrols_df_params(self):
        return {
            "client": self.client,
            "include_patrol_details": self.include_patrol_details,
            "raise_on_empty": self.raise_on_empty,
            "sub_page_size": self.sub_page_size,
        }

    def unpack_patrol_events_params(self):
        return {
            "event_types": self.event_types,
            "time_range": self.time_range,
            "event_states": self.event_states,
            "include_null_geometry": self.include_null_geometry,
            "truncate_to_time_range": self.truncate_to_time_range,
            "raise_on_empty": self.raise_on_empty,
        }


@register()
def set_patrol_status(
    status: PatrolStatusAnnotation = None,
) -> PatrolStatusAnnotation:
    if status is None:
        status = ["done"]
    return status


@register()
def set_event_state(
    event_states: EventStateAnnotation = None,
) -> EventStateAnnotation:
    # Deliberately unlike `set_patrol_status`, which substitutes ["done"]: an unset event
    # state means "all states", so every existing events workflow keeps its current output.
    return event_states


@register()
def set_patrols_and_patrol_events_params(
    client: str,
    time_range: TimeRangeAnnotation,
    patrol_types: PatrolTypesAnnotation,
    event_types: EventTypesAnnotation,
    status: PatrolStatusAnnotation = None,
    event_states: EventStateAnnotation = None,
    include_patrol_details: IncludePatrolDetailsAnnotation = True,
    raise_on_empty: RaiseOnEmptyAnnotation = True,
    include_null_geometry: IncludeNullGeometryAnnotation = True,
    truncate_to_time_range: TruncateToTimeRangeAnnotation = True,
    sub_page_size: SubPageSizeAnnotation = 100,
    patrols_overlap_daterange: PatrolsOverlapDateRangeAnnotation = True,
) -> Annotated[
    CombinedPatrolAndEventsParams,
    Field(description="Passthrough selected patrol and event types for use in downstream EarthRanger queries"),
]:
    return CombinedPatrolAndEventsParams(
        client=client,
        time_range=time_range,
        patrol_types=patrol_types,
        event_types=event_types,
        status=status,
        event_states=event_states,
        include_patrol_details=include_patrol_details,
        raise_on_empty=raise_on_empty,
        include_null_geometry=include_null_geometry,
        truncate_to_time_range=truncate_to_time_range,
        sub_page_size=sub_page_size,
        patrols_overlap_daterange=patrols_overlap_daterange,
    )


@register(tags=["io"])
def get_subjectgroup_observations(
    client: EarthRangerSource,
    subject_group_name: Annotated[
        str,
        Field(description="⚠️ The use of a group with mixed subtypes could lead to unexpected results"),
    ],
    time_range: Annotated[TimeRange, Field(description="Time range filter")],
    raise_on_empty: Annotated[
        bool,
        AdvancedField(
            default=True,
            description="Whether or not to abort the workflow if no data is returned from EarthRanger",
        ),
    ] = True,
    include_details: Annotated[
        bool,
        AdvancedField(
            default=False,
            title="Include Observation Details",
            description="Whether or not to include observation details",
        ),
    ] = False,
    include_subjectsource_details: Annotated[
        bool,
        AdvancedField(
            default=False,
            title="Include Subject Source Details",
            description="Whether or not to include subject source details",
        ),
    ] = False,
    filter: Annotated[
        ExclusionFilter,
        AdvancedField(
            default="clean",
            description="Filter observations based on exclusion flags.",
        ),
    ] = "clean",
    include_subject_additional: Annotated[
        bool,
        AdvancedField(
            default=False,
            title="Include Subject Additional",
            description="Whether or not to include the subject's free-form `additional` JSON",
        ),
    ] = False,
) -> SubjectGroupObservationsGDF | EmptyDataFrame:
    """Get observations for a subject group from EarthRanger.

    ``include_subject_additional`` only affects the warehouse path. The EarthRanger API
    path serves the subject's ``additional`` JSON unconditionally (it rides along with
    ``include_subject_details``), whereas the warehouse serves the column null unless
    asked, so consumers of ``subject__additional`` -- e.g. ``assign_subject_colors``,
    which reads its ``rgb`` key -- must opt in to get the same data from both backends.
    """
    client = as_backends(client)
    from ecoscope.relocations import Relocations

    filter_int = _EXCLUSION_FILTER_TO_INT[filter]

    if warehouse_client := client.warehouse:
        import geopandas as gpd  # type: ignore[import-untyped]

        table = warehouse_client.get_subjectgroup_observations(
            subject_group_name=subject_group_name,
            include_subject_details=True,
            include_inactive=True,
            include_details=include_details,
            include_subjectsource_details=include_subjectsource_details,
            since=time_range.since.isoformat(),
            until=time_range.until.isoformat(),
            filter=filter_int,
            include_subject_additional=include_subject_additional,
        )
        subject_group_obs_relocs = _sort_warehouse_relocations(gpd.GeoDataFrame.from_arrow(table))
    else:
        subject_group_obs_relocs = client.api.get_subjectgroup_observations(
            subject_group_name=subject_group_name,
            include_subject_details=True,
            include_inactive=True,
            include_details=include_details,
            include_subjectsource_details=include_subjectsource_details,
            since=time_range.since.isoformat(),
            until=time_range.until.isoformat(),
            filter=filter_int,
        )
        if isinstance(subject_group_obs_relocs, Relocations):
            subject_group_obs_relocs = subject_group_obs_relocs.gdf

    if raise_on_empty and subject_group_obs_relocs.empty:
        raise ValueError("No data returned from EarthRanger for get_subjectgroup_observations")

    return cast(SubjectGroupObservationsGDF, subject_group_obs_relocs)


def _point_from_position(position):
    """`last_position` as the subjects API serves it (a GeoJSON feature) to a shapely point."""
    from shapely.geometry import shape

    if not isinstance(position, dict) or not position.get("geometry"):
        return None
    return shape(position["geometry"])


@register(tags=["io"])
def get_subjects_last_location(
    client: EarthRangerSource,
    subject_group_name: Annotated[str, Field(description="The subject group whose subjects to list.")],
    include_inactive: Annotated[
        bool,
        AdvancedField(
            default=False,
            title="Include Inactive Subjects",
            description="Whether or not to also list subjects marked inactive in EarthRanger",
        ),
    ] = False,
) -> AnyGeoDataFrame:
    """One row per subject in a group, with when and where it last reported.

    Returns EarthRanger's subject fields as the subjects API serves them, plus:

    - `subject_subtype_display`: the subtype's display name from the site's `subjectsubtypes/`
      list; a subtype missing from it, or a failed lookup, keeps its key;
    - `last_position_date` as a UTC timestamp;
    - `geometry`: the latest location as a point (EPSG:4326), in place of the raw `last_position`.

    EarthRanger keeps the latest location on each subject, updated from whichever device it
    reports through, so no observations are downloaded. A subject that has never reported has
    no time and an empty geometry. An empty group gives an empty frame. Workflows pick and
    order the columns they need, e.g. with `map_columns`.
    """
    import geopandas as gpd  # type: ignore[import-untyped]

    client = as_backends(client)
    api = client.api
    try:
        subjects = api.get_subjects(subject_group_name=subject_group_name, include_inactive=include_inactive)
    except KeyError as e:
        raise ValueError(f"Subject group '{subject_group_name}' was not found in EarthRanger.") from e

    if subjects.empty:
        return cast(AnyGeoDataFrame, gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=4326)))

    try:
        subtypes = api.get_subject_subtypes()
        display = dict(zip(subtypes["value"], subtypes["display"]))
    except Exception:  # display names only: any failure keeps the subtype keys
        logger.warning("Could not read subject subtypes from EarthRanger; showing subtype keys.")
        display = {}

    # A field EarthRanger leaves out comes back empty rather than failing the run.
    needed = ["subject_subtype", "last_position_date", "last_position"]
    subjects = subjects.reindex(columns=[*subjects.columns, *(c for c in needed if c not in subjects.columns)])
    out = subjects.drop(columns="last_position")
    out["subject_subtype_display"] = out["subject_subtype"].map(lambda k: display.get(k, k))
    out["last_position_date"] = pd.to_datetime(out["last_position_date"], utc=True, errors="coerce")
    geometry = gpd.GeoSeries(subjects["last_position"].map(_point_from_position), crs=4326)
    return cast(AnyGeoDataFrame, gpd.GeoDataFrame(out, geometry=geometry))


@register(tags=["io"])
def get_patrol_observations(
    client: EarthRangerSource,
    time_range: TimeRangeAnnotation,
    patrol_types: PatrolTypesAnnotation,
    status: PatrolStatusAnnotation = None,
    include_patrol_details: IncludePatrolDetailsAnnotation = True,
    raise_on_empty: RaiseOnEmptyAnnotation = True,
    sub_page_size: SubPageSizeAnnotation = 100,
    patrols_overlap_daterange: PatrolsOverlapDateRangeAnnotation = True,
) -> PatrolObservationsGDF | EmptyDataFrame:
    """Get observations for a patrol type from EarthRanger."""
    client = as_backends(client)
    from ecoscope.relocations import Relocations

    if status is None:
        status = ["done"]

    if warehouse_client := client.warehouse:
        import geopandas as gpd  # type: ignore[import-untyped]

        table = warehouse_client.get_patrol_observations_with_patrol_filter(
            since=time_range.since.isoformat(),
            until=time_range.until.isoformat(),
            patrol_type_value=_warehouse_patrol_type_values(client, patrol_types),
            status=status,
            include_patrol_details=include_patrol_details,
            sub_page_size=sub_page_size,
            patrols_overlap_daterange=patrols_overlap_daterange,
        )
        patrol_obs_relocs = _sort_warehouse_relocations(gpd.GeoDataFrame.from_arrow(table))
    else:
        patrol_obs_relocs = client.api.get_patrol_observations_with_patrol_filter(
            since=time_range.since.isoformat(),
            until=time_range.until.isoformat(),
            patrol_type_value=patrol_types,
            status=status,
            include_patrol_details=include_patrol_details,
            sub_page_size=sub_page_size,
            patrols_overlap_daterange=patrols_overlap_daterange,
        )
        if isinstance(patrol_obs_relocs, Relocations):
            patrol_obs_relocs = patrol_obs_relocs.gdf

    if raise_on_empty and patrol_obs_relocs.empty:
        raise ValueError("No data returned from EarthRanger for get_patrol_observations_with_patrol_filter")

    return cast(PatrolObservationsGDF, patrol_obs_relocs)


@register(tags=["io"])
def get_patrol_events(
    client: EarthRangerSource,
    time_range: TimeRangeAnnotation,
    patrol_types: PatrolTypesAnnotation,
    event_types: EventTypesAnnotation,
    status: PatrolStatusAnnotation = None,
    event_states: EventStateAnnotation = None,
    include_null_geometry: IncludeNullGeometryAnnotation = True,
    truncate_to_time_range: TruncateToTimeRangeAnnotation = True,
    raise_on_empty: RaiseOnEmptyAnnotation = True,
    sub_page_size: SubPageSizeAnnotation = 100,
    include_display_values: IncludeDisplayValuesAnnotation = False,
    patrols_overlap_daterange: PatrolsOverlapDateRangeAnnotation = True,
) -> EventGDF | EventsWithDisplayNamesGDF | EmptyDataFrame:
    """Get events from patrols."""
    client = as_backends(client)

    if status is None:
        status = ["done"]

    # Pre-bind: the `and` below short-circuits before the walrus when events-DWH
    # is disabled, and the ER-API fallback path references warehouse_client.
    warehouse_client = None
    if _dwh_events_enabled() and (warehouse_client := client.warehouse):
        from ecoscope.io.earthranger_utils import (
            unpack_events_from_patrols_df,
            warehouse_patrols_table_to_patrols_df,
        )

        # Derive events from patrols (as the workflow does) rather than rerouting to
        # the warehouse get_patrol_events, which would bypass get_patrols.
        table = warehouse_client.get_patrols(
            since=time_range.since.isoformat(),
            until=time_range.until.isoformat(),
            patrol_type_value=_warehouse_patrol_type_values(client, patrol_types),
            status=status,
            sub_page_size=sub_page_size,
            patrols_overlap_daterange=patrols_overlap_daterange,
        )
        patrols_df = warehouse_patrols_table_to_patrols_df(table)
        events = unpack_events_from_patrols_df(
            patrols_df=patrols_df,
            event_type=event_types,
            drop_null_geometry=not include_null_geometry,
            event_state=event_states,
        )
    else:
        events = client.api.get_patrol_events(
            since=time_range.since.isoformat(),
            until=time_range.until.isoformat(),
            patrol_type_value=patrol_types,
            event_type=event_types,
            status=status,
            event_state=event_states,
            drop_null_geometry=not include_null_geometry,
            sub_page_size=sub_page_size,
            patrols_overlap_daterange=patrols_overlap_daterange,
        )

    if raise_on_empty and events.empty:
        raise ValueError("No data returned from EarthRanger for get_patrol_events")

    if truncate_to_time_range and not events.empty:
        events = events.loc[  # type: ignore[assignment]
            (events.time >= time_range.since) & (events.time <= time_range.until)
        ]

    if not events.empty and include_display_values:
        if warehouse_client is not None:
            from ecoscope.io.earthranger_utils import append_event_type_display_names

            events = append_event_type_display_names(
                events,
                warehouse_client.get_event_types(),
                append_category_names="duplicates",
            )
        else:
            events = client.api.get_event_type_display_names_from_events(events, append_category_names="duplicates")

    return cast(EventGDF | EventsWithDisplayNamesGDF, events)


@register(tags=["io"])
def get_events(
    client: EarthRangerSource,
    time_range: TimeRangeAnnotation,
    event_types: EventTypesAnnotation,
    event_columns: EventColumnsAnnotation = None,
    event_states: EventStateAnnotation = None,
    include_null_geometry: IncludeNullGeometryAnnotation = True,
    raise_on_empty: RaiseOnEmptyAnnotation = True,
    include_details: IncludeDetailsAnnotation = False,
    include_updates: IncludeUpdatesAnnotation = False,
    include_related_events: IncludeRelatedEventsAnnotation = False,
    include_display_values: IncludeDisplayValuesAnnotation = False,
    force_point_geometry: ForcePointGeometryAnnotation = True,
) -> EventGDF | EventsWithDisplayNamesGDF | EmptyDataFrame:
    """Get events."""
    client = as_backends(client)
    # Pre-bind: the `and` below short-circuits before the walrus when events-DWH
    # is disabled, and the ER-API fallback path references warehouse_client.
    warehouse_client = None
    if _dwh_events_enabled() and (warehouse_client := client.warehouse):
        import geopandas as gpd  # type: ignore[import-untyped]

        from ecoscope.io.earthranger_utils import drop_untyped_events

        # The warehouse get_events accepts event type slugs directly, so pass the
        # values straight through — no value->id round-trip via get_event_types.
        #
        # Raw JSON details, so events whose details don't match their schema aren't dropped.
        table = warehouse_client.get_events(
            since=time_range.since.isoformat(),
            until=time_range.until.isoformat(),
            event_type=event_types,
            state=event_states or None,
            drop_null_geometry=not include_null_geometry,
            include_details=include_details,
            include_updates=include_updates,
            include_related_events=include_related_events,
            raw_details=include_details,
        )
        events_df = gpd.GeoDataFrame.from_arrow(table).rename(
            columns={
                "event_type_value": "event_type",
                "event_category_value": "event_category",
                "event_time": "time",
            }
        )
        if include_details:
            from ecoscope.io.earthranger_utils import decode_raw_event_details

            decode_raw_event_details(events_df)
        # Parity with the legacy path (geometry_from_event_geojson): when
        # force_point_geometry is set, reduce geometry to its centroid so downstream
        # point layers / gridding / .geometry.x|y keep working. Done per-geometry on
        # the shapely objects (as the legacy path does) to preserve null geometry and
        # avoid the GeoSeries geographic-CRS centroid warning.
        if force_point_geometry and not events_df.empty:
            events_df["geometry"] = gpd.GeoSeries(
                [None if g is None else g.centroid for g in events_df["geometry"]],
                crs=events_df.crs,
                index=events_df.index,
            )
        # Ascending by time, for parity with the legacy path. `id` breaks ties: the
        # warehouse doesn't order within a timestamp, so without it the row order,
        # and so every digest downstream, varies between runs. Same as
        # `_sort_warehouse_relocations`.
        if not events_df.empty:
            sort_keys = ["time", "id"] if "id" in events_df.columns else ["time"]
            events_df = events_df.sort_values(sort_keys, kind="stable")
        # Synthesize the ER-native `location` JSON ({"latitude", "longitude"}) from
        # geometry so workflows that read it keep working — e.g. the event-details
        # workflow's extract_value_from_json_column steps that build lat/lon columns.
        # The warehouse serves the point as `geometry`, not a location dict; use the
        # centroid so polygon events resolve to a representative point too.
        events_df["location"] = [
            None if g is None else {"latitude": g.centroid.y, "longitude": g.centroid.x} for g in events_df["geometry"]
        ]
        # DWH support for the event state filter is WIP - this is defensive against a live
        # API that doesn't yet support it. Must run before the `event_columns` subset
        # (`state` may not be selected) and before `raise_on_empty`.
        if event_states and not events_df.empty:
            matches_state = events_df["state"].isin(event_states)
            if not matches_state.all():
                events_df = events_df[matches_state]
        events_df = drop_untyped_events(events_df)
        # The warehouse serves fewer columns than the full EventColumns vocabulary.
        # Fail with a clear error (rather than a bare KeyError from the subset below)
        # if a selection names a column the warehouse cannot provide.
        if event_columns is not None:
            missing = [c for c in event_columns if c not in events_df.columns]
            if missing:
                raise ValueError(
                    f"event_columns {missing} are not served by the EarthRanger Data Warehouse. "
                    f"Available columns: {sorted(events_df.columns)}."
                )
    else:
        event_type_ids: list[str] = []
        no_ids_found = False
        # Resolve event_type ids from the values input in event_types
        # If none are resolved we flag this explicitly in `no_ids_found`
        # as we need to treat this case separately from empty input
        if len(event_types) > 0:
            all_event_types = pd.DataFrame(client.api.get_event_types())
            event_type_ids = all_event_types[all_event_types["value"].isin(event_types)]["id"].to_list()
            no_ids_found = not event_type_ids

        events_df = (
            pd.DataFrame()
            if no_ids_found
            else client.api.get_events(
                since=time_range.since.isoformat(),
                until=time_range.until.isoformat(),
                event_type=event_type_ids,
                state=event_states or None,
                drop_null_geometry=not include_null_geometry,
                include_details=include_details,
                include_updates=include_updates,
                include_related_events=include_related_events,
                force_point_geometry=force_point_geometry,
            )
        )

    if raise_on_empty and events_df.empty:
        raise ValueError("No data returned from EarthRanger for get_events")

    if not events_df.empty:
        # EarthRangerIO returns events indexed by id, which reset_index() promotes
        # to a column. from_arrow already has id as a column with a clean
        # RangeIndex, so drop the index there to avoid injecting a spurious column.
        events_df = events_df.reset_index(drop=warehouse_client is not None)

        if event_columns is not None:
            events_df = events_df[event_columns]  # type: ignore[assignment]

        if include_display_values:
            if warehouse_client is not None:
                from ecoscope.io.earthranger_utils import append_event_type_display_names

                events_df = append_event_type_display_names(
                    events_df,
                    warehouse_client.get_event_types(),
                    append_category_names="duplicates",
                )
            else:
                events_df = client.api.get_event_type_display_names_from_events(
                    events_df,
                    append_category_names="duplicates",
                )

    return cast(
        EventGDF | EventsWithDisplayNamesGDF,
        events_df,
    )


@register(tags=["io"])
def get_patrol_observations_from_combined_params(
    combined_params: CombinedPatrolAndEventsParams,
) -> PatrolObservationsGDF | EmptyDataFrame:
    return task(get_patrol_observations).validate().call(**combined_params.get_patrol_observations_params())


@register(tags=["io"])
def get_patrol_events_from_combined_params(
    combined_params: CombinedPatrolAndEventsParams,
) -> EventGDF | EventsWithDisplayNamesGDF | EmptyDataFrame:
    return task(get_patrol_events).validate().call(**combined_params.get_patrol_events_params())


@register(tags=["io"])
def get_patrols_from_combined_params(
    combined_params: CombinedPatrolAndEventsParams,
) -> PatrolsDF | EmptyDataFrame:
    return task(get_patrols).validate().call(**combined_params.get_patrols_params())


@register(tags=["io"])
def get_patrol_observations_from_patrols_df_and_combined_params(
    patrols_df: PatrolsDF,
    combined_params: CombinedPatrolAndEventsParams,
) -> PatrolObservationsGDF | EmptyDataFrame:
    return (
        task(get_patrol_observations_from_patrols_df)
        .validate()
        .call(
            patrols_df=patrols_df,
            **combined_params.get_patrol_observations_from_patrols_df_params(),
        )
    )


@register()
def unpack_events_from_patrols_df_and_combined_params(
    patrols_df: PatrolsDF,
    combined_params: CombinedPatrolAndEventsParams,
) -> EventGDF | EmptyDataFrame:
    return (
        task(unpack_events_from_patrols_df)
        .validate()
        .call(patrols_df=patrols_df, **combined_params.unpack_patrol_events_params())
    )


@register(tags=["io"])
def get_patrols(
    client: EarthRangerSource,
    time_range: TimeRangeAnnotation,
    patrol_types: PatrolTypesAnnotation,
    status: PatrolStatusAnnotation = None,
    raise_on_empty: RaiseOnEmptyAnnotation = True,
    sub_page_size: SubPageSizeAnnotation = 100,
    patrols_overlap_daterange: PatrolsOverlapDateRangeAnnotation = True,
) -> PatrolsDF | EmptyDataFrame:
    client = as_backends(client)
    if status is None:
        status = ["done"]

    # Gated on _dwh_events_enabled(): warehouse patrols nest their events, so this
    # read is event data and follows the same switch. Unlike the event tasks, the
    # ER-API fallback below does not reference warehouse_client, so the walrus
    # can stay inside the condition.
    if _dwh_events_enabled() and (warehouse_client := client.warehouse):
        from ecoscope.io.earthranger_utils import warehouse_patrols_table_to_patrols_df

        table = warehouse_client.get_patrols(
            since=time_range.since.isoformat(),
            until=time_range.until.isoformat(),
            patrol_type_value=_warehouse_patrol_type_values(client, patrol_types),
            status=status,
            sub_page_size=sub_page_size,
            patrols_overlap_daterange=patrols_overlap_daterange,
        )
        patrols = warehouse_patrols_table_to_patrols_df(table)
    else:
        patrols = client.api.get_patrols(
            since=time_range.since.isoformat(),
            until=time_range.until.isoformat(),
            patrol_type_value=patrol_types,
            status=status,
            sub_page_size=sub_page_size,
            patrols_overlap_daterange=patrols_overlap_daterange,
        )

    if raise_on_empty and patrols.empty:
        raise ValueError("No data returned from EarthRanger for get_patrols")

    return cast(PatrolsDF, patrols)


@register(tags=["io"])
def get_patrol_observations_from_patrols_df(
    client: EarthRangerSource,
    patrols_df: PatrolsDF,
    include_patrol_details: IncludePatrolDetailsAnnotation = True,
    raise_on_empty: RaiseOnEmptyAnnotation = True,
    sub_page_size: SubPageSizeAnnotation = 100,
) -> PatrolObservationsGDF | EmptyDataFrame:
    """Get observations for a patrol type from EarthRanger."""
    client = as_backends(client)
    from ecoscope.relocations import Relocations

    if warehouse_client := client.warehouse:
        import geopandas as gpd  # type: ignore[import-untyped]

        table = warehouse_client.get_patrol_observations(
            patrols_df=patrols_df,
            include_patrol_details=include_patrol_details,
            sub_page_size=sub_page_size,
        )
        patrol_obs_relocs = _sort_warehouse_relocations(gpd.GeoDataFrame.from_arrow(table))
    else:
        patrol_obs_relocs = client.api.get_patrol_observations(
            patrols_df=patrols_df,
            include_patrol_details=include_patrol_details,
            sub_page_size=sub_page_size,
        )
        if isinstance(patrol_obs_relocs, Relocations):
            patrol_obs_relocs = patrol_obs_relocs.gdf

    if raise_on_empty and patrol_obs_relocs.empty:
        raise ValueError("No data returned from EarthRanger for get_patrol_observations_with_patrol_filter")

    return cast(PatrolObservationsGDF, patrol_obs_relocs)


@register()
def unpack_events_from_patrols_df(
    patrols_df: PatrolsDF,
    event_types: EventTypesAnnotation,
    time_range: TimeRangeAnnotation,
    event_states: EventStateAnnotation = None,
    include_null_geometry: IncludeNullGeometryAnnotation = True,
    truncate_to_time_range: TruncateToTimeRangeAnnotation = True,
    raise_on_empty: RaiseOnEmptyAnnotation = True,
) -> EventGDF | EmptyDataFrame:
    from ecoscope.io.earthranger_utils import (
        unpack_events_from_patrols_df,
    )

    patrol_events = unpack_events_from_patrols_df(
        patrols_df=patrols_df,
        event_type=event_types,
        drop_null_geometry=not include_null_geometry,
        event_state=event_states,
    )

    if raise_on_empty and patrol_events.empty:
        raise ValueError("No event data in provided patrols_df")

    if truncate_to_time_range and not patrol_events.empty:
        patrol_events = patrol_events.loc[  # type: ignore[assignment]
            (patrol_events.time >= time_range.since) & (patrol_events.time <= time_range.until)
        ]

    return cast(EventGDF, patrol_events)


@register(tags=["io"])
def get_patrol_segments_from_patrols_df(
    patrols_df: PatrolsDF,
    time_range: TimeRangeAnnotation,
    truncate_to_time_range: TruncateToTimeRangeAnnotation = True,
    raise_on_empty: RaiseOnEmptyAnnotation = True,
) -> AnyDataFrame | EmptyDataFrame:
    """Return one row per patrol leg (segment) from a patrols dataframe.
    Pauses are never requested from EarthRanger, so pause legs are skipped. Legs are clipped
    to `time_range` when `truncate_to_time_range` is set; either way an open leg (still in
    progress) ends at `time_range.until`, so it is counted like its patrol is in the track
    frame. Member-days count calendar days in the time range's timezone. A `ValueError` is
    raised on an empty result when `raise_on_empty` is set.
    """
    from ecoscope.io.earthranger_utils import patrol_segments_from_patrols_df

    tz = time_range.timezone.utc_offset_as_datetime_timezone
    if truncate_to_time_range:
        legs = patrol_segments_from_patrols_df(patrols_df, since=time_range.since, until=time_range.until, tz=tz)
    else:
        legs = patrol_segments_from_patrols_df(patrols_df, open_leg_end=time_range.until, tz=tz)

    if raise_on_empty and legs.empty:
        raise ValueError("No patrol segments in provided patrols_df")

    return cast(AnyDataFrame, legs)


@register(tags=["io"])
def get_patrol_segments_from_patrols_df_and_combined_params(
    patrols_df: PatrolsDF,
    combined_params: CombinedPatrolAndEventsParams,
) -> AnyDataFrame | EmptyDataFrame:
    """Same as `get_patrol_segments_from_patrols_df`, taking time range, truncation and
    empty handling from a combined patrol and events params object.
    """
    return (
        task(get_patrol_segments_from_patrols_df)
        .validate()
        .call(
            patrols_df=patrols_df,
            time_range=combined_params.time_range,
            truncate_to_time_range=combined_params.truncate_to_time_range,
            raise_on_empty=combined_params.raise_on_empty,
        )
    )


def _id_name_lookup(frame: pd.DataFrame) -> dict:
    if frame.empty or not {"id", "name"} <= set(frame.columns):
        return {}
    named = frame.dropna(subset=["name"])
    return dict(zip(named["id"], named["name"]))


def _ref_id(ref):
    """The id of an EarthRanger reference: a bare id as the ER API serves it, or the `id` of a
    resolved struct as the warehouse serves it (`{"id", "display", "value", ...}` for a team,
    `{"id", "name", ...}` for a subject).
    """
    return ref.get("id") if isinstance(ref, dict) else ref


def _ref_name(ref, *keys):
    """The first non-empty name a resolved struct carries under `keys`, else None."""
    if isinstance(ref, dict):
        for key in keys:
            if ref.get(key):
                return ref[key]
    return None


@register(tags=["io"])
def add_patrol_team_names(df: AnyDataFrame, client: EarthRangerClient) -> AnyDataFrame:
    """Add a `patrol_team_name` column by resolving `patrol_team` ids to team names.
    Unresolved ids keep the id; missing teams and sites without the `patrol_schemas` flag
    (no `patrol_team` column) are filled with "None". A `patrol_team` that is already a
    resolved warehouse struct resolves by its `id`, falling back to its own `display` / `value`.
    """
    df = df.copy()
    if "patrol_team" not in df.columns:
        df["patrol_team_name"] = "None"
        return df

    lookup = _id_name_lookup(client.get_patrol_teams())

    def _name(team):
        team_id = _ref_id(team)
        if team_id is None or (not isinstance(team_id, str) and pd.isna(team_id)):
            return "None"
        return lookup.get(team_id) or _ref_name(team, "display", "value") or team_id

    df["patrol_team_name"] = df["patrol_team"].map(_name)
    return df


@register(tags=["io"])
def add_patrol_type_display_names(df: AnyDataFrame, client: EarthRangerClient) -> AnyDataFrame:
    """Rewrite `patrol_type` from the type's value to its display name, keeping the value in
    `patrol_type__value` (left as is when that column already exists). Values with no
    matching patrol type keep the value. A frame without `patrol_type` is returned unchanged.
    """
    if "patrol_type" not in df.columns:
        return df
    df = df.copy()
    types = client.get_patrol_types(include_inactive=True)
    lookup: dict = {}
    if not types.empty and {"value", "display"} <= set(types.columns):
        named = types.dropna(subset=["value", "display"])
        lookup = dict(zip(named["value"], named["display"]))
    if "patrol_type__value" not in df.columns:
        df["patrol_type__value"] = df["patrol_type"]
    df["patrol_type"] = df["patrol_type"].map(lambda v: lookup.get(v, v))
    return df


@register(tags=["io"])
def add_patrol_roster_names(df: AnyDataFrame, client: EarthRangerClient) -> AnyDataFrame:
    """Add `patrol_member_names` and `patrol_asset_names` columns (lists of names) by
    resolving the ids in `patrol_members` and `patrol_assets`. Unresolved ids keep the id;
    a column whose source is absent (no `patrol_schemas` flag) is filled with "None".
    Roster entries that are already resolved warehouse structs resolve by their `id`,
    falling back to their own `name`.
    """
    df = df.copy()
    pairs = {"patrol_members": "patrol_member_names", "patrol_assets": "patrol_asset_names"}
    present = {src: dst for src, dst in pairs.items() if src in df.columns}
    for src, dst in pairs.items():
        if src not in present:
            df[dst] = "None"
    if not present:
        return df

    def _as_list(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        return list(v) if isinstance(v, (list, tuple)) else []

    ids = sorted({_ref_id(i) for src in present for v in df[src] for i in _as_list(v)} - {None})
    lookup: dict = {}
    if ids:
        lookup = _id_name_lookup(client.get_subjects(id=",".join(ids), include_inactive=True))

    def _name(ref):
        return lookup.get(_ref_id(ref)) or _ref_name(ref, "name") or _ref_id(ref)

    for src, dst in present.items():
        df[dst] = df[src].map(lambda v: [_name(i) for i in _as_list(v)])
    return df


@register(tags=["io"])
def get_event_type_display_names_from_events(
    client: EarthRangerSource,
    events_gdf: EventGDF,
    append_category_names: AppendCategorySelectionAnnotation = "duplicates",
) -> EventsWithDisplayNamesGDF:
    client = as_backends(client)
    # Pre-bind: the `and` below short-circuits before the walrus when events-DWH
    # is disabled, and the ER-API fallback path references warehouse_client.
    warehouse_client = None
    if _dwh_events_enabled() and (warehouse_client := client.warehouse):
        # The warehouse client's get_event_type_display_names_from_events is a
        # NotImplementedError stub; resolve display names locally instead.
        from ecoscope.io.earthranger_utils import append_event_type_display_names

        events_gdf = append_event_type_display_names(  # type: ignore[assignment]
            events_gdf,
            warehouse_client.get_event_types(),
            append_category_names=append_category_names,
        )
    else:
        events_gdf = client.api.get_event_type_display_names_from_events(  # type: ignore[assignment]
            events_gdf=events_gdf,
            append_category_names=append_category_names,
        )
    return cast(EventsWithDisplayNamesGDF, events_gdf)


@dataclass
class CombinedEventsAndDetailsParams:
    client: str
    time_range: TimeRangeAnnotation
    event_type: SingleEventTypeAnnotation
    event_columns: EventColumnsAnnotation
    analysis_field: AnalysisFieldAnnotation
    analysis_field_label: AnalysisFieldLabelAnnotation
    analysis_field_unit: AnalysisFieldUnitAnnotation
    category_field: CategoryFieldAnnotation = ""
    category_field_label: CategoryFieldLabelAnnotation = ""
    event_states: EventStateAnnotation | None = None
    include_null_geometry: IncludeNullGeometryAnnotation = True
    raise_on_empty: RaiseOnEmptyAnnotation = True
    include_details: IncludeDetailsAnnotation = False
    include_updates: IncludeUpdatesAnnotation = False
    include_related_events: IncludeRelatedEventsAnnotation = False
    include_display_values: IncludeDisplayValuesAnnotation = False

    def get_events_params(self):
        return {
            "client": self.client,
            "time_range": self.time_range,
            "event_types": [self.event_type],
            "event_columns": self.event_columns,
            "event_states": self.event_states,
            "include_null_geometry": self.include_null_geometry,
            "raise_on_empty": self.raise_on_empty,
            "include_details": self.include_details,
            "include_updates": self.include_updates,
            "include_related_events": self.include_related_events,
            "include_display_values": self.include_display_values,
        }


@register()
def set_event_details_params(
    client: str,
    time_range: TimeRangeAnnotation,
    event_type: SingleEventTypeAnnotation,
    analysis_field: AnalysisFieldAnnotation,
    analysis_field_label: AnalysisFieldLabelAnnotation,
    analysis_field_unit: AnalysisFieldUnitAnnotation,
    event_columns: EventColumnsAnnotation = DefaultEventColumns,
    category_field: CategoryFieldAnnotation = "",
    category_field_label: CategoryFieldLabelAnnotation = "",
    event_states: EventStateAnnotation = None,
    include_null_geometry: IncludeNullGeometryAnnotation = True,
    raise_on_empty: RaiseOnEmptyAnnotation = True,
    include_details: IncludeDetailsAnnotation = True,
    include_updates: IncludeUpdatesAnnotation = False,
    include_related_events: IncludeRelatedEventsAnnotation = False,
    include_display_values: IncludeDisplayValuesAnnotation = False,
) -> Annotated[
    CombinedEventsAndDetailsParams,
    Field(description="Passthrough selected events settings for use in downstream tasks"),
]:
    return CombinedEventsAndDetailsParams(
        client=client,
        time_range=time_range,
        event_type=event_type,
        event_columns=event_columns,
        analysis_field=analysis_field,
        analysis_field_label=analysis_field_label,
        analysis_field_unit=analysis_field_unit,
        category_field=category_field,
        category_field_label=category_field_label,
        event_states=event_states,
        include_null_geometry=include_null_geometry,
        raise_on_empty=raise_on_empty,
        include_details=include_details,
        include_updates=include_updates,
        include_related_events=include_related_events,
        include_display_values=include_display_values,
    )


@register(tags=["io"])
def get_events_from_combined_params(
    combined_params: CombinedEventsAndDetailsParams,
) -> EventGDF | EventsWithDisplayNamesGDF | EmptyDataFrame:
    return task(get_events).validate().call(**combined_params.get_events_params())


@register()
def get_analysis_field_from_event_details(
    combined_params: CombinedEventsAndDetailsParams,
) -> str:
    return combined_params.analysis_field


@register()
def get_analysis_field_label_from_event_details(
    combined_params: CombinedEventsAndDetailsParams,
) -> str:
    return combined_params.analysis_field_label


@register()
def get_analysis_field_unit_from_event_details(
    combined_params: CombinedEventsAndDetailsParams,
) -> str:
    return combined_params.analysis_field_unit


@register()
def get_category_field_from_event_details(
    combined_params: CombinedEventsAndDetailsParams,
) -> str | None:
    return combined_params.category_field


@register()
def get_category_field_label_from_event_details(
    combined_params: CombinedEventsAndDetailsParams,
) -> str | None:
    return combined_params.category_field_label


@register()
def get_event_type_from_event_details(
    combined_params: CombinedEventsAndDetailsParams,
) -> str | None:
    return combined_params.event_type


@register(tags=["io"])
def get_choices_from_v2_event_type(
    client: EarthRangerSource,
    event_type: SingleEventTypeAnnotation,
    choice_field: Annotated[
        str | SkipJsonSchema[None],
        Field(description="The choice field to lookup values from"),
    ],
) -> dict[str, str]:
    client = as_backends(client)
    from ecoscope.io.earthranger import ERClientNotFound

    choices: dict[str, str] = {}
    try:
        choices = client.api.get_choices_from_v2_event_type(event_type, choice_field)
    except ERClientNotFound:
        pass

    return choices


@register(tags=["io"])
def get_spatial_features_group(
    client: EarthRangerSource,
    spatial_features_group_name: Annotated[str, Field(description="The name of the group to fetch")],
) -> RegionsGDF | EmptyDataFrame:
    client = as_backends(client)
    spatial_features_group = client.api.get_spatial_features_group(
        spatial_features_group_name=spatial_features_group_name,
        spatial_features_group_id=None,
        with_group_data=True,
    )
    sfg = SpatialFeaturesGroup(**spatial_features_group)  # type: ignore[arg-type]
    regions_gdf = sfg.features
    regions_gdf["metadata"] = [{"id": sfg.id, "display_name": sfg.name}] * len(regions_gdf)  # type: ignore[assignment]
    return cast(RegionsGDF, regions_gdf)


# The geometry again as Web Mercator text, and references no table reads.
_SPATIAL_FEATURE_UNUSED_COLUMNS = ["feature_geometry_webmercator", "spatialfile", "arcgis_item"]


def _feature_type_names(client: EarthRangerBackends) -> dict[str, str]:
    """The site's feature type names by id; none when the site would not list them."""
    try:
        types = client.api.get_feature_types()
        return {str(t["id"]): str(t["name"]) for t in types if t.get("id") and t.get("name")}
    except Exception as error:  # the names are a nicety: the table is still right with ids
        logger.warning("Feature type names could not be read, so feature types show as ids: %s", error)
        return {}


@register(tags=["io"])
def get_spatial_features_groups(client: EarthRangerSource) -> RegionsGDF | EmptyDataFrame:
    """Every spatial feature group on the site, one row per feature.

    Each row names its group twice: in `group_id` and `group_name`, plain columns a table
    can be filtered and grouped by, and in `metadata`, as `get_spatial_features_group`
    gives it. `feature_type` is the type's name, where EarthRanger gives the feature only
    the type's id; an id the site's feature types do not list stays as it is. EarthRanger's
    copies of the geometry and its unused file references are left out. A group that could
    not be read is logged and left out.
    """
    client = as_backends(client)
    type_names = _feature_type_names(client)
    regions: list[pd.DataFrame] = []
    with warnings.catch_warnings(record=True) as skipped:
        warnings.simplefilter("always")
        groups = client.api.get_spatial_features_groups()
    for warning in skipped:
        logger.warning("%s", warning.message)
    for group in groups:
        sfg = SpatialFeaturesGroup(**group)  # type: ignore[arg-type]
        regions_gdf = sfg.features.drop(columns=_SPATIAL_FEATURE_UNUSED_COLUMNS, errors="ignore")  # type: ignore[union-attr]
        if type_names and "feature_type" in regions_gdf.columns:
            regions_gdf["feature_type"] = regions_gdf["feature_type"].map(lambda t: type_names.get(str(t), t))
        regions_gdf["group_id"] = sfg.id
        regions_gdf["group_name"] = sfg.name
        regions_gdf["metadata"] = [{"id": sfg.id, "display_name": sfg.name}] * len(regions_gdf)  # type: ignore[assignment]
        regions.append(regions_gdf)  # type: ignore[arg-type]
    if not regions:
        return cast(EmptyDataFrame, pd.DataFrame())
    return cast(RegionsGDF, pd.concat(regions, ignore_index=True))


_FEATURE_COLUMNS = [
    "er_id",
    "name",
    "feature_type",
    ESRI_SOURCE,
    ESRI_GLOBALID,
    ESRI_EDIT_DATE,
    "attributes_json",
]


@register(tags=["io"])
def get_er_feature_group_features(
    client: EarthRangerSource,
    feature_group_name: Annotated[
        str,
        Field(
            title="Feature group",
            description="The EarthRanger feature group to read. Empty if it doesn't exist.",
        ),
    ],
) -> AnyGeoDataFrame:
    """Read the features in an EarthRanger feature group (empty if the group doesn't exist).

    Returns ``er_id``, ``name``, ``feature_type``, ``esri_source`` / ``esri_globalid`` /
    ``esri_edit_date`` (from the feature's attributes; null for features drawn in EarthRanger),
    ``attributes_json`` and the geometry in EPSG:4326.
    """
    import geopandas as gpd
    from shapely.geometry import shape

    client = as_backends(client)
    api = client.api
    matches = [g for g in api.get_feature_groups() if (g.get("name") or "").strip() == feature_group_name.strip()]
    if len(matches) > 1:
        raise ValueError(
            f"{len(matches)} EarthRanger feature groups are named {feature_group_name!r}; "
            "rename one so the sync can tell them apart."
        )
    members: list[dict] = []
    if matches:
        for collection in api.get_feature_group(matches[0]["id"]).get("features") or []:
            if isinstance(collection, dict):
                members.extend(collection.get("features") or [])

    rows, geometries = [], []
    for member in members:
        props = member.get("properties") or {}
        attrs = props.get("attributes") or {}
        rows.append(
            {
                "er_id": str(member.get("id") or props.get("pk")),
                "name": props.get("name"),
                "feature_type": props.get("feature_type"),
                ESRI_SOURCE: attrs.get(ESRI_SOURCE),
                ESRI_GLOBALID: attrs.get(ESRI_GLOBALID),
                ESRI_EDIT_DATE: attrs.get(ESRI_EDIT_DATE),
                "attributes_json": json.dumps(attrs, sort_keys=True, default=str),
            }
        )
        geometries.append(shape(member["geometry"]) if member.get("geometry") else None)
    return cast(
        AnyGeoDataFrame,
        gpd.GeoDataFrame(rows, columns=_FEATURE_COLUMNS, geometry=geometries, crs="EPSG:4326"),
    )


@register(tags=["io"])
def get_fields_from_event_type_schema(
    client: EarthRangerSource,
    event_type: SingleEventTypeAnnotation,
) -> dict[str, str]:
    client = as_backends(client)
    fields: dict[str, str] = client.api.get_fields_from_event_type_schema(event_type)
    return fields


@register(tags=["io", "no-cache"])
def download_grouped_event_attachments(
    client: EarthRangerSource,
    grouped_event_gdfs: Annotated[
        list[tuple[CompositeFilter | None, AnyDataFrame]],
        Field(
            description=(
                "A keyed iterable of (group key, dataframe) tuples as produced by "
                "`split_groups`. Each event's attachments are downloaded into a "
                "subfolder named `<key_hash>_<event_id>`, where `<key_hash>` is a "
                "short sha256 hash of the encoded group key — so the FE can match "
                "attachments to dashboard views."
            ),
        ),
        SkippedDependencyFallback(_fallback_to_empty_grouped),
    ],
    output_dir: Annotated[str, Field(description="Directory to save attachments.")],
    attachments_subdir: Annotated[
        str,
        AdvancedField(
            description="Subdirectory inside the output directory to store attachments.",
            default="attachments",
            title="Attachments Subdirectory",
        ),
    ] = "attachments",
    use_index_as_id: Annotated[
        bool,
        AdvancedField(
            description="Use the dataframe index as the event id when True.",
            default=True,
        ),
    ] = True,
    skip_download: Annotated[
        bool,
        Field(description="If True, skip downloading attachments."),
    ] = False,
) -> list[str]:
    """
    Download EarthRanger event attachments for grouped event dataframes.

    Group-aware task that fetches per-event files from EarthRanger. It takes a
    keyed iterable of `(group key, dataframe)` tuples — typically the output of
    `split_groups` — and writes each event's files to
    `output_dir/<attachments_subdir>/<key_hash>_<event_id>/<filename>`.

    A file already present at the target path is left alone: it is neither
    refetched nor rewritten.

    `<key_hash>` is a short sha256 hash of the encoded group key, computed
    by the same helper used by `persist_grouped_dfs_for_results_download`,
    so the FE can match downloaded attachments to the dashboard view they
    belong to. Groups with a `None` key (e.g. the SkippedDependencyFallback
    sentinel) or an empty dataframe are skipped.

    Args:
        client: EarthRanger API client.
        grouped_event_gdfs: Keyed iterable of `(CompositeFilter, DataFrame)`
            tuples. Each DataFrame's index or `id` column supplies event IDs.
        output_dir: Base directory where attachments are written (supports `file://`).
        attachments_subdir: Folder name under `output_dir` for attachments.
        use_index_as_id: When True, use the DataFrame index as the event ID;
            otherwise use the `id` column.
        skip_download: If True, no requests are made and an empty list is returned.

    Returns:
        A flat list of relative paths (under `output_dir`) to every saved
        attachment across all groups.
    """
    client = as_backends(client)
    from ecoscope.io.earthranger import ERClientNotFound  # type: ignore[import-untyped]

    if skip_download:
        return []
    attachments_root = f"{output_dir.rstrip('/')}/{attachments_subdir}"

    downloaded_paths: list[str] = []

    for composite_filter, event_gdf in grouped_event_gdfs:
        if composite_filter is None or event_gdf.empty:
            continue
        key_hash = _hash_grouper_key(composite_filter)

        for idx, row in tqdm(
            event_gdf.iterrows(),
            total=len(event_gdf),
            desc=f"Downloading attachments ({key_hash})",
        ):
            event_id = idx if use_index_as_id else row["id"]

            url = f"/activity/event/{event_id}/files"
            try:
                results = client.api._get(url)["results"]  # type: ignore[attr-defined]
            except ERClientNotFound:
                results = []

            if not results:
                continue

            event_dir_name = f"{key_hash}_{event_id}"
            event_dir = f"{attachments_root}/{event_dir_name}"

            for result in results:
                file_id = result["id"]
                filename = result["filename"]
                basename = Path(filename).name

                # Each event has its own folder, so a name clash here means a
                # second attachment on this event sharing a filename.
                # Shouldn't be possible due to upstream conventions, but
                # handling defensively here by skipping the duplicated write.
                if _read_path_if_file_exists(event_dir, basename) is None:
                    response = client.api._get(  # type: ignore[attr-defined]
                        f"activity/event/{event_id}/file/{file_id}/original/{filename}",
                        return_response=True,
                    )

                    _persist_bytes(response.content, event_dir, basename)

                downloaded_paths.append(f"{attachments_subdir}/{event_dir_name}/{basename}")

    return downloaded_paths


def _strip_v2_prefix(ref: str) -> str:
    path = ref.lstrip("/")
    if path.startswith("api/v2.0/"):
        return path[len("api/v2.0/") :]
    return ref


def _one_of_names(choices: list) -> dict:
    """{const: title} of a ``oneOf`` choice list. Entries that aren't ``{const, title}`` choices,
    such as the ``[false]`` EarthRanger serves for a choice list with no choices, are skipped."""
    return {
        c["const"]: c.get("title") or c["const"] for c in choices if isinstance(c, dict) and c.get("const") is not None
    }


def _choice_names(client: EarthRangerSource, any_of: list, cache: dict | None = None) -> dict:
    """{value: title} for a choice field's ``anyOf``: inline ``oneOf`` lists, and ``$ref`` choice
    lists fetched from the v2 API (once per ref when a ``cache`` is passed)."""
    enum_names: dict = {}
    for definition in any_of:
        if not isinstance(definition, dict):
            continue
        ref = definition.get("$ref")
        if not ref:
            enum_names.update(_one_of_names(definition.get("oneOf") or []))
            continue
        if cache is not None and ref in cache:
            enum_names.update(cache[ref])
            continue
        fetched: dict = {}
        try:
            # Strip v2 prefix to avoid double-prefixing in client.api._get. One attempt
            # only as a ref to a choice list the site doesn't have answers 400 every time.
            with client.api._use_v2_api():  # type: ignore[attr-defined]
                ref_schema = client.api._get(  # type: ignore[attr-defined]
                    _strip_v2_prefix(ref), params={"s_format": "oneOf"}, max_retries=1
                )
            fetched = _one_of_names(ref_schema.get("oneOf") or [])
            # Fallback to parallel enum/enumNames lists
            if not fetched:
                fetched = dict(zip(ref_schema.get("enum", []), ref_schema.get("enumNames", [])))
        except Exception:
            pass
        if cache is not None:
            cache[ref] = fetched
        enum_names.update(fetched)
    return enum_names


def _canonical_form_schema(client: EarthRangerSource, json_schema: dict, cache: dict | None = None) -> dict:
    """An EarthRanger form's JSON schema in canonical format: its properties (including those of
    ``allOf`` conditional blocks) with choice fields given ``enumNames``, and an ordered_keys
    list derived from the property order. ``cache`` shares fetched choice lists across forms."""
    properties = json_schema.get("properties", {})

    # Collect properties from allOf conditional blocks.
    for condition in json_schema.get("allOf", []):
        for key, prop in condition.get("then", {}).get("properties", {}).items():
            if key not in properties:
                properties[key] = dict(prop)

    def add_enum_names(holder: dict) -> None:
        if any_of := holder.get("anyOf"):
            if enum_names := _choice_names(client, any_of, cache):
                holder["enumNames"] = enum_names

    for prop in properties.values():
        add_enum_names(prop)  # scalar choice field
        items_def = prop.get("items", {})
        add_enum_names(items_def)  # multi-select
        # items.properties — array-of-objects (sub-forms), and multi-selects within them
        for item_prop in items_def.get("properties", {}).values():
            add_enum_names(item_prop)
            add_enum_names(item_prop.get("items", {}))

    return {
        "properties": properties,
        "ordered_keys": list(properties.keys()),
    }


def _fetch_v2_schema(client: EarthRangerSource, event_type: str) -> dict:
    """Fetch a v2 event type schema and return in canonical format.

    The canonical format uses resolved properties with enumNames and an
    ordered_keys list derived from the property order.
    """
    with client.api._use_v2_api():  # type: ignore[attr-defined]
        v2_schema = client.api._get(  # type: ignore[attr-defined]
            f"activity/eventtypes/{event_type}/schema"
        )
    return _canonical_form_schema(client, v2_schema.get("json", {}))


def _normalize_v1_schema(v1_schema: dict) -> dict:
    """Convert a v1 schema response to canonical v2 format.

    Merges definition titleMap entries into enumNames on the corresponding
    properties, and derives ordered_keys from the definition order.
    """
    properties = dict(v1_schema.get("schema", {}).get("properties", {}))
    definitions = v1_schema.get("definition", [])

    ordered_keys: list[str] = []

    def _merge_title_map(key: str, item: dict, props: dict) -> None:
        """Merge a definition item's titleMap/title into the target properties dict."""
        if key not in props:
            return
        title_map = item.get("titleMap")
        if title_map:
            enum_names = {
                entry["value"]: entry["name"]
                for entry in title_map
                if isinstance(entry, dict) and "value" in entry and "name" in entry
            }
            if enum_names:
                props[key] = {**props[key], "enumNames": enum_names}
        def_title = item.get("title")
        if def_title and "title" not in props[key]:
            props[key] = {**props[key], "title": def_title}

    def walk_definitions(items: list, props: dict) -> None:
        for item in items:
            if not isinstance(item, dict):
                continue
            key = item.get("key")
            if key:
                ordered_keys.append(key)
                _merge_title_map(key, item, props)
                # Recurse into nested items (sub-forms) with nested properties
                nested = item.get("items")
                if isinstance(nested, list) and key in props:
                    nested_props = props[key].get("items", {}).get("properties", {})
                    walk_definitions(nested, nested_props)
            else:
                # Section without key — recurse with same properties context
                nested = item.get("items")
                if isinstance(nested, list):
                    walk_definitions(nested, props)

    walk_definitions(definitions, properties)

    return {
        "properties": properties,
        "ordered_keys": ordered_keys,
    }


def _choice_title(enum_names: dict, value):
    """Map one stored choice to its title; runs per choice value, so strings take the fast path.

    Stored details aren't validated: a legacy ``{name, value}`` choice resolves by its
    ``value`` (as DAS's v2 read unwraps it), and anything else unhashable passes through.
    """
    if type(value) is str:
        return enum_names.get(value, value)
    from ecoscope.io.earthranger_utils import is_legacy_choice

    if is_legacy_choice(value):
        value = value["value"]
    try:
        return enum_names.get(value, value)
    except TypeError:
        return value


def _resolve_event_details(
    details: dict, schema: dict | None, map_to_titles: bool = True, ordered: bool = True
) -> dict:
    """Process event details using a canonical v2 schema.

    Resolves enum values via enumNames and optionally maps keys to titles.
    """
    if not details:
        return {}

    if not schema:
        return details

    properties = schema.get("properties", {})

    if ordered:
        ordered_keys = list(schema.get("ordered_keys", []))
        # Append keys from details that are not in the schema ordering
        for k in details.keys():
            if k not in ordered_keys and k != "updates":
                ordered_keys.append(k)
    else:
        ordered_keys = list(details.keys())

    def resolve(value, prop_def):
        # Details built from Arrow carry ndarrays where JSON carries lists.
        if isinstance(value, np.ndarray):
            value = value.tolist()
        enum_names = prop_def.get("enumNames") or prop_def.get("items", {}).get("enumNames")
        if isinstance(enum_names, dict) and enum_names:
            if isinstance(value, list):
                return [_choice_title(enum_names, v) for v in value]
            return _choice_title(enum_names, value)
        return value

    result = {}
    for key in ordered_keys:
        if key not in details:
            continue
        value = details[key]

        prop_def = properties.get(key, {})
        resolved_value = resolve(value, prop_def)

        # Handle nested lists of objects (sub-forms)
        if isinstance(resolved_value, list) and len(resolved_value) > 0 and isinstance(resolved_value[0], dict):
            item_props = prop_def.get("items", {}).get("properties", {})
            new_list = []
            for item in resolved_value:
                if not isinstance(item, dict):
                    new_list.append(item)
                    continue
                new_item = {}
                for ik, iv in item.items():
                    ip_def = item_props.get(ik, {})
                    ititle = ip_def.get("title", ik) if map_to_titles else ik
                    new_item[ititle] = resolve(iv, ip_def)
                new_list.append(new_item)
            resolved_value = new_list

        new_key = prop_def.get("title", key) if map_to_titles else key
        result[new_key] = resolved_value

    return result


def _event_type_schema(client: EarthRangerSource, event_type: str) -> dict:
    from ecoscope.io.earthranger import ERClientNotFound

    try:
        # Try v2 endpoint first → returns canonical format
        return _fetch_v2_schema(client, event_type)
    except ERClientNotFound:
        # Fall back to v1 endpoint → normalize to canonical format
        try:
            v1_schema = client.api._get(  # type: ignore[attr-defined]
                f"activity/events/schema/eventtype/{event_type}"
            )
            return _normalize_v1_schema(v1_schema)
        except Exception:
            return {}
    except Exception:
        return {}


@register(tags=["io"])
def process_events_details(
    df: AnyDataFrame,
    client: EarthRangerSource,
    map_to_titles: bool = True,
    ordered: bool = True,
) -> AnyDataFrame:
    """
    Extracts and processes event details for all events in the DataFrame,
    resolving enum values from the schema for each event type and mapping keys to titles.
    """
    client = as_backends(client)
    if df.empty or "event_details" not in df.columns or "event_type" not in df.columns:
        return df

    # Cache schemas to avoid repeated API calls
    schemas: dict = {}

    def get_schema(event_type):
        if event_type not in schemas:
            schemas[event_type] = _event_type_schema(client, event_type)
        return schemas[event_type]

    def process_row(row):
        details = row.get("event_details")
        if not isinstance(details, dict):
            return details

        event_type = row.get("event_type")
        if not event_type:
            return details

        schema = get_schema(event_type)
        return _resolve_event_details(details, schema, map_to_titles=map_to_titles, ordered=ordered)

    # Use apply to process each row
    df["event_details"] = df.apply(process_row, axis=1)
    return df


def _patrol_type_form_path(patrol_type: str) -> str:
    """The patrol type's form, which ``patrol_type_details`` answers, looked up by the type's
    value. v1 only: EarthRanger has no v2 patrol routes. A deactivated type answers 404 unless
    the request has ``include_inactive=true``."""
    return f"activity/patrols/types/{patrol_type}/schema"


# The site's shared leg form, which ``patrol_segment_details`` answers. EarthRanger has one, with
# the value "default". v1 only.
_SHARED_LEG_FORM_PATH = "activity/patrols/segments/types/default/schema"


def _patrol_form_schema(client: EarthRangerSource, path: str, choices: dict | None = None) -> dict:
    """A patrol form in canonical format, or {} when it cannot be read. ``choices`` shares
    fetched choice lists across forms."""
    try:
        # Legs can be from a patrol type deactivated since; the leg form ignores the flag.
        document = client.api._get(path, params={"include_inactive": "true"})  # type: ignore[attr-defined]
        return _canonical_form_schema(client, document.get("json") or {}, choices)
    except Exception:
        return {}


@register(tags=["io"])
def process_patrol_segments_details(
    df: Annotated[
        AnyDataFrame,
        Field(description="Patrol legs, as returned by `get_patrol_segments_from_patrols_df`."),
    ],
    client: EarthRangerSource,
    map_to_titles: Annotated[
        bool,
        AdvancedField(
            default=True,
            title="Show Field Titles",
            description="Replace field keys with their titles on the form. Untick to keep the keys.",
        ),
    ] = True,
    ordered: Annotated[
        bool,
        AdvancedField(
            default=True,
            title="Order As On Form",
            description="List the fields in the order of the form. Untick to keep the stored order.",
        ),
    ] = True,
) -> AnyDataFrame:
    """Show each patrol leg's details with field titles and display names instead of stored keys
    and codes. The patrol counterpart of `process_events_details`.

    EarthRanger stores a leg's patrol details as keys and codes, for example
    ``{"station": "hq", "team_members": ["a_smith"]}``. This looks each field up in the form it
    was filled in on and returns ``{"Station": "HQ", "Team members": ["Anna Smith"]}``.

    Every field in two columns is resolved:

    - ``patrol_type_details``: the answers to the leg's patrol type form.
    - ``patrol_segment_details``: the answers to the site's shared leg form.

    Keys become field titles, and choice codes become display names, including multi-selects
    and sub-forms. Numbers, yes/no answers, free text and codes the form doesn't list keep their
    stored value. Each form and each choice list is fetched once per call.

    Nothing here fails the task: details whose form can't be fetched stay as stored, and a frame
    without these columns (patrol forms not enabled on the site) is returned unchanged.

    Args:
        df: Patrol legs, as returned by `get_patrol_segments_from_patrols_df`. When
            `add_patrol_type_display_names` has already run, the patrol type is read from
            ``patrol_type__value``.
        client: The EarthRanger data source the legs came from.
        map_to_titles: Replace field keys with their titles. When False, keys are kept and only
            choice codes are resolved.
        ordered: Order fields as on the form. When False, keep the stored order.

    Returns:
        A copy of ``df`` with both columns resolved. Each keeps its type: JSON strings stay
        JSON strings and dicts stay dicts.
    """
    if df.empty or not {"patrol_type_details", "patrol_segment_details"} & set(df.columns):
        return df
    client = as_backends(client)
    type_column = "patrol_type__value" if "patrol_type__value" in df.columns else "patrol_type"

    forms: dict[str, dict] = {}
    choices: dict[str, dict] = {}

    def form(path: str) -> dict:
        if path not in forms:
            forms[path] = _patrol_form_schema(client, path, choices)
        return forms[path]

    def resolve(raw, path: str | None):
        details = raw
        if isinstance(raw, str):
            try:
                details = json.loads(raw)
            except ValueError:
                return raw
        if not details or not isinstance(details, dict) or path is None:
            return raw
        resolved = _resolve_event_details(details, form(path), map_to_titles=map_to_titles, ordered=ordered)
        return json.dumps(resolved, ensure_ascii=False, default=str) if isinstance(raw, str) else resolved

    df = df.copy()
    if "patrol_type_details" in df.columns:
        patrol_types = df[type_column] if type_column in df.columns else [None] * len(df)
        df["patrol_type_details"] = [
            resolve(raw, _patrol_type_form_path(t) if isinstance(t, str) and t else None)
            for raw, t in zip(df["patrol_type_details"], patrol_types)
        ]
    if "patrol_segment_details" in df.columns:
        df["patrol_segment_details"] = [resolve(raw, _SHARED_LEG_FORM_PATH) for raw in df["patrol_segment_details"]]
    return df
