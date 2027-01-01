from typing import Any, ClassVar

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from ecoscope.platform.annotations import CacheableModel
from ecoscope.platform.column_roles import Kind, Role, Unit
from ecoscope.platform.column_slots import ColumnSlot

TRANSFORM_KEYWORD = "ecoscope:transform"
COLUMN_SLOT_KEYWORD = "ecoscope:column_slot"


def _transform(transformer: str, **kws: str) -> dict[str, Any]:
    return {TRANSFORM_KEYWORD: [{"transformer": transformer, "transformer_kws": kws}]}


def column_slot(
    slot: str,
    kind: Kind | list[Kind],
    *,
    role: Role | None = None,
    unit: Unit | None = None,
    default: str | None = None,
    optional: bool = False,
    choice_only: bool = False,
    label: str | None = None,
    description: str | None = None,
) -> Any:
    """The field of a columns model that holds the column chosen for one slot.

    `slot` is the field's own name. The field's title is the slot's label, its
    description is `description`, and the slot itself is kept in the field's schema,
    for `slots_of` to read back.
    """
    definition = ColumnSlot(
        slot=slot,
        kind=kind,
        role=role,
        unit=unit,
        default=default,
        optional=optional,
        choice_only=choice_only,
        label=label,
    )
    return Field(
        default=None,
        title=definition.label,
        description=description,
        json_schema_extra={
            **_transform("StudioColumnResolver", depends_on_relative="../table"),
            COLUMN_SLOT_KEYWORD: definition.model_dump(mode="json", exclude_defaults=True),
        },
    )


class SlotColumns(BaseModel, CacheableModel):
    """The column chosen for each slot of an input; one `column_slot` field per slot."""


class DataSetTable(BaseModel, CacheableModel):
    # Whether the input may be left with no table chosen: its read then gives no rows.
    OPTIONAL: ClassVar[bool] = False

    data_set: str | SkipJsonSchema[None] = Field(
        default=None, title="Data set", json_schema_extra=_transform("StudioDataSetResolver")
    )
    table: str | SkipJsonSchema[None] = Field(
        default=None, title="Table", json_schema_extra=_transform("StudioTableResolver", depends_on_relative="data_set")
    )


class CategoryValueColumns(SlotColumns):
    category: str | SkipJsonSchema[None] = column_slot("category", "category", label="Category")
    value: str | SkipJsonSchema[None] = column_slot("value", "number", label="Value")


class CategoryValueTable(DataSetTable):
    columns: CategoryValueColumns = Field(default_factory=CategoryValueColumns, title="Columns")


_CHART_COLUMNS_HELP = "Choose the columns the chart reads from the table."
_X_AXIS_HELP = "The column along the bottom of the chart: a time, number or category column."
_VALUE_HELP = (
    "Optional. The column the Statistic summarizes: any column for Unique count, a number column "
    "for the others. Leave empty to count rows."
)
# Number first: the kind the other statistics need.
_VALUE_KINDS: tuple[Kind, ...] = ("number", "category", "multi_category", "boolean", "text", "time", "id", "other")


def _value_slot() -> Any:
    return column_slot(
        "value", list(_VALUE_KINDS), optional=True, choice_only=True, label="Value", description=_VALUE_HELP
    )


def _series_slot(mark: str) -> Any:
    return column_slot(
        "series",
        "category",
        optional=True,
        choice_only=True,
        label="Series",
        description=f"Optional. A category column that splits the chart into one {mark} per value.",
    )


class BarChartColumns(SlotColumns):
    category: str | SkipJsonSchema[None] = column_slot(
        "category", ["category", "time", "number"], label="X axis", description=_X_AXIS_HELP
    )
    value: str | SkipJsonSchema[None] = _value_slot()
    series: str | SkipJsonSchema[None] = _series_slot("bar")


class BarChartTable(DataSetTable):
    columns: BarChartColumns = Field(default_factory=BarChartColumns, title="Columns", description=_CHART_COLUMNS_HELP)


class LineChartColumns(SlotColumns):
    category: str | SkipJsonSchema[None] = column_slot(
        "category", ["time", "category", "number"], label="X axis", description=_X_AXIS_HELP
    )
    value: str | SkipJsonSchema[None] = _value_slot()
    series: str | SkipJsonSchema[None] = _series_slot("line")


class LineChartTable(DataSetTable):
    columns: LineChartColumns = Field(
        default_factory=LineChartColumns, title="Columns", description=_CHART_COLUMNS_HELP
    )


class PieChartColumns(SlotColumns):
    category: str | SkipJsonSchema[None] = column_slot(
        "category", "category", label="Category", description="The category column that gives the pie its slices."
    )
    value: str | SkipJsonSchema[None] = _value_slot()


class PieChartTable(DataSetTable):
    columns: PieChartColumns = Field(default_factory=PieChartColumns, title="Columns", description=_CHART_COLUMNS_HELP)


class ValueColumns(SlotColumns):
    value: str | SkipJsonSchema[None] = column_slot(
        "value",
        list(_VALUE_KINDS),
        optional=True,
        choice_only=True,
        label="Column",
        description=(
            "Optional. The column the Statistic summarizes: any column for Unique count, a number column "
            "for the others. Not needed for Count."
        ),
    )


class ValueTable(DataSetTable):
    columns: ValueColumns = Field(
        default_factory=ValueColumns, title="Columns", description="Choose the column the value is computed from."
    )


class PatrolTracksColumns(SlotColumns):
    geometry: str | SkipJsonSchema[None] = column_slot("geometry", "geometry", default="geometry")
    patrol_id: str | SkipJsonSchema[None] = column_slot("patrol_id", "id", role="patrol_id", default="patrol_id")
    segment_start: str | SkipJsonSchema[None] = column_slot("segment_start", "time", default="segment_start")
    segment_end: str | SkipJsonSchema[None] = column_slot("segment_end", "time", default="segment_end")
    dist_meters: str | SkipJsonSchema[None] = column_slot(
        "dist_meters", "number", role="distance", unit="m", default="dist_meters"
    )
    timespan_seconds: str | SkipJsonSchema[None] = column_slot(
        "timespan_seconds", "number", role="duration", unit="s", default="timespan_seconds"
    )


class PatrolTracksTable(DataSetTable):
    columns: PatrolTracksColumns = Field(default_factory=PatrolTracksColumns, title="Columns")


class PatrolTrajectoriesColumns(PatrolTracksColumns):
    groupby_col: str | SkipJsonSchema[None] = column_slot("groupby_col", "id", default="groupby_col", label="Group")
    speed_kmhr: str | SkipJsonSchema[None] = column_slot(
        "speed_kmhr", "number", default="speed_kmhr", label="Speed (km/h)"
    )
    heading: str | SkipJsonSchema[None] = column_slot("heading", "number", default="heading", label="Heading")
    junk_status: str | SkipJsonSchema[None] = column_slot(
        "junk_status", "boolean", default="junk_status", label="Junk status"
    )


class PatrolTrajectoriesTable(DataSetTable):
    columns: PatrolTrajectoriesColumns = Field(default_factory=PatrolTrajectoriesColumns, title="Columns")


class SubjectRelocationsColumns(SlotColumns):
    geometry: str | SkipJsonSchema[None] = column_slot("geometry", "geometry", default="geometry")
    subject_id: str | SkipJsonSchema[None] = column_slot("subject_id", "id", role="subject_id", default="groupby_col")
    subject_subtype: str | SkipJsonSchema[None] = column_slot(
        "subject_subtype", "category", role="subject_subtype", default="subject_subtype"
    )
    fixtime: str | SkipJsonSchema[None] = column_slot("fixtime", "time", default="fixtime")
    subject_name: str | SkipJsonSchema[None] = column_slot(
        "subject_name", "category", role="subject_name", default="subject_name", optional=True
    )


class SubjectRelocationsTable(DataSetTable):
    columns: SubjectRelocationsColumns = Field(default_factory=SubjectRelocationsColumns, title="Columns")


class SubjectTrajectoriesColumns(SlotColumns):
    geometry: str | SkipJsonSchema[None] = column_slot("geometry", "geometry", default="geometry")
    subject_id: str | SkipJsonSchema[None] = column_slot("subject_id", "id", role="subject_id", default="groupby_col")
    subject_subtype: str | SkipJsonSchema[None] = column_slot(
        "subject_subtype", "category", role="subject_subtype", default="subject_subtype"
    )
    segment_start: str | SkipJsonSchema[None] = column_slot("segment_start", "time", default="segment_start")
    segment_end: str | SkipJsonSchema[None] = column_slot("segment_end", "time", default="segment_end")
    dist_meters: str | SkipJsonSchema[None] = column_slot(
        "dist_meters", "number", role="distance", default="dist_meters"
    )
    timespan_seconds: str | SkipJsonSchema[None] = column_slot(
        "timespan_seconds", "number", role="duration", default="timespan_seconds"
    )
    speed_kmhr: str | SkipJsonSchema[None] = column_slot("speed_kmhr", "number", default="speed_kmhr")
    subject_name: str | SkipJsonSchema[None] = column_slot(
        "subject_name", "category", role="subject_name", default="subject_name", optional=True
    )


class SubjectTrajectoriesTable(DataSetTable):
    columns: SubjectTrajectoriesColumns = Field(default_factory=SubjectTrajectoriesColumns, title="Columns")


class SubjectDayNightColumns(SubjectTrajectoriesColumns):
    is_night: str | SkipJsonSchema[None] = column_slot("is_night", "category", role="is_night", default="is_night")


class SubjectDayNightTable(DataSetTable):
    columns: SubjectDayNightColumns = Field(default_factory=SubjectDayNightColumns, title="Columns")


class SubjectNsdColumns(SubjectTrajectoriesColumns):
    nsd: str | SkipJsonSchema[None] = column_slot("nsd", "number", role="nsd", default="nsd")


class SubjectNsdTable(DataSetTable):
    columns: SubjectNsdColumns = Field(default_factory=SubjectNsdColumns, title="Columns")


class EventsColumns(SlotColumns):
    geometry: str | SkipJsonSchema[None] = column_slot("geometry", "geometry", default="geometry")
    id: str | SkipJsonSchema[None] = column_slot("id", "id", role="event_id", default="id")
    event_type: str | SkipJsonSchema[None] = column_slot(
        "event_type", "category", role="event_type", default="event_type"
    )
    time: str | SkipJsonSchema[None] = column_slot("time", "time", default="time")


class EventsTable(DataSetTable):
    columns: EventsColumns = Field(default_factory=EventsColumns, title="Columns")


class PatrolEventsColumns(EventsColumns):
    patrol_id: str | SkipJsonSchema[None] = column_slot("patrol_id", "id", role="patrol_id", default="patrol_id")


class PatrolEventsTable(DataSetTable):
    columns: PatrolEventsColumns = Field(default_factory=PatrolEventsColumns, title="Columns")


class PatrolLegsColumns(SlotColumns):
    patrol_id: str | SkipJsonSchema[None] = column_slot("patrol_id", "id", role="patrol_id", default="patrol_id")
    patrol_segment_id: str | SkipJsonSchema[None] = column_slot("patrol_segment_id", "id", default="patrol_segment_id")
    segment_start: str | SkipJsonSchema[None] = column_slot("segment_start", "time", default="segment_start")
    segment_end: str | SkipJsonSchema[None] = column_slot("segment_end", "time", default="segment_end")
    leg_active_seconds: str | SkipJsonSchema[None] = column_slot(
        "leg_active_seconds", "number", role="duration", unit="s", default="leg_active_seconds"
    )
    patrol_elapsed_seconds: str | SkipJsonSchema[None] = column_slot(
        "patrol_elapsed_seconds", "number", role="duration", unit="s", default="patrol_elapsed_seconds"
    )
    leg_member_days: str | SkipJsonSchema[None] = column_slot(
        "leg_member_days", "number", role="duration", default="leg_member_days"
    )


class PatrolLegsTable(DataSetTable):
    columns: PatrolLegsColumns = Field(default_factory=PatrolLegsColumns, title="Columns")


class SpatialFeatureGroupsColumns(SlotColumns):
    geometry: str | SkipJsonSchema[None] = column_slot("geometry", "geometry", default="geometry")
    group_name: str | SkipJsonSchema[None] = column_slot(
        "group_name",
        ["category", "text"],
        default="group_name",
        label="Group",
        description="The group each feature belongs to: a region grouping is chosen by this name.",
    )
    name: str | SkipJsonSchema[None] = column_slot(
        "name",
        ["text", "category"],
        default="name",
        label="Name",
        description="Each feature's name: the regions results are summarized by.",
    )


class SpatialFeatureGroupsTable(DataSetTable):
    # Read only to resolve spatial groupers, which a workflow may have none of.
    OPTIONAL: ClassVar[bool] = True

    columns: SpatialFeatureGroupsColumns = Field(default_factory=SpatialFeatureGroupsColumns, title="Columns")


class MapLayerColumns(SlotColumns):
    geometry: str | SkipJsonSchema[None] = column_slot("geometry", "geometry", default="geometry")
    color_by: str | SkipJsonSchema[None] = column_slot(
        "color_by",
        ["category", "text"],
        optional=True,
        choice_only=True,
        label="Colour by",
        description="Optional. A category or text column that colours the layer by its values.",
    )


class MapLayerTable(DataSetTable):
    """A table with a geometry column of any type, drawn as one layer of a map."""

    columns: MapLayerColumns = Field(default_factory=MapLayerColumns, title="Columns")


def slots_of(model: type[DataSetTable]) -> list[ColumnSlot]:
    """The column slots of an input's model, in the order of its `columns` fields."""
    if "columns" not in model.model_fields:
        return []
    columns: type[SlotColumns] = model.model_fields["columns"].annotation  # type: ignore[assignment]
    return [
        ColumnSlot.model_validate(field.json_schema_extra[COLUMN_SLOT_KEYWORD])  # type: ignore[index]
        for field in columns.model_fields.values()
    ]
