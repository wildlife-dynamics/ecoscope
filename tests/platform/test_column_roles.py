import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point

from ecoscope.platform.column_roles import (
    BUILTIN_COLUMNS,
    ColumnDescription,
    ColumnOption,
    describe_frame,
    infer_column,
)
from ecoscope.platform.column_slots import ColumnSlot, resolve_slots
from ecoscope.platform.data_sets import TABLE_TYPES


def test_infer_kinds_from_dtype():
    df = gpd.GeoDataFrame(
        {
            "n": [1.5, 2.0],
            "t": pd.to_datetime(["2026-01-01", "2026-01-02"], utc=True),
            "s": ["a", "a"],
            "b": [True, False],
            "l": [["x"], ["y"]],
            "geometry": [Point(0, 0), Point(1, 1)],
        },
        crs="EPSG:4326",
    )
    kinds = {c: infer_column(c, df[c]).kind for c in df.columns}
    assert kinds == {"n": "number", "t": "time", "s": "text", "b": "boolean", "l": "other", "geometry": "geometry"}
    assert infer_column("s", df["s"]).source == "inferred"
    assert infer_column("dist_meters", df["n"]).label == "Dist meters"


def test_a_geometry_column_is_described_as_geometry_whatever_it_holds():
    line = LineString([(0, 0), (1, 1)])
    for shapes in ([Point(0, 0)], [line], [Point(0, 0), line]):
        described = infer_column("geometry", gpd.GeoSeries(shapes, crs="EPSG:4326"))
        assert described.kind == "geometry" and "geometry_type" not in described.model_dump()


def test_a_description_and_a_slot_written_with_a_geometry_type_still_load_and_fit():
    # As manifests and compiled forms from before the geometry type was removed carry it.
    column = ColumnDescription.model_validate(
        {"name": "geometry", "kind": "geometry", "label": "Geometry", "geometry_type": "line", "source": "builtin"}
    )
    slot = ColumnSlot.model_validate({"slot": "geometry", "kind": "geometry", "geometry_type": "point"})
    assert "geometry_type" not in column.model_dump() and "geometry_type" not in slot.model_dump()
    assert resolve_slots([slot], [column], {}) == ({"geometry": "geometry"}, [])


def test_describe_frame_keeps_declared_and_infers_the_rest_in_frame_order():
    df = pd.DataFrame({"extra": [1], "Species": ["Lion"]})
    declared = [
        ColumnDescription(
            name="Species",
            kind="category",
            label="Species",
            key="species",
            source="earthranger",
            options=[ColumnOption(value="Lion", raw="lion"), ColumnOption(value="Leopard", raw="leopard")],
        ),
        ColumnDescription(name="gone", kind="text", label="Gone", source="builtin"),
    ]
    out = describe_frame(df, declared)
    assert [c.name for c in out] == ["extra", "Species"]
    assert out[0].kind == "number" and out[0].source == "inferred"
    assert out[1].source == "earthranger"
    assert [o.value for o in out[1].options] == ["Lion", "Leopard"]


def test_undeclared_choice_value_is_added_not_declared():
    df = pd.DataFrame({"Species": ["Lion", "Cheetah", None]})
    declared = [
        ColumnDescription(
            name="Species",
            kind="category",
            label="Species",
            key="species",
            source="earthranger",
            options=[ColumnOption(value="Lion", raw="lion")],
        )
    ]
    options = describe_frame(df, declared)[0].options
    assert [(o.value, o.declared) for o in options] == [("Lion", True), ("Cheetah", False)]


def test_declared_number_that_holds_text_is_described_by_inference_keeping_label_and_key():
    df = pd.DataFrame({"Number of Animals": ["3", "unknown"]})
    declared = [
        ColumnDescription(
            name="Number of Animals",
            kind="number",
            label="Number of Animals",
            key="number_of_animals",
            source="earthranger",
        )
    ]
    out = describe_frame(df, declared)[0]
    assert (out.kind, out.source, out.label, out.key) == ("text", "inferred", "Number of Animals", "number_of_animals")


def test_empty_frame_keeps_declared_descriptions():
    df = pd.DataFrame({"Species": pd.Series([], dtype=object)})
    declared = [
        ColumnDescription(
            name="Species",
            kind="category",
            label="Species",
            source="earthranger",
            options=[ColumnOption(value="Lion", raw="lion")],
        )
    ]
    assert describe_frame(df, declared)[0].kind == "category"


def test_all_null_declared_number_keeps_its_declaration():
    df = pd.DataFrame({"Number of Animals": [None, None]})
    declared = [
        ColumnDescription(name="Number of Animals", kind="number", label="Number of Animals", source="earthranger")
    ]
    out = describe_frame(df, declared)[0]
    assert (out.kind, out.source) == ("number", "earthranger")


def test_declared_category_with_list_cells_keeps_declared_options():
    df = pd.DataFrame({"Species": [["Lion"], None]})
    declared = [
        ColumnDescription(
            name="Species",
            kind="category",
            label="Species",
            source="earthranger",
            options=[ColumnOption(value="Lion", raw="lion")],
        )
    ]
    out = describe_frame(df, declared)[0]
    assert [(o.value, o.declared) for o in out.options] == [("Lion", True)]


def _by_name(table_type):
    return {c.name: c for c in BUILTIN_COLUMNS[table_type]}


def test_every_table_type_has_declarations_covering_its_registered_fields():
    assert set(BUILTIN_COLUMNS) == set(TABLE_TYPES)
    for name, table_type in TABLE_TYPES.items():
        assert set(table_type.schema.names) <= set(_by_name(name)), name


def test_builtin_roles_and_units():
    tracks, events, legs = _by_name("patrol_tracks"), _by_name("patrol_events"), _by_name("patrol_legs")
    assert (tracks["dist_meters"].role, tracks["dist_meters"].unit) == ("distance", "m")
    assert (tracks["timespan_seconds"].role, tracks["timespan_seconds"].unit) == ("duration", "s")
    assert tracks["geometry"].kind == "geometry"
    assert tracks["patrol_type"].role == "patrol_type" and tracks["patrol_type__value"].kind == "category"
    assert (events["id"].kind, events["id"].role) == ("id", "event_id")
    assert events["event_type"].role == "event_type"
    assert (legs["patrol_subject"].kind, legs["patrol_subject"].role) == ("category", None)
    assert (legs["leg_member_days"].role, legs["leg_member_days"].unit) == ("duration", "d")
    assert _by_name("spatial_feature_groups")["metadata"].kind == "other"
    assert _by_name("spatial_feature_groups")["group_name"].kind == "category"
    assert _by_name("spatial_feature_groups")["group_id"].kind == "id"
    assert all(c.source == "builtin" for cols in BUILTIN_COLUMNS.values() for c in cols)


def test_junk_status_is_a_boolean_that_fits_its_slot():
    df = pd.DataFrame({"junk_status": [True, False, True]})
    out = describe_frame(df, BUILTIN_COLUMNS["patrol_tracks"])
    assert (out[0].kind, out[0].source, out[0].options) == ("boolean", "builtin", None)
    slot = ColumnSlot(slot="junk_status", kind="boolean", default="junk_status")
    assert resolve_slots([slot], out, {}) == ({"junk_status": "junk_status"}, [])


def test_describe_frame_names_a_non_string_column():
    out = describe_frame(pd.DataFrame({0: [1]}), [])
    assert [(d.name, d.kind, d.label) for d in out] == [("0", "number", "0")]


def test_text_of_only_uuids_infers_as_id():
    uuids = pd.Series(["d1b97267-f713-45be-8587-32e6b5996c82", None, "EF343E5D-F6C7-4867-AB33-2B2933B3BCE5"])
    assert infer_column("u", uuids).kind == "id"
    assert infer_column("u", pd.Series(["d1b97267-f713-45be-8587-32e6b5996c82", "eco_1"])).kind == "text"
    assert infer_column("u", pd.Series([None, None], dtype=object)).kind == "text"
    assert infer_column("u", pd.Series(["d1b97267-f713-45be-8587-32e6b5996c82", 3])).kind == "other"
    assert infer_column("u", pd.Series(["d1b97267-f713-45be-8587-32e6b5996c82", ["x"]])).kind == "other"


def test_category_options_from_data_are_sorted_after_the_declared_ones():
    declared = [
        ColumnDescription(name="c", kind="category", label="c", source="builtin", options=[ColumnOption(value="z")])
    ]
    out = describe_frame(pd.DataFrame({"c": ["b", "z", "A", "c"]}), declared)[0]
    assert [(o.value, o.declared) for o in out.options] == [("z", True), ("A", False), ("b", False), ("c", False)]


def test_type_and_subject_columns_are_declared_on_every_patrol_table():
    for table_type in ("patrol_tracks", "patrol_events", "patrol_legs"):
        cols = _by_name(table_type)
        assert (cols["patrol_type"].label, cols["patrol_type"].role) == ("Patrol type", "patrol_type")
        assert (cols["patrol_type__value"].label, cols["patrol_type__value"].kind) == ("Patrol Type ID", "category")
        assert (cols["patrol_subject"].label, cols["patrol_subject"].kind) == ("Patrol subject", "category")
        subject_id = cols["patrol_subject_id"]
        assert (subject_id.label, subject_id.kind, subject_id.role) == ("Patrol Subject ID", "id", "subject_id")
        assert cols["patrol_segment_id"].kind == "id" and cols["patrol_serial_number"].kind == "id"
    for table_type in ("patrol_events", "events"):
        cols = _by_name(table_type)
        assert (cols["event_type"].label, cols["event_type"].role) == ("Event type", "event_type")
        assert (cols["event_type__value"].label, cols["event_type__value"].kind) == ("Event Type ID", "category")
        assert cols["serial_number"].kind == "id" and cols["id"].kind == "id"
        assert cols["state"].kind == "category" and cols["event_category"].kind == "category"
    tracks = _by_name("patrol_tracks")
    assert tracks["patrol_status"].kind == "category"
    assert tracks["subject_id"].kind == "id" and tracks["groupby_col"].kind == "id"


def test_one_subject_id_role_per_table():
    for table_type, cols in BUILTIN_COLUMNS.items():
        assert len([c for c in cols if c.role == "subject_id"]) <= 1, table_type


def test_event_tables_declare_times_priority_and_category_ids():
    for table_type in ("patrol_events", "events"):
        cols = _by_name(table_type)
        assert (cols["time"].label, cols["time"].kind) == ("Event time", "time")
        assert (cols["created_at"].label, cols["updated_at"].label) == ("Created at", "Updated at")
        assert cols["created_at"].kind == cols["updated_at"].kind == "time"
        assert (cols["priority"].kind, cols["priority"].options) == ("category", None)
        assert (cols["priority_label"].label, cols["priority_label"].kind) == ("Priority label", "category")
        assert "priority__value" not in cols
        assert (cols["event_category__value"].label, cols["event_category__value"].kind) == (
            "Event Category ID",
            "category",
        )


def test_whole_number_options_are_written_as_earthranger_writes_them():
    df = pd.DataFrame({"priority": [100, None, 300.0]})
    out = describe_frame(df, BUILTIN_COLUMNS["events"])
    priority = next(c for c in out if c.name == "priority")
    assert [o.value for o in priority.options] == ["100", "300"]


def test_subject_tables_declare_subject_identity_columns():
    for table_type in ("subject_relocations", "subject_trajectories"):
        by_name = {c.name: c for c in BUILTIN_COLUMNS[table_type]}
        assert by_name["groupby_col"].role == "subject_id"
        assert by_name["subject_subtype"].role == "subject_subtype"
        assert by_name["subject_subtype"].kind == "category"
        assert by_name["subject_name"].kind == "category"
        assert by_name["subject_name"].role == "subject_name"
    traj = {c.name: c for c in BUILTIN_COLUMNS["subject_trajectories"]}
    assert (traj["dist_meters"].role, traj["dist_meters"].unit) == ("distance", "m")
    assert (traj["timespan_seconds"].role, traj["timespan_seconds"].unit) == ("duration", "s")
    assert (traj["nsd"].role, traj["is_night"].role) == ("nsd", "is_night")
