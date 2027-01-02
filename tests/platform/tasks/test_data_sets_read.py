import json
from pathlib import Path
from typing import get_args

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
import pytest
from pydantic import Field, create_model
from wt_registry.jsonschema import jsonschema_from_task_func

from ecoscope.platform.codecs import FRAME
from ecoscope.platform.column_roles import Kind
from ecoscope.platform.column_slots import ColumnSlot
from ecoscope.platform.data_sets import DataSetSchemaError
from ecoscope.platform.tasks.data_sets import (
    BarChartTable,
    CategoryValueTable,
    DataSetTable,
    EventsTable,
    LineChartTable,
    PatrolEventsTable,
    PatrolLegsTable,
    PatrolTracksTable,
    PatrolTrajectoriesTable,
    PieChartTable,
    SpatialFeatureGroupsTable,
    SubjectDayNightTable,
    SubjectNsdTable,
    SubjectRelocationsTable,
    SubjectTrajectoriesTable,
    ValueTable,
    gather_data_sets,
    read_bar_chart_table,
    read_category_value_table,
    read_data_set_manifest,
    read_data_set_table,
    read_events_table,
    read_line_chart_table,
    read_patrol_events_table,
    read_patrol_legs_table,
    read_patrol_tracks_table,
    read_patrol_trajectories_table,
    read_pie_chart_table,
    read_spatial_feature_groups_table,
    read_subject_day_night_table,
    read_subject_nsd_table,
    read_subject_relocations_table,
    read_subject_trajectories_table,
    read_value_table,
    slots_of,
)
from ecoscope.platform.tasks.data_sets._read import _read_table
from ecoscope.platform.tasks.data_sets._sources import SlotColumns, column_slot


def typed(tables):
    """Each frame as a table named after its type."""
    return {k: {"table_type": k, "frame": v} for k, v in tables.items()}


@pytest.fixture
def data_set_root(tmp_path, patrol_events_gdf, patrol_legs_df):
    gather_data_sets(
        data_set="patrols",
        tables=typed({"patrol_events": patrol_events_gdf, "patrol_legs": patrol_legs_df}),
        root_path=str(tmp_path),
    )
    return str(tmp_path)


@pytest.fixture
def roots(data_set_root):
    return json.dumps({"patrols": data_set_root})


def ref(table_id, data_set="patrols"):
    return DataSetTable(data_set=data_set, table=table_id)


def with_slots(slots, source, columns=None):
    """`source` as the model of an input with these slots, and these columns chosen."""
    fields = {s["slot"]: (str | None, column_slot(**s)) for s in slots}
    model_columns = create_model("Columns", __base__=SlotColumns, **fields)
    model = create_model("Source", __base__=DataSetTable, columns=(model_columns, Field(default_factory=model_columns)))
    return model(data_set=source.data_set, table=source.table, columns=columns or {})


def test_read_table_returns_geodataframe_for_spatial_type(roots, patrol_events_gdf):
    gdf = read_data_set_table(data_set_roots=roots, source=ref("patrol_events"))
    assert isinstance(gdf, gpd.GeoDataFrame) and len(gdf) == len(patrol_events_gdf)


def test_read_table_accepts_file_url_root(data_set_root):
    roots = json.dumps({"patrols": Path(data_set_root).as_uri()})
    assert len(read_data_set_table(data_set_roots=roots, source=ref("patrol_legs"))) == 2


@pytest.mark.parametrize(
    "source", [DataSetTable(), DataSetTable(data_set="patrols"), DataSetTable(data_set="patrols", table="")]
)
def test_read_table_without_a_table_chosen(roots, source):
    with pytest.raises(DataSetSchemaError, match=r"^table: no table chosen$"):
        read_data_set_table(data_set_roots=roots, source=source)


def test_a_patrol_read_without_a_table_chosen_names_its_input(roots):
    with pytest.raises(DataSetSchemaError, match=r"^patrol_tracks: no table chosen$"):
        read_patrol_tracks_table(data_set_roots=roots, source=PatrolTracksTable())


def test_read_table_data_set_absent_from_roots_lists_ids(data_set_root):
    roots = json.dumps({"subjects": data_set_root, "patrols": data_set_root})
    with pytest.raises(
        DataSetSchemaError,
        match=r"^patrol_legs: no data set 'events' in ECOSCOPE_WORKFLOWS_DATA_SETS; available: patrols, subjects$",
    ):
        read_patrol_legs_table(data_set_roots=roots, source=PatrolLegsTable(data_set="events", table="patrol_legs"))


def test_read_table_takes_its_table_as_the_form_gives_it(roots):
    from wt_task import task

    df = (
        task(read_data_set_table)
        .validate()
        .call(data_set_roots=roots, source={"data_set": "patrols", "table": "patrol_legs"})
    )
    assert len(df) == 2


def test_read_table_missing_from_manifest_names_available_types(roots):
    with pytest.raises(DataSetSchemaError, match=r"patrol_tracks.*available: patrol_events, patrol_legs"):
        read_data_set_table(data_set_roots=roots, source=ref("patrol_tracks"))


def test_read_table_missing_manifest_names_type_and_root(tmp_path):
    root = str(tmp_path / "empty")
    with pytest.raises(DataSetSchemaError, match=r"^table.*no data set manifest.*empty"):
        read_data_set_table(data_set_roots=json.dumps({"patrols": root}), source=ref("patrol_legs"))


def test_read_table_rejects_non_object_roots():
    with pytest.raises(DataSetSchemaError, match="not a JSON object"):
        read_data_set_table(data_set_roots="[]", source=DataSetTable())


def test_read_table_rejects_invalid_json_roots():
    with pytest.raises(DataSetSchemaError, match="not a JSON object"):
        read_data_set_table(data_set_roots="{nope", source=DataSetTable())


@pytest.mark.parametrize("root", [None, 3, {"url": "x", "table_id": "patrol_legs"}])
def test_read_table_rejects_a_root_that_is_not_a_string(root):
    with pytest.raises(DataSetSchemaError, match="not a JSON object of data set id to results root"):
        read_data_set_table(data_set_roots=json.dumps({"patrols": root}), source=ref("patrol_legs"))


def test_read_table_wraps_an_invalid_manifest(data_set_root, roots):
    (Path(data_set_root) / "data_sets" / "manifest.json").write_text('{"data_set": "patrols"}')
    with pytest.raises(DataSetSchemaError, match=r"^table.*invalid data set manifest.*" + Path(data_set_root).name):
        read_data_set_table(data_set_roots=roots, source=ref("patrol_legs"))


def test_read_table_follows_the_manifest_path(data_set_root, roots):
    root = Path(data_set_root)
    (root / "data_sets" / "patrol_legs.arrow").rename(root / "data_sets" / "legs-v1.arrow")
    p = root / "data_sets" / "manifest.json"
    m = json.loads(p.read_text())
    m["tables"]["patrol_legs"]["path"] = "data_sets/legs-v1.arrow"
    p.write_text(json.dumps(m))
    df = read_data_set_table(data_set_roots=roots, source=ref("patrol_legs"))
    assert len(df) > 0


def test_read_table_wraps_a_missing_table_file(data_set_root, roots):
    (Path(data_set_root) / "data_sets" / "patrol_legs.arrow").unlink()
    with pytest.raises(DataSetSchemaError, match=r"^table.*no table file.*" + Path(data_set_root).name):
        read_data_set_table(data_set_roots=roots, source=ref("patrol_legs"))


def test_read_table_returns_empty_frame_for_zero_rows(tmp_path, patrol_events_gdf):
    gather_data_sets(
        data_set="p", tables=typed({"patrol_events": patrol_events_gdf.iloc[0:0]}), root_path=str(tmp_path)
    )
    roots = json.dumps({"p": str(tmp_path)})
    assert len(read_data_set_table(data_set_roots=roots, source=ref("patrol_events", "p"))) == 0


def test_manifest_lists_tables(data_set_root):
    manifest = read_data_set_manifest(data_set_root=data_set_root)
    assert manifest.data_set == "patrols" and set(manifest.tables) == {"patrol_events", "patrol_legs"}


@pytest.fixture
def two_legs_root(tmp_path, patrol_legs_df):
    gather_data_sets(
        data_set="patrols",
        tables={
            "legs_rangers": {"table_type": "patrol_legs", "frame": patrol_legs_df},
            "legs_vehicles": {"table_type": "patrol_legs", "frame": patrol_legs_df.iloc[:1]},
        },
        root_path=str(tmp_path),
    )
    return str(tmp_path)


def test_an_input_picks_its_table_by_id(two_legs_root, patrol_legs_df):
    roots = json.dumps({"patrols": two_legs_root})
    assert len(read_data_set_table(data_set_roots=roots, source=ref("legs_vehicles"))) == 1
    assert len(read_data_set_table(data_set_roots=roots, source=ref("legs_rangers"))) == len(patrol_legs_df)


def test_a_workflow_may_read_two_tables_through_two_inputs(two_legs_root):
    roots = json.dumps({"patrols": two_legs_root})
    read = {i: len(read_data_set_table(data_set_roots=roots, source=ref(i))) for i in ("legs_rangers", "legs_vehicles")}
    assert read["legs_vehicles"] == 1 and read["legs_rangers"] > 1


def test_read_refuses_a_bound_table_that_cannot_fill_a_slot(roots):
    slots = [{"slot": "leg_seconds", "kind": "number", "role": "duration", "label": "Leg time"}]
    with pytest.raises(DataSetSchemaError, match=r"legs: Leg time \(slot_unfilled\) in table patrol_events of patrols"):
        _read_table(roots, with_slots(slots, ref("patrol_events")), "legs")


def test_read_names_a_bound_table_the_data_set_does_not_have(roots):
    with pytest.raises(DataSetSchemaError, match=r"no table 'legs_vehicles'.*available: patrol_events, patrol_legs"):
        read_data_set_table(data_set_roots=roots, source=ref("legs_vehicles"))


def test_a_manifest_from_before_table_ids_still_reads(data_set_root, roots):
    """Keyed by type name, entries without table_type: each id is its type."""
    p = Path(data_set_root) / "data_sets" / "manifest.json"
    m = json.loads(p.read_text())
    for entry in m["tables"].values():
        del entry["table_type"]
    p.write_text(json.dumps(m))
    df = read_data_set_table(data_set_roots=roots, source=ref("patrol_legs"))
    assert len(df) == 2


@pytest.fixture
def generic_root(tmp_path, patrol_events_gdf, patrol_legs_df):
    """What the steps leave behind: `events` filtered only, `legs` aggregated, `sightings` cut down but spatial."""
    gather_data_sets(
        data_set="patrols",
        tables={
            "events": {"table_type": "patrol_events", "frame": patrol_events_gdf, "allow_generic": True},
            "legs": {
                "table_type": "patrol_legs",
                "frame": patrol_legs_df.groupby("patrol_type", as_index=False).size(),
                "allow_generic": True,
            },
            "sightings": {
                "table_type": "patrol_events",
                "frame": patrol_events_gdf[["event_type", "geometry"]],
                "allow_generic": True,
            },
        },
        root_path=str(tmp_path),
    )
    return str(tmp_path)


def bound(root, table_id):
    return {"data_set_roots": json.dumps({"patrols": root}), "source": ref(table_id)}


def read_bound(root, table_id, slots, name="t"):
    return _read_table(json.dumps({"patrols": root}), with_slots(slots, ref(table_id)), name)


def test_read_binds_a_table_whatever_its_type(generic_root, patrol_events_gdf):
    assert read_data_set_manifest(data_set_root=generic_root).tables["events"].table_type == "patrol_events"
    gdf = read_data_set_table(**bound(generic_root, "events"))
    assert isinstance(gdf, gpd.GeoDataFrame) and gdf.crs == "EPSG:4326"
    assert gdf["patrol_id"].tolist() == patrol_events_gdf["patrol_id"].tolist()


def test_read_binds_a_generic_table(generic_root):
    assert read_data_set_manifest(data_set_root=generic_root).tables["legs"].table_type == "table"
    df = read_data_set_table(**bound(generic_root, "legs"))
    assert not isinstance(df, gpd.GeoDataFrame)
    assert df.to_dict("list") == {"patrol_type": ["foot", "vehicle"], "size": [1, 1]}

    gdf = read_data_set_table(**bound(generic_root, "sightings"))
    assert (
        isinstance(gdf, gpd.GeoDataFrame) and gdf.crs == "EPSG:4326" and list(gdf.columns) == ["event_type", "geometry"]
    )


def test_read_refuses_a_generic_table_that_cannot_fill_a_slot(generic_root):
    slots = [{"slot": "patrol", "kind": "id", "role": "patrol_id"}]
    with pytest.raises(DataSetSchemaError, match=r"legs: Patrol \(slot_unfilled\) in table legs of patrols"):
        read_bound(generic_root, "legs", slots, "legs")


def slot(name, kind="number", **kw):
    return {"slot": name, "kind": kind, **kw}


@pytest.fixture
def ab_root(tmp_path):
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [10.0, 20.0], "value": ["x", "y"]})
    gather_data_sets(
        data_set="d",
        tables={"t": {"table_type": "table", "frame": frame, "allow_generic": True}},
        root_path=str(tmp_path),
    )
    return str(tmp_path)


def read(root, slots, columns=None):
    return _read_table(json.dumps({"d": root}), with_slots(slots, ref("t", "d"), columns), "t")


def test_read_binds_by_name_and_needs_no_table_type(generic_root):
    df = read_data_set_table(**bound(generic_root, "legs"))
    assert list(df.columns) == ["patrol_type", "size"]


def test_read_renames_each_bound_column_to_its_slot(generic_root):
    df = read_bound(generic_root, "legs", [slot("value", "number")])
    assert list(df.columns) == ["patrol_type", "value"] and df["value"].tolist() == [1, 1]


def test_read_resolves_slots_by_itself_when_no_column_is_chosen(ab_root):
    df = read(ab_root, [slot("text", "text")])
    assert df["text"].tolist() == ["x", "y"] and list(df.columns) == ["a", "b", "text"]


def test_read_uses_the_columns_chosen(ab_root):
    df = read(ab_root, [slot("number")], columns={"number": "b"})
    assert df["number"].tolist() == [10.0, 20.0] and df["a"].tolist() == [1.0, 2.0] and "b" not in df


def test_read_keeps_a_column_that_already_has_the_slot_name(ab_root):
    df = read(ab_root, [slot("value", "number")], columns={"value": "b"})
    assert df["value"].tolist() == [10.0, 20.0] and df["value_1"].tolist() == ["x", "y"]


def test_read_picks_a_free_suffix(tmp_path):
    frame = pd.DataFrame({"b": [1.0], "value": ["x"], "value_1": ["y"]})
    gather_data_sets(
        data_set="d",
        tables={"t": {"table_type": "table", "frame": frame, "allow_generic": True}},
        root_path=str(tmp_path),
    )
    df = read(str(tmp_path), [slot("value", "number")])
    assert df["value"].tolist() == [1.0] and df["value_1"].tolist() == ["y"] and df["value_2"].tolist() == ["x"]


def test_read_swaps_two_slots_without_clobbering(ab_root):
    df = read(ab_root, [slot("a"), slot("b")], columns={"a": "b", "b": "a"})
    assert df["a"].tolist() == [10.0, 20.0] and df["b"].tolist() == [1.0, 2.0]


def test_read_leaves_a_slot_bound_to_its_own_name_alone(ab_root):
    df = read(ab_root, [slot("a")], columns={"a": "a"})
    assert list(df.columns) == ["a", "b", "value"]


def test_read_fails_naming_an_unfilled_required_slot(ab_root):
    with pytest.raises(DataSetSchemaError, match=r"t: Moment \(slot_unfilled\) in table t of d"):
        read(ab_root, [slot("moment", "time")])


def test_read_lists_every_problem_one_per_line(ab_root):
    with pytest.raises(DataSetSchemaError) as e:
        read(ab_root, [slot("moment", "time"), slot("when", "time", label="When")])
    assert str(e.value).splitlines() == [
        "t: Moment (slot_unfilled) in table t of d",
        "t: When (slot_unfilled) in table t of d",
    ]


def test_read_leaves_an_unfilled_optional_slot_out(ab_root):
    df = read(ab_root, [slot("moment", "time", optional=True)])
    assert list(df.columns) == ["a", "b", "value"]


def test_read_raises_for_a_bad_choice_on_an_optional_slot(ab_root):
    with pytest.raises(DataSetSchemaError, match=r"column_missing"):
        read(ab_root, [slot("a", optional=True)], columns={"a": "nope"})


def test_read_infers_columns_when_the_manifest_has_none(ab_root):
    p = Path(ab_root) / "data_sets" / "manifest.json"
    m = json.loads(p.read_text())
    m["tables"]["t"]["columns"] = []
    p.write_text(json.dumps(m))
    df = read(ab_root, [slot("text", "text")])
    assert df["text"].tolist() == ["x", "y"] and "value" not in df


def test_read_of_a_table_without_columns_takes_the_roles_of_its_table_type(tmp_path):
    root = str(tmp_path)
    gather_data_sets(data_set="d", tables=typed({"patrol_tracks": pd.DataFrame()}), root_path=root)
    p = tmp_path / "data_sets" / "manifest.json"
    m = json.loads(p.read_text())
    del m["tables"]["patrol_tracks"]["columns"]
    p.write_text(json.dumps(m))
    source = with_slots([slot("distance", "number", role="distance")], ref("patrol_tracks", "d"))
    df = _read_table(json.dumps({"d": root}), source, "patrol_tracks")
    assert "distance" in df.columns and "dist_meters" not in df.columns


def test_read_returns_a_geodataframe_when_the_table_has_geometry(generic_root):
    gdf = read_bound(generic_root, "sightings", [slot("kind", "category")])
    assert isinstance(gdf, gpd.GeoDataFrame) and gdf["kind"].notna().all()


def test_read_keeps_the_active_geometry_when_it_is_renamed(generic_root):
    gdf = read_bound(generic_root, "sightings", [slot("shape", "geometry")])
    assert isinstance(gdf, gpd.GeoDataFrame) and gdf.geometry.name == "shape" and "geometry" not in gdf


def test_read_returns_a_dataframe_when_it_does_not(ab_root):
    assert not isinstance(read(ab_root, [slot("a")], columns={"a": "a"}), gpd.GeoDataFrame)


EVENT_TYPE = {"name": "event_type", "kind": "category", "label": "Event type", "key": "event_type", "source": "builtin"}
SUMMARIZE = {
    "task": "summarize_df",
    "params": {
        "groupby_cols": ["event_type"],
        "summary_params": [{"display_name": "n", "aggregator": "count", "column": "time"}],
    },
}


def test_an_empty_derived_table_reads_with_the_columns_of_its_steps(tmp_path, patrol_events_gdf):
    from ecoscope.platform.tasks.data_sets import derive_data_set_tables

    root = str(tmp_path)
    derived = derive_data_set_tables(
        sources={"events": {"frame": patrol_events_gdf.iloc[0:0], "columns": [EVENT_TYPE]}},
        root_path=root,
        tables=[{"table_id": "by_type", "name": "By type", "source": "events", "steps": [SUMMARIZE]}],
    )
    gather_data_sets(data_set="d", tables={}, root_path=root, derived=derived)
    df = read_category_value_table(
        data_set_roots=json.dumps({"d": root}),
        source=CategoryValueTable(data_set="d", table="by_type", columns={"category": "event_type", "value": "n"}),
    )
    assert list(df.columns) == ["category", "value"] and df.empty


def test_an_empty_table_with_steps_reads_with_the_columns_of_its_steps(tmp_path, patrol_events_gdf):
    from ecoscope.platform.tasks.data_sets import apply_processing_steps

    root = str(tmp_path)
    frame = apply_processing_steps(
        df=patrol_events_gdf.iloc[0:0], table_id="events", root_path=root, steps=[SUMMARIZE], columns=[EVENT_TYPE]
    )
    manifest = gather_data_sets(
        data_set="d",
        tables={"events": {"table_type": "patrol_events", "frame": frame, "allow_generic": True}},
        root_path=root,
    )
    entry = manifest.tables["events"]
    assert (entry.table_type, entry.rows) == ("table", 0)
    assert [(c.name, c.kind, c.key) for c in entry.columns] == [
        ("event_type", "category", "event_type"),
        ("n", "number", None),
    ]
    df = read_category_value_table(
        data_set_roots=json.dumps({"d": root}), source=CategoryValueTable(data_set="d", table="events")
    )
    assert list(df.columns) == ["category", "value"] and df.empty


def test_a_skipped_table_without_steps_is_written_with_the_columns_its_manifest_lists(tmp_path):
    from wt_task import SKIP_SENTINEL, task

    from ecoscope.platform.column_roles import BUILTIN_COLUMNS
    from ecoscope.platform.data_sets import TABLE_TYPES
    from ecoscope.platform.tasks.data_sets import apply_processing_steps

    root = str(tmp_path)
    frame = (
        task(apply_processing_steps)
        .validate()
        .call(df=SKIP_SENTINEL, table_id="legs", root_path=root, table_type="patrol_legs")
    )
    manifest = gather_data_sets(
        data_set="d",
        tables={"legs": {"table_type": "patrol_legs", "frame": frame, "allow_generic": True}},
        root_path=root,
    )
    entry = manifest.tables["legs"]
    assert (entry.table_type, entry.rows) == ("patrol_legs", 0)
    assert entry.columns == BUILTIN_COLUMNS["patrol_legs"]
    written = read_data_set_table(data_set_roots=json.dumps({"d": root}), source=ref("legs", "d"))
    assert list(written.columns) == [c.name for c in entry.columns]
    assert set(TABLE_TYPES["patrol_legs"].schema.names) <= set(written.columns)


def test_a_skipped_events_table_binds_and_reads_its_id(tmp_path):
    root = str(tmp_path)
    gather_data_sets(
        data_set="d", tables={"events": {"table_type": "patrol_events", "frame": pd.DataFrame()}}, root_path=root
    )
    source = PatrolEventsTable(data_set="d", table="events")
    out = read_patrol_events_table(data_set_roots=json.dumps({"d": root}), source=source)
    assert len(out) == 0 and {"id", "event_type", "time", "patrol_id", "geometry"} <= set(out.columns)


@pytest.fixture
def events_gdf(patrol_events_gdf):
    return patrol_events_gdf.assign(id=["e1", "e2", "e3"], event_details=[{"species": "elephant"}] * 3)


def test_an_events_read_binds_a_patrol_events_table(tmp_path, events_gdf):
    gather_data_sets(data_set="d", tables=typed({"patrol_events": events_gdf}), root_path=str(tmp_path))
    df = read_events_table(
        data_set_roots=json.dumps({"d": str(tmp_path)}), source=EventsTable(data_set="d", table="patrol_events")
    )
    assert {"geometry", "id", "event_type", "time", "patrol_id", "event_details"} <= set(df.columns)
    assert df["patrol_id"].tolist() == events_gdf["patrol_id"].tolist()


@pytest.mark.parametrize("rows", [slice(None), slice(0, 0)])
def test_an_events_read_binds_an_events_table(tmp_path, events_gdf, rows):
    frame = events_gdf.drop(columns="patrol_id").iloc[rows]
    gather_data_sets(data_set="d", tables=typed({"events": frame}), root_path=str(tmp_path))
    df = read_events_table(
        data_set_roots=json.dumps({"d": str(tmp_path)}), source=EventsTable(data_set="d", table="events")
    )
    assert len(df) == len(frame) and {"geometry", "id", "event_type", "time"} <= set(df.columns)
    assert df.geometry.name == "geometry"


def subject_relocations():
    from shapely.geometry import Point

    return gpd.GeoDataFrame(
        {
            "groupby_col": ["s1"],
            "subject_subtype": ["elephant"],
            "fixtime": pd.to_datetime(["2024-01-01"], utc=True),
        },
        geometry=[Point(0, 0)],
        crs="EPSG:4326",
    )


@pytest.mark.parametrize("table_type", ["subject_relocations", "patrol_tracks"])
def test_an_events_read_refuses_a_table_without_event_roles(tmp_path, table_type):
    frame = {"subject_relocations": subject_relocations, "patrol_tracks": patrol_tracks}[table_type]()
    gather_data_sets(data_set="d", tables=typed({table_type: frame}), root_path=str(tmp_path))
    with pytest.raises(DataSetSchemaError) as e:
        read_events_table(
            data_set_roots=json.dumps({"d": str(tmp_path)}), source=EventsTable(data_set="d", table=table_type)
        )
    problems = str(e.value).splitlines()
    assert f"events: Id (slot_unfilled) in table {table_type} of d" in problems
    assert f"events: Event type (slot_unfilled) in table {table_type} of d" in problems


def test_an_empty_column_is_resolved_as_if_none_was_chosen(tmp_path, patrol_events_gdf):
    from ecoscope.platform.tasks.data_sets import derive_data_set_tables

    root = str(tmp_path)
    derived = derive_data_set_tables(
        sources={"events": {"frame": patrol_events_gdf, "columns": [EVENT_TYPE]}},
        root_path=root,
        tables=[{"table_id": "by_type", "name": "By type", "source": "events", "steps": [SUMMARIZE]}],
    )
    gather_data_sets(data_set="d", tables={}, root_path=root, derived=derived)
    df = read_category_value_table(
        data_set_roots=json.dumps({"d": root}),
        source=CategoryValueTable(data_set="d", table="by_type", columns={"category": "", "value": "n"}),
    )
    assert list(df.columns) == ["category", "value"] and len(df) > 0


def test_a_patrol_read_names_its_input_in_slot_problems(roots):
    with pytest.raises(DataSetSchemaError) as e:
        read_patrol_tracks_table(
            data_set_roots=roots, source=PatrolTracksTable(data_set="patrols", table="patrol_legs")
        )
    assert str(e.value).splitlines()[0] == "patrol_tracks: Geometry (slot_unfilled) in table patrol_legs of patrols"


def test_a_patrol_read_fills_its_slots_from_their_defaults(roots, patrol_legs_df):
    df = read_patrol_legs_table(data_set_roots=roots, source=PatrolLegsTable(data_set="patrols", table="patrol_legs"))
    assert len(df) == len(patrol_legs_df) and {s.slot for s in slots_of(PatrolLegsTable)} <= set(df)


TRANSFORM = "ecoscope:transform"
COLUMN_SLOT = "ecoscope:column_slot"
DATA_SET_PROPERTY = {
    "default": None,
    TRANSFORM: [{"transformer": "StudioDataSetResolver", "transformer_kws": {}}],
    "title": "Data set",
    "type": "string",
}
TABLE_PROPERTY = {
    "default": None,
    TRANSFORM: [{"transformer": "StudioTableResolver", "transformer_kws": {"depends_on_relative": "data_set"}}],
    "title": "Table",
    "type": "string",
}
COLUMN_TRANSFORM = [{"transformer": "StudioColumnResolver", "transformer_kws": {"depends_on_relative": "../table"}}]


def test_the_generic_read_form_is_a_data_set_and_a_table():
    schema = jsonschema_from_task_func(read_data_set_table)
    assert schema["properties"] == {"source": {"$ref": "#/$defs/DataSetTable", "title": ""}}
    assert schema["$defs"] == {
        "DataSetTable": {
            "properties": {"data_set": DATA_SET_PROPERTY, "table": TABLE_PROPERTY},
            "title": "DataSetTable",
            "type": "object",
        }
    }


def test_the_category_value_read_form_adds_a_column_per_slot():
    schema = jsonschema_from_task_func(read_category_value_table)
    assert schema["properties"] == {"source": {"$ref": "#/$defs/CategoryValueTable", "title": ""}}
    columns = schema["$defs"]["CategoryValueTable"]["properties"]["columns"]
    if "$ref" in columns:  # pydantic >= 2.9 writes siblings of $ref in place of an allOf wrapper
        columns["allOf"] = [{"$ref": columns.pop("$ref")}]
    assert schema["$defs"] == {
        "CategoryValueColumns": {
            "properties": {
                "category": {
                    "default": None,
                    "ecoscope:column_slot": {"kind": "category", "label": "Category", "slot": "category"},
                    TRANSFORM: COLUMN_TRANSFORM,
                    "title": "Category",
                    "type": "string",
                },
                "value": {
                    "default": None,
                    "ecoscope:column_slot": {"kind": "number", "label": "Value", "slot": "value"},
                    TRANSFORM: COLUMN_TRANSFORM,
                    "title": "Value",
                    "type": "string",
                },
            },
            "title": "CategoryValueColumns",
            "type": "object",
        },
        "CategoryValueTable": {
            "properties": {
                "data_set": DATA_SET_PROPERTY,
                "table": TABLE_PROPERTY,
                "columns": {"allOf": [{"$ref": "#/$defs/CategoryValueColumns"}], "title": "Columns"},
            },
            "title": "CategoryValueTable",
            "type": "object",
        },
    }


def chart_roots(tmp_path, frame, kinds):
    columns = [{"name": name, "kind": kind, "label": name, "source": "builtin"} for name, kind in kinds.items()]
    gather_data_sets(
        data_set="d",
        tables={"t": {"table_type": "table", "frame": frame, "allow_generic": True, "columns": columns}},
        root_path=str(tmp_path),
    )
    return json.dumps({"d": str(tmp_path)})


DAY_KINDS = {"day": "time", "patrol_type": "category", "count": "number"}


def day_table():
    return pd.DataFrame(
        {
            "day": pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True),
            "patrol_type": ["foot", "car"],
            "count": [3, 5],
        }
    )


def test_a_chart_read_returns_only_its_bound_slot_columns(tmp_path):
    from shapely.geometry import Point

    frame = gpd.GeoDataFrame(
        {"patrol_type": ["foot", "car"], "count": [3, 5]}, geometry=[Point(0, 0), Point(1, 1)], crs="EPSG:4326"
    )
    kinds = {"patrol_type": "category", "count": "number", "geometry": "geometry"}
    df = read_pie_chart_table(
        data_set_roots=chart_roots(tmp_path, frame, kinds),
        source=PieChartTable(data_set="d", table="t", columns={"category": "patrol_type", "value": "count"}),
    )
    assert list(df.columns) == ["category", "value"]
    assert not isinstance(df, gpd.GeoDataFrame)


def test_a_chart_read_drops_a_table_column_named_like_an_unbound_slot(tmp_path):
    frame = pd.DataFrame({"patrol_type": ["foot", "car"], "value": ["a", "b"], "series": ["c", "d"]})
    kinds = {"patrol_type": "category", "value": "text", "series": "text"}
    df = read_bar_chart_table(
        data_set_roots=chart_roots(tmp_path, frame, kinds), source=BarChartTable(data_set="d", table="t")
    )
    assert list(df.columns) == ["category"]
    assert df["category"].tolist() == ["foot", "car"]


def test_the_line_chart_read_prefers_a_time_column_for_the_x_axis(tmp_path):
    df = read_line_chart_table(
        data_set_roots=chart_roots(tmp_path, day_table(), DAY_KINDS), source=LineChartTable(data_set="d", table="t")
    )
    assert list(df.columns) == ["category"]
    assert df["category"].tolist() == day_table()["day"].tolist()


@pytest.mark.parametrize(
    "task, model, chosen",
    [
        (read_bar_chart_table, BarChartTable, {"value": "count", "series": "patrol_type"}),
        (read_line_chart_table, LineChartTable, {"value": "count", "series": "patrol_type"}),
        (read_pie_chart_table, PieChartTable, {"value": "count"}),
    ],
)
def test_a_chart_reads_value_and_series_only_when_chosen(tmp_path, task, model, chosen):
    roots = chart_roots(tmp_path, day_table(), DAY_KINDS)
    assert list(task(data_set_roots=roots, source=model(data_set="d", table="t"))) == ["category"]
    df = task(data_set_roots=roots, source=model(data_set="d", table="t", columns=chosen))
    assert list(df.columns) == ["category", *chosen]
    assert df["value"].tolist() == [3, 5]


def test_the_value_read_keeps_the_rows_of_a_table_without_a_chosen_column(tmp_path):
    frame = pd.DataFrame({"value": [3, 5]})
    roots = chart_roots(tmp_path, frame, {"value": "number"})
    df = read_value_table(data_set_roots=roots, source=ValueTable(data_set="d", table="t"))
    assert "value" not in df.columns
    assert not df.empty
    assert len(FRAME.decode(FRAME.encode(df))) == 2


@pytest.mark.parametrize("column", ["day", "patrol_type", "count"])
def test_the_value_read_returns_the_chosen_column_of_any_kind(tmp_path, column):
    roots = chart_roots(tmp_path, day_table(), DAY_KINDS)
    df = read_value_table(data_set_roots=roots, source=ValueTable(data_set="d", table="t", columns={"value": column}))
    assert list(df.columns) == ["value"]
    assert df["value"].tolist() == day_table()[column].tolist()


def test_the_value_read_refuses_a_geometry_column(tmp_path):
    from shapely.geometry import Point

    frame = gpd.GeoDataFrame({"count": [3]}, geometry=[Point(0, 0)], crs="EPSG:4326")
    roots = chart_roots(tmp_path, frame, {"count": "number", "geometry": "geometry"})
    with pytest.raises(DataSetSchemaError, match=r"table: Column \(column_unfit\) in table t of d"):
        read_value_table(
            data_set_roots=roots, source=ValueTable(data_set="d", table="t", columns={"value": "geometry"})
        )


def test_the_value_read_form_has_one_optional_column_of_any_kind_but_geometry():
    [slot] = slots_of(ValueTable)
    assert (slot.label, slot.optional, slot.choice_only) == ("Column", True, True)
    assert set(slot.kind) == set(get_args(Kind)) - {"geometry"}


def test_the_line_chart_read_puts_a_category_column_on_the_x_axis_before_a_number(tmp_path):
    frame = pd.DataFrame({"month": ["2026-01", "2026-02"], "count": [3, 5]})
    df = read_line_chart_table(
        data_set_roots=chart_roots(tmp_path, frame, {"month": "category", "count": "number"}),
        source=LineChartTable(data_set="d", table="t"),
    )
    assert list(df.columns) == ["category"]
    assert df["category"].tolist() == ["2026-01", "2026-02"]


def test_the_bar_chart_read_prefers_a_category_column_for_the_x_axis(tmp_path):
    df = read_bar_chart_table(
        data_set_roots=chart_roots(tmp_path, day_table(), DAY_KINDS), source=BarChartTable(data_set="d", table="t")
    )
    assert list(df.columns) == ["category"]
    assert df["category"].tolist() == ["foot", "car"]


def test_the_line_chart_read_form_has_a_column_per_slot():
    schema = jsonschema_from_task_func(read_line_chart_table)
    columns = schema["$defs"]["LineChartColumns"]["properties"]
    assert [c["title"] for c in columns.values()] == ["X axis", "Value", "Series"]


COLUMNS_HELP = "Choose the columns the chart reads from the table."
X_AXIS_HELP = "The column along the bottom of the chart: a time, number or category column."
VALUE_HELP = (
    "Optional. The column the Statistic summarizes: any column for Unique count, a number column "
    "for the others. Leave empty to count rows."
)
VALUE_KINDS = ["number", "category", "multi_category", "boolean", "text", "time", "id", "other"]


@pytest.mark.parametrize(
    "task, model, descriptions",
    [
        (
            read_bar_chart_table,
            BarChartTable,
            {
                "category": X_AXIS_HELP,
                "value": VALUE_HELP,
                "series": "Optional. A category column that splits the chart into one bar per value.",
            },
        ),
        (
            read_line_chart_table,
            LineChartTable,
            {
                "category": X_AXIS_HELP,
                "value": VALUE_HELP,
                "series": "Optional. A category column that splits the chart into one line per value.",
            },
        ),
        (
            read_pie_chart_table,
            PieChartTable,
            {"category": "The category column that gives the pie its slices.", "value": VALUE_HELP},
        ),
    ],
)
def test_a_chart_read_form_explains_its_columns(task, model, descriptions):
    schema = jsonschema_from_task_func(task)
    name = model.__name__
    assert schema["$defs"][name]["properties"]["columns"]["description"] == COLUMNS_HELP
    columns = schema["$defs"][f"{name.removesuffix('Table')}Columns"]["properties"]
    assert {slot: column["description"] for slot, column in columns.items()} == descriptions
    assert {slot for slot, column in columns.items() if column[COLUMN_SLOT].get("choice_only")} == set(descriptions) - {
        "category"
    }
    assert all("description" not in column[COLUMN_SLOT] for column in columns.values())
    assert columns["value"][COLUMN_SLOT]["kind"] == VALUE_KINDS


@pytest.mark.parametrize(
    "task, model",
    [
        (read_bar_chart_table, BarChartTable),
        (read_line_chart_table, LineChartTable),
        (read_pie_chart_table, PieChartTable),
    ],
)
@pytest.mark.parametrize("column", ["day", "event_id", "count"])
def test_a_chart_reads_a_value_column_of_any_kind(tmp_path, task, model, column):
    frame = day_table().assign(event_id=["e1", "e2"])
    roots = chart_roots(tmp_path, frame, {**DAY_KINDS, "event_id": "id"})
    df = task(
        data_set_roots=roots,
        source=model(data_set="d", table="t", columns={"category": "patrol_type", "value": column}),
    )
    assert list(df.columns) == ["category", "value"]
    assert df["value"].tolist() == frame[column].tolist()


def test_a_chart_read_refuses_a_geometry_value_column(tmp_path):
    from shapely.geometry import Point

    frame = gpd.GeoDataFrame({"patrol_type": ["foot"]}, geometry=[Point(0, 0)], crs="EPSG:4326")
    roots = chart_roots(tmp_path, frame, {"patrol_type": "category", "geometry": "geometry"})
    with pytest.raises(DataSetSchemaError, match=r"Value \(column_unfit\) in table t of d"):
        read_bar_chart_table(
            data_set_roots=roots, source=BarChartTable(data_set="d", table="t", columns={"value": "geometry"})
        )


@pytest.mark.parametrize(
    "task, model",
    [
        (read_data_set_table, DataSetTable),
        (read_category_value_table, CategoryValueTable),
        (read_bar_chart_table, BarChartTable),
        (read_line_chart_table, LineChartTable),
        (read_pie_chart_table, PieChartTable),
        (read_value_table, ValueTable),
        (read_patrol_tracks_table, PatrolTracksTable),
        (read_patrol_trajectories_table, PatrolTrajectoriesTable),
        (read_events_table, EventsTable),
        (read_patrol_events_table, PatrolEventsTable),
        (read_patrol_legs_table, PatrolLegsTable),
        (read_spatial_feature_groups_table, SpatialFeatureGroupsTable),
        (read_subject_relocations_table, SubjectRelocationsTable),
        (read_subject_trajectories_table, SubjectTrajectoriesTable),
        (read_subject_day_night_table, SubjectDayNightTable),
        (read_subject_nsd_table, SubjectNsdTable),
    ],
)
def test_each_read_form_is_its_source_alone(task, model):
    schema = jsonschema_from_task_func(task)
    assert schema["properties"] == {"source": {"$ref": f"#/$defs/{model.__name__}", "title": ""}}
    source = schema["$defs"][model.__name__]["properties"]
    assert (source["data_set"], source["table"]) == (DATA_SET_PROPERTY, TABLE_PROPERTY)
    if slots_of(model):
        columns = schema["$defs"][f"{model.__name__.removesuffix('Table')}Columns"]["properties"]
        assert [c[TRANSFORM] for c in columns.values()] == [COLUMN_TRANSFORM] * len(slots_of(model))
        assert [c["title"] for c in columns.values()] == [s.label for s in slots_of(model)]


PATROL_TRACKS = [
    {"slot": "geometry", "kind": "geometry", "default": "geometry"},
    {"slot": "patrol_id", "kind": "id", "role": "patrol_id", "default": "patrol_id"},
    {"slot": "segment_start", "kind": "time", "default": "segment_start"},
    {"slot": "segment_end", "kind": "time", "default": "segment_end"},
    {"slot": "dist_meters", "kind": "number", "role": "distance", "unit": "m", "default": "dist_meters"},
    {"slot": "timespan_seconds", "kind": "number", "role": "duration", "unit": "s", "default": "timespan_seconds"},
]
EVENTS = [
    {"slot": "geometry", "kind": "geometry", "default": "geometry"},
    {"slot": "id", "kind": "id", "role": "event_id", "default": "id"},
    {"slot": "event_type", "kind": "category", "role": "event_type", "default": "event_type"},
    {"slot": "time", "kind": "time", "default": "time"},
]
WIDGET_SLOTS = {
    "bar-chart table": [
        {"slot": "category", "kind": "category", "label": "Category"},
        {"slot": "value", "kind": "number", "label": "Value"},
    ],
    "generic-table table": [],
    "patrol-encounter-rate-map patrol_tracks": PATROL_TRACKS,
    "patrol-effort-table and patrol-encounter-rate-stats patrol_tracks": PATROL_TRACKS
    + [
        {"slot": "groupby_col", "kind": "id", "default": "groupby_col", "label": "Group"},
        {"slot": "speed_kmhr", "kind": "number", "default": "speed_kmhr", "label": "Speed (km/h)"},
        {"slot": "heading", "kind": "number", "default": "heading", "label": "Heading"},
        {"slot": "junk_status", "kind": "boolean", "default": "junk_status", "label": "Junk status"},
    ],
    "event outputs events": EVENTS,
    "patrol-encounter-rate-map and patrol-encounter-rate-stats patrol_events": EVENTS
    + [{"slot": "patrol_id", "kind": "id", "role": "patrol_id", "default": "patrol_id"}],
    "patrol-effort-table and patrol-encounter-rate-stats patrol_legs": [
        {"slot": "patrol_id", "kind": "id", "role": "patrol_id", "default": "patrol_id"},
        {"slot": "patrol_segment_id", "kind": "id", "default": "patrol_segment_id"},
        {"slot": "segment_start", "kind": "time", "default": "segment_start"},
        {"slot": "segment_end", "kind": "time", "default": "segment_end"},
        {
            "slot": "leg_active_seconds",
            "kind": "number",
            "role": "duration",
            "unit": "s",
            "default": "leg_active_seconds",
        },
        {
            "slot": "patrol_elapsed_seconds",
            "kind": "number",
            "role": "duration",
            "unit": "s",
            "default": "patrol_elapsed_seconds",
        },
        {"slot": "leg_member_days", "kind": "number", "role": "duration", "default": "leg_member_days"},
    ],
    "patrol-effort-table and patrol-encounter-rate-stats spatial_feature_groups": [
        {"slot": "geometry", "kind": "geometry", "default": "geometry"},
        {"slot": "group_name", "kind": ["category", "text"], "default": "group_name", "label": "Group"},
        {"slot": "name", "kind": ["text", "category"], "default": "name"},
    ],
}


@pytest.mark.parametrize(
    "model, widget_step",
    [
        (CategoryValueTable, "bar-chart table"),
        (DataSetTable, "generic-table table"),
        (PatrolTracksTable, "patrol-encounter-rate-map patrol_tracks"),
        (PatrolTrajectoriesTable, "patrol-effort-table and patrol-encounter-rate-stats patrol_tracks"),
        (EventsTable, "event outputs events"),
        (PatrolEventsTable, "patrol-encounter-rate-map and patrol-encounter-rate-stats patrol_events"),
        (PatrolLegsTable, "patrol-effort-table and patrol-encounter-rate-stats patrol_legs"),
        (SpatialFeatureGroupsTable, "patrol-effort-table and patrol-encounter-rate-stats spatial_feature_groups"),
    ],
)
def test_slots_of_a_model_are_those_of_the_widget_steps_it_replaces(model, widget_step):
    assert slots_of(model) == [ColumnSlot.model_validate(s) for s in WIDGET_SLOTS[widget_step]]


def test_a_column_renamed_to_the_active_geometry_name_becomes_the_active_geometry():
    from shapely.geometry import Point

    from ecoscope.platform.tasks.data_sets._read import _rename_to_slots

    gdf = gpd.GeoDataFrame({"g2": gpd.GeoSeries([Point(1, 1)])}, geometry=[Point(0, 0)], crs="EPSG:4326")
    out = _rename_to_slots(gdf, {"geometry": "g2"})
    assert set(out.columns) == {"geometry", "geometry_1"} and out.geometry.name == "geometry"
    assert out.geometry.iloc[0] == Point(1, 1)


def _edit_manifest(root, edit):
    path = Path(root) / "data_sets" / "manifest.json"
    manifest = json.loads(path.read_text())
    edit(manifest["tables"])
    path.write_text(json.dumps(manifest))


def test_a_table_is_validated_against_its_manifest_entry(data_set_root, roots):
    _edit_manifest(data_set_root, lambda tables: tables["patrol_events"].update(schema_version="99"))
    with pytest.raises(DataSetSchemaError, match="patrol_events: .*schema_version mismatch"):
        read_patrol_events_table(
            data_set_roots=roots, source=PatrolEventsTable(data_set="patrols", table="patrol_events")
        )


def test_a_bound_column_the_manifest_lists_but_the_file_lacks_fails_clearly(data_set_root, roots):
    def add_ghost(tables):
        ghost = {"name": "ghost_id", "kind": "id", "role": "event_id", "label": "Ghost", "source": "builtin"}
        tables["patrol_events"]["columns"].append(ghost)

    _edit_manifest(data_set_root, add_ghost)
    source = PatrolEventsTable(data_set="patrols", table="patrol_events")
    with pytest.raises(DataSetSchemaError, match="lacks ghost_id, which its manifest lists"):
        read_patrol_events_table(data_set_roots=roots, source=source)


SUBJECT_TRAJECTORIES = {
    "groupby_col": ["s1", "s2"],
    "subject_name": ["Ann", "Bob"],
    "subject_subtype": ["elephant", "lion"],
    "segment_start": pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True),
    "segment_end": pd.to_datetime(["2024-01-01 01:00", "2024-01-02 01:00"], utc=True),
    "timespan_seconds": [3600.0, 3600.0],
    "dist_meters": [100.0, 200.0],
    "speed_kmhr": [0.1, 0.2],
    "is_night": ["true", "false"],
    "nsd": [1.0, 2.0],
}


def subject_trajectories(drop=()):
    from shapely.geometry import LineString

    data = {k: v for k, v in SUBJECT_TRAJECTORIES.items() if k not in drop}
    return gpd.GeoDataFrame(data, geometry=[LineString([(0, 0), (1, 1)])] * 2, crs="EPSG:4326")


def subject_roots(tmp_path, tables):
    gather_data_sets(data_set="subject_observations", tables=typed(tables), root_path=str(tmp_path))
    return json.dumps({"subject_observations": str(tmp_path)})


def test_subject_trajectories_read_renames_groupby_col_to_subject_id(tmp_path):
    roots = subject_roots(tmp_path, {"subject_trajectories": subject_trajectories()})
    df = read_subject_trajectories_table(
        data_set_roots=roots,
        source=SubjectTrajectoriesTable(data_set="subject_observations", table="subject_trajectories"),
    )
    assert {"subject_id", "subject_subtype", "speed_kmhr", "geometry"} <= set(df.columns)
    assert "groupby_col" not in df.columns and list(df["subject_id"]) == ["s1", "s2"]


def test_subject_relocations_read(tmp_path):
    from shapely.geometry import Point

    frame = gpd.GeoDataFrame(
        {
            "groupby_col": ["s1"],
            "subject_name": ["Ann"],
            "subject_subtype": ["elephant"],
            "fixtime": pd.to_datetime(["2024-01-01"], utc=True),
        },
        geometry=[Point(0, 0)],
        crs="EPSG:4326",
    )
    roots = subject_roots(tmp_path, {"subject_relocations": frame})
    df = read_subject_relocations_table(
        data_set_roots=roots,
        source=SubjectRelocationsTable(data_set="subject_observations", table="subject_relocations"),
    )
    assert {"subject_id", "subject_subtype", "fixtime", "subject_name", "geometry"} <= set(df.columns)


def patrol_tracks():
    from shapely.geometry import LineString

    return gpd.GeoDataFrame(
        {
            "groupby_col": ["s1"],
            "segment_start": pd.to_datetime(["2024-01-01"], utc=True),
            "segment_end": pd.to_datetime(["2024-01-01 01:00"], utc=True),
            "timespan_seconds": [1.0],
            "dist_meters": [1.0],
            "speed_kmhr": [1.0],
            "heading": [0.0],
            "junk_status": [False],
            "patrol_id": ["p1"],
            "patrol_serial_number": ["1"],
            "patrol_type": ["routine"],
            "patrol_subject_id": ["s1"],
        },
        geometry=[LineString([(0, 0), (1, 1)])],
        crs="EPSG:4326",
    )


def test_subject_reads_refuse_patrol_tracks_for_want_of_a_subject_subtype(tmp_path):
    roots = subject_roots(tmp_path, {"patrol_tracks": patrol_tracks()})
    with pytest.raises(DataSetSchemaError) as e:
        read_subject_trajectories_table(
            data_set_roots=roots,
            source=SubjectTrajectoriesTable(data_set="subject_observations", table="patrol_tracks"),
        )
    assert str(e.value).splitlines() == [
        "subject_trajectories: Subject subtype (slot_unfilled) in table patrol_tracks of subject_observations"
    ]


@pytest.mark.parametrize("with_sex", [False, True])
def test_an_absent_subject_name_binds_nothing(tmp_path, with_sex):
    frame = subject_trajectories(drop=("subject_name",))
    if with_sex:
        frame["subject_sex"] = ["female", "male"]
    roots = subject_roots(tmp_path, {"subject_trajectories": frame})
    df = read_subject_day_night_table(
        data_set_roots=roots,
        source=SubjectDayNightTable(data_set="subject_observations", table="subject_trajectories"),
    )
    assert list(df["is_night"]) == ["true", "false"]
    assert "subject_name" not in df.columns


@pytest.mark.parametrize(
    "task, model, column, label, look_alike, values",
    [
        (read_subject_day_night_table, SubjectDayNightTable, "is_night", "Is night", "subject_sex", ["female", "male"]),
        (read_subject_nsd_table, SubjectNsdTable, "nsd", "Nsd", "heading", [0.0, 90.0]),
    ],
)
def test_subject_reads_with_an_extra_slot_need_its_column(tmp_path, task, model, column, label, look_alike, values):
    # A lone column of the slot's kind must not stand in for the missing one.
    frame = subject_trajectories(drop=(column,))
    frame[look_alike] = values
    roots = subject_roots(tmp_path, {"subject_trajectories": frame})
    source = model(data_set="subject_observations", table="subject_trajectories")
    with pytest.raises(DataSetSchemaError, match=rf"subject_trajectories: {label} \(slot_unfilled\)"):
        task(data_set_roots=roots, source=source)
    roots = subject_roots(tmp_path / "ok", {"subject_trajectories": subject_trajectories()})
    assert column in task(data_set_roots=roots, source=source).columns
