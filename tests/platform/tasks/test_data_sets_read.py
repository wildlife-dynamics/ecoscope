import json
from pathlib import Path

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
import pytest
from wt_registry.jsonschema import jsonschema_from_task_func

from ecoscope.platform.data_sets import DataSetSchemaError
from ecoscope.platform.tasks.data_sets import (
    gather_data_sets,
    read_data_set_manifest,
    read_data_set_table,
)
from ecoscope.platform.tasks.data_sets._read import (
    STUDIO_COLUMNS_KEYWORD,
    STUDIO_TABLE_KEYWORD,
    TableRef,
)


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
    return TableRef(data_set=data_set, table_id=table_id)


def test_read_table_returns_geodataframe_for_spatial_type(roots, patrol_events_gdf):
    gdf = read_data_set_table(data_set_roots=roots, binding="patrol_events", table=ref("patrol_events"))
    assert isinstance(gdf, gpd.GeoDataFrame) and len(gdf) == len(patrol_events_gdf)


def test_read_table_accepts_file_url_root(data_set_root):
    roots = json.dumps({"patrols": Path(data_set_root).as_uri()})
    assert len(read_data_set_table(data_set_roots=roots, binding="patrol_legs", table=ref("patrol_legs"))) == 2


def test_read_table_without_a_table_chosen_names_the_binding(roots):
    with pytest.raises(DataSetSchemaError, match=r"^patrol_tracks: no table chosen$"):
        read_data_set_table(data_set_roots=roots, binding="patrol_tracks")


def test_read_table_data_set_absent_from_roots_lists_ids(data_set_root):
    roots = json.dumps({"subjects": data_set_root, "patrols": data_set_root})
    with pytest.raises(
        DataSetSchemaError,
        match=r"^legs: no data set 'events' bound; bound: patrols, subjects$",
    ):
        read_data_set_table(data_set_roots=roots, binding="legs", table=ref("patrol_legs", "events"))


def test_read_table_takes_its_table_as_the_form_gives_it(roots):
    from wt_task import task

    df = (
        task(read_data_set_table)
        .validate()
        .call(
            data_set_roots=roots,
            binding="legs",
            table={"data_set": "patrols", "table_id": "patrol_legs"},
        )
    )
    assert len(df) == 2


def test_read_table_missing_from_manifest_names_available_types(roots):
    with pytest.raises(
        DataSetSchemaError,
        match=r"patrol_tracks.*available: patrol_events, patrol_legs",
    ):
        read_data_set_table(data_set_roots=roots, binding="patrol_tracks", table=ref("patrol_tracks"))


def test_read_table_missing_manifest_names_type_and_root(tmp_path):
    root = str(tmp_path / "empty")
    with pytest.raises(DataSetSchemaError, match=r"patrol_legs.*no data set manifest.*empty"):
        read_data_set_table(
            data_set_roots=json.dumps({"patrols": root}),
            binding="patrol_legs",
            table=ref("patrol_legs"),
        )


def test_read_table_rejects_non_object_roots():
    with pytest.raises(DataSetSchemaError, match="not a JSON object"):
        read_data_set_table(data_set_roots="[]", binding="patrol_tracks")


def test_read_table_rejects_invalid_json_roots():
    with pytest.raises(DataSetSchemaError, match="not a JSON object"):
        read_data_set_table(data_set_roots="{nope", binding="patrol_tracks")


@pytest.mark.parametrize("root", [None, 3, {"url": "x", "table_id": "patrol_legs"}])
def test_read_table_rejects_a_root_that_is_not_a_string(root):
    with pytest.raises(DataSetSchemaError, match="not a JSON object of data set id to results root"):
        read_data_set_table(
            data_set_roots=json.dumps({"patrols": root}),
            binding="patrol_legs",
            table=ref("patrol_legs"),
        )


def test_read_table_wraps_an_invalid_manifest(data_set_root, roots):
    (Path(data_set_root) / "data_sets" / "manifest.json").write_text('{"data_set": "patrols"}')
    with pytest.raises(
        DataSetSchemaError,
        match=r"patrol_legs.*invalid data set manifest.*" + Path(data_set_root).name,
    ):
        read_data_set_table(data_set_roots=roots, binding="patrol_legs", table=ref("patrol_legs"))


def test_read_table_follows_the_manifest_path(data_set_root, roots):
    root = Path(data_set_root)
    (root / "data_sets" / "patrol_legs.arrow").rename(root / "data_sets" / "legs-v1.arrow")
    p = root / "data_sets" / "manifest.json"
    m = json.loads(p.read_text())
    m["tables"]["patrol_legs"]["path"] = "data_sets/legs-v1.arrow"
    p.write_text(json.dumps(m))
    df = read_data_set_table(data_set_roots=roots, binding="patrol_legs", table=ref("patrol_legs"))
    assert len(df) > 0


def test_read_table_wraps_a_missing_table_file(data_set_root, roots):
    (Path(data_set_root) / "data_sets" / "patrol_legs.arrow").unlink()
    with pytest.raises(
        DataSetSchemaError,
        match=r"patrol_legs.*no table file.*" + Path(data_set_root).name,
    ):
        read_data_set_table(data_set_roots=roots, binding="patrol_legs", table=ref("patrol_legs"))


def test_read_table_returns_empty_frame_for_zero_rows(tmp_path, patrol_events_gdf):
    gather_data_sets(
        data_set="p",
        tables=typed({"patrol_events": patrol_events_gdf.iloc[0:0]}),
        root_path=str(tmp_path),
    )
    roots = json.dumps({"p": str(tmp_path)})
    assert (
        len(
            read_data_set_table(
                data_set_roots=roots,
                binding="patrol_events",
                table=ref("patrol_events", "p"),
            )
        )
        == 0
    )


def test_manifest_lists_tables(data_set_root):
    manifest = read_data_set_manifest(data_set_root=data_set_root)
    assert manifest.data_set == "patrols" and set(manifest.tables) == {
        "patrol_events",
        "patrol_legs",
    }


@pytest.fixture
def two_legs_root(tmp_path, patrol_legs_df):
    gather_data_sets(
        data_set="patrols",
        tables={
            "legs_rangers": {"table_type": "patrol_legs", "frame": patrol_legs_df},
            "legs_vehicles": {
                "table_type": "patrol_legs",
                "frame": patrol_legs_df.iloc[:1],
            },
        },
        root_path=str(tmp_path),
    )
    return str(tmp_path)


def test_a_binding_picks_its_table_by_id(two_legs_root, patrol_legs_df):
    """The workflow names a binding; which table it gets is the table chosen for it."""
    roots = json.dumps({"patrols": two_legs_root})
    assert len(read_data_set_table(data_set_roots=roots, binding="patrol_legs", table=ref("legs_vehicles"))) == 1
    assert len(read_data_set_table(data_set_roots=roots, binding="patrol_legs", table=ref("legs_rangers"))) == len(
        patrol_legs_df
    )


def test_a_workflow_may_read_two_tables_through_two_bindings(two_legs_root):
    roots = json.dumps({"patrols": two_legs_root})
    read = {
        i: len(read_data_set_table(data_set_roots=roots, binding=i, table=ref(i)))
        for i in ("legs_rangers", "legs_vehicles")
    }
    assert read["legs_vehicles"] == 1 and read["legs_rangers"] > 1


def test_read_refuses_a_bound_table_that_cannot_fill_a_slot(roots):
    slots = [
        {
            "slot": "leg_seconds",
            "kind": "number",
            "role": "duration",
            "label": "Leg time",
        }
    ]
    with pytest.raises(
        DataSetSchemaError,
        match=r"legs: Leg time \(slot_unfilled\) in table patrol_events of patrols",
    ):
        read_data_set_table(
            data_set_roots=roots,
            binding="legs",
            slots=slots,
            table=ref("patrol_events"),
        )


def test_read_names_a_bound_table_the_data_set_does_not_have(roots):
    with pytest.raises(
        DataSetSchemaError,
        match=r"no table 'legs_vehicles'.*available: patrol_events, patrol_legs",
    ):
        read_data_set_table(data_set_roots=roots, binding="patrol_legs", table=ref("legs_vehicles"))


def test_a_manifest_from_before_table_ids_still_reads(data_set_root, roots):
    """Keyed by type name, entries without table_type: each id is its type."""
    p = Path(data_set_root) / "data_sets" / "manifest.json"
    m = json.loads(p.read_text())
    for entry in m["tables"].values():
        del entry["table_type"]
    p.write_text(json.dumps(m))
    df = read_data_set_table(data_set_roots=roots, binding="patrol_legs", table=ref("patrol_legs"))
    assert len(df) == 2


@pytest.fixture
def generic_root(tmp_path, patrol_events_gdf, patrol_legs_df):
    """What the steps leave behind: `events` filtered only, `legs` aggregated, `sightings` cut down but spatial."""
    gather_data_sets(
        data_set="patrols",
        tables={
            "events": {
                "table_type": "patrol_events",
                "frame": patrol_events_gdf,
                "allow_generic": True,
            },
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
    return {"data_set_roots": json.dumps({"patrols": root}), "table": ref(table_id)}


def test_read_binds_a_table_whatever_its_type(generic_root, patrol_events_gdf):
    assert read_data_set_manifest(data_set_root=generic_root).tables["events"].table_type == "patrol_events"
    gdf = read_data_set_table(**bound(generic_root, "events"), binding="table")
    assert isinstance(gdf, gpd.GeoDataFrame) and gdf.crs == "EPSG:4326"
    assert gdf["patrol_id"].tolist() == patrol_events_gdf["patrol_id"].tolist()


def test_read_binds_a_generic_table(generic_root):
    assert read_data_set_manifest(data_set_root=generic_root).tables["legs"].table_type == "table"
    df = read_data_set_table(**bound(generic_root, "legs"), binding="table")
    assert not isinstance(df, gpd.GeoDataFrame)
    assert df.to_dict("list") == {"patrol_type": ["foot", "vehicle"], "size": [1, 1]}

    gdf = read_data_set_table(**bound(generic_root, "sightings"), binding="shown")
    assert (
        isinstance(gdf, gpd.GeoDataFrame) and gdf.crs == "EPSG:4326" and list(gdf.columns) == ["event_type", "geometry"]
    )


def test_read_refuses_a_generic_table_that_cannot_fill_a_slot(generic_root):
    slots = [{"slot": "patrol", "kind": "id", "role": "patrol_id"}]
    with pytest.raises(
        DataSetSchemaError,
        match=r"legs: Patrol \(slot_unfilled\) in table legs of patrols",
    ):
        read_data_set_table(**bound(generic_root, "legs"), binding="legs", slots=slots)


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


def read(root, slots, columns=None, binding="t"):
    return read_data_set_table(
        data_set_roots=json.dumps({"d": root}),
        binding=binding,
        slots=slots,
        table=ref("t", "d"),
        columns=columns or {},
    )


def test_read_binds_by_name_and_needs_no_table_type(generic_root):
    df = read_data_set_table(**bound(generic_root, "legs"), binding="events")
    assert list(df.columns) == ["patrol_type", "size"]


def test_read_renames_each_bound_column_to_its_slot(generic_root):
    df = read_data_set_table(**bound(generic_root, "legs"), binding="legs", slots=[slot("value", "number")])
    assert list(df.columns) == ["patrol_type", "value"] and df["value"].tolist() == [
        1,
        1,
    ]


def test_read_resolves_slots_by_itself_when_no_column_is_chosen(ab_root):
    df = read_data_set_table(
        data_set_roots=json.dumps({"d": ab_root}),
        binding="t",
        slots=[slot("text", "text")],
        table=ref("t", "d"),
    )
    assert df["text"].tolist() == ["x", "y"] and list(df.columns) == ["a", "b", "text"]


def test_read_uses_the_columns_the_binding_chose(ab_root):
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
    df = read_data_set_table(
        data_set_roots=json.dumps({"d": root}),
        binding="patrol_tracks",
        table=ref("patrol_tracks", "d"),
        slots=[slot("distance", "number", role="distance")],
    )
    assert "distance" in df.columns and "dist_meters" not in df.columns


def test_read_returns_a_geodataframe_when_the_table_has_geometry(generic_root):
    gdf = read_data_set_table(
        **bound(generic_root, "sightings"),
        binding="s",
        slots=[slot("kind", "category")],
    )
    assert isinstance(gdf, gpd.GeoDataFrame) and gdf["kind"].notna().all()


def test_read_keeps_the_active_geometry_when_it_is_renamed(generic_root):
    gdf = read_data_set_table(
        **bound(generic_root, "sightings"),
        binding="s",
        slots=[slot("shape", "geometry")],
    )
    assert isinstance(gdf, gpd.GeoDataFrame) and gdf.geometry.name == "shape" and "geometry" not in gdf


def test_read_returns_a_dataframe_when_it_does_not(ab_root):
    assert not isinstance(read(ab_root, [slot("a")], columns={"a": "a"}), gpd.GeoDataFrame)


EVENT_TYPE = {
    "name": "event_type",
    "kind": "category",
    "label": "Event type",
    "key": "event_type",
    "source": "builtin",
}
SUMMARIZE = {
    "task": "summarize_df",
    "params": {
        "groupby_cols": ["event_type"],
        "summary_params": [{"display_name": "n", "aggregator": "count", "column": "time"}],
    },
}
CATEGORY_AND_VALUE = [slot("category", "category"), slot("value", "number")]


def test_an_empty_derived_table_reads_with_the_columns_of_its_steps(tmp_path, patrol_events_gdf):
    from ecoscope.platform.tasks.data_sets import derive_data_set_tables

    root = str(tmp_path)
    derived = derive_data_set_tables(
        sources={"events": {"frame": patrol_events_gdf.iloc[0:0], "columns": [EVENT_TYPE]}},
        root_path=root,
        tables=[
            {
                "table_id": "by_type",
                "name": "By type",
                "source": "events",
                "steps": [SUMMARIZE],
            }
        ],
    )
    gather_data_sets(data_set="d", tables={}, root_path=root, derived=derived)
    df = read_data_set_table(
        data_set_roots=json.dumps({"d": root}),
        binding="t",
        slots=CATEGORY_AND_VALUE,
        table=ref("by_type", "d"),
        columns={"category": "event_type", "value": "n"},
    )
    assert list(df.columns) == ["category", "value"] and df.empty


def test_an_empty_table_with_steps_reads_with_the_columns_of_its_steps(tmp_path, patrol_events_gdf):
    from ecoscope.platform.tasks.data_sets import apply_processing_steps

    root = str(tmp_path)
    frame = apply_processing_steps(
        df=patrol_events_gdf.iloc[0:0],
        table_id="events",
        root_path=root,
        steps=[SUMMARIZE],
        columns=[EVENT_TYPE],
    )
    manifest = gather_data_sets(
        data_set="d",
        tables={
            "events": {
                "table_type": "patrol_events",
                "frame": frame,
                "allow_generic": True,
            }
        },
        root_path=root,
    )
    entry = manifest.tables["events"]
    assert (entry.table_type, entry.rows) == ("table", 0)
    assert [(c.name, c.kind, c.key) for c in entry.columns] == [
        ("event_type", "category", "event_type"),
        ("n", "number", None),
    ]
    df = read_data_set_table(
        data_set_roots=json.dumps({"d": root}),
        binding="t",
        slots=CATEGORY_AND_VALUE,
        table=ref("events", "d"),
    )
    assert list(df.columns) == ["category", "value"] and df.empty


def test_a_skipped_table_without_steps_is_still_its_registered_empty_table(tmp_path):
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
    written = read_data_set_table(data_set_roots=json.dumps({"d": root}), binding="legs", table=ref("legs", "d"))
    assert list(written.columns) == TABLE_TYPES["patrol_legs"].schema.empty_table().column_names


def test_slots_is_not_in_the_form_schema():
    props = jsonschema_from_task_func(read_data_set_table)["properties"]
    assert "slots" not in props and "binding" not in props and "data_set_roots" not in props


def test_table_and_columns_are_in_the_form_schema():
    schema = jsonschema_from_task_func(read_data_set_table)
    assert schema["properties"] == {
        "table": {
            "allOf": [{"$ref": "#/$defs/TableRef"}],
            "default": None,
            "title": "Table",
            "description": "The table this input reads.",
            STUDIO_TABLE_KEYWORD: True,
        },
        "columns": {
            "additionalProperties": {"type": "string"},
            "default": {},
            "title": "Columns",
            "type": "object",
            "description": "The column chosen for a slot, by slot name.",
            STUDIO_COLUMNS_KEYWORD: True,
        },
    }
    assert (STUDIO_TABLE_KEYWORD, STUDIO_COLUMNS_KEYWORD) == (
        "ecoscope:studio_table",
        "ecoscope:studio_columns",
    )
    assert schema["$defs"]["TableRef"]["required"] == ["data_set", "table_id"]
