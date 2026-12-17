import json

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
import pytest

from ecoscope.platform.data_sets import (
    TABLE_TYPES,
    DataSetManifest,
    DataSetSchemaError,
    read_table,
    table_filename,
    table_to_frame,
)
from ecoscope.platform.tasks.data_sets import apply_processing_steps, gather_data_sets


def typed(tables):
    """Each frame as a table named after its type."""
    return {k: {"table_type": k, "frame": v} for k, v in tables.items()}


def test_gather_writes_every_table_and_manifest(tmp_path, patrol_events_gdf, patrol_legs_df):
    manifest = gather_data_sets(
        data_set="patrols",
        tables=typed({"patrol_events": patrol_events_gdf, "patrol_legs": patrol_legs_df}),
        root_path=str(tmp_path),
    )
    assert set(manifest.tables) == {"patrol_events", "patrol_legs"}
    assert manifest.tables["patrol_legs"].rows == 2 and manifest.tables["patrol_legs"].schema_version == "1"
    assert manifest.tables["patrol_legs"].path == "data_sets/patrol_legs.arrow"
    assert (tmp_path / "data_sets" / "patrol_events.arrow").exists()
    assert DataSetManifest.model_validate_json((tmp_path / "data_sets" / "manifest.json").read_text()) == manifest


def test_gather_writes_an_empty_table(tmp_path, patrol_events_gdf):
    manifest = gather_data_sets(
        data_set="patrols", tables=typed({"patrol_events": patrol_events_gdf.iloc[0:0]}), root_path=str(tmp_path)
    )
    assert manifest.tables["patrol_events"].rows == 0


def test_gather_rejects_unknown_table_type(tmp_path, patrol_legs_df):
    with pytest.raises(DataSetSchemaError, match="unknown table type 'legs'"):
        gather_data_sets(data_set="p", tables=typed({"legs": patrol_legs_df}), root_path=str(tmp_path))
    assert not (tmp_path / "data_sets").exists()


def test_gather_rejects_unsupported_scheme_before_writing(patrol_legs_df):
    with pytest.raises(ValueError):
        gather_data_sets(data_set="p", tables=typed({"patrol_legs": patrol_legs_df}), root_path="s3://bucket/run")


def test_gather_is_discoverable_by_the_registry():
    from wt_registry import get_registry

    assert any(e.function_name == "gather_data_sets" for e in get_registry().values())


def test_gather_validates_every_table_before_writing_any(tmp_path, patrol_legs_df):
    with pytest.raises(DataSetSchemaError):
        gather_data_sets(
            data_set="p",
            tables=typed({"patrol_legs": patrol_legs_df, "patrol_events": pd.DataFrame({"x": [1]})}),
            root_path=str(tmp_path),
        )
    assert not list(tmp_path.glob("data_sets/*.arrow"))


def test_gather_writes_a_columnless_empty_spatial_frame_with_crs(tmp_path):
    gather_data_sets(data_set="p", tables=typed({"patrol_events": pd.DataFrame()}), root_path=str(tmp_path))
    frame = table_to_frame(read_table(str(tmp_path), table_filename("patrol_events")), "patrol_events")
    assert len(frame) == 0 and frame.crs == "EPSG:4326"


def test_gather_writes_a_columnless_empty_frame_from_the_registry_schema(tmp_path):
    manifest = gather_data_sets(data_set="p", tables=typed({"patrol_legs": pd.DataFrame()}), root_path=str(tmp_path))
    assert manifest.tables["patrol_legs"].rows == 0
    assert (tmp_path / "data_sets" / "patrol_legs.arrow").exists()
    frame = table_to_frame(read_table(str(tmp_path), table_filename("patrol_legs")), "patrol_legs")
    assert len(frame) == 0
    assert set(TABLE_TYPES["patrol_legs"].schema.names) <= set(frame.columns)


def test_gather_writes_a_skipped_step_as_an_empty_table(tmp_path, patrol_legs_df):
    from wt_task import SKIP_SENTINEL, task

    manifest = (
        task(gather_data_sets)
        .validate()
        .call(
            data_set="patrols",
            tables=typed({"patrol_events": SKIP_SENTINEL, "patrol_legs": patrol_legs_df}),
            root_path=str(tmp_path),
        )
    )
    assert manifest.tables["patrol_events"].rows == 0
    assert manifest.tables["patrol_legs"].rows == 2
    frame = table_to_frame(read_table(str(tmp_path), table_filename("patrol_events")), "patrol_events")
    assert len(frame) == 0
    assert set(TABLE_TYPES["patrol_events"].schema.names) <= set(frame.columns)
    assert frame.crs == "EPSG:4326"
    legs = table_to_frame(read_table(str(tmp_path), table_filename("patrol_legs")), "patrol_legs")
    assert legs["patrol_id"].tolist() == patrol_legs_df["patrol_id"].tolist()


def test_two_tables_of_one_type_are_kept_apart_by_id(tmp_path, patrol_legs_df):
    manifest = gather_data_sets(
        data_set="patrols",
        tables={
            "legs_rangers": {"table_type": "patrol_legs", "frame": patrol_legs_df},
            "legs_vehicles": {"table_type": "patrol_legs", "frame": patrol_legs_df.iloc[:1]},
        },
        root_path=str(tmp_path),
    )
    assert {i: (t.table_type, t.path, t.rows) for i, t in manifest.tables.items()} == {
        "legs_rangers": ("patrol_legs", "data_sets/legs_rangers.arrow", len(patrol_legs_df)),
        "legs_vehicles": ("patrol_legs", "data_sets/legs_vehicles.arrow", 1),
    }
    assert sorted(f.name for f in tmp_path.glob("data_sets/*.arrow")) == [
        "legs_rangers.arrow",
        "legs_vehicles.arrow",
    ]


@pytest.mark.parametrize("table_id", ["Legs", "legs/other", "../legs", ""])
def test_gather_refuses_a_table_id_that_is_not_a_plain_name(tmp_path, patrol_legs_df, table_id):
    with pytest.raises(DataSetSchemaError, match="table id"):
        gather_data_sets(
            data_set="p",
            tables={table_id: {"table_type": "patrol_legs", "frame": patrol_legs_df}},
            root_path=str(tmp_path),
        )
    assert not list(tmp_path.glob("data_sets/*"))


def test_gather_writes_generic_when_allowed_and_schema_mismatches(tmp_path, patrol_events_gdf, patrol_legs_df):
    counts = patrol_legs_df.groupby("patrol_type", as_index=False).size()
    manifest = gather_data_sets(
        data_set="patrols",
        tables={
            "events": {
                "table_type": "patrol_events",
                "frame": patrol_events_gdf.drop(columns="patrol_id").assign(details=[{"a": 1}, [1, 2], None]),
                "allow_generic": True,
            },
            "legs": {"table_type": "patrol_legs", "frame": counts, "allow_generic": True},
        },
        root_path=str(tmp_path),
    )
    assert {i: (t.table_type, t.schema_version, t.path, t.rows) for i, t in manifest.tables.items()} == {
        "events": ("table", TABLE_TYPES["table"].schema_version, "data_sets/events.arrow", 3),
        "legs": ("table", TABLE_TYPES["table"].schema_version, "data_sets/legs.arrow", 2),
    }
    assert DataSetManifest.model_validate_json((tmp_path / "data_sets" / "manifest.json").read_text()) == manifest

    legs = table_to_frame(read_table(str(tmp_path), "data_sets/legs.arrow"), "table")
    assert type(legs) is pd.DataFrame
    pd.testing.assert_frame_equal(legs, counts)

    events = table_to_frame(read_table(str(tmp_path), "data_sets/events.arrow"), "table")
    assert isinstance(events, gpd.GeoDataFrame) and events.crs == "EPSG:4326"
    assert events.geometry.equals(patrol_events_gdf.geometry.reset_index(drop=True))
    assert events["details"].tolist() == [{"a": 1}, [1, 2], None]


def test_gather_still_fails_on_mismatch_without_allow_generic(tmp_path, patrol_legs_df):
    counts = patrol_legs_df.groupby("patrol_type", as_index=False).size()
    for entry in (
        {"table_type": "patrol_legs", "frame": counts},
        {"table_type": "patrol_legs", "frame": counts, "allow_generic": False},
    ):
        with pytest.raises(DataSetSchemaError, match="patrol_legs.*failed validation; missing fields"):
            gather_data_sets(data_set="p", tables={"legs": entry}, root_path=str(tmp_path))
    assert not list(tmp_path.glob("data_sets/*"))


def test_gather_keeps_declared_type_when_schema_matches_with_allow_generic(tmp_path, patrol_events_gdf, patrol_legs_df):
    manifest = gather_data_sets(
        data_set="patrols",
        tables={
            "events": {"table_type": "patrol_events", "frame": patrol_events_gdf, "allow_generic": True},
            "legs": {"table_type": "patrol_legs", "frame": patrol_legs_df.iloc[0:0], "allow_generic": True},
            "tracks": {"table_type": "patrol_tracks", "frame": pd.DataFrame(), "allow_generic": True},
        },
        root_path=str(tmp_path),
    )
    assert {i: t.table_type for i, t in manifest.tables.items()} == {
        "events": "patrol_events",
        "legs": "patrol_legs",
        "tracks": "patrol_tracks",
    }


def test_gather_reports_the_declared_type_when_a_frame_cannot_be_stored_at_all(tmp_path, patrol_legs_df):
    frame = patrol_legs_df.assign(odd=[object(), object()])
    with pytest.raises(DataSetSchemaError, match="patrol_legs: cannot"):
        gather_data_sets(
            data_set="p",
            tables={"legs": {"table_type": "patrol_legs", "frame": frame, "allow_generic": True}},
            root_path=str(tmp_path),
        )


def test_gather_accepts_a_table_declared_generic(tmp_path, patrol_legs_df):
    manifest = gather_data_sets(
        data_set="p",
        tables={
            "anything": {"table_type": "table", "frame": patrol_legs_df},
            "nothing": typed({"table": pd.DataFrame()})["table"],
        },
        root_path=str(tmp_path),
    )
    assert {i: (t.table_type, t.rows) for i, t in manifest.tables.items()} == {
        "anything": ("table", 2),
        "nothing": ("table", 0),
    }
    nothing = table_to_frame(read_table(str(tmp_path), "data_sets/nothing.arrow"), "table")
    assert nothing.empty and len(nothing.columns) == 0


def test_gather_takes_processed_frames_through_task_validation(tmp_path, patrol_events_gdf, patrol_legs_df):
    from wt_task import SKIP_SENTINEL, task

    from ecoscope.platform.tasks.data_sets import apply_processing_steps

    def processed(table_id, df, *steps):
        return (
            task(apply_processing_steps)
            .validate()
            .call(df=df, table_id=table_id, root_path=str(tmp_path), steps=list(steps))
        )

    aggregate = {
        "task": "summarize_df",
        "params": {
            "groupby_cols": ["patrol_type"],
            "summary_params": [{"display_name": "legs", "aggregator": "count", "column": "patrol_id"}],
        },
    }
    frames = {
        "events": processed(
            "events",
            patrol_events_gdf,
            {"task": "filter_df", "params": {"column_name": "event_type", "op": "ne", "value": "snare"}},
        ),
        "legs": processed("legs", patrol_legs_df, aggregate),
        "tracks": processed("tracks", SKIP_SENTINEL, aggregate),
    }
    types = {"events": "patrol_events", "legs": "patrol_legs", "tracks": "patrol_tracks"}
    manifest = (
        task(gather_data_sets)
        .validate()
        .call(
            data_set="patrols",
            tables={i: {"table_type": types[i], "frame": frames[i], "allow_generic": True} for i in types},
            root_path=str(tmp_path),
        )
    )
    assert {i: (t.table_type, t.rows) for i, t in manifest.tables.items()} == {
        "events": ("patrol_events", 2),
        "legs": ("table", 2),
        "tracks": ("patrol_tracks", 0),
    }
    assert sorted(p.name for p in tmp_path.glob("data_sets/preview/*.json")) == [
        "events.json",
        "legs.json",
        "tracks.json",
    ]
    legs = table_to_frame(read_table(str(tmp_path), "data_sets/legs.arrow"), "table")
    assert legs.to_dict("records") == [{"patrol_type": "foot", "legs": 1.0}, {"patrol_type": "vehicle", "legs": 1.0}]


def test_manifest_lists_each_tables_columns(tmp_path):
    frame = pd.DataFrame({"Species": ["Lion"], "events": [3]})
    species = {
        "name": "Species",
        "kind": "category",
        "label": "Species",
        "key": "species",
        "source": "earthranger",
        "options": [{"value": "Lion", "raw": "lion"}],
    }
    manifest = gather_data_sets(
        data_set="patrols",
        root_path=str(tmp_path),
        tables={"events": {"table_type": "patrol_events", "frame": frame, "allow_generic": True, "columns": [species]}},
    )
    columns = {c.name: c for c in manifest.tables["events"].columns}
    assert columns["Species"].kind == "category" and columns["Species"].key == "species"
    assert (columns["events"].kind, columns["events"].source) == ("number", "inferred")
    assert manifest.tables["events"].table_type == "table"


def test_table_without_declared_columns_uses_builtin_roles(tmp_path, patrol_legs_df):
    manifest = gather_data_sets(
        data_set="patrols",
        root_path=str(tmp_path),
        tables={"legs": {"table_type": "patrol_legs", "frame": patrol_legs_df}},
    )
    by = {c.name: c for c in manifest.tables["legs"].columns}
    assert (by["patrol_subject"].kind, by["patrol_subject"].role) == ("category", None)


def test_skipped_table_lists_the_builtin_columns(tmp_path):
    manifest = gather_data_sets(
        data_set="patrols",
        root_path=str(tmp_path),
        tables={"legs": {"table_type": "patrol_legs", "frame": pd.DataFrame()}},
    )
    assert {c.name for c in manifest.tables["legs"].columns} >= {"patrol_id", "leg_member_days"}


def test_columns_come_from_the_steps_preview_when_there_is_one(tmp_path):
    apply_processing_steps(
        pd.DataFrame({"Species": ["Lion"]}),
        table_id="events",
        root_path=str(tmp_path),
        columns=[
            {
                "name": "Species",
                "kind": "category",
                "label": "Species",
                "key": "species",
                "source": "earthranger",
                "options": [{"value": "Lion", "raw": "lion"}],
            }
        ],
        steps=[{"task": "map_columns", "params": {"rename_columns": {"Species": "Animal"}}}],
    )
    renamed = pd.DataFrame({"Animal": ["Lion"]})
    manifest = gather_data_sets(
        data_set="patrols",
        root_path=str(tmp_path),
        tables={"events": {"table_type": "patrol_events", "frame": renamed, "allow_generic": True}},
    )
    column = manifest.tables["events"].columns[0]
    assert (column.name, column.kind, column.key) == ("Animal", "category", "species")


@pytest.mark.parametrize("content", ["not json", "[]", '{"steps": []}', '{"steps": [{"error": "boom"}]}'])
def test_an_unusable_preview_falls_back_to_the_entrys_columns(tmp_path, content):
    (tmp_path / "data_sets" / "preview").mkdir(parents=True)
    (tmp_path / "data_sets" / "preview" / "events.json").write_text(content)
    declared = {"name": "Species", "kind": "text", "label": "Kind of animal", "source": "earthranger"}
    manifest = gather_data_sets(
        data_set="patrols",
        root_path=str(tmp_path),
        tables={
            "events": {
                "table_type": "patrol_events",
                "frame": pd.DataFrame({"Species": ["Lion"]}),
                "allow_generic": True,
                "columns": [declared],
            }
        },
    )
    assert manifest.tables["events"].columns[0].label == "Kind of animal"


def test_manifest_file_omits_empty_description_fields(tmp_path, patrol_legs_df):
    gather_data_sets(
        data_set="patrols",
        root_path=str(tmp_path),
        tables={"legs": {"table_type": "patrol_legs", "frame": patrol_legs_df}},
    )
    written = json.loads((tmp_path / "data_sets" / "manifest.json").read_text())
    column = next(c for c in written["tables"]["legs"]["columns"] if c["name"] == "patrol_id")
    assert "key" not in column and "unit" not in column
    assert DataSetManifest.model_validate(written).tables["legs"].columns[0].name == "patrol_id"


def test_manifest_without_columns_still_loads():
    manifest = DataSetManifest.model_validate(
        {
            "data_set": "patrols",
            "tables": {"legs": {"table_type": "patrol_legs", "path": "legs.arrow", "rows": 0, "schema_version": "1"}},
        }
    )
    assert manifest.tables["legs"].columns == []


def derived_of(frame, columns=None, name="By kind", table_id="by_kind", names=None):
    return {"tables": {table_id: {"frame": frame, "columns": columns or [], "name": name}}, "names": names or {}}


def test_gather_writes_a_derived_table_as_generic_with_its_columns_and_name(tmp_path, patrol_legs_df):
    frame = pd.DataFrame({"kind": ["a", "b"], "n": [1, 2]})
    kind = {"name": "kind", "kind": "category", "label": "Kind", "key": "kind", "source": "earthranger"}
    manifest = gather_data_sets(
        data_set="patrols",
        root_path=str(tmp_path),
        tables={"legs": {"table_type": "patrol_legs", "frame": patrol_legs_df}},
        derived=derived_of(frame, [kind]),
    )
    entry = manifest.tables["by_kind"]
    assert (entry.table_type, entry.rows, entry.name, entry.path) == ("table", 2, "By kind", "data_sets/by_kind.arrow")
    assert entry.schema_version == TABLE_TYPES["table"].schema_version
    columns = {c.name: c for c in entry.columns}
    assert columns["kind"].kind == "category" and columns["kind"].key == "kind"
    assert columns["n"].kind == "number"
    written = table_to_frame(read_table(str(tmp_path), entry.path), "table")
    assert written.to_dict("records") == frame.to_dict("records")


def test_derived_columns_come_from_the_derive_task_not_the_preview_file(tmp_path):
    preview = tmp_path / "data_sets" / "preview"
    preview.mkdir(parents=True)
    wrong = {"name": "kind", "kind": "text", "label": "From preview", "source": "builtin"}
    (preview / "by_kind.json").write_text(json.dumps({"steps": [{"columns": [wrong]}]}))
    right = {"name": "kind", "kind": "text", "label": "Declared", "source": "builtin"}
    manifest = gather_data_sets(
        data_set="patrols",
        root_path=str(tmp_path),
        tables={},
        derived=derived_of(pd.DataFrame({"kind": ["a"]}), [right]),
    )
    assert manifest.tables["by_kind"].columns[0].label == "Declared"


def test_built_in_tables_get_names_and_others_have_none(tmp_path, patrol_legs_df, patrol_events_gdf):
    manifest = gather_data_sets(
        data_set="patrols",
        root_path=str(tmp_path),
        tables=typed({"patrol_legs": patrol_legs_df, "patrol_events": patrol_events_gdf}),
        derived={"tables": {}, "names": {"patrol_legs": "Legs"}},
    )
    assert manifest.tables["patrol_legs"].name == "Legs"
    assert manifest.tables["patrol_events"].name is None
    written = json.loads((tmp_path / "data_sets" / "manifest.json").read_text())
    assert written["tables"]["patrol_legs"]["name"] == "Legs"
    assert "name" not in written["tables"]["patrol_events"]


def test_manifest_without_names_still_loads():
    manifest = DataSetManifest.model_validate(
        {
            "data_set": "patrols",
            "tables": {"legs": {"table_type": "patrol_legs", "path": "legs.arrow", "rows": 0, "schema_version": "1"}},
        }
    )
    assert manifest.tables["legs"].name is None


def test_derived_id_equal_to_a_table_id_raises_before_writing(tmp_path, patrol_legs_df):
    with pytest.raises(DataSetSchemaError, match="legs"):
        gather_data_sets(
            data_set="patrols",
            root_path=str(tmp_path),
            tables={"legs": {"table_type": "patrol_legs", "frame": patrol_legs_df}},
            derived=derived_of(pd.DataFrame({"n": [1]}), table_id="legs"),
        )
    assert not (tmp_path / "data_sets").exists()


def test_skipped_derived_is_treated_as_none(tmp_path, patrol_legs_df):
    from wt_task import SKIP_SENTINEL, task

    manifest = (
        task(gather_data_sets)
        .validate()
        .call(
            data_set="patrols",
            tables={"legs": {"table_type": "patrol_legs", "frame": patrol_legs_df}},
            root_path=str(tmp_path),
            derived=SKIP_SENTINEL,
        )
    )
    assert set(manifest.tables) == {"legs"} and manifest.tables["legs"].name is None


def test_derived_is_not_in_the_form_schema():
    from wt_registry.jsonschema import jsonschema_from_task_func

    schema = jsonschema_from_task_func(gather_data_sets)
    assert "derived" not in schema.get("properties", {})
    assert "DerivedTable" not in json.dumps(schema)


def test_empty_derived_table_keeps_its_columns(tmp_path):
    columns = [{"name": "kind", "kind": "category", "label": "Kind", "key": "kind", "source": "earthranger"}]
    frame = pd.DataFrame({"kind": pd.Series([], dtype="object"), "n": pd.Series([], dtype="int64")})
    manifest = gather_data_sets(
        data_set="patrols", root_path=str(tmp_path), tables={}, derived=derived_of(frame, columns)
    )
    entry = manifest.tables["by_kind"]
    assert entry.rows == 0 and entry.table_type == "table"
    assert {c.name for c in entry.columns} == {"kind", "n"}
    assert next(c for c in entry.columns if c.name == "kind").key == "kind"
    assert list(table_to_frame(read_table(str(tmp_path), entry.path), "table").columns) == ["kind", "n"]


def test_empty_derived_table_without_columns_has_no_schema(tmp_path):
    manifest = gather_data_sets(
        data_set="patrols", root_path=str(tmp_path), tables={}, derived=derived_of(pd.DataFrame())
    )
    entry = manifest.tables["by_kind"]
    assert (entry.rows, entry.columns, entry.table_type) == (0, [], "table")
    assert len(table_to_frame(read_table(str(tmp_path), entry.path), "table").columns) == 0


def test_derive_then_gather_in_one_results_folder(tmp_path):
    from ecoscope.platform.tasks.data_sets import derive_data_set_tables

    events = pd.DataFrame({"event_type": ["a", "b", "a"], "dist": [1.0, 2.0, 3.0]})
    category = {
        "name": "event_type",
        "kind": "category",
        "label": "Event type",
        "key": "event_type",
        "source": "earthranger",
    }
    derived = derive_data_set_tables(
        sources={"events": {"frame": events, "columns": [category]}},
        root_path=str(tmp_path),
        tables=[
            {
                "table_id": "events_by_species",
                "name": "Events by species",
                "source": "events",
                "steps": [
                    {
                        "task": "summarize_df",
                        "params": {
                            "groupby_cols": ["event_type"],
                            "summary_params": [{"display_name": "n", "aggregator": "count", "column": "dist"}],
                        },
                    }
                ],
            }
        ],
        names={"events": "All events"},
    )
    manifest = gather_data_sets(
        data_set="patrols",
        root_path=str(tmp_path),
        tables={"events": {"table_type": "patrol_events", "frame": events, "allow_generic": True}},
        derived=derived,
    )
    assert set(manifest.tables) == {"events", "events_by_species"}
    assert manifest.tables["events"].name == "All events"
    by_species = manifest.tables["events_by_species"]
    assert (by_species.table_type, by_species.name) == ("table", "Events by species")
    columns = {c.name: c for c in by_species.columns}
    assert columns["event_type"].kind == "category" and columns["event_type"].key == "event_type"
    assert columns["n"].kind == "number"
    assert DataSetManifest.model_validate_json((tmp_path / "data_sets" / "manifest.json").read_text()) == manifest


@pytest.mark.parametrize("name, label", [("By kind", "By kind"), ("", "by_kind")])
def test_a_derived_table_that_cannot_be_converted_is_named_in_the_error(tmp_path, name, label):
    frame = pd.DataFrame({"x": [{"a": object()}]})
    with pytest.raises(DataSetSchemaError, match=rf"^{label}: table: cannot store column 'x'"):
        gather_data_sets(data_set="d", root_path=str(tmp_path), tables={}, derived=derived_of(frame, name=name))


def test_a_derived_table_reaches_the_manifest_through_the_task_wrapper(tmp_path, patrol_legs_df):
    from wt_task import task

    kind = {"name": "kind", "kind": "category", "label": "Kind", "key": "kind", "source": "earthranger"}
    manifest = (
        task(gather_data_sets)
        .validate()
        .call(
            data_set="patrols",
            tables={"legs": {"table_type": "patrol_legs", "frame": patrol_legs_df}},
            root_path=str(tmp_path),
            derived=derived_of(pd.DataFrame({"kind": ["a", "b"], "n": [1, 2]}), [kind], names={"legs": "Legs"}),
        )
    )
    entry = manifest.tables["by_kind"]
    assert (entry.table_type, entry.rows, entry.name) == ("table", 2, "By kind")
    assert [(c.name, c.kind, c.key) for c in entry.columns] == [("kind", "category", "kind"), ("n", "number", None)]
    assert manifest.tables["legs"].name == "Legs"
    assert DataSetManifest.model_validate_json((tmp_path / "data_sets" / "manifest.json").read_text()) == manifest


def test_gather_writes_a_parquet_download_of_every_table(tmp_path, patrol_events_gdf, patrol_legs_df):
    counts = patrol_legs_df.groupby("patrol_type", as_index=False).size()
    manifest = gather_data_sets(
        data_set="patrols",
        tables=typed({"patrol_events": patrol_events_gdf, "patrol_legs": patrol_legs_df}),
        root_path=str(tmp_path),
        derived={"tables": {"legs_by_type": {"frame": counts, "columns": [], "name": "Legs by type"}}, "names": {}},
        download_formats=["parquet"],
    )
    assert {i: t.downloads for i, t in manifest.tables.items()} == {
        i: {"parquet": f"data_sets/downloads/{i}.parquet"} for i in ("patrol_events", "patrol_legs", "legs_by_type")
    }
    assert DataSetManifest.model_validate_json((tmp_path / "data_sets" / "manifest.json").read_text()) == manifest

    events = gpd.read_parquet(tmp_path / "data_sets/downloads/patrol_events.parquet")
    assert len(events) == len(patrol_events_gdf) and events.crs == "EPSG:4326"
    assert events.geometry.tolist() == patrol_events_gdf.geometry.tolist()
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "data_sets/downloads/legs_by_type.parquet"), counts)


def test_gather_writes_no_download_unless_asked(tmp_path, patrol_legs_df):
    gather_data_sets(data_set="p", tables=typed({"patrol_legs": patrol_legs_df}), root_path=str(tmp_path))
    assert not (tmp_path / "data_sets/downloads").exists()
    written = json.loads((tmp_path / "data_sets/manifest.json").read_text())
    assert "downloads" not in written["tables"]["patrol_legs"]


def test_gather_writes_a_download_of_an_empty_table(tmp_path):
    gather_data_sets(
        data_set="p",
        tables=typed({"patrol_events": pd.DataFrame()}),
        root_path=str(tmp_path),
        download_formats=["parquet"],
    )
    frame = gpd.read_parquet(tmp_path / "data_sets/downloads/patrol_events.parquet")
    assert len(frame) == 0
    assert set(TABLE_TYPES["patrol_events"].schema.names) <= set(frame.columns)


def test_gather_writes_nested_cells_of_a_download_as_json_text(tmp_path, patrol_events_gdf):
    events = patrol_events_gdf.assign(details=[{"a": 1}, [1, 2], None], mixed=["x", 1, None])
    gather_data_sets(
        data_set="p",
        tables=typed(
            {"patrol_events": patrol_events_gdf.assign(details=[{"a": 1}, [1, 2], None], mixed=["x", 1, None])}
        ),
        root_path=str(tmp_path),
        download_formats=["parquet"],
    )
    frame = gpd.read_parquet(tmp_path / "data_sets/downloads/patrol_events.parquet")
    assert [json.loads(v) for v in frame["details"][:2]] == [{"a": 1}, [1, 2]]
    assert frame["mixed"][:2].tolist() == ["x", "1"]
    assert frame[["details", "mixed"]].iloc[2].isna().all()


def test_gather_keeps_the_data_set_when_a_download_cannot_be_written(tmp_path, patrol_legs_df, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("ecoscope.platform.tasks.data_sets._gather._persist_df", fail)
    manifest = gather_data_sets(
        data_set="p",
        tables=typed({"patrol_legs": patrol_legs_df}),
        root_path=str(tmp_path),
        download_formats=["parquet"],
    )
    assert manifest.tables["patrol_legs"].rows == len(patrol_legs_df)
    assert manifest.tables["patrol_legs"].downloads is None
    assert "patrol_legs" in caplog.text and "disk full" in caplog.text
