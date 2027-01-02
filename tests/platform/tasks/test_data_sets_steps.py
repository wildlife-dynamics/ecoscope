import json

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

from ecoscope.platform.tasks.data_sets import apply_processing_steps, processing_step_schemas
from ecoscope.platform.tasks.data_sets._steps import STEP_TASKS, ProcessingStep


@pytest.fixture
def events():
    return gpd.GeoDataFrame(
        {
            "event_type": ["carcass", "snare", "carcass", "sighting", None],
            "time": pd.to_datetime(
                ["2025-01-06 08:00", "2025-01-08 09:30", "2025-01-13 10:00", "2025-01-14 11:00", "2025-01-15 12:00"]
            ).tz_localize("UTC"),
            "dist_meters": [100.0, 250.5, 30.0, np.nan, 5.0],
            "is_collected": [True, False, True, False, True],
        },
        geometry=[Point(36.8, -1.3), Point(36.9, -1.4), Point(37.0, -1.5), Point(37.1, -1.6), None],
        crs="EPSG:4326",
    )


def step(task, **params):
    return {"task": task, "params": params}


def apply(df, tmp_path, *items, table_id="events"):
    return apply_processing_steps(df=df, table_id=table_id, root_path=str(tmp_path), steps=list(items))


def preview(tmp_path, table_id="events"):
    return json.loads((tmp_path / "data_sets" / "preview" / f"{table_id}.json").read_text())


def test_no_steps_returns_frame_and_writes_source_preview(tmp_path, events):
    result = apply_processing_steps(df=events, table_id="events", root_path=str(tmp_path))
    assert isinstance(result, gpd.GeoDataFrame) and result.equals(events)
    written = preview(tmp_path)
    assert written["table_id"] == "events"
    assert len(written["steps"]) == 1
    source = written["steps"][0]
    assert source["rows"] == 5
    assert [{k: c[k] for k in ("name", "kind", "values") if k in c} for c in source["columns"]] == [
        {"name": "event_type", "kind": "text"},
        {"name": "time", "kind": "time"},
        {"name": "dist_meters", "kind": "number"},
        {"name": "is_collected", "kind": "boolean", "values": ["false", "true"]},
        {"name": "geometry", "kind": "geometry"},
    ]
    assert source["sample"][0] == {
        "event_type": "carcass",
        "time": "2025-01-06T08:00:00+00:00",
        "dist_meters": 100.0,
        "is_collected": True,
        "geometry": "POINT (36.8 -1.3)",
    }
    assert source["sample"][3]["dist_meters"] is None and source["sample"][4]["event_type"] is None


def test_filter_step_keeps_matching_rows_and_the_geodataframe(tmp_path, events):
    result = apply(
        events, tmp_path, step("filter_df", column_name="event_type", op="is_any_of", values=["carcass", "snare"])
    )
    assert isinstance(result, gpd.GeoDataFrame) and result.crs == "EPSG:4326"
    assert result["event_type"].tolist() == ["carcass", "snare", "carcass"]
    written = preview(tmp_path)
    assert [s["rows"] for s in written["steps"]] == [5, 3]
    assert written["steps"][1]["error"] is None
    assert [c["name"] for c in written["steps"][1]["columns"]] == list(events.columns)


def test_summary_by_month_and_group(tmp_path, events):
    result = apply(
        events,
        tmp_path,
        step("filter_df", column_name="event_type", op="is_not_empty"),
        step("add_temporal_index", time_col="time", groupers=[{"temporal_index": "%Y-%m"}]),
        step(
            "summarize_df",
            groupby_cols=["TemporalGrouper_%Y-%m", "event_type"],
            summary_params=[
                {"display_name": "events", "aggregator": "count", "column": "time"},
                {"display_name": "distance", "aggregator": "sum", "column": "dist_meters"},
            ],
        ),
    )
    assert type(result) is pd.DataFrame
    assert result.to_dict("records") == [
        {"TemporalGrouper_%Y-%m": "2025-01", "event_type": "carcass", "events": 2.0, "distance": 130.0},
        {"TemporalGrouper_%Y-%m": "2025-01", "event_type": "sighting", "events": 1.0, "distance": 0.0},
        {"TemporalGrouper_%Y-%m": "2025-01", "event_type": "snare", "events": 1.0, "distance": 250.5},
    ]
    written = preview(tmp_path)
    assert [s["rows"] for s in written["steps"]] == [5, 4, 4, 3]
    assert [(c["name"], c["kind"]) for c in written["steps"][3]["columns"]] == [
        ("TemporalGrouper_%Y-%m", "category"),
        ("event_type", "text"),
        ("events", "number"),
        ("distance", "number"),
    ]


def test_index_levels_a_step_adds_are_previewed_and_returned_as_columns(tmp_path, events):
    result = apply(events, tmp_path, step("add_temporal_index", time_col="time", groupers=[{"temporal_index": "%Y"}]))
    assert isinstance(result, gpd.GeoDataFrame)
    assert list(result.columns) == ["TemporalGrouper_%Y", *events.columns]
    assert result.index.names == [None]
    first = preview(tmp_path)["steps"][1]["columns"][0]
    assert {k: first[k] for k in ("name", "kind", "values")} == {
        "name": "TemporalGrouper_%Y",
        "kind": "category",
        "values": ["2025"],
    }


def test_a_later_step_reads_an_index_level_as_a_column(tmp_path, events):
    result = apply(
        events,
        tmp_path,
        step("add_temporal_index", time_col="time", groupers=[{"temporal_index": "%Y-%m"}]),
        step("filter_df", column_name="TemporalGrouper_%Y-%m", op="equal", value="2025-01"),
        step(
            "summarize_df",
            groupby_cols=["event_type"],
            summary_params=[{"display_name": "events", "aggregator": "count", "column": "time"}],
        ),
        step("sort_values", column_name="events", ascending=False),
    )
    assert result.to_dict("records")[0] == {"event_type": "carcass", "events": 2.0}
    assert list(result.columns) == ["event_type", "events"]


def test_summary_without_groups_gives_one_row_and_drops_geometry(tmp_path, events):
    result = apply(
        events,
        tmp_path,
        step(
            "summarize_df",
            summary_params=[
                {"display_name": "types", "aggregator": "nunique", "column": "event_type"},
                {"display_name": "furthest", "aggregator": "max", "column": "dist_meters"},
            ],
        ),
    )
    assert type(result) is pd.DataFrame
    assert result.to_dict("records") == [{"types": 3.0, "furthest": 250.5}]
    assert all(c["kind"] != "geometry" for c in preview(tmp_path)["steps"][1]["columns"])


def test_steps_chain_through_other_tasks(tmp_path, events):
    result = apply(
        events,
        tmp_path,
        step("fill_na", value=0, columns=["dist_meters"]),
        step("map_values", column_name="event_type", value_map={"snare": "Snare"}),
        step("convert_values_to_timezone", timezone="Africa/Nairobi", columns=["time"]),
        step("sort_values", column_name="dist_meters", ascending=False),
        step(
            "map_columns",
            drop_columns=["is_collected"],
            rename_columns=[{"original_name": "dist_meters", "new_name": "meters"}],
        ),
    )
    assert isinstance(result, gpd.GeoDataFrame)
    assert list(result.columns) == ["event_type", "time", "meters", "geometry"]
    assert result["meters"].tolist() == [250.5, 100.0, 30.0, 5.0, 0.0]
    assert result["event_type"].iloc[0] == "Snare"
    assert str(result["time"].dt.tz) == "Africa/Nairobi"
    assert [s["rows"] for s in preview(tmp_path)["steps"]] == [5] * 6


def test_a_step_does_not_change_the_frame_it_was_given(tmp_path, events):
    before = events.copy()
    apply(events, tmp_path, step("add_temporal_index", time_col="time", groupers=[{"temporal_index": "%Y"}]))
    assert events.equals(before) and events.index.names == [None]


def test_every_step_task_takes_the_table_as_df():
    import inspect

    assert "apply_sql_query" not in STEP_TASKS
    for name, task in STEP_TASKS.items():
        assert next(iter(inspect.signature(task).parameters)) == "df", name


def test_step_that_cannot_run_writes_error_entry_then_raises(tmp_path, events):
    message = "step 2: filter_df: column 'dist_meters' not found"
    with pytest.raises(ValueError) as raised:
        apply(
            events,
            tmp_path,
            step("map_columns", retain_columns=["event_type"]),
            step("filter_df", column_name="dist_meters", op="gt", value="1"),
            step("sort_values", column_name="event_type"),
        )
    assert str(raised.value) == message
    written = preview(tmp_path)
    assert [s["rows"] for s in written["steps"]] == [5, 5, None]
    assert written["steps"][2] == {"rows": None, "columns": [], "sample": [], "error": message}


def test_task_error_is_recorded_with_its_step_and_task(tmp_path, events):
    message = "step 1: filter_df: cannot compare value 'abc' with number column 'dist_meters'"
    with pytest.raises(ValueError) as raised:
        apply(events, tmp_path, step("filter_df", column_name="dist_meters", op="gt", value="abc"))
    assert str(raised.value) == message
    assert preview(tmp_path)["steps"][-1]["error"] == message


def test_table_without_rows_takes_the_columns_of_its_steps(tmp_path, events):
    steps = [
        step("filter_df", column_name="event_type", op="equal", value="snare"),
        step(
            "summarize_df",
            groupby_cols=["event_type"],
            summary_params=[{"display_name": "events", "aggregator": "count", "column": "time"}],
        ),
    ]
    result = apply(events.iloc[0:0], tmp_path, *steps)
    assert len(result) == 0 and list(result.columns) == ["event_type", "events"]
    written = preview(tmp_path)
    assert [s["rows"] for s in written["steps"]] == [0, 0, 0]
    assert all(s["sample"] == [] for s in written["steps"])

    result = apply(events, tmp_path, step("filter_df", column_name="event_type", op="equal", value="none"), steps[1])
    assert len(result) == 0 and list(result.columns) == ["event_type", "events"]


def test_table_without_rows_still_has_its_steps_validated(tmp_path, events):
    with pytest.raises(ValueError, match="step 1: unknown task 'apply_sql_query'"):
        apply(events.iloc[0:0], tmp_path, step("apply_sql_query", query="select 1"))


def test_skipped_upstream_step_is_an_empty_frame(tmp_path):
    from wt_task import SKIP_SENTINEL, task

    result = (
        task(apply_processing_steps)
        .validate()
        .call(
            df=SKIP_SENTINEL,
            table_id="legs",
            root_path=str(tmp_path),
            steps=[step("filter_df", column_name="patrol_type", op="equal", value="foot")],
        )
    )
    assert isinstance(result, pd.DataFrame) and result.empty and len(result.columns) == 0
    assert [s["rows"] for s in preview(tmp_path, "legs")["steps"]] == [0, 0]


def test_validated_call_takes_step_dicts_and_keeps_the_geodataframe(tmp_path, events):
    from wt_task import task

    result = (
        task(apply_processing_steps)
        .validate()
        .call(
            df=events,
            table_id="events",
            root_path=str(tmp_path),
            steps=[step("filter_df", column_name="event_type", op="equal", value="snare")],
        )
    )
    assert isinstance(result, gpd.GeoDataFrame) and len(result) == 1


def test_steps_are_taken_as_dicts_or_models(tmp_path, events):
    as_dict = step("filter_df", column_name="event_type", op="equal", value="snare")
    as_model = ProcessingStep(task="sort_values", params={"column_name": "time"})
    result = apply_processing_steps(df=events, table_id="events", root_path=str(tmp_path), steps=[as_dict, as_model])
    assert result["event_type"].tolist() == ["snare"]
    assert [s["rows"] for s in preview(tmp_path)["steps"]] == [5, 1, 1]


def test_no_params_is_the_same_as_empty_params(tmp_path, events):
    result = apply(events, tmp_path, {"task": "map_columns"})
    assert list(result.columns) == list(events.columns)


TASKS = ", ".join(STEP_TASKS)


@pytest.mark.parametrize(
    "bad, message",
    [
        (
            {"task": "apply_sql_query", "params": {"query": "SELECT 1"}},
            f"unknown task 'apply_sql_query'; a step runs one of: {TASKS}",
        ),
        ({"params": {"column_name": "x"}}, f"a step needs a task, one of: {TASKS}"),
        ({"task": "filter_df", "params": {"op": "equal"}}, "filter_df: column_name is required"),
        ({"task": "filter_df", "params": {"column_name": "x", "op": "equal", "df": 1}}, "filter_df: no parameter 'df'"),
        (
            {"task": "filter_df", "params": {"column_name": "x", "op": "contains"}},
            "filter_df: op: Input should be 'equal', 'ge', 'gt', 'le', 'lt', 'ne', 'is_any_of', 'is_none_of', "
            "'is_empty' or 'is_not_empty'",
        ),
        (
            {"task": "add_temporal_index", "params": {"time_col": "time", "groupers": [{"temporal_index": "%W"}]}},
            "add_temporal_index: groupers",
        ),
        ({"task": "sort_values", "params": ["time"]}, "sort_values: params is an object, not ['time']"),
        (
            {"task": "sort_values", "column_name": "time"},
            "sort_values: a step has a task and its params, not 'column_name'",
        ),
        ("filter_df", "a step is an object, not 'filter_df'"),
    ],
)
def test_invalid_step_is_recorded_at_its_position_then_raises(tmp_path, events, bad, message):
    from wt_task import task

    good = step("filter_df", column_name="event_type", op="equal", value="snare")
    with pytest.raises(ValueError) as raised:
        task(apply_processing_steps).validate().call(
            df=events, table_id="events", root_path=str(tmp_path), steps=[good, bad, good]
        )
    assert str(raised.value).startswith(f"step 2: {message}")
    written = preview(tmp_path)
    assert [s["rows"] for s in written["steps"]] == [5, 1, None]
    assert written["steps"][2] == {"rows": None, "columns": [], "sample": [], "error": str(raised.value)}


def test_steps_form_schema_is_a_plain_array_of_objects():
    from wt_registry.jsonschema import jsonschema_from_task_func

    schema = jsonschema_from_task_func(apply_processing_steps)
    assert schema["properties"]["steps"] == {
        "type": "array",
        "items": {"type": "object"},
        "ecoscope:step_tasks": processing_step_schemas(),
        "default": [],
        "title": "Processing Steps",
        "description": "Task calls applied to the table in order, each `{task, params}`.",
    }

    def keys(node):
        if isinstance(node, dict):
            yield from node
            for value in node.values():
                yield from keys(value)
        elif isinstance(node, list):
            for value in node:
                yield from keys(value)

    form = {k: v for k, v in schema["properties"]["steps"].items() if k != "ecoscope:step_tasks"}
    assert not {"anyOf", "oneOf", "allOf", "discriminator", "$ref"} & set(keys(form))
    assert not {"$ref", "$defs"} & set(keys(schema["properties"]["steps"]["ecoscope:step_tasks"]))
    assert "ProcessingStep" not in schema.get("$defs", {})
    rest = {k: v for k, v in schema.items() if k != "$defs"}
    rest["properties"] = {**schema["properties"], "steps": form}
    assert not {"anyOf", "oneOf", "discriminator"} & set(keys(rest))


def _described(name, kind):
    return {"name": name, "kind": kind, "label": name, "source": "builtin"}


def test_preview_values_only_for_category_columns_of_up_to_fifty_values(tmp_path):
    df = pd.DataFrame(
        {
            "fifty": [f"v{i:02d}" for i in range(50)] + ["v00"],
            "fifty_one": [f"v{i:02d}" for i in range(51)],
            "number": range(51),
        }
    )
    columns = [_described("fifty", "category"), _described("fifty_one", "category")]
    apply_processing_steps(df=df, table_id="events", root_path=str(tmp_path), columns=columns)
    columns = {c["name"]: c for c in preview(tmp_path)["steps"][0]["columns"]}
    assert columns["fifty"]["values"] == [f"v{i:02d}" for i in range(50)]
    assert "values" not in columns["fifty_one"]
    assert "values" not in columns["number"]


def test_preview_values_never_for_id_text_or_undescribed_columns(tmp_path):
    df = pd.DataFrame(
        {
            "id": ["a", "b"],
            "note": ["x", "y"],
            "loose": ["p", "q"],
            "state": ["new", "active"],
            "tags": [["b", "a"], ["c"]],
            "flag": [True, False],
        }
    )
    columns = [
        _described("id", "id"),
        _described("note", "text"),
        _described("state", "category"),
        _described("tags", "multi_category"),
    ]
    apply_processing_steps(df=df, table_id="events", root_path=str(tmp_path), columns=columns)
    values = {c["name"]: c.get("values") for c in preview(tmp_path)["steps"][0]["columns"]}
    assert values == {
        "id": None,
        "note": None,
        "loose": None,
        "state": ["active", "new"],
        "tags": ["a", "b", "c"],
        "flag": ["false", "true"],
    }


def test_preview_sample_capped_at_100_and_json_safe(tmp_path):
    n = 150
    df = gpd.GeoDataFrame(
        {
            "name": [f"n{i}" for i in range(n)],
            "time": pd.date_range("2025-01-01", periods=n, freq="h", tz="Africa/Nairobi"),
            "naive": pd.date_range("2025-01-01", periods=n, freq="h"),
            "value": [np.nan, np.inf] + [1.5] * (n - 2),
            "whole": np.arange(n, dtype="int64"),
            "details": [{"a": [1, 2]}, [1, 2], np.array([1, 2])] + [None] * (n - 3),
            "mixed": [1, "one", 2.5] + [None] * (n - 3),
            "delta": pd.to_timedelta(range(n), unit="s"),
            "category": pd.Categorical(["a", "b"] * (n // 2)),
        },
        geometry=[Point(i, 0) for i in range(n)],
        crs="EPSG:4326",
    )
    apply(df, tmp_path)
    text = (tmp_path / "data_sets" / "preview" / "events.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    source = json.loads(text)["steps"][0]
    assert source["rows"] == n and len(source["sample"]) == 100
    assert {c["name"]: c["kind"] for c in source["columns"]} == {
        "name": "text",
        "time": "time",
        "naive": "time",
        "value": "number",
        "whole": "number",
        "details": "other",
        "mixed": "other",
        "delta": "other",
        "category": "text",
        "geometry": "geometry",
    }
    first, second, third = source["sample"][:3]
    assert first == {
        "name": "n0",
        "time": "2024-12-31T21:00:00+00:00",
        "naive": "2025-01-01T00:00:00",
        "value": None,
        "whole": 0,
        "details": None,
        "mixed": 1,
        "delta": "0 days 00:00:00",
        "category": "a",
        "geometry": "POINT (0 0)",
    }
    assert second["value"] is None and second["details"] == "1, 2" and second["mixed"] == "one"
    assert third["value"] == 1.5 and third["details"] == "1, 2" and third["mixed"] == 2.5


def test_unusable_table_id_is_refused_before_writing(tmp_path, events):
    with pytest.raises(ValueError, match="table id"):
        apply(events, tmp_path, table_id="../events")
    assert not list(tmp_path.rglob("*.json"))


def test_step_schemas_cover_each_task_params_without_the_table():
    schemas = processing_step_schemas()
    assert list(schemas) == list(STEP_TASKS)
    json.dumps(schemas)
    for name, schema in schemas.items():
        assert schema["type"] == "object" and "df" not in schema["properties"], name
        assert "df" not in schema.get("required", []), name
    assert schemas["filter_df"]["required"] == ["column_name", "op"]
    assert list(schemas["filter_df"]["properties"]) == ["column_name", "op", "value", "reset_index", "values"]
    assert schemas["filter_df"]["properties"]["op"]["enum"][-4:] == [
        "is_any_of",
        "is_none_of",
        "is_empty",
        "is_not_empty",
    ]
    assert schemas["add_temporal_index"]["required"] == ["time_col", "groupers"]
    # A default a task gives in its `Field` rather than in its signature still counts.
    assert schemas["map_values"]["required"] == ["column_name"]
    assert schemas["map_values"]["properties"]["missing_values"]["default"] == "remove"
    assert schemas["summarize_df"]["properties"]["summary_params"]["items"]["oneOf"][0]["title"] == "Statistic"
    assert all("$defs" not in schema for schema in schemas.values())
    # Nor a pointer at one, as a discriminator's mapping would hold.
    assert "#/$defs/" not in json.dumps(schemas)


def test_preview_leaves_out_a_cell_that_holds_an_array(tmp_path):
    frame = pd.DataFrame({"a": [pd.Series([1, 2]), pd.array([1, None])], "n": [1, 2]})
    apply(frame, tmp_path)
    assert preview(tmp_path)["steps"][0]["sample"] == [{"a": None, "n": 1}, {"a": None, "n": 2}]


def test_preview_joins_lists_of_names_and_summarizes_shapes(tmp_path):
    frame = gpd.GeoDataFrame(
        {"patrol_member_names": [["Crescent 2", "Crescent 1"], [], np.array(["Ecoscope Leg Vehicle"])]},
        geometry=[LineString([(0, 0), (1, 1), (2, 2)]), Point(-123.456789, 47.812346), None],
        crs="EPSG:4326",
    )
    apply(frame, tmp_path)
    assert preview(tmp_path)["steps"][0]["sample"] == [
        {"patrol_member_names": "Crescent 2, Crescent 1", "geometry": "LineString · 3 points"},
        {"patrol_member_names": None, "geometry": "POINT (-123.45679 47.81235)"},
        {"patrol_member_names": "Ecoscope Leg Vehicle", "geometry": None},
    ]


def test_apply_processing_steps_is_registered_no_cache():
    from wt_registry import get_registry

    entry = next(e for e in get_registry().values() if e.function_name == "apply_processing_steps")
    assert "no-cache" in entry.metadata.tags


@pytest.mark.parametrize("value", [30, 30.0, "30"])
def test_filter_step_accepts_a_number_operand(tmp_path, events, value):
    result = apply(events, tmp_path, step("filter_df", column_name="dist_meters", op="gt", value=value))
    assert result.index.tolist() == [0, 1]


def test_filter_step_accepts_boolean_and_number_list_operands(tmp_path, events):
    result = apply(events, tmp_path, step("filter_df", column_name="is_collected", op="equal", value=False))
    assert result.index.tolist() == [1, 3]
    result = apply(events, tmp_path, step("filter_df", column_name="dist_meters", op="is_any_of", values=[5, 100]))
    assert result.index.tolist() == [0, 4]


def test_filter_step_operands_are_text_boxes_in_the_schema():
    properties = processing_step_schemas()["filter_df"]["properties"]
    assert properties["value"]["type"] == "string"
    assert properties["values"]["items"] == {"type": "string"}


SPECIES = {
    "name": "Species",
    "kind": "category",
    "label": "Species",
    "key": "species",
    "source": "earthranger",
    "options": [{"value": "Lion", "raw": "lion"}, {"value": "Leopard", "raw": "leopard"}],
}


def test_preview_columns_carry_roles_after_each_step(tmp_path):
    df = pd.DataFrame({"Species": ["Lion", "Lion"], "n": [1, 2]})
    apply_processing_steps(
        df=df,
        table_id="events",
        root_path=str(tmp_path),
        columns=[SPECIES],
        steps=[step("map_columns", rename_columns={"Species": "Animal"})],
    )
    source, renamed = preview(tmp_path)["steps"]
    first = source["columns"][0]
    assert (first["name"], first["kind"], first["key"]) == ("Species", "category", "species")
    assert "type" not in first
    assert [o["value"] for o in first["options"]] == ["Lion", "Leopard"]
    assert source["columns"][1]["kind"] == "number" and source["columns"][1]["source"] == "inferred"
    assert (renamed["columns"][0]["name"], renamed["columns"][0]["kind"]) == ("Animal", "category")


def test_preview_without_declared_columns_still_describes_every_column(tmp_path):
    apply_processing_steps(df=pd.DataFrame({"n": [1]}), table_id="t", root_path=str(tmp_path))
    column = preview(tmp_path, "t")["steps"][0]["columns"][0]
    assert (column["kind"], column["source"], column["label"]) == ("number", "inferred", "N")


def test_failed_step_keeps_the_roles_of_the_steps_before_it(tmp_path):
    df = pd.DataFrame({"Species": ["Lion"]})
    with pytest.raises(ValueError, match="step 1"):
        apply_processing_steps(
            df=df, table_id="t", root_path=str(tmp_path), columns=[SPECIES], steps=[step("no_such_task")]
        )
    source, failed = preview(tmp_path, "t")["steps"]
    assert source["columns"][0]["kind"] == "category" and failed["columns"] == []


def test_columns_is_not_in_the_form_schema():
    from wt_registry.jsonschema import jsonschema_from_task_func

    assert "columns" not in jsonschema_from_task_func(apply_processing_steps)["properties"]


EVENT_TYPE = {"name": "event_type", "kind": "category", "label": "Event type", "key": "event_type", "source": "builtin"}
DIST = {"name": "dist_meters", "kind": "number", "role": "distance", "unit": "m", "label": "Dist", "source": "builtin"}
RENAME_THEN_SUMMARIZE = [
    step("map_columns", rename_columns={"event_type": "kind"}),
    step(
        "summarize_df",
        groupby_cols=["kind"],
        summary_params=[
            {"display_name": "n", "aggregator": "count", "column": "dist_meters"},
            {"display_name": "total", "aggregator": "sum", "column": "dist_meters"},
        ],
    ),
]


def _shape(described):
    return [(c.name, c.kind, c.role, c.key) for c in described]


def test_table_without_rows_has_the_columns_its_steps_give(tmp_path, events):
    from ecoscope.platform.tasks.data_sets._steps import run_steps

    full, full_described = run_steps(events, "full", str(tmp_path), RENAME_THEN_SUMMARIZE, [EVENT_TYPE, DIST])
    empty, described = run_steps(events.iloc[0:0], "empty", str(tmp_path), RENAME_THEN_SUMMARIZE, [EVENT_TYPE, DIST])
    assert list(empty.columns) == list(full.columns) == ["kind", "n", "total"]
    assert len(empty) == 0 and not isinstance(empty, gpd.GeoDataFrame)
    assert [str(t) for t in empty.dtypes] == ["object", "float64", "float64"]
    assert _shape(described) == _shape(full_described)
    written = json.loads(json.dumps(preview(tmp_path, "empty"), allow_nan=False))
    assert [s["rows"] for s in written["steps"]] == [0, 0, 0]
    assert all(s["sample"] == [] for s in written["steps"])
    assert [[c["name"] for c in s["columns"]] for s in written["steps"]] == [
        ["event_type", "time", "dist_meters", "is_collected", "geometry"],
        ["kind", "time", "dist_meters", "is_collected", "geometry"],
        ["kind", "n", "total"],
    ]
    assert written["steps"][2]["columns"][2]["role"] == "distance"


def test_table_without_rows_gets_its_time_buckets(tmp_path, events):
    steps = [
        step("add_temporal_index", time_col="time", groupers=[{"temporal_index": "%Y-%m"}]),
        step(
            "summarize_df",
            groupby_cols=["TemporalGrouper_%Y-%m"],
            summary_params=[{"display_name": "n", "aggregator": "count", "column": "time"}],
        ),
    ]
    result = apply(events.iloc[0:0], tmp_path, *steps)
    assert list(result.columns) == ["TemporalGrouper_%Y-%m", "n"] and len(result) == 0
    bucket = preview(tmp_path)["steps"][-1]["columns"][0]
    assert (bucket["name"], bucket["kind"], bucket["role"]) == ("TemporalGrouper_%Y-%m", "category", "time_bucket")


def test_table_without_rows_keeps_typed_empty_columns_and_its_geometry(tmp_path, events):
    result = apply(events.iloc[0:0], tmp_path, step("map_columns", drop_columns=["is_collected"]))
    assert isinstance(result, gpd.GeoDataFrame) and result.geometry.name == "geometry"
    assert result.crs == "EPSG:4326"
    assert {str(k): str(t) for k, t in result.dtypes.items()} == {
        "event_type": "object",
        "time": "datetime64[ns, UTC]",
        "dist_meters": "float64",
        "geometry": "geometry",
    }


def test_skipped_table_with_a_table_type_starts_from_its_builtin_columns(tmp_path):
    from wt_task import SKIP_SENTINEL, task

    from ecoscope.platform.column_roles import BUILTIN_COLUMNS

    result = (
        task(apply_processing_steps)
        .validate()
        .call(
            df=SKIP_SENTINEL,
            table_id="events",
            root_path=str(tmp_path),
            table_type="patrol_events",
            steps=[
                step(
                    "summarize_df",
                    groupby_cols=["event_type"],
                    summary_params=[{"display_name": "n", "aggregator": "count", "column": "id"}],
                )
            ],
        )
    )
    assert list(result.columns) == ["event_type", "n"] and len(result) == 0
    source, summarized = preview(tmp_path)["steps"]
    assert [c["name"] for c in source["columns"]] == [c.name for c in BUILTIN_COLUMNS["patrol_events"]]
    assert summarized["columns"][0]["role"] == "event_type" and summarized["rows"] == 0


def test_skipped_table_with_a_table_type_keeps_declared_columns_and_the_shared_builtins(tmp_path):
    from ecoscope.platform.column_roles import BUILTIN_COLUMNS
    from ecoscope.platform.tasks.data_sets._steps import run_steps

    before = [c.model_copy(deep=True) for c in BUILTIN_COLUMNS["events"]]
    extra = {"name": "extra", "kind": "number", "label": "Extra", "source": "earthranger"}
    relabelled = {**EVENT_TYPE, "label": "Kind of event"}
    frame, described = run_steps(
        pd.DataFrame(),
        "events",
        str(tmp_path),
        [step("map_columns", rename_columns={"event_type": "kind"})],
        [relabelled, extra],
        table_type="events",
    )
    names = [c.name for c in BUILTIN_COLUMNS["events"]]
    assert list(frame.columns) == [*["kind" if n == "event_type" else n for n in names], "extra"]
    assert BUILTIN_COLUMNS["events"] == before


def test_table_type_is_not_in_the_form_schema():
    from wt_registry.jsonschema import jsonschema_from_task_func

    schema = jsonschema_from_task_func(apply_processing_steps)
    assert "table_type" not in schema["properties"]
    assert schema["required"] == ["df", "table_id", "root_path"]
    assert schema.get("$defs", {}) == {}


TAGS = {
    "name": "tags",
    "kind": "multi_category",
    "label": "Tags",
    "key": "tags",
    "source": "earthranger",
    "options": [{"value": "Snare", "raw": "snare"}, {"value": "Carcass", "raw": "carcass"}],
}
_COUNT_BY_TAG = step(
    "summarize_df",
    groupby_cols=["tags"],
    summary_params=[{"display_name": "events", "aggregator": "count", "column": "id"}],
)


@pytest.fixture
def tagged():
    return pd.DataFrame({"id": ["e1", "e2", "e3", "e4"], "tags": [["Snare", "Carcass"], ["Snare"], [], None]})


def test_a_list_column_cannot_be_grouped_by_until_it_is_exploded(tmp_path, tagged):
    with pytest.raises(ValueError, match="step 1: summarize_df: unhashable type: 'list'"):
        apply(tagged, tmp_path, _COUNT_BY_TAG)

    result = apply(tagged, tmp_path, step("explode", column_name="tags"), _COUNT_BY_TAG)
    assert result.to_dict("list") == {"tags": ["Carcass", "Snare"], "events": [1, 2]}
    assert [s["rows"] for s in preview(tmp_path)["steps"]] == [4, 5, 2]


def test_explode_step_gives_a_row_per_value_and_keeps_a_row_without_one(tmp_path, tagged):
    result = apply(tagged, tmp_path, step("explode", column_name="tags"))
    assert result["id"].tolist() == ["e1", "e1", "e2", "e3", "e4"]
    assert result["tags"].tolist()[:3] == ["Snare", "Carcass", "Snare"] and result["tags"][3:].isna().all()
    exploded = preview(tmp_path)["steps"][1]
    assert exploded["error"] is None
    assert [row["tags"] for row in exploded["sample"]] == ["Snare", "Carcass", "Snare", None, None]


def test_explode_step_needs_only_its_column():
    schema = processing_step_schemas()["explode"]
    assert schema["required"] == ["column_name"]
    assert schema["properties"]["ignore_index"]["default"] is False


def test_explode_step_keeps_an_index_level_and_can_renumber_the_rows(tmp_path, tagged):
    by_site = tagged.set_index(pd.Index(["north", "south", "east", "west"], name="site"))
    kept = apply(by_site, tmp_path, step("explode", column_name="tags"))
    assert kept["site"].tolist() == ["north", "north", "south", "east", "west"]

    numbered = apply(tagged, tmp_path, step("explode", column_name="tags", ignore_index=True))
    assert numbered.index.tolist() == [0, 1, 2, 3, 4]


def test_an_exploded_multi_category_column_is_a_category(tmp_path, tagged):
    for frame in (tagged, tagged.iloc[0:0]):
        apply_processing_steps(
            df=frame,
            table_id="events",
            root_path=str(tmp_path),
            columns=[TAGS],
            steps=[step("explode", column_name="tags"), _COUNT_BY_TAG],
        )
        source, exploded, counted = (
            {c["name"]: c for c in entry["columns"]}["tags"] for entry in preview(tmp_path)["steps"]
        )
        assert source["kind"] == "multi_category"
        for column in (exploded, counted):
            assert (column["kind"], column["label"], column["key"]) == ("category", "Tags", "tags")
            assert [o["value"] for o in column["options"]] == ["Snare", "Carcass"]
    assert exploded["values"] == []


def test_an_exploded_list_column_nothing_declared_is_described_by_its_values(tmp_path, tagged):
    apply(tagged, tmp_path, step("explode", column_name="tags"))
    source, exploded = ({c["name"]: c for c in entry["columns"]}["tags"] for entry in preview(tmp_path)["steps"])
    assert (source["kind"], exploded["kind"], exploded["label"]) == ("other", "text", "Tags")


def test_step_schemas_list_the_kinds_of_column_a_parameter_is_meant_for():
    schemas = processing_step_schemas()
    kinds = "ecoscope:column_kinds"
    but_geometry = ["category", "multi_category", "boolean", "text", "number", "time", "id", "other"]

    assert schemas["explode"]["properties"]["column_name"][kinds] == ["multi_category", "other"]
    assert schemas["add_temporal_index"]["properties"]["time_col"][kinds] == ["time"]
    # Lists cannot be grouped by: they are exploded first.
    assert schemas["summarize_df"]["properties"]["groupby_cols"][kinds] == [
        "category",
        "boolean",
        "text",
        "number",
        "time",
        "id",
    ]

    statistic = next(
        option
        for option in schemas["summarize_df"]["properties"]["summary_params"]["items"]["oneOf"]
        if option["title"] == "Statistic"
    )
    assert statistic["properties"]["column"][kinds] == but_geometry
    # Sum, mean and median narrow the column to numbers.
    assert {
        "if": {"properties": {"aggregator": {"enum": ["sum", "mean", "median"]}}, "required": ["aggregator"]},
        "then": {"properties": {"column": {kinds: ["number"]}}},
    } in statistic["allOf"]
    # A parameter with no such rule, such as the column a filter tests, lists none.
    assert kinds not in schemas["filter_df"]["properties"]["column_name"]
