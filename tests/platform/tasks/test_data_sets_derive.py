import json

import pandas as pd
import pytest

from ecoscope.platform.tasks.data_sets import derive_data_set_tables, processing_step_schemas


@pytest.fixture
def events():
    return pd.DataFrame(
        {
            "event_type": ["carcass", "snare", "carcass", "sighting"],
            "dist_meters": [100.0, 250.5, 30.0, 5.0],
        }
    )


def step(task, **params):
    return {"task": task, "params": params}


def table(table_id, source, *steps, name=None):
    return {
        "table_id": table_id,
        "name": name if name is not None else f"T {table_id}",
        "source": source,
        "steps": list(steps),
    }


def derive(tmp_path, events, *tables, names=None, columns=None):
    sources = {"events": {"frame": events, **({"columns": columns} if columns is not None else {})}}
    return derive_data_set_tables(sources=sources, root_path=str(tmp_path), tables=list(tables), names=names or {})


def preview(tmp_path, table_id):
    return json.loads((tmp_path / "data_sets" / "preview" / f"{table_id}.json").read_text())


def test_derived_table_is_its_source_after_its_steps(tmp_path, events):
    result = derive(
        tmp_path,
        events,
        table(
            "by_type",
            "events",
            step("filter_df", column_name="event_type", op="ne", value="sighting"),
            step(
                "summarize_df",
                groupby_cols=["event_type"],
                summary_params=[{"display_name": "n", "aggregator": "count", "column": "dist_meters"}],
            ),
            name="By type",
        ),
    )
    derived = result["tables"]["by_type"]
    assert derived["name"] == "By type"
    assert derived["frame"]["event_type"].tolist() == ["carcass", "snare"]
    assert derived["frame"]["n"].tolist() == [2, 1]
    assert [c["name"] for c in derived["columns"]] == ["event_type", "n"]
    assert all(c["kind"] for c in derived["columns"])
    written = preview(tmp_path, "by_type")
    assert [s["rows"] for s in written["steps"]] == [4, 3, 2]


def test_two_derived_tables_from_one_source_are_independent(tmp_path, events):
    result = derive(
        tmp_path,
        events,
        table("a", "events", step("filter_df", column_name="event_type", op="equal", value="carcass")),
        table("b", "events", step("sort_values", column_name="dist_meters")),
    )
    assert list(result["tables"]) == ["a", "b"]
    assert len(result["tables"]["a"]["frame"]) == 2
    assert result["tables"]["b"]["frame"]["dist_meters"].tolist() == [5.0, 30.0, 100.0, 250.5]
    assert len(events) == 4


def test_skipped_source_gives_an_empty_derived_table(tmp_path):
    from wt_task import SKIP_SENTINEL, task

    result = (
        task(derive_data_set_tables)
        .validate()
        .call(
            sources={"events": {"frame": SKIP_SENTINEL}},
            root_path=str(tmp_path),
            tables=[table("t", "events", step("filter_df", column_name="x", op="equal", value="a"))],
        )
    )
    derived = result["tables"]["t"]
    assert isinstance(derived["frame"], pd.DataFrame) and derived["frame"].empty
    assert derived["columns"] == []
    assert [s["rows"] for s in preview(tmp_path, "t")["steps"]] == [0, 0]


COUNT_BY_TYPE = step(
    "summarize_df",
    groupby_cols=["event_type"],
    summary_params=[{"display_name": "n", "aggregator": "count", "column": "id"}],
)


def test_skipped_source_with_a_table_type_gives_the_columns_of_its_steps(tmp_path):
    from wt_task import SKIP_SENTINEL, task

    result = (
        task(derive_data_set_tables)
        .validate()
        .call(
            sources={"events": {"frame": SKIP_SENTINEL, "table_type": "patrol_events"}},
            root_path=str(tmp_path),
            tables=[table("t", "events", COUNT_BY_TYPE)],
        )
    )
    derived = result["tables"]["t"]
    assert list(derived["frame"].columns) == ["event_type", "n"] and derived["frame"].empty
    assert [(c["name"], c.get("role")) for c in derived["columns"]] == [("event_type", "event_type"), ("n", None)]


def test_empty_source_gives_the_columns_of_its_steps(tmp_path, events):
    steps = [step("map_columns", rename_columns={"dist_meters": "dist"}), COUNT_BY_TYPE]
    steps[1]["params"]["summary_params"][0]["column"] = "dist"
    result = derive(tmp_path, events.iloc[0:0], table("t", "events", *steps))
    derived = result["tables"]["t"]
    assert list(derived["frame"].columns) == ["event_type", "n"] and derived["frame"].empty
    assert [c["kind"] for c in derived["columns"]] == ["text", "number"]


def test_empty_source_gives_an_empty_derived_table(tmp_path, events):
    result = derive(tmp_path, events.iloc[0:0], table("t", "events", step("sort_values", column_name="dist_meters")))
    assert result["tables"]["t"]["frame"].empty


def test_declared_columns_of_the_source_carry_into_the_result(tmp_path, events):
    columns = [
        {
            "name": "dist_meters",
            "kind": "number",
            "role": "distance",
            "unit": "m",
            "label": "Distance",
            "source": "builtin",
        }
    ]
    result = derive(tmp_path, events, table("t", "events"), columns=columns)
    described = {c["name"]: c for c in result["tables"]["t"]["columns"]}
    assert described["dist_meters"]["role"] == "distance"


def test_names_are_returned_unchanged(tmp_path, events):
    names = {"events": "Field events", "other": ""}
    assert derive(tmp_path, events, names=names)["names"] == names


def test_names_are_a_copy(tmp_path, events):
    names = {"events": "Field events"}
    result = derive(tmp_path, events, names=names)
    assert result["names"] == names and result["names"] is not names
    result["names"]["x"] = "y"
    assert names == {"events": "Field events"}
    first = derive_data_set_tables(sources={"events": {"frame": events}}, root_path=str(tmp_path))
    first["names"]["x"] = "y"
    assert derive_data_set_tables(sources={"events": {"frame": events}}, root_path=str(tmp_path))["names"] == {}


def test_nothing_derived_by_default(tmp_path, events):
    assert derive(tmp_path, events) == {"tables": {}, "names": {}}


def test_unknown_source_raises_naming_the_table(tmp_path, events):
    with pytest.raises(ValueError, match="'Mine': unknown source 'nope'"):
        derive(tmp_path, events, table("t", "nope", name="Mine"))


@pytest.mark.parametrize("table_id", ["Bad", "1abc", "a-b", "", "a" * 49])
def test_ill_formed_table_id_raises(tmp_path, events, table_id):
    with pytest.raises(ValueError, match="table id"):
        derive(tmp_path, events, table(table_id, "events"))


def test_duplicate_table_id_and_source_id_raise(tmp_path, events):
    with pytest.raises(ValueError, match="'two': table id 'a' is already used"):
        derive(tmp_path, events, table("a", "events"), table("a", "events", name="two"))
    with pytest.raises(ValueError, match="already used"):
        derive(tmp_path, events, table("events", "events"))


def test_empty_name_and_malformed_items_raise(tmp_path, events):
    with pytest.raises(ValueError, match="'  ': the name is empty"):
        derive(tmp_path, events, table("t", "events", name="  "))
    with pytest.raises(ValueError, match="table 2: a derived table is an object"):
        derive(tmp_path, events, table("t", "events"), {"table_id": "u"})
    with pytest.raises(ValueError, match="table 1: a derived table is an object"):
        derive(tmp_path, events, "nope")


def test_extra_keys_of_a_table_item_are_ignored(tmp_path, events):
    item = {**table("t", "events"), "colour": "red"}
    assert derive(tmp_path, events, item)["tables"]["t"]["name"] == "T t"


def test_missing_keys_are_named_with_the_table(tmp_path, events):
    with pytest.raises(ValueError, match=r"'Mine': .*missing.*source.*steps"):
        derive(tmp_path, events, {"table_id": "t", "name": "Mine"})
    with pytest.raises(ValueError, match=r"table 1: .*missing.*name"):
        derive(tmp_path, events, {"table_id": "t", "source": "events", "steps": []})


def test_validation_fails_before_any_table_is_built(tmp_path, events):
    with pytest.raises(ValueError, match="unknown source"):
        derive(tmp_path, events, table("ok", "events"), table("bad", "nope"))
    assert not (tmp_path / "data_sets").exists()


def test_failing_step_raises_with_the_name_and_leaves_a_preview(tmp_path, events):
    with pytest.raises(ValueError, match=r"^Broken one: step 2: ") as raised:
        derive(
            tmp_path,
            events,
            table(
                "broken",
                "events",
                step("sort_values", column_name="dist_meters"),
                step("filter_df", column_name="missing", op="equal", value="a"),
                name="Broken one",
            ),
        )
    written = preview(tmp_path, "broken")
    assert [s["rows"] for s in written["steps"]] == [4, 4, None]
    assert raised.value.args[0].endswith(written["steps"][2]["error"])


def test_form_schema_has_tables_and_names_but_not_sources_or_root_path():
    from wt_registry.jsonschema import jsonschema_from_task_func

    schema = jsonschema_from_task_func(derive_data_set_tables)
    assert set(schema["properties"]) == {"tables", "names"}
    assert "DerivedSource" not in json.dumps(schema)
    tables = schema["properties"]["tables"]
    assert tables["type"] == "array" and tables["items"]["type"] == "object"
    assert {k: v["type"] for k, v in tables["items"]["properties"].items() if k != "steps"} == {
        "table_id": "string",
        "name": "string",
        "source": "string",
    }
    steps = tables["items"]["properties"]["steps"]
    assert steps["type"] == "array" and steps["ecoscope:step_tasks"] == processing_step_schemas()
    assert schema["properties"]["names"]["type"] == "object"
    assert schema["properties"]["names"]["additionalProperties"] == {"type": "string"}


def test_a_source_table_type_adds_nothing_to_the_form_schema():
    from wt_registry.jsonschema import jsonschema_from_task_func

    schema = jsonschema_from_task_func(derive_data_set_tables)
    assert schema["required"] == ["sources", "root_path"] and schema.get("$defs", {}) == {}
    assert "table_type" not in json.dumps(schema)
