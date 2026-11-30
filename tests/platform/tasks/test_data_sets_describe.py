import pandas as pd
import pytest

from ecoscope.platform.column_roles import BUILTIN_COLUMNS, ColumnDescription, ColumnOption
from ecoscope.platform.connections import EarthRangerBackends
from ecoscope.platform.tasks.data_sets._describe import (
    describe_columns,
    describe_event_details,
    get_type_options,
    unpack_event_details,
)

SIGHTING = {
    "properties": {
        "species": {"title": "Species", "type": "string", "enumNames": {"lion": "Lion", "leopard": "Leopard"}},
        "number_of_animals": {"title": "Number of Animals", "type": "number"},
        "behaviours": {
            "title": "Behaviours",
            "type": "array",
            "items": {"enumNames": {"rest": "Resting", "hunt": "Hunting"}},
        },
        "time": {"title": "time", "type": "string"},
    },
    "ordered_keys": ["species", "number_of_animals", "behaviours", "time"],
}
CARCASS = {
    "properties": {
        "species": {"title": "Animal", "type": "string", "enumNames": {"lion": "Lion", "hyena": "Hyena"}},
        "number_of_animals": {"title": "Number of Animals", "type": "string"},
    },
    "ordered_keys": ["species", "number_of_animals"],
}


@pytest.fixture
def schemas(monkeypatch):
    def install(by_type):
        monkeypatch.setattr(
            "ecoscope.platform.tasks.data_sets._describe._event_type_schema",
            lambda client, event_type: by_type.get(event_type, {}),
        )

    return install


def _events(rows):
    return pd.DataFrame(rows, columns=["id", "event_type", "time", "event_details"])


def test_one_description_per_field_key_with_titles_and_options(schemas):
    schemas({"sighting": SIGHTING})
    out = {c["key"]: c for c in describe_event_details(_events([["1", "sighting", "t", {}]]), client=None)}
    assert (out["species"]["name"], out["species"]["kind"]) == ("Species", "category")
    assert out["species"]["options"] == [
        {"value": "Lion", "raw": "lion", "declared": True},
        {"value": "Leopard", "raw": "leopard", "declared": True},
    ]
    assert out["number_of_animals"]["kind"] == "number"
    assert out["behaviours"]["kind"] == "multi_category"
    assert all(c["source"] == "earthranger" for c in out.values())


def test_shared_key_takes_first_type_title_and_merges_options(schemas):
    schemas({"sighting": SIGHTING, "carcass": CARCASS})
    df = _events([["1", "sighting", "t", {}], ["2", "carcass", "t", {}]])
    out = {c["key"]: c for c in describe_event_details(df, client=None)}
    assert out["species"]["name"] == "Animal"  # "carcass" sorts before "sighting"
    assert [o["value"] for o in out["species"]["options"]] == ["Lion", "Hyena", "Leopard"]
    assert out["number_of_animals"]["kind"] == "text"  # kinds disagree
    assert len([c for c in describe_event_details(df, client=None) if c["key"] == "species"]) == 1


def test_title_clashing_with_a_fixed_column_gets_a_prefix(schemas):
    schemas({"sighting": SIGHTING})
    out = {c["key"]: c for c in describe_event_details(_events([["1", "sighting", "t", {}]]), client=None)}
    assert out["time"]["name"] == "details_time"


def test_selected_types_are_described_even_with_no_rows(schemas):
    schemas({"sighting": SIGHTING})
    out = describe_event_details(_events([]), client=None, event_types=["sighting"])
    assert {c["key"] for c in out} == {"species", "number_of_animals", "behaviours", "time"}


def test_unreadable_schema_describes_nothing_and_does_not_raise(schemas):
    schemas({})
    assert describe_event_details(_events([["1", "mystery", "t", {"a": 1}]]), client=None) == []


def test_unpack_writes_titles_and_keeps_unlisted_values(schemas):
    schemas({"sighting": SIGHTING})
    df = _events(
        [
            ["1", "sighting", "t", {"species": "lion", "number_of_animals": 3, "behaviours": ["rest", "hunt"]}],
            ["2", "sighting", "t", {"species": {"name": "Cheetah", "value": "cheetah"}, "number_of_animals": 2}],
        ]
    )
    out = unpack_event_details(df, describe_event_details(df, client=None))
    assert "event_details" not in out.columns
    assert out["Species"].tolist() == ["Lion", "cheetah"]
    assert out["Number of Animals"].tolist() == [3, 2]
    assert out["Behaviours"].tolist()[0] == ["Resting", "Hunting"]
    assert out["details_time"].isna().all()


def test_unpack_leaves_a_number_column_alone_when_one_value_does_not_convert(schemas):
    schemas({"sighting": SIGHTING})
    df = _events(
        [
            ["1", "sighting", "t", {"number_of_animals": "3"}],
            ["2", "sighting", "t", {"number_of_animals": "unknown"}],
        ]
    )
    out = unpack_event_details(df, describe_event_details(df, client=None))
    assert out["Number of Animals"].tolist() == ["3", "unknown"]


def test_unpack_adds_empty_columns_to_an_empty_table(schemas):
    schemas({"sighting": SIGHTING})
    columns = describe_event_details(_events([]), client=None, event_types=["sighting"])
    out = unpack_event_details(_events([]), columns)
    assert {"Species", "Number of Animals", "Behaviours", "details_time"} <= set(out.columns) and len(out) == 0


def test_fields_in_the_data_but_not_in_any_schema_stay_as_columns(schemas):
    schemas({})
    df = _events([["1", "mystery", "t", {"a": 1}]])
    out = unpack_event_details(df, describe_event_details(df, client=None))
    assert out["a"].tolist() == [1]


def _one_field(field):
    return {"properties": {"k": field}, "ordered_keys": ["k"]}


_PLAIN = {"title": "K", "type": "string"}
_CATEGORY = {"title": "K", "type": "string", "enumNames": {"x": "X", "y": "Y"}}
_MULTI = {"title": "K", "type": "array", "items": {"enumNames": {"y": "Why", "z": "Z"}}}


@pytest.mark.parametrize("plain_type, category_type", [("a", "b"), ("b", "a")])
def test_text_and_category_types_give_text_with_the_category_options(schemas, plain_type, category_type):
    schemas({plain_type: _one_field(_PLAIN), category_type: _one_field(_CATEGORY)})
    df = _events([["1", "a", "t", {}], ["2", "b", "t", {}]])
    (out,) = describe_event_details(df, client=None)
    assert out["kind"] == "text"
    assert [(o["value"], o["raw"]) for o in out["options"]] == [("X", "x"), ("Y", "y")]


def test_category_and_multi_category_types_give_text_with_the_options_united(schemas):
    schemas({"a": _one_field(_CATEGORY), "b": _one_field(_MULTI)})
    df = _events([["1", "a", "t", {}], ["2", "b", "t", {}]])
    (out,) = describe_event_details(df, client=None)
    assert out["kind"] == "text"
    assert [(o["value"], o["raw"]) for o in out["options"]] == [("X", "x"), ("Y", "y"), ("Z", "z")]


def test_unpack_leaves_cells_raw_for_a_text_description_that_carries_options(schemas):
    schemas({"a": _one_field(_PLAIN), "b": _one_field(_CATEGORY)})
    df = _events([["1", "a", "t", {"k": "x"}], ["2", "b", "t", {"k": "y"}]])
    out = unpack_event_details(df, describe_event_details(df, client=None))
    assert out["K"].tolist() == ["x", "y"]


class _FakeApi:
    def get_patrol_types(self, include_inactive=False):
        return pd.DataFrame({"value": ["foot"], "display": ["Foot Patrol"]}, index=pd.Index(["u1"], name="id"))

    def get_event_types(self):
        return pd.DataFrame({"value": ["sighting"], "display": ["Sighting"], "id": ["e1"]})


class _FailingApi:
    def get_patrol_types(self):
        raise RuntimeError("boom")

    def get_event_types(self):
        raise RuntimeError("boom")


@pytest.fixture
def fake_client():
    return EarthRangerBackends(api=_FakeApi(), warehouse=None)


@pytest.fixture
def failing_client():
    return EarthRangerBackends(api=_FailingApi(), warehouse=None)


def test_builtin_roles_then_declared_then_inferred():
    df = pd.DataFrame({"id": ["1"], "event_type": ["sighting"], "Species": ["Lion"], "note": ["x"]})
    declared = [
        {
            "name": "Species",
            "kind": "category",
            "label": "Species",
            "key": "species",
            "source": "earthranger",
            "options": [{"value": "Lion", "raw": "lion"}],
        }
    ]
    out = {c["name"]: c for c in describe_columns(df, table_type="patrol_events", declared=declared)}
    assert (out["id"]["role"], out["id"]["source"]) == ("event_id", "builtin")
    assert out["Species"]["source"] == "earthranger"
    assert (out["note"]["kind"], out["note"]["source"]) == ("text", "inferred")
    assert list(out) == ["id", "event_type", "Species", "note"]


def test_patrol_type_options_hold_display_names(fake_client):
    assert get_type_options(fake_client)["patrol_type"] == [{"value": "Foot Patrol", "raw": "foot", "declared": True}]


def test_event_type_options_hold_the_stored_value(fake_client):
    assert get_type_options(fake_client)["event_type"] == [{"value": "sighting", "raw": "sighting", "declared": True}]


def test_type_options_are_set_on_the_matching_builtin_columns(fake_client):
    df = pd.DataFrame({"patrol_type": ["Foot Patrol"], "patrol_type__value": ["foot"]})
    out = {
        c["name"]: c for c in describe_columns(df, table_type="patrol_legs", type_options=get_type_options(fake_client))
    }
    assert out["patrol_type"]["options"] == [{"value": "Foot Patrol", "raw": "foot", "declared": True}]
    df = pd.DataFrame({"event_type": ["sighting"]})
    out = describe_columns(df, table_type="patrol_events", type_options=get_type_options(fake_client))[0]
    assert out["options"] == [{"value": "sighting", "raw": "sighting", "declared": True}]


def test_type_lists_that_cannot_be_read_are_empty(failing_client):
    assert get_type_options(failing_client) == {"patrol_type": [], "event_type": []}


class _HalfFailingApi(_FakeApi):
    def get_event_types(self):
        raise RuntimeError("boom")


def test_one_type_list_failing_leaves_the_other_intact():
    out = get_type_options(EarthRangerBackends(api=_HalfFailingApi(), warehouse=None))
    assert out == {"patrol_type": [{"value": "Foot Patrol", "raw": "foot", "declared": True}], "event_type": []}


@pytest.mark.parametrize("type_options", [{}, {"patrol_type": [], "event_type": []}])
def test_no_type_options_leave_options_to_the_data(type_options):
    df = pd.DataFrame({"patrol_type": ["Foot Patrol"], "event_type": ["sighting"]})
    out = {c["name"]: c for c in describe_columns(df, table_type="patrol_legs", type_options=type_options)}
    assert out["patrol_type"]["options"] == [{"value": "Foot Patrol", "declared": False}]
    out = describe_columns(df, table_type="patrol_events", type_options=type_options)
    assert out[1]["options"] == [{"value": "sighting", "declared": False}]


def test_unknown_table_type_is_described_by_inference():
    assert describe_columns(pd.DataFrame({"n": [1]}), table_type="table")[0]["source"] == "inferred"


def test_misspelled_table_type_fails_loudly():
    with pytest.raises(Exception, match="unknown table type"):
        describe_columns(pd.DataFrame({"n": [1]}), table_type="patrol_event")


def test_builtin_columns_are_not_mutated(fake_client):
    before = {k: [d.model_dump() for d in v] for k, v in BUILTIN_COLUMNS.items()}
    df = pd.DataFrame({"patrol_type": ["Foot Patrol"], "event_type": ["sighting"]})
    describe_columns(df, table_type="patrol_legs", type_options=get_type_options(fake_client))
    describe_columns(df, table_type="patrol_events", type_options=get_type_options(fake_client))
    assert {k: [d.model_dump() for d in v] for k, v in BUILTIN_COLUMNS.items()} == before


class _InactiveAwareApi:
    def get_patrol_types(self, include_inactive=False):
        values, displays = ["foot"], ["Foot Patrol"]
        if include_inactive:
            values.append("old"), displays.append("Old Patrol")
        return pd.DataFrame({"value": values, "display": displays})


def test_inactive_patrol_types_are_declared_options():
    client = EarthRangerBackends(api=_InactiveAwareApi(), warehouse=None)
    assert {"value": "Old Patrol", "raw": "old", "declared": True} in get_type_options(client)["patrol_type"]


def test_api_without_type_list_methods_gives_two_empty_lists():
    client = EarthRangerBackends(api=object(), warehouse=None)
    assert get_type_options(client) == {"patrol_type": [], "event_type": []}


def _tags(task_func):
    from wt_registry import get_registry

    (entry,) = [
        e
        for e in get_registry().values()
        if e.function_name == task_func.__name__ and e.module_path == task_func.__module__
    ]
    return entry.metadata.tags


def test_only_the_earthranger_reads_are_io_tasks():
    assert "io" in _tags(describe_event_details) and "io" in _tags(get_type_options)
    assert "io" not in _tags(unpack_event_details) and "io" not in _tags(describe_columns)


def _mock_return(task_func):
    from wt_task.testing import create_func_magicmock

    return create_func_magicmock("ecoscope.platform.tasks.data_sets", task_func.__name__)()


def test_io_tasks_have_an_example_return_of_their_return_type():
    import inspect

    from pydantic import TypeAdapter

    for task_func in (describe_event_details, get_type_options):
        example = _mock_return(task_func)
        TypeAdapter(inspect.signature(task_func).return_annotation).validate_python(example, strict=True)
    details = _mock_return(describe_event_details)
    assert details and all(ColumnDescription.model_validate(d).source == "earthranger" for d in details)
    assert any(d["kind"] == "category" and d["options"] for d in details)
    type_options = _mock_return(get_type_options)
    assert set(type_options) == {"patrol_type", "event_type"}
    assert all(ColumnOption.model_validate(o).declared for options in type_options.values() for o in options)


def _io_example(name):
    from importlib.resources import files

    from ecoscope.platform.mock_loaders import load_parquet

    return load_parquet(files("ecoscope.platform.tasks.io") / f"{name}.example-return.parquet")


def _mock_patrol_events():
    from ecoscope.io.earthranger_utils import unpack_events_from_patrols_df

    patrols = _io_example("get-patrols-from-combined-params")
    return unpack_events_from_patrols_df(patrols_df=patrols, event_type=[], drop_null_geometry=True)


@pytest.mark.parametrize("events", [_mock_patrol_events, lambda: _io_example("get-events-from-combined-params")])
def test_the_chain_on_the_example_data_declares_details_and_event_types(events):
    events = events()
    details = _mock_return(describe_event_details)
    unpacked = unpack_event_details(events, details)
    out = {
        c["name"]: c
        for c in describe_columns(
            unpacked, "patrol_events", declared=details, type_options=_mock_return(get_type_options)
        )
    }
    assert all(out[d["name"]]["source"] == "earthranger" for d in details)
    declared_types = {o["value"] for o in out["event_type"]["options"] if o["declared"]}
    assert set(events["event_type"]) <= declared_types


def test_example_event_details_unpack_to_option_titles():
    events = _io_example("get-events-from-combined-params")
    details = _mock_return(describe_event_details)
    unpacked = unpack_event_details(events, details)
    (herd,) = [d for d in details if d["key"] == "herd_type"]
    assert set(unpacked[herd["name"]]) <= {o["value"] for o in herd["options"]}


@pytest.fixture
def named_client(monkeypatch, fake_client):
    class Connection:
        def get_client(self):
            return fake_client

    monkeypatch.setattr(
        "ecoscope.platform.connections.EarthRangerSourceConnection.from_named_connection",
        classmethod(lambda cls, name: Connection()),
    )


def test_describe_event_details_takes_a_skipped_table(schemas, named_client):
    from wt_task import SKIP_SENTINEL, task

    schemas({"sighting": SIGHTING})
    out = task(describe_event_details).validate().call(df=SKIP_SENTINEL, client="er", event_types=["sighting"])
    assert {c["key"] for c in out} == {"species", "number_of_animals", "behaviours", "time"}


def test_unpack_event_details_returns_a_skipped_table_unchanged(schemas):
    from wt_task import SKIP_SENTINEL, task

    schemas({"sighting": SIGHTING})
    columns = describe_event_details(_events([]), client=None, event_types=["sighting"])
    out = task(unpack_event_details).validate().call(df=SKIP_SENTINEL, columns=columns)
    assert isinstance(out, pd.DataFrame) and len(out.columns) == 0 and out.empty


def test_describe_columns_of_a_skipped_table_is_empty():
    from wt_task import SKIP_SENTINEL, task

    out = task(describe_columns).validate().call(df=SKIP_SENTINEL, table_type="patrol_events")
    assert out == []


def test_skipped_events_table_keeps_its_type_through_the_whole_chain(schemas, named_client, tmp_path):
    from wt_task import SKIP_SENTINEL, task

    from ecoscope.platform.tasks.data_sets import apply_processing_steps, gather_data_sets

    schemas({"sighting": SIGHTING})
    details = task(describe_event_details).validate().call(df=SKIP_SENTINEL, client="er", event_types=["sighting"])
    unpacked = task(unpack_event_details).validate().call(df=SKIP_SENTINEL, columns=details)
    columns = task(describe_columns).validate().call(df=unpacked, table_type="patrol_events", declared=details)
    processed = (
        task(apply_processing_steps)
        .validate()
        .call(df=unpacked, table_id="events", root_path=str(tmp_path), columns=columns)
    )
    manifest = (
        task(gather_data_sets)
        .validate()
        .call(
            data_set="patrols",
            tables={"events": {"table_type": "patrol_events", "frame": processed, "allow_generic": True}},
            root_path=str(tmp_path),
        )
    )
    table = manifest.tables["events"]
    assert table.table_type == "patrol_events"
    assert [c.name for c in table.columns] == [d.name for d in BUILTIN_COLUMNS["patrol_events"]]


def test_wire_only_inputs_are_not_in_the_form_schema():
    import inspect

    from wt_registry.jsonschema import jsonschema_from_task_func

    expected = {
        describe_event_details: ({"df", "event_types"}, {"client"}),
        unpack_event_details: ({"df", "columns"}, set()),
        describe_columns: ({"df", "declared", "type_options", "client"}, {"table_type"}),
        get_type_options: (set(), {"client"}),
    }
    for task_func, (hidden, shown) in expected.items():
        properties = jsonschema_from_task_func(task_func)["properties"]
        assert not hidden & set(properties), task_func.__name__
        assert shown <= set(properties), task_func.__name__
    assert "client" not in inspect.signature(describe_columns).parameters
