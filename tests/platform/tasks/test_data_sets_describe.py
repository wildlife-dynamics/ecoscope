import pandas as pd
import pytest

from ecoscope.platform.column_roles import BUILTIN_COLUMNS, ColumnDescription, ColumnOption
from ecoscope.platform.connections import EarthRangerBackends
from ecoscope.platform.tasks.data_sets._describe import (
    add_details_to_patrol_events,
    describe_columns,
    describe_event_details,
    get_type_options,
    set_event_display_names,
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


def test_one_description_per_field_title_with_options_sorted(schemas):
    schemas({"sighting": SIGHTING})
    out = {c["key"]: c for c in describe_event_details(_events([["1", "sighting", "t", {}]]), client=None)}
    assert (out["species"]["name"], out["species"]["kind"]) == ("Species", "category")
    assert out["species"]["keys"] == {"sighting": "species"}
    assert out["species"]["options"] == [
        {"value": "Leopard", "raw": "leopard", "declared": True},
        {"value": "Lion", "raw": "lion", "declared": True},
    ]
    assert out["number_of_animals"]["kind"] == "number"
    assert out["behaviours"]["kind"] == "multi_category"
    assert all(c["source"] == "earthranger" for c in out.values())


def test_one_key_under_two_titles_gives_two_columns_each_read_for_its_own_type(schemas):
    schemas({"sighting": SIGHTING, "carcass": CARCASS})
    df = _events([["1", "sighting", "t", {"species": "lion"}], ["2", "carcass", "t", {"species": "hyena"}]])
    columns = describe_event_details(df, client=None)
    out = {c["name"]: c for c in columns}
    assert (out["Animal"]["keys"], out["Species"]["keys"]) == ({"carcass": "species"}, {"sighting": "species"})
    assert out["Number of Animals"]["kind"] == "text"  # kinds disagree
    assert out["Number of Animals"]["keys"] == {"carcass": "number_of_animals", "sighting": "number_of_animals"}
    unpacked = unpack_event_details(df, columns)
    assert unpacked["Species"].tolist() == ["Lion", None]
    assert unpacked["Animal"].tolist() == [None, "Hyena"]


def _field(title, enum=None):
    return {"title": title, "type": "string", **({"enumNames": enum} if enum else {})}


SPECIES_BY_TYPE = {
    "wildlife_sighting_rep": {
        "properties": {"wildlifesightingrep_species": _field("Species", {"lion": "Lion", "eland": "eland"})}
    },
    "hwc_rep": {
        "properties": {
            "hwcrep_species": _field("Species", {"elephant": "Elephant", "lion": "Lion"}),
            "hwcrep_propertydamage": _field("Property Damage"),
            "hwcrep_propertydamagetype": _field("Property Damage", {"crop": "Crops"}),
        },
        "ordered_keys": ["hwcrep_species", "hwcrep_propertydamage", "hwcrep_propertydamagetype"],
    },
    "injured_animal_rep": {"properties": {"injuredanimalrep_keyspecies": _field("Species", {"rhino": "Rhino"})}},
}


def test_same_title_across_event_types_is_one_column_read_from_each_key(schemas):
    schemas(SPECIES_BY_TYPE)
    df = _events(
        [
            ["1", "wildlife_sighting_rep", "t", {"wildlifesightingrep_species": "eland"}],
            ["2", "hwc_rep", "t", {"hwcrep_species": "elephant", "hwcrep_propertydamage": "yes"}],
            ["3", "injured_animal_rep", "t", {"injuredanimalrep_keyspecies": "rhino"}],
            ["4", "hwc_rep", "t", {"hwcrep_propertydamagetype": "crop"}],
        ]
    )
    columns = describe_event_details(df, client=None)
    assert [c["name"] for c in columns] == ["Species", "Property Damage", "Property Damage (2)"]
    species = columns[0]
    assert species["keys"] == {
        "hwc_rep": "hwcrep_species",
        "injured_animal_rep": "injuredanimalrep_keyspecies",
        "wildlife_sighting_rep": "wildlifesightingrep_species",
    }
    assert species["key"] == "hwcrep_species"
    assert [(o["value"], o["raw"]) for o in species["options"]] == [
        ("eland", "eland"),
        ("Elephant", "elephant"),
        ("Lion", "lion"),
        ("Rhino", "rhino"),
    ]
    out = unpack_event_details(df, columns)
    assert out["Species"].tolist() == ["eland", "Elephant", "Rhino", None]
    assert out["Property Damage"].tolist() == [None, "yes", None, None]
    assert out["Property Damage (2)"].tolist() == [None, None, None, "Crops"]
    assert not {c for c in out.columns if c.startswith("details_") or c.startswith("hwcrep")}


def test_described_columns_keep_the_published_description_shape(schemas):
    schemas(SPECIES_BY_TYPE)
    df = _events([["1", "hwc_rep", "t", {}], ["2", "injured_animal_rep", "t", {}]])
    columns = describe_event_details(df, client=None)
    out = describe_columns(unpack_event_details(df, columns), table_type="patrol_events", declared=columns)
    assert all("keys" not in c for c in out)
    assert ColumnDescription.model_validate(columns[0]).key == "hwcrep_species"


def test_title_clashing_with_a_fixed_column_gets_a_number(schemas):
    schemas({"sighting": SIGHTING})
    out = {c["key"]: c for c in describe_event_details(_events([["1", "sighting", "t", {}]]), client=None)}
    assert out["time"]["name"] == "time (2)"


def test_only_event_types_in_the_table_are_described(schemas):
    schemas({"sighting": SIGHTING, "carcass": CARCASS})
    assert describe_event_details(_events([]), client=None) == []
    out = describe_event_details(_events([["1", "carcass", "t", {}]]), client=None)
    assert [c["name"] for c in out] == ["Animal", "Number of Animals"]


def test_every_schema_field_is_described_even_when_no_event_fills_it(schemas):
    schemas({"sighting": SIGHTING})
    out = describe_event_details(_events([["1", "sighting", "t", None]]), client=None)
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
    assert out["time (2)"].isna().all()


def test_unpack_converts_date_fields_to_the_timezone(schemas):
    from ecoscope.platform.tasks.filter import TimezoneInfo

    schemas({"a": _one_field({"title": "Seen", "type": "string", "format": "date-time"})})
    df = _events([["1", "a", "t", {"k": "2025-01-06T08:00:00Z"}]])
    columns = describe_event_details(df, client=None)
    assert str(unpack_event_details(df, columns)["Seen"].iloc[0]) == "2025-01-06 08:00:00+00:00"
    nairobi = TimezoneInfo(label="Nairobi", tzCode="Africa/Nairobi", name="Nairobi", utc_offset="+03:00")
    assert str(unpack_event_details(df, columns, timezone=nairobi)["Seen"].iloc[0]) == "2025-01-06 11:00:00+03:00"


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
    columns = describe_event_details(_events([["1", "sighting", "t", {}]]), client=None)
    out = unpack_event_details(_events([]), columns)
    assert {"Species", "Number of Animals", "Behaviours", "time (2)"} <= set(out.columns) and len(out) == 0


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
    assert [(o["value"], o["raw"]) for o in out["options"]] == [("Why", "y"), ("X", "x"), ("Y", "y"), ("Z", "z")]


def test_unpack_leaves_cells_raw_for_a_text_description_that_carries_options(schemas):
    schemas({"a": _one_field(_PLAIN), "b": _one_field(_CATEGORY)})
    df = _events([["1", "a", "t", {"k": "x"}], ["2", "b", "t", {"k": "y"}]])
    out = unpack_event_details(df, describe_event_details(df, client=None))
    assert out["K"].tolist() == ["x", "y"]


class _FakeApi:
    def get_patrol_types(self, include_inactive=False):
        return pd.DataFrame({"value": ["foot"], "display": ["Foot Patrol"]}, index=pd.Index(["u1"], name="id"))

    def get_event_types(self, include_inactive=False):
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


def test_event_type_options_hold_display_names(fake_client):
    assert get_type_options(fake_client)["event_type"] == [{"value": "Sighting", "raw": "sighting", "declared": True}]


class _ManyTypesApi:
    def get_patrol_types(self, include_inactive=False):
        return pd.DataFrame({"value": ["v", "f", "a"], "display": ["vehicle", "Foot", "Aerial"]})

    def get_event_types(self, include_inactive=False):
        values, displays = ["snare", "fire", "fire"], ["Snare", "Fire", "Fire"]
        if include_inactive:
            values.append("old"), displays.append("old sighting")
        return pd.DataFrame({"value": values, "display": displays})


def test_type_options_are_sorted_by_value_with_inactive_event_types_once_each():
    out = get_type_options(EarthRangerBackends(api=_ManyTypesApi(), warehouse=None))
    assert [o["value"] for o in out["patrol_type"]] == ["Aerial", "Foot", "vehicle"]
    assert [(o["value"], o["raw"]) for o in out["event_type"]] == [
        ("Fire", "fire"),
        ("old sighting", "old"),
        ("Snare", "snare"),
    ]


def test_type_options_are_set_on_the_matching_builtin_columns(fake_client):
    df = pd.DataFrame({"patrol_type": ["Foot Patrol"], "patrol_type__value": ["foot"]})
    out = {
        c["name"]: c for c in describe_columns(df, table_type="patrol_legs", type_options=get_type_options(fake_client))
    }
    assert out["patrol_type"]["options"] == [{"value": "Foot Patrol", "raw": "foot", "declared": True}]
    df = pd.DataFrame({"event_type": ["sighting"]})
    out = describe_columns(df, table_type="patrol_events", type_options=get_type_options(fake_client))[0]
    assert out["options"] == [
        {"value": "Sighting", "raw": "sighting", "declared": True},
        {"value": "sighting", "declared": False},
    ]


def test_type_lists_that_cannot_be_read_are_empty(failing_client):
    assert get_type_options(failing_client) == {"patrol_type": [], "event_type": [], "event_category": []}


class _HalfFailingApi(_FakeApi):
    def get_event_types(self):
        raise RuntimeError("boom")


def test_one_type_list_failing_leaves_the_other_intact():
    out = get_type_options(EarthRangerBackends(api=_HalfFailingApi(), warehouse=None))
    assert out == {
        "patrol_type": [{"value": "Foot Patrol", "raw": "foot", "declared": True}],
        "event_type": [],
        "event_category": [],
    }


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


def test_api_without_type_list_methods_gives_empty_lists():
    client = EarthRangerBackends(api=object(), warehouse=None)
    assert get_type_options(client) == {"patrol_type": [], "event_type": [], "event_category": []}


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
    assert "io" in _tags(add_details_to_patrol_events)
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
    assert set(type_options) == {"patrol_type", "event_type", "event_category"}
    assert all(ColumnOption.model_validate(o).declared for options in type_options.values() for o in options)


def test_add_details_to_patrol_events_has_an_example_return_of_patrol_events_with_details():
    import geopandas as gpd

    example = _mock_return(add_details_to_patrol_events)
    assert isinstance(example, gpd.GeoDataFrame) and len(example)
    assert {"id", "event_type", "patrol_segment_id", "event_details", "event_category", "reported_by"} <= set(
        example.columns
    )
    assert all(isinstance(d, dict) for d in example["event_details"])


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
    declared_types = {o["raw"] for o in out["event_type"]["options"] if o["declared"]}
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
    assert task(describe_event_details).validate().call(df=SKIP_SENTINEL, client="er") == []


def test_unpack_event_details_returns_a_skipped_table_unchanged(schemas):
    from wt_task import SKIP_SENTINEL, task

    schemas({"sighting": SIGHTING})
    columns = describe_event_details(_events([["1", "sighting", "t", {}]]), client=None)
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
    details = task(describe_event_details).validate().call(df=SKIP_SENTINEL, client="er")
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
        add_details_to_patrol_events: ({"df"}, {"client"}),
        describe_event_details: ({"df"}, {"client"}),
        unpack_event_details: ({"df", "columns", "timezone"}, set()),
        describe_columns: ({"df", "declared", "type_options", "client"}, {"table_type"}),
        get_type_options: (set(), {"client"}),
    }
    for task_func, (hidden, shown) in expected.items():
        properties = jsonschema_from_task_func(task_func)["properties"]
        assert not hidden & set(properties), task_func.__name__
        assert shown <= set(properties), task_func.__name__
    assert "client" not in inspect.signature(describe_columns).parameters


PATROL_EVENT_COLUMNS = [
    "id",
    "serial_number",
    "event_type",
    "title",
    "state",
    "geojson",
    "contains",
    "link",
    "is_collection",
    "priority",
    "updated_at",
    "created_at",
    "patrol_id",
    "patrol_segment_id",
    "patrol_type",
    "patrol_subject",
]


def _patrol_events(ids):
    return pd.DataFrame(
        {c: [f"{c}-{i}" for i in ids] if c != "id" else ids for c in PATROL_EVENT_COLUMNS},
        index=pd.Index([10 + n for n in range(len(ids))]),
    )


class _EventsApi:
    def __init__(self, known):
        self.known = known
        self.calls = []

    def get_events(self, event_ids, **kwargs):
        self.calls.append((list(event_ids), kwargs))
        rows = [
            {
                "id": i,
                "event_details": {"k": i},
                "event_category": "monitoring",
                "reported_by": {"name": "eco_1"},
                "priority_label": "Amber",
            }
            for i in event_ids
            if i in self.known
        ]
        return pd.DataFrame(rows, columns=["id", "event_details", "event_category", "reported_by", "priority_label"])


def test_patrol_events_get_their_details_by_event_id_in_chunks(caplog):
    import logging

    ids = [f"e{i:03d}" for i in range(120)]
    api = _EventsApi(known=set(ids) - {"e005"})
    df = _patrol_events(ids)
    with caplog.at_level(logging.INFO):
        out = add_details_to_patrol_events(df, client=EarthRangerBackends(api=api, warehouse=None))
    assert [len(c) for c, _ in api.calls] == [50, 50, 20]
    assert all(kw["include_details"] and kw["drop_null_geometry"] is False for _, kw in api.calls)
    assert all(not kw["include_notes"] and not kw["include_related_events"] for _, kw in api.calls)
    assert out.index.tolist() == df.index.tolist() and out["id"].tolist() == ids
    assert list(out.columns) == [
        *PATROL_EVENT_COLUMNS,
        "event_details",
        "event_category",
        "reported_by",
        "priority_label",
    ]
    assert out["priority_label"].iloc[0] == "Amber"
    assert out["event_details"].iloc[0] == {"k": "e000"} and out["reported_by"].iloc[1] == {"name": "eco_1"}
    assert out["event_details"].iloc[5] is None and out["event_category"].iloc[5] is None
    assert "Fetched 119 of 120 patrol events" in caplog.text
    assert "event_details" not in df.columns


def test_patrol_events_that_already_have_details_or_no_rows_are_not_fetched_but_get_reporter_columns():
    api = _EventsApi(known={"e1"})
    client = EarthRangerBackends(api=api, warehouse=None)
    with_details = _patrol_events(["e1"]).assign(event_details=[{"k": "warehouse"}], event_category=["kept"])
    out = add_details_to_patrol_events(with_details, client=client)
    assert out["event_details"].tolist() == [{"k": "warehouse"}] and out["event_category"].tolist() == ["kept"]
    assert out["reported_by"].tolist() == [None] and "reported_by" not in with_details.columns
    empty = add_details_to_patrol_events(pd.DataFrame(columns=PATROL_EVENT_COLUMNS), client=client)
    assert empty.empty and {"event_category", "reported_by"} <= set(empty.columns)
    skipped = pd.DataFrame()
    assert add_details_to_patrol_events(skipped, client=client) is skipped
    assert api.calls == []


class _EventTypesWarehouse:
    def get_event_types(self):
        import pyarrow as pa

        return pa.table({"value": ["fire", "uncategorised"], "category_value": ["monitoring", None]})


def test_warehouse_patrol_events_get_the_category_of_their_type():
    events = _patrol_events(["e1", "e2", "e3"]).assign(
        event_type=["fire", "uncategorised", "unregistered"], event_details=[{}, {}, {}]
    )
    api = _EventsApi(known={"e1"})
    out = add_details_to_patrol_events(events, client=EarthRangerBackends(api=api, warehouse=_EventTypesWarehouse()))
    assert out["event_category"].tolist() == ["monitoring", None, None]
    assert api.calls == [] and "event_category" not in events.columns


def test_warehouse_patrol_events_replace_the_placeholder_category_the_events_schema_fills_in():
    """Unpacked patrol events reach this task with `event_category` set to "None" by `EventGDF`."""
    events = _patrol_events(["e1", "e2", "e3"]).assign(
        event_type=["fire", "uncategorised", "unregistered"],
        event_details=[{}, {}, {}],
        event_category=["None", pd.NA, None],
        reported_by=[{"name": "None"}] * 3,
    )
    api = _EventsApi(known={"e1"})
    out = add_details_to_patrol_events(events, client=EarthRangerBackends(api=api, warehouse=_EventTypesWarehouse()))
    assert out["event_category"].tolist() == ["monitoring", None, None]
    assert api.calls == [] and events["event_category"].iloc[0] == "None"


def test_warehouse_patrol_events_keep_the_categories_they_already_have():
    class _Unused:
        def get_event_types(self):
            raise AssertionError("not needed")

    events = _patrol_events(["e1", "e2"]).assign(
        event_type="fire", event_details=[{}, {}], event_category=["security", "None"]
    )
    out = add_details_to_patrol_events(
        events, client=EarthRangerBackends(api=_EventsApi(known=set()), warehouse=_Unused())
    )
    assert out["event_category"].tolist() == ["security", "None"]


def test_warehouse_patrol_events_come_without_categories_when_the_event_types_cannot_be_read(caplog):
    class _Failing:
        def get_event_types(self):
            raise ConnectionError("warehouse unavailable")

    events = _patrol_events(["e1", "e2"]).assign(event_type="fire", event_details=[{}, {}])
    out = add_details_to_patrol_events(
        events, client=EarthRangerBackends(api=_EventsApi(known=set()), warehouse=_Failing())
    )
    assert len(out) == 2 and out["event_category"].isna().all()
    assert "Could not read event types" in caplog.text


def test_patrol_events_none_of_which_are_returned_get_null_reporter_columns_that_extract_reads():
    from ecoscope.platform.tasks.transformation import extract_value_from_json_column

    out = add_details_to_patrol_events(
        _patrol_events(["e1", "e2"]), client=EarthRangerBackends(api=_EventsApi(known=set()), warehouse=None)
    )
    assert out["event_category"].tolist() == [None, None] and out["reported_by"].tolist() == [None, None]
    named = extract_value_from_json_column(
        out, column_name="reported_by", field_name_options=["name"], output_type="string", output_column_name="name"
    )
    assert named["name"].tolist() == [None, None]


def test_patrol_events_partly_returned_have_none_not_nan_for_the_rest():
    out = add_details_to_patrol_events(
        _patrol_events(["e1", "e2"]), client=EarthRangerBackends(api=_EventsApi(known={"e1"}), warehouse=None)
    )
    assert out["reported_by"].tolist() == [{"name": "eco_1"}, None]
    assert out["event_details"].tolist() == [{"k": "e1"}, None]


def test_fetched_patrol_event_details_flow_through_describe_and_unpack(schemas):
    schemas({"event_type-e1": {"properties": {"k": {"title": "K", "type": "string"}}}})
    client = EarthRangerBackends(api=_EventsApi(known={"e1"}), warehouse=None)
    events = add_details_to_patrol_events(_patrol_events(["e1"]), client=client)
    out = unpack_event_details(events, describe_event_details(events, client=None))
    assert out["K"].tolist() == ["e1"] and "event_details" not in out.columns


def test_patrol_event_details_keep_existing_values_for_ids_not_returned_and_the_crs():
    import geopandas as gpd
    from shapely.geometry import Point

    frame = _patrol_events(["e1", "e2"]).assign(event_category=["kept", "kept"], reported_by=[None, "old"])
    gdf = gpd.GeoDataFrame(frame, geometry=[Point(0, 0), Point(1, 1)], crs="EPSG:4326")
    out = add_details_to_patrol_events(gdf, client=EarthRangerBackends(api=_EventsApi(known={"e1"}), warehouse=None))
    assert isinstance(out, gpd.GeoDataFrame) and out.crs == "EPSG:4326"
    assert out["event_category"].tolist() == ["monitoring", "kept"]
    assert out["reported_by"].tolist() == [{"name": "eco_1"}, "old"]


SEX_A = {"properties": {"a_sex": {"title": "Sex", "type": "string", "enumNames": {"m": "Male", "f": "Female"}}}}
SEX_B = {"properties": {"b_sex": {"title": "Sex", "type": "string", "enumNames": {"male": "Male", "m": "Medium"}}}}


def test_choice_codes_are_titled_by_their_own_event_type(schemas):
    schemas({"a": SEX_A, "b": SEX_B})
    df = _events([["1", "a", "t", {"a_sex": "m"}], ["2", "b", "t", {"b_sex": "male"}], ["3", "b", "t", {"b_sex": "m"}]])
    columns = describe_event_details(df, client=None)
    (sex,) = columns
    assert sex["titles"] == {"a": {"m": "Male", "f": "Female"}, "b": {"male": "Male", "m": "Medium"}}
    assert [o["value"] for o in sex["options"]] == ["Female", "Male", "Medium"]
    assert unpack_event_details(df, columns)["Sex"].tolist() == ["Male", "Male", "Medium"]


def test_multi_choice_codes_are_titled_by_their_own_event_type(schemas):
    def multi(key, names):
        return {"properties": {key: {"title": "Tags", "type": "array", "items": {"enumNames": names}}}}

    schemas({"a": multi("a_tags", {"m": "Male"}), "b": multi("b_tags", {"m": "Medium", "x": "X"})})
    df = _events([["1", "a", "t", {"a_tags": ["m"]}], ["2", "b", "t", {"b_tags": ["m", "x"]}]])
    out = unpack_event_details(df, describe_event_details(df, client=None))
    assert out["Tags"].tolist() == [["Male"], ["Medium", "X"]]


def test_date_only_fields_keep_their_day_in_a_negative_offset_timezone(schemas):
    from ecoscope.platform.tasks.filter import TimezoneInfo

    schemas({"a": _one_field({"title": "Day", "type": "string", "format": "date"})})
    df = _events([["1", "a", "t", {"k": "2025-01-06"}]])
    bogota = TimezoneInfo(label="Bogota", tzCode="America/Bogota", name="Bogota", utc_offset="-05:00")
    out = unpack_event_details(df, describe_event_details(df, client=None), timezone=bogota)
    assert str(out["Day"].iloc[0]) == "2025-01-06 00:00:00-05:00"


def test_date_and_date_time_values_merged_in_one_column_both_convert(schemas):
    from ecoscope.platform.tasks.filter import TimezoneInfo

    schemas(
        {
            "a": _one_field({"title": "When", "type": "string", "format": "date"}),
            "b": _one_field({"title": "When", "type": "string", "format": "date-time"}),
        }
    )
    df = _events([["1", "a", "t", {"k": "2025-01-06"}], ["2", "b", "t", {"k": "2025-01-06T03:00:00Z"}]])
    bogota = TimezoneInfo(label="Bogota", tzCode="America/Bogota", name="Bogota", utc_offset="-05:00")
    out = unpack_event_details(df, describe_event_details(df, client=None), timezone=bogota)
    assert [str(v) for v in out["When"]] == ["2025-01-06 00:00:00-05:00", "2025-01-05 22:00:00-05:00"]


def test_updates_in_api_event_details_do_not_become_a_column():
    unpacked = unpack_event_details(
        _io_example("get-events-from-combined-params"), _mock_return(describe_event_details)
    )
    assert "updates" not in unpacked.columns and not any("updates" in str(c) for c in unpacked.columns)


def test_a_key_claimed_only_by_another_event_type_stays_as_its_own_column(schemas):
    schemas({"a": _one_field(_PLAIN), "b": _one_field({"title": "Other", "type": "string"})})
    df = _events([["1", "a", "t", {"k": "x"}], ["2", "c", "t", {"k": "stale"}]])
    out = unpack_event_details(df, describe_event_details(df, client=None))
    assert out["K"].tolist() == ["x", None]
    assert out["k"].tolist() == [None, "stale"]


def test_rows_without_an_event_type_are_read_through_the_first_key(schemas):
    schemas({"a": _one_field(_CATEGORY)})
    columns = describe_event_details(_events([["1", "a", "t", {}]]), client=None)
    df = _events([["1", None, "t", {"k": "x"}]])
    assert unpack_event_details(df, columns)["K"].tolist() == ["X"]
    no_type = df.drop(columns="event_type")
    assert unpack_event_details(no_type, columns)["K"].tolist() == ["X"]


def test_kind_conflict_keeps_the_options_and_leaves_cells_raw(schemas):
    schemas({"a": _one_field(_CATEGORY), "b": _one_field({"title": "K", "type": "number"})})
    df = _events([["1", "a", "t", {"k": "x"}], ["2", "b", "t", {"k": 3}]])
    (column,) = describe_event_details(df, client=None)
    assert column["kind"] == "text" and [o["raw"] for o in column["options"]] == ["x", "y"]
    assert unpack_event_details(df, [column])["K"].tolist() == ["x", 3]


class _ClashingTypesApi:
    def get_patrol_types(self, include_inactive=False):
        return pd.DataFrame({"value": [], "display": []})

    def get_event_types(self, include_inactive=False):
        return pd.DataFrame(
            {
                "value": ["fire_rep", "fire_v2", "snare"],
                "display": ["Fire", "Fire", "Snare"],
                "category": [{"value": "security"}, "monitoring", {"value": "security"}],
            }
        )

    def get_event_categories(self, include_inactive=False):
        return [{"value": "security", "display": "Security"}, {"value": "monitoring", "display": "Monitoring"}]


def test_event_type_names_shared_by_several_types_get_their_category():
    out = get_type_options(EarthRangerBackends(api=_ClashingTypesApi(), warehouse=None))["event_type"]
    assert [(o["value"], o["raw"]) for o in out] == [
        ("Fire (Monitoring)", "fire_v2"),
        ("Fire (Security)", "fire_rep"),
        ("Snare", "snare"),
    ]


def test_event_type_names_stay_plain_when_categories_cannot_be_read():
    class Api(_ClashingTypesApi):
        def get_event_categories(self, include_inactive=False):
            raise RuntimeError("boom")

    out = get_type_options(EarthRangerBackends(api=Api(), warehouse=None))["event_type"]
    assert [o["value"] for o in out] == ["Fire", "Fire", "Snare"]


TYPE_OPTIONS = {
    "patrol_type": [],
    "event_category": [{"value": "Security", "raw": "security", "declared": True}],
    "event_type": [
        {"value": "Fire (Security)", "raw": "fire_rep", "declared": True},
        {"value": "Snare", "raw": "snare", "declared": True},
    ],
}


def test_event_type_display_names_come_from_the_type_options():
    import geopandas as gpd
    from shapely.geometry import Point

    df = gpd.GeoDataFrame(
        {"event_type": ["snare", "fire_rep", "orphan", None]},
        geometry=[Point(i, 0) for i in range(4)],
        crs="EPSG:4326",
        index=[7, 3, 9, 1],
    )
    out = set_event_display_names(df, TYPE_OPTIONS)
    assert out["event_type"].tolist() == ["Snare", "Fire (Security)", "orphan", None]
    assert out["event_type__value"].tolist() == ["snare", "fire_rep", "orphan", None]
    assert isinstance(out, gpd.GeoDataFrame) and out.crs == "EPSG:4326" and out.index.tolist() == [7, 3, 9, 1]
    assert df["event_type"].tolist()[0] == "snare" and "event_type__value" not in df.columns
    assert set_event_display_names(out, TYPE_OPTIONS)["event_type"].tolist() == out["event_type"].tolist()


def test_event_display_names_leave_frames_without_type_columns_alone():
    bare = pd.DataFrame()
    assert set_event_display_names(bare, TYPE_OPTIONS) is bare
    typeless = pd.DataFrame({"x": [1]})
    assert set_event_display_names(typeless, TYPE_OPTIONS) is typeless
    assert set_event_display_names(pd.DataFrame({"event_type": ["snare"]}), {})["event_type"].tolist() == ["snare"]


def test_event_type_display_names_match_the_declared_options_on_the_mock_events():
    events = set_event_display_names(_mock_patrol_events(), _mock_return(get_type_options))
    declared = {o["value"] for o in _mock_return(get_type_options)["event_type"]}
    assert set(events["event_type"]) <= declared
    out = {c["name"]: c for c in describe_columns(events, "patrol_events", type_options=_mock_return(get_type_options))}
    assert all(o["declared"] for o in out["event_type"]["options"])


def test_set_event_display_names_is_a_pure_task_with_wire_only_inputs():
    from wt_registry.jsonschema import jsonschema_from_task_func

    assert "io" not in _tags(set_event_display_names)
    assert not {"df", "type_options"} & set(jsonschema_from_task_func(set_event_display_names)["properties"])


def test_example_event_details_carry_keys_and_titles():
    details = _mock_return(describe_event_details)
    assert all(isinstance(d["keys"], dict) and isinstance(d["titles"], dict) for d in details)
    (herd,) = [d for d in details if d["key"] == "herd_type"]
    assert herd["titles"]["elephant_sigthing_test"] == {o["raw"]: o["value"] for o in herd["options"]}


def test_event_categories_are_named_from_the_type_options_keeping_the_value():
    df = pd.DataFrame({"event_category": ["security", "orphan", None]}, index=[5, 6, 7])
    out = set_event_display_names(df, TYPE_OPTIONS)
    assert out["event_category"].tolist() == ["Security", "orphan", None]
    assert out["event_category__value"].tolist() == ["security", "orphan", None]
    assert out.index.tolist() == [5, 6, 7]


def test_priority_keeps_earthrangers_number_and_label():
    df = pd.DataFrame({"priority": [0, 300, None], "priority_label": ["Gray", "Urgent", None]})
    out = set_event_display_names(df.assign(event_type="snare"), TYPE_OPTIONS)
    pd.testing.assert_frame_equal(out[["priority", "priority_label"]], df)
    assert "priority__value" not in out.columns


def test_a_full_rerun_changes_nothing():
    import geopandas as gpd
    from shapely.geometry import Point

    df = gpd.GeoDataFrame(
        {
            "event_type": ["snare", "fire_rep"],
            "event_category": ["security", None],
            "priority": [300, 100],
            "priority_label": ["Urgent", None],
        },
        geometry=[Point(0, 0), Point(1, 1)],
        crs="EPSG:4326",
    )
    once = set_event_display_names(df, TYPE_OPTIONS)
    twice = set_event_display_names(once, TYPE_OPTIONS)
    pd.testing.assert_frame_equal(pd.DataFrame(twice), pd.DataFrame(once))
    assert twice.crs == "EPSG:4326"


class _CategoriesApi(_FakeApi):
    def get_event_categories(self, include_inactive=False):
        categories = [{"value": "security", "display": "Security"}, {"value": "admin", "display": "admin tasks"}]
        return categories + ([{"value": "old", "display": "Old"}] if include_inactive else [])


def test_event_category_options_hold_display_names_sorted_with_inactive_ones():
    out = get_type_options(EarthRangerBackends(api=_CategoriesApi(), warehouse=None))["event_category"]
    assert out == [
        {"value": "admin tasks", "raw": "admin", "declared": True},
        {"value": "Old", "raw": "old", "declared": True},
        {"value": "Security", "raw": "security", "declared": True},
    ]


def test_event_category_options_are_set_on_the_builtin_column():
    type_options = get_type_options(EarthRangerBackends(api=_CategoriesApi(), warehouse=None))
    df = set_event_display_names(pd.DataFrame({"event_category": ["security"]}), type_options)
    out = {c["name"]: c for c in describe_columns(df, table_type="events", type_options=type_options)}
    assert [(o["value"], o["declared"]) for o in out["event_category"]["options"]] == [
        ("admin tasks", True),
        ("Old", True),
        ("Security", True),
    ]
    assert out["event_category__value"]["label"] == "Event Category ID"


def test_mock_patrol_events_after_details_are_named_from_the_mock_type_options():
    events = _mock_return(add_details_to_patrol_events)
    type_options = _mock_return(get_type_options)
    out = set_event_display_names(events, type_options)
    declared = {name: {o["value"] for o in type_options[name]} for name in ("event_type", "event_category")}
    assert set(out["event_type"]) <= declared["event_type"]
    assert set(out["event_category"]) <= declared["event_category"]
    pd.testing.assert_series_equal(out["priority"], events["priority"])


def test_an_invalid_date_only_value_leaves_the_column_raw():
    columns = [{"name": "Seen", "kind": "time", "label": "Seen", "key": "d", "source": "earthranger"}]
    df = pd.DataFrame(
        {"event_type": ["sighting", "sighting"], "event_details": [{"d": "2024-02-30"}, {"d": "2024-02-01"}]}
    )
    out = unpack_event_details(df, columns)
    assert out["Seen"].tolist() == ["2024-02-30", "2024-02-01"]


def test_a_boolean_detail_field_is_a_boolean_column(schemas):
    flagged = {
        "properties": {"verified": {"title": "Verified", "type": "boolean"}},
        "ordered_keys": ["verified"],
    }
    schemas({"sighting": flagged})
    df = _events(
        [
            ["1", "sighting", "t", {"verified": True}],
            ["2", "sighting", "t", {"verified": "false"}],
            ["3", "sighting", "t", {}],
        ]
    )
    columns = describe_event_details(df, client=None)
    assert [(c["name"], c["kind"]) for c in columns] == [("Verified", "boolean")]
    out = unpack_event_details(df, columns)
    assert out["Verified"].tolist()[:2] == [True, False] and pd.isna(out["Verified"].iloc[2])
    described = describe_columns(out, table_type="patrol_events", declared=columns)
    assert next(c for c in described if c["name"] == "Verified")["kind"] == "boolean"


def test_events_without_rows_still_gain_the_value_columns():
    empty = pd.DataFrame({"event_type": pd.Series(dtype=object), "event_category": pd.Series(dtype=object)})
    out = set_event_display_names(empty, TYPE_OPTIONS)
    assert list(out.columns) == ["event_type", "event_category", "event_type__value", "event_category__value"]
    assert len(out) == 0
    assert set_event_display_names(pd.DataFrame(), TYPE_OPTIONS).empty


@pytest.mark.parametrize("task_func", [describe_event_details, get_type_options, describe_columns])
def test_describe_tasks_declare_a_cache_codec(task_func):
    from wt_registry import get_registry

    (entry,) = [
        e
        for e in get_registry().values()
        if e.function_name == task_func.__name__ and e.module_path == task_func.__module__
    ]
    assert entry.declares_codec, entry.cache_declaration_error


def _cache_tree(task_func):
    from wt_contracts import declared_structure
    from wt_task.cache import resolve_structure

    tree = resolve_structure(declared_structure(task_func))
    assert tree is not None
    return tree


def _assert_round_trips(task_func, value):
    tree = _cache_tree(task_func)
    back = tree.decode(tree.encode(value))
    assert back == value
    assert tree.digest(back) == tree.digest(value)


def test_described_event_details_round_trip_through_the_cache(schemas):
    schemas({"sighting": SIGHTING, "carcass": CARCASS})
    events = _events([["1", "sighting", "t", {}], ["2", "carcass", "t", {}]])
    described = describe_event_details(events, client=None)
    assert described
    _assert_round_trips(describe_event_details, described)
    _assert_round_trips(describe_event_details, [])


def test_type_options_round_trip_through_the_cache(fake_client):
    _assert_round_trips(get_type_options, get_type_options(fake_client))


def test_described_columns_round_trip_through_the_cache(schemas, fake_client):
    schemas({"sighting": SIGHTING})
    events = _events([["1", "sighting", "t", {}]])
    declared = describe_event_details(events, client=None)
    columns = describe_columns(
        events, table_type="patrol_events", declared=declared, type_options=get_type_options(fake_client)
    )
    assert columns
    _assert_round_trips(describe_columns, columns)


def test_the_example_returns_of_the_io_describe_tasks_round_trip_through_the_cache():
    for task_func in (describe_event_details, get_type_options):
        _assert_round_trips(task_func, _mock_return(task_func))
