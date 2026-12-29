"""describe_patrol_details and unpack_patrol_details: a patrol leg's details as one column per
form field, the patrol counterpart of the event detail columns."""

import json

import pandas as pd

from ecoscope.platform.column_roles import ColumnDescription
from ecoscope.platform.connections import EarthRangerBackends
from ecoscope.platform.tasks.data_sets import describe_columns, describe_patrol_details, unpack_patrol_details
from ecoscope.platform.tasks.filter import TimezoneInfo
from tests.platform.tasks.test_data_sets_describe import _assert_round_trips, _mock_return, _tags
from tests.platform.tasks.test_io_patrol_segments_details import FORMS, LEG_FORM, TYPE_FORM, FakeER, _inline

VEHICLE_FORM = "activity/patrols/types/vehicle/schema"
VEHICLE = {
    "json": {
        "properties": {
            "ground": {"title": "Terrain", "type": "string", "anyOf": [_inline(hill="Steep", sand="Sandy")]},
            "station": {"title": "Station", "type": "string"},
            "km_start": {"title": "Km at start", "type": "string"},
            "serviced": {"title": "Serviced", "type": "string", "format": "date"},
        }
    }
}


def _client(er=None):
    return EarthRangerBackends(api=er or FakeER(), warehouse=None)


def _legs(rows, **extra):
    """`rows` of (patrol type, type details, leg details); details are JSON strings, as EarthRanger gives them."""
    return pd.DataFrame(
        {
            "patrol_segment_id": [f"leg{i}" for i in range(len(rows))],
            "patrol_type": [r[0] for r in rows],
            "patrol_type_details": [json.dumps(r[1]) for r in rows],
            "patrol_segment_details": [json.dumps(r[2]) for r in rows],
            **extra,
        }
    )


def _by_name(columns):
    return {c["name"]: c for c in columns}


def test_one_description_per_field_of_the_leg_form_and_the_patrol_type_form():
    out = describe_patrol_details(_legs([("foot", {}, {})]), client=_client())
    assert [(c["name"], c["kind"], c["column"]) for c in out] == [
        ("Armed?", "boolean", "patrol_segment_details"),
        ("Station", "category", "patrol_segment_details"),
        ("Team Leader", "category", "patrol_segment_details"),
        ("Team members", "multi_category", "patrol_segment_details"),
        ("Unlisted staff", "other", "patrol_segment_details"),
        ("Terrain", "category", "patrol_type_details"),
        ("Boat", "text", "patrol_type_details"),
        ("Km at start", "number", "patrol_type_details"),
        ("Reason", "text", "patrol_type_details"),
    ]
    columns = _by_name(out)
    assert all(ColumnDescription.model_validate(c).source == "earthranger" for c in out)
    assert columns["Team members"]["options"] == [
        {"value": "Anna Smith", "raw": "a_smith", "declared": True},
        {"value": "Ben Jones", "raw": "b_jones", "declared": True},
    ]
    assert (columns["Station"]["keys"], columns["Station"]["titles"]) == ({}, {})
    assert columns["Terrain"]["keys"] == {"foot": "terrain"}
    assert columns["Terrain"]["titles"] == {"foot": {"hill": "Hilly", "flat": "Flat"}}


def test_patrol_types_share_a_title_and_a_leg_form_title_is_not_reused():
    er = FakeER(forms={**FORMS, VEHICLE_FORM: VEHICLE})
    out = _by_name(describe_patrol_details(_legs([("foot", {}, {}), ("vehicle", {}, {})]), client=_client(er)))
    assert out["Terrain"]["keys"] == {"foot": "terrain", "vehicle": "ground"}
    assert [o["value"] for o in out["Terrain"]["options"]] == ["Flat", "Hilly", "Sandy", "Steep"]
    assert out["Km at start"]["kind"] == "text"  # a number on one form, text on the other
    assert out["Station"]["column"] == "patrol_segment_details"
    assert (out["Station (2)"]["column"], out["Station (2)"]["keys"]) == ("patrol_type_details", {"vehicle": "station"})


def test_unpack_gives_each_leg_its_own_forms_answers():
    er = FakeER(forms={**FORMS, VEHICLE_FORM: VEHICLE})
    legs = _legs(
        [
            (
                "foot",
                {"terrain": "hill", "km_start": 12.5},
                {"armed": True, "station": "hq", "team_members": ["a_smith"]},
            ),
            ("vehicle", {"ground": "hill", "station": "Depot", "serviced": "2026-03-01"}, {"armed": False}),
        ]
    )
    columns = describe_patrol_details(legs, client=_client(er))
    out = unpack_patrol_details(
        legs,
        columns=columns,
        timezone=TimezoneInfo(label="EAT", tzCode="Africa/Nairobi", name="EAT", utc_offset="+03:00"),
    )
    assert not {"patrol_type_details", "patrol_segment_details"} & set(out.columns)
    assert out["Terrain"].tolist() == ["Hilly", "Steep"]
    assert out["Station"].tolist() == ["HQ", None]
    assert out["Station (2)"].tolist() == [None, "Depot"]
    assert out["Armed?"].tolist() == [True, False]
    assert out["Team members"].tolist() == [["Anna Smith"], None]
    assert out["Km at start"].tolist() == [12.5, None]
    assert out["Serviced"].iloc[1] == pd.Timestamp("2026-03-01", tz="+03:00")
    assert [c["name"] for c in columns] == [c for c in out.columns if c not in legs.columns]


def test_the_patrol_type_is_read_from_its_stored_value_once_display_names_are_set():
    legs = _legs([("Foot Patrol", {"terrain": "flat"}, {})], patrol_type__value=["foot"])
    columns = describe_patrol_details(legs, client=_client())
    assert _by_name(columns)["Terrain"]["keys"] == {"foot": "terrain"}
    assert unpack_patrol_details(legs, columns=columns)["Terrain"].tolist() == ["Flat"]


def test_tracks_unpack_with_dict_details_and_repeat_their_legs_answers():
    tracks = pd.DataFrame(
        {
            "patrol_segment_id": ["leg0", "leg0", "leg1"],
            "patrol_type__value": ["foot", "foot", "foot"],
            "patrol_type_details": [{"terrain": "hill"}, {"terrain": "hill"}, None],
            "patrol_segment_details": ['{"station": "hq"}', '{"station": "hq"}', "not json"],
        }
    )
    out = unpack_patrol_details(tracks, columns=describe_patrol_details(tracks, client=_client()))
    assert out["Terrain"].tolist() == ["Hilly", "Hilly", None]
    assert out["Station"].tolist() == ["HQ", "HQ", None]


def test_a_field_titled_as_a_column_of_the_frame_is_numbered():
    legs = _legs([("foot", {}, {"station": "hq"})], Station=["kept"])
    columns = describe_patrol_details(legs, client=_client())
    assert "Station (2)" in _by_name(columns)
    out = unpack_patrol_details(legs, columns=columns)
    assert (out["Station"].tolist(), out["Station (2)"].tolist()) == (["kept"], ["HQ"])


def test_answers_no_form_field_claims_become_columns_named_after_their_key():
    legs = _legs([("foot", {"terrain": "flat", "odometer": 7, "updates": [1]}, {"patrol_segment_id": "x"})])
    out = unpack_patrol_details(legs, columns=describe_patrol_details(legs, client=_client()))
    assert out["odometer"].tolist() == [7]
    assert out["details_patrol_segment_id"].tolist() == ["x"]
    assert "updates" not in out.columns


def test_forms_that_cannot_be_read_describe_nothing_and_keep_the_stored_answers():
    legs = _legs([("foot", {"terrain": "hill"}, {"station": "hq"})])
    er = FakeER(forms={TYPE_FORM: RuntimeError("boom")})
    columns = describe_patrol_details(legs, client=_client(er))
    assert columns == []
    out = unpack_patrol_details(legs, columns=columns)
    assert (out["terrain"].tolist(), out["station"].tolist()) == (["hill"], ["hq"])


def test_a_frame_without_patrol_details_is_left_alone_and_reads_no_form():
    legs = pd.DataFrame({"patrol_segment_id": ["leg0"], "patrol_type": ["foot"]})
    er = FakeER()
    assert describe_patrol_details(legs, client=_client(er)) == []
    assert er.calls == []
    assert unpack_patrol_details(legs, columns=[]) is legs
    empty = pd.DataFrame()
    assert describe_patrol_details(empty, client=_client(er)) == []
    assert unpack_patrol_details(empty, columns=[]) is empty


def test_legs_with_no_rows_are_still_described_from_the_leg_form():
    legs = _legs([])
    er = FakeER()
    columns = describe_patrol_details(legs, client=_client(er))
    assert {c["column"] for c in columns} == {"patrol_segment_details"}
    assert [path for path, _ in er.calls if path.startswith("activity")] == [LEG_FORM]
    out = unpack_patrol_details(legs, columns=columns)
    assert out.empty and "Station" in out.columns


def test_each_form_and_choice_list_is_read_once():
    er = FakeER()
    describe_patrol_details(_legs([("foot", {}, {}), ("foot", {}, {})]), client=_client(er))
    paths = [path for path, _ in er.calls]
    assert len(paths) == len(set(paths))


def test_described_details_declare_the_columns_of_the_legs_table():
    legs = _legs([("foot", {"terrain": "hill"}, {"station": "hq"})])
    declared = describe_patrol_details(legs, client=_client())
    unpacked = unpack_patrol_details(legs, columns=declared)
    columns = _by_name(describe_columns(unpacked, table_type="patrol_legs", declared=declared))
    assert (columns["Terrain"]["kind"], columns["Terrain"]["source"]) == ("category", "earthranger")
    assert [o["value"] for o in columns["Station"]["options"]] == ["HQ"]


def test_only_describing_reads_earthranger_and_has_a_cacheable_example_return():
    assert "io" in _tags(describe_patrol_details) and "io" not in _tags(unpack_patrol_details)
    example = _mock_return(describe_patrol_details)
    assert {c["column"] for c in example} == {"patrol_segment_details", "patrol_type_details"}
    assert all(ColumnDescription.model_validate(c).source == "earthranger" for c in example)
    _assert_round_trips(describe_patrol_details, example)


def test_wire_only_inputs_are_not_in_the_form_schema():
    from wt_registry.jsonschema import jsonschema_from_task_func

    assert set(jsonschema_from_task_func(describe_patrol_details)["properties"]) == {"client"}
    assert not set(jsonschema_from_task_func(unpack_patrol_details).get("properties", {}))
