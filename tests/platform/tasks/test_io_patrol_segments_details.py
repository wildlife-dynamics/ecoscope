"""process_patrol_segments_details: patrol leg details resolved to field titles and display
names, the patrol counterpart of process_events_details. Forms are synthetic, shaped like
EarthRanger's patrol type form and shared leg form (both served on v1 only)."""

import copy
import json
from contextlib import contextmanager

import pandas as pd
import pytest

from ecoscope.platform.connections import EarthRangerBackends
from ecoscope.platform.tasks.io import process_patrol_segments_details

TYPE_FORM = "activity/patrols/types/foot/schema"
LEG_FORM = "activity/patrols/segments/types/default/schema"
MEMBERS = "schemas/choices.json?field=members"
LEADERS = "schemas/choices.json?field=leaders"


def _ref(field):
    return {"$ref": f"/api/v2.0/schemas/choices.json?field={field}"}


def _inline(**choices):
    return {"oneOf": [{"const": k, "title": v} for k, v in choices.items()]}


FORMS = {
    TYPE_FORM: {
        "json": {
            "properties": {
                "terrain": {"title": "Terrain", "type": "string", "anyOf": [_inline(hill="Hilly", flat="Flat")]},
                # EarthRanger's placeholder for a choice list with no choices on the site
                "boat": {
                    "title": "Boat",
                    "anyOf": [{"title": "Empty schema", "description": "Data not available", "oneOf": [False]}],
                },
                "km_start": {"title": "Km at start", "type": "number"},
            },
            "allOf": [{"if": {}, "then": {"properties": {"reason": {"title": "Reason", "type": "string"}}}}],
        }
    },
    LEG_FORM: {
        "json": {
            "properties": {
                "armed": {"title": "Armed?", "type": "boolean"},
                "station": {"title": "Station", "type": "string", "anyOf": [_inline(hq="HQ")]},
                "team_leader": {"title": "Team Leader", "type": "string", "anyOf": [_ref("leaders")]},
                "team_members": {
                    "title": "Team members",
                    "type": "array",
                    "items": {"type": "string", "anyOf": [_ref("members")]},
                },
                "others": {
                    "title": "Unlisted staff",
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"title": "Name", "type": "string"},
                            "org": {"title": "Organisation", "anyOf": [_inline(parks="Parks Service")]},
                        },
                    },
                },
            }
        }
    },
}
CHOICES = {
    MEMBERS: {"oneOf": [{"const": "a_smith", "title": "Anna Smith"}, {"const": "b_jones", "title": "Ben Jones"}]},
    LEADERS: {"oneOf": [{"const": "jdoe", "title": "Jane Doe"}]},
}


class FakeER:
    """EarthRanger API double: forms answer on v1, choice lists on v2, anything else 404s."""

    def __init__(self, forms=None, choices=None, inactive_types=()):
        self.forms = FORMS if forms is None else forms
        self.choices = CHOICES if choices is None else choices
        self.inactive_types = inactive_types  # their forms 404 without include_inactive=true
        self.calls: list[tuple[str, bool]] = []
        self._v2 = False

    @contextmanager
    def _use_v2_api(self):
        previous, self._v2 = self._v2, True
        try:
            yield
        finally:
            self._v2 = previous

    def _get(self, path, params=None, **kwargs):
        from ecoscope.io.earthranger import ERClientNotFound  # type: ignore[import-untyped]

        self.calls.append((path, self._v2))
        found = (self.choices if self._v2 else self.forms).get(path)
        hidden = any(path == f"activity/patrols/types/{t}/schema" for t in self.inactive_types)
        if hidden and (params or {}).get("include_inactive") != "true":
            found = None
        if found is None:
            raise ERClientNotFound(f"404: {path}")
        if isinstance(found, Exception):
            raise found
        return copy.deepcopy(found)  # a fresh document per request, like the API


def _run(df, er=None, **kwargs):
    er = er or FakeER()
    return process_patrol_segments_details(df=df, client=EarthRangerBackends(api=er, warehouse=None), **kwargs), er


def _legs(type_details=None, segment_details=None, patrol_type="foot", n=1):
    return pd.DataFrame(
        {
            "patrol_segment_id": [f"leg{i}" for i in range(n)],
            "patrol_type": [patrol_type] * n,
            "patrol_type_details": [json.dumps(type_details or {})] * n,
            "patrol_segment_details": [json.dumps(segment_details or {})] * n,
        }
    )


LEG = {
    "armed": True,
    "station": "hq",
    "team_leader": "jdoe",
    "team_members": ["a_smith", "b_jones"],
    "others": [{"name": "Lozano", "org": "parks"}],
}


def test_resolves_shared_leg_form_to_titles_and_names():
    out, _ = _run(_legs(segment_details=LEG))
    assert json.loads(out["patrol_segment_details"].iloc[0]) == {
        "Armed?": True,
        "Station": "HQ",
        "Team Leader": "Jane Doe",
        "Team members": ["Anna Smith", "Ben Jones"],
        "Unlisted staff": [{"Name": "Lozano", "Organisation": "Parks Service"}],
    }


def test_resolves_patrol_type_form_with_conditional_fields():
    out, _ = _run(_legs(type_details={"terrain": "hill", "km_start": 12.5, "reason": "routine"}))
    assert json.loads(out["patrol_type_details"].iloc[0]) == {
        "Terrain": "Hilly",
        "Km at start": 12.5,
        "Reason": "routine",
    }


def test_output_stays_json_strings_and_keeps_non_ascii():
    forms = json.loads(json.dumps(FORMS))
    forms[LEG_FORM]["json"]["properties"]["station"]["anyOf"] = [_inline(hq="Estación Central")]
    out, _ = _run(_legs(segment_details={"station": "hq"}), FakeER(forms=forms))
    raw = out["patrol_segment_details"].iloc[0]
    assert isinstance(raw, str) and "Estación Central" in raw


def test_empty_choice_placeholder_and_unknown_codes_keep_the_stored_value():
    out, _ = _run(_legs(type_details={"boat": "yacare", "terrain": "swamp"}, segment_details={"team_members": ["zz"]}))
    assert json.loads(out["patrol_type_details"].iloc[0]) == {"Boat": "yacare", "Terrain": "swamp"}
    assert json.loads(out["patrol_segment_details"].iloc[0]) == {"Team members": ["zz"]}


def test_keys_not_in_the_form_pass_through():
    out, _ = _run(_legs(segment_details={"retired_field": 3, "station": "hq"}))
    assert json.loads(out["patrol_segment_details"].iloc[0]) == {"Station": "HQ", "retired_field": 3}


def test_map_to_titles_false_keeps_keys():
    out, _ = _run(_legs(segment_details={"station": "hq", "team_leader": "jdoe"}), map_to_titles=False)
    assert json.loads(out["patrol_segment_details"].iloc[0]) == {"station": "HQ", "team_leader": "Jane Doe"}


def test_ordered_follows_the_form_order():
    details = {"team_leader": "jdoe", "armed": False}
    out, _ = _run(_legs(segment_details=details))
    assert list(json.loads(out["patrol_segment_details"].iloc[0])) == ["Armed?", "Team Leader"]
    out, _ = _run(_legs(segment_details=details), ordered=False)
    assert list(json.loads(out["patrol_segment_details"].iloc[0])) == ["Team Leader", "Armed?"]


def test_forms_on_v1_choice_lists_on_v2_and_each_fetched_once():
    out, er = _run(_legs(type_details={"terrain": "flat"}, segment_details=LEG, n=3))
    assert sorted(set(er.calls)) == sorted({(TYPE_FORM, False), (LEG_FORM, False), (MEMBERS, True), (LEADERS, True)})
    assert len(er.calls) == 4  # one fetch per form and per choice list, for all three legs
    assert json.loads(out["patrol_type_details"].iloc[2]) == {"Terrain": "Flat"}


def test_uses_the_type_value_after_display_names_were_added():
    df = _legs(type_details={"terrain": "hill"}, patrol_type="Foot Patrol")
    df["patrol_type__value"] = "foot"
    out, er = _run(df)
    assert json.loads(out["patrol_type_details"].iloc[0]) == {"Terrain": "Hilly"}
    assert (TYPE_FORM, False) in er.calls
    assert out["patrol_type"].iloc[0] == "Foot Patrol"


def test_deactivated_patrol_type_form_is_still_read():
    out, _ = _run(_legs(type_details={"terrain": "hill"}), FakeER(inactive_types=("foot",)))
    assert json.loads(out["patrol_type_details"].iloc[0]) == {"Terrain": "Hilly"}


def test_unreachable_forms_keep_details_as_stored():
    er = FakeER(forms={LEG_FORM: RuntimeError("500")})
    df = _legs(type_details={"terrain": "hill"}, segment_details={"station": "hq"})
    out, _ = _run(df, er)
    assert out["patrol_type_details"].tolist() == df["patrol_type_details"].tolist()
    assert out["patrol_segment_details"].tolist() == df["patrol_segment_details"].tolist()


def test_unreachable_choice_list_keeps_codes_but_titles_resolve():
    out, _ = _run(_legs(segment_details={"team_members": ["a_smith"], "station": "hq"}), FakeER(choices={}))
    assert json.loads(out["patrol_segment_details"].iloc[0]) == {"Station": "HQ", "Team members": ["a_smith"]}


def test_choice_list_shared_by_both_forms_is_fetched_once():
    forms = json.loads(json.dumps(FORMS))
    forms[TYPE_FORM]["json"]["properties"]["guide"] = {"title": "Guide", "anyOf": [_ref("members")]}
    out, er = _run(
        _legs(type_details={"guide": "b_jones"}, segment_details={"team_members": ["a_smith"]}), FakeER(forms)
    )
    assert json.loads(out["patrol_type_details"].iloc[0]) == {"Guide": "Ben Jones"}
    assert json.loads(out["patrol_segment_details"].iloc[0]) == {"Team members": ["Anna Smith"]}
    assert er.calls.count((MEMBERS, True)) == 1


def test_choice_list_given_as_enum_and_enum_names():
    choices = {**CHOICES, LEADERS: {"enum": ["jdoe"], "enumNames": ["Jane Doe"]}}
    out, _ = _run(_legs(segment_details={"team_leader": "jdoe"}), FakeER(choices=choices))
    assert json.loads(out["patrol_segment_details"].iloc[0]) == {"Team Leader": "Jane Doe"}


def test_entries_in_any_of_that_are_not_objects_are_skipped():
    forms = json.loads(json.dumps(FORMS))
    forms[LEG_FORM]["json"]["properties"]["station"]["anyOf"] = [False, _inline(hq="HQ")]
    out, _ = _run(_legs(segment_details={"station": "hq"}), FakeER(forms))
    assert json.loads(out["patrol_segment_details"].iloc[0]) == {"Station": "HQ"}


def test_event_forms_share_the_choice_lookup():
    from ecoscope.platform.tasks.io._earthranger import _fetch_v2_schema

    event_form = {"json": {"properties": {"who": {"title": "Who", "anyOf": [_ref("members"), _inline(x="X")]}}}}
    er = FakeER(choices={**CHOICES, "activity/eventtypes/sighting/schema": event_form})
    schema = _fetch_v2_schema(EarthRangerBackends(api=er, warehouse=None), "sighting")
    assert schema["properties"]["who"]["enumNames"] == {"a_smith": "Anna Smith", "b_jones": "Ben Jones", "x": "X"}


def test_no_details_fetches_nothing():
    df = _legs()
    df.loc[0, "patrol_type_details"] = None
    out, er = _run(df)
    assert er.calls == []
    assert out["patrol_segment_details"].iloc[0] == "{}" and out["patrol_type_details"].iloc[0] is None


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame(),
        pd.DataFrame({"patrol_segment_id": ["a"], "patrol_type": ["foot"]}),  # patrol forms off: no columns
    ],
    ids=["empty", "no_details_columns"],
)
def test_frames_without_details_are_returned_unchanged(df):
    out, er = _run(df)
    assert out.equals(df) and er.calls == []


def test_missing_patrol_type_and_bad_json_are_left_alone():
    df = pd.concat([_legs(type_details={"terrain": "hill"}, patrol_type=None), _legs(segment_details=LEG)])
    df.iloc[1, df.columns.get_loc("patrol_segment_details")] = "not json"
    out, er = _run(df.reset_index(drop=True))
    assert out["patrol_type_details"].iloc[0] == json.dumps({"terrain": "hill"})
    assert out["patrol_segment_details"].iloc[1] == "not json"
    assert not any(path == TYPE_FORM for path, _ in er.calls)


def test_dict_details_stay_dicts():
    df = _legs()
    df["patrol_segment_details"] = [{"station": "hq"}]
    out, _ = _run(df)
    assert out["patrol_segment_details"].iloc[0] == {"Station": "HQ"}


def test_input_frame_is_not_mutated():
    df = _legs(segment_details={"station": "hq"})
    before = df.copy()
    _run(df)
    pd.testing.assert_frame_equal(df, before)


def test_example_return_parquet():
    from importlib.resources import files

    df = pd.read_parquet(files("ecoscope.platform.tasks.io") / "process-patrol-segments-details.example-return.parquet")
    assert {"patrol_segment_id", "patrol_type", "patrol_segment_details", "patrol_type_details"} <= set(df.columns)
    assert json.loads(df["patrol_segment_details"].iloc[0]) == {"Weather": "Dry"}
