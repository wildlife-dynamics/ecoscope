import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ecoscope.platform.column_roles import ColumnDescription
from ecoscope.platform.column_slots import ColumnSlot, resolve_slots

CASES = json.loads((Path(__file__).parent / "data" / "slot_cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_resolve_slots_matches_shared_cases(case):
    slots = [ColumnSlot(**s) for s in case["slots"]]
    columns = [ColumnDescription(label=c["name"], source="inferred", **c) for c in case["columns"]]
    resolved, problems = resolve_slots(slots, columns, case["chosen"])
    assert resolved == case["resolved"]
    assert [p.model_dump() for p in problems] == case["problems"]


def test_label_defaults_from_the_slot_name():
    assert ColumnSlot(slot="sum_value", kind="number").label == "Sum value"


def test_slot_name_must_be_a_plain_identifier():
    with pytest.raises(ValidationError):
        ColumnSlot(slot="Bad Name", kind="number")


def test_a_slot_takes_a_list_of_kinds():
    assert ColumnSlot(slot="x", kind=["time", "number"]).kind == ["time", "number"]


@pytest.mark.parametrize("kinds", [[], ["time"], ["time", "time"]])
def test_a_list_of_kinds_needs_two_distinct_kinds(kinds):
    with pytest.raises(ValidationError):
        ColumnSlot(slot="x", kind=kinds)


@pytest.mark.parametrize("extra", [{}, {"optional": True, "default": "kind"}])
def test_a_choice_only_slot_is_optional_and_has_no_default(extra):
    with pytest.raises(ValidationError):
        ColumnSlot(slot="color_by", kind="category", choice_only=True, **extra)
