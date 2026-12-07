from unittest.mock import patch

import pytest

from ecoscope.io.earthranger import EarthRangerIO

MISSING_TAIL = (
    "not found in EarthRanger, or not visible to this user. "
    "It may have been renamed or deleted; re-select it in the workflow."
)


def _io():
    er = EarthRangerIO.__new__(EarthRangerIO)
    er.tcp_limit = 1
    er.sub_page_size = 100
    return er


@pytest.mark.parametrize("name", ["Elephants", "Rhino's", "Elephants - North"])
def test_get_subjects_missing_group_names_it(name):
    er = _io()
    with patch.object(EarthRangerIO, "_get", return_value=[]):
        with pytest.raises(ValueError) as exc:
            er.get_subjects(subject_group_name=name)
    assert str(exc.value) == f"Subject group {name!r} {MISSING_TAIL}"
    assert isinstance(exc.value.__cause__, IndexError)


def test_get_subjects_resolves_group_name_to_id():
    er = _io()
    with (
        patch.object(EarthRangerIO, "_get", return_value=[{"id": "g1"}]) as get,
        patch.object(EarthRangerIO, "get_objects_multithreaded", return_value=[]) as objs,
    ):
        er.get_subjects(subject_group_name="Elephants")
    assert get.call_args.kwargs["params"]["group_name"] == "Elephants"
    assert objs.call_args.kwargs["subject_group"] == "g1"
    assert "group_name" not in objs.call_args.kwargs
