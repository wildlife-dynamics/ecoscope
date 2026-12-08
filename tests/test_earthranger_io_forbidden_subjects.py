import itertools
import json
import logging
import os
import uuid
import warnings
from typing import Literal
from unittest.mock import patch

import pandas as pd
import pytest
from erclient.client import ERClientException, ERClientPermissionDenied  # type: ignore[import-untyped]

from ecoscope.io.earthranger import EarthRangerIO, SubjectObservationsForbidden
from ecoscope.relocations import Relocations

SUBJECTS = ["s1", "s2", "s3"]

with open(os.path.join(os.path.dirname(__file__), "sample_data", "io", "sample_observation.json")) as f:
    _SAMPLE_OBS = json.load(f)


def _io():
    er = EarthRangerIO.__new__(EarthRangerIO)
    er.sub_page_size = 4000
    er.tcp_limit = 5
    er.logger = logging.getLogger("test")
    return er


def _fake_get(refused: set[str], refuse_on: Literal["count", "page"] = "count", error=None):
    seconds = itertools.count()

    def get(path, params=None, **kwargs):
        _id = params.get("subject_id") or params.get("source_id")
        is_count = params["page_size"] == 1
        if _id in refused and is_count == (refuse_on == "count"):
            raise error or ERClientPermissionDenied("Forbidden.")
        if is_count:
            return {"count": 1}
        obs = dict(_SAMPLE_OBS, id=str(uuid.uuid4()), recorded_at=f"2014-01-23T11:45:{next(seconds) % 60:02d}Z")
        return {"results": [obs]}

    return get


def test_one_refused_subject_is_skipped_and_named():
    er = _io()
    with (
        patch.object(EarthRangerIO, "_get", side_effect=_fake_get({"s2"})),
        pytest.warns(UserWarning, match=r"Skipping subject 'Bull' \(s2\)"),
    ):
        gdf = er.get_subject_observations(
            pd.DataFrame({"id": SUBJECTS, "name": ["Cow", "Bull", "Calf"]}), relocations=False
        )
    assert set(gdf["subject_id"]) == {"s1", "s3"}


def test_refused_subject_without_a_name_is_named_by_id():
    er = _io()
    with (
        patch.object(EarthRangerIO, "_get", side_effect=_fake_get({"s2"})),
        pytest.warns(UserWarning, match=r"Skipping subject s2:"),
    ):
        er.get_subject_observations(
            pd.DataFrame({"id": SUBJECTS, "name": ["Cow", float("nan"), "Calf"]}), relocations=False
        )


def test_one_get_objects_call_per_subject():
    er = _io()
    with (
        patch.object(EarthRangerIO, "_get", side_effect=_fake_get(set())),
        patch.object(EarthRangerIO, "get_objects_multithreaded", wraps=er.get_objects_multithreaded) as multi,
    ):
        gdf = er.get_subject_observations(SUBJECTS, relocations=False)
    assert multi.call_count == 3
    assert set(gdf["subject_id"]) == set(SUBJECTS)


def test_refused_on_page_request_drops_whole_subject():
    er = _io()
    with (
        patch.object(EarthRangerIO, "_get", side_effect=_fake_get({"s2"}, refuse_on="page")),
        pytest.warns(UserWarning, match=r"Skipping subject s2:"),
    ):
        gdf = er.get_subject_observations(SUBJECTS, relocations=False)
    assert set(gdf["subject_id"]) == {"s1", "s3"}


def test_all_refused_raises_subclass_preserving_reason():
    er = _io()
    with (
        patch.object(EarthRangerIO, "_get", side_effect=_fake_get(set(SUBJECTS))),
        pytest.warns(UserWarning),
        pytest.raises(SubjectObservationsForbidden) as e,
    ):
        er.get_subject_observations(SUBJECTS, relocations=False)
    assert isinstance(e.value, ERClientPermissionDenied)
    assert str(e.value) == "Forbidden."
    assert e.value.subject_ids == SUBJECTS
    assert isinstance(e.value.__cause__, ERClientPermissionDenied)


def test_non_permission_errors_propagate():
    er = _io()
    with (
        patch.object(EarthRangerIO, "_get", side_effect=_fake_get({"s2"}, error=ERClientException("500"))),
        pytest.raises(ERClientException) as e,
    ):
        er.get_subject_observations(SUBJECTS, relocations=False)
    assert not isinstance(e.value, ERClientPermissionDenied)


def test_source_ids_refusal_still_raises():
    er = _io()
    with (
        patch.object(EarthRangerIO, "_get", side_effect=_fake_get({"src2"})),
        warnings.catch_warnings(),
        pytest.raises(ERClientPermissionDenied) as e,
    ):
        warnings.simplefilter("error")
        er.get_source_observations(["src1", "src2"], relocations=False)
    assert not isinstance(e.value, SubjectObservationsForbidden)


def _group_subjects(*args, **kwargs):
    return pd.DataFrame({"id": SUBJECTS, "name": ["Cow", "Bull", "Calf"]})


def test_group_with_one_refused_subject_returns_the_rest():
    er = _io()
    with (
        patch.object(EarthRangerIO, "get_subjects", side_effect=_group_subjects),
        patch.object(EarthRangerIO, "_get", side_effect=_fake_get({"s2"})),
        pytest.warns(UserWarning, match=r"Skipping subject 'Bull' \(s2\)"),
    ):
        result = er.get_subjectgroup_observations(subject_group_name="Elephants")
    assert isinstance(result, Relocations)
    assert set(result.gdf["groupby_col"]) == {"s1", "s3"}


@pytest.mark.parametrize(
    "group_kwargs, shown",
    [({"subject_group_name": "Elephants"}, "'Elephants'"), ({"subject_group_id": "g-123"}, "'g-123'")],
)
def test_group_with_every_subject_refused_names_the_group(group_kwargs, shown):
    er = _io()
    with (
        patch.object(EarthRangerIO, "get_subjects", side_effect=_group_subjects),
        patch.object(EarthRangerIO, "_get", side_effect=_fake_get(set(SUBJECTS))),
        pytest.warns(UserWarning),
        pytest.raises(
            ValueError,
            match=rf"every subject in subject group {shown}.*needs permission to view its subjects' observations",
        ) as e,
    ):
        er.get_subjectgroup_observations(**group_kwargs)
    assert isinstance(e.value.__cause__, SubjectObservationsForbidden)


def test_other_permission_errors_are_not_relabelled():
    er = _io()
    with (
        patch.object(EarthRangerIO, "get_subjects", side_effect=_group_subjects),
        patch.object(EarthRangerIO, "_get", side_effect=_fake_get(set())),
        patch.object(EarthRangerIO, "get_subjectsources", side_effect=ERClientPermissionDenied("Forbidden.")),
        pytest.raises(ERClientPermissionDenied),
    ):
        er.get_subjectgroup_observations(subject_group_name="Elephants", include_subjectsource_details=True)
