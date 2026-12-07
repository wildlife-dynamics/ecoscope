"""Unit tests for `get_subjects_last_location`: one row per subject in a group, with when
and where it last reported.

They use a mocked EarthRanger API client (no live server), so they are NOT marked ``io``
and run in the default test job.
"""

from importlib.resources import files
from unittest.mock import MagicMock

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
import pytest
from pydantic import TypeAdapter
from shapely.geometry import Point

from ecoscope.io.earthranger import EarthRangerIO
from ecoscope.platform.annotations import AnyGeoDataFrame
from ecoscope.platform.connections import EarthRangerBackends
from ecoscope.platform.mock_loaders import load_parquet
from ecoscope.platform.tasks.io import get_subjects_last_location
from ecoscope.platform.tasks.transformation import map_columns

ADDED = {"subject_subtype_display", "last_position_date", "geometry"}
# What a workflow keeps with `map_columns`, whatever EarthRanger sent.
KEEP = ["name", "subject_subtype_display", "is_active", "last_position_date", "geometry"]


def _position(lon, lat):
    """`last_position` as the subjects API serves it: a GeoJSON feature."""
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]}, "properties": {}}


def _subjects(*rows):
    """rows: (name, subtype, is_active, last_position_date, (lon, lat) | None)."""
    return pd.DataFrame(
        [
            {
                "id": f"id-{name}",
                "name": name,
                "subject_type": "wildlife",
                "subject_subtype": subtype,
                "is_active": active,
                "last_position_date": when,
                "last_position": None if where is None else _position(*where),
                "additional": {},
            }
            for name, subtype, active, when, where in rows
        ]
    )


SUBTYPES = [
    {"value": "lion", "display": "Lion", "subject_type": "wildlife"},
    {"value": "er_mobile", "display": "ER Mobile", "subject_type": "person"},
]


def _api(subjects, subtypes=SUBTYPES):
    api = MagicMock()
    api.get_subjects.return_value = subjects
    api.get_subject_subtypes.return_value = pd.DataFrame(subtypes)
    return api


def _run(api, **kwargs):
    return get_subjects_last_location(EarthRangerBackends(api=api, warehouse=None), "Lions", **kwargs)


def test_one_row_per_subject_with_its_last_location():
    api = _api(
        _subjects(
            ("Kito", "lion", True, "2026-11-08T13:49:00Z", (37.3291, -2.37001)),
            ("Ranger 4", "er_mobile", True, "2026-12-01T21:33:00+00:00", (37.72245, -2.67907)),
        )
    )
    out = _run(api)
    assert ADDED <= set(out.columns)
    assert {"id", "subject_type", "is_active", "additional"} <= set(out.columns)  # EarthRanger's fields pass through
    assert "last_position" not in out.columns  # replaced by the point geometry
    assert isinstance(out, gpd.GeoDataFrame) and out.crs.to_epsg() == 4326
    assert out["name"].tolist() == ["Kito", "Ranger 4"]
    assert out["subject_subtype_display"].tolist() == ["Lion", "ER Mobile"]
    assert out["last_position_date"].tolist() == [
        pd.Timestamp("2026-11-08T13:49:00Z"),
        pd.Timestamp("2026-12-01T21:33:00Z"),
    ]
    assert str(out["last_position_date"].dt.tz) == "UTC"
    assert out.geometry.iloc[0].equals(Point(37.3291, -2.37001))


def test_never_reported_subject_is_kept_without_time_or_place():
    out = _run(_api(_subjects(("Tag D", "lion", True, None, None))))
    assert out["name"].tolist() == ["Tag D"]
    assert pd.isna(out["last_position_date"].iloc[0])
    assert out.geometry.iloc[0] is None or out.geometry.iloc[0].is_empty


def test_passes_group_and_inactive_flag():
    api = _api(_subjects(("Kito", "lion", True, "2026-11-08T13:49:00Z", (37.3291, -2.37001))))
    _run(api)
    api.get_subjects.assert_called_once_with(subject_group_name="Lions", include_inactive=False)
    _run(api, include_inactive=True)
    api.get_subjects.assert_called_with(subject_group_name="Lions", include_inactive=True)


def test_empty_group_gives_empty_frame():
    out = _run(_api(pd.DataFrame()))
    assert out.empty and isinstance(out, gpd.GeoDataFrame)
    # map_columns gives a workflow its columns even when there were no subjects.
    assert list(map_columns(out, retain_columns=KEEP, raise_if_not_found=False).columns) == KEEP


def test_missing_fields_come_back_empty():
    subjects = _subjects(("Kito", "lion", True, "2026-11-08T13:49:00Z", (37.3291, -2.37001)))
    out = _run(_api(subjects.drop(columns=["subject_subtype", "is_active"])))
    assert out["subject_subtype_display"].isna().all()
    kept = map_columns(out, retain_columns=KEEP, raise_if_not_found=False)
    assert list(kept.columns) == KEEP and kept["is_active"].isna().all()


def test_unknown_group_is_a_clear_error():
    api = _api(pd.DataFrame())
    api.get_subjects.side_effect = KeyError("`group_name` not found")
    with pytest.raises(ValueError, match="Subject group 'Lions' was not found"):
        _run(api)


def test_subtype_names_fall_back_to_the_key():
    api = _api(_subjects(("Kito", "lion", True, "2026-11-08T13:49:00Z", (37.3291, -2.37001))))
    api.get_subject_subtypes.side_effect = RuntimeError("subjectsubtypes/ unavailable")
    assert _run(api)["subject_subtype_display"].tolist() == ["lion"]


def test_unlisted_subtype_falls_back_to_the_key():
    api = _api(_subjects(("Truck 2", "pickup", True, "2026-12-03T15:13:00Z", (37.53741, -2.39467))))
    assert _run(api)["subject_subtype_display"].tolist() == ["pickup"]


def test_output_matches_declared_return_type():
    out = _run(_api(_subjects(("Kito", "lion", True, "2026-11-08T13:49:00Z", (37.3291, -2.37001)))))
    TypeAdapter(AnyGeoDataFrame).validate_python(out)


def test_mock_io_example_return_loads():
    example = load_parquet(files("ecoscope.platform.tasks.io") / "get-subjects-last-location.example-return.parquet")
    assert ADDED <= set(example.columns) and "last_position" not in example.columns
    assert isinstance(example, gpd.GeoDataFrame) and len(example) > 0
    TypeAdapter(AnyGeoDataFrame).validate_python(example)


def test_get_subject_subtypes_reads_the_subtypes_list():
    io = MagicMock()
    io._get.return_value = SUBTYPES
    out = EarthRangerIO.get_subject_subtypes(io)
    io._get.assert_called_once_with("subjectsubtypes/")
    assert out[["value", "display"]].values.tolist() == [["lion", "Lion"], ["er_mobile", "ER Mobile"]]


def test_bare_api_client_still_works():
    api = MagicMock(spec=EarthRangerIO)
    api.server, api.token = "https://example.pamdas.org", None
    api.get_subjects.return_value = _subjects(("Kito", "lion", True, "2026-11-08T13:49:00Z", (37.3291, -2.37001)))
    api.get_subject_subtypes.return_value = pd.DataFrame(SUBTYPES)
    with pytest.deprecated_call():
        out = get_subjects_last_location(api, "Lions")
    assert out["subject_subtype_display"].tolist() == ["Lion"]
