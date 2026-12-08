"""Shared fixtures for the platform task tests.

The warehouse observations table factory lives here rather than in the individual
warehouse test modules: it is built against ``OBSERVATIONS_SCHEMA__ECOSCOPE_SLIM_V1``,
and ``pa.table(..., schema=...)`` raises ``KeyError`` for any schema field it is not
given an array for. That broke every copy of this helper when v0.0.22 added
``subject_additional`` and again when v0.0.28 added the promoted subject fields, so
the factory now null-fills any schema field it does not set explicitly.
"""

from datetime import datetime, timezone

import pytest


@pytest.fixture
def warehouse_observations_table():
    """Callable building a ``pa.Table`` shaped like ``ERWarehouseClient`` observations.

    ``fixtimes`` are emitted in the order given, which is what lets callers simulate the
    warehouse returning rows in an arbitrary order; omit them for one fix per subject a
    minute apart. ``additional`` is one value per row for ``extra__subject__additional``
    -- pass None for an all-null column, which is what the warehouse serves when the
    caller does not set ``include_subject_additional``. ``sex`` likewise fills
    ``extra__subject__sex``; the other promoted subject fields are always null.
    """

    def _make(subject_ids=("s1", "s2"), fixtimes=None, sources=None, additional=None, sex=None):
        import geoarrow.pyarrow as ga  # type: ignore[import-untyped]
        import pyarrow as pa
        from ecoscope_earthranger_io_core.arrow import (
            OBSERVATIONS_SCHEMA__ECOSCOPE_SLIM_V1,
        )
        from shapely.geometry import Point

        subject_ids = list(subject_ids)
        n = len(subject_ids)
        if fixtimes is None:
            fixtimes = [datetime(2015, 1, 1, minute=i, tzinfo=timezone.utc) for i in range(n)]
        if sources is None:
            sources = [f"source-{s}" for s in subject_ids]

        columns = {
            "geometry": ga.array([Point(37.5 + i * 0.001, -2.5).wkb for i in range(n)]),
            "fixtime": pa.array(list(fixtimes), type=pa.timestamp("ns", tz="UTC")),
            "groupby_col": pa.array(subject_ids, type=pa.string()),
            # Duplicates groupby_col, matching what the warehouse serves: io-core
            # v0.0.23 added this so the subject id survives under the name the
            # EarthRanger API path uses (`subject__id`, once `extra__` is stripped).
            "extra__subject__id": pa.array(subject_ids, type=pa.string()),
            "extra__subject__name": pa.array([f"subj-{s}" for s in subject_ids], type=pa.string()),
            "extra__subject__subject_subtype": pa.array(["elephant"] * n, type=pa.string()),
            "extra__subject__additional": pa.array(
                list(additional) if additional is not None else [None] * n,
                type=pa.string(),
            ),
            "extra__source": pa.array(list(sources), type=pa.string()),
            "junk_status": pa.array([False] * n, type=pa.bool_()),
            "extra__subject__sex": pa.array(list(sex) if sex is not None else [None] * n, type=pa.string()),
        }
        for field in OBSERVATIONS_SCHEMA__ECOSCOPE_SLIM_V1:
            columns.setdefault(field.name, pa.nulls(n, type=field.type))
        return pa.table(columns, schema=OBSERVATIONS_SCHEMA__ECOSCOPE_SLIM_V1)

    return _make


@pytest.fixture
def mixed_df():
    """One column of each dtype sanitize has to handle, nested and mixed-type objects included."""
    import numpy as np
    import pandas as pd

    return pd.DataFrame(
        {
            "i": [1, 2, 3, 4],
            "f": [1.5, 2.5, np.nan, 4.0],
            "dt": pd.date_range("2024-01-01", periods=4, freq="h"),
            "b": [True, False, True, False],
            "cat": pd.Categorical(["a", "b", "a", "c"]),
            "spa": pd.array(["x", None, "z", "w"], dtype="string[pyarrow]"),
            "spy": pd.array(["x", "y", None, "w"], dtype="string[python]"),
            "lists": [[1, 2], [], None, ["a"]],
            "dicts": [{"k": 1}, None, {"k": [1, 2]}, {}],
            "sets": [{1, 2}, set(), None, {3}],
            "bytes": [b"ab", "c", None, b"\xff"],
            "int_none": [1, None, 3, 4],
            "float_obj": pd.Series([1.5, 2.0, None, 3.25], dtype=object),
            "bool_none": [True, None, False, None],
            "int_str": [1, "two", 3, None],
            "all_none": [None, None, None, None],
        }
    )


@pytest.fixture
def mixed_geo_df(mixed_df):
    """`mixed_df` with geometry and a repeated index label."""
    import geopandas as gpd  # type: ignore[import-untyped]
    from shapely.geometry import Point

    return gpd.GeoDataFrame(
        mixed_df.set_axis([0, 0, 1, 2]),
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2), Point(3, 3)],
        crs="EPSG:4326",
    )


@pytest.fixture
def dwh_events_enabled(monkeypatch):
    """Pin DWH_EVENTS_ENABLED on, regardless of the ambient environment."""
    monkeypatch.setenv("DWH_EVENTS_ENABLED", "true")


# Marks a test as exercising the DWH-backed event or patrol path, and pins the kill
# switch on for it: a deployment-style DWH_EVENTS_ENABLED=false in the developer's or
# CI's environment must not silently reroute these to the ER API and fail them.
requires_dwh_events = pytest.mark.usefixtures("dwh_events_enabled")
