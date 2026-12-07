import uuid

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
import pandera.api.pandas.container
import pytest
from pydantic import TypeAdapter, ValidationError
from shapely.geometry import LineString, Point

from ecoscope.platform.annotations import EmptyDataFrame
from ecoscope.platform.schemas import (
    EventGDF,
    EventGDFSchema,
    EventsWithDisplayNamesGDF,
    EventsWithDisplayNamesGDFSchema,
    PatrolObservationsGDF,
    PatrolsDF,
    RegionsGDF,
    RelocationsGDFSchema,
    StrictEventsGDFSchema,
    StrictPatrolObservationsGDFSchema,
    StrictSubjectGroupObservationsGDFSchema,
    SubjectGroupObservationsGDF,
    TrajectoryGDF,
    _events_optional_columns,
    _patrol_obs_optional_columns,
    _subject_group_obs_optional_columns,
    _validate_df_columns_are_timezone_aware,
)


def test_subjectgroupobservations_schema():
    ta = TypeAdapter(SubjectGroupObservationsGDF)

    gdf_without_null = gpd.GeoDataFrame(
        {
            "groupby_col": ["A", "B"],
            "fixtime": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "junk_status": [False, False],
            "extra__subject__name": ["Test", float("nan")],
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
        }
    )

    result = ta.validate_python(gdf_without_null)
    allowed_missing_columns = [
        "extra__subject__name",
        "extra__subject__subject_subtype",
        "extra__subject__sex",
    ]
    assert all(col in result for col in allowed_missing_columns)
    # `extra__subject__additional` is optional too, but is deliberately not placeholder-
    # injected: consumers parse it, and "None" is not parseable.
    assert "extra__subject__additional" not in result
    assert result.extra__subject__name.to_list() == ["Test", "None"]
    assert result.extra__subject__subject_subtype.to_list() == ["None", "None"]
    assert result.extra__subject__sex.to_list() == ["None", "None"]

    gdf_with_null = gpd.GeoDataFrame(
        {
            "groupby_col": ["A", "B"],
            "fixtime": pd.to_datetime(["2024-01-01", "2025-01-01"]),
            "junk_status": [False, False],
            "geometry": [Point(0.0, 0.0), None],
        }
    )
    with pytest.raises(ValidationError):
        ta.validate_python(gdf_with_null)

    gdf_with_missing_column = gpd.GeoDataFrame(
        {
            "groupby_col": ["A", "B"],
            # "fixtime": pd.to_datetime(["2024-01-01", "2025-01-01"]),
            "junk_status": [False, False],
            "geometry": [Point(0.0, 0.0), None],
        }
    )
    with pytest.raises(ValidationError):
        ta.validate_python(gdf_with_missing_column)

    gdf_with_naive_timestamp = gpd.GeoDataFrame(
        {
            "groupby_col": ["A", "B"],
            "fixtime": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=False),
            "junk_status": [False, False],
            "extra__subject__name": ["Test", float("nan")],
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
        }
    )

    with pytest.raises(ValidationError):
        ta.validate_python(gdf_with_naive_timestamp)


def test_events_schema():
    ta = TypeAdapter(EventGDF)

    gdf_without_null = gpd.GeoDataFrame(
        {
            "id": ["A", "B"],
            "event_type": ["Type1", "Type2"],
            "time": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
            "reported_by": [None, {"name": "some_subject"}],
        }
    )

    result = ta.validate_python(gdf_without_null)
    allowed_missing_columns = [
        "event_category",
        "reported_by",
    ]
    assert [col in result for col in allowed_missing_columns]
    assert result.event_category.to_list() == ["None", "None"]
    assert result.reported_by.to_list() == [
        {"name": "None"},
        {"name": "some_subject"},
    ]

    gdf_with_null = gpd.GeoDataFrame(
        {
            "id": ["A", "B"],
            "event_type": ["Type1", "Type2"],
            "time": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "geometry": [Point(0.0, 0.0), None],
        }
    )
    # This should pass since we allow null geometry in events
    ta.validate_python(gdf_with_null)

    gdf_with_missing_column = gpd.GeoDataFrame(
        {
            "id": ["A", "B"],
            # "event_type": ["Type1", "Type2"],
            "time": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "geometry": [Point(0.0, 0.0), None],
        }
    )
    with pytest.raises(ValidationError):
        ta.validate_python(gdf_with_missing_column)

    gdf_with_naive_timestamp = gpd.GeoDataFrame(
        {
            "id": ["A", "B"],
            "event_type": ["Type1", "Type2"],
            "time": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=False),
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
            "reported_by": [None, {"name": "some_subject"}],
        }
    )

    with pytest.raises(ValidationError):
        ta.validate_python(gdf_with_naive_timestamp)


def test_patrol_obs_schema():
    ta = TypeAdapter(PatrolObservationsGDF)

    gdf = gpd.GeoDataFrame(
        {
            "groupby_col": ["A", "B"],
            "fixtime": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "junk_status": [False, False],
            "patrol_serial_number": [1234, float("nan")],
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
        }
    )
    result = ta.validate_python(gdf)
    allowed_missing_columns = [
        "patrol_type__value",
        "patrol_serial_number",
        "patrol_status",
        "patrol_subject",
    ]
    assert [col in result for col in allowed_missing_columns]
    assert result.patrol_type__value.to_list() == ["None", "None"]
    assert result.patrol_serial_number.to_list() == [
        "1234",
        "None",
    ]  # Ensure type coercion on this column explicitly
    assert result.patrol_status.to_list() == ["None", "None"]
    assert result.patrol_subject.to_list() == ["None", "None"]

    gdf_with_null = gpd.GeoDataFrame(
        {
            "groupby_col": ["A", "B"],
            "fixtime": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "junk_status": [False, False],
            "extra__patrol_type__value": ["Test", float("nan")],
            "geometry": [Point(0.0, 0.0), None],
        }
    )
    with pytest.raises(ValidationError):
        ta.validate_python(gdf_with_null)

    gdf_with_missing_column = gpd.GeoDataFrame(
        {
            "groupby_col": ["A", "B"],
            "fixtime": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            # "junk_status": [False, False],
            "extra__patrol_type__value": ["Test", float("nan")],
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
        }
    )
    with pytest.raises(ValidationError):
        ta.validate_python(gdf_with_missing_column)

    gdf_with_naive_timestamp = gpd.GeoDataFrame(
        {
            "groupby_col": ["A", "B"],
            "fixtime": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=False),
            "junk_status": [False, False],
            "extra__subject__name": ["Test", float("nan")],
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
        }
    )

    with pytest.raises(ValidationError):
        ta.validate_python(gdf_with_naive_timestamp)


def test_patrol_and_subject_obs_are_relocs():
    subject_obs = gpd.GeoDataFrame(
        {
            "groupby_col": ["A", "B"],
            "fixtime": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "junk_status": [False, False],
            "extra__subject__name": ["Test", float("nan")],
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
        }
    )
    validated_subject_obs = TypeAdapter(SubjectGroupObservationsGDF).validate_python(subject_obs)

    patrol_obs = gpd.GeoDataFrame(
        {
            "groupby_col": ["A", "B"],
            "fixtime": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "junk_status": [False, False],
            "extra__subject__name": ["Test", float("nan")],
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
        }
    )
    validated_patrol_obs = TypeAdapter(SubjectGroupObservationsGDF).validate_python(patrol_obs)

    RelocationsGDFSchema.validate(validated_subject_obs)
    RelocationsGDFSchema.validate(validated_patrol_obs)


def test_patrols_schema():
    ta = TypeAdapter(PatrolsDF)
    df = pd.DataFrame(
        {
            "id": ["1234", "5678"],
            "state": ["done", "done"],
            "serial_number": [1234, 4567],
            "patrol_segments": [{}, {}],
        }
    )
    ta.validate_python(df)

    df_with_null = gpd.GeoDataFrame(
        {
            "id": ["1234", "5678"],
            "state": ["done", None],
            "serial_number": [1234, 4567],
            "patrol_segments": [{}, {}],
        }
    )
    with pytest.raises(ValidationError):
        ta.validate_python(df_with_null)

    df_with_missing_column = gpd.GeoDataFrame(
        {
            "id": ["1234", "5678"],
            "state": ["done", "done"],
            # "serial_number": [1234, 4567],
            "patrol_segments": [{}, {}],
        }
    )
    with pytest.raises(ValidationError):
        ta.validate_python(df_with_missing_column)


def test_trajectory_schema():
    ta = TypeAdapter(TrajectoryGDF)

    gdf_without_null = gpd.GeoDataFrame(
        index=pd.Index(data=["A", "B"], name="id"),
        data={
            "groupby_col": ["Type1", "Type2"],
            "segment_start": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "segment_end": pd.to_datetime(["2024-01-02", "2025-01-02"], utc=True),
            "timespan_seconds": [86400.0, 86400.0],
            "dist_meters": [12000.0, 15000.0],
            "speed_kmhr": [0.5, 0.625],
            "heading": [11.1, 23.4],
            "junk_status": [False, False],
            "geometry": [
                LineString([[0, 0], [1, 0], [1, 1]]),
                LineString([[10, 11], [11, 13], [15, 20]]),
            ],
        },
    )
    ta.validate_python(gdf_without_null)

    gdf_with_missing_column = gdf_without_null.drop(columns=["groupby_col"])
    with pytest.raises(ValidationError):
        ta.validate_python(gdf_with_missing_column)

    gdf_with_naive_segment_start = gdf_without_null.copy()
    gdf_with_naive_segment_start["segment_start"] = gdf_with_naive_segment_start["segment_start"].apply(
        lambda x: x.replace(tzinfo=None)
    )
    with pytest.raises(ValidationError):
        ta.validate_python(gdf_with_naive_segment_start)

    gdf_with_naive_segment_end = gdf_without_null.copy()
    gdf_with_naive_segment_end["segment_end"] = gdf_with_naive_segment_end["segment_start"].apply(
        lambda x: x.replace(tzinfo=None)
    )
    with pytest.raises(ValidationError):
        ta.validate_python(gdf_with_naive_segment_end)


def test_events_schema_with_display_names():
    ta = TypeAdapter(EventsWithDisplayNamesGDF)

    event_gdf = gpd.GeoDataFrame(
        {
            "id": ["A", "B"],
            "event_type": ["Type1", "Type2"],
            "event_type_display": ["Type One", "Type Two"],
            "time": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
            "reported_by": [None, {"name": "some_subject"}],
        }
    )
    ta.validate_python(event_gdf)

    gdf_with_missing_column = event_gdf.drop(columns=["event_type_display"])
    with pytest.raises(ValidationError):
        ta.validate_python(gdf_with_missing_column)


def test_regions_schema():
    ta = TypeAdapter(RegionsGDF)

    regions = gpd.GeoDataFrame(
        {
            "pk": [str(uuid.uuid4()), str(uuid.uuid4())],
            "name": ["", "Feature 2"],
            "short_name": ["Feat 1", ""],
            "feature_type": [str(uuid.uuid4()), str(uuid.uuid4())],
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
            "metadata": [
                {"id": "1234", "display_name": "group name"},
                {"id": "1234", "display_name": "group name"},
            ],
        }
    )
    ta.validate_python(regions)


def _subject_obs_frame():
    return gpd.GeoDataFrame(
        {
            "groupby_col": ["A", "B"],
            "fixtime": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "junk_status": [False, False],
            "extra__subject__name": ["Test", float("nan")],
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
        }
    )


def _patrol_obs_frame():
    return gpd.GeoDataFrame(
        {
            "groupby_col": ["A", "B"],
            "fixtime": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "junk_status": [False, False],
            "patrol_serial_number": [1234, float("nan")],
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
        }
    )


def _events_frame():
    return gpd.GeoDataFrame(
        {
            "id": ["A", "B"],
            "event_type": ["Type1", "Type2"],
            "time": pd.to_datetime(["2024-01-01", "2025-01-01"], utc=True),
            "geometry": [Point(0.0, 0.0), Point(100.0, 50.0)],
            "reported_by": [None, {"name": "some_subject"}],
        }
    )


def _events_with_display_names_frame():
    df = _events_frame()
    df["event_type_display"] = ["Type One", "Type Two"]
    return df


def _legacy_patrol_fill(df):
    df = _patrol_obs_optional_columns(df)
    # The patrol-serial coercion that used to run as its own AfterValidator; idempotent on strings.
    df.patrol_serial_number = df.patrol_serial_number.apply(lambda x: str(int(x) if isinstance(x, float) else str(x)))
    return df


_STRICT_TYPES = pytest.mark.parametrize(
    "alias, base_schema, strict_schema, fill, frame_factory",
    [
        (
            SubjectGroupObservationsGDF,
            RelocationsGDFSchema,
            StrictSubjectGroupObservationsGDFSchema,
            _subject_group_obs_optional_columns,
            _subject_obs_frame,
        ),
        (
            PatrolObservationsGDF,
            RelocationsGDFSchema,
            StrictPatrolObservationsGDFSchema,
            _legacy_patrol_fill,
            _patrol_obs_frame,
        ),
        (EventGDF, EventGDFSchema, StrictEventsGDFSchema, _events_optional_columns, _events_frame),
        (
            EventsWithDisplayNamesGDF,
            EventsWithDisplayNamesGDFSchema,
            StrictEventsGDFSchema,
            _events_optional_columns,
            _events_with_display_names_frame,
        ),
    ],
    ids=["subject_group_obs", "patrol_obs", "events", "events_with_display_names"],
)


@_STRICT_TYPES
def test_validation_leaves_caller_unchanged(alias, base_schema, strict_schema, fill, frame_factory):
    df = frame_factory()
    snapshot = df.copy(deep=True)
    TypeAdapter(alias).validate_python(df)
    pd.testing.assert_frame_equal(df, snapshot)


@_STRICT_TYPES
def test_validation_matches_legacy_two_pass(alias, base_schema, strict_schema, fill, frame_factory):
    legacy = strict_schema.validate(fill(base_schema.validate(frame_factory())))
    pd.testing.assert_frame_equal(TypeAdapter(alias).validate_python(frame_factory()), legacy)


@_STRICT_TYPES
def test_validation_runs_one_pandera_pass(alias, base_schema, strict_schema, fill, frame_factory, mocker):
    ta = TypeAdapter(alias)
    spy = mocker.spy(pandera.api.pandas.container.DataFrameSchema, "validate")
    ta.validate_python(frame_factory())
    assert spy.call_count == 1


def test_union_failed_member_does_not_leak_columns():
    df = _subject_obs_frame()
    df["patrol_subject"] = [1, 2]
    snapshot = df.copy(deep=True)
    out = TypeAdapter(PatrolObservationsGDF | SubjectGroupObservationsGDF).validate_python(df)
    for col in ["patrol_type__value", "patrol_status", "patrol_serial_number"]:
        assert col not in out
        assert col not in df
    pd.testing.assert_frame_equal(df, snapshot)


def test_empty_frame_falls_through_to_empty_member():
    out = TypeAdapter(SubjectGroupObservationsGDF | EmptyDataFrame).validate_python(gpd.GeoDataFrame())
    assert out.empty


_TIMES = ["2024-01-01", "2025-01-01"]


@pytest.mark.parametrize(
    "column, expected",
    [
        pytest.param(pd.to_datetime(_TIMES, utc=True), True, id="tz-aware"),
        pytest.param(pd.to_datetime(_TIMES), False, id="naive"),
        pytest.param(pd.Series(list(pd.to_datetime(_TIMES, utc=True)), dtype=object), False, id="object-of-aware"),
        pytest.param(pd.Series(pd.to_datetime(_TIMES, utc=True)).astype("datetime64[us, UTC]"), False, id="aware-us"),
        pytest.param(pd.Series([], dtype="datetime64[ns]"), True, id="empty-naive"),
    ],
)
def test_timezone_aware_check_is_a_dtype_check(column, expected, mocker):
    df = pd.DataFrame({"t": column})
    spy = mocker.spy(pd.Series, "apply")
    assert _validate_df_columns_are_timezone_aware(df, ["t"]) is expected
    assert spy.call_count == 0
