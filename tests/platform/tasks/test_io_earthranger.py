import os
from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import MagicMock, call, patch

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
import pytest
from wt_task import task

from ecoscope.platform.annotations import AnyDataFrame  # type: ignore[import-untyped]
from ecoscope.platform.connections import (
    EarthRangerBackends,
    EarthRangerClientProtocol,
    EarthRangerConnection,
    EarthRangerSourceConnection,
)
from ecoscope.platform.tasks.filter._filter import UTC_TIMEZONEINFO, TimeRange
from ecoscope.platform.tasks.io import (
    add_patrol_roster_names,
    add_patrol_team_names,
    download_grouped_event_attachments,
    get_analysis_field_from_event_details,
    get_analysis_field_label_from_event_details,
    get_analysis_field_unit_from_event_details,
    get_category_field_from_event_details,
    get_category_field_label_from_event_details,
    get_choices_from_v2_event_type,
    get_event_type_display_names_from_events,
    get_event_type_from_event_details,
    get_events,
    get_patrol_events,
    get_patrol_events_from_combined_params,
    get_patrol_observations,
    get_patrol_observations_from_combined_params,
    get_patrol_observations_from_patrols_df,
    get_patrol_observations_from_patrols_df_and_combined_params,
    get_patrol_segments_from_patrols_df,
    get_patrols,
    get_patrols_from_combined_params,
    get_spatial_features_group,
    get_subjectgroup_observations,
    process_events_details,
    process_patrol_segments_details,
    set_event_details_params,
    set_patrols_and_patrol_events_params,
    unpack_events_from_patrols_df,
    unpack_events_from_patrols_df_and_combined_params,
)
from ecoscope.platform.tasks.io._earthranger import (
    _EXCLUSION_FILTER_TO_INT,
    CombinedPatrolAndEventsParams,
    _fetch_v2_schema,
    _normalize_v1_schema,
    _resolve_event_details,
)
from ecoscope.platform.tasks.io._persist import _hash_grouper_key

pytestmark = pytest.mark.io


def _source(api=None, warehouse=None):
    """An `EarthRangerBackends` standing in for a resolved data source.

    `api` defaults to a bare mock; `warehouse` stays None for the ER-API path.
    """
    return EarthRangerBackends(api=api if api is not None else MagicMock(), warehouse=warehouse)


@pytest.fixture(scope="session")
def client():
    # Username/password auth, so the warehouse stays None and these exercise the ER API.
    return EarthRangerSourceConnection(
        server=os.environ["EARTHRANGER_SERVER"],
        username=os.environ["EARTHRANGER_USERNAME"],
        password=os.environ["EARTHRANGER_PASSWORD"],
        tcp_limit="5",
        sub_page_size="4000",
    ).get_client()


@pytest.fixture
def mock_empty_client():
    api = MagicMock()
    api.get_patrols.return_value = pd.DataFrame()
    api.get_subjectgroup_observations.return_value = pd.DataFrame()
    api.get_patrol_observations_with_patrol_filter.return_value = pd.DataFrame()
    api.get_patrol_events.return_value = pd.DataFrame()
    api.get_events.return_value = pd.DataFrame()
    api.get_event_types.return_value = pd.DataFrame({"id": ["AAA123"], "value": ["an_event"]})
    return _source(api)


def test_get_subject_group_observations(client):
    result = get_subjectgroup_observations(
        client=client,
        subject_group_name="Ecoscope",
        time_range=TimeRange(
            since=datetime.strptime("2017-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2017-03-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
    )

    assert len(result) > 0
    assert "geometry" in result
    assert "groupby_col" in result
    assert "fixtime" in result
    assert "junk_status" in result


def test_get_patrol_observations():
    """The task-validated entry point strips whitespace from patrol_types before the
    underlying client call. This is the wrapper behavior we want to lock in."""
    mock_client = _make_mock_client()
    mock_client.api.get_patrol_observations_with_patrol_filter.return_value = pd.DataFrame()

    with _patched_named_connection(mock_client):
        task(get_patrol_observations).validate().call(
            client="MEP_DEV",
            time_range={
                "since": "2015-01-01T00:00:00Z",
                "until": "2015-03-01T23:59:59Z",
                "timezone": {
                    "label": "UTC",
                    "tzCode": "UTC",
                    "name": "UTC",
                    "utc": "+00:00",
                },
            },
            patrol_types=["    ecoscope_patrol           "],  # whitespaces are intentional to test stripping
            status=None,
            include_patrol_details=True,
            raise_on_empty=False,
        )

    call_kwargs = mock_client.api.get_patrol_observations_with_patrol_filter.call_args.kwargs
    assert call_kwargs["patrol_type_value"] == ["ecoscope_patrol"]


def test_get_patrol_observations_with_whitespace_in_patrol_types_without_pydantic_validations():
    """Direct (non-task) calls bypass pydantic, so whitespace is passed through as-is to
    the underlying client. This is the complement to the test above: stripping is
    pydantic's responsibility, not the wrapper's."""
    mock_client = _make_mock_client()
    mock_client.api.get_patrol_observations_with_patrol_filter.return_value = pd.DataFrame()

    get_patrol_observations(
        client=mock_client,
        time_range=TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        patrol_types=["    ecoscope_patrol           "],
        status=None,
        include_patrol_details=True,
        raise_on_empty=False,
    )

    call_kwargs = mock_client.api.get_patrol_observations_with_patrol_filter.call_args.kwargs
    assert call_kwargs["patrol_type_value"] == ["    ecoscope_patrol           "]


def test_get_patrol_events(client):
    result = get_patrol_events(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        patrol_types="ecoscope_patrol",
        event_types=[],
        status=None,
    )

    assert len(result) > 0
    assert "id" in result
    assert "event_type" in result
    assert "geometry" in result


def test_get_events(client):
    result = get_events(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        event_types=[
            "hwc_rep",
            "bird_sighting_rep",
            "wildlife_sighting_rep",
            "poacher_camp_rep",
            "fire_rep",
            "injured_animal_rep",
        ],
        event_columns=["id", "time", "event_type", "geometry"],
    )

    assert len(result) > 0
    assert "id" in result
    assert "time" in result
    assert "event_type" in result
    assert "geometry" in result


def test_get_events_with_details(client):
    result = get_events(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        include_details=True,
        include_updates=True,
        include_related_events=True,
        event_types=[
            "hwc_rep",
            "bird_sighting_rep",
            "wildlife_sighting_rep",
            "poacher_camp_rep",
            "fire_rep",
            "injured_animal_rep",
        ],
        event_columns=[
            "id",
            "time",
            "event_type",
            "geometry",
            "event_details",
            "updates",
            "is_linked_to",
        ],
    )

    assert len(result) > 0
    assert "id" in result
    assert "time" in result
    assert "event_type" in result
    assert "geometry" in result
    assert "event_details" in result
    assert "updates" in result
    assert "is_linked_to" in result


def test_get_events_with_event_type_whitespace():
    """Task-validated event_types are stripped of whitespace before the wrapper's
    get_event_types lookup. Verify by mocking get_event_types to return clean values
    and confirming the wrapper resolved IDs (i.e., stripping happened, otherwise
    the .isin() lookup would miss everything)."""
    expected_clean = [
        "hwc_rep",
        "bird_sighting_rep",
        "wildlife_sighting_rep",
        "poacher_camp_rep",
        "fire_rep",
        "injured_animal_rep",
    ]
    event_types_df = pd.DataFrame(
        {
            "id": [f"id-{i}" for i in range(len(expected_clean))],
            "value": expected_clean,
        }
    )
    mock_client = _make_mock_client()
    mock_client.api.get_event_types.return_value = event_types_df
    mock_client.api.get_events.return_value = pd.DataFrame(
        {"id": ["e1"], "time": [pd.Timestamp("2015-06-01", tz="UTC")], "event_type": ["hwc_rep"], "geometry": [None]}
    )

    with _patched_named_connection(mock_client):
        task(get_events).validate().call(
            client="MEP_DEV",
            time_range={
                "since": "2015-01-01T00:00:00Z",
                "until": "2015-12-31T23:59:59Z",
                "timezone": {
                    "label": "UTC",
                    "tzCode": "UTC",
                    "name": "UTC",
                    "utc": "+00:00",
                },
            },
            event_types=[
                "         hwc_rep    ",  # whitespaces are intentional to test stripping
                "   bird_sighting_rep           ",
                "      wildlife_sighting_rep        ",
                "  poacher_camp_rep    ",
                "    fire_rep   ",
                "     injured_animal_rep   ",
            ],
            event_columns=["id", "time", "event_type", "geometry"],
        )

    # If stripping happened, all 6 ids should be resolved and passed to client.api.get_events.
    assert mock_client.api.get_events.call_count == 1
    resolved_ids = mock_client.api.get_events.call_args.kwargs["event_type"]
    assert sorted(resolved_ids) == sorted(event_types_df["id"].tolist())


def test_get_events_bad_event_type():
    """When event_types don't match any known type, the wrapper short-circuits to an
    empty DataFrame without calling get_events."""
    mock_client = _make_mock_client()
    # The known event types in this fake registry don't include "not a real type"
    mock_client.api.get_event_types.return_value = pd.DataFrame({"id": ["abc123"], "value": ["a_real_type"]})

    result = get_events(
        client=mock_client,
        time_range=TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        event_types=["not a real type"],
        raise_on_empty=False,
        event_columns=["id", "time", "event_type", "geometry"],
    )

    assert result.empty
    mock_client.api.get_events.assert_not_called()


def test_bad_token_fails():
    with pytest.raises(Exception, match="Authorization token is invalid or expired."):
        EarthRangerConnection(
            server=os.environ["EARTHRANGER_SERVER"],
            token="abc123",
            tcp_limit="5",
            sub_page_size="4000",
        ).get_client()


def test_get_patrol_observations_all_types(client):
    result = get_patrol_observations(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2024-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2024-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        patrol_types=[],
        status=None,
        include_patrol_details=True,
    )
    assert "patrol_type" in result
    assert len(result["patrol_type"].unique()) > 1


def test_get_events_parity(client):
    """
    The intent of this test is to demonstrate that new args added to the signature of the get_events task
    do not alter the return value of the core library function in any way.
    """
    original_event_args = {
        "since": datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc).isoformat(),
        "until": datetime.strptime("2015-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc).isoformat(),
        "event_type_ids": ["9477c3e3-cf46-4f2e-9bdd-05f91b2201ba"],
        "drop_null_geometry": False,
    }

    # The new args added by #1058
    new_event_args = {
        "include_details": False,
        "include_updates": False,
        "include_related_events": False,
    }

    get_events_no_extras = client.api.get_events(**original_event_args)
    get_events_with_extras = client.api.get_events(**(original_event_args | new_event_args))

    pd.testing.assert_frame_equal(get_events_no_extras, get_events_with_extras)


def test_get_events_all_types(client):
    result = get_events(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        event_types=[],
        event_columns=["id", "time", "event_type", "geometry"],
    )
    assert "event_type" in result
    assert len(result["event_type"].unique()) > 1


def test_get_patrol_events_all_types(client):
    result = get_patrol_events(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2024-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2024-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        patrol_types=[],
        event_types=[],
    )

    assert "patrol_type" in result
    assert len(result["patrol_type"].unique()) > 1
    assert len(result["event_type"].unique()) > 1


def test_get_patrol_events_with_event_type_filter(client):
    event_type_filter = ["hwc_rep", "fire_rep"]
    result = get_patrol_events(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2017-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2017-04-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        patrol_types=[],
        event_types=event_type_filter,
    )
    assert not result.empty
    assert result["event_type"].unique().tolist() == event_type_filter


@pytest.mark.parametrize(
    "filter_value, expected_int",
    list(_EXCLUSION_FILTER_TO_INT.items()),
)
def test_get_subjectgroup_observations_exclusion_filter(mock_empty_client, filter_value, expected_int):
    get_subjectgroup_observations(
        client=mock_empty_client,
        subject_group_name="Ecoscope",
        time_range=TimeRange(
            since=datetime.strptime("2017-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2017-03-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        raise_on_empty=False,
        filter=filter_value,
    )
    mock_empty_client.api.get_subjectgroup_observations.assert_called_once()
    call_kwargs = mock_empty_client.api.get_subjectgroup_observations.call_args.kwargs
    assert call_kwargs["filter"] == expected_int


def test_get_subjectgroup_observations_empty_response(mock_empty_client):
    kwargs = {
        "client": mock_empty_client,
        "subject_group_name": "Ecoscope",
        "time_range": TimeRange(
            since=datetime.strptime("2017-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2017-03-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
    }

    with pytest.raises(ValueError, match=r"No data returned from EarthRanger.*"):
        get_subjectgroup_observations(**kwargs)

    kwargs["raise_on_empty"] = False
    df = get_subjectgroup_observations(**kwargs)
    assert df.empty


def test_get_patrol_observations_empty_response(mock_empty_client):
    kwargs = {
        "client": mock_empty_client,
        "time_range": TimeRange(
            since=datetime.strptime("2017-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2017-03-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        "patrol_types": "ecoscope_patrol",
    }

    with pytest.raises(ValueError, match=r"No data returned from EarthRanger.*"):
        get_patrol_observations(**kwargs)

    kwargs["raise_on_empty"] = False
    df = get_patrol_observations(**kwargs)
    assert df.empty


def test_get_patrol_events_empty_response(mock_empty_client):
    kwargs = {
        "client": mock_empty_client,
        "time_range": TimeRange(
            since=datetime.strptime("2017-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2017-03-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        "patrol_types": "ecoscope_patrol",
        "event_types": [],
    }

    with pytest.raises(ValueError, match=r"No data returned from EarthRanger.*"):
        get_patrol_events(**kwargs)

    kwargs["raise_on_empty"] = False
    df = get_patrol_events(**kwargs)
    assert df.empty


def test_get_events_empty_response(mock_empty_client):
    kwargs = {
        "client": mock_empty_client,
        "time_range": TimeRange(
            since=datetime.strptime("2017-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2017-03-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        "event_types": ["an_event"],
        "event_columns": ["id", "time", "event_type", "geometry"],
    }

    with pytest.raises(ValueError, match=r"No data returned from EarthRanger.*"):
        get_events(**kwargs)

    kwargs["raise_on_empty"] = False
    df = get_events(**kwargs)
    assert df.empty


@pytest.mark.parametrize("force_point_geometry", [True, False])
def test_get_events_forwards_force_point_geometry(mock_empty_client, force_point_geometry):
    get_events(
        client=mock_empty_client,
        time_range=TimeRange(
            since=datetime.strptime("2017-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2017-03-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        event_types=["an_event"],
        raise_on_empty=False,
        force_point_geometry=force_point_geometry,
    )
    assert mock_empty_client.api.get_events.call_args.kwargs["force_point_geometry"] is force_point_geometry


def test_get_events_force_point_geometry_default_is_true(mock_empty_client):
    get_events(
        client=mock_empty_client,
        time_range=TimeRange(
            since=datetime.strptime("2017-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2017-03-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        event_types=["an_event"],
        raise_on_empty=False,
    )
    assert mock_empty_client.api.get_events.call_args.kwargs["force_point_geometry"] is True


def test_get_patrols_empty_response(mock_empty_client):
    kwargs = {
        "client": mock_empty_client,
        "time_range": TimeRange(
            since=datetime.strptime("2017-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2017-03-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        "patrol_types": "ecoscope_patrol",
    }

    with pytest.raises(ValueError, match=r"No data returned from EarthRanger.*"):
        get_patrols(**kwargs)

    kwargs["raise_on_empty"] = False
    df = get_patrols(**kwargs)
    assert df.empty


def test_get_patrol_observations_from_patrols_df_empty_response(mock_empty_client):
    empty_patrols_df = pd.DataFrame()
    kwargs = {
        "client": mock_empty_client,
        "patrols_df": empty_patrols_df,
    }

    with pytest.raises(ValueError, match=r"No data returned from EarthRanger.*"):
        get_patrol_observations_from_patrols_df(**kwargs)

    kwargs["raise_on_empty"] = False
    df = get_patrol_observations_from_patrols_df(**kwargs)
    assert df.empty


def test_unpack_events_from_patrols_df_empty_response(mock_empty_client):
    empty_patrols_df = pd.DataFrame()
    kwargs = {
        "patrols_df": empty_patrols_df,
        "event_types": [],
        "time_range": TimeRange(
            since=datetime.strptime("2017-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2017-03-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
    }

    with pytest.raises(ValueError, match=r"No event data in provided patrols_df"):
        unpack_events_from_patrols_df(**kwargs)

    kwargs["raise_on_empty"] = False
    df = unpack_events_from_patrols_df(**kwargs)
    assert df.empty


def test_patrol_events_combined():
    """The set_patrols_and_patrol_events_params -> _from_combined_params path produces
    the same underlying IO calls as the direct task path, for both patrol-observations
    and patrol-events."""
    patrol_obs_args = {
        "client": "MEP_DEV",
        "time_range": TimeRange(
            since=datetime.strptime("2024-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2024-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        "patrol_types": ["ecoscope_patrol"],
        "status": None,
        "include_patrol_details": True,
        "raise_on_empty": False,
        "sub_page_size": 100,
    }
    patrol_events_args = {
        "client": "MEP_DEV",
        "time_range": TimeRange(
            since=datetime.strptime("2024-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2024-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        "patrol_types": ["ecoscope_patrol"],
        "event_types": [],
        "status": None,
        "raise_on_empty": False,
        "include_null_geometry": True,
        "sub_page_size": 100,
    }
    combined_args = patrol_obs_args | patrol_events_args

    expected_patrol_obs_call_args = {
        "since": patrol_obs_args["time_range"].since.isoformat(),
        "until": patrol_obs_args["time_range"].until.isoformat(),
        "patrol_type_value": patrol_obs_args["patrol_types"],
        "status": [
            "done"  # Since status is None in the task args we expect the default value here
        ],
        "include_patrol_details": patrol_obs_args["include_patrol_details"],
        "sub_page_size": 100,
        "patrols_overlap_daterange": True,
    }
    expected_patrol_events_call_args = {
        "since": patrol_events_args["time_range"].since.isoformat(),
        "until": patrol_events_args["time_range"].until.isoformat(),
        "patrol_type_value": patrol_events_args["patrol_types"],
        "event_type": patrol_events_args["event_types"],
        "status": [
            "done"  # Since status is None in the task args we expect the default value here
        ],
        "event_state": None,
        # We expect this to be inverted since this is checked against the core lib
        "drop_null_geometry": not patrol_events_args["include_null_geometry"],
        "sub_page_size": 100,
        "patrols_overlap_daterange": True,
    }

    mock_client = _make_mock_client()
    mock_client.api.get_patrol_observations_with_patrol_filter.return_value = pd.DataFrame()
    mock_client.api.get_patrol_events.return_value = pd.DataFrame()

    with _patched_named_connection(mock_client):
        task(get_patrol_observations).validate().call(**patrol_obs_args)
        task(get_patrol_events).validate().call(**patrol_events_args)

        combined_params = set_patrols_and_patrol_events_params(**combined_args)
        get_patrol_events_from_combined_params(combined_params)
        get_patrol_observations_from_combined_params(combined_params)

    # Each underlying method should have been called twice (once per code path) with
    # identical args. assert_has_calls is order-preserving but allows other calls
    # in between, which is fine here.
    mock_client.api.get_patrol_observations_with_patrol_filter.assert_has_calls(
        [
            call(**expected_patrol_obs_call_args),
            call(**expected_patrol_obs_call_args),
        ]
    )
    mock_client.api.get_patrol_events.assert_has_calls(
        [
            call(**expected_patrol_events_call_args),
            call(**expected_patrol_events_call_args),
        ]
    )


# The *_combined_parity tests verify that the "task-style" entry point (e.g.
# `task(get_patrol_observations).validate().call(...)`) and the "combined-params"
# entry point (e.g. `get_patrol_observations_from_combined_params(...)`) produce
# identical underlying IO calls. That's a logical equivalence check, so it doesn't
# need a live EarthRanger server. The connection layer and warehouse selector are
# mocked so the test is fully hermetic — no login, no downloads, no flakes.


def _assert_calls_match(calls):
    """Assert that a mock was invoked exactly twice with identical args.

    Handles DataFrames in kwargs (which can't be compared with ==).
    """
    assert len(calls) == 2, f"Expected 2 calls, got {len(calls)}"
    a, b = calls[0], calls[1]
    assert a.args == b.args, f"positional args differ: {a.args} vs {b.args}"
    assert a.kwargs.keys() == b.kwargs.keys(), f"kwarg keys differ: {a.kwargs.keys()} vs {b.kwargs.keys()}"
    for k in a.kwargs:
        va, vb = a.kwargs[k], b.kwargs[k]
        if isinstance(va, pd.DataFrame):
            pd.testing.assert_frame_equal(va, vb)
        else:
            assert va == vb, f"kwarg {k!r} differs: {va!r} vs {vb!r}"


def _make_mock_client():
    """A source whose API backend satisfies the protocol check, and no warehouse."""
    api = MagicMock(spec=EarthRangerClientProtocol)
    api.server = "fake-server"
    api.token = None
    return _source(api)


def _patched_named_connection(mock_client):
    """Make `EarthRangerConnection.client_from_named_connection(<any>)` return mock_client.

    Patching at `from_named_connection` (rather than at `client_from_named_connection`)
    works around the fact that the BeforeValidator captures the bound classmethod at
    import time — but `from_named_connection` is looked up dynamically inside that
    classmethod, so patching it at runtime takes effect. As a side effect, no env
    vars are required: env reading happens inside the patched-out method.
    """
    fake_conn = MagicMock()
    fake_conn.get_client.return_value = mock_client
    return patch(
        "ecoscope.platform.connections.EarthRangerSourceConnection.from_named_connection",
        return_value=fake_conn,
    )


def _fake_patrols_df():
    """Minimal DataFrame satisfying PatrolsDFSchema (id, state, serial_number, patrol_segments)."""
    return pd.DataFrame(
        {
            "id": ["patrol-1"],
            "state": ["done"],
            "serial_number": pd.array([1], dtype="int64"),
            "patrol_segments": [[]],
        }
    )


def test_get_patrol_observations_combined_parity():
    args = {
        "client": "MEP_DEV",
        "time_range": TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        "patrol_types": ["ecoscope_patrol"],
        "status": None,
        "sub_page_size": 100,
        "raise_on_empty": False,
    }
    mock_client = _make_mock_client()
    mock_client.api.get_patrol_observations_with_patrol_filter.return_value = pd.DataFrame()

    with _patched_named_connection(mock_client):
        task(get_patrol_observations).validate().call(**args)
        # event_types is not an arg in get_patrol_observations, but it is required for
        # CombinedPatrolAndEventsParams so explicitly add here
        combined = CombinedPatrolAndEventsParams(**args, event_types=[])
        get_patrol_observations_from_combined_params(combined)

    _assert_calls_match(mock_client.api.get_patrol_observations_with_patrol_filter.call_args_list)


def test_get_patrol_events_combined_parity():
    args = {
        "client": "MEP_DEV",
        "time_range": TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        "patrol_types": ["ecoscope_patrol"],
        "event_types": [],
        "status": None,
        "sub_page_size": 100,
        "raise_on_empty": False,
    }
    mock_client = _make_mock_client()
    mock_client.api.get_patrol_events.return_value = pd.DataFrame()

    with _patched_named_connection(mock_client):
        task(get_patrol_events).validate().call(**args)
        combined = CombinedPatrolAndEventsParams(**args)
        get_patrol_events_from_combined_params(combined)

    _assert_calls_match(mock_client.api.get_patrol_events.call_args_list)


def test_get_patrols_combined_parity():
    args = {
        "client": "MEP_DEV",
        "time_range": TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        "patrol_types": ["ecoscope_patrol"],
        "status": None,
        "sub_page_size": 100,
        "raise_on_empty": False,
    }
    mock_client = _make_mock_client()
    mock_client.api.get_patrols.return_value = pd.DataFrame()

    with _patched_named_connection(mock_client):
        task(get_patrols).validate().call(**args)
        # event_types is not an arg in get_patrols, but it is required for
        # CombinedPatrolAndEventsParams so explicitly add here
        combined = CombinedPatrolAndEventsParams(**args, event_types=[])
        get_patrols_from_combined_params(combined)

    _assert_calls_match(mock_client.api.get_patrols.call_args_list)


def test_get_patrol_observations_from_patrols_df_combined_parity():
    time_range = TimeRange(
        since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
        until=datetime.strptime("2015-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
        timezone=UTC_TIMEZONEINFO,
    )
    patrol_types = "ecoscope_patrol"
    status = None
    patrols_df = _fake_patrols_df()

    shared_args = {
        "client": "MEP_DEV",
        "include_patrol_details": True,
        "raise_on_empty": False,
    }
    mock_client = _make_mock_client()
    mock_client.api.get_patrol_observations.return_value = pd.DataFrame()

    with _patched_named_connection(mock_client):
        task(get_patrol_observations_from_patrols_df).validate().call(**shared_args, patrols_df=patrols_df)
        combined = CombinedPatrolAndEventsParams(
            **shared_args,
            time_range=time_range,
            patrol_types=patrol_types,
            status=status,
            event_types=[],
        )
        get_patrol_observations_from_patrols_df_and_combined_params(patrols_df=patrols_df, combined_params=combined)

    _assert_calls_match(mock_client.api.get_patrol_observations.call_args_list)


def test_unpack_events_from_patrols_df_combined_parity():
    time_range = TimeRange(
        since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
        until=datetime.strptime("2015-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
        timezone=UTC_TIMEZONEINFO,
    )
    patrols_df = _fake_patrols_df()
    shared_args = {
        "time_range": time_range,
        "event_types": [],
        "raise_on_empty": False,
    }
    mock_helper = MagicMock(return_value=pd.DataFrame())

    with patch("ecoscope.io.earthranger_utils.unpack_events_from_patrols_df", mock_helper):
        task(unpack_events_from_patrols_df).validate().call(**shared_args, patrols_df=patrols_df)
        combined = CombinedPatrolAndEventsParams(
            **shared_args,
            client="MEP_DEV",
            patrol_types="ecoscope_patrol",
            status=None,
        )
        unpack_events_from_patrols_df_and_combined_params(patrols_df=patrols_df, combined_params=combined)

    _assert_calls_match(mock_helper.call_args_list)


def test_get_patrols(client):
    result = get_patrols(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        patrol_types="ecoscope_patrol",
        status=None,
    )

    assert len(result) > 0
    assert "id" in result
    assert "state" in result
    assert "patrol_segments" in result
    assert "geometry" not in result


def test_get_patrol_observations_from_patrols_df(client):
    patrols = get_patrols(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        patrol_types="ecoscope_patrol",
        status=None,
    )
    relocs = get_patrol_observations_from_patrols_df(
        client=client,
        patrols_df=patrols,
        include_patrol_details=True,
    )

    assert len(relocs) > 0
    assert "geometry" in relocs
    assert "groupby_col" in relocs
    assert "fixtime" in relocs
    assert "junk_status" in relocs


def test_unpack_events_from_patrols_df(client):
    time_range = TimeRange(
        since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
        until=datetime.strptime("2015-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
        timezone=UTC_TIMEZONEINFO,
    )
    patrols = get_patrols(
        client=client,
        time_range=time_range,
        patrol_types="ecoscope_patrol",
        status=None,
    )
    events = unpack_events_from_patrols_df(
        patrols_df=patrols,
        time_range=time_range,
        event_types=[],
    )

    assert len(events) > 0
    assert "id" in events
    assert "event_type" in events
    assert "geometry" in events


def test_get_events_empty_event_type_selection(client):
    result = get_events(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        event_types=[],
        event_columns=["id", "time", "event_type", "geometry"],
    )

    assert len(result) > 0
    assert "id" in result
    assert "time" in result
    assert "event_type" in result
    assert "geometry" in result
    assert len(result["event_type"].unique()) > 1


def test_get_event_type_display_names_from_events(client):
    events_gdf = get_events(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2025-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2025-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        event_types=[],
        event_columns=["id", "time", "event_type", "geometry"],
    )

    with_display_types = get_event_type_display_names_from_events(
        client=client,
        events_gdf=events_gdf,
        append_category_names="duplicates",
    )
    assert "event_type_display" in with_display_types.columns


def test_get_patrol_events_with_display_values(client):
    result = get_patrol_events(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        patrol_types="ecoscope_patrol",
        event_types=[],
        status=None,
        include_display_values=True,
    )

    assert len(result) > 0
    assert "id" in result
    assert "event_type" in result
    assert "event_type_display" in result
    assert "geometry" in result


def test_get_patrol_events_with_display_values_empty():
    """When the underlying client returns empty, include_display_values=True must not
    crash and must not call the display-name resolver."""
    mock_client = _make_mock_client()
    mock_client.api.get_patrol_events.return_value = pd.DataFrame()

    result = get_patrol_events(
        client=mock_client,
        time_range=TimeRange(
            since=datetime.strptime("1985-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("1985-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        patrol_types="ecoscope_patrol",
        event_types=[],
        status=None,
        raise_on_empty=False,
        include_display_values=True,
    )

    assert result.empty
    mock_client.api.get_event_type_display_names_from_events.assert_not_called()


def test_get_events_with_display_values(client):
    result = get_events(
        client=client,
        time_range=TimeRange(
            since=datetime.strptime("2015-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2015-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        event_types=[
            "hwc_rep",
            "bird_sighting_rep",
            "wildlife_sighting_rep",
            "poacher_camp_rep",
            "fire_rep",
            "injured_animal_rep",
        ],
        event_columns=["id", "time", "event_type", "geometry"],
        include_display_values=True,
    )

    assert len(result) > 0
    assert "id" in result
    assert "time" in result
    assert "event_type" in result
    assert "event_type_display" in result
    assert "geometry" in result


def test_get_events_with_display_values_empty():
    """When get_events returns empty, include_display_values=True must not crash and
    must not call the display-name resolver."""
    mock_client = _make_mock_client()
    mock_client.api.get_events.return_value = pd.DataFrame()

    result = get_events(
        client=mock_client,
        time_range=TimeRange(
            since=datetime.strptime("1985-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("1985-12-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        event_types=[],
        event_columns=["id", "time", "event_type", "geometry"],
        raise_on_empty=False,
        include_display_values=True,
    )

    assert result.empty
    mock_client.api.get_event_type_display_names_from_events.assert_not_called()


def test_get_choices_from_v2_event_type(client):
    result = get_choices_from_v2_event_type(
        client=client,
        event_type="elephant_sigthing_test",
        choice_field="herd_type",
    )

    assert {
        "bull_only": "Bull Only",
        "female_only": "Female Only",
        "mix": "Mix",
    } == result


def test_get_choices_from_v2_event_type_not_found(client):
    result = get_choices_from_v2_event_type(
        client=client,
        event_type="accident_rep",
        choice_field="herd_type",
    )

    assert {} == result


def test_get_choices_from_v2_event_type_choice_is_none(client):
    result = get_choices_from_v2_event_type(
        client=client,
        event_type="accident_rep",
        choice_field=None,
    )

    assert {} == result


def test_event_details_params_emitters(client):
    input_time_range = TimeRange(
        since=datetime.strptime("2017-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
        until=datetime.strptime("2017-03-31", "%Y-%m-%d").replace(tzinfo=timezone.utc),
        timezone=UTC_TIMEZONEINFO,
    )
    input_event_type = "an_event_type"
    input_event_columns = ["serial_number"]
    input_analysis_field = "a_numeric_field"
    input_analysis_field_label = "Numeric Field Label"
    input_analysis_field_unit = "Fields"
    input_category_field = "an_category_field"
    input_category_field_label = "An Category Field Label"

    params = set_event_details_params(
        client=client,
        time_range=input_time_range,
        event_type=input_event_type,
        event_columns=input_event_columns,
        analysis_field=input_analysis_field,
        analysis_field_label=input_analysis_field_label,
        analysis_field_unit=input_analysis_field_unit,
        category_field=input_category_field,
        category_field_label=input_category_field_label,
    )

    assert params.get_events_params() == {
        "client": client,
        "time_range": input_time_range,
        "event_types": [input_event_type],
        "event_columns": input_event_columns,
        "event_states": None,
        "include_null_geometry": True,
        "raise_on_empty": True,
        "include_details": True,
        "include_updates": False,
        "include_related_events": False,
        "include_display_values": False,
    }

    assert get_event_type_from_event_details(params) == input_event_type
    assert get_analysis_field_from_event_details(params) == input_analysis_field
    assert get_analysis_field_label_from_event_details(params) == input_analysis_field_label
    assert get_analysis_field_unit_from_event_details(params) == input_analysis_field_unit
    assert get_category_field_from_event_details(params) == input_category_field
    assert get_category_field_label_from_event_details(params) == input_category_field_label


def test_get_spatial_features_group(client):
    group_name = "mep"
    group_id = "15698426-7e0f-41df-9bc3-495d87e2e097"
    sfg = get_spatial_features_group(client=client, spatial_features_group_name=group_name)

    assert isinstance(sfg, gpd.GeoDataFrame)
    assert not sfg.empty
    assert "pk" in sfg
    assert "name" in sfg
    assert "short_name" in sfg
    assert "feature_type" in sfg
    assert "geometry" in sfg
    assert "metadata" in sfg
    assert sfg["metadata"].iloc[0]["display_name"] == group_name
    assert sfg["metadata"].iloc[0]["id"] == group_id


def test_get_fields_from_event_type_schema(client):
    fields = client.api.get_fields_from_event_type_schema(event_type="elephant_sigthing_test")
    assert isinstance(fields, dict)
    assert {
        "name_of_collared_elephant": "Name of collared elephant",
        "herd_type": "Herd Type",
        "how_many_identifiable_individuals": "How many identifiable individuals?",
        "how_many_elephants_are_in_the_group": "How many elephants are in the group?",
    } == fields


def test_get_fields_from_bad_event_type_schema(client):
    from ecoscope.io.earthranger import ERClientNotFound  # type: ignore[import-untyped]

    with pytest.raises(ERClientNotFound):
        client.api.get_fields_from_event_type_schema(event_type="  ")


# ---------------------------------------------------------------------------
# ERWarehouseClient integration tests
# ---------------------------------------------------------------------------


def _make_observations_arrow_table():
    """Build a minimal pa.Table matching OBSERVATIONS_SCHEMA__ECOSCOPE_SLIM_V1."""
    import geoarrow.pyarrow as ga  # type: ignore[import-untyped]
    import pyarrow as pa
    from shapely.geometry import Point

    wkb_geom = Point(36.8, -1.3).wkb
    return pa.table(
        {
            "geometry": ga.array([wkb_geom]),
            "fixtime": pa.array(
                [pd.Timestamp("2024-01-15", tz="UTC")],
                type=pa.timestamp("ns", tz="UTC"),
            ),
            "groupby_col": pa.array(["subject-1"]),
            "extra__subject__name": pa.array(["Elephant A"]),
            "extra__subject__subject_subtype": pa.array(["elephant"]),
            "junk_status": pa.array([False]),
        },
    )


def _make_patrol_observations_arrow_table():
    """Build a minimal pa.Table matching OBSERVATIONS_WITH_PATROL_SCHEMA_SLIM_V1."""
    import geoarrow.pyarrow as ga  # type: ignore[import-untyped]
    import pyarrow as pa
    from shapely.geometry import Point

    wkb_geom = Point(36.8, -1.3).wkb
    return pa.table(
        {
            "geometry": ga.array([wkb_geom]),
            "fixtime": pa.array(
                [pd.Timestamp("2024-01-15", tz="UTC")],
                type=pa.timestamp("ns", tz="UTC"),
            ),
            "groupby_col": pa.array(["subject-1"]),
            "extra__subject__name": pa.array(["Elephant A"]),
            "extra__subject__subject_subtype": pa.array(["elephant"]),
            "junk_status": pa.array([False]),
            "patrol_id": pa.array(["patrol-1"]),
            "patrol_title": pa.array(["Routine patrol"]),
            "patrol_serial_number": pa.array([1], type=pa.int64()),
            "patrol_status": pa.array(["done"]),
            "patrol_type__value": pa.array(["routine_patrol"]),
            "patrol_type__display": pa.array(["Routine Patrol"]),
            "patrol_start_time": pa.array(["2024-01-15T00:00:00"]),
            "patrol_end_time": pa.array(["2024-01-15T23:59:59"]),
        },
    )


def test_get_subjectgroup_observations_via_warehouse_client():
    mock_legacy_client = _source()
    mock_warehouse_client = MagicMock()
    mock_warehouse_client.get_subjectgroup_observations.return_value = _make_observations_arrow_table()

    mock_legacy_client.warehouse = mock_warehouse_client
    result = get_subjectgroup_observations(
        client=mock_legacy_client,
        subject_group_name="Ecoscope",
        time_range=TimeRange(
            since=datetime.strptime("2024-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2024-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        raise_on_empty=False,
    )

    mock_warehouse_client.get_subjectgroup_observations.assert_called_once()
    mock_legacy_client.api.get_subjectgroup_observations.assert_not_called()
    assert isinstance(result, gpd.GeoDataFrame)
    assert "geometry" in result
    assert "fixtime" in result
    assert "groupby_col" in result
    assert "junk_status" in result


def _active_patrol_types_listing(*values):
    import pyarrow as pa

    return pa.table({"id": [f"id-{v}" for v in values], "value": list(values), "is_active": [True] * len(values)})


def test_get_patrol_observations_via_warehouse_client():
    mock_legacy_client = _source()
    mock_warehouse_client = MagicMock()
    mock_warehouse_client.get_patrol_types.return_value = _active_patrol_types_listing("routine_patrol")
    mock_warehouse_client.get_patrol_observations_with_patrol_filter.return_value = (
        _make_patrol_observations_arrow_table()
    )

    mock_legacy_client.warehouse = mock_warehouse_client
    result = get_patrol_observations(
        client=mock_legacy_client,
        time_range=TimeRange(
            since=datetime.strptime("2024-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2024-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        patrol_types=["routine_patrol"],
        raise_on_empty=False,
    )

    mock_warehouse_client.get_patrol_observations_with_patrol_filter.assert_called_once()
    mock_legacy_client.api.get_patrol_observations_with_patrol_filter.assert_not_called()
    call_kwargs = mock_warehouse_client.get_patrol_observations_with_patrol_filter.call_args.kwargs
    assert call_kwargs == {
        "since": "2024-01-01T00:00:00+00:00",
        "until": "2024-03-01T00:00:00+00:00",
        "patrol_type_value": ["routine_patrol"],
        "status": ["done"],
        "include_patrol_details": True,
        "sub_page_size": 100,
        "patrols_overlap_daterange": True,
    }
    assert isinstance(result, gpd.GeoDataFrame)
    assert "geometry" in result
    assert "patrol_type__value" in result


class _ReadCalled(Exception):
    """Stops a warehouse read at the call, so tests check its arguments without building a payload."""


_WAREHOUSE_PATROL_READS = [
    pytest.param(get_patrol_observations, "get_patrol_observations_with_patrol_filter", {}, id="observations"),
    pytest.param(get_patrol_events, "get_patrols", {"event_types": []}, id="events"),
    pytest.param(get_patrols, "get_patrols", {}, id="patrols"),
]


@pytest.fixture
def dwh_events_enabled(monkeypatch):
    # get_patrol_events and get_patrols only take the warehouse path with this switch on.
    monkeypatch.setenv("DWH_EVENTS_ENABLED", "true")


def _warehouse_with_patrol_types(method):
    import pyarrow as pa

    wh = MagicMock()
    wh.get_patrol_types.return_value = pa.table(
        {"id": ["id-a", "id-b"], "value": ["a", "b"], "display": ["A", "B"], "is_active": [True, False]}
    )
    getattr(wh, method).side_effect = _ReadCalled
    return wh


def _read_patrols(task_fn, extra, client, patrol_types):
    task_fn(
        client=client,
        time_range=TimeRange(
            since=datetime(2024, 1, 1, tzinfo=timezone.utc),
            until=datetime(2024, 3, 1, tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        patrol_types=patrol_types,
        raise_on_empty=False,
        **extra,
    )


@pytest.mark.usefixtures("dwh_events_enabled")
@pytest.mark.parametrize("task_fn, method, extra", _WAREHOUSE_PATROL_READS)
def test_warehouse_patrol_reads_drop_inactive_selected_types(task_fn, method, extra):
    wh = _warehouse_with_patrol_types(method)
    client = _source(api=MagicMock(server="https://site.pamdas.org"), warehouse=wh)

    with pytest.raises(_ReadCalled):
        _read_patrols(task_fn, extra, client, ["a", "b"])

    assert getattr(wh, method).call_args.kwargs["patrol_type_value"] == ["a"]


@pytest.mark.usefixtures("dwh_events_enabled")
@pytest.mark.parametrize("task_fn, method, extra", _WAREHOUSE_PATROL_READS)
def test_warehouse_patrol_reads_raise_when_all_selected_types_inactive(task_fn, method, extra):
    wh = _warehouse_with_patrol_types(method)
    client = _source(api=MagicMock(server="https://site.pamdas.org"), warehouse=wh)

    with pytest.raises(
        ValueError, match="None of the selected patrol types are still active on https://site.pamdas.org: 'b'"
    ):
        _read_patrols(task_fn, extra, client, ["b"])

    getattr(wh, method).assert_not_called()


@pytest.mark.usefixtures("dwh_events_enabled")
@pytest.mark.parametrize("task_fn, method, extra", _WAREHOUSE_PATROL_READS)
def test_warehouse_patrol_reads_raise_on_unknown_type(task_fn, method, extra):
    wh = _warehouse_with_patrol_types(method)
    client = _source(api=MagicMock(server="https://site.pamdas.org"), warehouse=wh)

    with pytest.raises(ValueError, match="Patrol type\\(s\\) 'zzz' were not found"):
        _read_patrols(task_fn, extra, client, ["zzz"])

    getattr(wh, method).assert_not_called()


@pytest.mark.usefixtures("dwh_events_enabled")
@pytest.mark.parametrize("patrol_types", [[], None], ids=["empty", "none"])
@pytest.mark.parametrize("task_fn, method, extra", _WAREHOUSE_PATROL_READS)
def test_warehouse_patrol_reads_pass_empty_and_none_through(task_fn, method, extra, patrol_types):
    wh = _warehouse_with_patrol_types(method)
    client = _source(api=MagicMock(server="https://site.pamdas.org"), warehouse=wh)

    with pytest.raises(_ReadCalled):
        _read_patrols(task_fn, extra, client, patrol_types)

    wh.get_patrol_types.assert_not_called()
    assert getattr(wh, method).call_args.kwargs["patrol_type_value"] == patrol_types


def test_get_patrol_observations_from_patrols_df_via_warehouse_client():
    mock_legacy_client = _source()
    mock_warehouse_client = MagicMock()
    mock_warehouse_client.get_patrol_observations.return_value = _make_patrol_observations_arrow_table()
    patrols_df = pd.DataFrame({"id": ["patrol-1"], "state": ["done"]})

    mock_legacy_client.warehouse = mock_warehouse_client
    result = get_patrol_observations_from_patrols_df(
        client=mock_legacy_client,
        patrols_df=patrols_df,
        raise_on_empty=False,
    )

    mock_warehouse_client.get_patrol_observations.assert_called_once()
    mock_legacy_client.api.get_patrol_observations.assert_not_called()
    call_kwargs = mock_warehouse_client.get_patrol_observations.call_args.kwargs
    assert set(call_kwargs.keys()) == {"patrols_df", "include_patrol_details", "sub_page_size"}
    assert call_kwargs["include_patrol_details"] is True
    assert call_kwargs["sub_page_size"] == 100
    assert call_kwargs["patrols_df"] is patrols_df
    assert isinstance(result, gpd.GeoDataFrame)
    assert "geometry" in result
    assert "patrol_type__value" in result


@pytest.mark.parametrize(
    "filter_value, expected_int",
    list(_EXCLUSION_FILTER_TO_INT.items()),
)
def test_get_subjectgroup_observations_via_warehouse_client_forwards_filter(filter_value, expected_int):
    mock_legacy_client = _source()
    mock_warehouse_client = MagicMock()
    mock_warehouse_client.get_subjectgroup_observations.return_value = _make_observations_arrow_table()

    mock_legacy_client.warehouse = mock_warehouse_client
    get_subjectgroup_observations(
        client=mock_legacy_client,
        subject_group_name="Ecoscope",
        time_range=TimeRange(
            since=datetime.strptime("2024-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2024-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        raise_on_empty=False,
        filter=filter_value,
    )

    mock_warehouse_client.get_subjectgroup_observations.assert_called_once()
    mock_legacy_client.api.get_subjectgroup_observations.assert_not_called()
    assert mock_warehouse_client.get_subjectgroup_observations.call_args.kwargs["filter"] == expected_int


@pytest.mark.parametrize("value", [True, False])
def test_get_patrol_observations_via_warehouse_client_forwards_patrols_overlap_daterange(value):
    mock_legacy_client = _source()
    mock_warehouse_client = MagicMock()
    mock_warehouse_client.get_patrol_types.return_value = _active_patrol_types_listing("routine_patrol")
    mock_warehouse_client.get_patrol_observations_with_patrol_filter.return_value = (
        _make_patrol_observations_arrow_table()
    )

    mock_legacy_client.warehouse = mock_warehouse_client
    get_patrol_observations(
        client=mock_legacy_client,
        time_range=TimeRange(
            since=datetime.strptime("2024-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2024-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        patrol_types=["routine_patrol"],
        raise_on_empty=False,
        patrols_overlap_daterange=value,
    )

    mock_warehouse_client.get_patrol_observations_with_patrol_filter.assert_called_once()
    mock_legacy_client.api.get_patrol_observations_with_patrol_filter.assert_not_called()
    assert (
        mock_warehouse_client.get_patrol_observations_with_patrol_filter.call_args.kwargs["patrols_overlap_daterange"]
        == value
    )


def test_warehouse_disabled_falls_back_to_legacy_client():
    """When warehouse is not configured, the legacy client should be used."""
    mock_legacy_client = _source()
    mock_legacy_client.api.get_subjectgroup_observations.return_value = pd.DataFrame()

    mock_legacy_client.warehouse = None
    result = get_subjectgroup_observations(
        client=mock_legacy_client,
        subject_group_name="Ecoscope",
        time_range=TimeRange(
            since=datetime.strptime("2024-01-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            until=datetime.strptime("2024-03-01", "%Y-%m-%d").replace(tzinfo=timezone.utc),
            timezone=UTC_TIMEZONEINFO,
        ),
        raise_on_empty=False,
    )

    mock_legacy_client.api.get_subjectgroup_observations.assert_called_once()
    assert result.empty


# ---------------------------------------------------------------------------
# download_grouped_event_attachments tests
# ---------------------------------------------------------------------------


class DummyResponse:
    def __init__(self, content: bytes):
        self.content = content

    def json(self):
        import json

        return json.loads(self.content.decode())


class DummyEarthRangerClient:
    def __init__(self, schemas: dict | None = None):
        self.calls: list[tuple[str, bool]] = []
        self.schemas = schemas or {}

    def _get(self, url: str, return_response: bool = False):
        self.calls.append((url, return_response))
        if url.endswith("/files"):
            return {
                "results": [
                    {"id": "file-1", "filename": "attachment.jpg"},
                ]
            }
        if "/schema/eventtype/" in url:
            event_type = url.split("/")[-1]
            return self.schemas.get(event_type, {})

        if return_response:
            return DummyResponse(b"fake-bytes")
        return {"results": []}


@pytest.fixture()
def dummy_er_client():
    return _source(DummyEarthRangerClient())


@pytest.fixture()
def output_dir(tmp_path):
    return f"file://{tmp_path}"


class TestDownloadGroupedEventAttachments:
    """Tests for download_grouped_event_attachments."""

    def _make_df(self, event_id):
        return pd.DataFrame([{"serial_number": 1}], index=[event_id])

    def test_filename_layout_keyhash_eventid_subfolder(self, dummy_er_client, output_dir, tmp_path):
        event_id = "11111111-2222-3333-4444-555555555555"
        key = (("event_type", "=", "wildlife_sighting"),)
        expected_key_hash = _hash_grouper_key(key)

        result = download_grouped_event_attachments(
            client=dummy_er_client,
            grouped_event_gdfs=[(key, self._make_df(event_id))],
            output_dir=output_dir,
        )

        expected_dirname = f"{expected_key_hash}_{event_id}"
        attachment_path = tmp_path / "attachments" / expected_dirname / "attachment.jpg"
        assert attachment_path.exists()
        assert result == [f"attachments/{expected_dirname}/attachment.jpg"]

    def test_filename_unchanged_for_multi_dot_extension(self, output_dir, tmp_path):
        # Regression: hash-as-suffix layout used to mangle "foo.tar.gz" → "foo.tar_<hash>.gz".
        # Subfolder layout must leave the original filename (incl. multi-dot extensions) intact.
        class TarGzClient(DummyEarthRangerClient):
            def _get(self, url, return_response=False):
                self.calls.append((url, return_response))
                if url.endswith("/files"):
                    return {"results": [{"id": "f1", "filename": "archive.tar.gz"}]}
                if return_response:
                    return DummyResponse(b"fake-bytes")
                return {"results": []}

        client = _source(TarGzClient())
        event_id = "evt-1"
        key = (("event_type", "=", "carcass"),)
        expected_key_hash = _hash_grouper_key(key)

        result = download_grouped_event_attachments(
            client=client,
            grouped_event_gdfs=[(key, self._make_df(event_id))],
            output_dir=output_dir,
        )

        expected_dirname = f"{expected_key_hash}_{event_id}"
        attachment_path = tmp_path / "attachments" / expected_dirname / "archive.tar.gz"
        assert attachment_path.exists()
        assert result == [f"attachments/{expected_dirname}/archive.tar.gz"]

    def test_each_group_written_to_distinct_subfolder(self, dummy_er_client, output_dir, tmp_path):
        key_a = (("event_type", "=", "wildlife_sighting"),)
        key_b = (("event_type", "=", "carcass"),)

        result = download_grouped_event_attachments(
            client=dummy_er_client,
            grouped_event_gdfs=[
                (key_a, self._make_df("evt-a")),
                (key_b, self._make_df("evt-b")),
            ],
            output_dir=output_dir,
        )

        # Each event lands under its own `<key_hash>_<event_id>/` subfolder.
        assert len(result) == 2
        assert len(set(result)) == 2
        assert result[0].startswith(f"attachments/{_hash_grouper_key(key_a)}_evt-a/")
        assert result[1].startswith(f"attachments/{_hash_grouper_key(key_b)}_evt-b/")
        for p in result:
            assert (tmp_path / p).exists()

    def test_custom_subdir_and_id_column(self, dummy_er_client, output_dir, tmp_path):
        event_id = "00000000-aaaa-bbbb-cccc-111111111111"
        df = pd.DataFrame(
            [{"id": event_id, "serial_number": 1}],
            index=["unused-index"],
        )
        key = (("event_type", "=", "carcass"),)
        expected_key_hash = _hash_grouper_key(key)

        result = download_grouped_event_attachments(
            client=dummy_er_client,
            grouped_event_gdfs=[(key, df)],
            output_dir=output_dir,
            attachments_subdir="custom",
            use_index_as_id=False,
        )

        expected_dirname = f"{expected_key_hash}_{event_id}"
        attachment_path = tmp_path / "custom" / expected_dirname / "attachment.jpg"
        assert attachment_path.exists()
        assert result == [f"custom/{expected_dirname}/attachment.jpg"]

    def test_same_named_attachments_on_one_event_keep_the_first(self, output_dir, tmp_path):
        # Each event has its own folder, so a clash means two attachments on this
        # event share a filename. The first is kept and the second is not written:
        # overwriting would fail anyway on gs://, where replacing an object needs
        # a delete permission the workflow service account does not have.
        class DuplicateNameClient(DummyEarthRangerClient):
            def _get(self, url, return_response=False):
                self.calls.append((url, return_response))
                if url.endswith("/files"):
                    return {
                        "results": [
                            {"id": "file-1", "filename": "image.jpg"},
                            {"id": "file-2", "filename": "image.jpg"},
                        ]
                    }
                if return_response:
                    return DummyResponse(url.rsplit("/file/", 1)[1].split("/")[0].encode())
                return {"results": []}

        client = _source(DuplicateNameClient())
        event_id = "evt-dupe"
        key = (("event_type", "=", "carcass"),)
        expected_dirname = f"{_hash_grouper_key(key)}_{event_id}"

        result = download_grouped_event_attachments(
            client=client,
            grouped_event_gdfs=[(key, self._make_df(event_id))],
            output_dir=output_dir,
        )

        assert result == [f"attachments/{expected_dirname}/image.jpg"] * 2
        assert (tmp_path / result[0]).read_bytes() == b"file-1", "the first attachment must survive"
        fetched = [url for url, _ in client.api.calls if "/original/" in url]
        assert len(fetched) == 1, "the colliding second attachment must not be downloaded"

    def test_existing_attachment_is_neither_refetched_nor_rewritten(self, output_dir, tmp_path):
        event_id = "evt-repeat"
        key = (("event_type", "=", "carcass"),)
        expected_dirname = f"{_hash_grouper_key(key)}_{event_id}"
        args = dict(grouped_event_gdfs=[(key, self._make_df(event_id))], output_dir=output_dir)

        first = download_grouped_event_attachments(client=_source(DummyEarthRangerClient()), **args)
        assert first == [f"attachments/{expected_dirname}/attachment.jpg"]

        # Sentinel proves the second run leaves the existing file alone.
        (tmp_path / first[0]).write_bytes(b"sentinel")

        client2 = _source(DummyEarthRangerClient())
        second = download_grouped_event_attachments(client=client2, **args)

        assert second == first
        assert (tmp_path / first[0]).read_bytes() == b"sentinel"
        refetches = [url for url, _ in client2.api.calls if "/original/" in url]
        assert not refetches, "an attachment already on disk must not be refetched"

    def test_none_key_group_is_skipped(self, dummy_er_client, output_dir, tmp_path):
        key = (("event_type", "=", "carcass"),)
        result = download_grouped_event_attachments(
            client=dummy_er_client,
            grouped_event_gdfs=[
                (None, self._make_df("skipped-evt")),
                (key, self._make_df("kept-evt")),
            ],
            output_dir=output_dir,
        )

        assert len(result) == 1
        assert "kept-evt" in result[0]
        # No subfolder should contain the skipped event id.
        for child in (tmp_path / "attachments").iterdir():
            assert not child.name.endswith("_skipped-evt")

    def test_empty_df_group_is_skipped(self, dummy_er_client, output_dir):
        key_empty = (("event_type", "=", "empty"),)
        key_kept = (("event_type", "=", "carcass"),)
        result = download_grouped_event_attachments(
            client=dummy_er_client,
            grouped_event_gdfs=[
                (key_empty, pd.DataFrame()),
                (key_kept, self._make_df("kept-evt")),
            ],
            output_dir=output_dir,
        )

        assert len(result) == 1
        assert _hash_grouper_key(key_kept) in result[0]

    def test_empty_iterable_returns_empty_list(self, dummy_er_client, output_dir):
        assert (
            download_grouped_event_attachments(
                client=dummy_er_client,
                grouped_event_gdfs=[],
                output_dir=output_dir,
            )
            == []
        )

    def test_skip_download_returns_empty_list(self, dummy_er_client, output_dir, tmp_path):
        key = (("event_type", "=", "carcass"),)
        result = download_grouped_event_attachments(
            client=dummy_er_client,
            grouped_event_gdfs=[(key, self._make_df("evt-1"))],
            output_dir=output_dir,
            skip_download=True,
        )
        assert result == []
        assert not (tmp_path / "attachments").exists()
        assert dummy_er_client.api.calls == []

    def test_nested_filename_is_flattened_to_basename(self, output_dir, tmp_path):
        nested = "uuid/image_fileuploads/2026/7/28/uuid/photo.jpg"

        class NestedClient(DummyEarthRangerClient):
            def _get(self, url, return_response=False):
                self.calls.append((url, return_response))
                if url.endswith("/files"):
                    return {"results": [{"id": "f1", "filename": nested}]}
                if return_response:
                    return DummyResponse(b"fake-bytes")
                return {"results": []}

        client = _source(NestedClient())
        event_id = "evt-nested"
        key = (("event_type", "=", "carcass"),)
        key_hash = _hash_grouper_key(key)

        result = download_grouped_event_attachments(
            client=client,
            grouped_event_gdfs=[(key, self._make_df(event_id))],
            output_dir=output_dir,
        )

        expected_dirname = f"{key_hash}_{event_id}"
        assert (tmp_path / "attachments" / expected_dirname / "photo.jpg").exists()
        assert result == [f"attachments/{expected_dirname}/photo.jpg"]
        assert client.api.calls[1][0] == f"activity/event/{event_id}/file/f1/original/{nested}"

    def test_plain_filename_is_unchanged(self, output_dir, tmp_path):
        class PlainClient(DummyEarthRangerClient):
            def _get(self, url, return_response=False):
                self.calls.append((url, return_response))
                if url.endswith("/files"):
                    return {"results": [{"id": "f1", "filename": "photo.jpg"}]}
                if return_response:
                    return DummyResponse(b"fake-bytes")
                return {"results": []}

        client = _source(PlainClient())
        event_id = "evt-plain"
        key = (("event_type", "=", "carcass"),)
        key_hash = _hash_grouper_key(key)

        result = download_grouped_event_attachments(
            client=client,
            grouped_event_gdfs=[(key, self._make_df(event_id))],
            output_dir=output_dir,
        )

        expected_dirname = f"{key_hash}_{event_id}"
        assert (tmp_path / "attachments" / expected_dirname / "photo.jpg").exists()
        assert result == [f"attachments/{expected_dirname}/photo.jpg"]

    def test_multiple_nested_attachments(self, output_dir, tmp_path):
        class MultiClient(DummyEarthRangerClient):
            def _get(self, url, return_response=False):
                self.calls.append((url, return_response))
                if url.endswith("/files"):
                    return {
                        "results": [
                            {"id": "f1", "filename": "uuid/2026/7/28/photo1.jpg"},
                            {"id": "f2", "filename": "photo2.jpg"},
                            {"id": "f3", "filename": "deep/nested/path/photo3.png"},
                        ]
                    }
                if return_response:
                    return DummyResponse(b"fake-bytes")
                return {"results": []}

        client = _source(MultiClient())
        event_id = "evt-multi"
        key = (("event_type", "=", "carcass"),)
        key_hash = _hash_grouper_key(key)

        result = download_grouped_event_attachments(
            client=client,
            grouped_event_gdfs=[(key, self._make_df(event_id))],
            output_dir=output_dir,
        )

        expected_dirname = f"{key_hash}_{event_id}"
        assert (tmp_path / "attachments" / expected_dirname / "photo1.jpg").exists()
        assert (tmp_path / "attachments" / expected_dirname / "photo2.jpg").exists()
        assert (tmp_path / "attachments" / expected_dirname / "photo3.png").exists()
        assert result == [
            f"attachments/{expected_dirname}/photo1.jpg",
            f"attachments/{expected_dirname}/photo2.jpg",
            f"attachments/{expected_dirname}/photo3.png",
        ]


# ---------------------------------------------------------------------------
# process_events_details tests (v2-first with v1 fallback)
# ---------------------------------------------------------------------------


def _make_events_details_mock_client(v2_schemas=None, v1_schemas=None):
    """Create a mock client for process_events_details tests.

    v2_schemas: dict mapping event_type -> v2 schema response (or None to raise ERClientNotFound)
    v1_schemas: dict mapping event_type -> v1 schema response
    """
    from ecoscope.io.earthranger import ERClientNotFound  # type: ignore[import-untyped]

    v2 = v2_schemas or {}
    v1 = v1_schemas or {}
    _in_v2 = False

    mock = MagicMock()

    @contextmanager
    def use_v2_api():
        nonlocal _in_v2
        _in_v2 = True
        try:
            yield
        finally:
            _in_v2 = False

    def get(url, **kwargs):
        if _in_v2:
            # V2 endpoint: activity/eventtypes/{event_type}/schema
            for et, schema in v2.items():
                if f"activity/eventtypes/{et}/schema" in url:
                    if schema is None:
                        raise ERClientNotFound(f"404: {url}")
                    return schema
            raise ERClientNotFound(f"404: {url}")
        else:
            # V1 endpoint: /activity/events/schema/eventtype/{event_type}
            for et, schema in v1.items():
                if f"activity/events/schema/eventtype/{et}" in url:
                    return schema
            raise ERClientNotFound(f"404: {url}")

    mock._use_v2_api = use_v2_api
    mock._get = get
    return _source(mock)


def test_process_events_details_v2_schema():
    """process_events_details uses v2 schema to resolve titles."""
    mock_client = _make_events_details_mock_client(
        v2_schemas={
            "elephant_sighting": {
                "json": {
                    "properties": {
                        "count": {"title": "Elephant Count", "type": "number"},
                        "location_name": {"title": "Location Name", "type": "string"},
                    }
                }
            }
        },
    )

    df = pd.DataFrame(
        {
            "event_type": ["elephant_sighting"],
            "event_details": [{"count": 5, "location_name": "River"}],
        }
    )

    result = process_events_details(df=df, client=mock_client, map_to_titles=True)
    details = result["event_details"].iloc[0]
    assert details == {"Elephant Count": 5, "Location Name": "River"}


def test_process_events_details_v2_with_enum_resolution():
    """process_events_details resolves v2 enum values via anyOf/$ref."""
    v2_ref_url = "/activity/enums/herd_enum"
    mock_client = _make_events_details_mock_client(
        v2_schemas={
            "elephant_sighting": {
                "json": {
                    "properties": {
                        "herd_type": {
                            "title": "Herd Type",
                            "anyOf": [{"$ref": v2_ref_url}],
                        },
                    }
                }
            }
        },
    )
    # Also need the $ref resolution to work — patch _get to handle ref calls
    original_get = mock_client.api._get

    def get_with_refs(url, **kwargs):
        if url == v2_ref_url:
            return {
                "oneOf": [
                    {"const": "bull_only", "title": "Bull Only"},
                    {"const": "mix", "title": "Mix"},
                ]
            }
        return original_get(url, **kwargs)

    mock_client.api._get = get_with_refs

    df = pd.DataFrame(
        {
            "event_type": ["elephant_sighting"],
            "event_details": [{"herd_type": "bull_only"}],
        }
    )

    result = process_events_details(df=df, client=mock_client, map_to_titles=True)
    details = result["event_details"].iloc[0]
    assert details == {"Herd Type": "Bull Only"}


def test_process_events_details_v2_fallback_to_v1():
    """process_events_details falls back to v1 when v2 returns 404."""
    mock_client = _make_events_details_mock_client(
        v2_schemas={"accident_rep": None},  # None -> raises ERClientNotFound
        v1_schemas={
            "accident_rep": {
                "schema": {
                    "properties": {
                        "type_accident": {
                            "type": "string",
                            "title": "Type of accident",
                        },
                    }
                },
                "definition": [
                    {
                        "key": "type_accident",
                        "titleMap": [
                            {"value": "vehicle", "name": "Vehicle Accident"},
                            {"value": "fire", "name": "Fire"},
                        ],
                    }
                ],
            }
        },
    )

    df = pd.DataFrame(
        {
            "event_type": ["accident_rep"],
            "event_details": [{"type_accident": "vehicle"}],
        }
    )

    result = process_events_details(df=df, client=mock_client, map_to_titles=True)
    details = result["event_details"].iloc[0]
    assert details == {"Type of accident": "Vehicle Accident"}


def test_process_events_details_both_fail():
    """process_events_details returns raw details when both v2 and v1 fail."""
    mock_client = _make_events_details_mock_client()  # no schemas -> both fail

    df = pd.DataFrame(
        {
            "event_type": ["unknown_type"],
            "event_details": [{"field": "value"}],
        }
    )

    result = process_events_details(df=df, client=mock_client, map_to_titles=True)
    details = result["event_details"].iloc[0]
    assert details == {"field": "value"}


# ---------------------------------------------------------------------------
# Schema-resolution helper tests (_resolve_event_details / _normalize_v1_schema /
# _fetch_v2_schema)
# ---------------------------------------------------------------------------


class MockV2Client:
    """Mock client that supports _use_v2_api context manager."""

    def __init__(self, get_responses: dict | None = None):
        self.calls: list[tuple[str, bool]] = []
        self.call_kwargs: dict[str, dict] = {}
        self._responses = get_responses or {}

    @contextmanager
    def _use_v2_api(self):
        yield

    def _get(self, url: str, return_response: bool = False, **kwargs):
        self.calls.append((url, return_response))
        self.call_kwargs[url] = kwargs
        if url in self._responses:
            return self._responses[url]
        from ecoscope.io.earthranger import (  # type: ignore[import-untyped]
            ERClientNotFound,
        )

        raise ERClientNotFound(f"404: {url}")


def get_event_details(
    event: AnyDataFrame,
    schema: dict,
    map_to_titles: bool = True,
    ordered: bool = True,
) -> dict:
    """
    Extracts and processes event details, resolving enum values from the schema.
    """
    if event.empty or "event_details" not in event.columns:
        return {}

    return _resolve_event_details(
        event.iloc[0]["event_details"],
        schema,
        map_to_titles=map_to_titles,
        ordered=ordered,
    )


def test_get_event_details_with_enums():
    schema = {
        "properties": {
            "status": {
                "type": "string",
                "title": "Status",
                "enumNames": {
                    "in_progress": "In Progress",
                    "completed": "Completed",
                },
            },
            "category": {
                "type": "string",
                "title": "Category",
                "enumNames": {"cat1": "Category 1"},
            },
        },
        "ordered_keys": ["status", "category"],
    }

    event_details = {"status": "in_progress", "category": "cat1", "unknown": "val"}
    event_df = pd.DataFrame({"event_details": [event_details]})

    details = get_event_details(event_df, schema)

    assert list(details.keys()) == ["Status", "Category", "unknown"]
    assert details["Status"] == "In Progress"
    assert details["Category"] == "Category 1"
    assert details["unknown"] == "val"


def test_get_event_details_list_values():
    schema = {
        "properties": {
            "tags": {
                "type": "array",
                "enumNames": {"t1": "Tag 1", "t2": "Tag 2"},
            },
        },
        "ordered_keys": ["tags"],
    }
    event_df = pd.DataFrame({"event_details": [{"tags": ["t1", "t2"]}]})
    details = get_event_details(event_df, schema)
    assert details["tags"] == ["Tag 1", "Tag 2"]


def test_resolve_event_details_ordered():
    schema = {
        "properties": {
            "b": {"type": "string", "title": "B Title"},
            "a": {"type": "string", "title": "A Title"},
            "c": {"type": "string", "title": "C Title"},
        },
        "ordered_keys": ["a", "b"],
    }
    details = {"b": "val_b", "a": "val_a", "c": "val_c"}

    # Ordered=True: should follow ordered_keys [a, b] then remaining [c]
    resolved = _resolve_event_details(details, schema, ordered=True)
    assert list(resolved.keys()) == ["A Title", "B Title", "C Title"]

    # Ordered=False: should follow original details order [b, a, c]
    resolved = _resolve_event_details(details, schema, ordered=False)
    assert list(resolved.keys()) == ["B Title", "A Title", "C Title"]


def test_resolve_event_details_nested_subform_enums():
    schema = {
        "properties": {
            "my_list": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "status": {
                            "type": "string",
                            "title": "Status",
                            "enumNames": {"ok": "Okay"},
                        },
                    },
                },
            }
        },
        "ordered_keys": ["my_list"],
    }
    details = {"my_list": [{"status": "ok"}]}

    resolved = _resolve_event_details(details, schema)
    assert resolved["my_list"] == [{"Status": "Okay"}]


def test_resolve_event_details_legacy_name_value_choices():
    """Legacy `{name, value}` choices resolve like their bare value, as the v2 ER API serves them."""
    schema = {
        "properties": {
            "kind": {"title": "Kind", "enumNames": {"x": "Ex"}},
            "tags": {"title": "Tags", "type": "array", "items": {"enumNames": {"t1": "Tag 1"}}},
        },
        "ordered_keys": ["kind", "tags"],
    }
    details = {
        "kind": {"name": "Ex", "value": "x"},
        "tags": [{"name": "Tag 1", "value": "t1"}, "t2"],
    }

    assert _resolve_event_details(details, schema) == {"Kind": "Ex", "Tags": ["Tag 1", "t2"]}


def test_resolve_event_details_unhashable_choice_values_pass_through():
    schema = {
        "properties": {
            "kind": {"title": "Kind", "enumNames": {"x": "Ex"}},
            "tags": {"title": "Tags", "type": "array", "items": {"enumNames": {"t1": "Tag 1"}}},
        },
        "ordered_keys": ["kind", "tags"],
    }
    details = {"kind": {"id_510": "1"}, "tags": [{"id_1": "1"}, "t1"]}

    assert _resolve_event_details(details, schema) == {"Kind": {"id_510": "1"}, "Tags": [{"id_1": "1"}, "Tag 1"]}


def test_resolve_event_details_numpy_arrays():
    """Arrow-backed details carry numpy arrays where the ER API serves lists."""
    import numpy as np

    schema = {
        "properties": {
            "tags": {"type": "array", "items": {"enumNames": {"t1": "Tag 1"}}},
            "my_list": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "status": {"title": "Status", "enumNames": {"ok": "Okay"}},
                        "codes": {"title": "Codes", "items": {"enumNames": {"c1": "Code 1"}}},
                    },
                },
            },
        },
        "ordered_keys": ["tags", "my_list"],
    }
    details = {
        "tags": np.array(["t1", "t2"], dtype=object),
        "my_list": np.array([{"status": "ok", "codes": np.array(["c1"], dtype=object)}], dtype=object),
    }

    resolved = _resolve_event_details(details, schema)
    assert resolved == {
        "tags": ["Tag 1", "t2"],
        "my_list": [{"Status": "Okay", "Codes": ["Code 1"]}],
    }


# ---------------------------------------------------------------------------
# _normalize_v1_schema tests
# ---------------------------------------------------------------------------


def test_normalize_v1_schema_basic():
    """V1 schema with titleMap converts to canonical v2 format."""
    v1_schema = {
        "schema": {
            "properties": {
                "status": {"type": "string", "title": "Status"},
                "category": {"type": "string", "title": "Category"},
            }
        },
        "definition": [
            {
                "key": "status",
                "titleMap": [
                    {"value": "in_progress", "name": "In Progress"},
                    {"value": "completed", "name": "Completed"},
                ],
            },
            {"key": "category", "titleMap": [{"value": "cat1", "name": "Category 1"}]},
        ],
    }

    result = _normalize_v1_schema(v1_schema)

    assert result["ordered_keys"] == ["status", "category"]
    assert result["properties"]["status"]["enumNames"] == {
        "in_progress": "In Progress",
        "completed": "Completed",
    }
    assert result["properties"]["category"]["enumNames"] == {"cat1": "Category 1"}
    assert result["properties"]["status"]["title"] == "Status"


def test_normalize_v1_schema_nested_sections():
    """V1 schema with nested section definitions flattens correctly."""
    v1_schema = {
        "schema": {"properties": {"key": {"type": "string"}}},
        "definition": [
            {
                "type": "section",
                "items": [{"key": "key", "titleMap": [{"value": "v", "name": "Value"}]}],
            }
        ],
    }

    result = _normalize_v1_schema(v1_schema)

    assert result["ordered_keys"] == ["key"]
    assert result["properties"]["key"]["enumNames"] == {"v": "Value"}


def test_normalize_v1_schema_title_from_definition():
    """V1 definition title is applied to property when property lacks one."""
    v1_schema = {
        "schema": {"properties": {"field": {"type": "string"}}},
        "definition": [{"key": "field", "title": "My Field"}],
    }

    result = _normalize_v1_schema(v1_schema)

    assert result["properties"]["field"]["title"] == "My Field"


def test_normalize_v1_schema_property_title_takes_precedence():
    """When both property and definition have titles, property wins."""
    v1_schema = {
        "schema": {"properties": {"field": {"type": "string", "title": "Prop Title"}}},
        "definition": [{"key": "field", "title": "Def Title"}],
    }

    result = _normalize_v1_schema(v1_schema)

    assert result["properties"]["field"]["title"] == "Prop Title"


def test_normalize_v1_schema_nested_subform():
    """V1 schema with nested subform definitions merges titleMaps into nested properties."""
    v1_schema = {
        "schema": {
            "properties": {
                "my_list": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "status": {"type": "string", "title": "Status"},
                        },
                    },
                }
            }
        },
        "definition": [
            {
                "key": "my_list",
                "items": [
                    {
                        "key": "status",
                        "titleMap": [{"value": "ok", "name": "Okay"}],
                    }
                ],
            }
        ],
    }

    result = _normalize_v1_schema(v1_schema)

    nested_props = result["properties"]["my_list"]["items"]["properties"]
    assert nested_props["status"]["enumNames"] == {"ok": "Okay"}


def test_normalize_v1_schema_empty():
    """Empty V1 schema normalizes to empty canonical format."""
    result = _normalize_v1_schema({})
    assert result == {"properties": {}, "ordered_keys": []}


# ---------------------------------------------------------------------------
# _fetch_v2_schema tests
# ---------------------------------------------------------------------------


def test_fetch_v2_schema_simple_properties():
    """V2 schema with simple properties returns canonical format."""
    mock_client = MockV2Client(
        get_responses={
            "activity/eventtypes/test_type/schema": {
                "json": {
                    "properties": {
                        "count": {"title": "How many?", "type": "number"},
                        "name": {"title": "Name", "type": "string"},
                    }
                }
            },
        }
    )
    result = _fetch_v2_schema(_source(mock_client), "test_type")

    assert result["properties"]["count"]["title"] == "How many?"
    assert result["properties"]["name"]["title"] == "Name"
    assert result["ordered_keys"] == ["count", "name"]


def test_fetch_v2_schema_with_choices():
    """V2 schema with anyOf/$ref choices resolves enumNames."""
    mock_client = MockV2Client(
        get_responses={
            "activity/eventtypes/test_type/schema": {
                "json": {
                    "properties": {
                        "herd_type": {
                            "title": "Herd Type",
                            "anyOf": [
                                {"$ref": "/activity/enums/herd_type_enum"},
                            ],
                        },
                    }
                }
            },
            "/activity/enums/herd_type_enum": {
                "oneOf": [
                    {"const": "bull_only", "title": "Bull Only"},
                    {"const": "female_only", "title": "Female Only"},
                    {"const": "mix", "title": "Mix"},
                ]
            },
        }
    )
    result = _fetch_v2_schema(_source(mock_client), "test_type")

    assert result["properties"]["herd_type"]["enumNames"] == {
        "bull_only": "Bull Only",
        "female_only": "Female Only",
        "mix": "Mix",
    }
    assert result["ordered_keys"] == ["herd_type"]
    # max_retries counts attempts in ERClient: one attempt, as a bad ref answers 400 every time.
    assert mock_client.call_kwargs["/activity/enums/herd_type_enum"]["max_retries"] == 1


def test_fetch_v2_schema_ref_not_found():
    """V2 schema with unresolvable $ref still returns properties without enumNames."""
    mock_client = MockV2Client(
        get_responses={
            "activity/eventtypes/test_type/schema": {
                "json": {
                    "properties": {
                        "broken_field": {
                            "title": "Broken",
                            "anyOf": [{"$ref": "/activity/enums/nonexistent"}],
                        },
                    }
                }
            },
        }
    )  # nonexistent ref -> raises ERClientNotFound
    result = _fetch_v2_schema(_source(mock_client), "test_type")

    assert "enumNames" not in result["properties"]["broken_field"]
    assert result["properties"]["broken_field"]["title"] == "Broken"


def test_fetch_v2_schema_inline_choices_and_empty_placeholder():
    """Inline oneOf choices resolve without a fetch; non-choice entries (the `[false]` EarthRanger
    serves for an empty choice list, here both inline and behind a $ref) are skipped."""
    mock_client = MockV2Client(
        get_responses={
            "activity/eventtypes/test_type/schema": {
                "json": {
                    "properties": {
                        "size": {"title": "Size", "anyOf": [{"oneOf": [{"const": "s", "title": "Small"}, False]}]},
                        "empty": {"title": "Empty", "anyOf": [{"title": "Empty schema", "oneOf": [False]}]},
                        "tags": {
                            "title": "Tags",
                            "items": {"anyOf": [{"$ref": "/api/v2.0/schemas/choices.json?field=t"}]},
                        },
                    }
                }
            },
            "schemas/choices.json?field=t": {"oneOf": [False]},
        }
    )
    result = _fetch_v2_schema(_source(mock_client), "test_type")

    assert result["properties"]["size"]["enumNames"] == {"s": "Small"}
    assert "enumNames" not in result["properties"]["empty"]
    assert "enumNames" not in result["properties"]["tags"]["items"]
    assert [url for url, _ in mock_client.calls] == [
        "activity/eventtypes/test_type/schema",
        "schemas/choices.json?field=t",
    ]


def test_process_events_details_example_return_parquet():
    """Validate the cached example-return.parquet is loadable and has expected structure."""
    from importlib.resources import files

    parquet_path = files("ecoscope.platform.tasks.io") / "process-events-details.example-return.parquet"
    df = pd.read_parquet(parquet_path)

    assert not df.empty
    assert "event_type" in df.columns
    assert "event_details" in df.columns

    details = df["event_details"].iloc[0]
    assert isinstance(details, dict)
    # Titles should already be resolved in the cached file
    assert "Name of collared elephant" in details
    assert "Herd Type" in details
    assert details["Herd Type"] == "Bull Only"


@pytest.mark.parametrize(
    "task_func, field, expected",
    [
        (
            get_events,
            "event_states",
            [
                {"const": "new", "title": "New"},
                {"const": "active", "title": "Active"},
                {"const": "resolved", "title": "Resolved"},
                {"const": "review", "title": "Review"},
            ],
        ),
        (
            get_patrols,
            "status",
            [
                {"const": "active", "title": "Active"},
                {"const": "overdue", "title": "Overdue"},
                {"const": "done", "title": "Done"},
                {"const": "cancelled", "title": "Cancelled"},
            ],
        ),
    ],
)
def test_state_and_status_render_as_labeled_options(task_func, field, expected):
    """The multi-select shows title cased versions of the raw value."""
    from wt_registry.jsonschema import jsonschema_from_task_func

    schema = jsonschema_from_task_func(task_func)["properties"][field]

    assert schema["type"] == "array"
    assert schema["uniqueItems"] is True
    assert "enum" not in schema["items"]
    assert schema["items"]["oneOf"] == expected


def test_live_patrol_legs_on_mep_dev(client):
    tr = TimeRange(
        since=datetime(2026, 1, 5, tzinfo=timezone.utc),
        until=datetime(2026, 1, 7, tzinfo=timezone.utc),
        timezone=UTC_TIMEZONEINFO,
    )
    patrols = get_patrols(client=client, time_range=tr, patrol_types=["ecoscope_leg_test"], status=["done"])
    legs = get_patrol_segments_from_patrols_df(patrols_df=patrols, time_range=tr)
    assert len(legs) == 3
    assert legs["leg_active_seconds"].sum() == 9 * 3600.0
    assert sorted(legs["patrol_elapsed_seconds"].dropna().tolist()) == [2 * 3600.0, 8 * 3600.0]
    named = add_patrol_roster_names(add_patrol_team_names(legs, client.api), client.api)
    assert sorted(named["patrol_member_names"].iloc[0]) == ["Ecoscope Leg Tester A", "Ecoscope Leg Tester B"]
    assert named["patrol_team_name"].iloc[0] != named["patrol_team"].iloc[0]


def test_live_process_patrol_segments_details_on_mep_dev(client):
    """Smoke test against the real API: the task runs on live legs. The test site's patrol forms
    define no fields, so the stored details come back unchanged."""
    tr = TimeRange(
        since=datetime(2026, 1, 5, tzinfo=timezone.utc),
        until=datetime(2026, 1, 7, tzinfo=timezone.utc),
        timezone=UTC_TIMEZONEINFO,
    )
    patrols = get_patrols(client=client, time_range=tr, patrol_types=["ecoscope_leg_test"], status=["done"])
    legs = get_patrol_segments_from_patrols_df(patrols_df=patrols, time_range=tr)
    out = process_patrol_segments_details(df=legs, client=client)
    assert len(out) == len(legs) == 3
    assert out["patrol_segment_details"].tolist() == legs["patrol_segment_details"].tolist()
    assert out["patrol_type_details"].tolist() == legs["patrol_type_details"].tolist()
