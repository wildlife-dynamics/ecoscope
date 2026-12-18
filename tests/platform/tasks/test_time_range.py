from datetime import datetime, timedelta, timezone
from typing import get_args, get_type_hints

import pytest
from pydantic import TypeAdapter, ValidationError
from wt_registry import ValidatePartial
from wt_registry.jsonschema import jsonschema_from_task_func
from wt_task import task

from ecoscope.platform.tasks.filter import (
    UTC_TIMEZONEINFO,
    CustomTimeRangeOption,
    DynamicTimeRangeOption,
    TimeRange,
    TimeRangeOption,
    TimeRangeOptions,
    TimezoneInfo,
    set_time_range,
)
from ecoscope.platform.tasks.filter._filter import DEFAULT_TIME_FORMAT


def test_time_zone_info_model_validation():
    alias = TimezoneInfo(
        label="UTC (UTC+00:00)",
        tzCode="UTC",
        name="(UTC+00:00) UTC",
        utc="+00:00",
    )
    no_alias = TimezoneInfo(
        label="UTC (UTC+00:00)",
        tzCode="UTC",
        name="(UTC+00:00) UTC",
        utc_offset="+00:00",
    )
    assert alias == no_alias


def test_utc_offset_as_datetime_timezone():
    utc = TimezoneInfo(
        label="UTC (UTC+00:00)",
        tzCode="UTC",
        name="(UTC+00:00) UTC",
        utc_offset="+00:00",
    )
    eat = TimezoneInfo(
        label="Africa/Nairobi (UTC+03:00)",
        tzCode="Africa/Nairobi",
        name="(UTC+03:00) Nairobi",
        utc_offset="+03:00",
    )
    pacific = TimezoneInfo(
        label="America/Los_Angeles (UTC-08:00)",
        tzCode="America/Los_Angeles",
        name="(UTC-08:00) Los Angeles, San Diego, San Jose, San Francisco, Seattle",
        utc_offset="-08:00",
    )

    assert utc.utc_offset_as_datetime_timezone == timezone.utc
    assert eat.utc_offset_as_datetime_timezone == timezone(timedelta(seconds=10800))
    assert pacific.utc_offset_as_datetime_timezone == timezone(timedelta(days=-1, seconds=57600))


def test_set_time_range():
    since = datetime.fromisoformat("2015-01-01T00:00:00+00:00")
    until = datetime.fromisoformat("2016-01-01T00:00:00+00:00")
    timezone = TimezoneInfo(
        label="Africa/Nairobi (UTC+03:00)",
        tzCode="Africa/Nairobi",
        name="(UTC+03:00) Nairobi",
        utc_offset="+03:00",
    )
    time_format = "%d %b %Y %H:%M:%S %Z"
    time_range = set_time_range(since=since, until=until, timezone=timezone, time_format=time_format)

    assert isinstance(time_range, TimeRange)
    assert time_range.since == since
    assert time_range.until == until
    assert time_range.timezone == timezone
    assert time_range.time_format == time_format


def test_set_time_range_with_defaults():
    since = datetime.fromisoformat("2015-01-01T00:00:00+00:00")
    until = datetime.fromisoformat("2016-01-01T00:00:00+00:00")
    time_range = set_time_range(since=since, until=until)

    assert isinstance(time_range, TimeRange)
    assert time_range.since == since
    assert time_range.until == until
    assert time_range.timezone == UTC_TIMEZONEINFO
    assert time_range.time_format == DEFAULT_TIME_FORMAT


def test_set_time_range_mixed_awareness_errors():
    aware_since = datetime.fromisoformat("2015-01-01T00:00:00+00:00")
    aware_until = datetime.fromisoformat("2016-01-01T00:00:00+00:00")
    naive_since = datetime.fromisoformat("2015-01-01T00:00:00")
    naive_until = datetime.fromisoformat("2016-01-01T00:00:00")

    with pytest.raises(ValueError):
        set_time_range(since=aware_since, until=naive_until)

    with pytest.raises(ValueError):
        set_time_range(since=naive_since, until=aware_until)


def test_set_time_range_naive_is_coerced():
    since = datetime.fromisoformat("2015-01-01T00:00:00")
    until = datetime.fromisoformat("2016-01-01T00:00:00")
    expected_since = datetime.fromisoformat("2015-01-01T00:00:00+03:00")
    expected_until = datetime.fromisoformat("2016-01-01T00:00:00+03:00")
    timezone = TimezoneInfo(
        label="Africa/Nairobi (UTC+03:00)",
        tzCode="Africa/Nairobi",
        name="(UTC+03:00) Nairobi",
        utc_offset="+03:00",
    )
    time_range = set_time_range(since=since, until=until, timezone=timezone)

    assert isinstance(time_range, TimeRange)
    assert time_range.since == expected_since
    assert time_range.until == expected_until
    assert time_range.timezone == timezone


_CUSTOM = {"type": "custom", "since": "2001-01-01", "until": "2026-12-31"}


def test_time_range_alternatives_schema_is_optional_but_not_nullable():
    schema = TimeRangeOptions.model_json_schema()
    assert "alternatives" not in schema["required"]
    assert schema["properties"]["alternatives"]["type"] == "array"


def test_public_time_range_option_types():
    adapter = TypeAdapter(TimeRangeOption)
    assert isinstance(adapter.validate_python(_CUSTOM), CustomTimeRangeOption)
    assert isinstance(adapter.validate_python({"type": "yesterday"}), DynamicTimeRangeOption)


@pytest.mark.parametrize(
    "options",
    [
        {"default": {"type": "yesterday"}},
        {"default": _CUSTOM, "alternatives": []},
        {"default": {"type": "last_week"}, "alternatives": [{"type": "last_month"}, _CUSTOM]},
    ],
)
def test_time_range_choices_round_trip(options):
    parsed = TimeRangeOptions.model_validate(options)
    assert parsed.model_dump(mode="json", exclude_none=True) == options


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"default": {"type": "unknown"}},
        {"default": {"type": "yesterday", "since": "2020-01-01"}},
        {"default": {"type": "custom", "since": "2020-01-01"}},
        {"default": {**_CUSTOM, "since": "2021-02-29"}},
        {"default": {**_CUSTOM, "since": "2021-01-01T00:00:00Z"}},
        {"default": {**_CUSTOM, "since": 0}},
        {"default": {**_CUSTOM, "until": "1999-12-31"}},
        {"default": _CUSTOM, "alternative": []},
        {"default": _CUSTOM, "alternatives": None},
        {"default": _CUSTOM, "alternatives": [{**_CUSTOM, "since": "2020-01-01"}]},
        {"default": _CUSTOM, "alternatives": [{"type": "last_week"}, {"type": "last_week"}]},
    ],
)
def test_invalid_time_range_choices(options):
    with pytest.raises(ValidationError):
        TimeRangeOptions.model_validate(options)


def test_time_range_options_opt_in_to_partial_validation():
    annotations = get_type_hints(set_time_range, include_extras=True)
    assert ValidatePartial() in get_args(annotations["time_range_options"])


def test_template_choices_are_hidden_and_preserve_user_dates():
    schema = jsonschema_from_task_func(set_time_range)
    assert set(schema["properties"]) == {"since", "until", "timezone", "time_format"}
    assert set(schema["required"]) == {"since", "until"}
    assert set(schema["$defs"]) == {"TimezoneInfo"}

    since = datetime(2004, 1, 1)
    until = datetime(2012, 12, 31)
    configured = (
        task(set_time_range)
        .validate()
        .partial(time_range_options={"default": _CUSTOM, "alternatives": []}, time_format="%Y")
    )
    assert configured.call(since=since, until=until) == set_time_range(since, until, time_format="%Y")
