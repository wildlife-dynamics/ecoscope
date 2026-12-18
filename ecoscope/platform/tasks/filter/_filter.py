import re
from datetime import date, datetime, timedelta, timezone
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema, WithJsonSchema
from pydantic_core import TzInfo
from wt_registry import ValidatePartial, register

from ecoscope.platform.annotations import AdvancedField, CacheableModel


class TimezoneInfo(BaseModel, CacheableModel):
    label: str
    tzCode: str
    name: str
    utc_offset: Annotated[str, Field(alias="utc")]

    model_config = ConfigDict(populate_by_name=True)

    @property
    def utc_offset_as_datetime_timezone(self):
        sign = 1 if self.utc_offset[0] == "+" else -1
        hours, minutes = map(int, self.utc_offset[1:].split(":"))
        return timezone(sign * timedelta(hours=hours, minutes=minutes))


DEFAULT_TIME_FORMAT = "%d %b %Y %H:%M:%S"
UTC_TIMEZONEINFO = TimezoneInfo(label="UTC", tzCode="UTC", name="UTC", utc_offset="+00:00")


def _parsed_offset_as_timezone(value: datetime) -> datetime:
    if isinstance(value.tzinfo, TzInfo):
        return value.replace(tzinfo=timezone(value.utcoffset()))  # type: ignore[arg-type]
    return value


class TimeRange(BaseModel, CacheableModel):
    since: datetime
    until: datetime
    timezone: TimezoneInfo
    time_format: str = DEFAULT_TIME_FORMAT

    @model_validator(mode="after")
    def ensure_timezone_awareness(self) -> "TimeRange":
        both_naive = not self.since.tzinfo and not self.until.tzinfo
        both_aware = self.since.tzinfo and self.until.tzinfo
        if not both_naive and not both_aware:
            raise ValueError("Since and until values must both be timezone naive, or both aware")
        if both_naive:
            tz = self.timezone.utc_offset_as_datetime_timezone
            self.since = self.since.replace(tzinfo=tz)
            self.until = self.until.replace(tzinfo=tz)
        else:
            # A dumped `TimeRange` validates back with pydantic's `TzInfo`, whose
            # `%Z` spells the offset differently from the `datetime.timezone` it
            # was built with; normalizing keeps a cached copy formatting the same.
            self.since = _parsed_offset_as_timezone(self.since)
            self.until = _parsed_offset_as_timezone(self.until)
        return self


class BaselineTimeRange(BaseModel):
    """Time range with explicit historical baseline and current period.

    The historical period runs from historical_start to current_start,
    and the current period runs from current_start to current_end.
    """

    historical_start: Annotated[datetime, Field(description="Start of historical baseline period")]
    current_start: Annotated[
        datetime,
        Field(description="End of historical period / start of current period"),
    ]
    current_end: Annotated[datetime, Field(description="End of current analysis period")]


class DynamicTimeRangeOption(BaseModel, extra="forbid"):
    type: Literal["yesterday", "last_week", "last_month"]


class CustomTimeRangeOption(BaseModel, extra="forbid"):
    type: Literal["custom"]
    since: date
    until: date

    @field_validator("since", "until", mode="before")
    @classmethod
    def validate_calendar_date(cls, value: object) -> object:
        # Pydantic also accepts Unix timestamps and midnight datetimes as dates.
        if type(value) is date or (isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value)):
            return value
        raise ValueError("Expected a calendar date in YYYY-MM-DD format")

    @model_validator(mode="after")
    def validate_order(self) -> "CustomTimeRangeOption":
        if self.since > self.until:
            raise ValueError("since must be on or before until")
        return self


TimeRangeOption = Annotated[DynamicTimeRangeOption | CustomTimeRangeOption, Field(discriminator="type")]


class TimeRangeOptions(BaseModel, extra="forbid"):
    """Template choices. Omit alternatives to allow all, or supply [] to offer only the default."""

    default: TimeRangeOption
    alternatives: list[TimeRangeOption] | SkipJsonSchema[None] = None

    @model_validator(mode="after")
    def validate_choices(self) -> "TimeRangeOptions":
        if self.alternatives is None:
            if "alternatives" in self.model_fields_set:
                raise ValueError("Omit alternatives or supply a list")
            return self

        seen = {self.default.type}
        for option in self.alternatives:
            if option.type in seen:
                raise ValueError(f"Duplicate time range choice: {option.type}")
            seen.add(option.type)
        return self


@register(description="Choose the period of time to analyze.")
def set_time_range(
    since: Annotated[datetime, Field(description="The start time")],
    until: Annotated[datetime, Field(description="The end time")],
    timezone: Annotated[
        TimezoneInfo | SkipJsonSchema[None],
        Field(default=None),
    ] = None,
    time_format: Annotated[
        str,
        AdvancedField(
            default=DEFAULT_TIME_FORMAT,
            description="The time format",
        ),
    ] = DEFAULT_TIME_FORMAT,
    # The registry drops the bound option. Suppress its unused definitions too so
    # recompiling a template without options leaves its public schema unchanged.
    time_range_options: Annotated[
        TimeRangeOptions | None,
        WithJsonSchema({}),
        Field(exclude=True),
        ValidatePartial(),
    ] = None,
) -> Annotated[TimeRange, Field(description="Time range filter")]:
    if timezone is None:
        # Assume UTC if no timezone is provided
        timezone = UTC_TIMEZONEINFO
    return TimeRange(since=since, until=until, timezone=timezone, time_format=time_format)


@register()
def get_timezone_from_time_range(
    time_range: TimeRange,
) -> Annotated[TimezoneInfo, Field()]:
    """
    Utility function to return the TimezoneInfo object nested in the provided TimeRange in workflow specs
    """
    return time_range.timezone
