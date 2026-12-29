from typing import Annotated, Any, cast

import numpy as np
import pandas as pd
from pydantic import Field
from wt_registry import register

from ecoscope.platform.annotations import AnyDataFrame

LEG_NAME_COLUMNS = ["patrol_team_name", "patrol_member_names", "patrol_asset_names"]


@register()
def add_leg_names_to_tracks(
    df: Annotated[AnyDataFrame, Field(description="Track frame carrying a `patrol_segment_id` column.", exclude=True)],
    legs: Annotated[
        AnyDataFrame,
        Field(description="Leg frame with resolved `patrol_team_name`, `patrol_member_names`, `patrol_asset_names`."),
    ],
) -> Annotated[AnyDataFrame, Field(description="The track frame with the three leg name columns added.")]:
    """Copy `patrol_team_name`, `patrol_member_names` and `patrol_asset_names` from the leg frame
    onto the track frame by `patrol_segment_id`, so the names are resolved once (on the legs) and
    both frames group by the same keys. Rows whose segment has no leg, and every row when the
    frame has no `patrol_segment_id` column (no `patrol_schemas` flag), get "None". Row count,
    order and index are preserved; list-valued name columns stay lists.
    """
    df = df.copy()
    if "patrol_segment_id" not in df.columns or legs.empty:
        for col in LEG_NAME_COLUMNS:
            df[col] = "None"
        return cast(AnyDataFrame, df)

    lookup = legs.drop_duplicates("patrol_segment_id").set_index("patrol_segment_id")
    for col in LEG_NAME_COLUMNS:
        if col not in lookup.columns:
            df[col] = "None"
            continue
        values = df["patrol_segment_id"].map(lookup[col])
        df[col] = values.map(lambda v: v if isinstance(v, (list, tuple, np.ndarray)) or not pd.isna(v) else "None")
    return cast(AnyDataFrame, df)


@register()
def add_leg_details_to_tracks(
    df: Annotated[AnyDataFrame, Field(description="Track frame carrying a `patrol_segment_id` column.", exclude=True)],
    legs: Annotated[
        AnyDataFrame,
        Field(description="Leg frame with its patrol details unpacked by `unpack_patrol_details`.", exclude=True),
    ],
    columns: Annotated[list[dict[str, Any]], Field(exclude=True)],
) -> Annotated[AnyDataFrame, Field(description="The track frame with its legs' patrol detail columns added.")]:
    """Copy the patrol detail columns that `columns` describes (as `describe_patrol_details` gives
    them) from the leg frame onto the track frame by `patrol_segment_id`, so the details are
    unpacked once (on the legs) and both frames name them alike. Rows whose segment has no leg
    are null; a frame with no `patrol_segment_id` column, and an empty leg frame, gain nothing.
    A detail named as a column the tracks already have is not copied. Row count, order and index
    are preserved.
    """
    if "patrol_segment_id" not in df.columns or legs.empty or "patrol_segment_id" not in legs.columns:
        return df
    lookup = legs.drop_duplicates("patrol_segment_id").set_index("patrol_segment_id")
    names = [c["name"] for c in columns if c["name"] in lookup.columns and c["name"] not in df.columns]
    if not names:
        return df
    copied = {name: df["patrol_segment_id"].map(lookup[name]) for name in names}
    return cast(AnyDataFrame, pd.concat([df, pd.DataFrame(copied, index=df.index)], axis=1))


@register()
def add_patrol_type_display_from_legs(
    df: Annotated[
        AnyDataFrame,
        Field(
            description="Track or event frame whose `patrol_type` (or `patrol_type__value`, when present) "
            "holds the type's value (slug).",
            exclude=True,
        ),
    ],
    legs: Annotated[
        AnyDataFrame,
        Field(description="Leg frame with `patrol_type` as the display name and the slug in `patrol_type__value`."),
    ],
) -> Annotated[
    AnyDataFrame,
    Field(description="The frame with `patrol_type` as the display name and the slug in `patrol_type__value`."),
]:
    """Copy the patrol type display names resolved on the leg frame (`add_patrol_type_display_names`)
    onto a track or event frame by slug lookup, so the three row kinds share one `patrol_type`
    value. The slug is read from `patrol_type__value` when the frame already has it (the track
    frame stores the type's UUID in `patrol_type` and the slug in `patrol_type__value`), else
    from `patrol_type`, which is then copied into `patrol_type__value`. `patrol_type` becomes
    the display name; slugs the leg frame does not carry become the slug, which is also what
    every row gets when the leg frame is empty or lacks the two columns. A frame with only
    `patrol_type__value` (warehouse track frames carry no `patrol_type`) gets `patrol_type`
    built from it. A frame with neither column is returned unchanged. Row count, order and
    index are preserved.
    """
    if "patrol_type" not in df.columns and "patrol_type__value" not in df.columns:
        return df
    df = df.copy()
    if "patrol_type" not in df.columns:
        df["patrol_type"] = df["patrol_type__value"]
    lookup: dict = {}
    if not legs.empty and {"patrol_type", "patrol_type__value"} <= set(legs.columns):
        named = legs[["patrol_type__value", "patrol_type"]].dropna().drop_duplicates("patrol_type__value")
        lookup = dict(zip(named["patrol_type__value"], named["patrol_type"]))
    if "patrol_type__value" not in df.columns:
        df["patrol_type__value"] = df["patrol_type"]
    df["patrol_type"] = [
        current if pd.isna(slug) else lookup.get(slug, slug)
        for slug, current in zip(df["patrol_type__value"], df["patrol_type"])
    ]
    return cast(AnyDataFrame, df)


@register()
def add_patrol_subject_ids(
    df: Annotated[
        AnyDataFrame, Field(description="Track, event or leg frame with a `patrol_segment_id` column.", exclude=True)
    ],
    patrols_df: Annotated[
        AnyDataFrame, Field(description="Patrols frame with `patrol_segments`, as read by `get_patrols`.")
    ],
) -> Annotated[AnyDataFrame, Field(description="The frame with `patrol_subject_id` added.")]:
    """Add `patrol_subject_id`, the `leader.id` of each row's patrol segment, by `patrol_segment_id`.
    Rows whose segment is not found or has no leader, and every row when the frame has no
    `patrol_segment_id` column, get null. Row count, order and index are preserved.
    """
    leaders = {
        segment.get("id"): (segment.get("leader") or {}).get("id")
        for segments in patrols_df.get("patrol_segments", [])
        if isinstance(segments, (list, tuple, np.ndarray))
        for segment in segments
        if isinstance(segment, dict)
    }
    df = df.copy()
    segment_ids = df["patrol_segment_id"] if "patrol_segment_id" in df.columns else pd.Series(None, index=df.index)
    df["patrol_subject_id"] = [leaders.get(s) if isinstance(s, str) else None for s in segment_ids]
    return cast(AnyDataFrame, df)
