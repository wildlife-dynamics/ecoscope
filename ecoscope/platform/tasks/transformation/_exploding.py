import logging
from typing import Annotated, cast

import numpy as np
from pydantic import Field
from wt_registry import register

from ecoscope.platform.annotations import AnyDataFrame
from ecoscope.platform.indexes import AllGrouper, UserDefinedGroupers, ValueGrouper

logger = logging.getLogger(__name__)

MEMBER_COLUMNS = ("patrol_members", "patrol_member_names")


@register()
def explode(
    df: AnyDataFrame,
    column_name: Annotated[str, Field(description="The column whose lists become one row per value.")],
    ignore_index: Annotated[
        bool,
        Field(
            description=(
                "Number the rows 0, 1, 2, ... instead of repeating a row's index for each of its values. "
                "Default is False."
            )
        ),
    ] = False,
) -> AnyDataFrame:
    """Give each value of a list column its own row, repeating the row's other columns.

    A value that is not a list keeps its row as it is. An empty list keeps one row, with a
    missing value.
    """
    return cast(
        AnyDataFrame,
        df.explode(column_name, ignore_index),
    )


@register()
def explode_for_groupers(
    df: AnyDataFrame,
    groupers: Annotated[
        AllGrouper | UserDefinedGroupers,
        Field(description="The selected groupers; list-valued columns they group by are exploded."),
    ],
) -> AnyDataFrame:
    """Explode list-valued columns that the selected groupers group by, so each list
    element gets its own row (full credit per member or asset). Empty entries become
    "None". Returns the frame unchanged for `AllGrouper` or when no grouper column holds lists.

    When exploding a member column (`patrol_members` or `patrol_member_names`),
    `leg_member_days` (if present) is first divided by each row's member count (minimum 1),
    so each member row carries one member's days.
    """
    if isinstance(groupers, AllGrouper):
        return df
    for grouper in groupers:
        if not isinstance(grouper, ValueGrouper):
            continue
        col = grouper.index_name
        if col in df.columns and df[col].dropna().map(lambda v: isinstance(v, (list, tuple, np.ndarray))).any():
            if col in MEMBER_COLUMNS and "leg_member_days" in df.columns:
                counts = df[col].map(lambda v: len(v) if isinstance(v, (list, tuple, np.ndarray)) else 1).clip(lower=1)
                df = df.assign(leg_member_days=df["leg_member_days"] / counts)
            df = df.explode(col)
            df[col] = df[col].where(df[col].notna(), "None")
    return df
