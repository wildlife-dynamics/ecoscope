import logging
from typing import Annotated, cast

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import shapely
import shapely.ops
from pydantic import Field
from wt_registry import register

from ecoscope.platform.annotations import AnyDataFrame, AnyGeoDataFrame

logger = logging.getLogger(__name__)

LEG_ID_COLUMNS = ("patrol_segment_id", "extra__patrol_segment_id")


def find_column(df: pd.DataFrame, candidates: tuple[str, ...], what: str) -> str:
    """The first of `candidates` that `df` has, or a ValueError naming what is missing."""
    for column in candidates:
        if column in df.columns:
            return column
    raise ValueError(
        f"No {what} column ({' or '.join(candidates)}) in the track segments."
        f" Available columns: {', '.join(str(c) for c in df.columns)}"
    )


def trim_segments_to_windows(
    segments: gpd.GeoDataFrame,
    window_start: pd.Series,
    window_end: pd.Series,
) -> gpd.GeoDataFrame:
    """Keep the part of each track segment inside its own time window.

    `window_start` / `window_end` are aligned with `segments` (NaT means no window: the
    segment is dropped). A segment wholly inside its window is kept as is; one wholly
    outside is dropped; one that crosses an edge is cut at the edge, assuming steady speed
    along it: its line is cut to the matching fraction of its length, and
    `segment_start` / `segment_end`, `timespan_seconds` and `dist_meters` are scaled to the
    part kept. Segments with no duration are kept when their time is inside the window.
    """
    start = pd.to_datetime(segments["segment_start"], utc=True)
    end = pd.to_datetime(segments["segment_end"], utc=True)
    w_start = pd.to_datetime(window_start, utc=True)
    w_end = pd.to_datetime(window_end, utc=True)

    keep_start = start.where(start >= w_start, w_start)
    keep_end = end.where(end <= w_end, w_end)
    duration = (end - start).dt.total_seconds()
    instant = (duration == 0) & (start >= w_start) & (start <= w_end)
    inside = ((keep_end > keep_start) | instant).fillna(False).to_numpy(dtype=bool)
    trimmed = segments.loc[inside].copy()
    if trimmed.empty:
        return trimmed

    duration = duration[inside]
    keep_start, keep_end, start = keep_start[inside], keep_end[inside], start[inside]
    with np.errstate(divide="ignore", invalid="ignore"):
        lower = np.where(duration > 0, (keep_start - start).dt.total_seconds() / duration, 0.0)
        upper = np.where(duration > 0, (keep_end - start).dt.total_seconds() / duration, 1.0)
    cut = (lower > 0) | (upper < 1)
    if cut.any():
        geoms = trimmed.geometry.to_numpy()
        geoms[cut] = [
            shapely.ops.substring(line, lo, hi, normalized=True)
            for line, lo, hi in zip(geoms[cut], lower[cut], upper[cut])
        ]
        trimmed = trimmed.set_geometry(gpd.GeoSeries(geoms, index=trimmed.index, crs=trimmed.crs))
        fraction = upper - lower
        for column in ("timespan_seconds", "dist_meters"):
            if column in trimmed.columns:
                trimmed[column] = pd.to_numeric(trimmed[column], errors="coerce") * fraction
        trimmed["segment_start"] = keep_start.to_numpy()
        trimmed["segment_end"] = keep_end.to_numpy()
    return trimmed


@register()
def clip_patrol_tracks_to_legs(
    trajectories: Annotated[
        AnyGeoDataFrame,
        Field(
            description="Patrol track segments (from relocations_to_trajectory) with each fix's leg id"
            " (`patrol_segment_id`).",
            exclude=True,
        ),
    ],
    legs: Annotated[
        AnyDataFrame,
        Field(
            description="Patrol legs (from get_patrol_segments_from_patrols_df), one row per leg with"
            " `patrol_segment_id`, `segment_start` and `segment_end`.",
            exclude=True,
        ),
    ],
) -> AnyGeoDataFrame:
    """Keep only the track a patrol made during its legs.

    Patrol tracks are built per patrol, so the line from the last fix of one leg to the
    first fix of the next spans the pause between them, and a track can run past the end
    of the report period. Each segment is cut to the active time of the leg its first fix
    belongs to: `segment_start` / `segment_end` from the legs, which skip pauses and are
    clipped to the report period. The part of a segment outside its leg is dropped, and
    its time and distance with it (see `trim_segments_to_windows`). Segments whose leg
    isn't in `legs` are dropped.

    Raises:
        ValueError: the track segments have no leg id column; keep `patrol_segment_id`
            in the relocation columns, and fetch observations with patrol details.
    """
    leg_column = find_column(trajectories, LEG_ID_COLUMNS, "patrol leg id")
    if trajectories.empty:
        return trajectories

    windows = legs.drop_duplicates("patrol_segment_id").set_index("patrol_segment_id")
    leg_ids = trajectories[leg_column]
    clipped = trim_segments_to_windows(
        trajectories,
        leg_ids.map(windows["segment_start"]),
        leg_ids.map(windows["segment_end"]),
    )
    logger.info(
        "Clipped patrol tracks to their legs: %d of %d segments kept, %.1f of %.1f h",
        len(clipped),
        len(trajectories),
        pd.to_numeric(clipped.get("timespan_seconds", pd.Series(dtype=float))).sum() / 3600,
        pd.to_numeric(trajectories.get("timespan_seconds", pd.Series(dtype=float))).sum() / 3600,
    )
    return cast(AnyGeoDataFrame, clipped)
