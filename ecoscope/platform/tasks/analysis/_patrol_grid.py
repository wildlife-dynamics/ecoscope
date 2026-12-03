"""Patrol effort per grid cell: how many patrols and visits, how recently, how long, and how much of the area.

`summarize_patrol_grid` overlays patrol track segments on a grid (from `create_meshgrid`) and
adds per-cell columns; `calculate_patrol_coverage` turns those into the share of the area
patrolled. Feed them tracks cut to the patrols' legs (`clip_patrol_tracks_to_legs`), so the
pauses between legs aren't counted as patrolling.
"""

import logging
from typing import Annotated, cast

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
from pydantic import Field
from pydantic.json_schema import SkipJsonSchema
from wt_registry import register

from ecoscope.platform.annotations import AdvancedField, AnyGeoDataFrame
from ecoscope.platform.tasks.filter._filter import TimeRange
from ecoscope.platform.tasks.transformation._leg_clip import find_column, trim_segments_to_windows

logger = logging.getLogger(__name__)

PATROL_COUNT = "patrol_count"
VISIT_COUNT = "visit_count"
LAST_PATROLLED = "last_patrolled"
DAYS_SINCE_PATROL = "days_since_patrol"
HOURS_PATROLLED = "hours_patrolled"
KM_PATROLLED = "km_patrolled"

PATROL_ID_COLUMNS = ("patrol_id", "extra__patrol_id")


def _count_visits(pieces: pd.DataFrame, min_minutes_away: float) -> pd.Series:
    """Separate visits per cell, from one row per (segment, cell) piece.

    `pieces` has `cell`, `patrol`, `order` (the segment's place in its patrol's track,
    0, 1, 2, ...), `start` and `end`. A patrol's pieces in a cell from consecutive
    segments are one visit. When segments outside the cell come between two of its
    pieces, the patrol left: that is a new visit if the time from the end of the earlier
    piece's segment to the start of the later one is at least `min_minutes_away`.
    """
    ordered = pieces.sort_values(["cell", "patrol", "order"], kind="stable")
    same_run = (ordered["cell"] == ordered["cell"].shift()) & (ordered["patrol"] == ordered["patrol"].shift())
    left_the_cell = ordered["order"] - ordered["order"].shift() > 1
    away = (ordered["start"] - ordered["end"].shift()).dt.total_seconds() / 60
    new_visit = ~same_run | (left_the_cell & (away >= min_minutes_away))
    return new_visit.groupby(ordered["cell"]).sum()


def _empty_summary(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    grid[PATROL_COUNT] = 0
    grid[VISIT_COUNT] = 0
    grid[LAST_PATROLLED] = pd.Series(pd.NaT, index=grid.index, dtype="datetime64[ns, UTC]")
    grid[DAYS_SINCE_PATROL] = np.nan
    grid[HOURS_PATROLLED] = 0.0
    grid[KM_PATROLLED] = 0.0
    return grid


@register()
def summarize_patrol_grid(
    trajectories: Annotated[
        AnyGeoDataFrame,
        Field(
            description="Patrol track segments, ideally cut to the patrols' legs (clip_patrol_tracks_to_legs).",
            exclude=True,
        ),
    ],
    meshgrid: Annotated[
        AnyGeoDataFrame,
        Field(description="Grid cells over the area (from create_meshgrid).", exclude=True),
    ],
    time_range: Annotated[
        TimeRange,
        Field(description="The report period. Track outside it is left out.", exclude=True),
    ],
    study_area: Annotated[
        AnyGeoDataFrame | SkipJsonSchema[None],
        Field(
            description="If given, the grid is cut to this area: cells outside it are dropped and"
            " cells on its edge are clipped to it.",
            exclude=True,
        ),
    ] = None,
    patrol_id_column: Annotated[
        str | SkipJsonSchema[None],
        AdvancedField(
            default=None,
            description="Column with each segment's patrol id. Leave empty to use `patrol_id`"
            " or `extra__patrol_id`.",
        ),
    ] = None,
    min_minutes_away: Annotated[
        float,
        AdvancedField(
            default=30,
            ge=0,
            description="For the visit count: how long, in minutes, a patrol must be out of a cell"
            " before coming back counts as another visit. Keeps a track running along a cell's edge"
            " from counting many visits.",
        ),
    ] = 30,
) -> AnyGeoDataFrame:
    """Summarize the patrols in each grid cell.

    Adds to every cell of the grid (kept in the grid's CRS):

    - `patrol_count`: distinct patrols whose track entered the cell (0 if none). This is
      the revisitation map: how many separate patrols covered each part of the area.
    - `visit_count`: separate times patrols were in the cell (0 if none). A patrol that
      leaves the cell for at least `min_minutes_away` minutes and comes back counts again,
      so a patrol going out and back along the same road counts twice; this is never less
      than `patrol_count`. Time away is measured between whole track segments, so with
      sparse fixes a short excursion can count as longer than it was.
    - `hours_patrolled` / `km_patrolled`: patrol time and distance in the cell (0 if none).
      Each segment's time and distance are shared between the cells it crosses by its
      length in each, measured in the cell's real shape; a segment with no length (the
      patrol stood still) puts its time in the cell it is in.
    - `last_patrolled`: end time of the latest track in the cell (empty if none).
    - `days_since_patrol`: days from `last_patrolled` to the end of the report period
      (empty if the cell wasn't patrolled), for a "time since last patrol" map.

    Track outside the report period is cut off first, so a patrol running past its end
    can't add time or give a negative number of days. Unpatrolled cells keep empty
    `last_patrolled` / `days_since_patrol`, so `apply_classification`'s `no_data_label`
    can give them their own class.

    Raises:
        ValueError: a required column is missing from the track segments.
    """
    from ecoscope.analysis.feature_density import line_cell_pieces

    grid = gpd.GeoDataFrame(meshgrid[["geometry"]].copy(), geometry="geometry", crs=meshgrid.crs)
    if study_area is not None and not study_area.empty:
        area = cast(gpd.GeoDataFrame, study_area).to_crs(grid.crs).geometry.union_all()
        grid = grid[grid.geometry.intersects(area)]
        grid = grid.set_geometry(grid.geometry.intersection(area))
        grid = grid[~grid.geometry.is_empty]
    grid = grid.reset_index(drop=True)

    if trajectories.empty or grid.empty:
        return cast(AnyGeoDataFrame, _empty_summary(grid))

    for column in ("segment_start", "segment_end", "timespan_seconds", "dist_meters"):
        find_column(trajectories, (column,), column)
    patrol_column = (
        find_column(trajectories, (patrol_id_column,), "patrol id")
        if patrol_id_column
        else find_column(trajectories, PATROL_ID_COLUMNS, "patrol id")
    )

    since = pd.Timestamp(time_range.since)
    until = pd.Timestamp(time_range.until)
    segments = trim_segments_to_windows(
        trajectories,
        pd.Series(since, index=trajectories.index),
        pd.Series(until, index=trajectories.index),
    )
    if segments.empty:
        return cast(AnyGeoDataFrame, _empty_summary(grid))

    pieces = line_cell_pieces(segments.geometry.to_crs(grid.crs), grid.geometry)
    rows = pieces["line"].to_numpy()
    share = pieces["share"].to_numpy()
    starts = pd.to_datetime(segments["segment_start"], utc=True)
    # Each segment's place in its own patrol's track, by start time.
    order = (
        pd.DataFrame({"patrol": segments[patrol_column].to_numpy(), "start": starts.to_numpy()})
        .groupby("patrol", sort=False)["start"]
        .rank(method="first")
        .to_numpy()
    )
    per_piece = pd.DataFrame(
        {
            "cell": pieces["cell"].to_numpy(),
            "patrol": segments[patrol_column].to_numpy()[rows],
            "order": order[rows],
            "start": starts.to_numpy()[rows],
            "end": pd.to_datetime(segments["segment_end"], utc=True).to_numpy()[rows],
            "hours": pd.to_numeric(segments["timespan_seconds"], errors="coerce").fillna(0).to_numpy()[rows]
            * share
            / 3600,
            "km": pd.to_numeric(segments["dist_meters"], errors="coerce").fillna(0).to_numpy()[rows] * share / 1000,
        }
    )
    per_cell = per_piece.groupby("cell").agg(
        **{
            PATROL_COUNT: ("patrol", "nunique"),
            LAST_PATROLLED: ("end", "max"),
            HOURS_PATROLLED: ("hours", "sum"),
            KM_PATROLLED: ("km", "sum"),
        }
    )

    grid[PATROL_COUNT] = per_cell[PATROL_COUNT].reindex(grid.index).fillna(0).astype(int)
    grid[VISIT_COUNT] = _count_visits(per_piece, min_minutes_away).reindex(grid.index).fillna(0).astype(int)
    grid[LAST_PATROLLED] = pd.to_datetime(per_cell[LAST_PATROLLED].reindex(grid.index), utc=True)
    until_utc = until.tz_convert("UTC")
    grid[DAYS_SINCE_PATROL] = (until_utc - grid[LAST_PATROLLED]).dt.total_seconds() / 86400
    grid[HOURS_PATROLLED] = per_cell[HOURS_PATROLLED].reindex(grid.index).fillna(0.0)
    grid[KM_PATROLLED] = per_cell[KM_PATROLLED].reindex(grid.index).fillna(0.0)

    logger.info(
        "Patrol grid: %d of %d cells patrolled by %d patrols in %d visits, %.1f h of %.1f h of track",
        int((grid[PATROL_COUNT] > 0).sum()),
        len(grid),
        segments[patrol_column].nunique(),
        int(grid[VISIT_COUNT].sum()),
        grid[HOURS_PATROLLED].sum(),
        pd.to_numeric(segments["timespan_seconds"], errors="coerce").sum() / 3600,
    )
    return cast(AnyGeoDataFrame, grid)


@register()
def calculate_patrol_coverage(
    grid: Annotated[
        AnyGeoDataFrame,
        Field(description="Grid cells from summarize_patrol_grid.", exclude=True),
    ],
    patrolled_column: Annotated[
        str,
        AdvancedField(
            default=PATROL_COUNT,
            description="Column saying whether a cell was patrolled: a count or amount (patrolled"
            " when above 0) or true/false.",
        ),
    ] = PATROL_COUNT,
) -> float:
    """Percentage of the area that was patrolled (0 to 100, 2 decimals).

    The area of the patrolled cells over the area of all cells, so cells clipped to a
    boundary count by their clipped area. Whether a cell was patrolled comes from the data
    (`patrolled_column` above 0, or true), not from a map label. Areas are measured in the
    grid's UTM zone, so any CRS works.

    The result depends on the cell size: a patrol crossing a corner of a large cell marks
    the whole cell patrolled, so report it with the cell size.

    Raises:
        ValueError: `patrolled_column` is missing, or the grid has no CRS.
    """
    if patrolled_column not in grid.columns:
        raise ValueError(
            f"Column '{patrolled_column}' not found in the grid."
            f" Available columns: {', '.join(str(c) for c in grid.columns)}"
        )
    if grid.crs is None:
        raise ValueError("The grid has no CRS; set one before measuring areas.")
    cells = grid[grid.geometry.notna() & ~grid.geometry.is_empty]
    if cells.empty:
        return 0.0

    values = cells[patrolled_column]
    if pd.api.types.is_bool_dtype(values):
        patrolled = values.fillna(False).astype(bool)
    else:
        patrolled = pd.to_numeric(values, errors="coerce").fillna(0) > 0

    area = cells.geometry.to_crs(cells.estimate_utm_crs()).area
    total = float(area.sum())
    if total == 0:
        return 0.0
    percentage = round(float(area[patrolled].sum()) / total * 100, 2)
    logger.info(
        "Patrolled %d of %d cells: %.2f%% of %.1f km²", int(patrolled.sum()), len(cells), percentage, total / 1e6
    )
    return percentage
