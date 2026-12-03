import math
from datetime import datetime, timezone

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest
import shapely.affinity
from shapely.geometry import LineString, Polygon, box

from ecoscope.platform.tasks.analysis import calculate_patrol_coverage, summarize_patrol_grid
from ecoscope.platform.tasks.filter._filter import UTC_TIMEZONEINFO, TimeRange
from ecoscope.platform.tasks.transformation import clip_patrol_tracks_to_legs

# Metres, so every length and share below can be worked out by hand. Coordinates are
# local (x 0-3000, y 0-1000) and shifted to a real place (southern Kenya) by `_at`.
CRS = "EPSG:32736"
X0, Y0 = 750_000, 9_850_000
T0 = pd.Timestamp("2026-06-01T06:00:00Z")


def _hours(h: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(float(h), unit="h")


def _time_range(since: float = 0, until: float = 240) -> TimeRange:
    return TimeRange(
        since=_hours(since).to_pydatetime(), until=_hours(until).to_pydatetime(), timezone=UTC_TIMEZONEINFO
    )


def _at(geom):
    return shapely.affinity.translate(geom, X0, Y0)


def _gdf(geoms, **columns) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(columns, geometry=[_at(g) for g in geoms], crs=CRS)


def _grid() -> gpd.GeoDataFrame:
    # Three 1 km cells in a row: x 0-1000, 1000-2000, 2000-3000.
    return _gdf([box(i * 1000, 0, (i + 1) * 1000, 1000) for i in range(3)])


def _segments(rows: list[tuple]) -> gpd.GeoDataFrame:
    """rows: (patrol_id, leg_id, start_h, end_h, line coords)."""
    lines = [LineString(coords) for *_, coords in rows]
    return gpd.GeoDataFrame(
        {
            "patrol_id": [r[0] for r in rows],
            "patrol_segment_id": [r[1] for r in rows],
            "segment_start": [_hours(r[2]) for r in rows],
            "segment_end": [_hours(r[3]) for r in rows],
            "timespan_seconds": [(r[3] - r[2]) * 3600.0 for r in rows],
            "dist_meters": [line.length for line in lines],
        },
        geometry=[_at(line) for line in lines],
        crs=CRS,
    )


# --- summarize_patrol_grid ----------------------------------------------------------


def test_counts_distinct_patrols_per_cell():
    tracks = _segments(
        [
            ("p1", "l1", 0, 1, [(100, 500), (1500, 500)]),  # cells 0 and 1
            ("p1", "l1", 1, 2, [(1500, 500), (1600, 500)]),  # cell 1 again: same patrol
            ("p2", "l2", 3, 4, [(1200, 500), (2800, 500)]),  # cells 1 and 2
        ]
    )
    grid = summarize_patrol_grid(tracks, _grid(), _time_range())
    assert grid["patrol_count"].tolist() == [1, 2, 1]
    # p1's two segments in cell 1 follow each other: one visit
    assert grid["visit_count"].tolist() == [1, 2, 1]


def _out_and_back() -> gpd.GeoDataFrame:
    # One patrol drives out from cell 0 to cell 2 and back to cell 0, an hour a segment.
    return _segments(
        [
            ("p1", "l1", 0, 1, [(100, 500), (900, 500)]),  # cell 0
            ("p1", "l1", 1, 2, [(900, 500), (2500, 500)]),  # cells 0, 1, 2
            ("p1", "l1", 2, 3, [(2500, 500), (2900, 500)]),  # cell 2
            ("p1", "l1", 3, 4, [(2900, 500), (1500, 500)]),  # cells 2, 1
            ("p1", "l1", 4, 5, [(1500, 500), (200, 500)]),  # cells 1, 0
        ]
    )


def test_counts_separate_visits_by_one_patrol():
    grid = summarize_patrol_grid(_out_and_back(), _grid(), _time_range())
    assert grid["patrol_count"].tolist() == [1, 1, 1]
    # cells 0 and 1 are passed on the way out and again on the way back (2 h and 1 h away);
    # in cell 2 the patrol turned round without leaving
    assert grid["visit_count"].tolist() == [2, 2, 1]


def test_visits_follow_time_not_row_order():
    tracks = _out_and_back().iloc[::-1]
    grid = summarize_patrol_grid(tracks, _grid(), _time_range())
    assert grid["visit_count"].tolist() == [2, 2, 1]


def test_coming_back_sooner_than_min_minutes_away_is_the_same_visit():
    grid = summarize_patrol_grid(_out_and_back(), _grid(), _time_range(), min_minutes_away=90)
    assert grid["visit_count"].tolist() == [2, 1, 1]  # 2 h away from cell 0, 1 h from cell 1
    # a 6 minute dip into the next cell, as along a cell edge, is one visit by default
    tracks = _segments(
        [
            ("p1", "l1", 0, 0.1, [(100, 500), (900, 500)]),  # cell 0
            ("p1", "l1", 0.1, 0.2, [(1100, 500), (1200, 500)]),  # cell 1 only
            ("p1", "l1", 0.2, 0.3, [(900, 600), (100, 600)]),  # cell 0
        ]
    )
    grid = summarize_patrol_grid(tracks, _grid(), _time_range())
    assert grid["visit_count"].tolist() == [1, 1, 0]
    grid = summarize_patrol_grid(tracks, _grid(), _time_range(), min_minutes_away=5)
    assert grid["visit_count"].tolist() == [2, 1, 0]


def test_shares_time_and_distance_by_length_in_each_cell():
    tracks = _segments([("p1", "l1", 0, 2, [(500, 500), (1500, 500)])])  # 2 h over 1000 m, half in each
    grid = summarize_patrol_grid(tracks, _grid(), _time_range())
    assert grid["hours_patrolled"].tolist() == [1.0, 1.0, 0.0]
    assert grid["km_patrolled"].tolist() == [0.5, 0.5, 0.0]
    assert grid["hours_patrolled"].sum() == pytest.approx(tracks["timespan_seconds"].sum() / 3600)


def test_standing_still_keeps_its_time():
    tracks = _segments([("p1", "l1", 0, 3, [(2500, 500), (2500, 500)])])
    grid = summarize_patrol_grid(tracks, _grid(), _time_range())
    assert grid["hours_patrolled"].tolist() == [0.0, 0.0, 3.0]
    assert grid["patrol_count"].tolist() == [0, 0, 1]
    assert grid["visit_count"].tolist() == [0, 0, 1]


def test_days_since_patrol_counts_back_from_the_end_of_the_period():
    tracks = _segments(
        [
            ("p1", "l1", 0, 24, [(100, 500), (900, 500)]),  # cell 0, ends day 1
            ("p2", "l2", 96, 120, [(200, 500), (300, 500)]),  # cell 0 again, ends day 5
        ]
    )
    grid = summarize_patrol_grid(tracks, _grid(), _time_range(until=240))  # period ends day 10
    assert grid.loc[0, "last_patrolled"] == _hours(120)
    assert grid.loc[0, "days_since_patrol"] == pytest.approx(5.0)
    # unpatrolled cells stay empty, for a no-data class
    assert grid.loc[1:, "days_since_patrol"].isna().all()
    assert grid.loc[1:, "last_patrolled"].isna().all()


def test_track_after_the_period_is_cut_off():
    # 4 h from x=0 to x=2000, but the period ends 2 h in: only the first half counts.
    tracks = _segments([("p1", "l1", 0, 4, [(0, 500), (2000, 500)])])
    grid = summarize_patrol_grid(tracks, _grid(), _time_range(until=2))
    assert grid["hours_patrolled"].tolist() == pytest.approx([2.0, 0.0, 0.0])
    assert grid["km_patrolled"].tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert grid.loc[0, "days_since_patrol"] == pytest.approx(0.0)
    assert (grid["days_since_patrol"].dropna() >= 0).all()


def test_study_area_drops_and_clips_cells():
    area = _gdf([Polygon([(0, 0), (1500, 0), (1500, 1000), (0, 1000)])])
    tracks = _segments([("p1", "l1", 0, 3, [(0, 500), (3000, 500)])])
    grid = summarize_patrol_grid(tracks, _grid(), _time_range(), study_area=area)
    assert len(grid) == 2
    assert grid.geometry.area.tolist() == [1_000_000, 500_000]
    # 1 h per km of line; the clipped cell only gets the 500 m inside it
    assert grid["hours_patrolled"].tolist() == pytest.approx([1.0, 0.5])


def test_other_crs_and_extra_prefix_columns():
    tracks = _segments([("p1", "l1", 0, 1, [(100, 500), (900, 500)])]).rename(columns={"patrol_id": "extra__patrol_id"})
    grid = summarize_patrol_grid(tracks.to_crs(4326), _grid(), _time_range())
    assert grid.crs == _grid().crs
    assert grid["patrol_count"].tolist() == [1, 0, 0]
    assert grid["hours_patrolled"].iloc[0] == pytest.approx(1.0, rel=1e-6)


def test_empty_tracks_give_an_unpatrolled_grid():
    grid = summarize_patrol_grid(_segments([]).iloc[0:0], _grid(), _time_range())
    assert grid["patrol_count"].tolist() == [0, 0, 0]
    assert grid["visit_count"].tolist() == [0, 0, 0]
    assert grid["days_since_patrol"].isna().all()


def test_missing_column_is_named():
    tracks = _segments([("p1", "l1", 0, 1, [(100, 500), (900, 500)])]).drop(columns="dist_meters")
    with pytest.raises(ValueError, match="dist_meters"):
        summarize_patrol_grid(tracks, _grid(), _time_range())


# --- calculate_patrol_coverage ------------------------------------------------------


def test_coverage_is_the_patrolled_share_of_the_area():
    grid = _grid().assign(patrol_count=[2, 0, 1])
    assert calculate_patrol_coverage(grid) == pytest.approx(66.67)


def test_coverage_weights_clipped_cells_by_area():
    grid = _gdf([box(0, 0, 1000, 1000), box(1000, 0, 1500, 1000)], patrol_count=[0, 1])
    assert calculate_patrol_coverage(grid) == pytest.approx(33.33)


def test_coverage_from_hours_or_a_flag():
    assert calculate_patrol_coverage(
        _grid().assign(hours_patrolled=[0.0, 0.2, np.nan]), patrolled_column="hours_patrolled"
    ) == pytest.approx(33.33)
    assert calculate_patrol_coverage(
        _grid().assign(visited=[True, True, False]), patrolled_column="visited"
    ) == pytest.approx(66.67)


def test_coverage_in_a_geographic_crs():
    grid = _grid().assign(patrol_count=[1, 0, 0]).to_crs(4326)
    assert calculate_patrol_coverage(grid) == pytest.approx(33.33, abs=0.01)


def test_coverage_needs_the_column():
    with pytest.raises(ValueError, match="patrol_count"):
        calculate_patrol_coverage(_grid())


# --- clip_patrol_tracks_to_legs -----------------------------------------------------


def _legs(rows: list[tuple]) -> pd.DataFrame:
    """rows: (leg_id, start_h, end_h)."""
    return pd.DataFrame(
        {
            "patrol_segment_id": [r[0] for r in rows],
            "segment_start": [_hours(r[1]) for r in rows],
            "segment_end": [_hours(r[2]) for r in rows],
        }
    )


def test_a_pause_between_legs_is_left_out():
    # Leg l1 runs 0-1 h, then a 10 h pause, then leg l2. The track joins the last fix of
    # l1 to the first of l2 with one long segment that is all pause.
    tracks = _segments(
        [
            ("p1", "l1", 0, 1, [(100, 500), (900, 500)]),
            ("p1", "l1", 1, 11, [(900, 500), (2100, 500)]),  # the pause
            ("p1", "l2", 11, 12, [(2100, 500), (2900, 500)]),
        ]
    )
    legs = _legs([("l1", 0, 1), ("l2", 11, 12)])
    clipped = clip_patrol_tracks_to_legs(tracks, legs)
    assert len(clipped) == 2
    grid = summarize_patrol_grid(clipped, _grid(), _time_range())
    assert grid["hours_patrolled"].tolist() == pytest.approx([1.0, 0.0, 1.0])
    assert grid["patrol_count"].tolist() == [1, 0, 1]
    assert grid["visit_count"].tolist() == [1, 0, 1]


def test_a_segment_crossing_the_leg_end_is_cut():
    # 4 h segment over 2000 m, the leg ends after 1 h: keep the first quarter.
    tracks = _segments([("p1", "l1", 0, 4, [(0, 500), (2000, 500)])])
    clipped = clip_patrol_tracks_to_legs(tracks, _legs([("l1", 0, 1)]))
    assert clipped["timespan_seconds"].tolist() == [3600.0]
    assert clipped["dist_meters"].tolist() == [500.0]
    assert clipped.geometry.iloc[0].equals(_at(LineString([(0, 500), (500, 500)])))
    assert clipped["segment_end"].iloc[0] == _hours(1)


def test_segments_without_a_known_leg_are_dropped():
    tracks = _segments([("p1", "l1", 0, 1, [(0, 500), (500, 500)]), ("p1", "lx", 0, 1, [(0, 500), (500, 500)])])
    clipped = clip_patrol_tracks_to_legs(tracks, _legs([("l1", 0, 1)]))
    assert clipped["patrol_segment_id"].tolist() == ["l1"]


def test_extra_prefixed_leg_column():
    tracks = _segments([("p1", "l1", 0, 2, [(0, 500), (500, 500)])]).rename(
        columns={"patrol_segment_id": "extra__patrol_segment_id"}
    )
    clipped = clip_patrol_tracks_to_legs(tracks, _legs([("l1", 0, 1)]))
    assert math.isclose(clipped["timespan_seconds"].iloc[0], 3600.0)


def test_tracks_without_leg_ids_explain_what_to_keep():
    tracks = _segments([("p1", "l1", 0, 1, [(0, 500), (500, 500)])]).drop(columns="patrol_segment_id")
    with pytest.raises(ValueError, match="patrol_segment_id"):
        clip_patrol_tracks_to_legs(tracks, _legs([("l1", 0, 1)]))


def test_time_range_type():
    # TimeRange is always timezone-aware, so comparisons with track times work.
    assert _time_range().until.tzinfo is not None
    assert isinstance(_time_range().since, datetime)
    assert _time_range().since.utcoffset() == timezone.utc.utcoffset(None)
