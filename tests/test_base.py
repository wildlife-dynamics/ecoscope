import geopandas as gpd
import geopandas.testing
import numpy as np
import pandas as pd
import pandas.testing
import pytest
import shapely
from shapely.geometry import LineString

import ecoscope


@pytest.fixture
def sample_single_relocs():
    gdf = gpd.read_parquet("tests/sample_data/vector/sample_single_relocs.parquet")
    gdf = ecoscope.io.utils.clean_time_cols(gdf)

    return ecoscope.Relocations.from_gdf(gdf)


@pytest.fixture
def sample_trajectory(movebank_relocations):
    habiba = ecoscope.Relocations(movebank_relocations.gdf[movebank_relocations.gdf["groupby_col"] == "Habiba"])
    traj = ecoscope.Trajectory.from_relocations(habiba)

    return traj


def test_trajectory_is_not_empty(sample_relocs):
    # test there is actually data in trajectory
    trajectory = ecoscope.Trajectory.from_relocations(sample_relocs)
    assert not trajectory.gdf.empty


def test_redundant_columns_in_trajectory(sample_relocs):
    # test there is no redundant column in trajectory
    trajectory = ecoscope.Trajectory.from_relocations(sample_relocs)
    assert "extra__fixtime" not in trajectory.gdf
    assert "extra___fixtime" not in trajectory.gdf
    assert "extra___geometry" not in trajectory.gdf


def test_relocs_speedfilter(sample_relocs):
    relocs_speed_filter = ecoscope.base.RelocsSpeedFilter(max_speed_kmhr=8)
    relocs_after_filter = sample_relocs.apply_reloc_filter(relocs_speed_filter)
    relocs_after_filter.remove_filtered(inplace=True)
    assert sample_relocs.gdf.shape[0] != relocs_after_filter.gdf.shape[0]


def test_relocs_distancefilter(sample_relocs):
    relocs_speed_filter = ecoscope.base.RelocsDistFilter(min_dist_km=1.0, max_dist_km=6.0)
    relocs_after_filter = sample_relocs.apply_reloc_filter(relocs_speed_filter)
    relocs_after_filter.remove_filtered(inplace=True)
    assert sample_relocs.gdf.shape[0] != relocs_after_filter.gdf.shape[0]


def test_relocations_from_gdf_preserve_fields(sample_relocs):
    gpd.testing.assert_geodataframe_equal(sample_relocs.gdf, ecoscope.Relocations.from_gdf(sample_relocs.gdf).gdf)


def _sorted_relocs(relocs):
    return ecoscope.Relocations(
        relocs.gdf.sort_values(["groupby_col", "fixtime"], kind="stable").reset_index(drop=True)
    )


def test_trajectory_from_shuffled_relocations_matches_sorted(movebank_relocations):
    """ERDW-247: `_create_multitraj` pairs adjacent rows via shift(-1), so unordered
    relocations silently yield segments built from unrelated fixes. Callers cannot be
    relied on to sort (the Data Warehouse API guarantees no row order), so
    `from_relocations` must produce the same trajectory either way."""
    ordered = _sorted_relocs(movebank_relocations)
    shuffled = ecoscope.Relocations(ordered.gdf.sample(frac=1, random_state=0).reset_index(drop=True))

    with pytest.warns(UserWarning, match="not time-ordered"):
        from_shuffled = ecoscope.Trajectory.from_relocations(shuffled)
    from_sorted = ecoscope.Trajectory.from_relocations(ordered)

    compared = ["groupby_col", "segment_start", "segment_end", "timespan_seconds", "dist_meters", "speed_kmhr"]
    pandas.testing.assert_frame_equal(
        from_shuffled.gdf[compared].sort_values(["groupby_col", "segment_start"]).reset_index(drop=True),
        from_sorted.gdf[compared].sort_values(["groupby_col", "segment_start"]).reset_index(drop=True),
    )
    # The failure mode this guards against: backwards pairs produce negative timespans.
    assert (from_shuffled.gdf["timespan_seconds"] > 0).all()


def test_trajectory_from_sorted_relocations_does_not_warn(movebank_relocations, recwarn):
    """The already-ordered EarthRanger API path must not emit the reordering warning."""
    ecoscope.Trajectory.from_relocations(_sorted_relocs(movebank_relocations))

    assert [str(w.message) for w in recwarn if "not time-ordered" in str(w.message)] == []


def test_trajectory_properties(movebank_relocations):
    trajectory = ecoscope.Trajectory.from_relocations(movebank_relocations)

    assert "groupby_col" in trajectory.gdf
    assert "segment_start" in trajectory.gdf
    assert "segment_end" in trajectory.gdf
    assert "timespan_seconds" in trajectory.gdf
    assert "speed_kmhr" in trajectory.gdf
    assert "heading" in trajectory.gdf
    assert "geometry" in trajectory.gdf
    assert "junk_status" in trajectory.gdf
    assert "nsd" in trajectory.gdf

    trajectory.gdf = trajectory.gdf.loc[trajectory.gdf.groupby_col == "Habiba"].head(5)

    expected_nsd = pd.Series(
        [0.0008928503827620089, 0.003606306058710857, 0.005832637360735169, 0.057819257649871836, 0.14495082024232853],
        dtype=np.float64,
        index=pd.Index([368706890, 368706891, 368706892, 368706893, 368706894], name="event-id"),
        name="nsd",
    )
    pandas.testing.assert_series_equal(trajectory.gdf["nsd"], expected_nsd)


def test_displacement_property(movebank_relocations):
    trajectory = ecoscope.Trajectory.from_relocations(movebank_relocations)
    expected = pd.Series(
        [2633.9728734217356, 147960.93352796172],
        index=pd.Index(["Habiba", "Salif Keita"], name="groupby_col"),
    )
    pd.testing.assert_series_equal(
        trajectory.gdf.groupby("groupby_col")[trajectory.gdf.columns].apply(ecoscope.trajectory.get_displacement),
        expected,
    )


def test_tortuosity(movebank_relocations):
    trajectory = ecoscope.Trajectory.from_relocations(movebank_relocations)
    expected = pd.Series(
        [51.64971990070838, 75.85297059494991],
        index=pd.Index(["Habiba", "Salif Keita"], name="groupby_col"),
    )
    pd.testing.assert_series_equal(
        trajectory.gdf.groupby("groupby_col")[trajectory.gdf.columns].apply(
            ecoscope.trajectory.get_tortuosity, include_groups=False
        ),
        expected,
    )


def test_turn_angle(movebank_relocations):
    trajectory = ecoscope.Trajectory.from_relocations(movebank_relocations)
    trajectory.gdf = trajectory.gdf.loc[trajectory.gdf.groupby_col == "Habiba"].head(5)
    trajectory.gdf["heading"] = [0, 90, 120, 60, 300]
    turn_angle = trajectory.get_turn_angle()

    expected = pd.Series(
        [np.nan, 90, 30, -60, -120],
        dtype=np.float64,
        index=pd.Index([368706890, 368706891, 368706892, 368706893, 368706894], name="event-id"),
        name="turn_angle",
    )
    pandas.testing.assert_series_equal(turn_angle, expected)

    # Test filtering by dropping a row with index: 368706892.
    trajectory.gdf.drop(368706892, inplace=True)
    turn_angle = trajectory.get_turn_angle()
    expected = pd.Series(
        [np.nan, 90, np.nan, -120],
        dtype=np.float64,
        index=pd.Index([368706890, 368706891, 368706893, 368706894], name="event-id"),
        name="turn_angle",
    )

    pandas.testing.assert_series_equal(turn_angle, expected)


def test_sampling(movebank_relocations):
    relocs_1 = ecoscope.Relocations.from_gdf(
        gpd.GeoDataFrame(
            {"fixtime": pd.date_range(0, periods=1000, freq="1s", tz="utc")},
            geometry=gpd.points_from_xy(x=np.zeros(1000), y=np.linspace(0, 1, 1000)),
            crs=4326,
        )
    )
    traj_1 = ecoscope.Trajectory.from_relocations(relocs_1)
    traj_1.gdf = traj_1.gdf.loc[::2]
    upsampled_noncontiguous_1 = traj_1.upsample("3600S")

    relocs_2 = ecoscope.Relocations.from_gdf(
        gpd.GeoDataFrame(
            {"fixtime": pd.date_range(0, periods=10000, freq="2s", tz="utc")},
            geometry=gpd.points_from_xy(x=np.zeros(10000), y=np.linspace(0, 1, 10000)),
            crs=4326,
        )
    )
    traj_2 = ecoscope.Trajectory.from_relocations(relocs_2)
    traj_2.gdf = traj_2.gdf.loc[::2]
    upsampled_noncontiguous_2 = traj_2.upsample("3S")

    pnts_filter = ecoscope.base.RelocsCoordinateFilter(
        min_x=-5,
        max_x=1,
        min_y=12,
        max_y=18,
        filter_point_coords=[[180, 90], [0, 0]],
    )
    movebank_relocations.apply_reloc_filter(pnts_filter, inplace=True)
    movebank_relocations.remove_filtered(inplace=True)
    trajectory = ecoscope.Trajectory.from_relocations(movebank_relocations)
    downsampled_relocs_noint = trajectory.downsample("10800S", tolerance="900S")
    downsampled_relocs_int = trajectory.downsample("10800S", interpolation=True)

    expected_noncontiguous_1 = gpd.read_feather("tests/test_output/upsampled_noncontiguous_1.feather")
    expected_noncontiguous_2 = gpd.read_feather("tests/test_output/upsampled_noncontiguous_2.feather")
    expected_downsample_noint = gpd.read_feather("tests/test_output/downsampled_relocs_noint.feather")
    expected_downsample_int = gpd.read_feather("tests/test_output/downsampled_relocs.feather")

    gpd.testing.assert_geodataframe_equal(
        upsampled_noncontiguous_1.gdf, expected_noncontiguous_1, check_less_precise=True
    )
    gpd.testing.assert_geodataframe_equal(
        upsampled_noncontiguous_2.gdf, expected_noncontiguous_2, check_less_precise=True
    )
    gpd.testing.assert_geodataframe_equal(
        downsampled_relocs_noint.gdf, expected_downsample_noint, check_less_precise=True
    )
    gpd.testing.assert_geodataframe_equal(downsampled_relocs_int.gdf, expected_downsample_int, check_less_precise=True)


def test_edf_filter(movebank_relocations):
    movebank_relocations.gdf["junk_status"] = True

    empty = movebank_relocations.remove_filtered()
    assert len(empty.gdf) == 0

    reset = movebank_relocations.reset_filter().remove_filtered()
    assert len(reset.gdf) > 0


def test_relocs_from_gdf_with_warnings():
    df = pd.read_feather("tests/sample_data/vector/movebank_data.feather")
    geometry = gpd.points_from_xy(df.pop("location-long"), df.pop("location-lat"))

    gdf = gpd.GeoDataFrame(df, geometry=geometry)

    with pytest.warns(UserWarning, match="CRS was not set"):
        ecoscope.Relocations.from_gdf(gdf, time_col="timestamp")

    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs=4326)
    gdf["timestamp"] = pd.to_datetime(gdf["timestamp"])

    with pytest.warns(UserWarning, match="timestamp is not timezone aware"):
        ecoscope.Relocations.from_gdf(gdf, time_col="timestamp")

    gdf["timestamp"] = "1/1/2000"

    with pytest.warns(UserWarning, match="timestamp is not of type datetime64"):
        ecoscope.Relocations.from_gdf(gdf, time_col="timestamp")


def test_apply_traj_filter(movebank_relocations):
    trajectory = ecoscope.Trajectory.from_relocations(movebank_relocations)

    min_length = 0.2
    max_length = 6000
    min_time = 100
    max_time = 300000
    min_speed = 0.1
    max_speed = 5

    traj_seg_filter = ecoscope.base.TrajSegFilter(
        min_length_meters=min_length,
        max_length_meters=max_length,
        min_time_secs=min_time,
        max_time_secs=max_time,
        min_speed_kmhr=min_speed,
        max_speed_kmhr=max_speed,
    )

    filtered = trajectory.apply_traj_filter(traj_seg_filter)
    filtered.remove_filtered(inplace=True)

    assert filtered.gdf["dist_meters"].min() >= min_length
    assert filtered.gdf["dist_meters"].max() <= max_length

    assert filtered.gdf["timespan_seconds"].min() >= min_time
    assert filtered.gdf["timespan_seconds"].max() <= max_time

    assert filtered.gdf["speed_kmhr"].min() >= min_speed
    assert filtered.gdf["speed_kmhr"].max() <= max_speed


def test_traj_seg_filter_mask_matches_apply_traj_filter(movebank_relocations):
    from ecoscope.trajectory import traj_seg_filter_mask

    traj = ecoscope.Trajectory.from_relocations(movebank_relocations)
    f = ecoscope.base.TrajSegFilter(
        min_length_meters=0.2,
        max_length_meters=6000,
        min_time_secs=100,
        max_time_secs=10 * 60 * 60,
        min_speed_kmhr=0.1,
        max_speed_kmhr=5,
    )
    mask = traj_seg_filter_mask(traj.gdf, f)
    before = traj.gdf["junk_status"].copy()
    traj.apply_traj_filter(f, inplace=True)

    assert mask.dtype == bool
    assert mask.index.equals(traj.gdf.index)
    assert (traj.gdf["junk_status"] == (before | mask)).all()


def test_trajectory_with_single_relocation(sample_single_relocs):
    assert len(sample_single_relocs.gdf["extra__subject_id"].unique()) == 3
    trajectory = ecoscope.Trajectory.from_relocations(sample_single_relocs)
    assert not trajectory.gdf.empty
    assert len(trajectory.gdf["extra__subject_id"].unique()) == 2


def _track_relocs(fixes: dict[str, int], crs: int = 3857) -> ecoscope.Relocations:
    """One subject per key with that many hourly fixes, 1000 m apart."""
    rows = [
        {
            "subject": subject,
            "subtype": "elephant",
            "fixtime": pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(hours=i),
            "geometry": shapely.Point(1000.0 * i, 1000.0 * n),
        }
        for n, (subject, count) in enumerate(fixes.items())
        for i in range(count)
    ]
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)
    return ecoscope.Relocations.from_gdf(gdf, groupby_col="subject")


def test_trajectory_from_single_relocation_per_subject_is_empty():
    full = ecoscope.Trajectory.from_relocations(_track_relocs({"a": 2, "b": 2})).gdf
    with pytest.warns(UserWarning, match="No subject has two or more relocations"):
        empty = ecoscope.Trajectory.from_relocations(_track_relocs({"a": 1, "b": 1})).gdf
    assert empty.empty
    assert list(empty.columns) == list(full.columns)
    assert "extra__subtype" in empty.columns
    pd.testing.assert_series_equal(empty.dtypes, full.dtypes)
    assert empty.crs == full.crs == "EPSG:3857"


def test_trajectory_from_empty_relocations_is_empty():
    relocs = _track_relocs({"a": 2})
    relocs.gdf = relocs.gdf.iloc[:0]
    with pytest.warns(UserWarning, match="No subject has two or more relocations"):
        out = ecoscope.Trajectory.from_relocations(relocs).gdf
    assert out.empty and "segment_start" in out and out.crs == "EPSG:3857"


def test_trajectory_one_multi_fix_subject_among_singles():
    out = ecoscope.Trajectory.from_relocations(_track_relocs({"a": 3, "b": 1, "c": 1})).gdf
    assert out["groupby_col"].tolist() == ["a", "a"]


def test_trajectory_preserves_column_dtypes(sample_single_relocs):
    before = sample_single_relocs.gdf.dtypes
    trajectory = ecoscope.Trajectory.from_relocations(sample_single_relocs)
    after = trajectory.gdf.dtypes

    for col in before.index:
        if after.get(col):  # Dropping columns is okay
            assert after[col] == before[col]


def test_trajectory_apply_spatial_classification(sample_trajectory):
    # four non-uniform, non-overlapping polygons that encompass Habiba's movement
    spatial_regions = gpd.read_file("tests/sample_data/vector/habiba-polys.geojson")
    result = sample_trajectory.apply_spatial_classification(spatial_regions)

    # We expect more individual segments because of cuts at the boundaries of spatial regions
    assert len(result) > len(sample_trajectory.gdf)
    # We expect less distance overall because of the gap between boundaries
    assert result["dist_meters"].sum() < sample_trajectory.gdf["dist_meters"].sum()
    # We expect the mean speed to increase because overall length has decreased
    # and we assume constant speed along the original traj segments
    assert result["speed_kmhr"].mean() > sample_trajectory.gdf["speed_kmhr"].mean()
    assert len(result.spatial_index.unique()) == len(spatial_regions)


def test_trajectory_apply_spatial_classification_regions_overlap(sample_trajectory):
    # four non-uniform, semi-overlapping polygons that encompass Habiba's movement
    spatial_regions = gpd.read_file("tests/sample_data/vector/habiba-polys-overlap.geojson")
    result = sample_trajectory.apply_spatial_classification(spatial_regions)

    # We expect more individual segments because of cuts at the boundaries of spatial regions
    assert len(result) > len(sample_trajectory.gdf)
    # We expect more distance overall and increased mean speed in this case
    # because of double counting in overlapping regions
    assert result["dist_meters"].sum() > sample_trajectory.gdf["dist_meters"].sum()
    assert result["speed_kmhr"].mean() > sample_trajectory.gdf["speed_kmhr"].mean()
    assert len(result.spatial_index.unique()) == len(spatial_regions)


def test_trajectory_apply_spatial_classification_regions_are_not_polys(sample_trajectory):
    # Not polygons, should cause apply_spatial_classification to raise
    not_polygons = gpd.read_file("tests/sample_data/vector/observations.geojson")

    with pytest.raises(ValueError):
        sample_trajectory.apply_spatial_classification(not_polygons)


def test_trajectory_apply_spatial_classification_no_intersection(sample_trajectory):
    spatial_regions = gpd.read_file("tests/sample_data/vector/AOI_sites.gpkg").to_crs(4326)
    result = sample_trajectory.apply_spatial_classification(spatial_regions)
    assert result.empty


def test_coverage_area_km2_empty():
    empty = gpd.GeoDataFrame({"geometry": []}, crs="EPSG:4326")
    assert ecoscope.base.utils.coverage_area_km2(empty, 500.0, merged=True) == 0.0


def test_coverage_area_km2_single_segment():
    # ~1 km east-west line near Nairobi; buffered in local UTM (zone 37S).
    gdf = gpd.GeoDataFrame(geometry=[LineString([(36.800, -1.30), (36.809, -1.30)])], crs="EPSG:4326")

    # ~1 km corridor of full width 500 m -> 1000 m x 500 m rectangle (0.5 km²)
    # plus two semicircular end caps (pi * 250² ≈ 0.196 km²) ≈ 0.70 km².
    area = ecoscope.base.utils.coverage_area_km2(gdf, 500.0, merged=True)
    assert area == pytest.approx(0.697, abs=0.01)


def test_coverage_area_km2_explicit_crs():
    # Explicitly passing the local UTM zone (37S) matches the default estimate.
    gdf = gpd.GeoDataFrame(geometry=[LineString([(36.800, -1.30), (36.809, -1.30)])], crs="EPSG:4326")

    default_area = ecoscope.base.utils.coverage_area_km2(gdf, 500.0, merged=True)
    explicit_area = ecoscope.base.utils.coverage_area_km2(gdf, 500.0, merged=True, crs="EPSG:32737")
    assert explicit_area == pytest.approx(default_area)


def test_coverage_area_km2_merged_vs_summed():
    # Two overlapping parallel segments (~100 m apart) buffered by 250 m/side
    # overlap heavily: summing double-counts the shared ground, the union
    # counts it once, so merged < summed.
    gdf = gpd.GeoDataFrame(
        geometry=[
            LineString([(36.800, -1.300), (36.809, -1.300)]),
            LineString([(36.800, -1.301), (36.809, -1.301)]),
        ],
        crs="EPSG:4326",
    )

    merged = ecoscope.base.utils.coverage_area_km2(gdf, 500.0, merged=True)
    summed = ecoscope.base.utils.coverage_area_km2(gdf, 500.0, merged=False)

    assert merged < summed
