from importlib.resources import files

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point  # type: ignore[import-untyped]
from wt_task import task  # type: ignore[import-untyped]

from ecoscope.platform.tasks.config import _home_range
from ecoscope.platform.tasks.config._home_range import (
    BbmmLocationErrorSettings,
    BbmmMethodArgs,
    BbmmRasterArgs,
    EtdMethodArgs,
    EtdSpeedSettings,
    McpMethodArgs,
    McpShowRelocationsSettings,
    any_is_non_bbmm_method_args,
    any_is_non_etd_method_args,
    call_home_range_from_args,
    get_bbmm_raster_params_from_args,
    get_etd_raster_params_from_args,
    get_rings_correction_from_args,
    get_stroked_from_args,
    relocations_for_points_overlay,
    set_home_range_args,
)


@pytest.fixture(scope="module")
def trajectory_gdf():
    example_input_df_path = (
        files("ecoscope.platform.tasks.preprocessing") / "relocations-to-trajectory.example-return.parquet"
    )
    gdf = gpd.read_parquet(example_input_df_path)
    # Subsampled to keep this test's runtime low.
    return gdf.iloc[::10].copy()


@pytest.fixture
def etd_args():
    return EtdMethodArgs(
        crs="EPSG:3857",
        speed_settings=EtdSpeedSettings(max_speed_factor=1.05),
        percentiles=[50.0, 90.0],
    )


@pytest.fixture
def mcp_args():
    return McpMethodArgs(crs="EPSG:3857", percentiles=[50.0, 90.0])


@pytest.fixture
def bbmm_args():
    return BbmmMethodArgs(
        crs="EPSG:3857",
        location_error_settings=BbmmLocationErrorSettings(location_error=20.0),
        percentiles=[50.0, 90.0],
    )


def test_etd_method_args_get_etd_params(etd_args):
    assert etd_args.get_etd_params() == {
        "auto_scale_or_custom_cell_size": None,
        "crs": "EPSG:3857",
        "max_speed_factor": 1.05,
        "expansion_factor": 1.3,
        "percentiles": [50.0, 90.0],
    }


def test_mcp_method_args_get_mcp_params(mcp_args):
    assert mcp_args.get_mcp_params() == {"crs": "EPSG:3857", "percentiles": [50.0, 90.0]}


def test_bbmm_method_args_get_bbmm_params(bbmm_args):
    assert bbmm_args.get_bbmm_params() == {
        "crs": "EPSG:3857",
        "location_error": 20.0,
        "time_step_seconds": 60.0,
        "expansion_factor": 1.3,
        "percentiles": [50.0, 90.0],
        "max_data_gap_seconds": 14400.0,
    }


def test_bbmm_raster_args_get_bbmm_params():
    args = BbmmRasterArgs(
        crs="EPSG:3857",
        location_error=20.0,
        time_step_seconds=60.0,
        expansion_factor=1.3,
        max_data_gap_seconds=14400.0,
    )
    assert args.get_bbmm_params() == {
        "crs": "EPSG:3857",
        "location_error": 20.0,
        "time_step_seconds": 60.0,
        "expansion_factor": 1.3,
        "max_data_gap_seconds": 14400.0,
    }


def test_set_home_range_args_passthrough(mcp_args):
    assert set_home_range_args(mcp_args) is mcp_args


def test_call_home_range_from_args_etd(trajectory_gdf, etd_args):
    result = call_home_range_from_args(trajectory_gdf, etd_args)
    assert list(result.columns) == ["percentile", "geometry", "area_sqkm"]
    assert len(result) == 2


def test_call_home_range_from_args_bbmm(trajectory_gdf, bbmm_args):
    result = call_home_range_from_args(trajectory_gdf, bbmm_args)
    assert list(result.columns) == ["percentile", "geometry", "area_sqkm"]
    assert len(result) == 2


def test_call_home_range_from_args_mcp(trajectory_gdf, mcp_args):
    result = call_home_range_from_args(trajectory_gdf, mcp_args)
    assert list(result.columns) == ["percentile", "geometry", "area_sqkm"]
    assert len(result) == 2


HOME_RANGE_COLUMNS = ["percentile", "geometry", "area_sqkm"]


@pytest.fixture(scope="module")
def seasonal_gdf(trajectory_gdf):
    # The example covers January 2017; split it into two "seasons" by day of month.
    gdf = trajectory_gdf.copy()
    gdf["season"] = np.where(gdf["segment_start"].dt.day <= 12, "wet", "dry")
    return gdf


@pytest.mark.parametrize("method", ["etd_args", "mcp_args", "bbmm_args"])
def test_grouped_home_range_matches_each_group_on_its_own(seasonal_gdf, method, request):
    args = request.getfixturevalue(method)
    result = call_home_range_from_args(seasonal_gdf.copy(), args, groupby_cols=["season"])

    assert isinstance(result, gpd.GeoDataFrame)
    assert result.crs == args.crs
    assert list(result.columns) == HOME_RANGE_COLUMNS + ["season"]
    for season in ["dry", "wet"]:
        alone = call_home_range_from_args(seasonal_gdf[seasonal_gdf["season"] == season].copy(), args)
        ours = result[result["season"] == season].sort_values("percentile")
        assert ours["percentile"].tolist() == sorted(alone["percentile"].tolist())
        assert ours["area_sqkm"].tolist() == pytest.approx(alone.sort_values("percentile")["area_sqkm"].tolist())


def test_grouped_home_range_by_two_columns(seasonal_gdf, mcp_args):
    result = call_home_range_from_args(seasonal_gdf.copy(), mcp_args, groupby_cols=["groupby_col", "season"])

    assert list(result.columns) == HOME_RANGE_COLUMNS + ["groupby_col", "season"]
    groups = seasonal_gdf.groupby(["groupby_col", "season"]).ngroups
    assert result.groupby(["groupby_col", "season"]).ngroups == groups
    assert len(result) == groups * len(mcp_args.percentiles)


def test_grouped_home_range_passes_the_return_schema(seasonal_gdf, etd_args):
    result = (
        task(call_home_range_from_args)
        .validate()
        .call(trajectory_gdf=seasonal_gdf.copy(), args=etd_args, groupby_cols=["season"])
    )
    assert "season" in result.columns


def test_grouped_home_range_with_no_segments_left_keeps_its_columns(seasonal_gdf, etd_args):
    no_seasons = seasonal_gdf.assign(season=None)
    result = call_home_range_from_args(no_seasons, etd_args, groupby_cols=["season"])

    assert isinstance(result, gpd.GeoDataFrame)
    assert result.empty
    assert list(result.columns) == HOME_RANGE_COLUMNS + ["season"]
    assert result.crs == etd_args.crs


def test_grouped_home_range_keeps_segments_with_no_group_value_if_asked(seasonal_gdf, mcp_args):
    gdf = seasonal_gdf.copy()
    gdf.loc[gdf["season"] == "dry", "season"] = None

    dropped = call_home_range_from_args(gdf, mcp_args, groupby_cols=["season"])
    kept = call_home_range_from_args(gdf, mcp_args, groupby_cols=["season"], drop_null_groups=False)

    assert dropped["season"].tolist() == ["wet", "wet"]
    assert kept["season"].isna().sum() == 2
    assert (kept["season"] == "wet").sum() == 2


def test_grouped_home_range_is_a_geodataframe_when_a_group_has_no_raster(seasonal_gdf, etd_args, monkeypatch):
    # When ETD can't build a raster it returns a plain, empty DataFrame with no CRS. Make the
    # first group ("dry") do that: the combined result must still be a GeoDataFrame in args.crs.
    no_raster = pd.DataFrame(
        {
            "percentile": pd.Series(dtype="float64"),
            "geometry": gpd.GeoSeries(dtype="geometry"),
            "area_sqkm": pd.Series(dtype="float64"),
        }
    )
    real = _home_range._call_home_range

    def call(trajectory_gdf, args):
        return no_raster.copy() if (trajectory_gdf["season"] == "dry").all() else real(trajectory_gdf, args)

    monkeypatch.setattr(_home_range, "_call_home_range", call)
    result = call_home_range_from_args(seasonal_gdf.copy(), etd_args, groupby_cols=["season"])

    assert isinstance(result, gpd.GeoDataFrame)
    assert result.crs == etd_args.crs
    assert set(result["season"]) == {"wet"}
    assert list(result.columns) == HOME_RANGE_COLUMNS + ["season"]


def test_grouped_home_range_missing_column_raises(trajectory_gdf, etd_args):
    with pytest.raises(ValueError, match="groupby_cols not found"):
        call_home_range_from_args(trajectory_gdf.copy(), etd_args, groupby_cols=["season"])


def test_empty_groupby_cols_is_the_ungrouped_result(trajectory_gdf, mcp_args):
    ungrouped = call_home_range_from_args(trajectory_gdf.copy(), mcp_args)
    empty = call_home_range_from_args(trajectory_gdf.copy(), mcp_args, groupby_cols=[])
    assert list(empty.columns) == HOME_RANGE_COLUMNS
    assert empty["area_sqkm"].tolist() == pytest.approx(ungrouped["area_sqkm"].tolist())


def test_get_stroked_from_args(etd_args, mcp_args, bbmm_args):
    assert get_stroked_from_args(mcp_args) is True
    assert get_stroked_from_args(etd_args) is False
    assert get_stroked_from_args(bbmm_args) is False


def test_get_rings_correction_from_args(etd_args, mcp_args, bbmm_args):
    assert get_rings_correction_from_args(mcp_args) is True
    assert get_rings_correction_from_args(etd_args) is False
    assert get_rings_correction_from_args(bbmm_args) is False


@pytest.fixture
def relocations_gdf():
    return gpd.GeoDataFrame(
        {"fixtime": ["2020-01-01T00:00:00Z", "2020-01-02T00:00:00Z"]},
        geometry=[Point(0, 0), Point(1, 1)],
        crs="EPSG:4326",
    )


def test_relocations_for_points_overlay_mcp_shown(relocations_gdf):
    args = McpMethodArgs(
        crs="EPSG:3857",
        percentiles=[50.0],
        show_relocations_settings=McpShowRelocationsSettings(show_relocations=True),
    )
    result = relocations_for_points_overlay(relocations_gdf, args)
    assert len(result) == 2


def test_relocations_for_points_overlay_mcp_hidden_by_default(relocations_gdf, mcp_args):
    result = relocations_for_points_overlay(relocations_gdf, mcp_args)
    assert len(result) == 0


def test_relocations_for_points_overlay_etd_always_empty(relocations_gdf, etd_args):
    result = relocations_for_points_overlay(relocations_gdf, etd_args)
    assert len(result) == 0


def test_any_is_non_etd_method_args(etd_args, mcp_args):
    assert any_is_non_etd_method_args(etd_args, etd_args) is False
    assert any_is_non_etd_method_args(etd_args, mcp_args) is True


def test_get_etd_raster_params_from_args(etd_args):
    params = get_etd_raster_params_from_args(etd_args)
    assert params.crs == "EPSG:3857"
    assert params.max_speed_factor == 1.05
    assert params.expansion_factor == 1.3
    assert params.percentiles == [50.0, 90.0]
    assert params.opacity == 1.0
    assert params.band_count == 1
    assert params.nodata_value == "nan"


def test_any_is_non_bbmm_method_args(bbmm_args, mcp_args):
    assert any_is_non_bbmm_method_args(bbmm_args, bbmm_args) is False
    assert any_is_non_bbmm_method_args(bbmm_args, mcp_args) is True


def test_get_bbmm_raster_params_from_args(bbmm_args):
    params = get_bbmm_raster_params_from_args(bbmm_args)
    assert params.crs == "EPSG:3857"
    assert params.location_error == 20.0
    assert params.time_step_seconds == 60.0
    assert params.expansion_factor == 1.3
    assert params.max_data_gap_seconds == 14400.0
