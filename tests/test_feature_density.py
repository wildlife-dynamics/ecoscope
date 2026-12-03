import math
import os

import geopandas as gpd
from shapely.geometry import LineString, Point, Polygon, box

import ecoscope
from ecoscope.analysis.feature_density import calculate_feature_density


def test_feature_density_point():
    AOI = gpd.read_file(os.path.join("tests/sample_data/vector", "landscape_grid.gpkg"), layer="AOI")

    grid = gpd.GeoDataFrame(
        geometry=ecoscope.base.utils.create_meshgrid(
            AOI.union_all(), in_crs=AOI.crs, out_crs="EPSG:3857", xlen=5000, ylen=5000, return_intersecting_only=False
        )
    )

    points = gpd.GeoDataFrame(
        data={"values": [2, 500, 34], "other_column": ["one", "two", "t"]},
        geometry=[
            Point(3906043.099, -143047.752),
            Point(3957465.506, -178334.298),
            Point(3957936.393, -178331.41),
        ],
        crs="EPSG:3857",
    )

    density_grid = calculate_feature_density(points, grid, geometry_type="point")
    assert density_grid["density"].sum() == 3
    assert density_grid["density"].max() == 2

    ecoscope.io.raster.grid_to_raster(
        density_grid,
        xlen=5000,
        ylen=5000,
        val_column="density",
        out_dir="tests/test_output",
        raster_name="point_density.tif",
    )


def test_feature_density_point_count_values():
    AOI = gpd.read_file(os.path.join("tests/sample_data/vector", "landscape_grid.gpkg"), layer="AOI")

    grid = gpd.GeoDataFrame(
        geometry=ecoscope.base.utils.create_meshgrid(
            AOI.union_all(), in_crs=AOI.crs, out_crs="EPSG:3857", xlen=5000, ylen=5000, return_intersecting_only=False
        )
    )

    points = gpd.GeoDataFrame(
        data={"values": [2, 500, 34]},
        geometry=[
            Point(3906043.099, -143047.752),
            Point(3957465.506, -178334.298),
            Point(3957936.393, -178331.41),
        ],
        crs="EPSG:3857",
    )

    density_grid = calculate_feature_density(points, grid, geometry_type="point", sum_column="values")
    assert density_grid["density"].sum() == 536
    assert density_grid["density"].max() == 534


def test_feature_density_line():
    AOI = gpd.read_file(os.path.join("tests/sample_data/vector", "landscape_grid.gpkg"), layer="AOI")

    grid = gpd.GeoDataFrame(
        geometry=ecoscope.base.utils.create_meshgrid(
            AOI.union_all(), in_crs=AOI.crs, out_crs="EPSG:3857", xlen=5000, ylen=5000, return_intersecting_only=False
        )
    )

    lines = gpd.GeoDataFrame(
        geometry=[
            LineString([(3906043.099, -143047.752), (3957465.506, -178334.298)]),
            LineString([(3957936.393, -178331.41), (3957465.506, -178334.298)]),
        ],
        crs="EPSG:3857",
    )

    density_grid = calculate_feature_density(lines, grid, geometry_type="line")

    assert math.isclose(density_grid["density"].sum(), 62835.98440960531)
    assert math.isclose(density_grid["density"].max(), 6063.999352799931)
    ecoscope.io.raster.grid_to_raster(
        density_grid,
        xlen=5000,
        ylen=5000,
        val_column="density",
        out_dir="tests/test_output",
        raster_name="line_density.tif",
    )


def test_feature_density_line_sum_values():
    AOI = gpd.read_file(os.path.join("tests/sample_data/vector", "landscape_grid.gpkg"), layer="AOI")

    grid = gpd.GeoDataFrame(
        geometry=ecoscope.base.utils.create_meshgrid(
            AOI.union_all(), in_crs=AOI.crs, out_crs="EPSG:3857", xlen=5000, ylen=5000, return_intersecting_only=False
        )
    )

    lines = gpd.GeoDataFrame(
        data={"timespan_seconds": [3600.0, 600.0]},
        geometry=[
            LineString([(3906043.099, -143047.752), (3957465.506, -178334.298)]),
            LineString([(3957936.393, -178331.41), (3957465.506, -178334.298)]),
        ],
        crs="EPSG:3857",
    )

    density_grid = calculate_feature_density(lines, grid, geometry_type="line", sum_column="timespan_seconds")

    # every fragment of both lines lies within the grid, so the apportioned
    # values must add back up to the column total
    assert math.isclose(density_grid["density"].sum(), 4200.0)

    # a cell fully containing the short line but only part of the long one
    # gets 600s plus the long line's length-fraction share
    lengths = lines.geometry.length
    cell = density_grid.loc[density_grid["density"].idxmax()].geometry
    expected_max = sum(
        lines.loc[i, "timespan_seconds"] * lines.geometry.clip_by_rect(*cell.bounds).length[i] / lengths[i]
        for i in lines.index
    )
    assert math.isclose(density_grid["density"].max(), expected_max)


def _unit_grid():
    # Two 1 km cells side by side, in metres.
    return gpd.GeoDataFrame(geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000)], crs="EPSG:32736")


def test_feature_density_line_sum_keeps_time_standing_still():
    lines = gpd.GeoDataFrame(
        data={"timespan_seconds": [3600.0, 1800.0]},
        geometry=[LineString([(500, 500), (500, 500)]), LineString([(200, 500), (1800, 500)])],
        crs="EPSG:32736",
    )
    density = calculate_feature_density(lines, _unit_grid(), geometry_type="line", sum_column="timespan_seconds")
    # cell 0: the hour standing still + 800/1600 of the half hour; cell 1: the other half
    assert density["density"].tolist() == [3600.0 + 900.0, 900.0]


def test_feature_density_line_uses_the_cells_real_shape():
    # The second cell is clipped to a triangle; its bounding box is still the full square.
    grid = gpd.GeoDataFrame(
        geometry=[box(0, 0, 1000, 1000), Polygon([(1000, 0), (2000, 0), (1000, 1000)])], crs="EPSG:32736"
    )
    lines = gpd.GeoDataFrame(
        data={"timespan_seconds": [1000.0]}, geometry=[LineString([(0, 750), (2000, 750)])], crs="EPSG:32736"
    )
    density = calculate_feature_density(lines, grid, geometry_type="line", sum_column="timespan_seconds")
    # 1000 m of the 2000 m line in the square, 250 m in the triangle (x 1000..1250 at y=750)
    assert density["density"].tolist() == [500.0, 125.0]
    lengths = calculate_feature_density(lines.drop(columns="timespan_seconds"), grid, geometry_type="line")
    assert lengths["density"].tolist() == [1000.0, 250.0]


def test_feature_density_line_on_a_border_counts_once():
    lines = gpd.GeoDataFrame(
        data={"timespan_seconds": [60.0]}, geometry=[LineString([(1000, 200), (1000, 200)])], crs="EPSG:32736"
    )
    density = calculate_feature_density(lines, _unit_grid(), geometry_type="line", sum_column="timespan_seconds")
    assert density["density"].sum() == 60.0


def test_feature_density_line_outside_the_grid():
    lines = gpd.GeoDataFrame(
        data={"timespan_seconds": [60.0]}, geometry=[LineString([(5000, 5000), (6000, 5000)])], crs="EPSG:32736"
    )
    density = calculate_feature_density(lines, _unit_grid(), geometry_type="line", sum_column="timespan_seconds")
    assert density["density"].isna().all()
