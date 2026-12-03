import pandas as pd
import pytest

from ecoscope.base.utils import (
    ModisBegin,
    add_temporal_index,
    add_val_index,
    create_interval_index,
    create_meshgrid,
    create_modis_interval_index,
    groupby_intervals,
    hex_to_rgba,
)


def test_create_meshgrid(aoi_gdf):
    aoi = aoi_gdf.dissolve().iloc[0]["geometry"]
    out_crs = "EPSG:3857"

    mesh = create_meshgrid(
        aoi,
        in_crs="EPSG:4326",
        out_crs=out_crs,
        xlen=100000,
        ylen=100000,
    )

    # at 100kms resolution, we should have 4 big squares
    assert len(mesh) == 4
    assert mesh.intersects(aoi_gdf.to_crs(out_crs).dissolve().iloc[0]["geometry"]).all()


def test_create_meshgrid_aligned(aoi_gdf):
    aoi = aoi_gdf.dissolve().iloc[0]["geometry"]
    out_crs = "EPSG:3857"

    mesh = create_meshgrid(
        aoi, in_crs="EPSG:4326", out_crs=out_crs, xlen=100000, ylen=100000, align_to_existing=aoi_gdf
    )

    existing = aoi_gdf.to_crs(out_crs)
    # Grid starts on the existing min corner, so no cells merely touch the aoi edge
    assert list(mesh.total_bounds[:2]) == pytest.approx(list(existing.total_bounds[:2]))
    assert len(mesh) == 3
    assert (mesh.intersection(existing.dissolve().iloc[0]["geometry"]).area > 0).all()


def test_groupby_intervals(movebank_relocations):
    movebank_relocations.gdf = movebank_relocations.gdf.dropna(subset="extra__external-temperature")

    start_temp = movebank_relocations.gdf["extra__external-temperature"].min()
    end_temp = movebank_relocations.gdf["extra__external-temperature"].max()

    intervals = pd.interval_range(start=start_temp, end=end_temp)
    groupby = groupby_intervals(movebank_relocations.gdf, "extra__external-temperature", intervals)

    # since our range is from min to max the sum of the length of each group should be equivalent to value_counts() -1
    assert len(groupby) == end_temp - start_temp - 1
    assert (
        sum(len(group) for _, group in groupby)
        == sum(count for count in movebank_relocations.gdf["extra__external-temperature"].value_counts()) - 1
    )


def test_create_interval_index():
    intervals = create_interval_index(
        start=pd.Timestamp("2010-01-01 12:00:00"), intervals=6, freq=pd.Timedelta(hours=12)
    )

    assert len(intervals) == 6
    for index, value in enumerate(intervals):
        assert (value.right - value.left).components.hours == 12
        if index > 0:
            # start of the current interval should be end of the previous
            assert value.left == intervals[index - 1].right


def test_create_interval_index_rounded_overlap():
    intervals = create_interval_index(
        start=pd.Timestamp("2010-01-01 12:05:00"),
        intervals=6,
        freq=pd.Timedelta(hours=48),
        overlap=pd.Timedelta(hours=24),
        round_down_to_freq=True,
    )

    assert len(intervals) == 6
    # Check that we actually rounded
    assert intervals[0].left.hour == 0
    for index, value in enumerate(intervals):
        assert (value.right - value.left).components.days == 2
        if index > 0:
            # start of current interval should be the previous end -1
            assert (value.left - intervals[index - 1].right).components.days == -1


def test_create_modis_interval():
    modis_intervals = create_modis_interval_index(
        start=pd.Timestamp("2010-01-01 12:05:00", tz="Africa/Nairobi"),
        intervals=6,
    )

    assert len(modis_intervals) == 6
    for index, value in enumerate(modis_intervals):
        assert (value.right - value.left).components.days == 16
        if index > 0:
            # start of the current interval should be end of the previous
            assert value.left == modis_intervals[index - 1].right


def test_add_val_index():
    df = pd.DataFrame({"colA": [1, 2, 3, 4], "colB": ["A", "B", "C", "D"]})
    df.set_index("colA", inplace=True)

    df = add_val_index(df, "new_index", "colB")
    assert df.index[0] == (1, "A")
    assert df.index.names == ["colA", "new_index"]

    df = add_val_index(df, "newer_index", "value")
    assert df.index[0] == (1, "A", "value")
    assert df.index.names == ["colA", "new_index", "newer_index"]


def test_add_temporal_index(movebank_relocations):
    with_temporal_index = add_temporal_index(
        df=movebank_relocations.gdf, index_name="temporal", time_col="fixtime", directive="%d/%m/%y"
    )

    assert with_temporal_index.index.names == ["event-id", "temporal"]
    assert with_temporal_index.index[0][1] == movebank_relocations.gdf["fixtime"].iloc[0].strftime("%d/%m/%y")


def test_modis_offset():
    ts1 = pd.Timestamp("2022-01-13 17:00:00+0")
    ts2 = pd.Timestamp("2022-12-26 17:00:00+0")
    modis = ModisBegin()
    assert modis.apply(ts1) == pd.Timestamp("2022-01-17 00:00:00+0")
    assert modis.apply(ts2) == pd.Timestamp("2023-01-01 00:00:00+0")


@pytest.mark.parametrize(
    "hex_str,expected",
    [
        ("#000000", (0, 0, 0, 255)),
        ("FFFFFF00", (255, 255, 255, 0)),
        ("#4444AABB", (68, 68, 170, 187)),
        ("#123456", (18, 52, 86, 255)),
    ],
)
def test_hex_to_rgba(hex_str, expected):
    assert hex_to_rgba(hex_str) == expected


@pytest.mark.parametrize(
    "hex_str",
    ["hello", "", "#FF00FNFF", None],
)
def test_hex_to_rgba_invalid(hex_str):
    with pytest.raises(ValueError):
        hex_to_rgba(hex_str)


def test_order_class_labels():
    from ecoscope.base.utils import order_class_labels

    assert order_class_labels(["10.0 - 20.0", "Unvisited", "2.0 - 10.0", "1.0"]) == [
        "1.0",
        "2.0 - 10.0",
        "10.0 - 20.0",
        "Unvisited",
    ]
    assert order_class_labels(["-5 - -1", "-10 - -5"]) == ["-10 - -5", "-5 - -1"]
    assert order_class_labels(["Fast", "Slow", "Medium"]) == ["Fast", "Slow", "Medium"]
    assert order_class_labels([3.0, 1.0, 2.0]) == [1.0, 2.0, 3.0]
