import pytest
from pydantic import ValidationError

from ecoscope.platform.tasks.analysis._burned_area import (
    _LAND_COVER_CODE,
    NOT_BURNABLE,
    YEARS_BURNED_CLASSES,
    YEARS_SINCE_CLASSES,
    ExcludeLandCover,
    FirePalette,
    _band_description,
    _rgba,
    palette_colors,
)


@pytest.mark.parametrize("preset", ["YlOrRd", "OrRd", "Reds", "inferno", "Spectral", "RdYlBu", "YlOrBr_r", "inferno_r"])
def test_presets_give_seven_distinct_colours(preset):
    colors = palette_colors(FirePalette(preset=preset), 7)
    assert len(colors) == 7 and len(set(colors)) == 7
    assert all(c.startswith("#") and len(c) == 7 for c in colors)


def test_reversed_preset_walks_the_same_slice_backwards():
    assert palette_colors(FirePalette(preset="inferno_r"), 7) == palette_colors(FirePalette(preset="inferno"), 7)[::-1]


def test_custom_colours_are_blended_to_fill_the_classes():
    colors = palette_colors(FirePalette(preset="custom", colors=["#0000ff", "#ff0000"]), 7)
    assert colors[0] == "#0000ff" and colors[-1] == "#ff0000" and len(set(colors)) == 7


@pytest.mark.parametrize(
    "kwargs",
    [
        {"preset": "custom"},  # custom needs colours
        {"preset": "custom", "colors": ["#ff0000"]},  # at least 2
        {"preset": "custom", "colors": ["red", "#ff0000"]},  # hex only
        {"preset": "custom", "colors": ["#ff0000"] * 8},  # at most 7
        {"preset": "notebook"},  # not a preset
    ],
)
def test_invalid_palettes_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        FirePalette(**kwargs)


def test_classes_have_a_label_per_edge():
    for edges, labels in (YEARS_BURNED_CLASSES, YEARS_SINCE_CLASSES):
        assert len(edges) == len(labels) == 7
        assert edges == sorted(edges)
    assert YEARS_BURNED_CLASSES[1] == ["1", "2–3", "4–6", "7–10", "11–15", "16–20", "21+"]
    assert YEARS_SINCE_CLASSES[1] == ["< 1", "1–2", "2–5", "5–10", "10–15", "15–20", "20+"]


def test_default_exclusions_are_the_dynamic_world_labels_for_land_that_cannot_burn():
    # GOOGLE/DYNAMICWORLD/V1 label: 0 water, 4 crops, 6 built, 7 bare, 8 snow and ice
    assert sorted(_LAND_COVER_CODE[c] for c in NOT_BURNABLE) == [0, 4, 6, 7, 8]
    assert len(_LAND_COVER_CODE) == 9 and _LAND_COVER_CODE["flooded_vegetation"] == 3


def test_exclude_land_cover_is_a_labelled_multi_select_defaulting_to_not_burnable():
    from pydantic import TypeAdapter

    schema = TypeAdapter(ExcludeLandCover).json_schema()
    assert schema["uniqueItems"] and schema["default"] == NOT_BURNABLE
    titles = {o["const"]: o["title"] for o in schema["items"]["oneOf"]}
    assert len(titles) == 9 and titles["shrub_and_scrub"] == "Shrub and Scrub"
    assert TypeAdapter(ExcludeLandCover).validate_python([]) == []  # nothing excluded is allowed


def test_band_description_names_what_nan_stands_for():
    assert _band_description("years_burned", []) == (
        "Years burned (0 = never burned; NaN = outside the area, water or unmapped)"
    )
    assert _band_description("years_since_fire", ["crops", "snow_and_ice"]).endswith(
        "; NaN = outside the area, water or unmapped; excluded land cover: crops, snow and ice)"
    )


def test_rgba():
    assert _rgba("#ff8000") == "rgba(255, 128, 0, 1)"


def _period(since, until):
    from datetime import datetime, timezone

    from ecoscope.platform.tasks.filter._filter import UTC_TIMEZONEINFO, TimeRange

    utc = timezone.utc
    return TimeRange(since=datetime(*since, tzinfo=utc), until=datetime(*until, tzinfo=utc), timezone=UTC_TIMEZONEINFO)


def _clamped(time_range, first_ms, end_ms):
    from unittest.mock import MagicMock, patch

    from ecoscope.platform.tasks.analysis._burned_area import data_period

    with patch("ee.ImageCollection"), patch("ee.List") as ee_list:
        ee_list.return_value = MagicMock(getInfo=MagicMock(return_value=[first_ms, end_ms]))
        return data_period("MODIS/061/MCD64A1", time_range)


def _ms(*ymd):
    from datetime import datetime, timezone

    return int(datetime(*ymd, tzinfo=timezone.utc).timestamp() * 1000)


def test_end_past_the_newest_image_is_clamped_to_that_month():
    # newest image starts 1 Oct 2026; the user asked for the end of Dec 2026
    tr = _clamped(_period((2000, 1, 1), (2026, 12, 31)), _ms(2000, 11, 1), _ms(2026, 10, 1))
    assert (tr.since.year, tr.since.month) == (2000, 11)  # record starts Nov 2000, not Jan
    assert f"{tr.until:%b %Y}" == "Oct 2026"


def test_period_inside_the_record_is_unchanged():
    asked = _period((2010, 1, 1), (2020, 12, 31, 23, 59, 59))
    tr = _clamped(asked, _ms(2010, 1, 1), _ms(2020, 12, 1))
    assert tr.since == asked.since and tr.until == asked.until


def test_no_images_leaves_the_period_alone():
    asked = _period((2030, 1, 1), (2030, 6, 1))
    assert _clamped(asked, None, None) == asked


@pytest.fixture
def legend_of(monkeypatch):
    """Run a layer task with Earth Engine mocked, the period clamped to Nov 2000 – Sep 2026,
    and return the legend it builds."""
    from unittest.mock import MagicMock

    import geopandas as gpd
    from shapely.geometry import box

    from ecoscope.platform.tasks.analysis import _burned_area as ba

    clamped = _period((2000, 11, 1), (2026, 9, 30, 23, 59, 59))
    monkeypatch.setattr(
        ba,
        "data_period",
        lambda image, tr: tr.model_copy(
            update={"since": max(tr.since, clamped.since), "until": min(tr.until, clamped.until)}
        ),
    )
    monkeypatch.setattr(ba, "years_burned_image", lambda image, time_range, exclude: MagicMock())
    monkeypatch.setattr(ba, "years_since_fire_image", lambda image, time_range, exclude: MagicMock())
    monkeypatch.setattr(ba, "_class_index", lambda img, edges: MagicMock())
    monkeypatch.setattr("ee.Image", MagicMock())
    monkeypatch.setattr("ee.ImageCollection", MagicMock())
    monkeypatch.setattr(ba, "_thumbnail_layer", lambda vis, aoi, opacity, legend: legend)
    aoi = gpd.GeoDataFrame({"name": ["a"]}, geometry=[box(35, -2, 35.1, -1.9)], crs="EPSG:4326")
    asked = _period((2000, 1, 1), (2026, 12, 31))

    def run(task, time_range=asked, **kwargs):
        return getattr(ba, task)(client=None, aoi=aoi, image="X", time_range=time_range, **kwargs)

    return run


def test_time_since_legend_names_the_clamped_end(legend_of):
    legend = legend_of("create_time_since_fire_layer", palette=FirePalette(preset="Spectral"))
    assert legend.title == "Years since fire, to Sep 2026"


def test_transparent_unburned_has_no_legend_entry(legend_of):
    legend = legend_of("create_time_since_fire_layer", palette=FirePalette(preset="Spectral"), unburned_color="none")
    assert [v.label for v in legend.values] == YEARS_SINCE_CLASSES[1]


def test_grey_unburned_is_the_last_legend_entry(legend_of):
    legend = legend_of("create_time_since_fire_layer", palette=FirePalette(preset="Spectral"), unburned_color="#9E9E9E")
    assert legend.values[-1].label == "No fire since Nov 2000"
    assert legend.values[-1].color == "rgba(158, 158, 158, 1)"


def test_frequency_legend_names_the_clamped_period(legend_of):
    legend = legend_of("create_fire_frequency_layer", palette=FirePalette(preset="YlOrRd"))
    assert legend.title == "Years burned, Nov 2000 – Sep 2026"


def test_rgba_reads_an_alpha_byte():
    assert _rgba("#D9D9D966") == "rgba(217, 217, 217, 0.4)"


def test_short_period_drops_classes_it_cannot_reach(legend_of):
    six_years = _period((2010, 1, 1), (2015, 12, 31, 23, 59, 59))
    since = legend_of(
        "create_time_since_fire_layer",
        time_range=six_years,
        palette=FirePalette(preset="Spectral"),
        unburned_color="#9E9E9E",
    )
    assert [v.label for v in since.values] == ["< 1", "1–2", "2–5", "5–10", "No fire since Jan 2010"]
    burned = legend_of("create_fire_frequency_layer", time_range=six_years, palette=FirePalette(preset="YlOrRd"))
    assert [v.label for v in burned.values] == ["1", "2–3", "4–6"]


def test_dropped_classes_keep_their_colours(legend_of):
    full = legend_of("create_time_since_fire_layer", palette=FirePalette(preset="Spectral"))
    short = legend_of(
        "create_time_since_fire_layer",
        time_range=_period((2010, 1, 1), (2015, 12, 31)),
        palette=FirePalette(preset="Spectral"),
    )
    assert short.values == full.values[: len(short.values)]


def test_geotiff_marks_outside_as_nan_and_keeps_no_fire(monkeypatch, tmp_path):
    """Earth Engine writes outside the area as -9999 or -inf; the file must hold NaN there, keep -1 (no fire),
    and describe the values in the band description."""
    from unittest.mock import MagicMock

    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin
    from shapely.geometry import box

    from ecoscope.platform.tasks.analysis import _burned_area as ba

    raw = np.array([[-9999, -np.inf], [-1, 2.5]], dtype="float32")
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            width=2,
            height=2,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_origin(35, -1.9, 0.05, 0.05),
        ) as ds:
            ds.write(raw, 1)
        tif = mem.read()
    monkeypatch.setattr(ba, "data_period", lambda image, tr: tr)
    monkeypatch.setattr(ba, "years_since_fire_image", lambda image, time_range, exclude: MagicMock())
    monkeypatch.setattr("ee.Geometry", MagicMock())
    monkeypatch.setattr("requests.get", lambda url, timeout: MagicMock(content=tif))
    aoi = gpd.GeoDataFrame({"name": ["Mara / Serengeti"]}, geometry=[box(35, -2, 35.1, -1.9)], crs="EPSG:4326")

    ba.export_fire_geotiff(
        client=None,
        aoi=aoi,
        image="X",
        time_range=_period((2010, 1, 1), (2015, 12, 31)),
        metric="years_since_fire",
        root_path=str(tmp_path),
    )

    with rasterio.open(tmp_path / "years_since_fire_Mara_Serengeti.tif") as ds:
        out = ds.read(1)
        assert np.isnan(out[0]).all() and out[1].tolist() == [-1, 2.5]
        assert np.isnan(ds.nodata) and ds.descriptions[0].startswith("Years since fire (-1 = no fire")
        assert "excluded land cover: water, crops, built" in ds.descriptions[0]


# Live Earth Engine: Mara / Serengeti burns most years, so 2015–2020 has burned and unburned pixels.


@pytest.fixture
def client():
    import os

    from ecoscope.platform.connections import EarthEngineConnection

    return EarthEngineConnection(
        service_account=os.environ["EE_SERVICE_ACCOUNT"],
        private_key_file=os.environ["EE_PRIVATE_KEY_FILE"],
    ).get_client()


@pytest.fixture
def mara():
    from importlib.resources import files

    import geopandas as gpd

    path = files("ecoscope.platform.tasks.io") / "download-roi.example-return.parquet"
    return gpd.read_parquet(path).loc[["Mara / Serengeti"]].reset_index(drop=True)


_MODIS = "MODIS/061/MCD64A1"


@pytest.mark.io
def test_data_period_clamps_to_the_modis_record(client):
    from ecoscope.platform.tasks.analysis._burned_area import data_period

    tr = data_period(_MODIS, _period((1990, 1, 1), (2100, 1, 1)))
    assert f"{tr.since:%b %Y}" == "Nov 2000"
    assert tr.until.year < 2100 and tr.until.day >= 28  # end of the newest MODIS month


@pytest.mark.io
@pytest.mark.parametrize(
    "task, title, kwargs",
    [
        ("create_fire_frequency_layer", "Years burned, Jan 2015 – Dec 2020", {}),
        ("create_time_since_fire_layer", "Years since fire, to Dec 2020", {"unburned_color": "#D9D9D966"}),
    ],
)
def test_fire_layers_render(client, mara, task, title, kwargs):
    from ecoscope.platform.tasks.analysis import _burned_area as ba
    from ecoscope.platform.tasks.results._pydeck import BitmapLayerDefinition

    layer = getattr(ba, task)(
        client=client,
        aoi=mara,
        image=_MODIS,
        time_range=_period((2015, 1, 1), (2020, 12, 31, 23, 59, 59)),
        palette=ba.FirePalette(preset="custom", colors=["#1026F7", "#27F611", "#F6CB0E", "#F21E08"]),
        opacity=0.8,
        **kwargs,
    )
    assert isinstance(layer, BitmapLayerDefinition) and layer.image.startswith("data:image/png;base64,")
    assert layer.opacity == 0.8 and layer.legend.title == title


@pytest.mark.io
@pytest.mark.parametrize("metric", ["years_burned", "years_since_fire"])
def test_geotiff_holds_real_values(client, mara, tmp_path, metric):
    import numpy as np
    import rasterio

    from ecoscope.platform.tasks.analysis._burned_area import export_fire_geotiff

    path = export_fire_geotiff(
        client=client,
        aoi=mara,
        image=_MODIS,
        time_range=_period((2015, 1, 1), (2020, 12, 31, 23, 59, 59)),
        metric=metric,
        root_path=str(tmp_path),
        scale=5000,  # coarse, to keep the download small
    )
    with rasterio.open(path) as ds:
        inside = ds.read(1)
    inside = inside[~np.isnan(inside)]
    burned = inside[inside > 0]
    assert burned.size and inside.size > burned.size  # some pixels burned, some didn't
    if metric == "years_burned":
        assert set(np.unique(inside)) <= set(range(7))  # whole years, at most the 6 the period touches
    else:
        assert inside.min() >= -1 and burned.max() <= 6  # -1 = no fire; never more than the period's length


def _years_burned(client, tmp_path, bounds, **kwargs):
    import geopandas as gpd
    import rasterio
    from shapely.geometry import box

    from ecoscope.platform.tasks.analysis._burned_area import export_fire_geotiff

    aoi = gpd.GeoDataFrame({"name": ["test"]}, geometry=[box(*bounds)], crs="EPSG:4326")
    path = export_fire_geotiff(
        client=client,
        aoi=aoi,
        image=_MODIS,
        time_range=_period((2015, 1, 1), (2020, 12, 31, 23, 59, 59)),
        metric="years_burned",
        root_path=str(tmp_path),
        **kwargs,
    )
    with rasterio.open(path) as ds:
        return ds.read(1)


def _nan_share(client, tmp_path, bounds, **kwargs):
    import numpy as np

    return float(np.isnan(_years_burned(client, tmp_path, bounds, **kwargs)).mean())


@pytest.mark.io
def test_qa_mask_alone_leaves_out_a_lake(client, tmp_path):
    """Lake Ihema (Akagera NP) is water in MCD64A1's QA band: no data even with no land cover excluded."""
    assert _nan_share(client, tmp_path, (30.76, -1.92, 30.80, -1.86), exclude_land_cover=[]) > 0.5


@pytest.mark.io
def test_land_cover_leaves_out_a_city(client, tmp_path):
    """Central Kigali is built-up: kept with nothing excluded, left out by the default exclusions."""
    kigali = (30.05, -1.96, 30.09, -1.93)
    assert _nan_share(client, tmp_path / "all", kigali, exclude_land_cover=[]) < 0.1
    assert _nan_share(client, tmp_path / "default", kigali) > 0.5


@pytest.mark.io
def test_land_cover_never_drops_a_burned_cell(client, tmp_path):
    """Excluding every land-cover class leaves only burned cells, and all of them: same count as excluding none."""
    akagera_edge = (30.55, -1.90, 30.75, -1.60)
    everything = list(_LAND_COVER_CODE)
    burned = [
        (_years_burned(client, tmp_path / name, akagera_edge, exclude_land_cover=ex) > 0).sum()
        for name, ex in [("none", []), ("all", everything)]
    ]
    assert burned[0] > 100
    assert burned[0] == burned[1]
