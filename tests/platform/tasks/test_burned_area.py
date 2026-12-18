import pytest
from pydantic import ValidationError

from ecoscope.platform.tasks.analysis._burned_area import (
    YEARS_BURNED_CLASSES,
    YEARS_SINCE_CLASSES,
    FirePalette,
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


def test_end_in_an_east_of_utc_zone_names_the_data_month():
    # Nairobi (UTC+3): MODIS months start at midnight UTC, 03:00 there; the end must still be 31 Oct, not 1 Nov
    from datetime import datetime, timedelta, timezone

    from ecoscope.platform.tasks.filter._filter import TimeRange, TimezoneInfo

    eat = timezone(timedelta(hours=3))
    asked = TimeRange(
        since=datetime(2000, 1, 1, tzinfo=eat),
        until=datetime(2026, 12, 18, 23, 59, tzinfo=eat),
        timezone=TimezoneInfo(label="Africa/Nairobi", tzCode="Africa/Nairobi", name="Nairobi", utc_offset="+03:00"),
    )
    tr = _clamped(asked, _ms(2000, 11, 1), _ms(2026, 10, 1))
    assert f"{tr.since:%b %Y}" == "Nov 2000" and f"{tr.until:%b %Y}" == "Oct 2026"
    assert tr.until == datetime(2026, 11, 1, tzinfo=eat) - timedelta(milliseconds=1)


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
    monkeypatch.setattr(ba, "years_burned_image", lambda image, time_range: MagicMock())
    monkeypatch.setattr(ba, "years_since_fire_image", lambda image, time_range: MagicMock())
    monkeypatch.setattr(ba, "_class_index", lambda img, edges: MagicMock())
    monkeypatch.setattr("ee.Image", MagicMock())
    monkeypatch.setattr("ee.ImageCollection", MagicMock())
    monkeypatch.setattr(ba, "_thumbnail_layer", lambda vis, aoi, opacity, legend, classes=None: legend)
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
    assert legend.title == "Number of years with fire, Nov 2000 – Sep 2026"


def test_rgba_reads_an_alpha_byte():
    assert _rgba("#D9D9D966") == "rgba(217, 217, 217, 0.4)"


def _png(pixels):
    """A small RGBA PNG from rows of (r, g, b, a)."""
    import io

    import numpy as np
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.array(pixels, dtype="uint8"), "RGBA").save(out, format="PNG")
    return out.getvalue()


def _rgb(color):
    import re

    return tuple(int(float(v)) for v in re.findall(r"[\d.]+", color)[:3])


@pytest.fixture
def drawn_layer(monkeypatch):
    """Run a fire layer task with Earth Engine mocked and its picture given; returns the layer."""
    from unittest.mock import MagicMock

    import geopandas as gpd
    from shapely.geometry import box

    from ecoscope.platform.tasks.analysis import _burned_area as ba

    monkeypatch.setattr(ba, "data_period", lambda image, tr: tr)
    monkeypatch.setattr(ba, "years_burned_image", lambda image, time_range: MagicMock())
    monkeypatch.setattr(ba, "years_since_fire_image", lambda image, time_range: MagicMock())
    monkeypatch.setattr(ba, "_class_index", lambda img, edges: MagicMock())
    for name in ("ee.Image", "ee.ImageCollection", "ee.Geometry"):
        monkeypatch.setattr(name, MagicMock())
    aoi = gpd.GeoDataFrame({"name": ["a"]}, geometry=[box(35, -2, 35.1, -1.9)], crs="EPSG:4326")

    def run(task, png, **kwargs):
        monkeypatch.setattr("requests.get", lambda url, timeout: MagicMock(content=png))
        return getattr(ba, task)(
            client=None, aoi=aoi, image="X", time_range=_period((2000, 11, 1), (2026, 10, 31)), **kwargs
        )

    return run


def test_legend_lists_only_the_classes_drawn(drawn_layer):
    colors = palette_colors(FirePalette(preset="YlOrRd"), 7)
    one, seven = (_rgb(_rgba(colors[k])) for k in (0, 3))
    png = _png([[(*one, 255), (*seven, 128)], [(0, 0, 0, 0), (*one, 40)]])  # classes 1 and 7–10, edges faded
    layer = drawn_layer("create_fire_frequency_layer", png, palette=FirePalette(preset="YlOrRd"))
    assert [v.label for v in layer.legend.values] == ["1", "7–10"]
    assert [v.color for v in layer.legend.values] == [_rgba(colors[0]), _rgba(colors[3])]


def test_grey_is_listed_only_if_drawn(drawn_layer):
    colors = palette_colors(FirePalette(preset="Spectral"), 7)
    old = _rgb(_rgba(colors[6]))
    kwargs = {"palette": FirePalette(preset="Spectral"), "unburned_color": "#9E9E9E66"}
    with_grey = drawn_layer("create_time_since_fire_layer", _png([[(*old, 255), (158, 158, 158, 102)]]), **kwargs)
    assert [v.label for v in with_grey.legend.values] == ["20+", "No fire since Nov 2000"]
    no_grey = drawn_layer("create_time_since_fire_layer", _png([[(*old, 255), (0, 0, 0, 0)]]), **kwargs)
    assert [v.label for v in no_grey.legend.values] == ["20+"]


def test_nothing_drawn_lists_no_classes(drawn_layer):
    layer = drawn_layer("create_fire_frequency_layer", _png([[(0, 0, 0, 0)]]), palette=FirePalette(preset="YlOrRd"))
    assert layer.legend.values == [] and layer.legend.title.startswith("Number of years with fire")


def test_picture_carries_every_class_colour_and_keeps_its_pixels(drawn_layer):
    import base64
    import io

    import numpy as np
    from PIL import Image

    from ecoscope.platform.tasks.analysis import _burned_area as ba

    colors = palette_colors(FirePalette(preset="Spectral"), 7)
    png = _png([[(*_rgb(_rgba(colors[2])), 255), (0, 0, 0, 0)]])
    layer = drawn_layer(
        "create_time_since_fire_layer", png, palette=FirePalette(preset="Spectral"), unburned_color="#9E9E9E66"
    )
    out = base64.b64decode(layer.image.split(",", 1)[1])
    same = np.array_equal(np.array(Image.open(io.BytesIO(out))), np.array(Image.open(io.BytesIO(png))))
    assert same  # the map draws exactly the same picture
    assert ba._fire_classes(out) == {
        "labels": YEARS_SINCE_CLASSES[1],
        "colors": [_rgba(c) for c in colors],
        "unburned": {"label": "No fire since Nov 2000", "color": "rgba(158, 158, 158, 0.4)"},
    }


def test_note_is_read_from_a_full_size_picture():
    import io

    import numpy as np
    from PIL import Image

    from ecoscope.platform.tasks.analysis import _burned_area as ba

    noise = np.random.default_rng(0).integers(0, 255, (1024, 1024, 4), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(noise).save(buf, "PNG")  # several data chunks, like Earth Engine's pictures
    assert ba._fire_classes(ba._with_fire_classes(buf.getvalue(), _CLASSES)) == _CLASSES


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
    monkeypatch.setattr(ba, "years_since_fire_image", lambda image, time_range: MagicMock())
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
        ("create_fire_frequency_layer", "Number of years with fire, Jan 2015 – Dec 2020", {}),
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


# The time slider: `_slider_data` (Earth Engine) is mocked; these check what the task does with it.

_CLASSES = {"labels": ["1"], "colors": ["rgba(16, 38, 247, 1)"], "unburned": None}


def _map(png: bytes) -> str:
    """A map page whose fire layer has this picture."""
    import base64

    image = "data:image/png;base64," + base64.b64encode(png).decode()
    return (
        "<html><head></head><body><div id='deck-container'></div>"
        f'<script>draw({{"layers": [{{"@@type": "BitmapLayer", "image": "{image}"}}]}})</script></body></html>'
    )


def _noted_map(classes=_CLASSES):
    from ecoscope.platform.tasks.analysis._burned_area import _with_fire_classes

    return _map(_with_fire_classes(_png([[(16, 38, 247, 255)]]), classes))


_MAP = "<html><head></head><body><div id='deck-container'></div><script>draw()</script></body></html>"


@pytest.fixture
def slider(monkeypatch):
    """Run add_fire_time_slider with Earth Engine mocked; `seen` records what `_slider_data` was asked for."""
    import geopandas as gpd
    from shapely.geometry import box

    from ecoscope.platform.tasks.analysis import _burned_area as ba

    seen = []
    monkeypatch.setattr(ba, "data_period", lambda image, tr: tr)

    def fake_data(image, time_range, aoi, metric):
        seen.append({"time_range": time_range, "aoi": aoi, "metric": metric})
        return {"metric": metric, "months": ["2016-07"]}

    monkeypatch.setattr(ba, "_slider_data", fake_data)
    aoi = gpd.GeoDataFrame({"name": ["a"]}, geometry=[box(35, -2, 35.1, -1.9)], crs="EPSG:4326")

    def run(map_html=None, aoi=aoi, time_range=_period((2000, 11, 1), (2016, 7, 31)), metric="years_burned"):
        map_html = map_html or _noted_map()
        return ba.add_fire_time_slider(
            client=None, map_html=map_html, aoi=aoi, image="X", time_range=time_range, metric=metric
        )

    run.seen = seen
    run.ba = ba
    return run


def test_slider_is_added_once_before_body_end(slider):
    out = slider()
    assert out.count("const D = ") == 1
    assert out.index("const D = ") < out.rindex("</body>")
    start = out.index("<script>const D = ")
    end = out.rindex("</body>")
    assert out[:start] + out[end:] == _noted_map()  # nothing else on the page changes
    assert '"metric": "years_burned"' in out


def test_slider_gets_every_class_colour_from_the_map(slider):
    import json
    import re

    classes = {"labels": ["< 1", "1–2"], "colors": ["rgba(1, 2, 3, 1)", "rgba(4, 5, 6, 1)"], "unburned": None}
    out = slider(map_html=_noted_map(classes), metric="years_since_fire")
    assert json.loads(re.search(r"const D = (\{.*?\});</script>", out).group(1))["classes"] == classes


def test_slider_needs_the_fire_layer_picture(slider):
    with pytest.raises(ValueError, match="fire layer"):
        slider(map_html=_MAP)
    assert "const D = " in slider(map_html=_MAP, metric="burned_by_month")  # one colour, read from its legend


def test_slider_script_is_packaged():
    from importlib.resources import files

    assert files("ecoscope.platform.tasks.analysis").joinpath("fire_time_slider.js").read_text().strip()


def test_data_carries_the_real_period_end(slider, monkeypatch):
    from datetime import datetime, timezone

    end = datetime(2016, 7, 15, tzinfo=timezone.utc)
    monkeypatch.setattr(slider.ba, "data_period", lambda image, tr: tr.model_copy(update={"until": min(tr.until, end)}))
    slider(time_range=_period((2000, 11, 1), (2026, 12, 31)))
    assert slider.seen[0]["time_range"].until == end


def test_each_area_gets_its_own_data(slider):
    import geopandas as gpd
    from shapely.geometry import box

    a = gpd.GeoDataFrame({"name": ["a"]}, geometry=[box(35, -2, 35.1, -1.9)], crs="EPSG:4326")
    b = gpd.GeoDataFrame({"name": ["b"]}, geometry=[box(36, -1, 36.1, -0.9)], crs="EPSG:4326")
    slider(aoi=a)
    slider(aoi=b, metric="years_since_fire")
    assert [s["aoi"].total_bounds.tolist() for s in slider.seen] == [a.total_bounds.tolist(), b.total_bounds.tolist()]
    assert [s["metric"] for s in slider.seen] == ["years_burned", "years_since_fire"]


@pytest.mark.io
@pytest.mark.parametrize(
    "metric, task, kwargs",
    [
        ("years_burned", "create_fire_frequency_layer", {}),
        ("years_since_fire", "create_time_since_fire_layer", {"unburned_color": "#D9D9D966"}),
    ],
)
def test_slider_data_matches_the_period(client, mara, metric, task, kwargs):
    import base64
    import json
    import re
    import struct

    import ee

    from ecoscope.platform.tasks.analysis import _burned_area as ba

    period = _period((2015, 1, 1), (2020, 12, 31, 23, 59, 59))
    layer = getattr(ba, task)(
        client=client, aoi=mara, image=_MODIS, time_range=period, palette=FirePalette(preset="YlOrRd"), **kwargs
    )
    png = base64.b64decode(layer.image.split(",", 1)[1])
    page = ba.add_fire_time_slider(
        client=client, map_html=_map(png), aoi=mara, image=_MODIS, time_range=period, metric=metric
    )
    d = json.loads(re.search(r"const D = (\{.*?\});</script>", page).group(1))
    assert d["classes"] == ba._fire_classes(png)
    assert {v.label for v in layer.legend.values} <= set(d["classes"]["labels"] + [d["unburned"]])
    assert (d["W"], d["H"]) == struct.unpack(">II", png[16:24])  # same picture grid as the map
    assert d["months"][0] == "2015-01" and d["months"][-1] == "2020-12" and len(d["months"]) == len(d["km2"]) == 72
    assert d["tz_ms"] == 0 and d["edges"] == (ba._BURNED_EDGES if metric == "years_burned" else ba._SINCE_EDGES)
    pictures = d["bands"] if metric == "years_burned" else d["days"]
    assert len(pictures) == (6 if metric == "years_burned" else 72)
    # the slider finds the fire legend by its title, from Python
    assert d["titles"][-1] == layer.legend.title and len(d["titles"]) == 72
    jul = {
        "years_burned": "Number of years with fire, Jan 2015 – Jul 2016",
        "years_since_fire": "Years since fire, to Jul 2016",
    }
    assert d["titles"][d["months"].index("2016-07")] == jul[metric]
    assert d["unburned"] == (layer.legend.values[-1].label if metric == "years_since_fire" else None)
    jul16 = ee.ImageCollection(_MODIS).filterDate("2016-07-01", "2016-08-01").first().select("BurnDate")
    total = (
        jul16.gt(0)
        .selfMask()
        .multiply(ee.Image.pixelArea())
        .reduceRegion(ee.Reducer.sum(), ba._ee_geometry(mara), crs=jul16.projection(), maxPixels=1e10)
        .get("BurnDate")
        .getInfo()
    )
    assert abs(d["km2"][d["months"].index("2016-07")] - total / 1e6) <= 0.1


@pytest.mark.parametrize("km2, label", [(2106.74, "2,106.7 km² burned"), (None, "0.0 km² burned")])
def test_month_legend_names_the_last_month_and_its_area(legend_of, monkeypatch, km2, label):
    from unittest.mock import MagicMock

    from ecoscope.platform.tasks.analysis import _burned_area as ba

    monkeypatch.setattr(ba, "_month_km2", lambda img, geom: MagicMock(getInfo=lambda: km2), raising=False)
    monkeypatch.setattr(ba, "_ee_geometry", lambda aoi: MagicMock())
    legend = legend_of("create_burned_area_by_month_layer", color="#F21E08")
    assert legend.title == "Burned area, Sep 2026"  # the clamped end
    assert [(v.label, v.color) for v in legend.values] == [(label, "rgba(242, 30, 8, 1)")]


def test_slider_offers_the_month_metric():
    import typing

    from ecoscope.platform.tasks.analysis import _burned_area as ba

    metric = typing.get_type_hints(ba.add_fire_time_slider, include_extras=True)["metric"]
    assert typing.get_args(typing.get_args(metric)[0]) == ("years_burned", "years_since_fire", "burned_by_month")


@pytest.mark.io
def test_month_layer_and_slider_agree(client, mara):
    import base64
    import json
    import re
    import struct

    from ecoscope.platform.tasks.analysis import _burned_area as ba

    period = _period((2015, 1, 1), (2020, 12, 31, 23, 59, 59))
    layer = ba.create_burned_area_by_month_layer(client=client, aoi=mara, image=_MODIS, time_range=period)
    page = ba.add_fire_time_slider(
        client=client, map_html=_MAP, aoi=mara, image=_MODIS, time_range=period, metric="burned_by_month"
    )
    d = json.loads(re.search(r"const D = (\{.*?\});</script>", page).group(1))
    png = base64.b64decode(layer.image.split(",", 1)[1])
    assert (d["W"], d["H"]) == struct.unpack(">II", png[16:24])  # same picture grid as the map
    assert layer.legend.title == "Burned area, Dec 2020" and len(d["days"]) == len(d["months"]) == 72
    assert [v.label for v in layer.legend.values] == [f"{d['km2'][-1]:,.1f} km² burned"] == d["labels"][-1:]
    assert d["titles"][-1] == layer.legend.title and len(d["labels"]) == 72


@pytest.mark.parametrize("failures, ok", [(3, True), (4, False)])
def test_download_retries_three_times(monkeypatch, failures, ok):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import requests
    from urllib3.util import Retry

    from ecoscope.platform.tasks.analysis import _burned_area as ba

    calls = []

    class Flaky(BaseHTTPRequestHandler):  # 503 for the first `failures` requests, then the picture
        def do_GET(self):
            calls.append(self.path)
            self.send_response(503 if len(calls) <= failures else 200)
            self.send_header("Content-Length", "3")
            self.end_headers()
            self.wfile.write(b"png")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Flaky)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(Retry, "sleep", lambda self, response=None: None)  # skip the back-off waits
    url = f"http://127.0.0.1:{server.server_address[1]}/picture.png"
    try:
        if ok:
            assert ba._download(url) == b"png"
        else:
            with pytest.raises(requests.RequestException):
                ba._download(url)
    finally:
        server.shutdown()
    assert len(calls) == 4


def test_a_period_with_no_images_is_an_error(monkeypatch):
    from unittest.mock import MagicMock

    import geopandas as gpd
    from shapely.geometry import box

    from ecoscope.platform.tasks.analysis import _burned_area as ba

    monkeypatch.setattr(ba, "_ee_geometry", lambda aoi: MagicMock())
    monkeypatch.setattr(ba, "_burn_dates", lambda image, time_range: MagicMock())
    monkeypatch.setattr("ee.FeatureCollection", lambda coll: MagicMock(getInfo=lambda: {"features": []}))
    aoi = gpd.GeoDataFrame({"name": ["a"]}, geometry=[box(35, -2, 35.1, -1.9)], crs="EPSG:4326")
    with pytest.raises(ValueError, match="no MODIS images"):
        ba._slider_data("X", _period((2000, 11, 1), (2000, 11, 30)), aoi, "years_since_fire")
