"""Fire frequency, time since fire and burned area by month from a monthly burned area collection (MODIS MCD64A1).

Both maps use fixed class breaks so they stay comparable between areas and runs.
"""

import logging
from datetime import datetime
from functools import reduce
from typing import Annotated, Any, Literal, Sequence

from pydantic import BaseModel, Field, model_validator
from wt_registry import register

from ecoscope.platform.annotations import AdvancedField, AnyGeoDataFrame
from ecoscope.platform.connections import EarthEngineClient
from ecoscope.platform.tasks.filter._filter import TimeRange
from ecoscope.platform.tasks.results._pydeck import BitmapLayerDefinition, LegendSegment, LegendValue
from ecoscope.platform.tasks.transformation._crs import ensure_wgs84

logger = logging.getLogger(__name__)

_DAY_MS = 86_400_000
_HEX = r"^#[0-9a-fA-F]{6}$"


def _labels(edges: Sequence[int], step: int) -> list[str]:
    """Legend labels for lower class edges. step=1 for whole-year counts (a class ends one below the next edge),
    step=0 for continuous years (it ends at the next edge)."""
    labels = []
    for lo, nxt in zip(edges, edges[1:]):
        hi = nxt - step
        labels.append(str(lo) if lo == hi else f"< {nxt}" if lo == 0 else f"{lo}–{hi}")
    return labels + [f"{edges[-1]}+"]


# Fixed lower class edges (the first is the minimum shown), so a colour means the same on every map, and their labels.
_BURNED_EDGES, _SINCE_EDGES = [1, 2, 4, 7, 11, 16, 21], [0, 1, 2, 5, 10, 15, 20]
YEARS_BURNED_CLASSES = (_BURNED_EDGES, _labels(_BURNED_EDGES, step=1))
YEARS_SINCE_CLASSES = (_SINCE_EDGES, _labels(_SINCE_EDGES, step=0))

# matplotlib colormap name -> the slice of it to use; "_r" walks the slice backwards.
_PRESETS: dict[str, tuple[float, float]] = {
    "YlOrRd": (0.08, 0.95),
    "OrRd": (0.15, 1.0),
    "Reds": (0.15, 1.0),
    "inferno": (0.3, 1.0),
    "inferno_r": (0.3, 1.0),
    "Spectral": (0.05, 0.95),
    "RdYlBu": (0.05, 0.95),
    "YlOrBr_r": (0.15, 1.0),
}


class FirePalette(BaseModel):
    """A preset palette name, or "custom" with 2 to 7 colours that are blended to fill the classes.

    Tasks take it without a default: in rjsf an object-level default stops the custom colour list
    from filling in, so workflows set the preset default on `preset` instead.
    """

    # No extra="forbid": it makes the form schema say additionalProperties: false, and then rjsf
    # rejects or strips the custom colours, which only appear in the form when Custom is picked.

    preset: Annotated[str, Field(title="Palette")]
    colors: Annotated[
        list[Annotated[str, Field(pattern=_HEX)]] | None, Field(title="Colours", min_length=2, max_length=7)
    ] = None

    @model_validator(mode="after")
    def _check(self) -> "FirePalette":
        if self.preset == "custom":
            if not self.colors:
                raise ValueError("A custom palette needs 2 to 7 colours.")
        elif self.preset not in _PRESETS:
            raise ValueError(f"Unknown palette {self.preset!r}; use one of {[*_PRESETS, 'custom']}.")
        return self


def palette_colors(palette: FirePalette, n: int) -> list[str]:
    """`n` hex colours, first class to last."""
    import matplotlib as mpl
    import numpy as np

    if palette.preset == "custom":
        cmap: mpl.colors.Colormap = mpl.colors.LinearSegmentedColormap.from_list("custom", palette.colors or [])
        xs = np.linspace(0.0, 1.0, n)
    else:
        name = palette.preset
        cmap = mpl.colormaps[name.removesuffix("_r")]
        xs = np.linspace(*_PRESETS[name], n)
        xs = xs[::-1] if name.endswith("_r") else xs
    return [mpl.colors.to_hex(c) for c in cmap(xs)]


def _alpha(hex_color: str) -> float:
    """Opacity from an optional 8-digit hex (#RRGGBBAA); 1 for #RRGGBB."""
    return int(hex_color[7:9], 16) / 255 if len(hex_color) == 9 else 1.0


def _rgba(hex_color: str) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r}, {g}, {b}, {_alpha(hex_color):.2g})"


_TITLES = {
    "years_burned": "Number of years with fire, {since:%b %Y} – {until:%b %Y}",
    "years_since_fire": "Years since fire, to {until:%b %Y}",
    "burned_by_month": "Burned area, {until:%b %Y}",
}


def _title(metric: str, since: datetime, until: datetime) -> str:
    return _TITLES[metric].format(since=since, until=until)


def _unburned_label(since: datetime) -> str:
    return f"No fire since {since:%b %Y}"


def _burned_label(km2: float) -> str:
    return f"{km2:,.1f} km² burned"


def _ms(t: datetime) -> int:
    return int(t.timestamp() * 1000)


def data_period(image: str, time_range: TimeRange) -> TimeRange:
    """`time_range` narrowed to the months the collection covers. MODIS lags real time by one to two
    months, so an end date past the newest image would make every "years since fire" too old."""
    from datetime import timedelta, timezone

    import ee

    images = ee.ImageCollection(image).filterDate(_ms(time_range.since), _ms(time_range.until))
    first, newest = ee.List(  # type: ignore[misc]
        [images.aggregate_min("system:time_start"), images.aggregate_max("system:time_start")]
    ).getInfo()
    if first is None or newest is None:
        return time_range
    tz = time_range.since.tzinfo

    def to_dt(ms: int) -> datetime:
        d = datetime.fromtimestamp(ms / 1000, timezone.utc)
        return d.astimezone(tz) if tz else d.replace(tzinfo=None)

    # images are monthly: the data reaches the last instant of the newest image's month
    # (MCD64A1's system:time_end is that month's last day at 00:00, a day short). Months are UTC months,
    # so the end is that month's last instant on the user's clock, and the legend names the right month.
    start = datetime.fromtimestamp(newest / 1000, timezone.utc)
    next_month = (start.replace(day=28) + timedelta(days=4)).replace(day=1, tzinfo=tz)
    month_end = next_month - timedelta(milliseconds=1)
    return time_range.model_copy(
        update={"since": max(time_range.since, to_dt(first)), "until": min(time_range.until, month_end)}
    )


def _burn_dates(image: str, time_range: TimeRange):
    import ee

    return ee.ImageCollection(image).filterDate(_ms(time_range.since), _ms(time_range.until)).select("BurnDate")


def years_burned_image(image: str, time_range: TimeRange):
    """Number of calendar years each pixel burned in (any month counts); never burned = 0."""
    import ee

    def burn_year(img):
        year = ee.Date(img.get("system:time_start")).get("year")
        return ee.Image.constant(year).toInt16().updateMask(img.gt(0))  # BurnDate: 0 unburned, <0 unmapped

    return _burn_dates(image, time_range).map(burn_year).reduce(ee.Reducer.countDistinctNonNull()).unmask(0)


def years_since_fire_image(image: str, time_range: TimeRange):
    """Years from the last burn to the end of `time_range`; masked where it never burned."""
    import ee

    def burn_ms(img):
        jan1 = ee.Date.fromYMD(ee.Date(img.get("system:time_start")).get("year"), 1, 1).millis()
        return ee.Image.constant(jan1).add(img.subtract(1).multiply(_DAY_MS)).toDouble().updateMask(img.gt(0))

    last_burn = _burn_dates(image, time_range).map(burn_ms).max()
    return ee.Image.constant(_ms(time_range.until)).subtract(last_burn).divide(365.25 * _DAY_MS)


_CLASSES_KEY = b"ecoscope:fire-classes"  # PNG text note: every class's label and colour, for the time slider


def _with_fire_classes(png: bytes, classes: dict) -> bytes:
    """The picture with a text note holding every class (the legend lists only those drawn; the slider
    needs them all, as earlier months can show classes the last one doesn't). Pixels are untouched."""
    import json
    import struct
    import zlib

    data = _CLASSES_KEY + b"\0" + json.dumps(classes).encode()
    note = struct.pack(">I", len(data)) + b"tEXt" + data + struct.pack(">I", zlib.crc32(b"tEXt" + data))
    at = 8  # after the signature; walk the chunks to the first picture data, where readers look for notes
    while png[at + 4 : at + 8] != b"IDAT":
        at += 12 + struct.unpack(">I", png[at : at + 4])[0]
    return png[:at] + note + png[at:]


def _fire_classes(png: bytes) -> dict | None:
    """The note `_with_fire_classes` wrote, or None."""
    import io
    import json

    from PIL import Image

    note = Image.open(io.BytesIO(png)).info.get(_CLASSES_KEY.decode())  # PNG text notes land in .info
    return json.loads(note) if note else None


def _drawn(png: bytes, values: list[LegendValue]) -> list[LegendValue]:
    """The legend entries whose colour the picture uses: the legend lists only what is on the map."""
    import io
    import re

    import numpy as np
    from PIL import Image

    px = np.array(Image.open(io.BytesIO(png)).convert("RGBA"))
    used = {tuple(c) for c in np.unique(px[px[..., 3] > 0][:, :3], axis=0).tolist()}
    return [v for v in values if tuple(int(float(n)) for n in re.findall(r"[\d.]+", v.color)[:3]) in used]


def _class_index(img, edges: Sequence[float]):
    """0 for the first class, 1 for the next, ...; the first edge is only the minimum shown."""
    import ee

    return reduce(lambda acc, e: acc.add(img.gte(e)), edges[1:], ee.Image(0))


def _month_km2(img, geom):
    """Area that burned in one monthly image inside `geom`, in km², counted on MODIS's own grid."""
    import ee

    area = img.gt(0).selfMask().multiply(ee.Image.pixelArea())
    total = area.reduceRegion(ee.Reducer.sum(), geom, crs=img.projection(), maxPixels=1e10).get("BurnDate")
    return ee.Number(total).divide(1e6)


def _ee_geometry(aoi: AnyGeoDataFrame):
    """The AOI's shapes merged into one Earth Engine geometry."""
    import ee

    return ee.Geometry(aoi.union_all().__geo_interface__)  # type: ignore[operator]  # typed as a DataFrame


def _thumbnail_layer(
    vis, aoi: AnyGeoDataFrame, opacity: float, legend: LegendSegment, classes: dict | None = None
) -> BitmapLayerDefinition:
    """The picture as a map layer. With `classes`, the legend keeps only the entries drawn and the picture
    carries every class for the slider."""
    import base64

    import ee
    import requests

    geom = _ee_geometry(aoi)
    # EPSG:3857 so the image lines up with deck.gl's web-mercator BitmapLayer
    url = vis.clip(geom).getThumbURL({"region": geom, "dimensions": 1024, "format": "png", "crs": "EPSG:3857"})
    response = requests.get(url, timeout=300)
    response.raise_for_status()
    png = response.content
    if classes is not None:
        legend = LegendSegment(title=legend.title, values=_drawn(png, legend.values))
        png = _with_fire_classes(png, classes)
    return BitmapLayerDefinition(
        image="data:image/png;base64," + base64.b64encode(png).decode(),
        bounds=list(aoi.total_bounds),
        opacity=opacity,
        legend=legend,
    )


@register(tags=["io"])
def create_fire_frequency_layer(
    client: EarthEngineClient,
    aoi: Annotated[AnyGeoDataFrame, Field(description="Area of interest")],
    image: Annotated[str, Field(description="Earth Engine image collection with a monthly BurnDate band")],
    time_range: Annotated[TimeRange, Field(description="Analysis period")],
    palette: Annotated[
        FirePalette,
        Field(description="Colours from areas that burned in 1 year (first) to the most years (last)."),
    ],
    opacity: Annotated[float, AdvancedField(0.9, title="Fire Layer Opacity", ge=0.0, le=1.0)] = 0.9,
) -> BitmapLayerDefinition:
    """Map of how many years each pixel burned in `time_range`, in fixed classes. Never burned is transparent."""
    aoi = ensure_wgs84(aoi)
    time_range = data_period(image, time_range)
    edges, labels = YEARS_BURNED_CLASSES
    colors = palette_colors(palette, len(labels))
    years = years_burned_image(image, time_range)
    vis = (
        _class_index(years, edges).updateMask(years.gte(edges[0])).visualize(min=0, max=len(labels) - 1, palette=colors)
    )
    values = [LegendValue(label=lb, color=_rgba(c)) for lb, c in zip(labels, colors)]
    legend = LegendSegment(title=_title("years_burned", time_range.since, time_range.until), values=values)
    classes = {"labels": labels, "colors": [v.color for v in values], "unburned": None}
    return _thumbnail_layer(vis, aoi, opacity, legend, classes)


@register(tags=["io"])
def create_time_since_fire_layer(
    client: EarthEngineClient,
    aoi: Annotated[AnyGeoDataFrame, Field(description="Area of interest")],
    image: Annotated[str, Field(description="Earth Engine image collection with a monthly BurnDate band")],
    time_range: Annotated[TimeRange, Field(description="Analysis period; years are counted back from its end")],
    palette: Annotated[
        FirePalette,
        Field(description="Colours from the most recent fires (first) to the oldest (last)."),
    ],
    unburned_color: Annotated[
        str,
        Field(
            title="Not Burned Colour",
            description=(
                "Hex colour for areas with no fire in the analysis period, or 'none' for transparent. "
                "An 8-digit hex (#RRGGBBAA) sets its opacity, so the basemap shows through."
            ),
            pattern=r"^(#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?|none)$",
        ),
    ] = "none",
    opacity: Annotated[float, AdvancedField(0.9, title="Fire Layer Opacity", ge=0.0, le=1.0)] = 0.9,
) -> BitmapLayerDefinition:
    """Map of years since the last fire, counted back from the end of `time_range` (or of the newest
    image, if the data stops earlier; the legend names the date used), in fixed classes.
    Areas with no fire in the record get their own class."""
    import ee

    aoi = ensure_wgs84(aoi)
    time_range = data_period(image, time_range)
    edges, labels = YEARS_SINCE_CLASSES
    colors = palette_colors(palette, len(labels))
    years = years_since_fire_image(image, time_range)
    idx = _class_index(years, edges)
    values = [LegendValue(label=lb, color=_rgba(c)) for lb, c in zip(labels, colors)]
    classes: dict = {"labels": labels, "colors": [v.color for v in values], "unburned": None}
    vis = idx.visualize(min=0, max=len(labels) - 1, palette=colors)
    if unburned_color != "none":
        # never burned in the record: its own layer under the fire classes, with its own opacity
        never = idx.unmask(-1).eq(-1).selfMask()
        under = never.visualize(palette=[unburned_color[:7]], opacity=_alpha(unburned_color))
        vis = ee.ImageCollection([under, vis]).mosaic()
        grey = LegendValue(label=_unburned_label(time_range.since), color=_rgba(unburned_color))
        values.append(grey)
        classes["unburned"] = {"label": grey.label, "color": grey.color}
    legend = LegendSegment(title=_title("years_since_fire", time_range.since, time_range.until), values=values)
    return _thumbnail_layer(vis, aoi, opacity, legend, classes)


@register(tags=["io"])
def create_burned_area_by_month_layer(
    client: EarthEngineClient,
    aoi: Annotated[AnyGeoDataFrame, Field(description="Area of interest")],
    image: Annotated[str, Field(description="Earth Engine image collection with a monthly BurnDate band")],
    time_range: Annotated[TimeRange, Field(description="Analysis period; the map shows its last month")],
    color: Annotated[str, Field(title="Burned Colour", description="Hex colour for burned areas.", pattern=_HEX)] = (
        "#F21E08"
    ),
    opacity: Annotated[float, AdvancedField(0.9, title="Fire Layer Opacity", ge=0.0, le=1.0)] = 0.9,
) -> BitmapLayerDefinition:
    """Map of the area that burned in the last month of `time_range` (or of the newest image, if the data
    stops earlier), in one colour; the legend gives that month's burned km²."""
    aoi = ensure_wgs84(aoi)
    time_range = data_period(image, time_range)
    last = _burn_dates(image, time_range).sort("system:time_start", False).first()
    km2 = round(_month_km2(last, _ee_geometry(aoi)).getInfo() or 0, 1)  # rounded like the slider's km²
    legend = LegendSegment(
        title=_title("burned_by_month", time_range.since, time_range.until),
        values=[LegendValue(label=_burned_label(km2), color=_rgba(color))],
    )
    return _thumbnail_layer(last.gt(0).selfMask().visualize(palette=[color]), aoi, opacity, legend)


_BAND_DESCRIPTIONS = {
    "years_burned": "Years burned (0 = never burned; NaN = outside the area)",
    "years_since_fire": "Years since fire (-1 = no fire on record, exclude before averaging; NaN = outside the area)",
}


@register(tags=["io", "no-cache"])
def export_fire_geotiff(
    client: EarthEngineClient,
    aoi: Annotated[AnyGeoDataFrame, Field(description="Area of interest")],
    image: Annotated[str, Field(description="Earth Engine image collection with a monthly BurnDate band")],
    time_range: Annotated[TimeRange, Field(description="Analysis period")],
    metric: Annotated[Literal["years_burned", "years_since_fire"], Field(description="What each pixel holds")],
    root_path: Annotated[str, Field(description="Root path to write the GeoTIFF to")],
    scale: Annotated[int, AdvancedField(500, title="GeoTIFF Pixel Size", description="Metres (MODIS is 500 m)")] = 500,
) -> Annotated[str, Field(description="Path to the GeoTIFF")]:
    """Write the metric over `aoi` as a float32 GeoTIFF (EPSG:4326). Outside the AOI is no data (NaN).
    years_burned: never burned = 0. years_since_fire: never burned = -1."""
    import os
    import re
    import tempfile

    import ee
    import numpy as np
    import rasterio  # type: ignore[import-untyped]
    import requests

    from ecoscope.platform.serde import _persist_bytes

    aoi = ensure_wgs84(aoi)
    time_range = data_period(image, time_range)
    geom = _ee_geometry(aoi)
    img = (
        years_burned_image(image, time_range)
        if metric == "years_burned"
        else years_since_fire_image(image, time_range).unmask(-1)
    )
    url = (
        img.clip(geom)
        .unmask(-9999)
        .toFloat()
        .getDownloadURL({"region": geom.bounds(), "scale": scale, "crs": "EPSG:4326", "format": "GEO_TIFF"})
    )
    response = requests.get(url, timeout=600)
    response.raise_for_status()

    fd, tmp = tempfile.mkstemp(suffix=".tif")
    os.close(fd)
    try:
        with open(tmp, "wb") as f:
            f.write(response.content)
        with rasterio.open(tmp, "r+") as ds:
            data = ds.read(1)
            data[(data == -9999) | ~np.isfinite(data)] = np.nan  # EE writes the clipped-away area as -inf
            ds.write(data, 1)
            ds.nodata = np.nan
            ds.set_band_description(1, _BAND_DESCRIPTIONS[metric])  # shows in QGIS/ArcGIS layer properties
        with open(tmp, "rb") as f:
            content = f.read()
    finally:
        os.remove(tmp)

    name = str(aoi["name"].iloc[0]) if "name" in aoi.columns else "aoi"
    filename = f"{metric}_{re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')}.tif"
    return _persist_bytes(content, root_path, filename)


# --- Time slider: the data the map's slider redraws each month from, and the script, added to the map page ---

_SLIDER_DAY_OFFSET = 64  # time since fire: burn day as days from the 1st of its month + 64 (fits a byte; 0 = no burn)


def _gray_png(band) -> str:
    """One uint8 band as a lossless 8-bit grayscale PNG data URL (the slider unpacks these itself)."""
    import base64
    import struct
    import zlib

    h, w = band.shape

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\x00" + band[y].tobytes() for y in range(h))  # filter 0 on every row
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _download(url: str) -> bytes:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util import Retry

    # Earth Engine sometimes drops a picture download: up to 3 more tries, waiting longer each time
    retry = HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]))
    with requests.Session() as session:
        session.mount("https://", retry)
        session.mount("http://", retry)
        response = session.get(url, timeout=300)
        response.raise_for_status()
        return response.content


def _picture_bands(images: list, geom) -> tuple[list, Any]:
    """Up to 3 uint8 images as one picture's R, G, B, asked for exactly like the map's own picture
    (`_thumbnail_layer`), so the pixels line up. Returns the bands and the alpha (share inside the outline)."""
    import ee
    from rasterio.io import MemoryFile  # type: ignore[import-untyped]

    padded = images + [ee.Image(0).toUint8()] * (3 - len(images))
    vis = (
        ee.Image(padded).rename(["r", "g", "b"]).visualize(bands=["r", "g", "b"], min=0, max=255)
    )  # values pass through
    url = vis.clip(geom).getThumbURL({"region": geom, "dimensions": 1024, "format": "png", "crs": "EPSG:3857"})
    with MemoryFile(_download(url)) as mem, mem.open() as src:
        rgba = src.read()
    alpha = rgba[3].copy()
    rgb = rgba[:3]
    rgb[:, alpha == 0] = 0  # outside the area: no burn
    return [rgb[k].copy() for k in range(len(images))], alpha


def _slider_data(image: str, time_range: TimeRange, aoi: AnyGeoDataFrame, metric: str) -> dict:
    """Everything the slider needs for one area, from the same collection, period and picture grid as the map."""
    import warnings
    from concurrent.futures import ThreadPoolExecutor
    from datetime import timezone

    import ee
    from rasterio.errors import NotGeoreferencedWarning  # type: ignore[import-untyped]

    geom = _ee_geometry(aoi)
    coll = _burn_dates(image, time_range).sort("system:time_start")  # pictures in the same order as `months`

    def km2(img):
        return ee.Feature(None, {"km2": _month_km2(img, geom), "start": img.get("system:time_start")})

    feats = sorted(ee.FeatureCollection(coll.map(km2)).getInfo()["features"], key=lambda f: f["properties"]["start"])
    starts = [datetime.fromtimestamp(f["properties"]["start"] / 1000, timezone.utc) for f in feats]
    months = [f"{d:%Y-%m}" for d in starts]
    km2s = [round(f["properties"]["km2"] or 0, 1) for f in feats]
    data: dict = {
        "metric": metric,
        "months": months,
        "km2": km2s,
        # the slider finds the fire legend by its last title
        "titles": [_title(metric, time_range.since, d) for d in starts[:-1]]
        + [_title(metric, time_range.since, time_range.until)],
        "unburned": _unburned_label(time_range.since) if metric == "years_since_fire" else None,
        "labels": [_burned_label(k) for k in km2s] if metric == "burned_by_month" else None,
        "until_ms": _ms(time_range.until),
        # shortcut: one offset for every month, so a daylight-saving zone can be an hour off in half the months
        "tz_ms": int(offset.total_seconds() * 1000) if (offset := time_range.until.utcoffset()) else 0,
    }

    if metric == "years_burned":
        years = sorted({d.year for d in starts})

        def first_month(y):  # month of the year's first burn, 0 if it didn't burn
            def month(img):
                m = ee.Date(img.get("system:time_start")).get("month")
                return ee.Image.constant(m).toUint8().updateMask(img.gt(0))

            return coll.filter(ee.Filter.calendarRange(y, y, "year")).map(month).min().unmask(0).toUint8()

        images, data["edges"], data["years"] = ([first_month(y) for y in years], _BURNED_EDGES, years)
    else:
        imgs = coll.toList(len(months))

        def day_code(i):  # BurnDate (day of year) as days from the 1st of its month + offset; 0 where it didn't burn
            img = ee.Image(imgs.get(i))
            first = ee.Date(img.get("system:time_start")).getRelative("day", "year").add(1)
            return img.subtract(first).add(_SLIDER_DAY_OFFSET).updateMask(img.gt(0)).unmask(0).toUint8()

        images, data["edges"], data["off"] = (
            [day_code(i) for i in range(len(months))],
            _SINCE_EDGES,
            _SLIDER_DAY_OFFSET,
        )

    # the PNGs carry no position; filtered around the pool because catch_warnings is not thread-safe
    with warnings.catch_warnings(), ThreadPoolExecutor(4) as pool:
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        parts = list(pool.map(lambda k: _picture_bands(images[k : k + 3], geom), range(0, len(images), 3)))
    if not parts:
        raise ValueError("no MODIS images in the period")
    bands, alpha = [b for part, _ in parts for b in part], parts[0][1]
    assert all((a == alpha).all() for _, a in parts), "every picture should have the same area outline"
    data["H"], data["W"] = alpha.shape
    data["aoi"] = _gray_png(alpha)
    data["bands" if metric == "years_burned" else "days"] = [_gray_png(b) for b in bands]
    return data


def _embed_slider(map_html: str, data: dict) -> str:
    import json
    from importlib.resources import files

    script = files(__package__).joinpath("fire_time_slider.js").read_text()
    end = map_html.rindex("</body>")
    return map_html[:end] + f"<script>const D = {json.dumps(data)};</script><script>{script}</script>" + map_html[end:]


@register(tags=["io"])
def add_fire_time_slider(
    client: EarthEngineClient,
    map_html: Annotated[str, Field(description="The map page from fit_map_to_data", exclude=True)],
    aoi: Annotated[AnyGeoDataFrame, Field(description="Area of interest", exclude=True)],
    image: Annotated[str, Field(description="Earth Engine image collection with a monthly BurnDate band")],
    time_range: Annotated[TimeRange, Field(description="Analysis period")],
    metric: Annotated[
        Literal["years_burned", "years_since_fire", "burned_by_month"], Field(description="Which fire map this is")
    ],
) -> Annotated[str, Field()]:
    """Add a time slider to a fire map: move the end of the period month by month and the map, its legend
    and the area burned that month follow, exactly as the workflow would draw them for that period."""
    import base64
    import re

    classes = None
    if metric != "burned_by_month":  # its one colour is read from its legend
        found = re.search(r'"@@type":\s*"BitmapLayer"[\s\S]*?"image":\s*"data:image/png;base64,([^"]+)"', map_html)
        classes = _fire_classes(base64.b64decode(found.group(1))) if found else None
        if classes is None:
            raise ValueError(
                "the map has no fire layer from create_fire_frequency_layer / create_time_since_fire_layer"
            )
    aoi = ensure_wgs84(aoi)
    data = _slider_data(image, data_period(image, time_range), aoi, metric)
    return _embed_slider(map_html, {**data, "classes": classes})
