import io
import json
import re
from typing import Annotated, Any, Type

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema
from wt_registry import register

from ecoscope.platform.annotations import AdvancedField, AnyGeoDataFrame, CacheableModel
from ecoscope.platform.serde import _persist_bytes, _read_path_if_file_exists
from ecoscope.platform.tasks.io._persist import _hash_df

OpacityAnnotation = Annotated[
    float,
    AdvancedField(
        title="Layer Opacity",
        description="Set layer transparency from 1 (fully visible) to 0 (hidden).",
        default=1,
        ge=0,
        le=1,
    ),
]


@register()
def set_layer_opacity(
    opacity: OpacityAnnotation = 1,
) -> float:
    return opacity


DEFAULT_TILE_LAYER_PRESETS = {
    "OpenStreetMap": {
        "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "title": "Open Street Map",
    },
    "ROADMAP": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        "title": "Roadmap",
    },
    "SATELLITE": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "title": "Satellite",
    },
    "TERRAIN": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        "title": "Terrain",
    },
    "USGS HILLSHADE": {
        "url": "https://server.arcgisonline.com/arcgis/rest/services/Elevation/World_Hillshade/MapServer/tile/{z}/{y}/{x}",
        "title": "USGS Hillshade",
    },
}


class TileLayer(BaseModel, CacheableModel):
    """A tiled raster layer loaded on-demand from a URL template (e.g., base maps)."""

    layer_name: SkipJsonSchema[str] = ""
    url: Annotated[
        str,
        Field(
            default="https://example.tiles.com/{z}/{x}/{y}.png",
            title="Layer URL",
            pattern=re.compile(
                r"https?:\/\/(www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}([-a-zA-Z0-9()@:%_\+.~#?&//=\{\}]*)"
            ),
            description="The URL of a publicly accessible tiled raster service.",
        ),
    ] = "https://example.tiles.com/{z}/{x}/{y}.png"
    opacity: OpacityAnnotation = 1
    max_zoom: Annotated[
        int,
        Field(
            default=20,
            title="Layer Max Zoom",
            description="Set the maximum zoom level to fetch tiles for.",
        ),
    ] = 20
    min_zoom: Annotated[
        int,
        Field(
            default=0,
            title="Layer Min Zoom",
            description="Set the minimum zoom level to fetch tiles for.",
        ),
    ] = 0

    @field_validator("layer_name", mode="before")
    def _tile_layer_name_from_string(v: Any):
        if isinstance(v, str):
            # "" is this field's own default and the sentinel for a custom-URL
            # layer, which `set_url` below already leaves alone. Rejecting it
            # left a custom layer unable to validate its own `model_dump`.
            if v == "" or v in DEFAULT_TILE_LAYER_PRESETS:
                return v
            raise ValueError(
                f"String input must match one of: {[layer_name for layer_name in DEFAULT_TILE_LAYER_PRESETS.keys()]}"
            )
        return v

    @model_validator(mode="before")
    @classmethod
    def set_url(cls, values):
        if (
            isinstance(values, dict)
            and values.get("layer_name")
            and values.get("layer_name") != ""
            and values.get("layer_name") in DEFAULT_TILE_LAYER_PRESETS.keys()
        ):
            values["url"] = DEFAULT_TILE_LAYER_PRESETS.get(values.get("layer_name")).get("url")
        return values

    def _as_json_schema_default(self):
        return {
            "url": self.url,
            "opacity": self.opacity,
            "max_zoom": self.max_zoom,
            "min_zoom": self.min_zoom,
        }


def custom_tile_layer_json_schema(tile_layer: type[TileLayer]) -> dict:
    schema = tile_layer.model_json_schema()
    schema["properties"]["url"]["title"] = "Custom Layer URL"
    schema["properties"]["opacity"]["title"] = "Custom Layer Opacity"
    schema["properties"]["max_zoom"]["title"] = "Custom Layer Max Zoom"
    schema["properties"]["min_zoom"]["title"] = "Custom Layer Min Zoom"
    schema["title"] = "Custom Layer (Advanced)"
    return schema


def preset_tile_layer_json_schema(tile_layer: type[TileLayer], preset_name: str, presets: dict) -> dict:
    schema = tile_layer.model_json_schema()
    url = presets.get(preset_name, {}).get("url")
    title = presets.get(preset_name, {}).get("title")
    schema["properties"]["url"] |= {
        "const": url,
        "default": url,
        "enum": [url],
        "title": "Preset Layer URL",
    }
    schema["properties"]["url"].pop("description")
    schema["properties"]["url"].pop("pattern")
    schema["properties"].pop("max_zoom")
    schema["properties"].pop("min_zoom")
    schema["title"] = title
    return schema


def make_preset_or_custom_json_schema_extra(tile_layer: type[TileLayer], presets: dict):
    """Build a json_schema_extra callable that renders preset+custom variants for the given tile-layer model."""

    def _preset_or_custom_json_schema_extra(schema: dict) -> None:
        schema["items"]["title"] = "Base Layer"
        schema["items"]["anyOf"] = [
            preset_tile_layer_json_schema(tile_layer, preset, presets) for preset in presets.keys()
        ]
        schema["items"]["anyOf"].append(custom_tile_layer_json_schema(tile_layer))
        schema["default"] = [
            TileLayer(layer_name="TERRAIN")._as_json_schema_default(),
            TileLayer(layer_name="SATELLITE", opacity=0.5)._as_json_schema_default(),
        ]
        schema["ecoscope:advanced"] = True
        # Runs twice on pydantic>=2.9: pydantic applies it, then wt-registry re-applies it
        # (its pydantic#9404 workaround), by which point `$ref` is already gone.
        schema["items"].pop("$ref", None)

    return _preset_or_custom_json_schema_extra


_preset_or_custom_json_schema_extra = make_preset_or_custom_json_schema_extra(TileLayer, DEFAULT_TILE_LAYER_PRESETS)


@register()
def set_base_maps(
    base_maps: Annotated[
        list[TileLayer] | SkipJsonSchema[None],
        Field(
            json_schema_extra=_preset_or_custom_json_schema_extra,
            title=" ",
            description=(
                "Select tile layers to use as base layers in map outputs."
                " The first layer in the list will be the bottommost layer displayed."
            ),
        ),
    ] = None,
) -> Annotated[list[TileLayer], Field()]:
    if base_maps is None:
        base_maps = [
            TileLayer(layer_name="TERRAIN"),
            TileLayer(layer_name="SATELLITE", opacity=0.5),
        ]
    return base_maps


def _iso_format_timestamp_columns(df):
    """Convert pandas datetime64[*] columns (tz-naive and tz-aware) to ISO-8601 string columns."""

    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col].dtype):
            df[col] = df[col].dt.strftime("%Y-%m-%dT%H:%M:%S%z")


def _downcast_float_columns(df):
    """Re-encode float64 columns as float32."""

    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col].dtype) and df[col].dtype == "float64":
            df[col] = df[col].astype("float32")


def _pack_color_columns(df):
    """Re-encode object-dtype columns of length-3 or length-4 int tuples in
    the 0-255 range as pyarrow FixedSizeList<Uint8>[3|4] for use as a color accessor.
    """

    for col in df.columns:
        if df[col].dtype != "object":
            continue
        non_null = df[col].dropna()
        if non_null.empty or not isinstance(non_null.iloc[0], (tuple, list)):
            continue
        try:
            sample = np.asarray(non_null.tolist())
        except ValueError:
            continue  # ragged / mixed lengths
        if (
            sample.ndim != 2
            or sample.dtype.kind not in "iu"
            or sample.shape[1] not in (3, 4)
            or sample.min() < 0
            or sample.max() > 255
        ):
            continue
        if len(non_null) != len(df):
            raise ValueError(
                f"Color column {col!r} contains null values, which parquet's "
                f"FixedSizeList encoding can't represent. Fill null rows with "
                f"a sentinel color (e.g. (0, 0, 0, 0) for transparent) before "
                f"persisting."
            )
        fsl = pa.array(df[col].tolist(), type=pa.list_(pa.uint8(), sample.shape[1]))
        df[col] = pd.arrays.ArrowExtensionArray(fsl)


def _needs_stringify(series: pd.Series) -> bool:
    """True if pyarrow can't faithfully represent this column for parquet —
    either because type inference fails outright (e.g. int/str mixing under a
    shared key) or because the inferred type contains a struct<> with no fields.
    """

    def _type_has_empty_struct(t: pa.DataType) -> bool:
        if pa.types.is_struct(t):
            if t.num_fields == 0:
                return True
            return any(_type_has_empty_struct(t.field(i).type) for i in range(t.num_fields))
        if pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
            return _type_has_empty_struct(t.value_type)
        if pa.types.is_map(t):
            return _type_has_empty_struct(t.item_type)
        return False

    try:
        arr = pa.array(series)
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
        return True
    return _type_has_empty_struct(arr.type)


def _stringify_mixed_json(df):
    """Object columns pyarrow can't represent for parquet are
    re-encoded as JSON strings.
    """

    for col in df.columns:
        if df[col].dtype != "object":
            continue
        if _needs_stringify(df[col]):
            df[col] = df[col].map(lambda v: None if v is None else json.dumps(v, default=str))


# Prefixed onto generated (content-addressed) geoarrow filenames.
#
# `_hash_df` is shared with `tasks.io.persist_df`, whose `geoparquet` branch
# writes the *same* gdf to `<hash>.parquet` as WKB, and it's possible for a spec
# to use both. The prefix explicitly flags a geoarrow-encoded file whose content
# hash may be the same as that of a WKB-encoded file from the same workflow.
GEOARROW_FILENAME_PREFIX = "geoarrow_"


@register(tags=["no-cache"])
def persist_geoarrow_for_pydeck(
    gdf: Annotated[AnyGeoDataFrame, Field(description="GeoDataframe to persist as GeoArrow-encoded parquet")],
    root_path: Annotated[str, Field(description="Root path to persist parquet to")],
    filename: Annotated[
        str | None,
        Field(
            description=(
                "Optional filename within `root_path`. Auto-generated from a "
                "df content hash if absent. The `.parquet` extension is "
                "appended automatically."
            ),
            exclude=True,
        ),
    ] = None,
) -> Annotated[str, Field(description="Path to persisted parquet")]:
    """Persist a gdf as GeoArrow-encoded parquet, ready for
    use in geoarrow layers.

    Intended for use with the maps created by this module, use
    `tasks.io.persist_df(filetype='geoparquet')` instead when writing for
    standard WKB-expecting consumers (e.g. QGIS, PostGIS)

    When the filename is generated from the gdf content hash, a target that
    already exists is returned as-is rather than re-encoded and rewritten.
    Generated names carry a `geoarrow_` prefix, because the content hash alone
    is not enough to tell the two encodings of a gdf apart — see
    `GEOARROW_FILENAME_PREFIX`.
    """

    content_addressed = not filename
    if content_addressed:
        filename = f"{GEOARROW_FILENAME_PREFIX}{_hash_df(gdf)}"  # type: ignore[arg-type] # mypy doesn't see that `AnyGeoDataFrame` is a subset of `AnyDataFrame`
    target = f"{filename}.parquet"

    if content_addressed and (existing := _read_path_if_file_exists(root_path, target)) is not None:
        return existing

    gdf = gpd.GeoDataFrame(gdf).copy()
    _iso_format_timestamp_columns(gdf)
    _downcast_float_columns(gdf)
    _pack_color_columns(gdf)
    _stringify_mixed_json(gdf)
    buffer = io.BytesIO()
    gdf.to_parquet(buffer, index=False, geometry_encoding="geoarrow")
    return _persist_bytes(buffer.getvalue(), root_path, target)


def sort_legend_rows(lookup, label_column: str, ascending: bool):
    """Sort one row per legend entry by its label.

    Class labels (numbers, or ranges such as "1.5 - 3.0" from `apply_classification`) sort by
    their numbers, so "10.0 - 20.0" comes after "2.0 - 10.0"; other labels in the same legend
    (e.g. a no-data class) go last. Legends without class labels sort as before: numeric
    strings by number, the rest alphabetically.
    """
    import pandas as pd  # type: ignore[import-untyped]

    from ecoscope.base.utils import class_label_bounds, order_class_positions

    labels = lookup[label_column].tolist()
    if any(class_label_bounds(label) is not None for label in labels):
        order = order_class_positions(labels)
        if not ascending:
            ranked = [i for i in order if class_label_bounds(labels[i]) is not None]
            order = ranked[::-1] + order[len(ranked) :]
        return lookup.iloc[order]

    def as_numbers(col):
        numbers = pd.to_numeric(col, errors="coerce")
        return numbers if numbers.notna().all() else col

    return lookup.sort_values(label_column, ascending=ascending, key=as_numbers)
