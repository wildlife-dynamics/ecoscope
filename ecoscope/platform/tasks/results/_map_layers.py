from typing import Annotated, Literal, cast

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema
from wt_registry import register

from ecoscope.platform.annotations import CacheableModel
from ecoscope.platform.data_sets import DataSetSchemaError
from ecoscope.platform.tasks.data_sets._read import DataSetRoots, _resolve_table
from ecoscope.platform.tasks.data_sets._sources import MapLayerTable
from ecoscope.platform.tasks.results._map_utils import persist_geoarrow_for_pydeck
from ecoscope.platform.tasks.results._pydeck import (
    LayerStyle,
    LegendSegment,
    LegendValue,
    PathLayerStyle,
    PolygonLayerStyle,
    PydeckLayerDefinition,
    ScatterplotLayerStyle,
)

# Given out in turn: to the layers that choose no colour, and to the values of a "colour by" column.
LAYER_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]
# The keyword of a layer's `color` form schema that holds `LAYER_PALETTE`, in order, so an editor can show
# the colour an empty one is drawn with: the layer at position i of `layers`, counting from 0, takes colour
# i modulo the palette's length. Every layer counts, also one that sets a colour, is coloured by a column
# or is not drawn, so a layer's colour depends on its place alone, not on the layers around it.
DEFAULT_COLORS_KEYWORD = "ecoscope:default_colors"
NO_VALUE_LABEL = "No value"
NO_VALUE_COLOR = "#9e9e9e"
# The columns a layer's colours are written to; kept out of its tooltips.
COLOR_COLUMN = "layer_color"
FILL_COLOR_COLUMN = "layer_fill_color"
POLYGON_FILL_ALPHA = 0.4
LAYERS_LEGEND_TITLE = "Layers"

# What a layer is drawn as, by the shapely type of its table's geometries.
GeometryType = Literal["point", "line", "polygon"]

_GEOMETRY_TYPES: dict[str, GeometryType] = {
    "Point": "point",
    "MultiPoint": "point",
    "LineString": "line",
    "MultiLineString": "line",
    "Polygon": "polygon",
    "MultiPolygon": "polygon",
}
_LAYER_TYPES: dict[GeometryType, str] = {
    "point": "GeoArrowScatterplotLayer",
    "line": "GeoArrowPathLayer",
    "polygon": "GeoArrowPolygonLayer",
}
_DEFAULT_SIZES: dict[GeometryType, float] = {"point": 5, "line": 3, "polygon": 1}
# A layer of several geometry types is drawn in this order, so points stay on top.
_DRAW_ORDER: tuple[GeometryType, ...] = ("polygon", "line", "point")


class MapLayer(BaseModel, CacheableModel):
    """One layer of a map: a table with a geometry column, and how to draw it."""

    source: MapLayerTable = Field(default_factory=MapLayerTable, title="")
    name: str | SkipJsonSchema[None] = Field(
        default=None, title="Name", description="Shown in the legend. The table's id when empty."
    )
    color: Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")] | SkipJsonSchema[None] = Field(
        default=None,
        title="Colour",
        description="Used when no “Colour by” column is chosen. Picked for you when empty.",
        json_schema_extra={"format": "color", DEFAULT_COLORS_KEYWORD: [*LAYER_PALETTE]},
    )
    opacity: float = Field(default=0.8, ge=0, le=1, title="Opacity")
    size: Annotated[float, Field(gt=0, le=50)] | SkipJsonSchema[None] = Field(
        default=None,
        title="Size",
        description="In pixels: the radius of points, the width of lines, the outline of polygons.",
    )
    show_in_legend: bool = Field(default=True, title="Show in legend")
    show_tooltips: bool = Field(default=True, title="Show tooltips")


def _rgba(hex_color: str, alpha: float = 1.0) -> tuple[int, int, int, int]:
    return (int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16), round(255 * alpha))


def _split_by_geometry_type(gdf: gpd.GeoDataFrame, name: str) -> list[tuple[GeometryType, gpd.GeoDataFrame]]:
    """The rows of each geometry type, in drawing order; a geometry collection is taken apart first."""
    while (collections := gdf.geometry.geom_type == "GeometryCollection").any():
        parts = gdf[collections].explode(ignore_index=True)
        parts = parts[parts.geometry.notna() & ~parts.geometry.is_empty]
        gdf = pd.concat([gdf[~collections], parts], ignore_index=True)
    types = gdf.geometry.geom_type.map(_GEOMETRY_TYPES)
    if types.isna().any():
        kinds = ", ".join(sorted(gdf.geometry.geom_type[types.isna()].unique()))
        raise DataSetSchemaError(f"{name}: a layer draws points, lines and polygons; found {kinds}")
    return [(t, gdf[types == t].reset_index(drop=True)) for t in _DRAW_ORDER if (types == t).any()]


def _style(geometry_type: GeometryType, layer: MapLayer) -> LayerStyle:
    size = layer.size or _DEFAULT_SIZES[geometry_type]
    common = {"opacity": layer.opacity, "pickable": layer.show_tooltips}
    match geometry_type:
        case "point":
            return ScatterplotLayerStyle(get_fill_color=COLOR_COLUMN, get_radius=size, **common)
        case "line":
            return PathLayerStyle(get_color=COLOR_COLUMN, get_width=size, **common)
        case "polygon":
            return PolygonLayerStyle(
                get_fill_color=FILL_COLOR_COLUMN,
                get_line_color=COLOR_COLUMN,
                get_line_width=size,
                stroked=True,
                **common,
            )


@register(tags=["no-cache"])
def create_map_layers(
    data_set_roots: DataSetRoots,
    layers: Annotated[
        list[MapLayer],
        Field(title="Layers", description="Drawn in this order: the last layer is on top."),
    ],
    root_path: Annotated[str, Field(description="Root path to persist each layer's data to", exclude=True)],
) -> Annotated[list[PydeckLayerDefinition], Field()]:
    """Read a table per layer and make each a map layer fitting its geometry: points, lines or polygons.

    A table that mixes them is drawn as one layer of each type it has, polygons at the
    bottom and points on top, sharing the layer's settings, colours and legend. The parts
    of a geometry collection are drawn each as its own type, with its row's values.

    Each layer's `source` is as `read_data_set_table` takes it, with the geometry column
    chosen in `columns` (by default the one called `geometry`) and, optionally, a
    category or text column to colour by. A layer's data is written to `root_path` as GeoArrow
    parquet with its colours. Rows without a geometry are left out, and a layer with no
    row left is not drawn. Errors name a layer `layers[i]`, counting from 1.
    Each layer is written in EPSG:4326; a table without a CRS is taken to be in it already.

    The layers that have one colour share a legend, "Layers"; a layer coloured by a
    column has its own, titled by the layer's name.

    Args:
        data_set_roots: JSON map of data set ids to results roots.
        layers: The layers, from the bottom one to the top one.
        root_path: Where each layer's data is written.

    Returns:
        The layers to pass to `draw_map` as `geo_layers`: one per layer, or one per
        geometry type of a layer that mixes them.
    """
    definitions: list[PydeckLayerDefinition] = []
    shared_legend: list[LegendValue] = []
    for index, layer in enumerate(layers):
        name = f"layers[{index + 1}]"
        frame, resolved = _resolve_table(data_set_roots, layer.source, name)
        gdf = gpd.GeoDataFrame(frame).set_geometry(resolved["geometry"])
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)
        if gdf.empty:
            continue
        # `draw_map` draws a layer's written data as it is, so it is written in degrees.
        gdf = gdf.to_crs("EPSG:4326")
        title = layer.name or cast(str, layer.source.table)
        legend: LegendSegment | None = None

        shown = [c for c in gdf.columns if c != gdf.geometry.name]
        # Coloured before it is split by geometry type, so a value has one colour in every part.
        if color_by := resolved.get("color_by"):
            labels = gdf[color_by].map(lambda v: NO_VALUE_LABEL if pd.isna(v) else str(v))
            values = sorted(set(labels) - {NO_VALUE_LABEL})
            colors = {v: LAYER_PALETTE[i % len(LAYER_PALETTE)] for i, v in enumerate(values)}
            if NO_VALUE_LABEL in set(labels):
                colors[NO_VALUE_LABEL] = NO_VALUE_COLOR
            gdf[COLOR_COLUMN] = labels.map(colors)
            if layer.show_in_legend:
                legend = LegendSegment(title=title, values=[LegendValue(label=k, color=v) for k, v in colors.items()])
        else:
            color = layer.color or LAYER_PALETTE[index % len(LAYER_PALETTE)]
            gdf[COLOR_COLUMN] = color
            if layer.show_in_legend:
                shared_legend.append(LegendValue(label=title, color=color))

        # A layer of several geometry types has its own legend on the first of them only.
        for geometry_type, part in _split_by_geometry_type(gdf, name):
            hexes = part[COLOR_COLUMN]
            part[COLOR_COLUMN] = hexes.map(_rgba)
            if geometry_type == "polygon":
                part[FILL_COLOR_COLUMN] = hexes.map(lambda h: _rgba(h, POLYGON_FILL_ALPHA))
            definitions.append(
                PydeckLayerDefinition(
                    layer_type=_LAYER_TYPES[geometry_type],
                    layer_style=_style(geometry_type, layer),
                    legend=legend,
                    geodataframe=part,
                    data_url=persist_geoarrow_for_pydeck(gdf=part, root_path=root_path),
                    zoom=True,
                    tooltip_columns=shown,
                )
            )
            legend = None
    if shared_legend:
        # `draw_map` takes one legend per layer: the one-colour layers' entries ride on the first layer without one.
        first = next(d for d in definitions if d.legend is None)
        first.legend = LegendSegment(title=LAYERS_LEGEND_TITLE, values=shared_legend)
    return definitions
