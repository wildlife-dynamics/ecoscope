import json

import geopandas as gpd  # type: ignore[import-untyped]
import pandas as pd
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
from pydantic import ValidationError
from shapely.geometry import GeometryCollection, LinearRing, LineString, MultiPoint, Point, Polygon
from wt_registry.jsonschema import jsonschema_from_task_func

from ecoscope.platform.column_roles import ColumnDescription
from ecoscope.platform.data_sets import MANIFEST_FILENAME, DataSetSchemaError
from ecoscope.platform.tasks.data_sets import MapLayerTable, gather_data_sets, slots_of
from ecoscope.platform.tasks.results import MapLayer, create_map_layers, draw_map
from ecoscope.platform.tasks.results._map_layers import (
    DEFAULT_COLORS_KEYWORD,
    LAYER_PALETTE,
    LAYERS_LEGEND_TITLE,
    NO_VALUE_LABEL,
    _rgba,
    _split_by_geometry_type,
)


def frame(geometries, **columns):
    return gpd.GeoDataFrame(columns, geometry=geometries, crs="EPSG:4326")


def describe(name, kind, **more):
    return ColumnDescription(name=name, kind=kind, label=name, source="inferred", **more).model_dump(mode="json")


@pytest.fixture
def root(tmp_path):
    tables = {
        "sightings": frame([Point(36, -1), Point(37, -2), Point(38, -3)], species=["lion", "zebra", None], n=[1, 2, 3]),
        "roads": frame([LineString([(36, -1), (37, -2)])], surface=["tarmac"]),
        "zones": frame([Polygon([(36, -1), (37, -1), (37, -2)])], zone=["north"]),
        "mixed": frame([Point(36, -1), LineString([(36, -1), (37, -2)])], label=["a", "b"]),
        "everything": frame(
            [Point(36, -1), LineString([(36, -1), (37, -2)]), Polygon([(36, -1), (37, -1), (37, -2)])],
            label=["a", "b", "a"],
        ),
        "collected": frame(
            [
                GeometryCollection(
                    [Point(36, -1), GeometryCollection([LineString([(36, -1), (37, -2)]), GeometryCollection()])]
                ),
                MultiPoint([(36, -1), (37, -2)]),
            ],
            label=["a", "b"],
        ),
        "nowhere": frame([None], label=["a"]),
        "projected": frame([Point(36, -1), None], label=["a", "b"]).to_crs("EPSG:32737"),
        "counts": pd.DataFrame({"species": ["lion"], "n": [1]}),
    }
    data_set = tmp_path / "data_set"
    gather_data_sets(
        data_set="wildlife",
        tables={k: {"table_type": "table", "frame": v} for k, v in tables.items()},
        root_path=str(data_set),
    )
    # As a data set's own description of its columns would: `species` is a category, not free text.
    manifest = json.loads((data_set / MANIFEST_FILENAME).read_text())
    manifest["tables"]["sightings"]["columns"] = [
        describe("species", "category"),
        describe("n", "number"),
        describe("geometry", "geometry"),
    ]
    manifest["tables"]["everything"]["columns"] = [describe("label", "category"), describe("geometry", "geometry")]
    manifest["tables"]["roads"]["columns"] = [describe("surface", "text"), describe("geometry", "geometry")]
    (data_set / MANIFEST_FILENAME).write_text(json.dumps(manifest))
    return {"data_set_roots": json.dumps({"ds-1": str(data_set)}), "root_path": str(tmp_path / "results")}


def layer(table, columns=None, **style):
    return MapLayer(source=MapLayerTable(data_set="ds-1", table=table, columns=columns or {}), **style)


def test_each_layer_is_drawn_as_its_geometry(root):
    layers = create_map_layers(layers=[layer("zones"), layer("roads"), layer("sightings")], **root)
    assert [d.layer_type for d in layers] == ["GeoArrowPolygonLayer", "GeoArrowPathLayer", "GeoArrowScatterplotLayer"]
    assert all(d.data_url and d.data_url.endswith(".parquet") for d in layers)


def test_one_colour_layers_share_a_legend_and_take_palette_colours_in_turn(root):
    layers = create_map_layers(layers=[layer("zones", name="Zones"), layer("roads", color="#000000")], **root)
    assert layers[1].legend is None
    assert layers[0].legend.title == LAYERS_LEGEND_TITLE
    assert [(v.label, v.color) for v in layers[0].legend.values] == [("Zones", LAYER_PALETTE[0]), ("roads", "#000000")]
    assert layers[1].geodataframe["layer_color"].tolist() == [(0, 0, 0, 255)]


def test_a_layer_coloured_by_a_column_has_its_own_legend(root):
    (points,) = create_map_layers(layers=[layer("sightings", {"color_by": "species"}, name="Sightings")], **root)
    assert points.legend.title == "Sightings"
    assert [v.label for v in points.legend.values] == ["lion", "zebra", NO_VALUE_LABEL]
    assert points.geodataframe["layer_color"].nunique() == 3


def test_a_layer_is_coloured_by_a_text_column_as_by_a_category(root):
    (lines,) = create_map_layers(layers=[layer("roads", {"color_by": "surface"}, name="Roads")], **root)
    assert (lines.legend.title, [v.label for v in lines.legend.values]) == ("Roads", ["tarmac"])
    assert slots_of(MapLayerTable)[1].kind == ["category", "text"]


def test_no_column_is_coloured_by_unless_chosen(root):
    (points,) = create_map_layers(layers=[layer("sightings")], **root)
    assert points.geodataframe["layer_color"].nunique() == 1


def test_tooltips_show_the_tables_own_columns(root):
    shown, hidden = create_map_layers(layers=[layer("zones"), layer("sightings", show_tooltips=False)], **root)
    assert shown.tooltip_columns == ["zone"] and shown.layer_style.pickable
    assert not hidden.layer_style.pickable


def test_size_and_opacity_style_the_layer(root):
    points, lines = create_map_layers(layers=[layer("sightings", size=9, opacity=0.5), layer("roads")], **root)
    assert (points.layer_style.get_radius, points.layer_style.opacity) == (9, 0.5)
    assert lines.layer_style.get_width == 3


def test_a_layer_left_out_of_the_legend(root):
    layers = create_map_layers(layers=[layer("zones", show_in_legend=False), layer("roads")], **root)
    legends = [d.legend for d in layers if d.legend]
    assert [[v.label for v in legend.values] for legend in legends] == [["roads"]]


def test_a_layer_of_mixed_geometries_draws_polygons_then_lines_then_points(root):
    lines, points = create_map_layers(layers=[layer("mixed")], **root)
    assert [lines.layer_type, points.layer_type] == ["GeoArrowPathLayer", "GeoArrowScatterplotLayer"]
    assert (lines.geodataframe["label"].tolist(), points.geodataframe["label"].tolist()) == (["b"], ["a"])
    assert lines.data_url != points.data_url

    layers = create_map_layers(layers=[layer("everything")], **root)
    assert [d.layer_type for d in layers] == ["GeoArrowPolygonLayer", "GeoArrowPathLayer", "GeoArrowScatterplotLayer"]
    assert all(d.zoom for d in layers)
    assert [d["@@type"] for d in draw_map(geo_layers=layers, output_type="json").layers] == [
        d.layer_type for d in layers
    ]


def test_a_geometry_collection_is_drawn_part_by_part(root):
    lines, points = create_map_layers(layers=[layer("collected")], **root)
    assert lines.geodataframe["label"].tolist() == ["a"]
    assert sorted(points.geodataframe["label"]) == ["a", "b"]
    assert sorted(points.geodataframe.geometry.geom_type) == ["MultiPoint", "Point"]


def test_a_mixed_layer_of_one_colour_is_one_legend_entry(root):
    layers = create_map_layers(layers=[layer("everything", name="All"), layer("roads")], **root)
    assert [d.legend is not None for d in layers] == [True, False, False, False]
    assert [(v.label, v.color) for v in layers[0].legend.values] == [
        ("All", LAYER_PALETTE[0]),
        ("roads", LAYER_PALETTE[1]),
    ]
    assert {c for d in layers[:3] for c in d.geodataframe["layer_color"]} == {(31, 119, 180, 255)}
    assert "layer_fill_color" in layers[0].geodataframe and "layer_fill_color" not in layers[1].geodataframe


def test_a_mixed_layer_coloured_by_a_column_has_one_legend_and_shares_its_colours(root):
    polygons, lines, points = create_map_layers(layers=[layer("everything", {"color_by": "label"}, name="All")], **root)
    assert (polygons.legend.title, lines.legend, points.legend) == ("All", None, None)
    assert [v.label for v in polygons.legend.values] == ["a", "b"]
    assert polygons.geodataframe["layer_color"].tolist() == points.geodataframe["layer_color"].tolist()
    assert lines.geodataframe["layer_color"].tolist() != points.geodataframe["layer_color"].tolist()


def test_each_part_of_a_mixed_layer_takes_the_size_of_its_kind_unless_one_is_set(root):
    polygons, lines, points = create_map_layers(layers=[layer("everything")], **root)
    sizes = (polygons.layer_style.get_line_width, lines.layer_style.get_width, points.layer_style.get_radius)
    assert sizes == (1, 3, 5)
    polygons, lines, points = create_map_layers(layers=[layer("everything", size=9, show_tooltips=False)], **root)
    sizes = (polygons.layer_style.get_line_width, lines.layer_style.get_width, points.layer_style.get_radius)
    assert sizes == (9, 9, 9)
    assert not any(d.layer_style.pickable for d in (polygons, lines, points))


def test_a_geometry_that_is_no_point_line_or_polygon_names_its_layer():
    with pytest.raises(DataSetSchemaError, match=r"layers\[2\]: .*found LinearRing"):
        _split_by_geometry_type(frame([LinearRing([(36, -1), (37, -1), (37, -2)]), Point(36, -1)]), "layers[2]")


def test_a_layer_with_no_geometry_left_is_not_drawn(root):
    assert create_map_layers(layers=[layer("nowhere")], **root) == []


def test_a_layer_in_a_projected_crs_is_written_in_degrees(root):
    (points,) = create_map_layers(layers=[layer("projected")], **root)
    assert points.geodataframe.crs == "EPSG:4326"
    (point,) = pq.read_table(points.data_url)["geometry"].to_pylist()
    assert (point["x"], point["y"]) == pytest.approx((36, -1))


@pytest.mark.parametrize(
    "table, message",
    [
        ("counts", r"layers\[1\]: Geometry \(slot_unfilled\)"),
        (None, r"layers\[1\]: no table chosen"),
    ],
)
def test_a_layer_that_cannot_be_drawn_names_itself(root, table, message):
    with pytest.raises(DataSetSchemaError, match=message):
        create_map_layers(layers=[layer(table)], **root)


def test_the_layers_draw_on_one_map(root):
    layers = create_map_layers(layers=[layer("zones"), layer("roads"), layer("sightings")], **root)
    spec = draw_map(geo_layers=layers, output_type="json")
    assert [d["@@type"] for d in spec.layers] == [d.layer_type for d in layers]


def test_the_form_lists_layers_each_with_a_source_and_a_colour(root):
    schema = jsonschema_from_task_func(create_map_layers)
    item = schema["$defs"]["MapLayer"]
    assert schema["properties"]["layers"]["items"] == {"$ref": "#/$defs/MapLayer"}
    assert item["properties"]["color"]["format"] == "color"
    assert [s.slot for s in slots_of(MapLayerTable)] == ["geometry", "color_by"]
    assert slots_of(MapLayerTable)[1].choice_only


def test_the_form_carries_the_colours_given_to_layers_without_one():
    color = jsonschema_from_task_func(create_map_layers)["$defs"]["MapLayer"]["properties"]["color"]
    assert DEFAULT_COLORS_KEYWORD == "ecoscope:default_colors"
    assert color[DEFAULT_COLORS_KEYWORD] == LAYER_PALETTE
    assert color["format"] == "color" and color["type"] == "string"


def test_a_layer_without_a_colour_is_drawn_with_the_forms_colour_at_its_position(root):
    color = jsonschema_from_task_func(create_map_layers)["$defs"]["MapLayer"]["properties"]["color"]
    published = color[DEFAULT_COLORS_KEYWORD]
    # A layer that sets a colour, is coloured by a column or is not drawn takes a place all the same.
    taken = [
        layer("roads", color="#000000", show_in_legend=False),
        layer("sightings", columns={"color_by": "species"}, show_in_legend=False),
        layer("nowhere"),
    ]
    # Two more than the colours there are, so the last two start over.
    rest = range(4, len(published) + 2)
    empty = [layer("everything" if i == 4 else "zones", name=str(i)) for i in rest]
    layers = create_map_layers(layers=[layer("zones", name="0"), *taken, *empty], **root)
    legend = next(d.legend for d in layers if d.legend)
    assert [(v.label, v.color) for v in legend.values] == [(str(i), published[i % len(published)]) for i in [0, *rest]]
    # The parts of a layer that mixes geometries share its place, and so its colour.
    mixed = [d.geodataframe for d in layers if "label" in d.geodataframe]
    assert len(mixed) == 3
    assert {c for part in mixed for c in part["layer_color"]} == {_rgba(published[4])}


@pytest.mark.parametrize("style", [{"color": "red"}, {"size": 0}, {"opacity": 2}])
def test_a_layer_refuses_a_style_out_of_range(style):
    with pytest.raises(ValidationError):
        MapLayer(**style)


def test_a_layer_with_nothing_set_validates():
    assert MapLayer.model_validate({"color": None, "size": None}) == MapLayer()
