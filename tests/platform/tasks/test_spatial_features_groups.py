from pathlib import Path
from unittest.mock import MagicMock

import geopandas as gpd  # type: ignore[import-untyped]
import pytest

import ecoscope.platform
from ecoscope.platform.connections import EarthRangerBackends
from ecoscope.platform.schemas import RegionsGDFSchema
from ecoscope.platform.tasks.io import get_spatial_features_groups

FIXTURE_DIR = Path(ecoscope.platform.tasks.io.__file__).parent


def _group_payload(group_id: str, name: str, features: gpd.GeoDataFrame) -> dict:
    return {
        "id": group_id,
        "name": name,
        "description": "",
        "url": f"https://er.example/api/v1.0/spatialfeaturegroup/{group_id}",
        "feature_count": len(features),
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": "2024-01-01T00:00:00Z",
        "features": features,
    }


@pytest.fixture
def spatial_features_group_payloads():
    fixture = gpd.read_parquet(FIXTURE_DIR / "get-spatial-features-group.example-return.parquet").reset_index(drop=True)
    return [
        _group_payload("group-blocks", "Blocks", fixture.iloc[:2].copy()),
        _group_payload("group-sectors", "Sectors", fixture.iloc[1:3].copy()),
    ]


def test_get_spatial_features_groups_concatenates_every_group(
    spatial_features_group_payloads,
):
    api = MagicMock()
    api.get_spatial_features_groups.return_value = spatial_features_group_payloads
    gdf = get_spatial_features_groups(client=EarthRangerBackends(api=api, warehouse=None))
    assert len(gdf) == 4
    assert sorted({m["display_name"] for m in gdf["metadata"]}) == [
        "Blocks",
        "Sectors",
    ]
    assert {m["id"] for m in gdf["metadata"]} == {"group-blocks", "group-sectors"}
    RegionsGDFSchema.validate(gdf)


def test_get_spatial_features_groups_names_each_rows_group_in_plain_columns(
    spatial_features_group_payloads,
):
    api = MagicMock()
    api.get_spatial_features_groups.return_value = spatial_features_group_payloads
    gdf = get_spatial_features_groups(client=EarthRangerBackends(api=api, warehouse=None))
    assert gdf["group_name"].tolist() == ["Blocks", "Blocks", "Sectors", "Sectors"]
    assert gdf["group_id"].tolist() == [m["id"] for m in gdf["metadata"]]
    assert gdf.groupby("group_name").size().to_dict() == {"Blocks": 2, "Sectors": 2}


def test_get_spatial_features_groups_leaves_out_earthrangers_unused_columns(
    spatial_features_group_payloads,
):
    api = MagicMock()
    api.get_spatial_features_groups.return_value = spatial_features_group_payloads
    assert "feature_geometry_webmercator" in spatial_features_group_payloads[0]["features"]
    gdf = get_spatial_features_groups(client=EarthRangerBackends(api=api, warehouse=None))
    assert not {"feature_geometry_webmercator", "spatialfile", "arcgis_item"} & set(gdf.columns)


def test_get_spatial_features_groups_logs_a_group_that_could_not_be_read(caplog):
    import warnings

    api = MagicMock()

    def groups():
        warnings.warn("Skipping spatial feature group 'Broken' (g-1): no CRS")
        return []

    api.get_spatial_features_groups.side_effect = groups
    with caplog.at_level("WARNING"):
        get_spatial_features_groups(client=EarthRangerBackends(api=api, warehouse=None))
    assert "Skipping spatial feature group 'Broken'" in caplog.text


def test_get_spatial_features_groups_site_without_groups():
    api = MagicMock()
    api.get_spatial_features_groups.return_value = []
    gdf = get_spatial_features_groups(client=EarthRangerBackends(api=api, warehouse=None))
    assert gdf.empty


def test_get_spatial_features_groups_example_return_selects_by_name():
    gdf = gpd.read_parquet(FIXTURE_DIR / "get-spatial-features-groups.example-return.parquet")
    RegionsGDFSchema.validate(gdf)
    assert len(gdf) == 4
    assert gdf["group_name"].tolist() == [m["display_name"] for m in gdf["metadata"]]
    for name in ("Blocks", "Sectors"):
        selected = gdf[gdf.metadata.apply(lambda m: m["display_name"]) == name]
        assert len(selected) == 2


def test_get_spatial_features_groups_names_each_feature_type(spatial_features_group_payloads):
    api = MagicMock()
    api.get_spatial_features_groups.return_value = spatial_features_group_payloads
    type_id = spatial_features_group_payloads[0]["features"]["feature_type"].iloc[0]
    api.get_feature_types.return_value = [{"id": type_id, "name": "Ranch"}, {"id": "other", "name": "Road"}]
    gdf = get_spatial_features_groups(client=EarthRangerBackends(api=api, warehouse=None))
    assert set(gdf["feature_type"]) == {"Ranch"}


def test_get_spatial_features_groups_keeps_the_type_id_when_the_names_cannot_be_read(
    spatial_features_group_payloads,
):
    api = MagicMock()
    api.get_spatial_features_groups.return_value = spatial_features_group_payloads
    api.get_feature_types.side_effect = RuntimeError("403")
    type_id = spatial_features_group_payloads[0]["features"]["feature_type"].iloc[0]
    gdf = get_spatial_features_groups(client=EarthRangerBackends(api=api, warehouse=None))
    assert set(gdf["feature_type"]) == {type_id}
