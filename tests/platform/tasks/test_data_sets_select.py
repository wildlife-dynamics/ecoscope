from pathlib import Path

import geopandas as gpd  # type: ignore[import-untyped]
import pytest

import ecoscope.platform.tasks.io as tasks_io
from ecoscope.platform.schemas import RegionsGDFSchema
from ecoscope.platform.tasks.data_sets import (
    SpatialFeatureGroupsTable,
    gather_data_sets,
    read_spatial_feature_groups_table,
    select_spatial_features_group,
)


def typed(tables):
    """Each frame as a table named after its type."""
    return {k: {"table_type": k, "frame": v} for k, v in tables.items()}


@pytest.fixture
def all_groups_gdf():
    path = Path(tasks_io.__file__).parent / "get-spatial-features-groups.example-return.parquet"
    return gpd.read_parquet(path)


def test_select_returns_only_the_named_group(all_groups_gdf):
    out = select_spatial_features_group(groups=all_groups_gdf, spatial_features_group_name="Sectors")
    assert len(out) == 2 and {m["display_name"] for m in out["metadata"]} == {"Sectors"}
    RegionsGDFSchema.validate(out)


def test_select_reads_a_table_written_before_the_group_columns(all_groups_gdf):
    old = all_groups_gdf.drop(columns=["group_id", "group_name"])
    out = select_spatial_features_group(groups=old, spatial_features_group_name="Sectors")
    assert len(out) == 2 and {m["display_name"] for m in out["metadata"]} == {"Sectors"}


def test_select_unknown_name_raises_with_available_names(all_groups_gdf):
    with pytest.raises(ValueError, match=r"'Zones' not found.*available: Blocks, Sectors"):
        select_spatial_features_group(groups=all_groups_gdf, spatial_features_group_name="Zones")


def test_select_on_unbound_groups_explains_the_binding(all_groups_gdf):
    with pytest.raises(ValueError, match="connect a spatial feature groups data set"):
        select_spatial_features_group(groups=all_groups_gdf.iloc[0:0], spatial_features_group_name="Sectors")


def test_select_with_no_name_returns_empty_frame(all_groups_gdf):
    assert len(select_spatial_features_group(groups=all_groups_gdf, spatial_features_group_name="")) == 0
    assert len(select_spatial_features_group(groups=all_groups_gdf.iloc[0:0], spatial_features_group_name="")) == 0


def test_select_works_on_a_data_set_round_trip(tmp_path, all_groups_gdf):
    gather_data_sets(
        data_set="spatial", tables=typed({"spatial_feature_groups": all_groups_gdf}), root_path=str(tmp_path)
    )
    groups = read_spatial_feature_groups_table(
        data_set_roots=f'{{"spatial": "{tmp_path}"}}',
        source=SpatialFeatureGroupsTable(data_set="spatial", table="spatial_feature_groups"),
    )
    out = select_spatial_features_group(groups=groups, spatial_features_group_name="Sectors")
    assert len(out) == 2
    RegionsGDFSchema.validate(out)


def test_an_unchosen_feature_groups_table_reads_as_no_rows_and_selects_no_group():
    groups = read_spatial_feature_groups_table(data_set_roots="{}", source=SpatialFeatureGroupsTable())
    assert groups.empty and len(groups.columns) == 0
    assert len(select_spatial_features_group(groups=groups, spatial_features_group_name="")) == 0
    with pytest.raises(ValueError, match="connect a spatial feature groups data set"):
        select_spatial_features_group(groups=groups, spatial_features_group_name="Sectors")


def test_a_half_chosen_feature_groups_table_is_still_an_error():
    with pytest.raises(Exception, match="spatial_feature_groups: no table chosen"):
        read_spatial_feature_groups_table(data_set_roots="{}", source=SpatialFeatureGroupsTable(data_set="spatial"))


def test_select_needs_only_a_geometry_a_name_and_a_group(all_groups_gdf):
    slim = all_groups_gdf[["name", "group_name", "geometry"]]
    out = select_spatial_features_group(groups=slim, spatial_features_group_name="Sectors")
    RegionsGDFSchema.validate(out)
    assert out["name"].tolist() == ["West", "Central"]
    assert out["pk"].tolist() == ["0", "1"]
    assert {m["display_name"] for m in out["metadata"]} == {"Sectors"}


def test_select_gives_the_columns_of_regions_and_no_others(all_groups_gdf):
    out = select_spatial_features_group(groups=all_groups_gdf, spatial_features_group_name="Blocks")
    assert sorted(out.columns) == ["feature_type", "geometry", "metadata", "name", "pk", "short_name"]
    assert {m["id"] for m in out["metadata"]} == set(all_groups_gdf["group_id"][:2])


def test_select_as_a_workflow_calls_it_takes_a_table_with_only_the_columns_it_needs(all_groups_gdf):
    from wt_task import task

    slim = all_groups_gdf[["geometry", "group_name", "feature_type", "name"]]
    out = task(select_spatial_features_group).validate().call(groups=slim, spatial_features_group_name="Blocks")
    RegionsGDFSchema.validate(out)
    assert out["name"].tolist() == ["Central", "East"]


def test_select_as_a_workflow_calls_it_takes_the_table_of_an_unchosen_input():
    from wt_task import task

    groups = read_spatial_feature_groups_table(data_set_roots="{}", source=SpatialFeatureGroupsTable())
    out = task(select_spatial_features_group).validate().call(groups=groups, spatial_features_group_name="")
    assert len(out) == 0
