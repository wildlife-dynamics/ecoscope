from typing import Annotated, Any, cast

import pandas as pd
from pydantic import Field
from wt_registry import register

from ecoscope.platform.annotations import AnyDataFrameOrEmpty, AnyGeoDataFrameOrEmpty, EmptyDataFrame
from ecoscope.platform.schemas import RegionsGDF


@register()
def select_spatial_features_group(
    groups: Annotated[AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty, Field(exclude=True)],
    spatial_features_group_name: Annotated[str, Field(description="The name of the group to use")],
) -> RegionsGDF | EmptyDataFrame:
    """Select one spatial features group from the all-groups table, as regions.

    The table needs only a geometry, each feature's `name` and its `group_name`: the other
    columns regions carry (`pk`, `short_name`, `feature_type`, `metadata`) are filled in
    where the table has dropped them, and every column that is not a region's is left out.

    Args:
        groups: The spatial feature groups table; each row's `group_name`, or its metadata in a
            table written without that column, carries the group display name.
        spatial_features_group_name: The display name of the group to keep. Empty means no group.

    Returns:
        The rows of the named group, or an empty frame when no name is given.
    """
    if not spatial_features_group_name:
        return cast(EmptyDataFrame, groups.iloc[0:0])
    if groups.empty:
        raise ValueError(
            "Grouping by region needs spatial feature groups: connect a spatial feature groups "
            "data set that has groups to this output."
        )
    # A table written before the groups had a column of their own names them in `metadata` only.
    if "group_name" in groups.columns:
        names = groups["group_name"].astype(str)
    else:
        names = groups["metadata"].map(lambda m: m["display_name"])
    if spatial_features_group_name not in set(names):
        raise ValueError(
            f"Spatial features group {spatial_features_group_name!r} not found; "
            f"available: {', '.join(sorted(set(names)))}"
        )
    selected = groups[names == spatial_features_group_name].reset_index(drop=True)
    return cast(RegionsGDF, _as_regions(selected, spatial_features_group_name))


def _as_regions(selected: Any, group_name: str) -> Any:
    """`selected` with the columns of `RegionsGDF` and no others."""

    def text(column: str, default: Any) -> Any:
        values = selected[column] if column in selected.columns else default
        return pd.Series(values, index=selected.index).fillna("").astype(str)

    regions = selected[[selected.geometry.name]].copy()
    regions["pk"] = text("pk", selected.index.astype(str))
    regions["name"] = text("name", "")
    regions["short_name"] = text("short_name", "")
    regions["feature_type"] = text("feature_type", "")
    if "metadata" in selected.columns:
        regions["metadata"] = selected["metadata"]
    else:
        group_id = str(selected["group_id"].iloc[0]) if "group_id" in selected.columns else group_name
        regions["metadata"] = [{"id": group_id, "display_name": group_name}] * len(regions)
    return regions
