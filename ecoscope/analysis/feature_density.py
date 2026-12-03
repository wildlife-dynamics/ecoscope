from typing import Literal

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import shapely
from pandas.api.types import is_numeric_dtype


def line_cell_pieces(lines: gpd.GeoSeries, cells: gpd.GeoSeries) -> pd.DataFrame:
    """The pieces of each line inside each grid cell it touches.

    `lines` and `cells` must share a CRS. Returns one row per (line, cell) pair, with
    positions (not labels) into `lines` and `cells`:

    - `line`, `cell`: positions of the line and the cell.
    - `length`: length of the piece of line inside the cell's real shape, so a cell
      clipped to a boundary only gets the part of the line inside it.
    - `share`: that length as a fraction of the whole line. A line with no length (a
      track that stood still) gets share 1 in one cell that contains it, so whatever it
      carries (e.g. time) isn't lost; if it lies on a border between cells, the first
      of them takes it.

    Empty or missing lines, and lines outside every cell, give no rows.
    """
    line_geoms = np.asarray(lines.to_numpy(), dtype=object)
    cell_geoms = np.asarray(cells.to_numpy(), dtype=object)
    empty = pd.DataFrame(
        {
            "line": pd.Series(dtype="int64"),
            "cell": pd.Series(dtype="int64"),
            "length": pd.Series(dtype="float64"),
            "share": pd.Series(dtype="float64"),
        }
    )
    if len(line_geoms) == 0 or len(cell_geoms) == 0:
        return empty

    valid = ~(shapely.is_missing(line_geoms) | shapely.is_empty(line_geoms))
    queries = line_geoms.copy()
    queries[~valid] = None
    line_pos, cell_pos = gpd.GeoSeries(cell_geoms).sindex.query(queries, predicate="intersects")
    if len(line_pos) == 0:
        return empty

    full_length = shapely.length(line_geoms[line_pos])
    piece_length = shapely.length(shapely.intersection(line_geoms[line_pos], cell_geoms[cell_pos]))
    pieces = pd.DataFrame({"line": line_pos, "cell": cell_pos, "length": piece_length, "full": full_length})

    moving = pieces[pieces["full"] > 0].copy()
    moving["share"] = moving["length"] / moving["full"]
    moving = moving[moving["share"] > 0]
    still = pieces[pieces["full"] == 0].drop_duplicates("line").assign(share=1.0)

    result = pd.concat([moving, still], ignore_index=True).drop(columns="full")
    return result.sort_values(["line", "cell"], kind="stable").reset_index(drop=True)


def calculate_feature_density(
    selection: gpd.GeoDataFrame,
    grid: gpd.GeoDataFrame,
    geometry_type: Literal["point", "line"] = "point",
    sum_column: str | None = None,
) -> gpd.GeoDataFrame:
    """Count or sum features per grid cell, in a `density` column added to `grid`.

    Points: the number of points in each cell, or the sum of `sum_column` over them.

    Lines: the length of line inside each cell, or each line's `sum_column` value shared
    between the cells it crosses by the share of its length in each (i.e. the value
    accrues at a steady rate along the line, as time does at constant speed). Lengths are
    measured inside each cell's real shape, so a cell clipped to a boundary only counts
    the part of a line inside it. A line with no length (e.g. a track segment where the
    subject stood still) puts its whole `sum_column` value in the cell it is in.

    Cells with nothing in them are NaN, so they don't draw on a map.
    """
    # project selection data to the crs of the provided grid
    selection = selection.to_crs(grid.crs)

    if sum_column:
        assert is_numeric_dtype(selection[sum_column])

    if geometry_type == "point":

        def clip_density(cell):
            cell_mask = selection.geometry.within(cell)
            result = selection[cell_mask]

            if sum_column:
                return result[sum_column].sum()

            return result.geometry[cell_mask].count()

        grid["density"] = grid.geometry.apply(clip_density)
    elif geometry_type == "line":
        pieces = line_cell_pieces(selection.geometry, grid.geometry)
        if sum_column:
            values = selection[sum_column].to_numpy(dtype=float)[pieces["line"].to_numpy()]
            amounts = values * pieces["share"].to_numpy()
        else:
            amounts = pieces["length"].to_numpy()
        per_cell = pd.Series(amounts).groupby(pieces["cell"].to_numpy()).sum()
        density = np.zeros(len(grid))
        density[per_cell.index.to_numpy(dtype=int)] = per_cell.to_numpy()
        grid["density"] = density
    else:
        raise ValueError("Unsupported geometry type")

    grid["density"] = grid["density"].replace(0, np.nan)  # Set 0's to nan so they don't draw on map
    return grid
