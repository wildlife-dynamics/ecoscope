import csv
import hashlib
import io
import json
from pathlib import Path
from typing import IO, Annotated, Any, Literal, cast

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema
from wt_registry import register
from wt_task.skip import SkippedDependencyFallback, SkipSentinel

from ecoscope.platform.annotations import AdvancedField, AnyDataFrame
from ecoscope.platform.codecs import digest_dataframe, has_geometry
from ecoscope.platform.indexes import CompositeFilter
from ecoscope.platform.serde import _persist_bytes, _persist_stream, _persist_text, _read_path_if_file_exists
from ecoscope.platform.tasks.transformation._sanitize import sanitize_for_arrow


# TODO: Unlike the tasks in `._earthranger`, this is not tagged with `tags=["io"]`,
# because in the end to end test that tag is used to determine which tasks to mock.
# Ultimately, we should make the mocking process less brittle, but to get his PR merged,
# I'm going to leave this as is for now.
# Tagged `no-cache`: the returned path is only true while its file exists, which a
# hit would not check. These already skip rewriting an existing file
# (`_read_path_if_file_exists`), so caching them would buy almost nothing.
@register(tags=["no-cache"])
def persist_text(
    text: Annotated[str, Field(description="Text to persist")],
    root_path: Annotated[str, Field(description="Root path to persist text to")],
    filename: Annotated[
        str | None,
        Field(
            description="""\
            Optional filename to persist text to within the `root_path`.
            If not provided, a filename will be generated based on a hash of the text content.
            """,
            exclude=True,
        ),
    ] = None,
    filename_suffix: Annotated[
        str | None,
        Field(
            description="""\
            If present, will be appended to the filename as filename_suffix.html
            """,
            exclude=True,
        ),
    ] = None,
) -> Annotated[str, Field(description="Path to persisted text")]:
    """Persist text to a file or cloud storage object.

    When the filename is generated from a hash of the text, a target that
    already exists is returned as-is rather than rewritten.
    """

    content_addressed = not filename
    if not filename:
        # generate a filename if none is explicitly provided
        filename = hashlib.sha256(text.encode()).hexdigest()[:7] + ".html"
    if filename_suffix:
        filepath = Path(filename)
        filename = f"{filepath.stem}_{filename_suffix}{filepath.suffix}"

    if content_addressed and (existing := _read_path_if_file_exists(root_path, filename)) is not None:
        return existing
    return _persist_text(text, root_path, filename)


@register(tags=["no-cache"])
def persist_json(
    data: Annotated[
        dict[str, Any] | BaseModel,
        Field(description="JSON-serializable dict or pydantic model to persist"),
    ],
    root_path: Annotated[str, Field(description="Root path to persist data to")],
    filename: Annotated[
        str | None,
        Field(
            description="""\
            Optional filename (within `root_path`). If not provided, a filename will
            be generated from a hash of the serialized JSON content. The `.json`
            extension is appended automatically when one isn't already present.
            """,
            exclude=True,
        ),
    ] = None,
    filename_suffix: Annotated[
        str | None,
        Field(
            description="If present, appended to the filename stem before the extension.",
            exclude=True,
        ),
    ] = None,
) -> Annotated[str, Field(description="Path to persisted JSON")]:
    """Serialize JSON-shaped data and persist to a file or cloud storage object.

    When the filename is generated from a hash of the payload, a target that
    already exists is returned as-is rather than rewritten.
    """
    if isinstance(data, BaseModel):
        payload = data.model_dump_json()
    else:
        payload = json.dumps(data)

    content_addressed = not filename
    if not filename:
        filename = hashlib.sha256(payload.encode()).hexdigest()[:7] + ".json"
    elif not Path(filename).suffix:
        filename = f"{filename}.json"
    if filename_suffix:
        filepath = Path(filename)
        filename = f"{filepath.stem}_{filename_suffix}{filepath.suffix}"

    if content_addressed and (existing := _read_path_if_file_exists(root_path, filename)) is not None:
        return existing
    return _persist_text(payload, root_path, filename)


FileType = Literal["csv", "gpkg", "geoparquet", "parquet", "geojson", "json"]

# Formats supported by the dataframe-persistence wrapper tasks below. A subset of
# `FileType` — the round-trippable tabular/geo formats appropriate for a full
# dataframe download (raw `geojson`/`json` text dumps are intentionally excluded).
ResultsFileType = Literal["csv", "gpkg", "geoparquet", "parquet"]


def _hash_df(df: AnyDataFrame) -> str:
    """Return a 7-char content hash of a dataframe, for use in a filename.

    The truncation lives here rather than in `digest_dataframe` because it is a
    property of the filename, not of the content identity: the cache needs the
    full sha256, and widening the shared digest while truncating at the caller
    keeps the names the same shape.

    It identifies the *content*, not the bytes on disk: the same frame encoded
    two ways hashes the same. A caller that skips writing an existing target
    therefore owes the rest of the name -- extension is usually enough, but
    `persist_geoarrow_for_pydeck` also needs `GEOARROW_FILENAME_PREFIX`, since
    its geoarrow parquet would otherwise collide with `persist_df`'s WKB one.
    """
    return digest_dataframe(df)[:7]


@register(tags=["no-cache"])
def persist_df(
    df: Annotated[AnyDataFrame, Field(description="Dataframe to persist")],
    root_path: Annotated[str, Field(description="Root path to persist text to")],
    filename: Annotated[
        str | None,
        Field(
            description="""\
            Optional filename to persist text to within the `root_path`.
            If not provided, a filename will be generated based on a hash of the df content.
            """,
        ),
    ] = None,
    filetype: Annotated[FileType, Field(description="The output format")] = "csv",
    columns: Annotated[
        list[str] | SkipJsonSchema[None],
        AdvancedField(
            default=None,
            description="Dataframe columns to persist, in this order. Leave empty to persist all columns.",
        ),
    ] = None,
    sanitize: Annotated[
        bool,
        AdvancedField(
            description="""\
            Whether to sanitize the dataframe for Arrow compatibility before persisting,
            recommended when including event or observation details
            """,
            default=False,
        ),
    ] = False,
) -> Annotated[str, Field(description="Path to persisted data")]:
    """Persist dataframe to a file or cloud storage object.

    When the filename is generated from the df content hash, a target that
    already exists is returned as-is rather than serialized and rewritten.
    Column selection and sanitization happen before hashing, so the name
    reflects what is actually written.
    """
    df = _select_columns(df, columns)
    if sanitize:
        df = _sanitize(df)
    return _persist_df(df, root_path, filename, filetype, content_addressed=not filename)


def _select_columns(df: AnyDataFrame, columns: list[str] | None) -> AnyDataFrame:
    """Return `df` restricted to `columns`, in that order; `None` or `[]` keeps all columns.

    Dropping a GeoDataFrame's geometry column yields a plain DataFrame, so it is
    then written as plain (non-geo) parquet.
    """
    if not columns:
        return df
    if duplicates := sorted({c for c in columns if columns.count(c) > 1}):
        raise ValueError(f"duplicate columns requested: {duplicates}")
    if missing := [c for c in columns if c not in df.columns]:
        raise ValueError(f"columns not found in dataframe: {missing}")
    return cast(AnyDataFrame, df[columns])


def _sanitize(df: AnyDataFrame) -> AnyDataFrame:
    """Apply `sanitize_for_arrow` to `df`'s attributes, keeping any geometry column intact."""
    import geopandas as gpd  # type: ignore[import-untyped]

    if not isinstance(df, gpd.GeoDataFrame):
        return cast(AnyDataFrame, sanitize_for_arrow(df))
    geom_name = df.geometry.name
    attrs = df.drop(columns=[geom_name])
    attrs = cast(gpd.GeoDataFrame, sanitize_for_arrow(attrs))
    # Reattach geometry positionally rather than via `.join`.
    # which aligns on the index, and creates duplication in
    # cases where frames carry non-unique indexes
    attrs[geom_name] = df[geom_name].to_numpy()
    return cast(AnyDataFrame, gpd.GeoDataFrame(attrs, geometry=geom_name, crs=df.geometry.crs))


def _filetype_extension(filetype: FileType) -> str:
    """On-disk extension for `filetype`.

    Resolved before serializing so the target name is known up front, which is
    what lets `_persist_df` skip the encode as well as the write.
    """
    match filetype:
        case "csv" | "gpkg" | "geojson" | "json":
            return filetype
        case "geoparquet" | "parquet":
            # Deliberately shared: `_require_geometry` below rejects the one case
            # where the two branches diverge, so whenever both are reachable for a
            # given frame they emit identical bytes.
            return "parquet"
        case _:
            raise NotImplementedError(f"Unsupported file type: {filetype}")


def _require_geometry(df: AnyDataFrame, filetype: FileType) -> None:
    """Raise unless `df` has geometry, for filetypes that cannot encode without it."""
    if not has_geometry(df):
        raise ValueError(
            f"filetype {filetype!r} requires at least one geometry column, "
            f"but none of the {len(df.columns)} column(s) has geometry dtype"
        )


# Leading characters that make Excel/LibreOffice evaluate a cell as a formula (OWASP CSV injection).
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _neutralize_formula(value: Any) -> Any:
    return f"'{value}" if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES) else value


def _neutralize_csv_formulas(df: AnyDataFrame) -> AnyDataFrame:
    """Prefix formula-like strings with `'` so spreadsheets show them as text.

    Applied to every CSV, not just SQL-query output: cell values (event titles,
    notes) and labels (SQL aliases) are user-authored. Only string-like columns
    are touched, so real negative numbers are left alone.
    """
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string", "category"]).columns:
        out[col] = out[col].map(_neutralize_formula)
    out = out.rename(columns=_neutralize_formula, index=_neutralize_formula)
    out.columns.names = [_neutralize_formula(n) for n in out.columns.names]
    out.index.names = [_neutralize_formula(n) for n in out.index.names]
    return out


# Mirrors pandas' default CSV chunking (`_DEFAULT_CHUNKSIZE_CELLS`). pandas picks the
# date/timedelta format per chunk, so any other slice size changes the bytes.
_CSV_CELLS_PER_CHUNK = 100_000


def _write_csv(df: AnyDataFrame, handle: IO[str]) -> None:
    """Write `df` as CSV one pandas chunk at a time, neutralising formulas per slice."""
    rows = max(_CSV_CELLS_PER_CHUNK // max(len(df.columns), 1), 1)
    for start in range(0, max(len(df), 1), rows):
        part = _neutralize_csv_formulas(cast(AnyDataFrame, df.iloc[start : start + rows]))
        part.to_csv(handle, quoting=csv.QUOTE_ALL, header=start == 0, chunksize=rows)


def _persist_df(
    df: AnyDataFrame,
    root_path: str,
    filename: str | None,
    filetype: FileType,
    *,
    content_addressed: bool,
) -> str:
    """Implementation behind `persist_df`, with the skip-if-exists policy exposed.

    `content_addressed` must only be True when `filename` is derived from a hash
    of `df`, because it lets an existing target stand in for the write. Kept
    private and keyword-only so the registered `persist_df` signature stays the
    whole public contract, and so no spec can pair an explicit filename with a
    skip.
    """
    import geopandas as gpd  # type: ignore[import-untyped]

    if not filename:
        # generate a filename if none is explicitly provided
        filename = _hash_df(df)
    target = f"{filename}.{_filetype_extension(filetype)}"

    if filetype == "geoparquet":
        _require_geometry(df, filetype)

    if content_addressed and (existing := _read_path_if_file_exists(root_path, target)) is not None:
        return existing

    match filetype:
        case "csv":
            return _persist_stream(root_path, target, lambda f: _write_csv(df, f), binary=False)
        case "gpkg":
            buffer = io.BytesIO()
            gdf = gpd.GeoDataFrame(df)
            gdf.to_file(buffer, driver="GPKG")
            return _persist_bytes(buffer.getvalue(), root_path, target)
        case "geoparquet":
            buffer = io.BytesIO()
            gdf = gpd.GeoDataFrame(df)
            gdf.to_parquet(buffer, index=False)
            return _persist_bytes(buffer.getvalue(), root_path, target)
        case "parquet":
            buffer = io.BytesIO()
            if has_geometry(df):
                gpd.GeoDataFrame(df).to_parquet(buffer, index=False)
            else:
                df.to_parquet(buffer, index=False)
            return _persist_bytes(buffer.getvalue(), root_path, target)
        case "geojson":
            gdf = gpd.GeoDataFrame(df)
            return _persist_text(gdf.to_json(), root_path, target)
        case "json":
            return _persist_text(df.to_json(), root_path, target)
        case _:
            raise NotImplementedError(f"Unsupported file type: {filetype}")


def _fallback_to_empty(df: AnyDataFrame | SkipSentinel) -> AnyDataFrame:
    """Fallback function to convert SkipSentinel to an empty df."""
    import pandas as pd

    return cast(AnyDataFrame, pd.DataFrame({"empty_event": []})) if isinstance(df, SkipSentinel) else df


@register(tags=["no-cache"])
def persist_df_wrapper(
    df: Annotated[
        AnyDataFrame,
        Field(description="Dataframe to persist"),
        SkippedDependencyFallback(_fallback_to_empty),
    ],
    root_path: Annotated[str, Field(description="Root path to persist text to")],
    filetypes: Annotated[
        list[ResultsFileType] | SkipJsonSchema[None],
        Field(
            description="The output format",
            default=["csv"],
            json_schema_extra={"uniqueItems": True},
        ),
    ] = None,
    filename_prefix: Annotated[
        str | SkipJsonSchema[None],
        AdvancedField(
            description="""\
            Optional filename prefix to persist text to within the `root_path`.
            We will always add a suffix based on the dataframe content hash to avoid duplicates.
            """,
            default=None,
        ),
    ] = None,
    sanitize: Annotated[
        bool,
        AdvancedField(
            description="""\
            Whether to sanitize the dataframe for Arrow compatibility before persisting,
            recommended when including event or observation details
            """,
            default=False,
        ),
    ] = False,
    columns: Annotated[
        list[str] | SkipJsonSchema[None],
        AdvancedField(
            default=None,
            description="Dataframe columns to persist, in this order. Leave empty to persist all columns.",
        ),
    ] = None,
) -> Annotated[list[str], Field(description="A list of paths to persisted data")]:
    """
    Save a DataFrame to disk with optional sanitization for Arrow compatibility.

    Builds on `persist_df` by adding optional data sanitization (for Arrow-based
    formats like Parquet/GeoParquet), multi-filetype output, and a
    `SkippedDependencyFallback`. Filenames are always derived from a hash of the
    (post-sanitization) content, so a target that already exists is returned
    as-is rather than reserialized and rewritten.

    When sanitize=True, complex Python objects (lists, dicts, sets) are converted
    to JSON strings, data types are normalized, and mixed-type columns are handled.

    The sanitization process:
    - Converts bytes to UTF-8 strings
    - Serializes collections (list, dict, set) to JSON strings
    - Infers numeric types and uses pandas nullable Int64 where appropriate
    - Converts mixed-type columns to strings
    - Handles GeoDataFrames by preserving geometry columns

    Args:
        df: DataFrame or GeoDataFrame to save
        root_path: Directory where the file will be saved
        filetypes: A list of output formats - "csv", "gpkg", "geoparquet", or "parquet"
        sanitize: Whether to sanitize data for Arrow compatibility (default: False)
        columns: Columns to persist, in this order (default: all)

    Returns:
        A list of paths to the saved files (one per filetype).

    Example:
        >>> # Save with complex data types
        >>> df = pd.DataFrame({
        ...     "name": ["A", "B"],
        ...     "tags": [["tag1", "tag2"], ["tag3"]],
        ...     "metadata": [{"key": "value"}, {"x": 1}]
        ... })
        >>> path = persist_df_wrapper(
        ...     df=df,
        ...     root_path="/output",
        ...     filetypes=["csv"],
        ...     sanitize=True  # Converts lists/dicts to JSON strings
        ... )
    """
    if not filetypes:
        filetypes = ["csv"]
    df_new = _select_columns(df, columns)
    if sanitize:
        df_new = _sanitize(df_new)

    filehash = _hash_df(df_new)
    filename = f"{filename_prefix}_{filehash}" if filename_prefix else filehash

    paths = [_persist_df(df_new, root_path, filename, filetype, content_addressed=True) for filetype in filetypes]

    return paths


def _hash_grouper_key(composite_filter: CompositeFilter) -> str:
    """Return a 6-char sha256 hash of the JSON-encoded grouper key.

    The CompositeFilter is first reduced to a `{column: value}` dict, e.g.
    `(("patrol_type", "=", "Routine Patrol"),)` -> `{"patrol_type": "Routine Patrol"}`,
    matching the dashboard's `views_json` key encoding so the FE can recompute
    the same hash and match files to views.
    """
    json_key = {cond[0]: cond[2] for cond in composite_filter}
    return hashlib.sha256(json.dumps(json_key, sort_keys=True).encode()).hexdigest()[:6]


def _fallback_to_empty_grouped(
    iterable: "list[tuple[CompositeFilter, AnyDataFrame]] | SkipSentinel",
) -> "list[tuple[CompositeFilter, AnyDataFrame]]":
    """Fallback for skipped upstream dependency: produce an empty keyed iterable."""
    if isinstance(iterable, SkipSentinel):
        return []
    return [(key, _fallback_to_empty(df)) for key, df in iterable]


@register(tags=["no-cache"])
def persist_grouped_dfs_for_results_download(
    grouped_dfs: Annotated[
        list[tuple[CompositeFilter | None, AnyDataFrame]],
        Field(
            description=(
                "A keyed iterable of (group key, dataframe) tuples as produced by `split_groups`. "
                "Each dataframe is persisted to its own file(s) with a 6-char "
                "hash of the associated group key embedded in the filename."
            ),
        ),
        SkippedDependencyFallback(_fallback_to_empty_grouped),
    ],
    root_path: Annotated[str, Field(description="Root path to persist dataframes to")],
    filetypes: Annotated[
        list[ResultsFileType] | SkipJsonSchema[None],
        Field(
            description="The output format",
            default=["csv"],
            json_schema_extra={"uniqueItems": True},
        ),
    ] = None,
    filename_prefix: Annotated[
        str | SkipJsonSchema[None],
        AdvancedField(
            description="""\
            Optional filename to persist text to within the `root_path`.
            If not provided, a filename will be generated based on a hash of the df content.
            """,
            default=None,
        ),
    ] = None,
    sanitize: Annotated[
        bool,
        AdvancedField(
            description="""\
            Whether to sanitize each dataframe for Arrow compatibility before
            persisting, recommended when including event or observation details
            """,
            default=False,
        ),
    ] = False,
) -> Annotated[
    list[str],
    Field(description="A flat list of paths to all persisted group files"),
]:
    """Persist grouped or ungrouped dataframes for FE results-download.

    Delegates to `persist_df_wrapper` per dataframe, prefixing the filename
    with a 6-char sha256 hash of the encoded group key so the FE can match
    files to dashboard views. Final filename layout:

        [<filename_prefix>_]<key_hash>_<df_hash>.<extension>

    Each group's own CompositeFilter is hashed. Groups with a `None` key (e.g.
    the SkippedDependencyFallback sentinel) or an empty dataframe are skipped.

    Inherits `persist_df_wrapper`'s content-addressed naming: a file that already
    exists at the target path is returned as-is rather than rewritten.
    """
    paths: list[str] = []
    for composite_filter, df in grouped_dfs:
        # grouped_df's SkippedDependencyFallback gives empty dfs
        if composite_filter is not None and not df.empty:
            key_hash = _hash_grouper_key(composite_filter)
            prefix_and_group_hash = f"{filename_prefix}_{key_hash}" if filename_prefix else key_hash
            paths.extend(
                persist_df_wrapper(
                    df=df,
                    root_path=root_path,
                    filetypes=filetypes,
                    filename_prefix=prefix_and_group_hash,
                    sanitize=sanitize,
                )
            )

    return paths
