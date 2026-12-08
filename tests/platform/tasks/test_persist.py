import csv
import io
import tracemalloc
from pathlib import Path
from unittest import mock

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from shapely.geometry import Point

from ecoscope.platform.tasks.io import persist_df, persist_df_wrapper
from ecoscope.platform.tasks.io._persist import _hash_df, _neutralize_csv_formulas


def test_persist_df_auto_filename_hashable(tmp_path):
    """Test automatic filename generation with hashable data."""
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    root_path = str(tmp_path / "test")

    # Should generate a filename automatically
    dst = persist_df(df, root_path, None, "csv")

    # Verify file was created and contains correct data
    df_read = pd.read_csv(dst, index_col=0)
    pd.testing.assert_frame_equal(df_read, df)

    # Verify same dataframe generates same filename (deterministic)
    dst2 = persist_df(df, root_path, None, "csv")
    assert dst == dst2


def test_persist_df_auto_filename_unhashable(tmp_path):
    """Test automatic filename generation with unhashable data (fallback path)."""
    # Create a dataframe with unhashable types (e.g., lists)
    df = pd.DataFrame({"A": [[1, 2], [3, 4]], "B": [[5, 6], [7, 8]]})
    root_path = str(tmp_path / "test")

    # Should generate a filename using the fallback method
    dst = persist_df(df, root_path, None, "csv")

    # Verify file was created
    df_read = pd.read_csv(dst, index_col=0)
    # Note: lists are stored as strings in CSV, so we can't directly compare
    assert len(df_read) == len(df)

    # Verify same dataframe generates same filename (deterministic)
    dst2 = persist_df(df, root_path, None, "csv")
    assert dst == dst2


def test_persist_df_auto_filename_different_data(tmp_path):
    """Test that different dataframes generate different filenames."""
    df1 = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    df2 = pd.DataFrame({"A": [7, 8, 9], "B": [10, 11, 12]})
    root_path = str(tmp_path / "test")

    dst1 = persist_df(df1, root_path, None, "csv")
    dst2 = persist_df(df2, root_path, None, "csv")

    # Different data should generate different filenames
    assert dst1 != dst2


def test_persist_df_csv(tmp_path):
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    root_path = str(tmp_path / "test")
    filename = "data"
    dst = persist_df(df, root_path, filename, "csv")
    df_read = pd.read_csv(dst, index_col=0)
    pd.testing.assert_frame_equal(df_read, df)


def test_persist_df_gpkg(tmp_path):
    df = pd.DataFrame(
        {
            "A": [1, 2, 3],
            "B": [4, 5, 6],
            "geometry": [
                Point(0, 0),
                Point(1, 1),
                Point(2, 2),
            ],
        }
    )
    root_path = str(tmp_path / "test")
    filename = "data"
    dst = persist_df(df, root_path, filename, "gpkg")

    gdf_read = gpd.read_file(dst)
    pd.testing.assert_frame_equal(gdf_read, gpd.GeoDataFrame(df))


def test_persist_df_parquet(tmp_path):
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    root_path = str(tmp_path / "test")
    dst = persist_df(df, root_path, "data", "parquet")
    assert dst.endswith(".parquet")
    df_read = pd.read_parquet(dst)
    pd.testing.assert_frame_equal(df_read, df)


def test_persist_df_parquet_with_geometry(tmp_path):
    gdf = gpd.GeoDataFrame(
        {"A": [1, 2, 3], "geometry": [Point(0, 0), Point(1, 1), Point(2, 2)]},
    )
    root_path = str(tmp_path / "test")
    dst = persist_df(gdf, root_path, "geo", "parquet")
    assert dst.endswith(".parquet")
    gdf_read = gpd.read_parquet(dst)
    pd.testing.assert_frame_equal(gdf_read, gdf)


def test_persist_df_json(tmp_path):
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    root_path = str(tmp_path / "test")
    dst = persist_df(df, root_path, "data", "json")
    assert dst.endswith(".json")
    df_read = pd.read_json(dst)
    pd.testing.assert_frame_equal(df_read, df)


def test_persist_df_geojson(tmp_path):
    gdf = gpd.GeoDataFrame(
        {"A": [1, 2, 3], "geometry": [Point(0, 0), Point(1, 1), Point(2, 2)]},
    )
    root_path = str(tmp_path / "test")
    dst = persist_df(gdf, root_path, "geo", "geojson")
    assert dst.endswith(".geojson")
    gdf_read = gpd.read_file(dst)
    pd.testing.assert_frame_equal(gdf_read[["A", "geometry"]], gdf, check_dtype=False)


# ---------------------------------------------------------------------------
# Skip-if-exists for content-addressed filenames.
#
# The production failure these pin: within one workflow run two tasks produce
# byte-identical output, so they derive the same content hash and the second
# write overwrites the first. On a gs:// root that overwrite fails outright,
# because replacing an object needs a delete permission the workflow service
# account does not have.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filetype", ["csv", "gpkg", "parquet", "geoparquet"])
def test_persist_df_auto_filename_skips_rewrite(tmp_path, filetype):
    gdf = gpd.GeoDataFrame(
        {"A": [1, 2, 3], "geometry": [Point(0, 0), Point(1, 1), Point(2, 2)]},
    )
    root_path = str(tmp_path / "test")

    dst = persist_df(gdf, root_path, None, filetype)
    Path(dst).write_bytes(b"sentinel")

    assert persist_df(gdf, root_path, None, filetype) == dst
    assert Path(dst).read_bytes() == b"sentinel", "existing target must not be rewritten"


def test_persist_df_auto_filename_skips_serialization(tmp_path):
    """Not just the write -- the encode is skipped too."""
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    root_path = str(tmp_path / "test")

    dst = persist_df(df, root_path, None, "csv")

    with mock.patch.object(pd.DataFrame, "to_csv", side_effect=AssertionError("should not serialize")):
        assert persist_df(df, root_path, None, "csv") == dst


def test_persist_df_explicit_filename_still_overwrites(tmp_path):
    """A caller-supplied name does not determine its content, so it must not skip."""
    root_path = str(tmp_path / "test")
    persist_df(pd.DataFrame({"A": [1]}), root_path, "data", "csv")
    dst = persist_df(pd.DataFrame({"A": [2]}), root_path, "data", "csv")

    assert pd.read_csv(dst, index_col=0)["A"].tolist() == [2]


@pytest.mark.parametrize(
    ("filetype", "extension"),
    [
        ("csv", ".csv"),
        ("gpkg", ".gpkg"),
        ("geoparquet", ".parquet"),
        ("parquet", ".parquet"),
        ("geojson", ".geojson"),
        ("json", ".json"),
    ],
)
def test_persist_df_extension_per_filetype(tmp_path, filetype, extension):
    gdf = gpd.GeoDataFrame({"A": [1], "geometry": [Point(0, 0)]})
    dst = persist_df(gdf, str(tmp_path / "test"), "data", filetype)

    assert dst.endswith(extension)


def test_persist_df_unsupported_filetype_raises(tmp_path):
    # Raised while resolving the extension, i.e. before any serialization.
    with pytest.raises(NotImplementedError, match="Unsupported file type"):
        persist_df(pd.DataFrame({"A": [1]}), str(tmp_path / "test"), "data", "xlsx")


def test_persist_df_hash_covers_column_labels(tmp_path):
    """Regression: `hash_pandas_object` hashes only values, never column labels.

    With column-mapping tasks upstream of persist, a rename used to yield the
    same filename for different content -- and under skip the second frame would
    silently serve the first's file.
    """
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    root_path = str(tmp_path / "test")

    assert persist_df(df, root_path, None, "csv") != persist_df(df.rename(columns={"A": "Z"}), root_path, None, "csv")


def test_persist_df_hash_covers_all_rows_for_unhashable_frames(tmp_path):
    """Regression: the fallback used to hash only shape + `head(5)`.

    Object columns holding lists/dicts (grouped event exports) take that path, so
    two frames agreeing on shape and first rows collided.
    """
    root_path = str(tmp_path / "test")
    rows = [{"k": i} for i in range(30)]
    a = pd.DataFrame({"details": rows})
    b = pd.DataFrame({"details": [*rows[:25], {"k": 999}, *rows[26:]]})

    assert a.shape == b.shape
    assert a.head(5).to_dict() == b.head(5).to_dict(), "must differ only past the old sample window"
    assert persist_df(a, root_path, None, "csv") != persist_df(b, root_path, None, "csv")


def test_persist_df_hash_distinguishes_int_from_str_in_mixed_column(tmp_path):
    """The unhashable fallback coerces with `repr`, not `str`.

    `str` would render 1 and "1" identically, collapsing two different frames
    onto one filename.
    """
    root_path = str(tmp_path / "test")
    a = pd.DataFrame({"x": [["l"], 1, "z"]})
    b = pd.DataFrame({"x": [["l"], "1", "z"]})

    assert persist_df(a, root_path, None, "csv") != persist_df(b, root_path, None, "csv")


def test_hash_df_raises_clearly_when_values_are_neither_hashable_nor_reprable():
    """The fallback's own `repr` can fail; the error must name the column.

    There is no honest name to write under in that case -- a type-derived
    placeholder collides across distinct values and an `id`-derived one changes
    per process, either of which would make skip-if-exists serve wrong bytes --
    so `_hash_df` raises rather than inventing a hash. Object-dtype hashing is
    forced to fail here so the test pins our wrapping, not pandas' internals.
    """

    class Unreprable:
        def __repr__(self):
            raise RuntimeError("boom")

    df = pd.DataFrame({"bad": [Unreprable()]})
    real = pd.util.hash_pandas_object

    def failing_on_object_dtype(obj, **kwargs):
        dtypes = obj.dtypes if isinstance(obj, pd.DataFrame) else [obj.dtype]
        if any(dtype == object for dtype in dtypes):
            raise TypeError("unhashable type")
        return real(obj, **kwargs)

    with mock.patch.object(pd.util, "hash_pandas_object", failing_on_object_dtype):
        with pytest.raises(TypeError, match="cannot content-hash column 'bad'"):
            _hash_df(df)


def test_hash_df_hot_path_avoids_the_per_column_fallback(tmp_path):
    """Ordinary frames must take the single whole-frame hash.

    The fallback feeds sha256 one array per column instead of one for the frame;
    that is affordable only because ordinary frames never reach it.
    """
    df = pd.DataFrame({"s": ["a", "b"], "i": [1, 2], "f": [1.5, 2.5]})
    real = pd.util.hash_pandas_object
    calls = []

    def counting(obj, **kwargs):
        calls.append(obj)
        return real(obj, **kwargs)

    with mock.patch.object(pd.util, "hash_pandas_object", counting):
        _hash_df(df)

    assert len(calls) == 1


def test_persist_df_wrapper_auto_filename_skips_rewrite(tmp_path):
    df = pd.DataFrame({"A": [1, 2, 3]})
    root_path = str(tmp_path / "test")

    (dst,) = persist_df_wrapper(df=df, root_path=root_path, filetypes=["csv"])
    Path(dst).write_bytes(b"sentinel")

    assert persist_df_wrapper(df=df, root_path=root_path, filetypes=["csv"]) == [dst]
    assert Path(dst).read_bytes() == b"sentinel"


def test_persist_df_wrapper_sanitize_changes_the_filename(tmp_path):
    """Regression: the hash was taken of `df` while `df_new` was written.

    `sanitize=True` and `sanitize=False` therefore shared a name for different
    bytes, so under skip one would serve the other's file.
    """
    df = pd.DataFrame({"tags": [["a", "b"], ["c"]]})
    root_path = str(tmp_path / "test")

    plain = persist_df_wrapper(df=df, root_path=root_path, filetypes=["csv"], sanitize=False)
    sanitized = persist_df_wrapper(df=df, root_path=root_path, filetypes=["csv"], sanitize=True)

    assert plain != sanitized


def test_persist_df_geoparquet_without_geometry_raises(tmp_path):
    """geopandas does not raise here -- it writes `primary_column: null` metadata
    that only a later `gpd.read_parquet` rejects. `_require_geometry` makes it loud.
    """
    with pytest.raises(ValueError, match="requires at least one geometry column"):
        persist_df(pd.DataFrame({"A": [1]}), str(tmp_path / "test"), None, "geoparquet")


@pytest.mark.parametrize("filetypes", [["parquet", "geoparquet"], ["geoparquet", "parquet"]])
def test_persist_df_wrapper_geoparquet_without_geometry_raises_either_order(tmp_path, filetypes):
    """`parquet` and `geoparquet` share `<hash>.parquet`.

    Without the guard, list order decided the outcome: parquet-first wrote a clean
    plain parquet and the geoparquet encode was skipped, geoparquet-first wrote the
    unreadable one and the plain encode was skipped -- same returned path, different
    content. The guard rejects the frame the same way whichever order it arrives in.
    """
    with pytest.raises(ValueError, match="requires at least one geometry column"):
        persist_df_wrapper(df=pd.DataFrame({"A": [1]}), root_path=str(tmp_path / "test"), filetypes=filetypes)


def test_persist_df_geoparquet_guard_runs_before_the_skip(tmp_path):
    """The guard must precede the skip probe, or an existing `<hash>.parquet` left
    by the `parquet` branch would let a geometry-less geoparquet call return it.
    """
    df = pd.DataFrame({"A": [1]})
    root_path = str(tmp_path / "test")

    plain = persist_df(df, root_path, None, "parquet")
    assert Path(plain).exists(), "the shared target must already be on disk"

    with pytest.raises(ValueError, match="requires at least one geometry column"):
        persist_df(df, root_path, None, "geoparquet")


def test_persist_df_geoparquet_with_geometry_still_writes(tmp_path):
    gdf = gpd.GeoDataFrame({"A": [1], "geometry": [Point(0, 0)]})
    dst = persist_df(gdf, str(tmp_path / "test"), None, "geoparquet")

    assert dst.endswith(".parquet")
    assert len(gpd.read_parquet(dst)) == 1


def test_persist_df_wrapper_sanitize_preserves_geodataframe(tmp_path):
    """The sanitize branch splits geometry off, sanitizes the attributes and
    reattaches -- the round trip must come back a GeoDataFrame with its CRS."""
    gdf = gpd.GeoDataFrame(
        {
            "name": ["A", "B"],
            "tags": [["x", "y"], ["z"]],
            "geometry": [Point(0, 0), Point(1, 1)],
        },
        crs="EPSG:4326",
    )

    dst = persist_df_wrapper(df=gdf, root_path=str(tmp_path / "test"), filetypes=["geoparquet"], sanitize=True)[0]

    written = gpd.read_parquet(dst)
    assert written.crs == gdf.crs
    assert len(written) == 2
    assert written["tags"].iloc[0] == '["x", "y"]'
    assert written["geometry"].iloc[1].equals(Point(1, 1))


def test_persist_df_wrapper_sanitize_geodataframe_with_repeat_index(tmp_path):
    """Regression: geometry was reattached with `attrs.join(df[[geom_name]])`.

    `.join` aligns on the index, so a frame carrying a non-unique index (as
    grouped/exploded frames routinely do) got a cartesian expansion and we
    persisted more rows than we were handed, with geometry paired to the
    wrong attributes.
    """
    gdf = gpd.GeoDataFrame(
        {
            "name": ["A", "B", "C"],
            "tags": [["x", "y"], ["z"], []],
            "geometry": [Point(0, 0), Point(1, 1), Point(2, 2)],
        },
        index=[0, 0, 1],
        crs="EPSG:4326",
    )

    dst = persist_df_wrapper(df=gdf, root_path=str(tmp_path / "test"), filetypes=["geoparquet"], sanitize=True)[0]

    written = gpd.read_parquet(dst)
    assert written.crs == gdf.crs
    assert len(written) == 3
    assert list(written["name"]) == ["A", "B", "C"]
    # Each row keeps the geometry it came in with
    assert [g.equals(e) for g, e in zip(written["geometry"], gdf["geometry"])] == [True] * 3


def test_hash_df_filenames_are_pinned():
    """Content-addressed persist filenames must not drift unintentionally.

    `_hash_df` now truncates `codecs.digest_dataframe`, which is shared with the
    step cache; widening or reordering what that digest covers renames every
    content-addressed result file. That is a decision, so pin it: update these
    literals deliberately, and only together with the reason.
    """
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    gdf = gpd.GeoDataFrame({"a": [1]}, geometry=[Point(0, 0)], crs="EPSG:4326")

    assert _hash_df(df) == "e772360"
    assert _hash_df(gdf) == "8d3f525"


def test_hash_df_stays_seven_characters():
    """The truncation is a filename property, not a content-identity one.

    `digest_dataframe` is a full sha256 because the cache keys on it; the name
    keeps the width it has always had.
    """
    from ecoscope.platform.codecs import digest_dataframe

    df = pd.DataFrame({"a": [1]})
    assert len(_hash_df(df)) == 7
    assert digest_dataframe(df).startswith(_hash_df(df))
    assert len(digest_dataframe(df)) == 64


def test_persist_tasks_agree_on_one_frame_hash(tmp_path):
    """`persist_df` and `persist_geoarrow_for_pydeck` name the same gdf alike.

    Only the `geoarrow_` prefix tells the two encodings apart, so they have to
    be hashing the same thing for that to mean anything.
    """
    from ecoscope.platform.tasks.results._map_utils import (
        GEOARROW_FILENAME_PREFIX,
        persist_geoarrow_for_pydeck,
    )

    gdf = gpd.GeoDataFrame({"a": [1, 2]}, geometry=[Point(0, 0), Point(1, 1)], crs="EPSG:4326")
    root_path = str(tmp_path / "test")

    plain = Path(persist_df(gdf, root_path, None, "geoparquet")).name
    geoarrow = Path(persist_geoarrow_for_pydeck(gdf, root_path)).name

    assert plain == f"{_hash_df(gdf)}.parquet"
    assert geoarrow == f"{GEOARROW_FILENAME_PREFIX}{_hash_df(gdf)}.parquet"


@pytest.mark.parametrize(
    "task",
    [
        "persist_text",
        "persist_json",
        "persist_df",
        "persist_df_wrapper",
        "persist_grouped_dfs_for_results_download",
    ],
)
def test_persist_tasks_are_tagged_no_cache(task):
    """Their return is a path; a cache hit would skip the write that makes it true.

    A misspelled tag is dropped silently by the compiler, so assert the exact
    string rather than trusting the decorator was written correctly.
    """
    from wt_registry import get_registry

    import ecoscope.platform.tasks  # noqa: F401  # populates the registry

    entry = get_registry()[f"ecoscope.platform.tasks.io._persist.{task}"]
    assert "no-cache" in entry.metadata.tags


@pytest.mark.parametrize("payload", ["=7*7", "+1+1", "-1+1", "@SUM(1+9)", "\t=1", "\r=1"])
def test_persist_df_csv_neutralizes_formulas(tmp_path, payload):
    """Finding 2130332: formula-like strings must not be live formulas in the CSV."""
    df = pd.DataFrame({f"{payload}col": [payload], "n": [-5]}, index=pd.Index([payload], name=f"{payload}idx"))
    dst = persist_df(df, str(tmp_path / "test"), "out", "csv")

    df_read = pd.read_csv(dst, index_col=0, keep_default_na=False)
    assert df_read.index.name == f"'{payload}idx"
    assert df_read.index[0] == f"'{payload}"
    assert list(df_read.columns) == [f"'{payload}col", "n"]
    assert df_read.iloc[0, 0] == f"'{payload}"
    # Numeric columns are untouched, negative or not.
    assert df_read["n"].iloc[0] == -5


def test_persist_df_csv_quotes_every_field(tmp_path):
    df = pd.DataFrame({"title": ['say "hi"', "plain"], "n": [1, 2]})
    dst = persist_df(df, str(tmp_path / "test"), "out", "csv")

    lines = Path(dst).read_text().splitlines()
    assert lines[0] == '"","title","n"'
    assert lines[1] == '"0","say ""hi""","1"'


def test_persist_df_csv_leaves_safe_strings_and_input_alone(tmp_path):
    df = pd.DataFrame({"title": ["Elephant sighting", "a=b", None], "cat": pd.Categorical(["=x", "y", "y"])})
    original = df.copy()
    dst = persist_df(df, str(tmp_path / "test"), "out", "csv")

    df_read = pd.read_csv(dst, index_col=0)
    assert df_read["title"].iloc[0] == "Elephant sighting"
    assert df_read["title"].iloc[1] == "a=b"
    assert pd.isna(df_read["title"].iloc[2])
    assert list(df_read["cat"]) == ["'=x", "y", "y"]
    pd.testing.assert_frame_equal(df, original)


@pytest.fixture
def abc_df():
    return pd.DataFrame({"A": [1, 2], "B": ["x", "y"], "C": [0.1, 0.2]})


def test_persist_df_columns_selects_and_orders(tmp_path, abc_df):
    dst = persist_df(abc_df, str(tmp_path), None, "parquet", columns=["C", "A"])
    assert list(pd.read_parquet(dst).columns) == ["C", "A"]


@pytest.mark.parametrize("columns", [None, []])
def test_persist_df_columns_none_and_empty_keep_all(tmp_path, abc_df, columns):
    dst = persist_df(abc_df, str(tmp_path), None, "parquet", columns=columns)
    assert list(pd.read_parquet(dst).columns) == ["A", "B", "C"]


def test_persist_df_columns_unknown_raises(tmp_path, abc_df):
    with pytest.raises(ValueError, match=r"columns not found in dataframe: \['nope', 'nada'\]"):
        persist_df(abc_df, str(tmp_path), None, "parquet", columns=["A", "nope", "nada"])


def test_persist_df_columns_duplicate_raises(tmp_path, abc_df):
    with pytest.raises(ValueError, match="duplicate"):
        persist_df(abc_df, str(tmp_path), None, "parquet", columns=["A", "A"])


def test_persist_df_columns_change_content_hash(tmp_path, abc_df):
    root = str(tmp_path)
    paths = {
        persist_df(abc_df, root, None, "parquet"),
        persist_df(abc_df, root, None, "parquet", columns=["A"]),
        persist_df(abc_df, root, None, "parquet", columns=["B", "A"]),
        persist_df(abc_df, root, None, "parquet", columns=["A", "B"]),
    }
    assert len(paths) == 4


def test_persist_df_columns_drops_geometry_when_not_selected(tmp_path):
    gdf = gpd.GeoDataFrame({"name": ["a"], "n": [1]}, geometry=[Point(0, 0)], crs="EPSG:4326")
    dst = persist_df(gdf, str(tmp_path), None, "parquet", columns=["name", "n"])
    schema = pq.read_schema(dst)
    assert schema.names == ["name", "n"]
    assert b"geo" not in (schema.metadata or {})


def test_persist_df_sanitize_stringifies_nested_and_mixed(tmp_path):
    df = pd.DataFrame({"details": [{"k": "v"}, {"x": 1}], "mixed": ["a", 1]})
    dst = persist_df(df, str(tmp_path), None, "parquet", sanitize=True)
    out = pd.read_parquet(dst)
    assert out["details"].tolist() == ['{"k": "v"}', '{"x": 1}']
    assert out["mixed"].tolist() == ["a", "1"]


def test_persist_df_wrapper_columns(tmp_path, abc_df):
    (dst,) = persist_df_wrapper(df=abc_df, root_path=str(tmp_path), filetypes=["parquet"], columns=["B"])
    assert list(pd.read_parquet(dst).columns) == ["B"]


def _legacy_csv_bytes(df):
    buf = io.StringIO()
    _neutralize_csv_formulas(df).to_csv(buf, quoting=csv.QUOTE_ALL)
    return buf.getvalue().encode("utf-8")


def _midnight_chunk_frame():
    # 50 columns -> pandas writes CSV in 2_000-row chunks and formats dates per chunk.
    n = 6_000
    rng = np.random.default_rng(0)
    data: dict = {f"n{i}": rng.integers(0, 100, n) for i in range(43)}
    stamps = pd.date_range("2020-01-01", periods=n, freq="D")
    data["when"] = stamps.where(np.arange(n) < 2_000, stamps + pd.Timedelta(hours=5))
    days = pd.to_timedelta(np.arange(n), unit="D")
    data["span"] = days.where(np.arange(n) < 2_000, days + pd.Timedelta(minutes=7))
    formulas = np.array(["=1+1", "-x", "@A", "plain", "é ü"], dtype=object)
    data["text"] = formulas[np.arange(n) % 5]
    data["text"][1_999:2_002] = ["=SUM(A1)", "+1", "\tx"]
    data["cat"] = pd.Categorical(np.where(np.arange(n) % 2, "=cat", "dog"))
    data["missing"] = np.where(np.arange(n) % 3 == 0, None, "v").astype(object)
    data["nan"] = np.where(np.arange(n) % 4 == 0, np.nan, 1.5)
    data["=lbl"] = np.arange(n)
    df = pd.DataFrame(data)
    df.index.name = "+idx"
    assert len(df.columns) == 50
    return df


def _geo_frame():
    return gpd.GeoDataFrame({"name": ["=a", "b"]}, geometry=[Point(0, 0), Point(1, 1)], crs="EPSG:4326")


def _multiindex_frame():
    idx = pd.MultiIndex.from_tuples([("=a", 1), ("b", 2)], names=["k", "-n"])
    return pd.DataFrame({"v": [1, 2]}, index=idx)


def _multiindex_midnight_chunk_frame():
    # Midnight-only datetimes in the first 2_000-row chunk; pandas formats the level as a whole.
    n = 6_000
    stamps = pd.date_range("2020-01-01", periods=n, freq="D")
    stamps = stamps.where(np.arange(n) < 2_000, stamps + pd.Timedelta(hours=5))
    idx = pd.MultiIndex.from_arrays([stamps, np.arange(n)], names=["when", "-n"])
    return pd.DataFrame({f"n{i}": np.arange(n) for i in range(50)}, index=idx)


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(_midnight_chunk_frame, id="midnight-chunk"),
        pytest.param(_geo_frame, id="geo"),
        pytest.param(_multiindex_frame, id="multiindex"),
        pytest.param(_multiindex_midnight_chunk_frame, id="multiindex-midnight-chunk"),
        pytest.param(lambda: pd.DataFrame({"a": []}), id="empty"),
        pytest.param(lambda: pd.DataFrame({"a": np.arange(200_000)}), id="exact-chunk"),
    ],
)
def test_persist_df_csv_bytes_match_unchunked_encoding(tmp_path, make):
    df = make()
    dst = persist_df(df, str(tmp_path), "out", "csv")
    assert Path(dst).read_bytes() == _legacy_csv_bytes(df)


def test_persist_df_csv_streams_without_whole_text(tmp_path):
    n = 100_000
    df = pd.DataFrame({f"s{i}": [f"value-{i}-{j}" for j in range(n)] for i in range(10)})
    tracemalloc.start()
    try:
        persist_df(df, str(tmp_path), "big", "csv")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 0.5 * df.memory_usage(deep=True).sum()


def _plain_frame():
    return pd.DataFrame({"a": [1, 2, 3], "b": ["x", "=y", None]})


def _buffered_parquet(df, filetype):
    buf = io.BytesIO()
    if filetype == "geoparquet" or isinstance(df, gpd.GeoDataFrame):
        gpd.GeoDataFrame(df).to_parquet(buf, index=False)
    else:
        df.to_parquet(buf, index=False)
    return buf.getvalue()


@pytest.mark.parametrize(
    "make, filetype",
    [(_plain_frame, "parquet"), (_geo_frame, "parquet"), (_geo_frame, "geoparquet")],
)
def test_persist_df_parquet_bytes_match_buffered_encoding(tmp_path, make, filetype):
    df = make()
    dst = persist_df(df, str(tmp_path), "out", filetype)
    assert Path(dst).read_bytes() == _buffered_parquet(df, filetype)


@pytest.mark.parametrize("make", [_plain_frame, _geo_frame])
def test_persist_df_parquet_does_not_buffer(tmp_path, make):
    df = make()
    with mock.patch("ecoscope.platform.tasks.io._persist.io.BytesIO", side_effect=AssertionError("buffered")):
        dst = persist_df(df, str(tmp_path), "out", "parquet")
    assert pq.read_table(dst).num_rows == len(df)
