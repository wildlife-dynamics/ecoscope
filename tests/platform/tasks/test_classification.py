from importlib.resources import files

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest
from pydantic import TypeAdapter, ValidationError
from shapely.geometry import Point
from wt_task import task

from ecoscope.platform.tasks.transformation._classification import (
    ClassificationArgs,
    CustomLabels,
    DefaultLabels,
    FisherJenksArgs,
    MaxBreaksArgs,
    NaturalBreaksArgs,
    QuantileArgs,
    SharedArgs,
    StdMeanArgs,
    apply_classification,
    apply_color_map,
    classify_is_night,
    classify_seasons,
    color_map_by_frequency,
)


@pytest.fixture
def test_df():
    return pd.DataFrame({"column_name": [5, 3, 1, 6, 5, 9]})


def test_color_map():
    df = pd.DataFrame({"column_name": ["A", "B", "A", "C", "B", "C"]})
    result = apply_color_map(df, "column_name", ["#FF0000", "#00FF00", "#0000FF"])

    assert "column_name_colormap" in result.columns

    color_mapping = {
        "A": (255, 0, 0, 255),
        "B": (0, 255, 0, 255),
        "C": (0, 0, 255, 255),
    }
    for _, row in result.iterrows():
        np.testing.assert_array_equal(
            row["column_name_colormap"],
            color_mapping[row["column_name"]],
        )


def test_color_map_by_frequency_most_common_first():
    df = pd.DataFrame({"column_name": ["A", "C", "B", "C", "B", None, "C"]})

    assert color_map_by_frequency(df, "column_name", ["#FF0000", "#00FF00", "#0000FF"]) == {
        "C": "#FF0000",  # 3 rows
        "B": "#00FF00",  # 2 rows
        "A": "#0000FF",  # 1 row
    }


def test_color_map_by_frequency_ties_by_name_whatever_the_row_order():
    colors = ["#FF0000", "#00FF00"]

    assert color_map_by_frequency(pd.DataFrame({"c": ["B", "A"]}), "c", colors) == {"A": "#FF0000", "B": "#00FF00"}
    assert color_map_by_frequency(pd.DataFrame({"c": ["A", "B"]}), "c", colors) == {"A": "#FF0000", "B": "#00FF00"}


def test_color_map_by_frequency_cycles_short_list():
    df = pd.DataFrame({"c": ["A", "A", "A", "B", "B", "C"]})

    assert color_map_by_frequency(df, "c", ["#FF0000", "#00FF00"]) == {"A": "#FF0000", "B": "#00FF00", "C": "#FF0000"}


def test_color_map_by_frequency_skips_unused_categories():
    df = pd.DataFrame({"c": pd.Categorical(["B", "B", "A"], categories=["A", "B", "Z"])})

    assert color_map_by_frequency(df, "c", ["#FF0000", "#00FF00", "#0000FF"]) == {"B": "#FF0000", "A": "#00FF00"}


def test_color_map_by_frequency_validates_colormap():
    df = pd.DataFrame({"c": ["B", "A", "B"]})
    validated = task(color_map_by_frequency).validate()

    assert validated.call(df=df, input_column_name="c", colormap=["#FF0000", "#00FF00"]) == {
        "B": "#FF0000",
        "A": "#00FF00",
    }
    with pytest.raises(ValidationError):
        validated.call(df=df, input_column_name="c", colormap=[])


def test_color_map_by_frequency_into_apply_color_map():
    df = pd.DataFrame({"column_name": ["A", "C", "B", "C", "B", None, "C"]})
    colormap = color_map_by_frequency(df, "column_name", ["#FF0000", "#00FF00", "#0000FF"])
    result = apply_color_map(df, "column_name", colormap)

    colors = dict(zip(result["column_name"], result["column_name_colormap"]))
    assert colors["C"] == (255, 0, 0, 255)
    assert colors["B"] == (0, 255, 0, 255)
    assert colors["A"] == (0, 0, 255, 255)
    assert colors[None] == (0, 0, 0, 0)
    assert list(result["column_name"]) == ["A", "C", "B", "C", "B", None, "C"]  # rows untouched


def test_color_map_from_dict():
    df = pd.DataFrame({"column_name": ["A", "B", "A", "C", "B", "C"]})

    cmap_in = {
        "A": "#FF0000",
        "B": "#00FF00",
        "C": "#0000FF",
    }

    result = apply_color_map(df, "column_name", cmap_in)

    assert "column_name_colormap" in result.columns

    expected_mapping = {
        "A": (255, 0, 0, 255),
        "B": (0, 255, 0, 255),
        "C": (0, 0, 255, 255),
    }
    for _, row in result.iterrows():
        np.testing.assert_array_equal(
            row["column_name_colormap"],
            expected_mapping[row["column_name"]],
        )


@pytest.mark.parametrize(
    "classification_args, label_args",
    [
        (
            SharedArgs(k=3),
            DefaultLabels(label_ranges=True, label_decimals=0),
        ),
        (
            MaxBreaksArgs(k=4, min_diff=20),
            DefaultLabels(label_prefix="_", label_suffix="_"),
        ),
        (
            NaturalBreaksArgs(k=4, initial=3),
            CustomLabels(labels=["One", "Two", "Three", "Four"]),
        ),
        (StdMeanArgs(multiples=[-1, 1], anchor=False), DefaultLabels()),
    ],
)
def test_apply_classification(test_df, classification_args, label_args):
    result = apply_classification(
        df=test_df,
        input_column_name="column_name",
        output_column_name="classified",
        label_options=label_args,
        classification_options=classification_args,
    )

    assert "classified" in result.columns


SCHEMES = {
    "equal_interval": SharedArgs,
    "quantile": QuantileArgs,
    "fisher_jenks": FisherJenksArgs,
    "std_mean": StdMeanArgs,
    "max_breaks": MaxBreaksArgs,
    "natural_breaks": NaturalBreaksArgs,
}


@pytest.mark.parametrize("scheme, args_cls", SCHEMES.items())
def test_classification_args_accept_only_their_own_scheme(scheme, args_cls):
    assert args_cls().scheme == scheme
    assert args_cls(scheme=scheme).scheme == scheme
    for other in SCHEMES.keys() - {scheme}:
        with pytest.raises(ValidationError):
            args_cls(scheme=other)


@pytest.mark.parametrize("scheme, args_cls", SCHEMES.items())
def test_classification_args_union_selects_variant_by_scheme(scheme, args_cls):
    args = TypeAdapter(ClassificationArgs).validate_python({"scheme": scheme})
    assert type(args) is args_cls


@pytest.mark.parametrize("args_cls", SCHEMES.values())
def test_classification_args_round_trip_through_dump(args_cls):
    adapter = TypeAdapter(ClassificationArgs)
    args = args_cls()
    assert adapter.validate_python(args.model_dump()) == args
    assert adapter.validate_json(args.model_dump_json()) == args


@pytest.mark.parametrize("scheme", SCHEMES)
def test_apply_classification_validates_each_scheme(test_df, scheme):
    options = {"scheme": scheme} if scheme == "std_mean" else {"scheme": scheme, "k": 3}
    result = (
        task(apply_classification)
        .validate()
        .call(
            df=test_df,
            input_column_name="column_name",
            output_column_name="classified",
            classification_options=options,
        )
    )

    assert result["classified"].notna().all()


def test_classify_is_night():
    # Two equatorial fixes ~12 hours apart: local noon should be day, local midnight should be night.
    relocations = gpd.GeoDataFrame(
        {
            "fixtime": pd.to_datetime(
                ["2024-06-15T12:00:00+00:00", "2024-06-15T00:00:00+00:00"],
                utc=True,
            ),
            "geometry": [Point(0.0, 0.0), Point(0.0, 0.0)],
        },
        crs=4326,
    )

    result = classify_is_night(relocations)

    assert "is_night" in result.columns
    assert result["is_night"].tolist() == [False, True]


def test_classify_seasons():
    example_traj_df_path = (
        files("ecoscope.platform.tasks.preprocessing") / "relocations-to-trajectory.example-return.parquet"
    )
    trajectory = gpd.read_parquet(example_traj_df_path)

    example_season_df_path = files("ecoscope.platform.tasks.io") / "determine-season-windows.example-return.parquet"
    season_windows = pd.read_parquet(example_season_df_path)

    result = classify_seasons(trajectory, season_windows)

    assert "season" in result.columns


def test_apply_classification_no_data_label():
    df = pd.DataFrame({"value": [1.0, np.nan, 2.0, 3.0, 4.0]})
    result = apply_classification(
        df,
        input_column_name="value",
        output_column_name="bins",
        label_options=DefaultLabels(label_ranges=True, label_decimals=0),
        classification_options=SharedArgs(k=2),
        no_data_label="Unvisited",
    )
    assert result["bins"].tolist() == ["1 - 2", "Unvisited", "1 - 2", "2 - 4", "2 - 4"]


def test_apply_classification_then_color_map_no_data():
    df = pd.DataFrame({"value": [4.0, np.nan, 1.0, 2.0, 3.0]})
    classified = apply_classification(
        df,
        input_column_name="value",
        output_column_name="bins",
        label_options=DefaultLabels(label_ranges=True, label_decimals=0),
        classification_options=SharedArgs(k=2),
        no_data_label="Unvisited",
    )
    result = apply_color_map(
        classified,
        input_column_name="bins",
        colormap=["#ff0000", "#00ff00"],
        output_column_name="colors",
        no_data_value="Unvisited",
        no_data_color="#bdbdbd",
    )
    by_bin = dict(zip(result["bins"], result["colors"]))
    assert by_bin == {"1 - 2": (255, 0, 0, 255), "2 - 4": (0, 255, 0, 255), "Unvisited": (189, 189, 189, 255)}
