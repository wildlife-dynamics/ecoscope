import numpy as np
import pandas as pd
import pytest

from ecoscope import Trajectory
from ecoscope.analysis.classifier import apply_classification, apply_color_map, classify_percentile


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        data={"value": [1, 2, 3, 4, 5]},
        index=["A", "B", "C", "D", "E"],
    )


@pytest.mark.parametrize(
    "scheme,kwargs,expected",
    [
        ("equal_interval", {"k": 2}, [3, 3, 3, 5, 5]),
        ("quantile", {"k": 2}, [3, 3, 3, 5, 5]),
        (
            "std_mean",
            {"multiples": [-2, -1, 1, 2]},
            [1.4, 4.6, 4.6, 4.6, 6.2],
        ),
        ("max_breaks", {"k": 4}, [2.5, 2.5, 3.5, 4.5, 5.0]),
        ("fisher_jenks", {"k": 5}, [1.0, 2.0, 3.0, 4.0, 5.0]),
    ],
)
def test_classify(sample_df, scheme, kwargs, expected):
    result = apply_classification(sample_df, "value", scheme=scheme, **kwargs)
    pd.testing.assert_index_equal(result.index, sample_df.index)
    assert result["value_classified"].values.tolist() == expected, f"Failed on scheme {scheme}"


def test_classify_with_labels(sample_df):
    result = apply_classification(sample_df, input_column_name="value", labels=["1", "2"], scheme="equal_interval", k=2)
    assert result["value_classified"].values.tolist() == ["1", "1", "1", "2", "2"]


def test_classify_with_labels_prefix_suffix(sample_df):
    result = apply_classification(
        sample_df,
        input_column_name="value",
        labels=["1", "2"],
        label_prefix="_",
        label_suffix="_",
        scheme="equal_interval",
        k=2,
    )
    assert result["value_classified"].values.tolist() == ["_1_", "_1_", "_1_", "_2_", "_2_"]


def test_classify_with_invalid_labels(sample_df):
    with pytest.raises(AssertionError):
        apply_classification(sample_df, input_column_name="value", labels=[0], scheme="std_mean")


def test_classify_with_invalid_scheme(sample_df):
    with pytest.raises(ValueError):
        apply_classification(sample_df, input_column_name="value", scheme="InvalidScheme")


def test_classify_single_value():
    df_with_single_value = pd.DataFrame(
        data={"value": [1]},
        index=["A"],
    )
    result = apply_classification(
        df_with_single_value, input_column_name="value", labels=["first", "second"], scheme="equal_interval", k=6
    )
    assert result["value_classified"].values.tolist() == ["first"]

    result_no_labels = apply_classification(
        df_with_single_value, input_column_name="value", scheme="equal_interval", k=6
    )
    assert result_no_labels["value_classified"].values.tolist() == [1]


def test_apply_classification_no_decimals():
    df = pd.DataFrame(
        data={"value": [1.33, 2.44, 3.55, 4.66, 5.77]},
        index=["A", "B", "C", "D", "E"],
    )
    result = apply_classification(df, input_column_name="value", scheme="equal_interval", k=5, label_decimals=0)
    assert result["value_classified"].values.tolist() == [2, 3, 4, 5, 6]


@pytest.mark.parametrize("cmap", ["viridis", "RdYlGn"])
def test_apply_colormap(sample_df, cmap):
    apply_classification(sample_df, input_column_name="value", scheme="equal_interval")
    apply_color_map(sample_df, "value_classified", cmap, output_column_name="colormap")

    assert len(sample_df["colormap"].unique()) == len(sample_df["value_classified"].unique())


def test_apply_mpl_colormap_loops():
    more_classes_than_colors = pd.DataFrame(
        data={"value": ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]},
        index=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    )
    apply_color_map(more_classes_than_colors, "value", "Accent", output_column_name="colormap")

    assert len(more_classes_than_colors["colormap"].unique()) != len(more_classes_than_colors["value"].unique())


def test_apply_colormap_with_nan():
    df = pd.DataFrame(
        data={"value": [1, 2, 3, 4, np.nan]},
        index=["A", "B", "C", "D", "E"],
    )
    apply_color_map(df, "value", "viridis", output_column_name="colormap")

    assert len(df["colormap"].unique()) == len(df["value"].unique())
    assert df.loc["E"]["colormap"] == (0, 0, 0, 0)


def test_apply_colormap_with_none():
    df = pd.DataFrame(
        data={"value": ["1", "2", "3", "4", None]},
        index=["A", "B", "C", "D", "E"],
    )
    apply_color_map(df, "value", "viridis", output_column_name="colormap")

    assert len(df["colormap"].unique()) == len(df["value"].unique())
    assert df.loc["E"]["colormap"] == (0, 0, 0, 0)


def test_apply_colormap_k2(sample_df):
    apply_classification(sample_df, input_column_name="value", scheme="equal_interval", k=2)
    cmap = "viridis"
    apply_color_map(sample_df, "value_classified", cmap, output_column_name="colormap")

    assert len(sample_df["colormap"].unique()) == len(sample_df["value_classified"].unique())


def test_apply_colormap_user_defined(movebank_relocations):
    trajectory = Trajectory.from_relocations(movebank_relocations)
    apply_classification(trajectory.gdf, "speed_kmhr", output_column_name="speed_bins", k=6, scheme="equal_interval")

    # With len(cmap)==7 we're also testing that the input cmap can be larger than the number of categories
    cmap = [
        "#1a9850",
        "#91cf60",
        "#d9ef8b",
        "#fee08b",
        "#fc8d59",
        "#d73027",
        "#FFFFFF",
    ]

    apply_color_map(trajectory.gdf, "speed_bins", cmap)
    assert len(trajectory.gdf["speed_bins_colormap"].unique()) == len(trajectory.gdf["speed_bins"].unique())


def test_apply_colormap_user_defined_loops(movebank_relocations):
    trajectory = Trajectory.from_relocations(movebank_relocations)
    apply_classification(trajectory.gdf, "speed_kmhr", output_column_name="speed_bins", k=6, scheme="equal_interval")

    # With len(cmap)==7 we're also testing that the input cmap can be larger than the number of categories
    cmap = [
        "#1a9850",
        "#91cf60",
        "#d9ef8b",
        "#fee08b",
    ]

    apply_color_map(trajectory.gdf, "speed_bins", cmap)
    assert len(trajectory.gdf["speed_bins_colormap"].unique()) == len(cmap)


def test_classify_with_ranges(sample_df):
    result = apply_classification(sample_df, input_column_name="value", scheme="equal_interval", label_ranges=True, k=5)
    assert result["value_classified"].values.tolist() == [
        "1.0 - 1.8",
        "1.8 - 2.6",
        "2.6 - 3.4",
        "3.4 - 4.2",
        "4.2 - 5.0",
    ]


def test_apply_colormap_numeric_with_single_value():
    df = pd.DataFrame(
        data={"value": [1, np.nan, np.nan, np.nan, np.nan]},
        index=["A", "B", "C", "D", "E"],
    )
    apply_color_map(df, "value", "viridis", output_column_name="colormap")

    assert len(df["colormap"].unique()) == len(df["value"].unique())
    assert df.loc["A"]["colormap"] != (0, 0, 0, 0)
    assert df.loc["E"]["colormap"] == (0, 0, 0, 0)


def test_apply_colormap_numeric_with_float_range():
    df = pd.DataFrame(
        data={"value": [0.99, 0.3, 0.001, 0.63, np.nan]},
        index=["A", "B", "C", "D", "E"],
    )
    apply_color_map(df, "value", "viridis", output_column_name="colormap")

    assert len(df["colormap"].unique()) == len(df["value"].unique())


@pytest.mark.parametrize(
    "colormap",
    ["viridis", "RdYlGn_r", "Reds", "copper", "twilight", "Set1", "flag", ["#FF0000"]],
    ids=[
        "mpl.viridis",
        "mpl.RdYlGn_r",
        "mpl.Reds",
        "mpl.copper",
        "mpl.twilight",
        "mpl.Set1",
        "mpl.flag",
        "user defined",
    ],
)
def test_apply_colormap_numeric_nan_only(colormap):
    df = pd.DataFrame(
        data={"value": [np.nan, np.nan]},
        index=["A", "B"],
    )
    apply_color_map(df, "value", colormap, output_column_name="colormap")

    assert len(df["colormap"].unique()) == len(df["value"].unique())
    assert df.loc["A"]["colormap"] == (0, 0, 0, 0)
    assert df.loc["B"]["colormap"] == (0, 0, 0, 0)


def test_apply_colormap_dict(sample_df):
    apply_classification(sample_df, input_column_name="value", scheme="equal_interval", k=2)
    cmap = {3.0: "#FF0000", 5.0: "#00FF00"}
    apply_color_map(sample_df, "value_classified", cmap, output_column_name="colormap")

    assert sample_df.loc["A"]["colormap"] == (255, 0, 0, 255)
    assert sample_df.loc["D"]["colormap"] == (0, 255, 0, 255)


def test_apply_colormap_dict_missing_key_gets_nan_color(sample_df):
    apply_classification(sample_df, input_column_name="value", scheme="equal_interval", k=2)
    cmap = {3.0: "#FF0000"}
    apply_color_map(sample_df, "value_classified", cmap, output_column_name="colormap")

    assert sample_df.loc["A"]["colormap"] == (255, 0, 0, 255)
    # Missing values should be treated as NAN ie; transparent
    assert sample_df.loc["D"]["colormap"] == (0, 0, 0, 0)


def test_apply_colormap_dict_value_ordering_independent():
    df = pd.DataFrame({"status": ["ok", "ok", "ok"]})
    apply_color_map(df, "status", cmap={"stop": "#FF0000", "ok": "#00FF00"})
    assert all(v == (0, 255, 0, 255) for v in df["status_colormap"])


@pytest.mark.parametrize(
    "percentile_levels,expected_values",
    [
        ([10, 50, 90], [90, 90, 50, 50, 10]),
        ([90], [90, 90, 90, 90, 90]),
        ([10], [np.nan, np.nan, np.nan, np.nan, 10]),
        ([], [90, 90, 50, 50, 10]),
    ],
)
def test_classify_percentile(sample_df, percentile_levels, expected_values):
    if percentile_levels:
        sample_df["percentile"] = expected_values

    test = classify_percentile(
        sample_df,
        percentile_levels=percentile_levels,
        input_column_name="value",
    )

    pd.testing.assert_frame_equal(test, sample_df)


@pytest.mark.parametrize("scheme", ["equal_interval", "quantile", "natural_breaks", "fisher_jenks", "max_breaks"])
def test_classify_leaves_missing_values_out(scheme):
    values = [1.0, 2.0, 5.0, 8.0, 13.0, 21.0]
    with_gaps = pd.DataFrame({"value": [1.0, np.nan, 2.0, 5.0, None, 8.0, 13.0, 21.0]})
    without = pd.DataFrame({"value": values})

    result = apply_classification(with_gaps, "value", scheme=scheme, k=3, label_ranges=True)
    expected = apply_classification(without, "value", scheme=scheme, k=3, label_ranges=True)

    classes = result["value_classified"]
    assert classes[with_gaps["value"].isna()].isna().all()
    assert classes.dropna().tolist() == expected["value_classified"].tolist()


def test_classify_no_data_label():
    df = pd.DataFrame({"value": [3.0, np.nan, 1.0, 2.0]})
    result = apply_classification(df, "value", scheme="equal_interval", k=2, no_data_label="Unvisited")
    assert result["value_classified"].tolist() == [3.0, "Unvisited", 2.0, 2.0]


def test_classify_all_missing():
    df = pd.DataFrame({"value": [np.nan, np.nan]})
    assert apply_classification(df, "value", no_data_label="Unvisited")["value_classified"].tolist() == [
        "Unvisited",
        "Unvisited",
    ]
    assert apply_classification(df, "value")["value_classified"].isna().all()


def test_classify_single_value_with_missing():
    df = pd.DataFrame({"value": [4.0, np.nan, 4.0]})
    result = apply_classification(df, "value", no_data_label="Unvisited")
    assert result["value_classified"].tolist() == [4.0, "Unvisited", 4.0]


def test_natural_breaks_is_repeatable_and_keeps_random_state():
    # Few distinct values: unseeded k-means gave several different legends for this data.
    df = pd.DataFrame({"value": [50, 60, 70, 80, 90, 100] * 20})
    np.random.seed(123)
    before = np.random.get_state()[1].copy()

    legends = {
        tuple(apply_classification(df.copy(), "value", scheme="natural_breaks", k=5)["value_classified"])
        for _ in range(20)
    }

    assert len(legends) == 1
    assert (np.random.get_state()[1] == before).all()


def test_range_labels_when_the_smallest_value_is_a_break():
    # With fewer distinct values than classes (e.g. patrol counts), the breaks are the values
    # themselves, so the first break is the smallest value; its class is labelled with that
    # value alone instead of failing the label count check.
    df = pd.DataFrame({"value": [1, 1, 2, 3, 4]})
    with pytest.warns(UserWarning, match="Not enough unique values"):
        result = apply_classification(df, "value", scheme="natural_breaks", k=5, label_ranges=True, label_decimals=0)
    assert result["value_classified"].tolist() == ["1", "1", "1 - 2", "2 - 3", "3 - 4"]


@pytest.mark.parametrize("cmap", ["RdYlGn", ["#ff0000", "#ffff00", "#00ff00"]])
def test_apply_colormap_range_labels_in_class_order(cmap):
    # Rows in an order that puts the highest class first: colours still run low to high.
    labels = ["10.0 - 20.0", "1.0 - 2.0", "2.0 - 10.0", "10.0 - 20.0"]
    df = pd.DataFrame({"bins": labels})
    apply_color_map(df, "bins", cmap, output_column_name="colors")

    ordered = pd.DataFrame({"bins": ["1.0 - 2.0", "2.0 - 10.0", "10.0 - 20.0"]})
    apply_color_map(ordered, "bins", cmap, output_column_name="colors")
    expected = dict(zip(ordered["bins"], ordered["colors"]))

    assert [tuple(c) for c in df["colors"]] == [tuple(expected[label]) for label in labels]


def test_apply_colormap_no_data_value():
    df = pd.DataFrame({"bins": ["Unvisited", "1.0 - 2.0", "2.0 - 3.0", None]})
    apply_color_map(
        df,
        "bins",
        ["#ff0000", "#00ff00"],
        output_column_name="colors",
        no_data_value="Unvisited",
        no_data_color="#bdbdbd",
    )
    assert df["colors"].tolist() == [(189, 189, 189, 255), (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 0, 0)]


def test_apply_colormap_no_data_value_defaults_to_transparent():
    df = pd.DataFrame({"bins": ["Unvisited", "1.0 - 2.0"]})
    apply_color_map(df, "bins", "viridis", output_column_name="colors", no_data_value="Unvisited")
    assert df["colors"].iloc[0] == (0, 0, 0, 0)


def test_apply_colormap_categories_keep_first_seen_order():
    df = pd.DataFrame({"value": ["B", "A", "C"]})
    apply_color_map(df, "value", ["#ff0000", "#00ff00", "#0000ff"], output_column_name="colors")
    assert df["colors"].tolist() == [(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)]
