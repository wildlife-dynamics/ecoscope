import logging
from typing import Annotated, Dict, Literal, Union, cast

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema
from wt_registry import register

from ecoscope.analysis.classifier import ColorValue, HexColor
from ecoscope.platform.annotations import AdvancedField, AnyDataFrame

logger = logging.getLogger(__name__)


# Each variant needs its own single-value `scheme` to be a distinct tag in the
# discriminated union; subclasses narrow it, which mypy flags as an incompatible override.
# `scheme` must stay in the dump, or the serialized args (and the schema default) lose their tag.
class SharedArgs(BaseModel):
    scheme: Literal["equal_interval"] = "equal_interval"
    k: int = 5


class QuantileArgs(SharedArgs):
    scheme: Literal["quantile"] = "quantile"  # type: ignore[assignment]


class FisherJenksArgs(SharedArgs):
    scheme: Literal["fisher_jenks"] = "fisher_jenks"  # type: ignore[assignment]


class StdMeanArgs(BaseModel):
    scheme: Literal["std_mean"] = "std_mean"
    multiples: list[int] = [-2, -1, 1, 2]
    anchor: bool = False


class MaxBreaksArgs(SharedArgs):
    scheme: Literal["max_breaks"] = "max_breaks"  # type: ignore[assignment]
    mindiff: float = 0


class NaturalBreaksArgs(SharedArgs):
    scheme: Literal["natural_breaks"] = "natural_breaks"  # type: ignore[assignment]
    initial: int = 10


class LabelOptions(BaseModel):
    label_prefix: str = ""
    label_suffix: str = ""


class CustomLabels(LabelOptions):
    labels: list[str]


class DefaultLabels(LabelOptions):
    label_ranges: bool = False
    label_decimals: int = 1


ClassificationArgs = Annotated[
    Union[
        SharedArgs,
        StdMeanArgs,
        MaxBreaksArgs,
        NaturalBreaksArgs,
        QuantileArgs,
        FisherJenksArgs,
    ],
    Field(discriminator="scheme"),
]


@register()
def apply_classification(
    df: Annotated[
        AnyDataFrame,
        Field(description="The dataframe to classify.", exclude=True),
    ],
    input_column_name: Annotated[str, Field(description="The dataframe column to classify.")],
    output_column_name: Annotated[
        str | SkipJsonSchema[None],
        Field(description="The dataframe column that will contain the classification values."),
    ] = None,
    label_options: Annotated[
        DefaultLabels | CustomLabels,
        AdvancedField(
            default=None,
            description="Optional specification or formatting of classification values.",
        ),
    ] = DefaultLabels(),
    classification_options: Annotated[
        ClassificationArgs,
        Field(description="Classification scheme and its arguments."),
    ] = SharedArgs(),
    no_data_label: Annotated[
        str | SkipJsonSchema[None],
        AdvancedField(
            default=None,
            description="Class for rows with no value, e.g. 'Unvisited' for grid cells nobody patrolled. "
            "Leave empty to leave those rows unclassified.",
        ),
    ] = None,
) -> AnyDataFrame:
    """
    Classifies a dataframe column using specified classification scheme.

    Args:
        dataframe (pd.DatFrame): The input data.
        input_column_name (str): The dataframe column to classify.
        output_column_name (str): The dataframe column that will contain the classification.
            Defaults to "<input_column_name>_classified"
        labels (list[str]): labels of bins, use bin edges if labels==None.
        label_options (DefaultLabels | CustomLabels): Optional specification or formatting of classification values.
        classification_options:
            Classification scheme and its arguments.
            See below:

            Applicable to equal_interval, natural_breaks, quantile, max_breaks & fisher_jenks:
                k (int): The number of classes required

            Applicable only to natural_breaks:
                initial (int): The number of initial solutions generated with different centroids.
                    The best of initial results are returned.

            Applicable only to max_breaks:
                mindiff (float): The minimum difference between class breaks.

            Applicable only to std_mean:
                multiples (numpy.array): The multiples of the standard deviation to add/subtract
                    from the sample mean to define the bins.
                anchor (bool): Anchor upper bound of one class to the sample mean.

            For more information, see https://pysal.org/mapclassify/api.html

        no_data_label (str): Class for rows with no value (NaN or None). They are left out when
            the breaks are worked out. Defaults to None, which leaves them empty.

    Natural breaks is seeded, so the same data always gives the same classes.

    Returns:
        The input dataframe with a classification column appended.
    """
    from ecoscope.analysis.classifier import (
        apply_classification,
    )

    return apply_classification(  # type: ignore[return-value]
        df,
        input_column_name=input_column_name,
        output_column_name=output_column_name,
        **classification_options.model_dump(exclude_none=True),  # type: ignore[union-attr]
        **label_options.model_dump(exclude_none=True),
        no_data_label=no_data_label,
    )


@register()
def apply_color_map(
    df: Annotated[
        AnyDataFrame,
        Field(description="The dataframe to apply the color map to.", exclude=True),
    ],
    input_column_name: Annotated[str, Field(description="The name of the column with categorical values.")],
    colormap: Annotated[
        str | SkipJsonSchema[dict[ColorValue, HexColor]] | SkipJsonSchema[list[HexColor]],
        Field(description="A named matplotlib colormap."),
    ] = "viridis",
    output_column_name: Annotated[
        str | SkipJsonSchema[None],
        Field(description="The dataframe column that will contain the color values."),
    ] = None,
    no_data_value: Annotated[
        str | SkipJsonSchema[None],
        AdvancedField(
            default=None,
            description="A value marking rows with no data, e.g. the classification's no-data label. "
            "It is left out of the colour ramp and gets the no-data colour.",
        ),
    ] = None,
    no_data_color: Annotated[
        str | SkipJsonSchema[None],
        AdvancedField(
            default=None,
            description="Hex colour for the no-data value, e.g. '#bdbdbd'. Leave empty for transparent.",
        ),
    ] = None,
) -> AnyDataFrame:
    """
    Adds a color column to the dataframe based on the categorical values in the specified column.

    Args:
    dataframe (pd.DataFrame): The input dataframe.
    column_name (str): The name of the column with categorical values.
    colormap (str): Either a named mpl.colormap or a list of string hex values.
    output_column_name (str): The dataframe column that will contain the classification.
            Defaults to "<input_column_name>_colormap"
    no_data_value (str): A value marking rows with no data; it gets `no_data_color` and no ramp colour.
    no_data_color (str): Hex colour for `no_data_value`. Defaults to transparent.

    Class labels from `apply_classification` take ramp colours from the lowest class to the highest.

    Returns:
    pd.DataFrame: The dataframe with an additional color column.
    """
    from ecoscope.analysis.classifier import (
        apply_color_map,
    )

    return apply_color_map(  # type: ignore[return-value]
        dataframe=df,
        input_column_name=input_column_name,
        cmap=colormap,
        output_column_name=output_column_name,
        no_data_value=no_data_value,
        no_data_color=no_data_color,
    )


@register()
def color_map_by_frequency(
    df: Annotated[
        AnyDataFrame,
        Field(description="The dataframe whose values are counted.", exclude=True),
    ],
    input_column_name: Annotated[str, Field(description="The name of the column with categorical values.")],
    colormap: Annotated[
        list[HexColor],
        Field(
            description="Hex colors to give out, the first to the most common value. "
            "Repeats from the start if there are more values than colors.",
            min_length=1,
        ),
    ],
) -> dict[ColorValue, HexColor]:
    """
    Builds a {value: color} map where the most common value gets the first color.

    Ties are broken by name, so the same data always gives the same colors, whatever
    the row order. Pass the result as `colormap` to `apply_color_map`. Missing values
    are not counted, so `apply_color_map` leaves them transparent.

    Args:
    df (pd.DataFrame): The input dataframe.
    input_column_name (str): The name of the column with categorical values.
    colormap (list[str]): Hex colors, the first for the most common value.

    Returns:
    dict: Each value in the column mapped to a hex color.
    """
    counts = df[input_column_name].value_counts()
    counts = counts[counts > 0]  # unused categories of a categorical column get no color
    values = sorted(counts.index.tolist(), key=lambda v: (-counts[v], str(v)))
    return {v: colormap[i % len(colormap)] for i, v in enumerate(values)}


@register()
def classify_is_night(
    relocations: Annotated[
        AnyDataFrame,
        Field(description="The dataframe to classify.", exclude=True),
    ],
) -> AnyDataFrame:
    """
    Classifies if segments occur at night in a trajectory dataframe

    Args:
        dataframe (pd.DatFrame): The input data.

    Returns:
        The input dataframe with a `is_night` column appended.
    """
    from astropy.utils import iers  # type: ignore[import-untyped]

    from ecoscope.analysis.astronomy import is_night

    # Don't download IERS Earth Orientation tables.
    # Bundled IERS data is accurate to ~few-ms, well below
    # the minute-scale precision needed here.
    with iers.conf.set_temp("auto_download", False):
        with iers.conf.set_temp("auto_max_age", None):
            with iers.conf.set_temp("iers_degraded_accuracy", "warn"):
                relocations["is_night"] = is_night(relocations.geometry, relocations.fixtime)

    return relocations


@register()
def classify_seasons(
    trajectory: AnyDataFrame,
    season_windows: AnyDataFrame,
) -> AnyDataFrame:
    import pandas as pd

    intervals_list = season_windows.apply(lambda x: pd.Interval(x["start"], x["end"]), axis=1).tolist()

    season_mapping: Dict[pd.Interval, str] = dict(zip(intervals_list, season_windows.season))

    trajectory["season"] = (
        pd.cut(
            trajectory["segment_start"],
            bins=pd.IntervalIndex(list(season_mapping.keys())),
        )
        .map(season_mapping)
        .astype(str)
    )
    return cast(AnyDataFrame, trajectory)
