from functools import reduce
from operator import add, floordiv, mod, mul, pow, sub, truediv
from typing import Annotated, Any, Callable, Literal, cast

import numpy as np
from pydantic import Field
from wt_registry import register

from ecoscope.platform.annotations import AnyDataFrame, AnyGeoDataFrame

ColumnName = Annotated[str, Field(description="Column to aggregate")]


@register()
def dataframe_count(
    df: AnyDataFrame,
) -> Annotated[int, Field(description="The number of rows in the DataFrame")]:
    return len(df)


@register()
def dataframe_column_mean(
    df: AnyDataFrame,
    column_name: ColumnName,
) -> Annotated[float, Field(description="The mean of the column")]:
    return df[column_name].mean()


@register()
def dataframe_column_sum(
    df: AnyDataFrame,
    column_name: ColumnName,
) -> Annotated[float, Field(description="The sum of the column")]:
    return df[column_name].sum()


@register()
def dataframe_column_max(
    df: AnyDataFrame,
    column_name: ColumnName,
) -> Annotated[float, Field(description="The max of the column")]:
    return df[column_name].max()


@register()
def dataframe_column_min(
    df: AnyDataFrame,
    column_name: ColumnName,
) -> Annotated[float, Field(description="The min of the column")]:
    return df[column_name].min()


@register()
def dataframe_column_nunique(
    df: AnyDataFrame,
    column_name: ColumnName,
) -> Annotated[int, Field(description="The number of unique values in the column")]:
    return df[column_name].nunique()


@register()
def dataframe_column_first_unique(
    df: AnyDataFrame,
    column_name: ColumnName,
    as_text: Annotated[
        bool,
        Field(description="Return the value as text, e.g. for a title or a file name."),
    ] = False,
) -> Annotated[Any, Field(description="The first non-empty value in the column")]:
    """The first non-empty value of a column.

    Typically used to turn the one value of a grouped table (a subject name, a site,
    a ranch) into a label. Empty cells (None/NaN) are skipped, and a numpy scalar is
    returned as the plain Python value (`2024`, not `np.int64(2024)`). With
    `as_text=True` the value is returned as text.

    Raises:
        ValueError: The table is empty, `column_name` is not one of its columns, or
            the column has no non-empty value.
    """
    if df is None or df.empty:
        raise ValueError(f"Can't read a value from column {column_name!r}: the table is empty")
    if column_name not in df.columns:
        raise ValueError(f"Column {column_name!r} not found")
    values = df[column_name].dropna().unique()
    if len(values) == 0:
        raise ValueError(f"Column {column_name!r} has no non-empty value")
    value = values[0]
    if isinstance(value, np.generic):
        value = value.item()
    return str(value) if as_text else value


@register()
def dataframe_column_percentile(
    df: AnyDataFrame,
    column_name: ColumnName,
    percentile: float,
) -> Annotated[
    int,
    Field(description="The percentile to calculate (e.g., 50 for median, 90 for 90th percentile)."),
]:
    return np.nanpercentile(df[column_name].to_list(), percentile)


operations = {
    "add": add,
    "subtract": sub,
    "multiply": mul,
    "divide": truediv,
    "floor_divide": floordiv,
    "modulo": mod,
    "power": pow,
    "min": min,
    "max": max,
}

Operations = Literal[
    "add",
    "subtract",
    "multiply",
    "divide",
    "floor_divide",
    "modulo",
    "power",
    "min",
    "max",
]


@register()
def apply_arithmetic_operation(
    a: Annotated[float | int, Field(description="The first number")],
    b: Annotated[float | int, Field(description="The second number")],
    operation: Annotated[Operations, Field(description="The arithmetic operation to apply")],
) -> Annotated[float | int, Field(description="The result of the arithmetic operation")]:
    return operations[operation](a, b)  # type: ignore[operator]


# Row-wise versions: the built-in min/max can't compare two columns element by element
# ("The truth value of a Series is ambiguous"), so columns use numpy's.
row_operations = cast(dict[str, Callable[[Any, Any], Any]], {**operations, "min": np.minimum, "max": np.maximum})


@register()
def apply_arithmetic_operation_over_rows(
    df: AnyDataFrame,
    columns: Annotated[
        list[str],
        Field(
            min_length=2,
            description="Two or more columns, combined left to right, e.g. a + b + c.",
        ),
    ],
    output_column: Annotated[str, Field(description="The output column name")],
    operation: Annotated[Operations, Field(description="The arithmetic operation to apply")],
) -> AnyDataFrame:
    """Apply an arithmetic operation across columns, row by row, into `output_column`.

    Columns are combined left to right: for "subtract" `[a, b, c]` gives `(a - b) - c`,
    and "min" / "max" give the row-wise minimum / maximum. Two columns,
    `columns=[a, b]`, give `a <operation> b`.

    Raises:
        ValueError: `columns` has fewer than two columns.
    """
    if len(columns) < 2:
        raise ValueError(f"columns needs at least two columns, got {columns!r}.")
    df[output_column] = reduce(row_operations[operation], (df[name] for name in columns))
    return cast(AnyDataFrame, df)


@register()
def get_night_day_ratio(
    df: AnyGeoDataFrame,
) -> Annotated[float, Field(description="Night/Day ratio")]:
    from astropy.utils import iers  # type: ignore[import-untyped]

    from ecoscope.analysis import astronomy

    # See classify_is_night for rationale on disabling auto-download.
    with iers.conf.set_temp("auto_download", False):
        with iers.conf.set_temp("auto_max_age", None):
            with iers.conf.set_temp("iers_degraded_accuracy", "warn"):
                # get_nightday_ratio now also reports the number of days calculated in terms of
                # sunrise/sunsets. At the task level we report only the ratio for now.
                return astronomy.get_nightday_ratio(df).ratio
