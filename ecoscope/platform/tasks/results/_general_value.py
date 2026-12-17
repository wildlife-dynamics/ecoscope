from typing import Annotated

import pandas as pd
from pydantic import Field
from wt_registry import register

from ecoscope.platform.annotations import DataFrame, JsonSerializableDataFrameModel
from ecoscope.platform.tasks.config.set_chart import _one_of
from ecoscope.platform.tasks.results._general_chart import _STATISTIC_TITLES, Statistic
from ecoscope.platform.tasks.transformation._unit import Quantity

_STATISTICS: tuple[Statistic, ...] = ("count", "sum", "mean", "min", "max", "median", "nunique")


def _unique_count(values: pd.Series) -> int:
    try:
        return values.nunique()
    except TypeError:  # lists and dicts are not hashable
        return values.dropna().map(str).nunique()


@register()
def summarize_general_value(
    dataframe: DataFrame[JsonSerializableDataFrameModel],
    statistic: Annotated[
        Statistic,
        Field(
            default="count",
            title="Statistic",
            description=(
                "How the table becomes one number. Count is its number of rows; the others summarize the Column."
            ),
            json_schema_extra=_one_of(*((s, _STATISTIC_TITLES[s]) for s in _STATISTICS)),
        ),
    ] = "count",
    decimal_places: Annotated[
        int,
        Field(
            default=0,
            ge=0,
            title="Decimals",
            description="The number of digits after the decimal point. Counts are always whole numbers.",
        ),
    ] = 0,
    unit: Annotated[
        str,
        Field(
            default="",
            title="Unit",
            description="Optional. Text shown after the number. The number itself is not converted.",
        ),
    ] = "",
) -> Annotated[Quantity | None, Field(description="The value to display, or None if there is none.")]:
    """
    Summarizes a table as one number: its row count, or a chosen statistic of its value column.

    The dataframe holds the column bound to the `value` slot, if one is chosen. An empty table
    counts zero; the number statistics of a column without values are None.

    Args:
    dataframe (pd.DataFrame): The input dataframe.
    statistic (str): How the table or its value column is summarized.
    decimal_places (int): The number of decimal places to display.
    unit (str): Text to display after the number.

    Returns:
    The value, with how to display it, or None if the column has no values
    """
    label = unit.strip() or None
    if statistic == "count":
        return Quantity(value=len(dataframe), unit=label, decimal_places=0)
    if "value" not in dataframe.columns:
        kind = "column" if statistic == "nunique" else "number column"
        raise ValueError(f"Column: choose a {kind}, or set Statistic to Count.")

    values = dataframe["value"]
    if statistic == "nunique":
        return Quantity(value=_unique_count(values), unit=label, decimal_places=0)
    if values.isna().all():
        return None
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        raise ValueError("Column: choose a number column, or set Statistic to Count or Unique count.")
    return Quantity(value=values.agg(statistic), unit=label, decimal_places=decimal_places)
