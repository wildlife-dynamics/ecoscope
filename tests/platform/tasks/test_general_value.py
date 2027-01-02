from decimal import Decimal

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from pydantic import TypeAdapter
from wt_registry.jsonschema import jsonschema_from_task_func

from ecoscope.platform.tasks.results import create_single_value_widget_single_view, summarize_general_value
from ecoscope.platform.tasks.transformation._unit import Quantity

VALUE_DF = pd.DataFrame({"value": [2, 3, 3, 8]})
NUMBER_STATISTICS = ["sum", "mean", "min", "max", "median"]


def _shown(dataframe, **kwargs):
    """The text the widget shows for the summarized value."""
    return create_single_value_widget_single_view("Value", summarize_general_value(dataframe, **kwargs)).data


@pytest.mark.parametrize(
    "statistic, shown",
    [("count", "4"), ("sum", "16"), ("mean", "4"), ("min", "2"), ("max", "8"), ("median", "3"), ("nunique", "3")],
)
def test_each_statistic_is_shown_without_decimals_by_default(statistic, shown):
    assert _shown(VALUE_DF, statistic=statistic) == shown


def test_the_rows_are_counted_by_default_without_a_column():
    assert _shown(VALUE_DF[[]]) == "4"


def test_count_includes_the_rows_without_a_value():
    assert _shown(pd.DataFrame({"value": [1.0, None]})) == "2"


def test_the_unit_follows_the_number_as_it_is_written():
    assert _shown(VALUE_DF, statistic="sum", unit="animals") == "16 animals"
    assert _shown(VALUE_DF, statistic="sum", unit="km") == "16 km"
    assert _shown(VALUE_DF, statistic="sum", unit=" ") == "16"


def test_decimals_set_the_digits_after_the_point():
    df = pd.DataFrame({"value": [1.25, 2.5]})
    assert _shown(df, statistic="sum", decimal_places=2, unit="km") == "3.75 km"
    assert _shown(df, statistic="sum", decimal_places=1) == "3.8"
    assert _shown(VALUE_DF, statistic="sum", decimal_places=1) == "16.0"


@pytest.mark.parametrize("statistic, shown", [("count", "4 events"), ("nunique", "3 events")])
def test_counts_are_whole_numbers_whatever_the_decimals(statistic, shown):
    assert _shown(VALUE_DF, statistic=statistic, decimal_places=2, unit="events") == shown


@pytest.mark.parametrize("statistic", ["count", "nunique"])
def test_an_empty_table_counts_zero(statistic):
    assert _shown(VALUE_DF.iloc[:0], statistic=statistic, unit="events") == "0 events"


@pytest.mark.parametrize("statistic", NUMBER_STATISTICS)
@pytest.mark.parametrize(
    "values",
    [
        pd.Series([], dtype="float64"),
        pd.Series([], dtype="object"),
        pd.Series([np.nan, np.nan]),
        pd.Series([None, None], dtype="object"),
        pd.Series([None, None], dtype="Int64"),
    ],
    ids=["empty", "empty object", "all nan", "all none", "all nullable"],
)
def test_a_column_without_values_has_no_value(statistic, values):
    assert summarize_general_value(pd.DataFrame({"value": values}), statistic=statistic, unit="km") is None


def test_unique_count_leaves_out_nulls():
    assert _shown(pd.DataFrame({"value": ["a", None, "b", "a"]}), statistic="nunique") == "2"
    assert _shown(pd.DataFrame({"value": [None, None]}), statistic="nunique") == "0"


@pytest.mark.parametrize(
    "values",
    [
        [True, False, True],
        pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-01"], utc=True),
        [["a", "b"], ["b"], ["a", "b"]],
        [{"a": 1}, {"a": 2}, {"a": 1}],
        [np.array(["a", "b"]), np.array(["b"]), np.array(["a", "b"])],
    ],
    ids=["boolean", "time", "list", "dict", "array"],
)
def test_unique_count_takes_any_kind_of_column(values):
    assert _shown(pd.DataFrame({"value": values}), statistic="nunique") == "2"


@pytest.mark.parametrize("statistic", ["count", "nunique", *NUMBER_STATISTICS])
@pytest.mark.parametrize("dtype", ["int64", "Int64", "float64"])
def test_the_value_can_be_stored_as_json(statistic, dtype):
    quantity = summarize_general_value(VALUE_DF.astype(dtype), statistic=statistic, unit="animals")
    stored = TypeAdapter(Quantity)
    assert stored.validate_json(stored.dump_json(quantity)) == quantity


@pytest.mark.parametrize(
    "values",
    [
        pd.Series([Decimal("1.5"), None, Decimal("2.5")], dtype="object"),
        pd.Series([Decimal("1.5"), None, Decimal("2.5")], dtype=pd.ArrowDtype(pa.decimal128(10, 2))),
        pd.Series([1, None, 3], dtype="object"),
        pd.Series([1, pd.NA, 3.0], dtype="object"),
    ],
    ids=["decimal", "arrow decimal", "integers and none", "numbers and NA"],
)
def test_a_number_column_is_summarized_however_it_is_stored(values):
    df = pd.DataFrame({"value": values})
    assert _shown(df, statistic="sum", decimal_places=1) == "4.0"
    assert _shown(df, statistic="mean", decimal_places=1) == "2.0"
    assert type(summarize_general_value(df, statistic="sum").value) is float


@pytest.mark.parametrize("statistic", NUMBER_STATISTICS)
@pytest.mark.parametrize(
    "values",
    [["a", "b"], ["1", "2"], [True, False], [True, None], pd.to_datetime(["2026-01-01", "2026-01-02"])],
    ids=["text", "digits as text", "boolean", "boolean and none", "time"],
)
def test_a_number_statistic_of_another_kind_of_column_names_the_fields(statistic, values):
    with pytest.raises(ValueError, match="Column: choose a number column, or set Statistic to Count or Unique count."):
        summarize_general_value(pd.DataFrame({"value": values}), statistic=statistic)


def test_a_statistic_without_its_column_names_the_fields():
    with pytest.raises(ValueError, match="Column: choose a number column, or set Statistic to Count."):
        summarize_general_value(VALUE_DF[[]], statistic="sum")
    with pytest.raises(ValueError, match="Column: choose a column, or set Statistic to Count."):
        summarize_general_value(VALUE_DF[[]], statistic="nunique")


def test_the_form_lists_statistic_decimals_and_unit():
    properties = jsonschema_from_task_func(summarize_general_value)["properties"]
    properties.pop("dataframe", None)
    assert [(p["title"], p.get("default")) for p in properties.values()] == [
        ("Statistic", "count"),
        ("Decimals", 0),
        ("Unit", ""),
    ]
    assert [o["title"] for o in properties["statistic"]["oneOf"]] == [
        "Count",
        "Sum",
        "Mean",
        "Min",
        "Max",
        "Median",
        "Unique count",
    ]
    assert properties["decimal_places"]["minimum"] == 0


def test_a_number_column_is_summarized_under_a_repeated_index():
    df = pd.DataFrame({"value": [Decimal("1.5"), Decimal("2"), None]}, index=[0, 0, 1])
    assert summarize_general_value(df, statistic="sum").value == 3.5
