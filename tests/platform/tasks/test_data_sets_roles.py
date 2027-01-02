import pandas as pd
import pytest

from ecoscope.platform.column_roles import ColumnDescription, ColumnOption
from ecoscope.platform.tasks.data_sets._roles import advance_columns
from ecoscope.platform.tasks.data_sets._steps import _parse
from ecoscope.platform.tasks.transformation import explode


def _col(name, kind, **extra):
    return ColumnDescription(name=name, kind=kind, label=extra.pop("label", name), source="builtin", **extra)


SPECIES = _col(
    "Species",
    "category",
    key="species",
    label="Species",
    options=[ColumnOption(value="Lion", raw="lion"), ColumnOption(value="Leopard", raw="leopard")],
)
DIST = _col("dist_meters", "number", role="distance", unit="m")


def test_filter_and_sort_keep_roles():
    frame = pd.DataFrame({"Species": ["Lion"], "dist_meters": [1.0]})
    for task in ("filter_df", "sort_values", "fill_na", "convert_values_to_timezone"):
        assert advance_columns([SPECIES, DIST], task, {}, frame) == [SPECIES, DIST]


def test_map_columns_rename_moves_the_description_and_drop_removes_it():
    frame = pd.DataFrame({"Animal": ["Lion"]})
    out = advance_columns(
        [SPECIES, DIST],
        "map_columns",
        {"rename_columns": {"Species": "Animal"}, "drop_columns": ["dist_meters"]},
        frame,
    )
    assert [c.name for c in out] == ["Animal"]
    assert (out[0].kind, out[0].key, out[0].label) == ("category", "species", "Animal")
    assert [o.value for o in out[0].options] == ["Lion", "Leopard"]


def test_map_columns_rename_keeps_a_label_that_was_not_the_column_name():
    frame = pd.DataFrame({"distance": [1.0]})
    relabelled = DIST.model_copy(update={"label": "Distance walked"})
    out = advance_columns([relabelled], "map_columns", {"rename_columns": {"dist_meters": "distance"}}, frame)
    assert (out[0].label, out[0].role, out[0].unit) == ("Distance walked", "distance", "m")


def test_map_columns_rename_as_the_step_runner_parses_it():
    _, params = _parse(
        {"task": "map_columns", "params": {"rename_columns": [{"original_name": "Species", "new_name": "Animal"}]}}
    )
    out = advance_columns([SPECIES], "map_columns", params, pd.DataFrame({"Animal": ["Lion"]}))
    assert (out[0].name, out[0].key) == ("Animal", "species")


def test_map_values_rewrites_category_options():
    frame = pd.DataFrame({"Species": ["Big cat"]})
    out = advance_columns(
        [SPECIES],
        "map_values",
        {"column_name": "Species", "value_map": {"Lion": "Big cat", "Leopard": "Big cat"}},
        frame,
    )
    assert [o.value for o in out[0].options] == ["Big cat"]


def test_add_temporal_index_adds_a_time_bucket_category():
    frame = pd.DataFrame({"TemporalGrouper_%Y-%m": ["2026-02", "2026-01"], "Species": ["Lion", "Lion"]})
    out = advance_columns(
        [SPECIES], "add_temporal_index", {"time_col": "time", "groupers": [{"temporal_index": "%Y-%m"}]}, frame
    )
    bucket = out[0]
    assert (bucket.kind, bucket.role, bucket.source) == ("category", "time_bucket", "step")
    assert [o.value for o in bucket.options] == ["2026-01", "2026-02"]


def test_summarize_keeps_groupby_and_types_aggregates():
    frame = pd.DataFrame({"Species": ["Lion"], "total": [10.0], "events": [3]})
    out = advance_columns(
        [SPECIES, DIST],
        "summarize_df",
        {
            "groupby_cols": ["Species"],
            "summary_params": [
                {"display_name": "total", "aggregator": "sum", "column": "dist_meters"},
                {"display_name": "events", "aggregator": "count", "column": "dist_meters"},
            ],
        },
        frame,
    )
    by = {c.name: c for c in out}
    assert by["Species"].kind == "category" and by["Species"].key == "species"
    assert (by["total"].kind, by["total"].role, by["total"].unit, by["total"].source) == (
        "number",
        "distance",
        "m",
        "step",
    )
    assert (by["events"].kind, by["events"].role) == ("number", None)


def test_summarize_as_the_step_runner_parses_it():
    _, params = _parse(
        {
            "task": "summarize_df",
            "params": {
                "groupby_cols": ["Species"],
                "summary_params": [{"display_name": "total", "aggregator": "sum", "column": "dist_meters"}],
            },
        }
    )
    frame = pd.DataFrame({"Species": ["Lion"], "total": [1.0]})
    out = advance_columns([SPECIES, DIST], "summarize_df", params, frame)
    assert (out[1].role, out[1].unit) == ("distance", "m")


def test_rename_then_summarize_follows_the_new_name():
    renamed = advance_columns(
        [SPECIES, DIST],
        "map_columns",
        {"rename_columns": {"Species": "Animal"}},
        pd.DataFrame({"Animal": ["Lion"], "dist_meters": [1.0]}),
    )
    out = advance_columns(
        renamed,
        "summarize_df",
        {
            "groupby_cols": ["Animal"],
            "summary_params": [{"display_name": "n", "aggregator": "count", "column": "dist_meters"}],
        },
        pd.DataFrame({"Animal": ["Lion"], "n": [1]}),
    )
    assert (out[0].name, out[0].kind, out[0].key) == ("Animal", "category", "species")


def test_task_without_a_rule_keeps_surviving_names_and_infers_new_ones():
    frame = pd.DataFrame({"Species": ["Lion"], "new": [1]})
    out = advance_columns([SPECIES, DIST], "some_future_task", {}, frame)
    assert [c.name for c in out] == ["Species", "new"]
    assert out[0].key == "species" and out[1].source == "inferred"


def _converted_sum(new_unit):
    _, params = _parse(
        {
            "task": "summarize_df",
            "params": {
                "summary_params": [
                    {
                        "display_name": "total",
                        "aggregator": "sum",
                        "column": "dist_meters",
                        "original_unit": "m",
                        "new_unit": new_unit,
                    }
                ]
            },
        }
    )
    return advance_columns([DIST], "summarize_df", params, pd.DataFrame({"total": [1.0]}))[0]


def test_summarize_unit_converted_aggregate_takes_the_new_unit():
    total = _converted_sum("km")
    assert (total.role, total.unit) == ("distance", "km")


def test_summarize_unit_converted_to_an_unsupported_unit_keeps_the_role_without_a_unit():
    total = _converted_sum("km²")
    assert (total.role, total.unit) == ("distance", None)


def test_a_rule_on_params_it_does_not_understand_falls_back():
    frame = pd.DataFrame({"Species": ["Lion"], "events": [1]})
    for task in ("map_columns", "map_values", "summarize_df"):
        out = advance_columns([SPECIES], task, {"rename_columns": 5, "summary_params": None}, frame)
        assert [c.name for c in out] == ["Species", "events"]
        assert out[0].key == "species"


def test_time_bucket_options_are_in_time_order():
    frame = pd.DataFrame(
        {
            "month": ["March", "January", "April", "January"],
            "time": pd.to_datetime(["2026-03-02", "2026-01-05", "2026-04-09", "2026-01-20"], utc=True),
        }
    )
    params = {"time_col": "time", "groupers": [{"temporal_index": "%B"}]}
    out = advance_columns([], "add_temporal_index", params, frame)
    assert [o.value for o in out[0].options] == ["January", "March", "April"]
    out = advance_columns([], "add_temporal_index", params, frame.drop(columns="time").assign(month=frame["month"]))
    assert [o.value for o in out[0].options] == ["April", "January", "March"]


def _run_step(frame, raw_step):
    from ecoscope.platform.tasks.data_sets._steps import _flat, _run

    task, params = _parse(raw_step)
    return task, params, _flat(_run(frame.copy(), task, params))


_FRAME = pd.DataFrame(
    {
        "Species": ["Lion", "Leopard", "Lion"],
        "dist_meters": [1.0, 2.0, None],
        "time": pd.to_datetime(["2026-01-05", "2026-02-07", "2026-02-09"], utc=True),
        "taken": ["a", "b", "c"],
    }
)
_DESCRIBED = [SPECIES, DIST, _col("time", "time"), _col("taken", "text")]
_COUNT = {"display_name": "n", "aggregator": "count", "column": "dist_meters"}


@pytest.mark.parametrize(
    "raw_step",
    [
        {"task": "filter_df", "params": {"column_name": "Species", "op": "equal", "value": "Lion"}},
        {"task": "sort_values", "params": {"column_name": "dist_meters"}},
        {"task": "fill_na", "params": {"value": 0, "columns": ["dist_meters"]}},
        {"task": "convert_values_to_timezone", "params": {"columns": ["time"], "timezone": "Africa/Nairobi"}},
        {"task": "map_values", "params": {"column_name": "Species", "value_map": {"Lion": "Big cat"}}},
        {"task": "map_columns", "params": {"drop_columns": ["taken"], "rename_columns": {"Species": "Animal"}}},
        {"task": "map_columns", "params": {"retain_columns": ["time", "Species"]}},
        {"task": "map_columns", "params": {"rename_columns": {"Species": "taken"}}},
        {"task": "map_columns", "params": {"rename_columns": {"Species": "taken"}, "duplicate_strategy": "overwrite"}},
        {"task": "map_columns", "params": {"rename_columns": {"Species": "taken"}, "duplicate_strategy": "skip"}},
        {
            "task": "add_temporal_index",
            "params": {"time_col": "time", "groupers": [{"temporal_index": "%Y-%m"}, {"temporal_index": "%B"}]},
        },
        {"task": "summarize_df", "params": {"groupby_cols": ["Species", "taken"], "summary_params": [_COUNT]}},
        {"task": "summarize_df", "params": {"summary_params": [_COUNT]}},
        {"task": "summarize_df", "params": {"summary_params": [_COUNT], "reset_index": True}},
        {
            "task": "summarize_df",
            "params": {
                "groupby_cols": ["taken"],
                "reset_index": True,
                "summary_params": [_COUNT, {"display_name": "kinds", "aggregator": "unique", "column": "Species"}],
            },
        },
    ],
)
def test_a_step_gives_a_table_without_rows_the_columns_it_gives_a_full_one(raw_step):
    *_, full = _run_step(_FRAME, raw_step)
    *_, empty = _run_step(_FRAME.iloc[0:0], raw_step)
    assert list(empty.columns) == list(full.columns)


def test_add_temporal_index_on_a_table_without_rows_adds_buckets_without_options():
    step = {"task": "add_temporal_index", "params": {"time_col": "time", "groupers": [{"temporal_index": "%Y-%m"}]}}
    task, params, frame = _run_step(_FRAME.iloc[0:0], step)
    out = advance_columns(_DESCRIBED, task, params, frame)
    assert (out[0].name, out[0].kind, out[0].role, out[0].options) == (
        "TemporalGrouper_%Y-%m",
        "category",
        "time_bucket",
        [],
    )
    assert out[1] == SPECIES


def test_summarize_on_a_table_without_rows_keeps_group_descriptions_and_aggregate_roles():
    step = {
        "task": "summarize_df",
        "params": {
            "groupby_cols": ["Species"],
            "summary_params": [
                {"display_name": "total", "aggregator": "sum", "column": "dist_meters"},
                {"display_name": "kinds", "aggregator": "unique", "column": "Species"},
            ],
        },
    }
    task, params, frame = _run_step(_FRAME.iloc[0:0], step)
    out = advance_columns(_DESCRIBED, task, params, frame)
    assert out[0] == SPECIES
    assert (out[1].name, out[1].kind, out[1].role, out[1].unit, out[1].source) == (
        "total",
        "number",
        "distance",
        "m",
        "step",
    )
    assert (out[2].name, out[2].kind) == ("kinds", "text")


def test_map_columns_on_a_table_without_rows_keeps_the_moved_descriptions():
    step = {
        "task": "map_columns",
        "params": {"retain_columns": ["dist_meters", "Species"], "rename_columns": {"Species": "Animal"}},
    }
    task, params, frame = _run_step(_FRAME.iloc[0:0], step)
    out = advance_columns([SPECIES, DIST], task, params, frame)
    assert [(c.name, c.key, c.role) for c in out] == [("dist_meters", None, "distance"), ("Animal", "species", None)]


def test_a_task_without_a_rule_or_a_failing_rule_leaves_the_descriptions_of_a_table_without_rows():
    empty = pd.DataFrame({"Species": pd.Series(dtype=object), "dist_meters": pd.Series(dtype=float)})
    assert advance_columns([SPECIES, DIST], "some_future_task", {}, empty) == [SPECIES, DIST]
    assert advance_columns([SPECIES], "summarize_df", {"summary_params": None}, empty[["Species"]]) == [SPECIES]


@pytest.mark.parametrize(
    "missing, replacement, expected",
    [
        ("remove", None, ["Big cat"]),
        ("preserve", None, ["Big cat", "Leopard"]),
        ("replace", "Other", ["Big cat", "Other"]),
    ],
)
def test_map_values_maps_the_options_as_the_task_maps_values(missing, replacement, expected):
    params = {"column_name": "Species", "value_map": {"Lion": "Big cat"}, "missing_values": missing}
    if replacement is not None:
        params["replacement"] = replacement
    out = advance_columns([SPECIES], "map_values", params, pd.DataFrame({"Species": pd.Series(dtype=object)}))
    assert [o.value for o in out[0].options] == expected


def test_map_values_to_a_new_column_keeps_the_source_options():
    out = advance_columns(
        [SPECIES],
        "map_values",
        {"column_name": "Species", "value_map": {"Lion": "#f00", "Leopard": "#0f0"}, "output_column_name": "color"},
        pd.DataFrame({"Species": pd.Series(dtype=object), "color": pd.Series(dtype=object)}),
    )
    assert [c.name for c in out] == ["Species", "color"]
    assert [o.value for o in out[0].options] == [o.value for o in SPECIES.options]
    assert [o.value for o in out[1].options] == ["#f00", "#0f0"] and out[1].kind == "category"


def test_map_values_on_a_numeric_category_maps_its_options_as_the_data(caplog):
    from ecoscope.platform.column_roles import describe_frame
    from ecoscope.platform.tasks.transformation._mapping import map_values

    df = pd.DataFrame({"priority": [100, None, 300.0]})
    before = describe_frame(df, [_col("priority", "category")])
    params = {"column_name": "priority", "value_map": {"100": "High"}, "missing_values": "preserve"}
    after = map_values(df=df, **params)
    out = advance_columns(before, "map_values", params, after)
    # 100 is mapped and 300 kept, both as the text the data and EarthRanger give.
    assert [o.value for o in out[0].options] == ["High", "300"]


def test_explode_makes_a_multi_category_column_a_category_and_leaves_the_rest():
    tags = _col("tags", "multi_category", key="tags", options=[ColumnOption(value="Snare", raw="snare")])
    frame = pd.DataFrame({"Species": ["Lion", "Lion"], "tags": ["Snare", "Trap"], "dist_meters": [1.0, 1.0]})
    out = advance_columns([SPECIES, tags, DIST], "explode", {"column_name": "tags"}, frame)
    assert [c.kind for c in out] == ["category", "category", "number"]
    assert (out[1].key, out[1].source) == ("tags", "builtin")
    assert [(o.value, o.declared) for o in out[1].options] == [("Snare", True), ("Trap", False)]
    assert out[0] == SPECIES and out[2] == DIST

    out = advance_columns([SPECIES, tags], "explode", {"column_name": "Species"}, frame)
    assert [c.kind for c in out[:2]] == ["category", "multi_category"]


def test_explode_describes_undeclared_number_lists_as_a_number_column():
    counts = _col("counts", "other")
    frame = explode(pd.DataFrame({"counts": [[1, 2], [3], []]}), "counts")
    out = advance_columns([counts], "explode", {"column_name": "counts"}, frame)
    assert (out[0].kind, out[0].label) == ("number", counts.label)
