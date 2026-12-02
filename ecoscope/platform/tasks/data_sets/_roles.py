from typing import Any, Callable, get_args

import pandas as pd

from ecoscope.platform.column_roles import (
    ColumnDescription,
    ColumnOption,
    Unit,
    default_label,
    describe_frame,
    infer_column,
)
from ecoscope.platform.indexes import TemporalGrouper
from ecoscope.platform.tasks.transformation._mapping import map_columns

_KEEPS_ROLE = {"sum", "mean", "min", "max"}
_ROLES_WITH_UNIT = {"distance", "duration"}
_UNITS = set(get_args(Unit))


def _get(params: Any, name: str, default: Any = None) -> Any:
    value = params.get(name) if isinstance(params, dict) else getattr(params, name, None)
    return default if value is None else value


def _map_columns(columns: list[ColumnDescription], params: dict[str, Any], frame: pd.DataFrame | None):
    renames = _get(params, "rename_columns", {})
    if isinstance(renames, list):
        renames = {_get(item, "original_name"): _get(item, "new_name") for item in renames}
    # The task itself, on one row holding each column's position: the drops, the order
    # `retain_columns` gives and a rename's duplicate strategy are then the task's own.
    positions = pd.DataFrame([list(range(len(columns)))], columns=[c.name for c in columns])
    kwargs = {name: value for name, value in params.items() if name != "rename_columns"}
    mapped = map_columns(df=positions, rename_columns=renames, **kwargs)  # type: ignore[arg-type]
    out = []
    for new_name in mapped.columns:
        position = mapped[new_name].iloc[0]
        if pd.isna(position):
            out.append(infer_column(str(new_name), mapped[new_name]))
            continue
        column = columns[int(position)]
        if new_name == column.name:
            out.append(column)
            continue
        update: dict[str, Any] = {"name": new_name}
        if column.label in (column.name, default_label(column.name)):
            update["label"] = new_name
        out.append(column.model_copy(update=update))
    return out


def _map_values(columns: list[ColumnDescription], params: dict[str, Any], frame: pd.DataFrame | None):
    name = params["column_name"]
    value_map = _get(params, "value_map", {})
    missing = _get(params, "missing_values", "remove")
    replacement = _get(params, "replacement")
    output = _get(params, "output_column_name")
    out = []
    for column in columns:
        if output and column.name == output and output != name:
            continue  # replaced by the mapped copy of `name` below
        if column.name != name or column.kind != "category" or column.options is None:
            out.append(column)
            continue
        options: list[ColumnOption] = []
        seen = set()
        for option in column.options:
            if option.value in value_map:
                value = str(value_map[option.value])
            elif missing == "preserve":
                value = option.value
            elif missing == "replace" and replacement is not None:
                value = str(replacement)
            else:
                continue
            if value in seen:
                continue
            seen.add(value)
            raw = option.raw if value == option.value else None
            options.append(option.model_copy(update={"value": value, "raw": raw}))
        if output and output != name:  # the mapped values go to a new column; `name` keeps its own
            out.append(column)
            out.append(column.model_copy(update={"name": output, "label": default_label(output), "options": options}))
        else:
            out.append(column.model_copy(update={"options": options}))
    return out


def _bucket_values(frame: pd.DataFrame, name: str, time_col: Any) -> list[str]:
    try:
        if time_col in frame.columns and pd.api.types.is_datetime64_any_dtype(frame[time_col]):
            present = frame[name].notna().to_numpy()
            earliest = frame[time_col][present].groupby(frame[name][present].to_numpy()).min().sort_values()
            return [str(v) for v in earliest.index]
    except Exception:
        pass
    return sorted(str(v) for v in frame[name].dropna().unique())


def _bucket_names(params: dict[str, Any]) -> list[str]:
    groupers = _get(params, "groupers", [])
    if not isinstance(groupers, list):
        return []
    names: list[str] = []
    for grouper in groupers:
        if isinstance(grouper, dict) and "temporal_index" in grouper:
            grouper = TemporalGrouper.model_validate(grouper)
        if isinstance(grouper, TemporalGrouper) and grouper.index_name not in names:
            names.append(grouper.index_name)
    return names


def _add_temporal_index(columns: list[ColumnDescription], params: dict[str, Any], frame: pd.DataFrame | None):
    if frame is None:
        # The task sets each bucket as an index level, which becomes a leading column;
        # a column already holding a bucket's name is replaced by it.
        names = _bucket_names(params)
        buckets = [
            ColumnDescription(name=name, kind="category", role="time_bucket", label=default_label(name), source="step")
            for name in names
        ]
        return [*buckets, *(c for c in columns if c.name not in names)]
    known = {c.name for c in columns}
    added = []
    for name in frame.columns:
        if name in known:
            continue
        values = _bucket_values(frame, name, _get(params, "time_col"))
        added.append(
            ColumnDescription(
                name=name,
                kind="category",
                role="time_bucket",
                label=default_label(name),
                options=[ColumnOption(value=v, declared=True) for v in values],
                source="step",
            )
        )
    return [*added, *columns]


def _summarize_df(columns: list[ColumnDescription], params: dict[str, Any], frame: pd.DataFrame | None):
    by_name = {c.name: c for c in columns}
    groupby_cols = _get(params, "groupby_cols", [])
    out = [by_name[name] for name in groupby_cols if name in by_name]
    if frame is None and not groupby_cols and _get(params, "reset_index", False):
        # Reset, the one-row index of an ungrouped summary becomes a column `index`.
        out.append(ColumnDescription(name="index", kind="number", label=default_label("index"), source="step"))
    for param in params["summary_params"]:
        display_name = _get(param, "display_name")
        aggregator = _get(param, "aggregator")
        source = by_name.get(_get(param, "column"))
        aggregate = ColumnDescription(
            name=display_name,
            kind="text" if aggregator == "unique" else "number",
            label=display_name,
            source="step",
        )
        if aggregator in _KEEPS_ROLE and source and source.role in _ROLES_WITH_UNIT:
            unit = source.unit
            if _get(param, "original_unit") and _get(param, "new_unit"):
                new_unit = _get(param, "new_unit")
                new_unit = getattr(new_unit, "value", new_unit)
                unit = new_unit if new_unit in _UNITS else None
            aggregate = aggregate.model_copy(update={"role": source.role, "unit": unit})
        out.append(aggregate)
    return out


# Steps that rename, remap or regroup columns. Any other step (filter_df, sort_values,
# fill_na, convert_values_to_timezone, ...) keeps the descriptions it was given.
_RULES: dict[str, Callable[[list[ColumnDescription], dict[str, Any], pd.DataFrame | None], list[ColumnDescription]]] = {
    "map_columns": _map_columns,
    "map_values": _map_values,
    "add_temporal_index": _add_temporal_index,
    "summarize_df": _summarize_df,
}


def advance_columns(
    columns: list[ColumnDescription], task: str, params: dict[str, Any], frame: pd.DataFrame | None
) -> list[ColumnDescription]:
    """The column descriptions after the step `task` ran with `params` and gave `frame`.

    With no frame, as for a table with no rows, the step's rule gives them from the
    descriptions and the params alone, and a task with no rule leaves them unchanged.
    """
    result = columns
    rule = _RULES.get(task)
    if rule is not None:
        try:
            result = rule(columns, params, frame)
        except Exception:
            result = columns
    return result if frame is None else describe_frame(frame, result)
