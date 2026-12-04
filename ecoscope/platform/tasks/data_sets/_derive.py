import re
from typing import Annotated, Any

from pydantic import BeforeValidator, Field, WithJsonSchema
from typing_extensions import NotRequired, TypedDict
from wt_registry import register
from wt_task.skip import SkippedDependencyFallback

from ecoscope.platform.annotations import AnyDataFrameOrEmpty, AnyGeoDataFrameOrEmpty
from ecoscope.platform.tasks.data_sets._steps import (
    STEP_TASKS_KEYWORD,
    _skipped_to_empty,
    processing_step_schemas,
    run_steps,
)

MAX_TABLE_ID_LENGTH = 48
_TABLE_ID = re.compile(r"[a-z][a-z0-9_]*")
_TABLE_KEYS = {"table_id", "name", "source", "steps"}


class DerivedSource(TypedDict):
    """A built-in table of the data set, as it is before its own processing steps."""

    # A skipped step is an empty table. Both spellings: the task framework reads the
    # first, plain validation of the nested value the second.
    frame: Annotated[
        AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty,
        SkippedDependencyFallback(_skipped_to_empty),
        BeforeValidator(_skipped_to_empty),
    ]
    columns: NotRequired[list[dict[str, Any]]]
    # Its registered type: a skipped table starts from that type's built-in columns.
    table_type: NotRequired[str | None]


class DerivedTable(TypedDict):
    frame: AnyDataFrameOrEmpty | AnyGeoDataFrameOrEmpty
    columns: list[dict[str, Any]]
    name: str


class DerivedTables(TypedDict):
    tables: dict[str, DerivedTable]
    names: dict[str, str]


_TABLES_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "table_id": {"type": "string"},
            "name": {"type": "string"},
            "source": {"type": "string"},
            "steps": {
                "type": "array",
                "items": {"type": "object"},
                STEP_TASKS_KEYWORD: processing_step_schemas(),
            },
        },
    },
}


def _validate(tables: list[Any], sources: dict[str, Any]) -> None:
    seen: set[str] = set()
    for position, item in enumerate(tables, start=1):
        name = item.get("name") if isinstance(item, dict) else None
        label = repr(name) if isinstance(name, str) and name else f"table {position}"
        if not isinstance(item, dict) or not _TABLE_KEYS <= set(item):
            missing = f"; missing {', '.join(sorted(_TABLE_KEYS - set(item)))}" if isinstance(item, dict) else ""
            raise ValueError(f"{label}: a derived table is an object with {', '.join(sorted(_TABLE_KEYS))}{missing}")
        table_id, source, steps = item["table_id"], item["source"], item["steps"]
        if not all(isinstance(v, str) for v in (table_id, name, source)) or not isinstance(steps, list):
            raise ValueError(f"{label}: table_id, name and source are strings and steps is a list")
        if not str(name).strip():
            raise ValueError(f"{label}: the name is empty")
        if len(table_id) > MAX_TABLE_ID_LENGTH or not _TABLE_ID.fullmatch(table_id):
            raise ValueError(
                f"{label}: table id {table_id!r} must be lowercase letters, digits and underscores, "
                f"starting with a letter, at most {MAX_TABLE_ID_LENGTH} characters"
            )
        if table_id in sources or table_id in seen:
            raise ValueError(f"{label}: table id {table_id!r} is already used")
        if source not in sources:
            raise ValueError(f"{label}: unknown source {source!r}; one of: {', '.join(sources)}")
        seen.add(table_id)


# Tagged `no-cache`: like `apply_processing_steps`, it writes preview files into this
# run's results folder, which a cache hit would skip.
@register(tags=["no-cache"])
def derive_data_set_tables(
    sources: Annotated[
        dict[str, DerivedSource],
        # Wire-only: a bare schema keeps `DerivedSource` out of the form's `$defs`.
        WithJsonSchema({"type": "object"}),
        Field(
            description="Built-in table id to its rows before its own steps and its column descriptions",
            exclude=True,
        ),
    ],
    root_path: Annotated[str, Field(exclude=True)],
    tables: Annotated[
        list[Any],
        # A bare list of objects, as `apply_processing_steps.steps`: written by an
        # editor, validated when the task runs.
        WithJsonSchema(_TABLES_SCHEMA),
        Field(
            title="Derived Tables",
            description="Tables built from a table of the data set: `{table_id, name, source, steps}`.",
        ),
    ] = [],  # noqa: B006
    names: Annotated[
        dict[str, str],
        Field(title="Table Names", description="Display name of each built-in table, by table id."),
    ] = {},  # noqa: B006
) -> Annotated[DerivedTables, Field()]:
    """Build derived tables of a data set from its tables' rows and their own processing steps.

    Each entry of `tables` is `{table_id, name, source, steps}`: the rows of the built-in
    table `source` before its own steps, run through `steps` as `apply_processing_steps`
    runs them, with a preview at `data_sets/preview/<table_id>.json`. A source with no
    rows gives an empty table with the columns its steps would give; a skipped source
    starts from the built-in columns of its `table_type`, when given. A step that fails
    raises `ValueError("<name>: step <n>: <error>")` after the preview is written.

    Args:
        sources: The built-in tables, each `{frame, columns, table_type?}`.
        root_path: The results folder.
        tables: The derived tables, built in order.
        names: Display names of the built-in tables, returned unchanged.

    Returns:
        The derived tables by id, each with its frame, final column descriptions and
        name, and `names`.
    """
    _validate(tables, sources)
    built: dict[str, DerivedTable] = {}
    for item in tables:
        source = sources[item["source"]]
        try:
            frame, described = run_steps(
                source["frame"],
                item["table_id"],
                root_path,
                item["steps"],
                source.get("columns", []),
                source.get("table_type"),
            )
        except ValueError as e:
            raise ValueError(f"{item['name']}: {e}") from e
        built[item["table_id"]] = {
            "frame": frame,  # type: ignore[typeddict-item]
            "columns": [d.model_dump(exclude_none=True) for d in described],
            "name": item["name"],
        }
    return {"tables": built, "names": dict(names)}
