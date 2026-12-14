import re
from typing import Literal

from pydantic import BaseModel, field_validator, model_validator

from ecoscope.platform.column_roles import ColumnDescription, GeometryType, Kind, Role, Unit, default_label


class ColumnSlot(BaseModel):
    slot: str
    kind: Kind | list[Kind]
    role: Role | None = None
    geometry_type: GeometryType | None = None
    # A slot that reads a measurement in one unit; a column in another unit does not fit.
    unit: Unit | None = None
    optional: bool = False
    # A slot only the user fills: it takes no default and no only-fitting column.
    choice_only: bool = False
    default: str | None = None
    label: str | None = None

    @field_validator("slot")
    @classmethod
    def _slot_is_identifier(cls, value: str) -> str:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", value):
            raise ValueError(f"slot name {value!r} must match [a-z][a-z0-9_]*")
        return value

    @field_validator("kind")
    @classmethod
    def _kinds_are_distinct(cls, value: Kind | list[Kind]) -> Kind | list[Kind]:
        if isinstance(value, list) and (len(value) < 2 or len(set(value)) != len(value)):
            raise ValueError("a list of kinds needs at least two distinct kinds")
        return value

    @model_validator(mode="after")
    def _choice_only_is_optional(self) -> "ColumnSlot":
        if self.choice_only and (not self.optional or self.default is not None):
            raise ValueError(f"slot {self.slot!r}: a choice_only slot is optional and has no default")
        return self

    @model_validator(mode="after")
    def _fill_label(self) -> "ColumnSlot":
        if self.label is None:
            self.label = default_label(self.slot)
        return self


class SlotProblem(BaseModel):
    slot: str
    code: Literal["slot_unfilled", "slot_ambiguous", "column_missing", "column_unfit"]
    candidates: list[str] = []


def column_fits(slot: ColumnSlot, column: ColumnDescription) -> bool:
    return (
        (column.kind in slot.kind if isinstance(slot.kind, list) else column.kind == slot.kind)
        and (slot.role is None or slot.role == column.role)
        and (slot.geometry_type is None or slot.geometry_type == column.geometry_type)
        and (slot.unit is None or slot.unit == column.unit)
    )


def resolve_slots(
    slots: list[ColumnSlot], columns: list[ColumnDescription], chosen: dict[str, str]
) -> tuple[dict[str, str], list[SlotProblem]]:
    """Bind each slot to a column, and report the slots that cannot be bound.

    Explicit choices are claimed first, in slot order. Each other slot then takes, in
    slot order, its default if it fits, else the only column that fits; a `choice_only`
    slot takes neither and stays unbound. When a slot takes several kinds and several
    columns fit, the first kind in its list that has a fitting column decides, and that
    kind's only column is taken. A column is bound to one slot at most. Resolved slots
    and problems are listed in slot order.
    """
    by_name = {column.name: column for column in columns}
    outcome: dict[str, str | SlotProblem] = {}
    used: set[str] = set()

    def candidates(slot: ColumnSlot) -> list[str]:
        return [c.name for c in columns if c.name not in used and column_fits(slot, c)]

    for slot in slots:
        picked = chosen.get(slot.slot)
        if picked is None:
            continue
        fitting = candidates(slot)
        if picked not in by_name:
            outcome[slot.slot] = SlotProblem(slot=slot.slot, code="column_missing", candidates=fitting)
        elif picked not in fitting:
            outcome[slot.slot] = SlotProblem(slot=slot.slot, code="column_unfit", candidates=fitting)
        else:
            outcome[slot.slot] = picked
            used.add(picked)
    for slot in slots:
        if slot.slot in outcome or slot.choice_only:
            continue
        fitting = candidates(slot)
        taken = None
        if slot.default is not None and slot.default in fitting:
            taken = slot.default
        elif len(fitting) == 1:
            taken = fitting[0]
        elif isinstance(slot.kind, list) and len(fitting) > 1:
            kinds = {name: by_name[name].kind for name in fitting}
            preferred = next(k for k in slot.kind if k in kinds.values())
            of_kind = [name for name in fitting if kinds[name] == preferred]
            if len(of_kind) == 1:
                taken = of_kind[0]
        if taken is not None:
            outcome[slot.slot] = taken
            used.add(taken)
        elif not slot.optional:
            code = "slot_ambiguous" if fitting else "slot_unfilled"
            outcome[slot.slot] = SlotProblem(slot=slot.slot, code=code, candidates=fitting)
    resolved = {s.slot: v for s in slots if isinstance(v := outcome.get(s.slot), str)}
    problems = [v for s in slots if isinstance(v := outcome.get(s.slot), SlotProblem)]
    return resolved, problems
