import re
from typing import Literal

from pydantic import BaseModel, field_validator, model_validator

from ecoscope.platform.column_roles import ColumnDescription, GeometryType, Kind, Role, default_label


class ColumnSlot(BaseModel):
    slot: str
    kind: Kind
    role: Role | None = None
    geometry_type: GeometryType | None = None
    optional: bool = False
    default: str | None = None
    label: str | None = None

    @field_validator("slot")
    @classmethod
    def _slot_is_identifier(cls, value: str) -> str:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", value):
            raise ValueError(f"slot name {value!r} must match [a-z][a-z0-9_]*")
        return value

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
        column.kind == slot.kind
        and (slot.role is None or slot.role == column.role)
        and (slot.geometry_type is None or slot.geometry_type == column.geometry_type)
    )


def resolve_slots(
    slots: list[ColumnSlot], columns: list[ColumnDescription], chosen: dict[str, str]
) -> tuple[dict[str, str], list[SlotProblem]]:
    by_name = {column.name: column for column in columns}
    resolved: dict[str, str] = {}
    problems: list[SlotProblem] = []
    used: set[str] = set()
    for slot in slots:
        candidates = [c.name for c in columns if c.name not in used and column_fits(slot, c)]
        picked = chosen.get(slot.slot)
        if picked is not None:
            if picked not in by_name:
                problems.append(SlotProblem(slot=slot.slot, code="column_missing", candidates=candidates))
            elif picked not in candidates:
                problems.append(SlotProblem(slot=slot.slot, code="column_unfit", candidates=candidates))
            else:
                resolved[slot.slot] = picked
                used.add(picked)
        elif slot.default is not None and slot.default in candidates:
            resolved[slot.slot] = slot.default
            used.add(slot.default)
        elif len(candidates) == 1:
            resolved[slot.slot] = candidates[0]
            used.add(candidates[0])
        elif not slot.optional:
            code = "slot_ambiguous" if candidates else "slot_unfilled"
            problems.append(SlotProblem(slot=slot.slot, code=code, candidates=candidates))
    return resolved, problems
