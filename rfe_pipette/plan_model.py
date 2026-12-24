"""Pydantic plan. The checker and the providers share this object.

The field constraints match ``schema.py``. A plan that fails to validate
here is the same plan ``validate_plan`` would reject for structure.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rfe_pipette.protocol import PIPETTE_MAX_UL, SCHEMA_VERSION
from rfe_pipette.schema import schema_errors


class _Step(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PickTip(_Step):
    op: Literal["pick_tip"]
    tip_id: str = Field(pattern=r"^T[1-8]$")


class DropTip(_Step):
    op: Literal["drop_tip"]


class MoveTo(_Step):
    op: Literal["move_to"]
    target: str = Field(min_length=1)


class Aspirate(_Step):
    op: Literal["aspirate"]
    source: str = Field(min_length=1)
    volume_ul: float = Field(gt=0, le=PIPETTE_MAX_UL)


class Dispense(_Step):
    op: Literal["dispense"]
    destination: str = Field(min_length=1)
    volume_ul: float = Field(gt=0, le=PIPETTE_MAX_UL)


Step = Annotated[
    Union[PickTip, DropTip, MoveTo, Aspirate, Dispense],
    Field(discriminator="op"),
]


class PlanModel(BaseModel):
    """Typed protocol plan. ``schema_version`` is fixed at 1.0."""

    model_config = ConfigDict(extra="forbid")

    protocol_id: str = Field(min_length=1)
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    steps: list[Step] = Field(min_length=1)

    def as_dict(self) -> dict:
        return self.model_dump(mode="json")


def plan_model_errors(plan: object) -> list[str]:
    """Structural errors from the pydantic model, as short strings."""
    try:
        if isinstance(plan, PlanModel):
            parsed = plan.as_dict()
        else:
            parsed = PlanModel.model_validate(plan).as_dict()
    except ValidationError as exc:
        return [readable_error(err, plan) for err in exc.errors()]
    # The regexes for wells and labware ids live in schema.py. Keep one copy.
    return schema_errors(parsed)


def parse_plan(plan: object) -> dict:
    """Return a plain dict, or raise ``ValidationError`` / ``ValueError``."""
    model = plan if isinstance(plan, PlanModel) else PlanModel.model_validate(plan)
    plain = model.as_dict()
    errors = schema_errors(plain)
    if errors:
        raise ValueError("; ".join(errors))
    return plain


def readable_error(err: dict, plan: object) -> str:
    """One pydantic error as a sentence the planner and the overlay can show.

    A volume over the tip limit becomes ``step 3 aspirate: volume 1500 µL >
    tip max 1000 µL``. Anything else keeps pydantic's message, prefixed with
    the step and field it belongs to.
    """
    loc = list(err.get("loc", ()))
    step_no = None
    op = None
    field_name = None
    if len(loc) >= 2 and loc[0] == "steps" and isinstance(loc[1], int):
        step_no = loc[1] + 1
        steps = plan.get("steps") if isinstance(plan, dict) else None
        if isinstance(steps, list) and loc[1] < len(steps) and isinstance(steps[loc[1]], dict):
            op = steps[loc[1]].get("op")
        for item in loc[2:]:
            if isinstance(item, str) and item in {"volume_ul", "tip_id", "source", "destination", "target"}:
                field_name = item
        if op is None:
            op = next((item for item in loc[2:] if isinstance(item, str) and item != field_name), None)
    where = ""
    if step_no is not None:
        where = f"step {step_no}" + (f" {op}" if op else "") + ": "
    value = err.get("input")
    kind = err.get("type")
    if field_name == "volume_ul" and isinstance(value, (int, float)) and not isinstance(value, bool):
        shown = f"{value:g}"
        if kind == "less_than_equal":
            return f"{where}volume {shown} \u00b5L > tip max {PIPETTE_MAX_UL:g} \u00b5L"
        if kind == "greater_than":
            return f"{where}volume {shown} \u00b5L must be above 0 \u00b5L"
    if kind == "extra_forbidden":
        return f"{where}{_path(loc, step_no)}unexpected field not allowed".replace("  ", " ")
    if kind == "missing":
        return f"{where}{_path(loc, step_no)}required field is missing".replace("  ", " ")
    if kind == "too_short" and not where:
        return f"{_path(loc, step_no)}must have at least one entry".replace("  ", " ")
    prefix = "" if where or not loc else _path(loc, step_no)
    return f"{where}{prefix}{err['msg']}"


def _path(loc: list, step_no: int | None) -> str:
    """``'volume_ul: '`` style path. Inside a step the ``steps``, index and op tag are dropped."""
    names = [str(item) for item in (loc[3:] if step_no is not None else loc)]
    return (".".join(names) + ": ") if names else ""
