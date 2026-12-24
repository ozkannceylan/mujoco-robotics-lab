"""JSON-schema-shaped checks plus the physical ledger checks."""

from __future__ import annotations

import re

from rfe_pipette.protocol import PIPETTE_MAX_UL, SCHEMA_VERSION
from rfe_pipette.volumes import simulate, volumes_match_expected

_WELL = re.compile(r"^[A-H](?:[1-9]|1[0-2])$")
_TIP = re.compile(r"^T[1-8]$")
_OPS = {"pick_tip", "drop_tip", "move_to", "aspirate", "dispense"}


class PlanValidationError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors) if self.errors else "invalid plan")


def _target_ok(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return value in {"reservoir", "drop"} or bool(_TIP.match(value) or _WELL.match(value))


def _source_ok(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return value == "reservoir" or bool(_WELL.match(value))


def _volume_ok(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 < float(value) <= PIPETTE_MAX_UL


def schema_errors(plan: object) -> list[str]:
    """Structural checks matching ``schema/plan.schema.json``."""
    errors: list[str] = []
    if not isinstance(plan, dict):
        return ["plan must be a JSON object"]
    extra = set(plan) - {"protocol_id", "schema_version", "steps"}
    if extra:
        errors.append(f"unexpected plan fields: {sorted(extra)}")
    if not isinstance(plan.get("protocol_id"), str) or not plan.get("protocol_id"):
        errors.append("protocol_id must be a non-empty string")
    if plan.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}")
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        errors.append("steps must be a non-empty list")
        return errors
    allowed = {
        "pick_tip": {"op", "tip_id"},
        "drop_tip": {"op"},
        "move_to": {"op", "target"},
        "aspirate": {"op", "source", "volume_ul"},
        "dispense": {"op", "destination", "volume_ul"},
    }
    for index, step in enumerate(steps):
        prefix = f"steps[{index}]"
        if not isinstance(step, dict):
            errors.append(f"{prefix} must be an object")
            continue
        op = step.get("op")
        if op not in _OPS:
            errors.append(f"{prefix}.op must be one of {sorted(_OPS)}")
            continue
        unknown = set(step) - allowed[op]
        missing = allowed[op] - set(step)
        if unknown:
            errors.append(f"{prefix} unexpected fields {sorted(unknown)}")
        if missing:
            errors.append(f"{prefix} missing fields {sorted(missing)}")
            continue
        if op == "pick_tip" and not (isinstance(step["tip_id"], str) and _TIP.match(step["tip_id"])):
            errors.append(f"{prefix}.tip_id must match T1..T8")
        elif op == "move_to" and not _target_ok(step["target"]):
            errors.append(f"{prefix}.target is not a known labware id")
        elif op == "aspirate":
            if not _source_ok(step["source"]):
                errors.append(f"{prefix}.source is not the reservoir or a well")
            if not _volume_ok(step["volume_ul"]):
                errors.append(f"{prefix}.volume_ul must be in (0, {PIPETTE_MAX_UL:g}]")
        elif op == "dispense":
            if not (isinstance(step["destination"], str) and _WELL.match(step["destination"])):
                errors.append(f"{prefix}.destination must be a well id")
            if not _volume_ok(step["volume_ul"]):
                errors.append(f"{prefix}.volume_ul must be in (0, {PIPETTE_MAX_UL:g}]")
    return errors


def physical_errors(plan: dict) -> list[str]:
    """Tip state, capacity, and well/reservoir volume along the step list."""
    _final, errors = simulate(plan)
    return errors


def outcome_errors(plan: dict) -> list[str]:
    """The liquid simulation must land on the protocol's expected table."""
    structural = schema_errors(plan)
    if structural:
        return structural
    final, errors = simulate(plan)
    if errors:
        return errors
    if not volumes_match_expected(final):
        return ["simulated well volumes do not match the protocol expected table"]
    return []


def validate_plan(plan: object, *, check_outcome: bool = True) -> dict:
    """Raise ``PlanValidationError`` or return the plan object."""
    errors = schema_errors(plan)
    if errors:
        raise PlanValidationError(errors)
    assert isinstance(plan, dict)
    errors = outcome_errors(plan) if check_outcome else physical_errors(plan)
    if errors:
        raise PlanValidationError(errors)
    return plan
