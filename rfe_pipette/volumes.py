"""Abstract liquid ledger. Wells store a volume and a concentration."""

from __future__ import annotations

from rfe_pipette.protocol import (
    COLS,
    DILUENT_UL,
    EXPECTED_WELLS,
    PIPETTE_MAX_UL,
    RESERVOIR_CONC,
    RESERVOIR_INIT_UL,
    ROWS,
    SERIAL_WELLS,
)

# Minimum well volume (µL) considered filled across vision/eval/reflection checks
# (matches scene.set_liquids, which hides liquid columns below 1.0 µL).
WELL_FILLED_UL = 1.0


def initial_state() -> dict:
    wells = {
        f"{row}{col}": {"volume_ul": 0.0, "concentration": 0.0}
        for row in ROWS
        for col in COLS
    }
    for well in SERIAL_WELLS:
        if well == "A1":
            continue
        wells[well] = {"volume_ul": DILUENT_UL, "concentration": 0.0}
    return {
        "reservoir_ul": RESERVOIR_INIT_UL,
        "reservoir_conc": RESERVOIR_CONC,
        "pipette_ul": 0.0,
        "pipette_conc": 0.0,
        "has_tip": False,
        "wells": wells,
    }


def _mix(vol_a: float, conc_a: float, vol_b: float, conc_b: float) -> float:
    total = vol_a + vol_b
    if total <= 0.0:
        return 0.0
    return (vol_a * conc_a + vol_b * conc_b) / total


def apply_step(state: dict, step: dict) -> str | None:
    """Apply one plan step to ``state``. Return an error string, or None.

    The state is unchanged when an error is returned.
    """
    op = step["op"]
    if op == "move_to":
        return None
    if op == "pick_tip":
        if state["has_tip"]:
            return "pick_tip while a tip is already mounted"
        state["has_tip"] = True
        return None
    if op == "drop_tip":
        if not state["has_tip"]:
            return "drop_tip with no tip mounted"
        if state["pipette_ul"] > 1e-6:
            return "drop_tip while the tip still holds liquid"
        state["has_tip"] = False
        return None
    if op == "aspirate":
        return _aspirate(state, step["source"], float(step["volume_ul"]))
    if op == "dispense":
        return _dispense(state, step["destination"], float(step["volume_ul"]))
    return f"unknown op {op}"


def _aspirate(state: dict, source: str, volume: float) -> str | None:
    if not state["has_tip"]:
        return "aspirate without a tip"
    if volume <= 0.0 or volume > PIPETTE_MAX_UL:
        return f"aspirate volume {volume} uL is outside (0, {PIPETTE_MAX_UL}]"
    if state["pipette_ul"] + volume > PIPETTE_MAX_UL + 1e-6:
        return "aspirate would exceed the 1000 uL tip capacity"
    if source == "reservoir":
        if state["reservoir_ul"] + 1e-6 < volume:
            return "reservoir does not hold that volume"
        conc = state["reservoir_conc"]
        state["reservoir_ul"] -= volume
    else:
        well = state["wells"].get(source)
        if well is None:
            return f"unknown source {source}"
        if well["volume_ul"] + 1e-6 < volume:
            return f"{source} does not hold {volume} uL"
        conc = well["concentration"]
        well["volume_ul"] -= volume
    state["pipette_conc"] = _mix(state["pipette_ul"], state["pipette_conc"], volume, conc)
    state["pipette_ul"] += volume
    return None


def _dispense(state: dict, destination: str, volume: float) -> str | None:
    if not state["has_tip"]:
        return "dispense without a tip"
    if volume <= 0.0 or volume > PIPETTE_MAX_UL:
        return f"dispense volume {volume} uL is outside (0, {PIPETTE_MAX_UL}]"
    if state["pipette_ul"] + 1e-6 < volume:
        return "dispense exceeds the volume currently in the tip"
    well = state["wells"].get(destination)
    if well is None:
        return f"unknown destination {destination}"
    conc = state["pipette_conc"]
    well["concentration"] = _mix(well["volume_ul"], well["concentration"], volume, conc)
    well["volume_ul"] += volume
    state["pipette_ul"] -= volume
    if state["pipette_ul"] <= 1e-6:
        state["pipette_ul"] = 0.0
        state["pipette_conc"] = 0.0
    return None


def simulate(plan: dict, state: dict | None = None) -> tuple[dict, list[str]]:
    """Return ``(final_state, errors)``. Stops at the first physical error."""
    state = initial_state() if state is None else state
    errors: list[str] = []
    for index, step in enumerate(plan["steps"]):
        message = apply_step(state, step)
        if message:
            errors.append(f"step {index} ({step['op']}): {message}")
            break
    return state, errors


def serial_well_view(state: dict) -> dict:
    return {
        well: {
            "volume_ul": state["wells"][well]["volume_ul"],
            "concentration": state["wells"][well]["concentration"],
        }
        for well in EXPECTED_WELLS
    }


def volumes_match_expected(state: dict, atol_ul: float = 1e-6, atol_conc: float = 1e-9) -> bool:
    for well, expected in EXPECTED_WELLS.items():
        got = state["wells"][well]
        if abs(got["volume_ul"] - expected["volume_ul"]) > atol_ul:
            return False
        if abs(got["concentration"] - expected["concentration"]) > atol_conc:
            return False
    if abs(state["pipette_ul"]) > atol_ul or state["has_tip"]:
        return False
    if abs(state["reservoir_ul"] - (RESERVOIR_INIT_UL - 200.0)) > atol_ul:
        return False
    return True
