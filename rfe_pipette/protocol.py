"""Shipped serial-dilution protocol and the reference step plan."""

from __future__ import annotations

from pathlib import Path

PROTOCOL_PATH = Path(__file__).resolve().parent / "protocol" / "serial_dilution.md"
SCHEMA_VERSION = "1.0"
PROTOCOL_ID = "serial_dilution_row_a_v1"

PIPETTE_MAX_UL = 1000.0
RESERVOIR_INIT_UL = 50_000.0
RESERVOIR_CONC = 1.0
DILUENT_UL = 100.0
ROWS = "ABCDEFGH"
COLS = range(1, 13)
SERIAL_WELLS = tuple(f"A{i}" for i in range(1, 7))

# Documented in protocol/serial_dilution.md. Fractions stay exact in binary
# for these powers of two.
EXPECTED_WELLS = {
    "A1": {"volume_ul": 100.0, "concentration": 1.0},
    "A2": {"volume_ul": 100.0, "concentration": 0.5},
    "A3": {"volume_ul": 100.0, "concentration": 0.25},
    "A4": {"volume_ul": 100.0, "concentration": 0.125},
    "A5": {"volume_ul": 100.0, "concentration": 0.0625},
    "A6": {"volume_ul": 200.0, "concentration": 0.03125},
}


def load_protocol_text() -> str:
    return PROTOCOL_PATH.read_text(encoding="utf-8")


def well_id(row: str, col: int) -> str:
    if row not in ROWS or col not in COLS:
        raise KeyError(f"not a 96-well address: {row}{col}")
    return f"{row}{col}"


def reference_plan() -> dict:
    """Typed step list for the shipped protocol.

    The mock provider and the committed cache both return this object. An
    online model is asked for the same shape (see ``providers.SYSTEM_PROMPT``).
    """
    steps: list[dict] = [
        {"op": "pick_tip", "tip_id": "T1"},
        {"op": "move_to", "target": "reservoir"},
        {"op": "aspirate", "source": "reservoir", "volume_ul": 200},
        {"op": "move_to", "target": "A1"},
        {"op": "dispense", "destination": "A1", "volume_ul": 200},
    ]
    for src, dst in (("A1", "A2"), ("A2", "A3"), ("A3", "A4"), ("A4", "A5"), ("A5", "A6")):
        steps.append({"op": "aspirate", "source": src, "volume_ul": 100})
        steps.append({"op": "dispense", "destination": dst, "volume_ul": 100})
    steps.append({"op": "move_to", "target": "drop"})
    steps.append({"op": "drop_tip"})
    return {
        "protocol_id": PROTOCOL_ID,
        "schema_version": SCHEMA_VERSION,
        "steps": steps,
    }


def step_label(step: dict) -> str:
    op = step.get("op", "?")
    if op == "pick_tip":
        return f"pick_tip {step.get('tip_id', '')}".strip()
    if op == "drop_tip":
        return "drop_tip"
    if op == "move_to":
        return f"move_to {step.get('target', '')}".strip()
    if op == "aspirate":
        return f"aspirate {float(step.get('volume_ul', 0)):.0f} uL {step.get('source', '')}".strip()
    if op == "dispense":
        return (
            f"dispense {float(step.get('volume_ul', 0)):.0f} uL "
            f"{step.get('destination', '')}"
        ).strip()
    return op
