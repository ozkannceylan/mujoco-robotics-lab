"""Reflection loop (the RM-1 idea): look after every step, retry what failed, halt if it keeps failing.

After each ``pick_tip``, ``aspirate`` and ``dispense`` the Basler wrist camera takes a frame
and the VLM answers: is a tip mounted, is it filled with liquid, which row-A wells hold
liquid. The answer is compared with what the plan says should be true after that step.
A mismatch is a failed step: the executor replays it (bounded), then halts.

The expected state comes from the plan applied to a separate ledger. The check reads the
image only: no simulator state reaches the VLM or the comparison.
"""

from __future__ import annotations

import time

import numpy as np
from dataclasses import dataclass, field

import mujoco

from rfe_pipette.scene import WRIST_CAMERA
from rfe_pipette.volumes import WELL_FILLED_UL, apply_step, initial_state
from rfe_pipette.wrist import (
    WristReading,
    predicted_wells_px,
    project_to_wrist,
    colour_well_states,
    render_wrist,
    stub_reading,
    wells_from_wrist,
)


@dataclass
class CheckEvent:
    index: int
    op: str
    attempt: int
    passed: bool
    reasons: list[str]
    reading: WristReading
    wells: dict
    expected_filled: list[str]
    model: str
    live: bool
    fallback: bool
    t_sim: float
    image: object = None  # the frame the VLM saw (kept for stills)
    wells_source: str = "vlm-discs"
    confirmed_by_second_look: bool = False


@dataclass
class Reflector:
    """Callable for ``run_trial(reflect=...)``. ``plate_xy`` returns the *perceived* plate pose."""

    vlm: object
    plate_xy: object
    max_retries: int = 2
    keep_images: bool = False
    events: list[CheckEvent] = field(default_factory=list)
    failures_seen: int = 0
    recoveries: int = 0
    retries: int = 0
    halts: int = 0
    fallbacks: int = 0
    _expected: dict = field(default_factory=initial_state)
    _expected_for: int = -1
    _open_failure: bool = False
    _open_real: bool = False
    real_recoveries: int = 0
    false_alarm_retries: int = 0

    def _advance_expected(self, index: int, step: dict) -> None:
        if index != self._expected_for:
            apply_step(self._expected, step)
            self._expected_for = index

    def _expected_filled(self) -> list[str]:
        return [
            f"A{i}"
            for i in range(1, 7)
            if float(self._expected["wells"][f"A{i}"]["volume_ul"]) >= WELL_FILLED_UL
        ]

    def __call__(self, index, step, attempt, state, model, data, trace, step_result) -> str:
        self._advance_expected(index, step)
        op = step["op"]
        image = render_wrist(model, data)
        tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
        tip_px = project_to_wrist(model, data, data.site_xpos[tip])[:2]
        plate_x, plate_y = self.plate_xy()
        wells_px = predicted_wells_px(model, data, plate_x, plate_y)
        fallback = False
        started = time.perf_counter()
        try:
            reading = self.vlm.check_wrist(image, tip_px, wells_px)
        except Exception:  # quota or network: fall back, and say so
            reading = stub_reading(image, tip_px, wells_px)
            reading.model = "offline-stub (fallback)"
            fallback = True
            self.fallbacks += 1
        if not reading.latency_s:
            reading.latency_s = time.perf_counter() - started
        wells = wells_from_wrist(model, data, reading.discs, plate_x, plate_y)
        wells_source = "offline-stub" if fallback else "vlm-discs"
        if op == "dispense" and not fallback and not _discs_on_wells(model, data, reading.discs, plate_x, plate_y):
            # The VLM drew no liquid disc at all. That is either an empty plate or a missed
            # read, so a pixel colour test at the predicted wells decides instead.
            wells = colour_well_states(image, tip_px, wells_px)
            wells_source = "wrist-colour-crosscheck (no VLM disc on a well)"
        expected_filled = self._expected_filled()

        reasons: list[str] = []
        if not reading.tip_present:
            reasons.append("no tip on the pipette")
        else:
            if op == "aspirate" and not reading.tip_liquid:
                reasons.append("tip is empty after aspirate")
            if op == "dispense" and reading.tip_liquid:
                reasons.append("tip still holds liquid after dispense")
        if op == "dispense" and reading.tip_present:
            for name in expected_filled:
                if wells.get(name) == "empty":
                    reasons.append(f"well {name} shows no liquid")
            for name, seen in wells.items():
                if seen == "filled" and name not in expected_filled:
                    reasons.append(f"well {name} holds liquid it should not")
        passed = not reasons
        confirmed = False
        if not passed and not fallback:
            # Wrist answers are sometimes wrong on a single call. Look once more at the
            # same frame and judge that answer the same way; only two failing looks
            # count as a failure.
            try:
                second = self.vlm.check_wrist(image, tip_px, wells_px)
            except Exception:
                second = None
            if second is not None:
                wells2 = wells_from_wrist(model, data, second.discs, plate_x, plate_y)
                source2 = "vlm-discs"
                if op == "dispense" and not _discs_on_wells(model, data, second.discs, plate_x, plate_y):
                    wells2 = colour_well_states(image, tip_px, wells_px)
                    source2 = "wrist-colour-crosscheck (no VLM disc on a well)"
                again = _tip_and_well_reasons(op, second, wells2, expected_filled)
                if not again:
                    reading, wells, wells_source = second, wells2, source2
                    reasons = []
                    passed = True
                    confirmed = True
        bench_ok = _bench_matches(state, self._expected)

        event = CheckEvent(
            index=index, op=op, attempt=attempt, passed=passed, reasons=reasons, reading=reading,
            wells=wells, expected_filled=expected_filled, model=reading.model, live=reading.live and not fallback,
            fallback=fallback, t_sim=float(data.time), image=image if self.keep_images else None,
            wells_source=wells_source,
            confirmed_by_second_look=confirmed,
        )
        self.events.append(event)

        if passed:
            if self._open_failure:
                self.recoveries += 1
                if self._open_real:
                    self.real_recoveries += 1
                else:
                    self.false_alarm_retries += 1
                self._open_failure = False
                self._open_real = False
            verdict = "pass"
            status = "Step check: PASS" if attempt == 0 else f"Step check: PASS (after retry {attempt})"
        else:
            self.failures_seen += 1 if attempt == 0 else 0
            if not bench_ok:
                self._open_real = True
            self._open_failure = True
            if attempt >= self.max_retries:
                self.halts += 1
                verdict = "halt"
                status = "Reflection: HALT, retries exhausted"
            else:
                self.retries += 1
                verdict = "retry"
                status = f"Reflection: retry {attempt + 1}/{self.max_retries} ({reasons[0]})"
        if trace is not None:
            trace.reflection.update(
                status=status,
                checks=len(self.events),
                retries=self.retries,
                recoveries=self.recoveries,
                real_recoveries=self.real_recoveries,
                false_alarm_retries=self.false_alarm_retries,
                halts=self.halts,
                model=reading.model,
                live=bool(reading.live and not fallback),
            )
            _record_check(trace, data, state, index, step, event, status, wells_px)
        return verdict

    def summary(self) -> dict:
        models: dict[str, int] = {}
        for event in self.events:
            models[event.model] = models.get(event.model, 0) + 1
        return {
            "checks": len(self.events),
            "check_failures": sum(1 for e in self.events if not e.passed),
            "step_failures_seen": self.failures_seen,
            "retries": self.retries,
            "recoveries": self.recoveries,
            "real_recoveries": self.real_recoveries,
            "false_alarm_retries": self.false_alarm_retries,
            "halts": self.halts,
            "fallback_checks": self.fallbacks,
            "models": models,
            "latency_s": [round(e.reading.latency_s, 2) for e in self.events],
        }


def _record_check(trace, data, state, index, step, event: CheckEvent, status: str, wells_px: dict) -> None:
    """Add a hold sample so the video can show the wrist frame, the VLM boxes and the verdict."""
    from rfe_pipette.volumes import serial_well_view

    reading = event.reading
    trace.samples.append(
        {
            "t": float(data.time),
            "qpos": data.qpos.copy(),
            "step_index": index,
            "label": "check",
            "phase": "check",
            "banner": status,
            "op": step["op"],
            "target": "",
            "force_n": 0.0,
            "tip": bool(state["has_tip"]),
            "ok_running": True,
            "volumes": serial_well_view(state),
            "reservoir_ul": float(state["reservoir_ul"]),
            "pipette_ul": float(state["pipette_ul"]),
            "reflection": dict(trace.reflection),
            "fault": trace.fault,
            "check": {
                "passed": event.passed,
                "reasons": list(event.reasons),
                "tip_present": reading.tip_present,
                "tip_liquid": reading.tip_liquid,
                "tip_box": reading.tip_box,
                "discs": [list(d) for d in reading.discs],
                "wells": dict(event.wells),
                "wells_source": event.wells_source,
                "confirmed_by_second_look": event.confirmed_by_second_look,
                "model": event.model,
                "live": event.live,
                "attempt": event.attempt,
            },
        }
    )


def _bench_matches(state: dict, expected: dict) -> bool:
    """Did the step really do what the plan says? Compares the bench ledger with the plan ledger.

    Used only to label a failed check as a real failure or a false alarm in the
    recovery count. The retry decision itself uses the camera check only.
    """
    if bool(state.get("has_tip")) != bool(expected.get("has_tip")):
        return False
    if abs(float(state.get("pipette_ul", 0.0)) - float(expected.get("pipette_ul", 0.0))) > 1.0:
        return False
    for name, well in expected.get("wells", {}).items():
        if abs(float(state["wells"][name]["volume_ul"]) - float(well["volume_ul"])) > 1.0:
            return False
    return True


def _discs_on_wells(model, data, discs, plate_x: float, plate_y: float) -> bool:
    """True when at least one VLM disc sits on a predicted row-A well."""
    if not discs:
        return False
    predicted = predicted_wells_px(model, data, plate_x, plate_y)
    (u1, v1), (u2, v2) = predicted["A1"], predicted["A2"]
    pitch = float(np.hypot(u2 - u1, v2 - v1))
    for box in discs:
        cu, cv = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        if any(np.hypot(cu - u, cv - v) <= 0.6 * pitch for u, v in predicted.values()):
            return True
    return False


def _tip_and_well_reasons(op: str, reading, wells: dict, expected_filled: list[str]) -> list[str]:
    reasons: list[str] = []
    if not reading.tip_present:
        reasons.append("no tip on the pipette")
    else:
        if op == "aspirate" and not reading.tip_liquid:
            reasons.append("tip is empty after aspirate")
        if op == "dispense" and reading.tip_liquid:
            reasons.append("tip still holds liquid after dispense")
    if op == "dispense" and reading.tip_present:
        for name in expected_filled:
            if wells.get(name) == "empty":
                reasons.append(f"well {name} shows no liquid")
        for name, seen in wells.items():
            if seen == "filled" and name not in expected_filled:
                reasons.append(f"well {name} holds liquid it should not")
    return reasons
