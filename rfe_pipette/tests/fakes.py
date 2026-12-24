"""Test doubles. FakeWristVLM reads the drawn scene, not images: it only exercises the loop."""

from __future__ import annotations

import numpy as np

from rfe_pipette.wrist import WristReading


class FakeWristVLM:
    name = "fake"
    live = False

    def __init__(self, model, wrong_first: set | None = None):
        self.model = model
        self.calls = 0
        self.wrong_first = wrong_first or set()

    def check_wrist(self, image, tip_px=None, wells_px=None):
        import mujoco

        self.calls += 1
        tip = self.model.geom_rgba[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pipette_tip"), 3] > 0.5
        liq = self.model.geom_rgba[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pipette_tip_liquid"), 3] > 0.5
        discs = []
        for index, (name, (u, v)) in enumerate((wells_px or {}).items()):
            geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"liquid_{name}")
            if self.model.geom_rgba[geom, 3] > 0.5:
                discs.append((u - 10.0, v - 10.0, u + 10.0, v + 10.0))
        return WristReading(tip_present=bool(tip), tip_liquid=bool(liq), tip_box=None, discs=discs, model="fake", live=False)
