"""Protocol-to-plan pipette demo for a UR5e-scale arm in MuJoCo.

The cable-insertion policy in ``aic_solution`` is not used here. This package
is the task layer: protocol text, a cached step plan, a safety supervisor,
and a Cartesian impedance controller.
"""

from __future__ import annotations

import os

# Offscreen MuJoCo reads this at import time. Callers can still override it
# in the environment before starting Python. WSL2 notes are in the README.
os.environ.setdefault("MUJOCO_GL", "egl")

__version__ = "0.1.0"
