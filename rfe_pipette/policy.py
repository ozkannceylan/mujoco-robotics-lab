"""VLA slot. The shipped policy is the deterministic impedance controller.

A learned policy can replace :class:`DeterministicImpedancePolicy` later.
It has to expose the same four calls the executor already makes: reset,
begin a segment, one physics step toward a Cartesian point, and read the
tip position. Nothing in the planner or the checker depends on which
implementation is installed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Policy(ABC):
    """Typed controller slot. The default name is shown on the demo overlay."""

    name: str

    @abstractmethod
    def reset(self, q_posture: np.ndarray) -> None:
        """Hold ``q_posture`` as the nullspace posture and clear integrators."""

    @abstractmethod
    def begin_segment(self) -> None:
        """Reset per-step contact and integrator state."""

    @abstractmethod
    def step(self, x_des: np.ndarray) -> str | None:
        """One physics tick toward ``x_des``. Return a halt reason, or None."""

    @abstractmethod
    def tip_pos(self) -> np.ndarray:
        """Current tip position in the base frame."""

    @abstractmethod
    def current_manipulability(self) -> float:
        """Yoshikawa measure at the current pose."""


class DeterministicImpedancePolicy(Policy):
    """Cartesian impedance on the UR5e. This is the default VLA-slot implementation.

    Reads of controller state (peak force, the supervisor, joint torques)
    fall through to the wrapped controller. A learned policy would not do
    that; the executor only requires the methods declared on :class:`Policy`.
    """

    name = "deterministic (VLA slot)"

    def __init__(self, controller) -> None:
        self.controller = controller

    def __getattr__(self, item):
        return getattr(self.controller, item)

    def reset(self, q_posture: np.ndarray) -> None:
        self.controller.reset(q_posture)

    def begin_segment(self) -> None:
        self.controller.begin_segment()

    def step(self, x_des: np.ndarray) -> str | None:
        return self.controller.step(x_des)

    def tip_pos(self) -> np.ndarray:
        return self.controller.tip_pos()

    def current_manipulability(self) -> float:
        return self.controller.current_manipulability()


OVERLAY_POLICY = "Policy: deterministic (VLA slot)"
