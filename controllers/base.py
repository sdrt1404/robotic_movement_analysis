"""
Abstract base class for all robot controllers.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class BaseController(ABC):
    """
    All controllers must implement compute_control.
    They receive the current (possibly noisy) robot state and the
    reference state at the current time step.
    """

    @abstractmethod
    def compute_control(
        self,
        state: np.ndarray,
        ref_state: np.ndarray,
        ref_v: float,
        ref_omega: float,
        dt: float,
    ) -> tuple[float, float]:
        """
        Compute (v, omega) given robot state and reference.

        Args:
            state:     Current robot state [x, y, theta] (may be noisy)
            ref_state: Reference state     [x_r, y_r, theta_r]
            ref_v:     Reference linear velocity
            ref_omega: Reference angular velocity
            dt:        Time step

        Returns:
            (v, omega) control commands
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable controller name."""
        ...
