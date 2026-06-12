"""
Backstepping (Lyapunov-based) Controller for differential-drive robots.

Reference:
    Kanayama et al. (1990) – A stable tracking control method for an
    autonomous mobile robot.

The control law is derived from a Lyapunov function candidate
V = 0.5*(e_x^2 + e_y^2) + (1/k3)*(1 - cos(e_theta))
which guarantees asymptotic stability when k1, k2, k3 > 0.

Control law (body-frame errors):
    v     = ref_v*cos(e_theta) + k1*e_x
    omega = ref_omega + ref_v*(k2*e_y + k3*sin(e_theta))
"""
from __future__ import annotations
import numpy as np
from .base import BaseController


class BacksteppingController(BaseController):
    """
    Lyapunov-based backstepping controller.

    Guarantees global asymptotic stability (in the ideal noise-free case)
    for any smooth reference trajectory with bounded velocities.
    """

    def __init__(
        self,
        k1: float = 1.0,
        k2: float = 5.0,
        k3: float = 5.0,
        v_max: float = 2.0,
        omega_max: float = 2.0,
    ) -> None:
        """
        Args:
            k1: Gain on longitudinal position error
            k2: Gain on lateral position error (lateral correction via omega)
            k3: Gain on heading error
        """
        self.k1 = k1
        self.k2 = k2
        self.k3 = k3
        self.v_max = v_max
        self.omega_max = omega_max

    @property
    def name(self) -> str:
        return "Backstepping"

    def compute_control(
        self,
        state: np.ndarray,
        ref_state: np.ndarray,
        ref_v: float,
        ref_omega: float,
        dt: float,
    ) -> tuple[float, float]:
        x, y, theta = state
        x_r, y_r, theta_r = ref_state

        dx = x_r - x
        dy = y_r - y

        # Tracking errors in the body frame of the reference
        e_x = np.cos(theta_r) * dx + np.sin(theta_r) * dy
        e_y = -np.sin(theta_r) * dx + np.cos(theta_r) * dy
        e_theta = float(np.arctan2(np.sin(theta_r - theta), np.cos(theta_r - theta)))

        # Lyapunov-based control law
        v = ref_v * np.cos(e_theta) + self.k1 * e_x
        omega = ref_omega + ref_v * (self.k2 * e_y + self.k3 * np.sin(e_theta))

        v = float(np.clip(v, -self.v_max, self.v_max))
        omega = float(np.clip(omega, -self.omega_max, self.omega_max))
        return v, omega
