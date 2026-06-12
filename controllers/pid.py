"""
PID Controller for differential-drive robot trajectory tracking.

The controller computes a linear velocity command from the distance error
and an angular velocity command from the heading error, each with
independent PID gains.
"""
from __future__ import annotations
import numpy as np
from .base import BaseController


class PIDController(BaseController):
    """
    Decoupled PID controller for mobile robot path following.

    Errors are computed in the robot body frame using the standard
    tracking-error transformation:
        e_x     = cos(theta)*(x_r - x) + sin(theta)*(y_r - y)
        e_y     = -sin(theta)*(x_r - x) + cos(theta)*(y_r - y)
        e_theta = wrap(theta_r - theta)

    v     = ref_v  + Kp_v*e_x + Ki_v*integral(e_x) + Kd_v*d(e_x)/dt
    omega = ref_omega + Kp_w*e_theta + Ki_w*integral(e_theta) + Kd_w*d(e_theta)/dt
    """

    def __init__(
        self,
        Kp_v: float = 1.5,
        Ki_v: float = 0.05,
        Kd_v: float = 0.1,
        Kp_w: float = 3.0,
        Ki_w: float = 0.05,
        Kd_w: float = 0.2,
        v_max: float = 2.0,
        omega_max: float = 2.0,
    ) -> None:
        self.Kp_v = Kp_v
        self.Ki_v = Ki_v
        self.Kd_v = Kd_v
        self.Kp_w = Kp_w
        self.Ki_w = Ki_w
        self.Kd_w = Kd_w
        self.v_max = v_max
        self.omega_max = omega_max

        # Integrator and derivative memory
        self._int_ex: float = 0.0
        self._int_eth: float = 0.0
        self._prev_ex: float = 0.0
        self._prev_eth: float = 0.0

    @property
    def name(self) -> str:
        return "PID"

    def reset(self) -> None:
        self._int_ex = 0.0
        self._int_eth = 0.0
        self._prev_ex = 0.0
        self._prev_eth = 0.0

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

        # Transform to body frame
        e_x = np.cos(theta) * dx + np.sin(theta) * dy
        e_theta = float(np.arctan2(np.sin(theta_r - theta), np.cos(theta_r - theta)))

        # Integrate errors
        self._int_ex += e_x * dt
        self._int_eth += e_theta * dt

        # Derivative of errors
        d_ex = (e_x - self._prev_ex) / dt if dt > 0 else 0.0
        d_eth = (e_theta - self._prev_eth) / dt if dt > 0 else 0.0

        self._prev_ex = e_x
        self._prev_eth = e_theta

        # PID outputs
        v = ref_v + self.Kp_v * e_x + self.Ki_v * self._int_ex + self.Kd_v * d_ex
        omega = ref_omega + self.Kp_w * e_theta + self.Ki_w * self._int_eth + self.Kd_w * d_eth

        v = float(np.clip(v, -self.v_max, self.v_max))
        omega = float(np.clip(omega, -self.omega_max, self.omega_max))
        return v, omega
