"""
Differential-drive mobile robot kinematic model.
Uses Euler integration of the standard unicycle equations.
"""
from __future__ import annotations
import numpy as np


class DifferentialDriveRobot:
    """
    Differential-drive (unicycle) robot model.

    State: [x, y, theta]
    Input: [v (linear velocity), omega (angular velocity)]

    Kinematics:
        x_dot     = v * cos(theta)
        y_dot     = v * sin(theta)
        theta_dot = omega
    """

    def __init__(
        self,
        x0: float = 0.0,
        y0: float = 0.0,
        theta0: float = 0.0,
        v_max: float = 2.0,
        omega_max: float = 2.0,
    ) -> None:
        self.x0 = x0
        self.y0 = y0
        self.theta0 = theta0
        self.v_max = v_max
        self.omega_max = omega_max
        self.reset()

    # ------------------------------------------------------------------
    # State access
    # ------------------------------------------------------------------
    @property
    def state(self) -> np.ndarray:
        return np.array([self.x, self.y, self.theta])

    def reset(self) -> None:
        self.x = self.x0
        self.y = self.y0
        self.theta = self.theta0

    # ------------------------------------------------------------------
    # Dynamics
    # ------------------------------------------------------------------
    def step(
        self,
        v: float,
        omega: float,
        dt: float,
        actuator_noise_std: float = 0.0,
    ) -> np.ndarray:
        """
        Advance the robot one time step with Euler integration.

        Actuator noise is added to the control inputs before integration
        so that it affects the true state trajectory.

        Args:
            v:                  Commanded linear velocity  [m/s]
            omega:              Commanded angular velocity [rad/s]
            dt:                 Time step                 [s]
            actuator_noise_std: Std-dev of Gaussian noise on controls

        Returns:
            New true state [x, y, theta]
        """
        # Clamp inputs
        v = float(np.clip(v, -self.v_max, self.v_max))
        omega = float(np.clip(omega, -self.omega_max, self.omega_max))

        # Actuator noise corrupts the executed command
        if actuator_noise_std > 0.0:
            v += np.random.normal(0.0, actuator_noise_std)
            omega += np.random.normal(0.0, actuator_noise_std)

        # Euler integration
        self.x += v * np.cos(self.theta) * dt
        self.y += v * np.sin(self.theta) * dt
        self.theta += omega * dt

        # Wrap angle to [-pi, pi]
        self.theta = float(np.arctan2(np.sin(self.theta), np.cos(self.theta)))

        return self.state.copy()

    def get_noisy_measurement(self, sensor_noise_std: float = 0.0) -> np.ndarray:
        """
        Return the current state with optional sensor noise.
        RMSE should always be computed against the true state, not this.

        Args:
            sensor_noise_std: Std-dev of Gaussian noise added to x, y, theta

        Returns:
            Noisy measurement of [x, y, theta]
        """
        if sensor_noise_std <= 0.0:
            return self.state.copy()

        noise = np.random.normal(0.0, sensor_noise_std, size=3)
        noisy = self.state + noise
        noisy[2] = float(np.arctan2(np.sin(noisy[2]), np.cos(noisy[2])))
        return noisy
