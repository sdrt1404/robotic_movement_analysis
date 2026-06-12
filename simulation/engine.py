"""
Core simulation engine.

Runs a single closed-loop simulation and returns a SimResult dataclass.
"""
from __future__ import annotations
import time
import numpy as np
from dataclasses import dataclass, field

from robot.differential_drive import DifferentialDriveRobot
from controllers.base import BaseController
from simulation.trajectories import Trajectory


@dataclass
class SimResult:
    """All data recorded from one simulation run."""
    controller_name: str
    trajectory_name: str

    # Time
    t: np.ndarray

    # True robot path
    x_true: np.ndarray
    y_true: np.ndarray
    theta_true: np.ndarray

    # Reference path
    x_ref: np.ndarray
    y_ref: np.ndarray
    theta_ref: np.ndarray

    # Recorded commands
    v_cmd: np.ndarray
    omega_cmd: np.ndarray

    # Errors (against true state)
    dist_error: np.ndarray
    angle_error: np.ndarray

    # Scalar metrics
    rmse: float
    max_error: float
    mean_error: float
    min_error: float
    exec_time: float   # wall-clock seconds

    # Noise settings used
    sensor_noise_std: float = 0.0
    actuator_noise_std: float = 0.0


def run_simulation(
    controller: BaseController,
    trajectory: Trajectory,
    dt: float,
    v_max: float,
    omega_max: float,
    sensor_noise_std: float = 0.0,
    actuator_noise_std: float = 0.0,
    speed_multiplier: float = 1.0,
) -> SimResult:
    """
    Run one closed-loop simulation episode.

    The robot starts at the first point of the trajectory.
    Sensor noise is applied only to the measurement passed to the controller.
    Actuator noise is applied inside the robot's step() method.
    RMSE is always computed using the true (noise-free) robot state.

    Args:
        controller:          An instantiated controller object
        trajectory:          Reference Trajectory to follow
        dt:                  Time step [s]
        v_max:               Max linear velocity
        omega_max:           Max angular velocity
        sensor_noise_std:    Std-dev of sensor noise
        actuator_noise_std:  Std-dev of actuator noise
        speed_multiplier:    Scale reference velocities

    Returns:
        SimResult with all recorded data and metrics
    """
    N = len(trajectory.t)

    # Initialise robot at first trajectory point
    robot = DifferentialDriveRobot(
        x0=trajectory.x[0],
        y0=trajectory.y[0],
        theta0=trajectory.theta[0],
        v_max=v_max,
        omega_max=omega_max,
    )

    # Storage arrays
    x_true = np.zeros(N)
    y_true = np.zeros(N)
    theta_true = np.zeros(N)
    v_cmd = np.zeros(N)
    omega_cmd = np.zeros(N)

    t0 = time.perf_counter()

    for i in range(N):
        # Record true state
        x_true[i], y_true[i], theta_true[i] = robot.state

        # Noisy measurement → used by controller
        measured = robot.get_noisy_measurement(sensor_noise_std)

        # Reference at this step
        ref_state = np.array([trajectory.x[i], trajectory.y[i], trajectory.theta[i]])
        ref_v = trajectory.v[i] * speed_multiplier
        ref_omega = trajectory.omega[i] * speed_multiplier

        # Controller computes command based on (possibly noisy) state
        v, omega = controller.compute_control(measured, ref_state, ref_v, ref_omega, dt)
        v_cmd[i] = v
        omega_cmd[i] = omega

        # Advance robot (actuator noise applied internally)
        if i < N - 1:
            robot.step(v, omega, dt, actuator_noise_std)

    exec_time = time.perf_counter() - t0

    # Error metrics – always versus true state
    dist_error = np.sqrt(
        (trajectory.x - x_true) ** 2 + (trajectory.y - y_true) ** 2
    )
    angle_error = np.abs(
        np.arctan2(
            np.sin(trajectory.theta - theta_true),
            np.cos(trajectory.theta - theta_true),
        )
    )

    rmse = float(np.sqrt(np.mean(dist_error ** 2)))
    max_error = float(np.max(dist_error))
    mean_error = float(np.mean(dist_error))
    min_error = float(np.min(dist_error))

    return SimResult(
        controller_name=controller.name,
        trajectory_name=trajectory.name,
        t=trajectory.t.copy(),
        x_true=x_true,
        y_true=y_true,
        theta_true=theta_true,
        x_ref=trajectory.x.copy(),
        y_ref=trajectory.y.copy(),
        theta_ref=trajectory.theta.copy(),
        v_cmd=v_cmd,
        omega_cmd=omega_cmd,
        dist_error=dist_error,
        angle_error=angle_error,
        rmse=rmse,
        max_error=max_error,
        mean_error=mean_error,
        min_error=min_error,
        exec_time=exec_time,
        sensor_noise_std=sensor_noise_std,
        actuator_noise_std=actuator_noise_std,
    )
