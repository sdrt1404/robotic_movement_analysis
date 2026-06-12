"""
Reference trajectory generators.

Each trajectory returns arrays of (x, y, theta, v_ref, omega_ref)
sampled at times t = 0, dt, 2*dt, ... T.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class Trajectory:
    """Container for a reference trajectory."""
    name: str
    t: np.ndarray        # Time samples
    x: np.ndarray        # x position
    y: np.ndarray        # y position
    theta: np.ndarray    # Heading angle
    v: np.ndarray        # Reference linear velocity
    omega: np.ndarray    # Reference angular velocity


def _finite_diff_velocity(x: np.ndarray, y: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute v and omega from position arrays via finite differences."""
    dx = np.gradient(x, dt)
    dy = np.gradient(y, dt)

    v = np.sqrt(dx**2 + dy**2)
    theta = np.arctan2(dy, dx)
    omega = np.gradient(theta, dt)
    # Unwrap omega spikes caused by angle wrapping
    omega = np.clip(omega, -10.0, 10.0)
    return v, omega, theta


# ----------------------------------------------------------------------
# Trajectory 1 – Circle
# ----------------------------------------------------------------------
def circle_trajectory(T: float, dt: float, R: float = 2.0, speed: float = 1.0) -> Trajectory:
    """
    Circular trajectory with radius R.
    The robot completes as many laps as fit in time T.

    x(t) = R * cos(omega_c * t)
    y(t) = R * sin(omega_c * t)
    """
    t = np.arange(0.0, T, dt)
    omega_c = speed / R  # angular rate to keep arc-speed = speed

    x = R * np.cos(omega_c * t)
    y = R * np.sin(omega_c * t)
    v, omega, theta = _finite_diff_velocity(x, y, dt)

    return Trajectory(name="Circle", t=t, x=x, y=y, theta=theta, v=v, omega=omega)


# ----------------------------------------------------------------------
# Trajectory 2 – Figure Eight (Lemniscate of Bernoulli)
# ----------------------------------------------------------------------
def figure_eight_trajectory(T: float, dt: float, R: float = 2.0, speed: float = 1.0) -> Trajectory:
    """
    Figure-eight trajectory based on the lemniscate parametrisation.

    x(t) = R * sin(omega_c * t)
    y(t) = R * sin(2 * omega_c * t) / 2
    """
    t = np.arange(0.0, T, dt)
    period = 2.0 * np.pi / speed
    omega_c = 2.0 * np.pi / period

    x = R * np.sin(omega_c * t)
    y = R * np.sin(2.0 * omega_c * t) / 2.0
    v, omega, theta = _finite_diff_velocity(x, y, dt)

    return Trajectory(name="Figure Eight", t=t, x=x, y=y, theta=theta, v=v, omega=omega)


# ----------------------------------------------------------------------
# Trajectory 3 – Lissajous Curve  (noticeably harder curvature profile)
# ----------------------------------------------------------------------
def lissajous_trajectory(
    T: float,
    dt: float,
    A: float = 2.5,
    B: float = 2.0,
    a: float = 3.0,
    b: float = 2.0,
    delta: float = np.pi / 4.0,
    speed: float = 1.0,
) -> Trajectory:
    """
    Lissajous curve – continuously varying curvature, harder than a figure eight.

    x(t) = A * sin(a * omega_c * t + delta)
    y(t) = B * sin(b * omega_c * t)

    The 3:2 frequency ratio produces a complex looping pattern with
    rapidly-changing curvature that stresses any controller.
    """
    t = np.arange(0.0, T, dt)
    omega_c = speed / max(A, B)

    x = A * np.sin(a * omega_c * t + delta)
    y = B * np.sin(b * omega_c * t)
    v, omega, theta = _finite_diff_velocity(x, y, dt)

    return Trajectory(name="Lissajous Curve", t=t, x=x, y=y, theta=theta, v=v, omega=omega)


# ----------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------
TRAJECTORY_NAMES = {
    "Circle": circle_trajectory,
    "Figure Eight": figure_eight_trajectory,
    "Lissajous Curve": lissajous_trajectory,
}


def get_trajectory(name: str, T: float, dt: float, speed: float = 1.0) -> Trajectory:
    """Return a Trajectory object by name."""
    if name not in TRAJECTORY_NAMES:
        raise ValueError(f"Unknown trajectory: {name}. Choose from {list(TRAJECTORY_NAMES)}")
    return TRAJECTORY_NAMES[name](T=T, dt=dt, speed=speed)
