"""
Streamlit sidebar: all user-facing controls.
Returns a settings dict consumed by app.py.
"""
from __future__ import annotations
import streamlit as st
from simulation.trajectories import TRAJECTORY_NAMES


def render_sidebar() -> dict:
    """
    Render the sidebar and return a dict with all settings.

    Returns:
        {
          controller, trajectory, sensor_noise, sensor_noise_std,
          actuator_noise, actuator_noise_std, T, dt,
          v_max, omega_max, speed_multiplier,
          compare_all, robustness, run, reset
        }
    """
    st.sidebar.title("⚙️ Configuration")

    # --- Controller ---
    st.sidebar.header("Controller")
    controller = st.sidebar.selectbox(
        "Control Method",
        ["PID", "Backstepping", "Neural Network"],
        help="Choose the trajectory-tracking algorithm.",
    )

    # --- Trajectory ---
    st.sidebar.header("Trajectory")
    trajectory = st.sidebar.selectbox(
        "Reference Trajectory",
        list(TRAJECTORY_NAMES.keys()),
        help="Circle (easy) → Figure Eight (medium) → Lissajous (hard)",
    )

    # --- Noise ---
    st.sidebar.header("Noise Settings")

    sensor_noise = st.sidebar.checkbox("Enable Sensor Noise", value=False)
    sensor_noise_std = 0.0
    if sensor_noise:
        sensor_noise_std = st.sidebar.slider(
            "Sensor Noise Level (σ)", 0.00, 1.00, 0.05, 0.01,
            help="Standard deviation of Gaussian noise added to robot measurements.",
        )

    actuator_noise = st.sidebar.checkbox("Enable Actuator Noise", value=False)
    actuator_noise_std = 0.0
    if actuator_noise:
        actuator_noise_std = st.sidebar.slider(
            "Actuator Noise Level (σ)", 0.00, 1.00, 0.05, 0.01,
            help="Standard deviation of Gaussian noise added to control commands.",
        )

    # --- Simulation parameters ---
    st.sidebar.header("Simulation Settings")
    T = st.sidebar.slider("Simulation Time [s]", 10.0, 120.0, 40.0, 5.0)
    dt = st.sidebar.select_slider(
        "Time Step [s]", options=[0.01, 0.02, 0.05, 0.1], value=0.05
    )
    v_max = st.sidebar.slider("Max Linear Velocity [m/s]", 0.5, 5.0, 2.0, 0.5)
    omega_max = st.sidebar.slider("Max Angular Velocity [rad/s]", 0.5, 5.0, 2.0, 0.5)
    speed_multiplier = st.sidebar.slider("Robot Speed Multiplier", 0.2, 3.0, 1.0, 0.1)

    # --- Modes ---
    st.sidebar.header("Analysis Modes")
    compare_all = st.sidebar.checkbox(
        "Compare All Controllers",
        value=False,
        help="Run PID, Backstepping, and Neural Network on identical conditions.",
    )
    robustness = st.sidebar.checkbox(
        "Run Robustness Analysis",
        value=False,
        help="Run 20 Monte Carlo simulations with random noise.",
    )

    # --- Action buttons ---
    st.sidebar.divider()
    col1, col2 = st.sidebar.columns(2)
    run = col1.button("▶ Start", type="primary", use_container_width=True)
    reset = col2.button("↺ Reset", use_container_width=True)

    return dict(
        controller=controller,
        trajectory=trajectory,
        sensor_noise=sensor_noise,
        sensor_noise_std=sensor_noise_std,
        actuator_noise=actuator_noise,
        actuator_noise_std=actuator_noise_std,
        T=T,
        dt=dt,
        v_max=v_max,
        omega_max=omega_max,
        speed_multiplier=speed_multiplier,
        compare_all=compare_all,
        robustness=robustness,
        run=run,
        reset=reset,
    )
