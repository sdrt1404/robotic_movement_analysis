"""
app.py – entry point.

Run with:
    streamlit run app.py
"""
from __future__ import annotations
import sys
import os

# Make sub-packages importable without installation
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import streamlit as st

from ui.sidebar import render_sidebar
from ui.results import show_single_result, show_comparison, show_robustness
from simulation.trajectories import get_trajectory
from simulation.engine import run_simulation
from controllers.pid import PIDController
from controllers.backstepping import BacksteppingController
from controllers.neural_network import NeuralNetworkController
from utils.controller_info import CONTROLLER_INFO

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Robot Control Comparator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Minimal custom CSS for a cleaner look
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; }
        h1 { color: #1E3A5F; }
        h2, h3 { color: #2563EB; }
        .stMetric label { font-size: 0.78rem !important; color: #6B7280; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.title("🤖 Mobile Robot Control Methods — Research Platform")
st.markdown(
    "**Bachelor's Thesis** · Comparative Analysis of Classical, Nonlinear, "
    "and Neural Network Control Approaches for Differential-Drive Robots."
)
st.divider()

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
cfg = render_sidebar()

# ------------------------------------------------------------------
# Reset
# ------------------------------------------------------------------
if cfg["reset"]:
    st.session_state.pop("result", None)
    st.session_state.pop("comparison_results", None)
    st.session_state.pop("robustness_data", None)
    st.rerun()

# ------------------------------------------------------------------
# Controller info panel (always visible)
# ------------------------------------------------------------------
info = CONTROLLER_INFO[cfg["controller"]]
with st.expander(f"📖 About the **{cfg['controller']}** Controller", expanded=True):
    st.markdown(f"**Overview:** {info['short']}")
    col_eq, col_lists = st.columns([3, 2])
    with col_eq:
        st.markdown("**Mathematical Formulation**")
        st.markdown(info["math"])
    with col_lists:
        st.markdown("**Advantages**")
        for a in info["advantages"]:
            st.markdown(f"✅ {a}")
        st.markdown("**Disadvantages**")
        for d in info["disadvantages"]:
            st.markdown(f"⚠️ {d}")
        st.markdown("**Typical Applications**")
        for ap in info["applications"]:
            st.markdown(f"🔹 {ap}")

st.divider()

# ------------------------------------------------------------------
# Helper: build controller instance
# ------------------------------------------------------------------
def _make_controller(name: str, v_max: float, omega_max: float):
    if name == "PID":
        return PIDController(v_max=v_max, omega_max=omega_max)
    if name == "Backstepping":
        return BacksteppingController(v_max=v_max, omega_max=omega_max)
    if name == "Neural Network":
        return NeuralNetworkController(v_max=v_max, omega_max=omega_max)
    raise ValueError(f"Unknown controller: {name}")


# ------------------------------------------------------------------
# Run simulation(s)
# ------------------------------------------------------------------
if cfg["run"]:
    v_max = cfg["v_max"]
    omega_max = cfg["omega_max"]
    dt = cfg["dt"]
    T = cfg["T"]
    speed_mul = cfg["speed_multiplier"]
    snoise = cfg["sensor_noise_std"] if cfg["sensor_noise"] else 0.0
    anoise = cfg["actuator_noise_std"] if cfg["actuator_noise"] else 0.0
    traj_name = cfg["trajectory"]

    # --- Comparison mode ---
    if cfg["compare_all"]:
        st.info("Running all three controllers… this may take a moment.", icon="⏳")
        comparison_results = []
        ctrl_names = ["PID", "Backstepping", "Neural Network"]

        # Warn once that NN may need training
        if not os.path.exists(
            os.path.join(os.path.dirname(__file__), "data", "nn_model.pkl")
        ):
            st.warning(
                "Neural Network model not found — training now. "
                "This takes ~30 seconds on the first run.",
                icon="🔄",
            )

        for ctrl_name in ctrl_names:
            traj = get_trajectory(traj_name, T=T, dt=dt, speed=speed_mul)
            ctrl = _make_controller(ctrl_name, v_max, omega_max)
            result = run_simulation(
                ctrl, traj, dt, v_max, omega_max, snoise, anoise, speed_mul
            )
            comparison_results.append(result)

        st.session_state["comparison_results"] = comparison_results
        st.session_state.pop("result", None)

    # --- Robustness mode ---
    elif cfg["robustness"]:
        N_RUNS = 20
        st.info(
            f"Running {N_RUNS} Monte Carlo simulations per controller…",
            icon="⏳",
        )
        ctrl_names = ["PID", "Backstepping", "Neural Network"]
        all_rmses: dict[str, list[float]] = {n: [] for n in ctrl_names}

        progress = st.progress(0)
        total_runs = N_RUNS * len(ctrl_names)
        run_idx = 0

        for ctrl_name in ctrl_names:
            for _ in range(N_RUNS):
                # Random noise per run
                rng_s = np.random.uniform(0.0, 0.3)
                rng_a = np.random.uniform(0.0, 0.3)
                traj = get_trajectory(traj_name, T=T, dt=dt, speed=speed_mul)
                ctrl = _make_controller(ctrl_name, v_max, omega_max)
                res = run_simulation(
                    ctrl, traj, dt, v_max, omega_max, rng_s, rng_a, speed_mul
                )
                all_rmses[ctrl_name].append(res.rmse)
                run_idx += 1
                progress.progress(run_idx / total_runs)

        progress.empty()
        st.session_state["robustness_data"] = (all_rmses, ctrl_names)
        st.session_state.pop("result", None)
        st.session_state.pop("comparison_results", None)

    # --- Single simulation ---
    else:
        # Warn if NN needs training
        if cfg["controller"] == "Neural Network" and not os.path.exists(
            os.path.join(os.path.dirname(__file__), "data", "nn_model.pkl")
        ):
            st.warning(
                "Training Neural Network for the first time — please wait ~30 s.",
                icon="🔄",
            )

        with st.spinner("Simulating…"):
            traj = get_trajectory(traj_name, T=T, dt=dt, speed=speed_mul)
            ctrl = _make_controller(cfg["controller"], v_max, omega_max)
            result = run_simulation(
                ctrl, traj, dt, v_max, omega_max, snoise, anoise, speed_mul
            )

        st.session_state["result"] = result
        st.session_state["sim_params"] = cfg
        st.session_state.pop("comparison_results", None)
        st.session_state.pop("robustness_data", None)

# ------------------------------------------------------------------
# Render cached results
# ------------------------------------------------------------------
if "comparison_results" in st.session_state:
    show_comparison(st.session_state["comparison_results"])

elif "robustness_data" in st.session_state:
    all_rmses, ctrl_names = st.session_state["robustness_data"]
    show_robustness(all_rmses, ctrl_names)

elif "result" in st.session_state:
    show_single_result(
        st.session_state["result"],
        st.session_state.get("sim_params", {}),
    )

else:
    st.markdown(
        """
        ### Getting Started

        1. Choose a **Control Method** and **Trajectory** in the sidebar.
        2. Optionally enable noise or switch to Comparison / Robustness mode.
        3. Press **▶ Start** to run the simulation.

        > The Neural Network controller trains automatically on first use (~30 s).
        > Subsequent runs load the saved model instantly.
        """
    )
