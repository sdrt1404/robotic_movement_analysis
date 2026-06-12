"""
Publication-quality matplotlib plots for the simulation results.
All functions return a matplotlib Figure object.
"""
from __future__ import annotations
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.figure import Figure
from simulation.engine import SimResult

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 120,
})

# Colour palette
COL_REF = "#2563EB"   # blue  – reference
COL_ROBOT = "#DC2626"  # red   – robot
COL_ERR = "#7C3AED"   # purple – error
COL_V = "#059669"     # green  – velocity
COL_W = "#D97706"     # amber  – angular vel

CTRL_COLORS = {
    "PID": "#2563EB",
    "Backstepping": "#059669",
    "Neural Network": "#DC2626",
}


def trajectory_plot(result: SimResult) -> Figure:
    """XY trajectory: reference vs robot path."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(result.x_ref, result.y_ref, "--", color=COL_REF, lw=1.5, label="Reference")
    ax.plot(result.x_true, result.y_true, color=COL_ROBOT, lw=1.5, label=result.controller_name)
    ax.plot(result.x_ref[0], result.y_ref[0], "o", color=COL_REF, ms=7, zorder=5)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Trajectory  –  {result.trajectory_name}  |  {result.controller_name}")
    ax.legend()
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def error_plot(result: SimResult) -> Figure:
    """Distance and orientation errors over time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)

    ax1.plot(result.t, result.dist_error, color=COL_ERR, lw=1.3)
    ax1.set_ylabel("Distance error [m]")
    ax1.set_title(f"Tracking Errors  –  {result.controller_name}")

    ax2.plot(result.t, np.degrees(result.angle_error), color=COL_W, lw=1.3)
    ax2.set_ylabel("Heading error [°]")
    ax2.set_xlabel("Time [s]")

    fig.tight_layout()
    return fig


def velocity_plot(result: SimResult) -> Figure:
    """Commanded linear and angular velocities."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)

    ax1.plot(result.t, result.v_cmd, color=COL_V, lw=1.3)
    ax1.set_ylabel("Linear velocity [m/s]")
    ax1.set_title(f"Control Commands  –  {result.controller_name}")

    ax2.plot(result.t, result.omega_cmd, color=COL_W, lw=1.3)
    ax2.set_ylabel("Angular velocity [rad/s]")
    ax2.set_xlabel("Time [s]")

    fig.tight_layout()
    return fig


def comparison_bar_chart(results: list[SimResult]) -> Figure:
    """RMSE bar chart comparing all controllers."""
    names = [r.controller_name for r in results]
    rmses = [r.rmse for r in results]
    colors = [CTRL_COLORS.get(n, "#64748B") for n in names]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, rmses, color=colors, edgecolor="white", linewidth=1.2)

    for bar, val in zip(bars, rmses):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.002,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    best_idx = int(np.argmin(rmses))
    bars[best_idx].set_edgecolor("#FFD700")
    bars[best_idx].set_linewidth(2.5)

    ax.set_ylabel("RMSE [m]")
    ax.set_title("RMSE Comparison")
    fig.tight_layout()
    return fig


def radar_chart(results: list[SimResult]) -> Figure:
    """Radar chart over normalised metrics (lower = better)."""
    metrics = ["RMSE", "Max Error", "Mean Error", "Exec Time"]

    raw = np.array([
        [r.rmse, r.max_error, r.mean_error, r.exec_time]
        for r in results
    ])

    # Normalise so 1.0 = worst in each category
    col_max = raw.max(axis=0)
    col_max[col_max == 0] = 1.0
    norm = raw / col_max  # lower is better

    N = len(metrics)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"polar": True})
    ax.set_thetagrids(np.degrees(angles[:-1]), metrics)

    for i, r in enumerate(results):
        vals = norm[i].tolist() + [norm[i][0]]
        color = CTRL_COLORS.get(r.controller_name, "#64748B")
        ax.plot(angles, vals, "o-", lw=1.8, color=color, label=r.controller_name)
        ax.fill(angles, vals, alpha=0.08, color=color)

    ax.set_ylim(0, 1)
    ax.set_title("Normalised Performance\n(lower = better)", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15))
    fig.tight_layout()
    return fig


def robustness_box_plot(rmse_values: list[list[float]], controller_names: list[str]) -> Figure:
    """Box plot of RMSE distributions from robustness analysis."""
    fig, ax = plt.subplots(figsize=(7, 4))
    bp = ax.boxplot(
        rmse_values,
        labels=controller_names,
        patch_artist=True,
        medianprops={"color": "white", "linewidth": 2},
    )
    colors = [CTRL_COLORS.get(n, "#64748B") for n in controller_names]
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    ax.set_ylabel("RMSE [m]")
    ax.set_title("Robustness Analysis – RMSE Distribution")
    fig.tight_layout()
    return fig


def robustness_histogram(rmse_values: list[float], controller_name: str) -> Figure:
    """Histogram of RMSE for a single controller's robustness run."""
    fig, ax = plt.subplots(figsize=(5, 3.5))
    color = CTRL_COLORS.get(controller_name, "#64748B")
    ax.hist(rmse_values, bins=10, color=color, edgecolor="white", alpha=0.8)
    ax.axvline(np.mean(rmse_values), color="white", linestyle="--", lw=1.5, label="Mean")
    ax.set_xlabel("RMSE [m]")
    ax.set_ylabel("Count")
    ax.set_title(f"RMSE Histogram – {controller_name}")
    ax.legend()
    fig.tight_layout()
    return fig


def overview_dashboard(result: SimResult) -> Figure:
    """Single-figure 2×2 dashboard (trajectory + errors + velocities)."""
    fig = plt.figure(figsize=(12, 9))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

    # Trajectory
    ax_traj = fig.add_subplot(gs[0, 0])
    ax_traj.plot(result.x_ref, result.y_ref, "--", color=COL_REF, lw=1.4, label="Reference")
    ax_traj.plot(result.x_true, result.y_true, color=COL_ROBOT, lw=1.4, label=result.controller_name)
    ax_traj.set_xlabel("x [m]")
    ax_traj.set_ylabel("y [m]")
    ax_traj.set_title("Trajectory")
    ax_traj.set_aspect("equal")
    ax_traj.legend(fontsize=8)

    # Distance error
    ax_de = fig.add_subplot(gs[0, 1])
    ax_de.plot(result.t, result.dist_error, color=COL_ERR, lw=1.2)
    ax_de.set_xlabel("Time [s]")
    ax_de.set_ylabel("Distance error [m]")
    ax_de.set_title("Distance Error")

    # Angle error
    ax_ae = fig.add_subplot(gs[1, 0])
    ax_ae.plot(result.t, np.degrees(result.angle_error), color=COL_W, lw=1.2)
    ax_ae.set_xlabel("Time [s]")
    ax_ae.set_ylabel("Heading error [°]")
    ax_ae.set_title("Orientation Error")

    # Velocities
    ax_v = fig.add_subplot(gs[1, 1])
    ax_v.plot(result.t, result.v_cmd, color=COL_V, lw=1.2, label="v [m/s]")
    ax_v.plot(result.t, result.omega_cmd, color=COL_W, lw=1.2, linestyle="--", label="ω [rad/s]")
    ax_v.set_xlabel("Time [s]")
    ax_v.set_ylabel("Velocity")
    ax_v.set_title("Control Commands")
    ax_v.legend(fontsize=8)

    fig.suptitle(
        f"{result.controller_name}  ·  {result.trajectory_name}  ·  RMSE = {result.rmse:.4f} m",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    return fig
