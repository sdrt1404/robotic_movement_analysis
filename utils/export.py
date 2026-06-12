"""
Export helpers: CSV data, PNG plots, PDF report.
"""
from __future__ import annotations
import io
import os
import csv
import datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from simulation.engine import SimResult


# ------------------------------------------------------------------
# CSV
# ------------------------------------------------------------------
def result_to_csv_bytes(result: SimResult) -> bytes:
    """Serialise SimResult to a UTF-8 CSV byte string."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "t", "x_ref", "y_ref", "theta_ref",
        "x_robot", "y_robot", "theta_robot",
        "dist_error", "angle_error_deg",
        "v_cmd", "omega_cmd",
    ])
    for i in range(len(result.t)):
        writer.writerow([
            f"{result.t[i]:.4f}",
            f"{result.x_ref[i]:.6f}", f"{result.y_ref[i]:.6f}", f"{result.theta_ref[i]:.6f}",
            f"{result.x_true[i]:.6f}", f"{result.y_true[i]:.6f}", f"{result.theta_true[i]:.6f}",
            f"{result.dist_error[i]:.6f}", f"{np.degrees(result.angle_error[i]):.4f}",
            f"{result.v_cmd[i]:.6f}", f"{result.omega_cmd[i]:.6f}",
        ])
    return buf.getvalue().encode("utf-8")


# ------------------------------------------------------------------
# PNG
# ------------------------------------------------------------------
def figure_to_png_bytes(fig: Figure, dpi: int = 150) -> bytes:
    """Render a matplotlib Figure to PNG bytes."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.read()


# ------------------------------------------------------------------
# PDF report
# ------------------------------------------------------------------
def build_pdf_report(
    result: SimResult,
    figures: list[Figure],
    sim_params: dict,
) -> bytes:
    """
    Build a PDF containing:
      • Cover page with parameters and metrics
      • All provided figures
    """
    buf = io.BytesIO()
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    with PdfPages(buf) as pdf:
        # --- Cover page ---
        fig_cover, ax = plt.subplots(figsize=(8.27, 11.69))  # A4
        ax.axis("off")

        lines = [
            ("Comparative Analysis of Mobile Robot Control Methods", 0.94, 16, "bold"),
            ("Bachelor's Thesis Simulation Report", 0.90, 11, "normal"),
            (f"Generated: {now}", 0.86, 9, "normal"),
            ("─" * 60, 0.83, 9, "normal"),
            # Simulation parameters
            ("Simulation Parameters", 0.79, 12, "bold"),
            (f"Controller:          {result.controller_name}", 0.75, 10, "normal"),
            (f"Trajectory:          {result.trajectory_name}", 0.71, 10, "normal"),
            (f"Simulation Time:     {sim_params.get('T', '—')} s", 0.67, 10, "normal"),
            (f"Time Step:           {sim_params.get('dt', '—')} s", 0.63, 10, "normal"),
            (f"Sensor Noise σ:      {result.sensor_noise_std:.3f}", 0.59, 10, "normal"),
            (f"Actuator Noise σ:    {result.actuator_noise_std:.3f}", 0.55, 10, "normal"),
            ("─" * 60, 0.52, 9, "normal"),
            # Metrics
            ("Performance Metrics", 0.48, 12, "bold"),
            (f"RMSE:                {result.rmse:.6f} m", 0.44, 10, "normal"),
            (f"Max Error:           {result.max_error:.6f} m", 0.40, 10, "normal"),
            (f"Mean Error:          {result.mean_error:.6f} m", 0.36, 10, "normal"),
            (f"Min Error:           {result.min_error:.6f} m", 0.32, 10, "normal"),
            (f"Execution Time:      {result.exec_time:.4f} s", 0.28, 10, "normal"),
            ("─" * 60, 0.24, 9, "normal"),
            # Conclusion
            ("Conclusion", 0.20, 12, "bold"),
            (_auto_conclusion(result), 0.15, 9, "normal"),
        ]

        for text, y, size, weight in lines:
            ax.text(
                0.05, y, text,
                transform=ax.transAxes,
                fontsize=size,
                fontweight=weight,
                verticalalignment="top",
                fontfamily="monospace" if "─" in text else "sans-serif",
            )

        pdf.savefig(fig_cover, bbox_inches="tight")
        plt.close(fig_cover)

        # --- Figures ---
        for fig in figures:
            pdf.savefig(fig, bbox_inches="tight")

    buf.seek(0)
    return buf.read()


def _auto_conclusion(result: SimResult) -> str:
    """Generate a brief auto-conclusion based on RMSE thresholds."""
    rmse = result.rmse
    ctrl = result.controller_name
    if rmse < 0.05:
        qual = "excellent"
    elif rmse < 0.15:
        qual = "good"
    elif rmse < 0.35:
        qual = "acceptable"
    else:
        qual = "poor"

    return (
        f"The {ctrl} controller achieved {qual} tracking with RMSE = {rmse:.4f} m\n"
        f"on the '{result.trajectory_name}' trajectory. "
        f"Max deviation was {result.max_error:.4f} m."
    )
