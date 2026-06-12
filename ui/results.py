"""
Results panel: metrics, plots, and export buttons.
"""
from __future__ import annotations
import numpy as np
import streamlit as st
import pandas as pd
from simulation.engine import SimResult
from plots.visualise import (
    trajectory_plot, error_plot, velocity_plot,
    comparison_bar_chart, radar_chart,
    robustness_box_plot, robustness_histogram,
    overview_dashboard,
)
from utils.export import result_to_csv_bytes, figure_to_png_bytes, build_pdf_report


# ------------------------------------------------------------------
# Single simulation results
# ------------------------------------------------------------------
def show_metrics(result: SimResult) -> None:
    """Top-row KPI cards."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("RMSE", f"{result.rmse:.4f} m")
    c2.metric("Max Error", f"{result.max_error:.4f} m")
    c3.metric("Mean Error", f"{result.mean_error:.4f} m")
    c4.metric("Min Error", f"{result.min_error:.4f} m")
    c5.metric("Sim Time", f"{result.exec_time:.3f} s")


def show_single_result(result: SimResult, sim_params: dict) -> None:
    """Full single-run results panel."""
    st.subheader(f"Results — {result.controller_name} on {result.trajectory_name}")
    show_metrics(result)

    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(trajectory_plot(result), use_container_width=True)
    with col2:
        st.pyplot(error_plot(result), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.pyplot(velocity_plot(result), use_container_width=True)
    with col4:
        _noise_info(result)

    st.divider()
    _export_section(result, sim_params)


def _noise_info(result: SimResult) -> None:
    """Display noise settings used."""
    st.markdown("#### Noise Settings Applied")
    st.markdown(f"- **Sensor noise σ:** {result.sensor_noise_std:.3f}")
    st.markdown(f"- **Actuator noise σ:** {result.actuator_noise_std:.3f}")
    st.info(
        "RMSE is always computed using the **true** robot position, "
        "not the noisy sensor measurement.",
        icon="ℹ️",
    )


def _export_section(result: SimResult, sim_params: dict) -> None:
    """Download buttons for CSV, PNG dashboard, PDF."""
    st.subheader("Export Results")
    col1, col2, col3 = st.columns(3)

    # CSV
    csv_bytes = result_to_csv_bytes(result)
    col1.download_button(
        "⬇ Download CSV",
        data=csv_bytes,
        file_name=f"{result.controller_name}_{result.trajectory_name}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # PNG dashboard
    fig_dash = overview_dashboard(result)
    png_bytes = figure_to_png_bytes(fig_dash)
    col2.download_button(
        "⬇ Download PNG",
        data=png_bytes,
        file_name=f"{result.controller_name}_{result.trajectory_name}.png",
        mime="image/png",
        use_container_width=True,
    )

    # PDF report
    figs = [
        trajectory_plot(result),
        error_plot(result),
        velocity_plot(result),
    ]
    pdf_bytes = build_pdf_report(result, figs, sim_params)
    col3.download_button(
        "⬇ Download PDF",
        data=pdf_bytes,
        file_name=f"report_{result.controller_name}_{result.trajectory_name}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )


# ------------------------------------------------------------------
# Comparison mode
# ------------------------------------------------------------------
def show_comparison(results: list[SimResult]) -> None:
    """Side-by-side comparison panel."""
    st.subheader("Controller Comparison")

    # Summary table
    rows = []
    for r in results:
        rows.append({
            "Controller": r.controller_name,
            "RMSE [m]": f"{r.rmse:.4f}",
            "Max Error [m]": f"{r.max_error:.4f}",
            "Mean Error [m]": f"{r.mean_error:.4f}",
            "Exec Time [s]": f"{r.exec_time:.3f}",
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    best = min(results, key=lambda r: r.rmse)
    st.success(f"🏆 Best controller: **{best.controller_name}** (RMSE = {best.rmse:.4f} m)")

    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(comparison_bar_chart(results), use_container_width=True)
    with col2:
        st.pyplot(radar_chart(results), use_container_width=True)

    # Individual trajectories
    st.markdown("#### Individual Trajectories")
    cols = st.columns(len(results))
    for col, r in zip(cols, results):
        with col:
            st.pyplot(trajectory_plot(r), use_container_width=True)


# ------------------------------------------------------------------
# Robustness mode
# ------------------------------------------------------------------
def show_robustness(
    all_rmses: dict[str, list[float]],
    controller_names: list[str],
) -> None:
    """Robustness analysis panel."""
    st.subheader("Robustness Analysis")

    # Summary table
    rows = []
    for name in controller_names:
        vals = np.array(all_rmses[name])
        rows.append({
            "Controller": name,
            "Mean RMSE": f"{vals.mean():.4f}",
            "Std Dev": f"{vals.std():.4f}",
            "Worst Case": f"{vals.max():.4f}",
            "Best Case": f"{vals.min():.4f}",
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown(
        """
        **Interpretation:** A controller with low mean RMSE *and* low standard deviation
        is both accurate and consistent under noise. A high worst-case RMSE indicates
        fragility to adversarial noise conditions.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_box = robustness_box_plot(
            [all_rmses[n] for n in controller_names], controller_names
        )
        st.pyplot(fig_box, use_container_width=True)

    with col2:
        # Show histogram for the controller with highest variance
        variances = {n: np.std(all_rmses[n]) for n in controller_names}
        most_variable = max(variances, key=variances.get)
        fig_hist = robustness_histogram(all_rmses[most_variable], most_variable)
        st.pyplot(fig_hist, use_container_width=True)
        st.caption(f"Histogram shown for **{most_variable}** (highest variance across runs).")
