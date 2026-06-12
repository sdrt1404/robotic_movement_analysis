# Mobile Robot Control Methods — Research Platform

A Streamlit-based research platform for comparing PID, Backstepping, and Neural
Network controllers on a differential-drive mobile robot.

---

## Project Structure

```
robot_control/
├── app.py                      # Main Streamlit entry point
├── requirements.txt
│
├── robot/
│   └── differential_drive.py   # Kinematic model (Euler integration)
│
├── controllers/
│   ├── base.py                 # Abstract BaseController
│   ├── pid.py                  # PID controller
│   ├── backstepping.py         # Lyapunov-based backstepping
│   └── neural_network.py       # MLP (scikit-learn) + auto-training
│
├── simulation/
│   ├── trajectories.py         # Circle, Figure Eight, Lissajous
│   └── engine.py               # Closed-loop simulation loop
│
├── plots/
│   └── visualise.py            # Publication-quality matplotlib figures
│
├── ui/
│   ├── sidebar.py              # Streamlit sidebar controls
│   └── results.py              # Results, comparison, robustness panels
│
├── utils/
│   ├── controller_info.py      # Human-readable controller descriptions
│   └── export.py               # CSV / PNG / PDF export
│
└── data/                       # Auto-generated NN model files
```

---

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10+ recommended.

---

## Running

```bash
streamlit run app.py
```

Open the URL shown in the terminal (default: http://localhost:8501).

---

## Controllers

### PID
Decoupled Proportional-Integral-Derivative controller. Body-frame errors are
computed and fed into two independent PID loops: one for linear velocity, one
for angular velocity. Simple and fast but ignores kinematic nonlinearities.

### Backstepping (Lyapunov)
Nonlinear control law derived via Lyapunov analysis (Kanayama et al., 1990).
The Lyapunov candidate `V = ½(e_x²+e_y²) + (1/k₃)(1−cos e_θ)` is used to
derive `v` and `ω` that guarantee `V̇ ≤ 0` and thus asymptotic stability in
the noise-free case.

### Neural Network
A two-hidden-layer MLP (128×128 ReLU) trained via imitation learning. Training
data is generated automatically by the Backstepping expert over several
trajectories with randomised initial conditions. The model is saved to
`data/nn_model.pkl` and reused on subsequent runs.

---

## Trajectories

| Name | Equation | Difficulty |
|------|----------|------------|
| Circle | x = R·cos(ωt), y = R·sin(ωt) | Easy |
| Figure Eight | x = R·sin(ωt), y = R·sin(2ωt)/2 | Medium |
| Lissajous Curve | x = A·sin(3ωt+π/4), y = B·sin(2ωt) | Hard |

The Lissajous 3:2 frequency ratio produces continuously-varying, rapidly
changing curvature that stresses all three controllers.

---

## Noise Modelling

**Sensor noise** is Gaussian, applied to the state measurement passed to the
controller:
```
measured = [x, y, θ] + N(0, σ_sensor)
```

**Actuator noise** is Gaussian, applied to the control inputs before robot
integration:
```
v_actual  = v_cmd  + N(0, σ_actuator)
ω_actual  = ω_cmd + N(0, σ_actuator)
```

**RMSE is always computed against the true robot state**, never the noisy
measurement, so it reflects actual tracking performance.

---

## RMSE Computation

```
RMSE = sqrt( mean( (x_ref − x_true)² + (y_ref − y_true)² ) )
```

Computed over all time steps after the simulation completes.

---

## Comparison Mode

Tick "Compare All Controllers" to run PID, Backstepping, and Neural Network
under identical conditions and view:
- RMSE comparison table and bar chart
- Radar chart over normalised metrics
- Side-by-side trajectories

## Robustness Analysis

Tick "Run Robustness Analysis" to execute 20 Monte Carlo runs per controller
with randomly sampled noise levels (σ ∈ [0, 0.3] for both sensor and actuator).
Results show mean, std-dev, worst-case, best-case RMSE with box-plot and
histogram visualisations.

---

## Export

After a simulation, use the Export buttons to download:
- **CSV** — full time-series data
- **PNG** — dashboard image (matplotlib)
- **PDF** — full report with parameters, metrics, plots, and auto-generated conclusions
