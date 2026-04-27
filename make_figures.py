#!/usr/bin/env python3
"""Make figures and metrics for the QSVT report."""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
import qiskit
import qiskit_aer

OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_DIR.mkdir(exist_ok=True, parents=True)
HARDWARE_RESULTS = OUT_DIR / "hardware_qsp_results.csv"

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.8,
    "lines.linewidth": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PHASES = np.array([-1.8081614179, 0.7353144528, 2.4062782008, -1.3334312357], dtype=float)
SHOTS = 4096
RNG_SEED = 3450
FIGSIZE = (3.55, 2.45)
WIDE_FIGSIZE = (7.1, 2.65)
BLUE = "#1f5aa6"
ORANGE = "#d95f02"
GREEN = "#2a7f47"
GRAY = "#555555"
LIGHT_BLUE = "#8fb3df"
LIGHT_ORANGE = "#f2ad78"
DARK_ORANGE = "#b84e00"
BLACK = "#222222"
DARK_GRAY = "#666666"
TEAL = "#00876c"
PURPLE = "#8b3f9f"
LIGHT_TEAL = "#8fd0c2"
LIGHT_PURPLE = "#d6a6de"


def clean_axis(ax: plt.Axes, grid: str = "major") -> None:
    ax.grid(True, which=grid, color="#d9d9d9", linewidth=0.55, alpha=0.75)
    ax.tick_params(length=3, width=0.8)


def panel_label(ax: plt.Axes, text: str) -> None:
    ax.text(
        -0.10,
        1.03,
        text,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        clip_on=False,
    )


def target_polynomial(x: np.ndarray) -> np.ndarray:
    """Degree-3 odd target polynomial."""
    return 0.45 * x + 0.55 * (4.0 * x**3 - 3.0 * x)


def W(x: float) -> np.ndarray:
    s = np.sqrt(max(0.0, 1.0 - x * x))
    return np.array([[x, 1j * s], [1j * s, x]], dtype=complex)


def R(phi: float) -> np.ndarray:
    return np.diag([np.exp(1j * phi), np.exp(-1j * phi)]).astype(complex)


def qsp_unitary(x: float, phases: np.ndarray = PHASES) -> np.ndarray:
    U = R(float(phases[0]))
    for phi in phases[1:]:
        U = U @ W(float(x)) @ R(float(phi))
    return U


def qsp_amplitude(x: np.ndarray, phases: np.ndarray = PHASES) -> np.ndarray:
    return np.array([qsp_unitary(float(xx), phases)[0, 0] for xx in np.ravel(x)]).reshape(np.shape(x))


def build_qiskit_qsp_circuit(x: float, phases: np.ndarray = PHASES, measure: bool = False) -> QuantumCircuit:
    """One-qubit QSP circuit used for shot simulations."""
    theta = float(np.arccos(x))
    qc = QuantumCircuit(1)
    qc.rz(float(-2.0 * phases[-1]), 0)
    for phi in phases[-2::-1]:
        qc.rx(float(-2.0 * theta), 0)
        qc.rz(float(-2.0 * phi), 0)
    if measure:
        qc.measure_all()
    return qc


def qiskit_probability_zero(x: float, phases: np.ndarray = PHASES) -> float:
    state = Statevector.from_instruction(build_qiskit_qsp_circuit(x, phases=phases, measure=False))
    return float(state.probabilities_dict().get("0", 0.0))


def load_hardware_results() -> list[dict[str, str]]:
    if not HARDWARE_RESULTS.exists():
        return []
    with HARDWARE_RESULTS.open(newline="") as f:
        return list(csv.DictReader(f))


def hardware_arrays(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([float(row["x"]) for row in rows], dtype=float)
    observed = np.array([float(row["observed_probability_zero"]) for row in rows], dtype=float)
    return x, observed


def write_hardware_metrics(rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    import json

    observed = np.array([float(row["observed_probability_zero"]) for row in rows], dtype=float)
    target = np.array([float(row["target_probability_p_squared"]) for row in rows], dtype=float)
    error = observed - target
    metadata = {
        "backend": sorted(set(row["backend"] for row in rows)),
        "job_id": sorted(set(row["job_id"] for row in rows)),
        "shots": sorted(set(int(row["shots_requested"]) for row in rows)),
        "num_points": len(rows),
        "mean_probability_error": float(np.mean(error)),
        "rmse_probability": float(np.sqrt(np.mean(error**2))),
        "max_abs_probability_error": float(np.max(np.abs(error))),
    }
    with open(OUT_DIR / "hardware_qsp_metrics.json", "w") as f:
        json.dump(metadata, f, indent=2)


def chebyshev_T(k: int, x: np.ndarray) -> np.ndarray:
    return np.cos(k * np.arccos(x))


def truncated_exp_chebyshev(x: np.ndarray, tau: float, degree: int) -> np.ndarray:
    """Truncated Chebyshev-Bessel series."""
    y = jv(0, tau) * np.ones_like(x, dtype=complex)
    for k in range(1, degree + 1):
        y += 2.0 * ((-1j) ** k) * jv(k, tau) * chebyshev_T(k, x)
    return y


def make_qsp_response_plot() -> None:
    x_dense = np.linspace(-1.0, 1.0, 1001)
    amp_dense = qsp_amplitude(x_dense)
    p_dense = target_polynomial(x_dense)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(x_dense, p_dense, color=GRAY, linewidth=1.8, label=r"target $p(x)$")
    ax.plot(x_dense, amp_dense.real, color=BLUE, linestyle="--", linewidth=1.5, label=r"QSP real")
    ax.plot(x_dense, amp_dense.imag, color=GREEN, linestyle=":", linewidth=1.4, label=r"QSP imag.")
    ax.axhline(0, color="#9a9a9a", linewidth=0.7)
    ax.set_xlabel(r"signal $x$")
    ax.set_ylabel(r"amplitude")
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.08, 1.08)
    clean_axis(ax)
    ax.legend(loc="upper left", frameon=False, handlelength=2.6)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "qsp_response.pdf")
    fig.savefig(OUT_DIR / "qsp_response.png", dpi=220)
    plt.close(fig)

    max_err = np.max(np.abs(amp_dense.real - p_dense))
    max_imag = np.max(np.abs(amp_dense.imag))
    with open(OUT_DIR / "qsp_response_metrics.json", "w") as f:
        import json
        json.dump({"max_real_error": float(max_err), "max_imag_abs": float(max_imag)}, f, indent=2)


def make_qsp_shots_plot() -> None:
    x_pts = np.linspace(-0.95, 0.95, 21)
    p_pts = target_polynomial(x_pts)
    exact_prob = p_pts**2

    circuits = [build_qiskit_qsp_circuit(float(x), measure=True) for x in x_pts]
    simulator = AerSimulator(seed_simulator=RNG_SEED)
    result = simulator.run(circuits, shots=SHOTS).result()
    counts_zero = np.array([int(result.get_counts(i).get("0", 0)) for i in range(len(circuits))])
    observed = counts_zero / SHOTS
    circuit_prob = np.array([qiskit_probability_zero(float(x)) for x in x_pts])
    stderr = np.sqrt(np.maximum(circuit_prob * (1.0 - circuit_prob), 0.0) / SHOTS)

    x_dense = np.linspace(-1.0, 1.0, 1001)
    exact_dense = target_polynomial(x_dense) ** 2

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(x_dense, exact_dense, color=BLUE, linewidth=1.8, label=r"exact $p(x)^2$")
    ax.errorbar(
        x_pts,
        observed,
        yerr=stderr,
        fmt="o",
        color=ORANGE,
        ecolor="#b8b8b8",
        elinewidth=0.8,
        capsize=2,
        markersize=3.2,
        label=f"{SHOTS} shots",
    )
    hardware_rows = load_hardware_results()
    if hardware_rows:
        hardware_x, hardware_observed = hardware_arrays(hardware_rows)
        hardware_backend = sorted(set(row["backend"] for row in hardware_rows))[0]
        ax.plot(
            hardware_x,
            hardware_observed,
            "^",
            color=PURPLE,
            markerfacecolor="white",
            markeredgewidth=1.0,
            markersize=3.5,
            label=f"{hardware_backend} hardware",
        )
        write_hardware_metrics(hardware_rows)
    ax.set_xlabel(r"signal $x$")
    ax.set_ylabel(r"$P(0)$")
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-0.035, 1.03)
    clean_axis(ax)
    ax.legend(loc="upper center", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "qsp_probability_shots.pdf")
    fig.savefig(OUT_DIR / "qsp_probability_shots.png", dpi=220)
    plt.close(fig)

    with open(OUT_DIR / "toy_qsp_counts.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "x",
            "target_p",
            "exact_probability_p_squared",
            "qiskit_statevector_probability_zero",
            "shots",
            "zero_counts",
            "observed_probability",
        ])
        for row in zip(x_pts, p_pts, exact_prob, circuit_prob, [SHOTS] * len(x_pts), counts_zero, observed):
            writer.writerow([
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                int(row[4]),
                int(row[5]),
                float(row[6]),
            ])

    rmse = float(np.sqrt(np.mean((observed - exact_prob) ** 2)))
    max_circuit_probability_error = float(np.max(np.abs(circuit_prob - exact_prob)))
    with open(OUT_DIR / "qsp_shots_metrics.json", "w") as f:
        import json
        json.dump(
            {
                "simulator": "qiskit_aer.AerSimulator",
                "shots": SHOTS,
                "seed_simulator": RNG_SEED,
                "qiskit_version": qiskit.__version__,
                "qiskit_aer_version": qiskit_aer.__version__,
                "max_statevector_probability_error": max_circuit_probability_error,
                "rmse_probability": rmse,
            },
            f,
            indent=2,
        )


def make_chebyshev_error_plot() -> None:
    x_grid = np.linspace(-1.0, 1.0, 4001)
    degrees = np.arange(1, 46)
    tau_values = [4.0, 8.0]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    metrics = {}
    colors = {4.0: TEAL, 8.0: PURPLE}
    bound_colors = {4.0: LIGHT_TEAL, 8.0: LIGHT_PURPLE}
    markers = {4.0: "o", 8.0: "s"}
    for tau in tau_values:
        exact = np.exp(-1j * tau * x_grid)
        errors = []
        tail_bounds = []
        for d in degrees:
            approx = truncated_exp_chebyshev(x_grid, tau=tau, degree=int(d))
            errors.append(np.max(np.abs(exact - approx)))
            tail_bounds.append(2.0 * np.sum(np.abs(jv(np.arange(int(d) + 1, 300), tau))))
        errors = np.array(errors)
        tail_bounds = np.array(tail_bounds)
        ax.semilogy(
            degrees,
            np.maximum(tail_bounds, 1e-16),
            linestyle="--",
            linewidth=2.5,
            color=bound_colors[tau],
            alpha=1.0,
            zorder=1,
            label=fr"bound, $\tau={tau:g}$",
        )
        ax.semilogy(
            degrees,
            errors,
            marker=markers[tau],
            markevery=4,
            markersize=4.0,
            markerfacecolor="white",
            markeredgewidth=1.0,
            linewidth=1.6,
            color=colors[tau],
            zorder=3,
            label=fr"grid, $\tau={tau:g}$",
        )
        metrics[str(tau)] = {
            "degree_first_below_1e-3": int(degrees[np.argmax(errors < 1e-3)]) if np.any(errors < 1e-3) else None,
            "degree_first_below_1e-6": int(degrees[np.argmax(errors < 1e-6)]) if np.any(errors < 1e-6) else None,
            "min_error_on_grid": float(errors.min()),
        }
    ax.set_xlabel(r"degree $d$")
    ax.set_ylabel(r"uniform error")
    ax.set_xlim(0, 46)
    ax.set_ylim(1e-16, 1e1)
    clean_axis(ax, grid="both")
    ax.legend(loc="upper right", frameon=False, ncol=1, handlelength=2.4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hamiltonian_chebyshev_error.pdf")
    fig.savefig(OUT_DIR / "hamiltonian_chebyshev_error.png", dpi=220)
    plt.close(fig)

    with open(OUT_DIR / "hamiltonian_chebyshev_metrics.json", "w") as f:
        import json
        json.dump(metrics, f, indent=2)


def make_hamiltonian_approx_plot() -> None:
    x_grid = np.linspace(-1.0, 1.0, 1001)
    tau = 6.0
    degree = 14
    exact = np.exp(-1j * tau * x_grid)
    approx = truncated_exp_chebyshev(x_grid, tau=tau, degree=degree)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(x_grid, exact.real, color=LIGHT_BLUE, linewidth=2.1, label=r"Re exact")
    ax.plot(x_grid, approx.real, color=BLUE, linestyle="--", linewidth=1.7, label=r"Re degree 14")
    ax.plot(x_grid, exact.imag, color=LIGHT_ORANGE, linewidth=2.1, label=r"Im exact")
    ax.plot(x_grid, approx.imag, color=DARK_ORANGE, linestyle="--", linewidth=1.7, label=r"Im degree 14")
    ax.axhline(0, color="#9a9a9a", linewidth=0.7)
    ax.set_xlabel(r"$x=\lambda/\alpha$")
    ax.set_ylabel(r"value")
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.08, 1.08)
    clean_axis(ax)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        ncols=2,
        columnspacing=0.9,
        handlelength=2.0,
        borderaxespad=0.0,
    )
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT_DIR / "hamiltonian_polynomial_approx.pdf")
    fig.savefig(OUT_DIR / "hamiltonian_polynomial_approx.png", dpi=220)
    plt.close(fig)


def make_hamiltonian_combined_plot() -> None:
    x_grid = np.linspace(-1.0, 1.0, 4001)
    degrees = np.arange(1, 46)
    colors = {4.0: TEAL, 8.0: PURPLE}
    bound_colors = {4.0: LIGHT_TEAL, 8.0: LIGHT_PURPLE}
    markers = {4.0: "o", 8.0: "s"}

    fig, (ax_err, ax_poly) = plt.subplots(1, 2, figsize=WIDE_FIGSIZE)

    for tau in [4.0, 8.0]:
        exact = np.exp(-1j * tau * x_grid)
        errors = []
        tail_bounds = []
        for d in degrees:
            approx = truncated_exp_chebyshev(x_grid, tau=tau, degree=int(d))
            errors.append(np.max(np.abs(exact - approx)))
            tail_bounds.append(2.0 * np.sum(np.abs(jv(np.arange(int(d) + 1, 300), tau))))
        ax_err.semilogy(
            degrees,
            np.maximum(tail_bounds, 1e-16),
            linestyle="--",
            linewidth=2.45,
            color=bound_colors[tau],
            alpha=1.0,
            zorder=1,
            label=fr"bound $\tau={tau:g}$",
        )
        ax_err.semilogy(
            degrees,
            errors,
            marker=markers[tau],
            markevery=5,
            markersize=4.0,
            markerfacecolor="white",
            markeredgewidth=1.0,
            linewidth=1.6,
            color=colors[tau],
            zorder=3,
            label=fr"grid $\tau={tau:g}$",
        )
    ax_err.set_xlabel(r"degree $d$")
    ax_err.set_ylabel(r"uniform error")
    ax_err.set_xlim(0, 46)
    ax_err.set_ylim(1e-16, 1e1)
    clean_axis(ax_err, grid="both")
    ax_err.legend(loc="upper right", frameon=False, handlelength=2.2)
    panel_label(ax_err, "(a)")

    x_poly = np.linspace(-1.0, 1.0, 1001)
    tau = 6.0
    degree = 14
    exact = np.exp(-1j * tau * x_poly)
    approx = truncated_exp_chebyshev(x_poly, tau=tau, degree=degree)
    ax_poly.plot(x_poly, exact.real, color=LIGHT_BLUE, linewidth=2.1, label=r"Re exact")
    ax_poly.plot(x_poly, approx.real, color=BLUE, linestyle="--", linewidth=1.7, label=r"Re degree 14")
    ax_poly.plot(x_poly, exact.imag, color=LIGHT_ORANGE, linewidth=2.1, label=r"Im exact")
    ax_poly.plot(x_poly, approx.imag, color=DARK_ORANGE, linestyle="--", linewidth=1.7, label=r"Im degree 14")
    ax_poly.axhline(0, color="#9a9a9a", linewidth=0.7)
    ax_poly.set_xlabel(r"$x=\lambda/\alpha$")
    ax_poly.set_ylabel(r"value")
    ax_poly.set_xlim(-1.02, 1.02)
    ax_poly.set_ylim(-1.08, 1.08)
    clean_axis(ax_poly)
    ax_poly.legend(loc="upper center", bbox_to_anchor=(0.5, 1.21), frameon=False, ncols=2, columnspacing=1.1)
    panel_label(ax_poly, "(b)")

    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.22, top=0.82, wspace=0.34)
    fig.savefig(OUT_DIR / "hamiltonian_combined.pdf")
    fig.savefig(OUT_DIR / "hamiltonian_combined.png", dpi=220)
    plt.close(fig)


def make_qsp_combined_plot() -> None:
    x_dense = np.linspace(-1.0, 1.0, 1001)
    amp_dense = qsp_amplitude(x_dense)
    p_dense = target_polynomial(x_dense)

    x_pts = np.linspace(-0.95, 0.95, 21)
    p_pts = target_polynomial(x_pts)
    exact_prob = p_pts**2
    circuits = [build_qiskit_qsp_circuit(float(x), measure=True) for x in x_pts]
    simulator = AerSimulator(seed_simulator=RNG_SEED)
    result = simulator.run(circuits, shots=SHOTS).result()
    counts_zero = np.array([int(result.get_counts(i).get("0", 0)) for i in range(len(circuits))])
    observed = counts_zero / SHOTS
    circuit_prob = np.array([qiskit_probability_zero(float(x)) for x in x_pts])
    stderr = np.sqrt(np.maximum(circuit_prob * (1.0 - circuit_prob), 0.0) / SHOTS)

    fig, (ax_amp, ax_prob) = plt.subplots(1, 2, figsize=WIDE_FIGSIZE)

    ax_amp.plot(x_dense, p_dense, color="#7a7a7a", linewidth=2.1, label=r"target $p(x)$")
    ax_amp.plot(x_dense, amp_dense.real, color=BLUE, linestyle="--", linewidth=1.45, label=r"QSP real")
    ax_amp.plot(x_dense, amp_dense.imag, color=GREEN, linestyle=":", linewidth=1.45, label=r"QSP imag.")
    ax_amp.axhline(0, color="#9a9a9a", linewidth=0.7)
    ax_amp.set_xlabel(r"signal $x$")
    ax_amp.set_ylabel(r"amplitude")
    ax_amp.set_xlim(-1.02, 1.02)
    ax_amp.set_ylim(-1.08, 1.08)
    clean_axis(ax_amp)
    ax_amp.legend(loc="upper left", frameon=False, handlelength=2.6)
    panel_label(ax_amp, "(a)")

    ax_prob.plot(x_dense, target_polynomial(x_dense) ** 2, color=BLUE, linewidth=1.8, label=r"exact $p(x)^2$")
    ax_prob.errorbar(
        x_pts,
        observed,
        yerr=stderr,
        fmt="o",
        color=ORANGE,
        ecolor="#a9a9a9",
        elinewidth=0.8,
        capsize=2,
        markersize=3.1,
        label=f"{SHOTS} sim. shots",
    )
    hardware_rows = load_hardware_results()
    if hardware_rows:
        hardware_x, hardware_observed = hardware_arrays(hardware_rows)
        hardware_backend = sorted(set(row["backend"] for row in hardware_rows))[0]
        ax_prob.plot(
            hardware_x,
            hardware_observed,
            "^",
            color=PURPLE,
            markerfacecolor="white",
            markeredgewidth=1.0,
            markersize=3.5,
            label=f"{hardware_backend} hardware",
        )
        write_hardware_metrics(hardware_rows)
    ax_prob.set_xlabel(r"signal $x$")
    ax_prob.set_ylabel(r"$P(0)$")
    ax_prob.set_xlim(-1.02, 1.02)
    ax_prob.set_ylim(-0.035, 1.03)
    clean_axis(ax_prob)
    ax_prob.legend(loc="upper center", frameon=False)
    panel_label(ax_prob, "(b)")

    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.22, top=0.94, wspace=0.30)
    fig.savefig(OUT_DIR / "qsp_combined.pdf")
    fig.savefig(OUT_DIR / "qsp_combined.png", dpi=220)
    plt.close(fig)


def make_block_encoding_schematic() -> None:
    fig, ax = plt.subplots(figsize=(5.0, 2.05))
    ax.axis("off")

    outer = plt.Rectangle((0.08, 0.18), 0.84, 0.68, fill=False, linewidth=1.7, color="#202020")
    block = plt.Rectangle((0.08, 0.60), 0.35, 0.26, facecolor="#e8f1fb", edgecolor=BLUE, linewidth=1.6)
    ax.add_patch(outer)
    ax.add_patch(block)
    ax.plot([0.43, 0.43], [0.18, 0.86], color="#8a8a8a", linestyle="--", linewidth=0.9)
    ax.plot([0.08, 0.92], [0.60, 0.60], color="#8a8a8a", linestyle="--", linewidth=0.9)
    ax.text(0.50, 0.49, r"$U$", ha="center", va="center", fontsize=20)
    ax.text(0.255, 0.73, r"$A/\alpha$", ha="center", va="center", fontsize=15, color=BLUE)
    ax.text(0.69, 0.73, r"$\cdots$", ha="center", va="center", fontsize=14, color=GRAY)
    ax.text(0.255, 0.37, r"$\cdots$", ha="center", va="center", fontsize=14, color=GRAY)
    ax.text(0.69, 0.37, r"$\cdots$", ha="center", va="center", fontsize=14, color=GRAY)
    ax.text(0.50, 0.06, r"$(\langle 0^a|\otimes I)\,U\,(|0^a\rangle\otimes I)=A/\alpha$", ha="center", va="bottom", fontsize=10.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "block_encoding_schematic.pdf")
    fig.savefig(OUT_DIR / "block_encoding_schematic.png", dpi=220)
    plt.close(fig)


def main() -> None:
    make_qsp_response_plot()
    make_qsp_shots_plot()
    make_chebyshev_error_plot()
    make_hamiltonian_approx_plot()
    make_hamiltonian_combined_plot()
    make_qsp_combined_plot()
    make_block_encoding_schematic()


if __name__ == "__main__":
    main()
