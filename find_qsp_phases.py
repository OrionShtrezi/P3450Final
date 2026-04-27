#!/usr/bin/env python3
"""Find the low-degree QSP phase vector used in the report."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def W(x: float) -> np.ndarray:
    s = np.sqrt(max(0.0, 1.0 - x * x))
    return np.array([[x, 1j * s], [1j * s, x]], dtype=complex)


def R(phi: float) -> np.ndarray:
    return np.diag([np.exp(1j * phi), np.exp(-1j * phi)]).astype(complex)


def qsp_unitary(x: float, phases: np.ndarray) -> np.ndarray:
    U = R(float(phases[0]))
    for phi in phases[1:]:
        U = U @ W(float(x)) @ R(float(phi))
    return U


def target_polynomial(x: np.ndarray) -> np.ndarray:
    return 2.2 * x**3 - 1.2 * x


def residual(phases: np.ndarray, grid: np.ndarray) -> np.ndarray:
    amps = np.array([qsp_unitary(float(x), phases)[0, 0] for x in grid])
    target = target_polynomial(grid)
    return np.concatenate([amps.real - target, amps.imag])


def main() -> None:
    grid = np.linspace(-1.0, 1.0, 61)
    rng = np.random.default_rng(123)
    best = None
    for trial in range(200):
        x0 = rng.uniform(-np.pi, np.pi, 4)
        result = least_squares(
            residual,
            x0,
            args=(grid,),
            bounds=(-np.pi, np.pi),
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
            max_nfev=2000,
        )
        rms = np.linalg.norm(result.fun) / np.sqrt(result.fun.size)
        if best is None or rms < best[0]:
            best = (rms, result.x, trial)
        if rms < 1e-10:
            break

    assert best is not None
    _, phases, trial = best
    phases = np.round(phases, 10)
    rms = np.linalg.norm(residual(phases, grid)) / np.sqrt(2 * grid.size)
    dense = np.linspace(-1.0, 1.0, 1001)
    dense_amps = np.array([qsp_unitary(float(x), phases)[0, 0] for x in dense])
    print(f"trial: {trial}")
    print(f"rms: {rms:.3e}")
    print("phases:")
    for phi in phases:
        print(f"  {phi:.10f}")
    print(f"max real error: {np.max(np.abs(dense_amps.real - target_polynomial(dense))):.3e}")
    print(f"max imag: {np.max(np.abs(dense_amps.imag)):.3e}")


if __name__ == "__main__":
    main()
