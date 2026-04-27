#!/usr/bin/env python3
"""Run the one-qubit QSP experiment on IBM Quantum."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    from qiskit import QuantumCircuit
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "This script requires qiskit and qiskit-ibm-runtime. Install with:\n"
        "    pip install 'qiskit>=2.0' 'qiskit-ibm-runtime>=0.44'\n"
        f"Original import error: {exc}"
    ) from exc


PHASES = np.array([-1.8081614179, 0.7353144528, 2.4062782008, -1.3334312357], dtype=float)


def target_polynomial(x: np.ndarray) -> np.ndarray:
    return 2.2 * x**3 - 1.2 * x


def build_qsp_circuit(x: float, phases: np.ndarray = PHASES) -> QuantumCircuit:
    """One-qubit QSP circuit with P(0) = p(x)^2."""
    if not -1.0 <= x <= 1.0:
        raise ValueError("x must lie in [-1, 1].")

    theta = float(np.arccos(x))
    qc = QuantumCircuit(1, name=f"qsp_x_{x:+.3f}")

    qc.rz(float(-2.0 * phases[-1]), 0)
    for phi in phases[-2::-1]:
        qc.rx(float(-2.0 * theta), 0)
        qc.rz(float(-2.0 * phi), 0)

    qc.measure_all()
    return qc


def parse_counts(pub_result):
    """Counts from a SamplerV2 pub result."""
    try:
        return pub_result.data.meas.get_counts()
    except Exception:
        pass

    try:
        return pub_result.join_data().get_counts()
    except Exception:
        pass

    try:
        for _, reg in pub_result.data.items():
            return reg.get_counts()
    except Exception as exc:
        raise RuntimeError("Could not extract counts from SamplerV2 result.") from exc


def parse_x_values(raw: str | None) -> np.ndarray:
    if raw is None:
        return np.linspace(-0.95, 0.95, 21)
    return np.array([float(item.strip()) for item in raw.split(",") if item.strip()], dtype=float)


def get_service(args: argparse.Namespace) -> QiskitRuntimeService:
    kwargs = {}
    if args.channel:
        kwargs["channel"] = args.channel
    if args.token:
        kwargs["token"] = args.token
    if args.instance:
        kwargs["instance"] = args.instance
    return QiskitRuntimeService(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default=None, help="IBM backend name, e.g. ibm_brisbane.")
    parser.add_argument("--least-busy", action="store_true", help="Use the least busy hardware backend.")
    parser.add_argument("--shots", type=int, default=4096, help="Shots per circuit.")
    parser.add_argument("--optimization-level", type=int, default=1, choices=[0, 1, 2, 3], help="Transpiler optimization level.")
    parser.add_argument("--x-values", default=None, help="Comma-separated x values in [-1,1].")
    parser.add_argument("--output", default="hardware_qsp_results.csv", help="CSV output path.")
    parser.add_argument("--channel", default=None, help="IBM Quantum channel.")
    parser.add_argument("--token", default=None, help="IBM API token.")
    parser.add_argument("--instance", default=None, help="IBM Cloud instance.")
    parser.add_argument("--dry-run", action="store_true", help="Print circuits without submitting.")
    args = parser.parse_args()

    x_values = parse_x_values(args.x_values)
    circuits = [build_qsp_circuit(float(x)) for x in x_values]

    if args.dry_run:
        for x, circuit in zip(x_values, circuits):
            print(f"\nx={x:+.6f}, p(x)^2={target_polynomial(np.array([x]))[0] ** 2:.8f}")
            print(circuit)
        return

    service = get_service(args)

    if args.backend is not None:
        backend = service.backend(args.backend)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=1)

    print(f"backend: {backend.name}")

    pass_manager = generate_preset_pass_manager(
        backend=backend,
        optimization_level=args.optimization_level,
    )
    isa_circuits = pass_manager.run(circuits)

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = args.shots
    job = sampler.run(isa_circuits, shots=args.shots)
    print(f"job: {job.job_id()}")

    result = job.result()
    output_path = Path(args.output)

    with output_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "x",
            "target_p",
            "target_probability_p_squared",
            "shots_requested",
            "zero_counts",
            "one_counts",
            "observed_probability_zero",
            "job_id",
            "backend",
        ])
        for x, pub_result in zip(x_values, result):
            counts = parse_counts(pub_result)
            zero = int(counts.get("0", counts.get(0, 0)))
            one = int(counts.get("1", counts.get(1, 0)))
            total = max(zero + one, 1)
            p = float(target_polynomial(np.array([x]))[0])
            writer.writerow([
                float(x),
                p,
                p * p,
                args.shots,
                zero,
                one,
                zero / total,
                job.job_id(),
                backend.name,
            ])

    print(f"wrote: {output_path.resolve()}")


if __name__ == "__main__":
    main()
