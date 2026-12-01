"""Exact fixed point of the quantum-gate sequence at several temperatures.

Evaluated on the same M = 140 discretization as the temperature study, with
the Lanczos chains kept at their full length, at the three operating points.
Writes reference/circuit_vs_temperature.csv.
"""
import csv
import os
import sys
import time

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

import tfd_core as T
from tfd_core import build_TFD_sector, transport_grid, muL, muR
from gate_level import onebody_gate_unitary, DT

M = 140
TEMPS = (4.0, 77.0, 300.0)
VGS = (0.33, 0.48, 0.65)


def full_chain_lengths(temp):
    eps, w = transport_grid(M)
    specs = [(muL, True), (muL, False), (muR, True), (muR, False)]
    return tuple(len(build_TFD_sector(eps, w, mu, temp, filled,
                                      chain_length=None)[1])
                 for mu, filled in specs)


def fixed_point_current(Vg, chain_lengths, temp, dt=DT, order=2):
    h, kappa, nt = T.build_circuit_model(Vg, chain_lengths, M=M, T=temp)
    U = onebody_gate_unitary(h, dt, order=order)
    rhalf = np.exp(-kappa * dt / 2)
    R = np.diag(np.sqrt(rhalf))
    Qh = np.diag((1 - rhalf) * nt)
    C = solve_discrete_lyapunov(R @ U @ R, R @ U @ Qh @ U.conj().T @ R + Qh)
    return abs(2 * T.tch * np.imag(C[0, 1]))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    rows = []
    for temp in TEMPS:
        L = full_chain_lengths(temp)
        for vg in VGS:
            t0 = time.time()
            I2 = T.finite_reservoir_current(M, vg, T=temp)
            I3 = fixed_point_current(vg, L, temp)
            rows.append(dict(T=temp, Vg=vg, chain_sites=sum(L),
                             reservoir=I2, circuit=I3, ratio=I3 / I2))
            print(f"T={temp:5.0f} K Vg={vg:.2f}: ratio={I3 / I2:.3f} "
                  f"sites={sum(L)} ({time.time() - t0:.0f} s)", flush=True)
    out = os.path.join(here, "reference", "circuit_vs_temperature.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
