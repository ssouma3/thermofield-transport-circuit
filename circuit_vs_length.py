"""Trotter error of the quantum-gate sequence against the channel length.

For each channel length the energy-domain current of the finite thermofield
reservoir, scheme (ii), is compared with the exact fixed point of the
quantum-gate sequence, scheme (iii), on the same discretization and with the
Lanczos chains kept at full length.  Writes reference/circuit_vs_length.csv.
"""
import csv
import os
import sys

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

import tfd_core as T
from tfd_core import build_TFD_sector, transport_grid, muL, muR, T_DEFAULT
from gate_level import onebody_gate_unitary, DT

M = 40
NCHS = (2, 4, 6, 8)
VGS = (0.34, 0.48, 0.66)


def set_channel(n):
    T.Nch = n
    T.channel_H.__defaults__ = (n,)


def full_chain_lengths():
    eps, w = transport_grid(M)
    specs = [(muL, True), (muL, False), (muR, True), (muR, False)]
    return tuple(len(build_TFD_sector(eps, w, mu, T_DEFAULT, filled,
                                      chain_length=None)[1])
                 for mu, filled in specs)


def fixed_point_current(Vg, chain_lengths, dt=DT, order=2):
    """Same as gate_level.exact_fixed_point_current, with the current read on
    the first intra-channel bond so that it also works for Nch = 2."""
    h, kappa, nt = T.build_circuit_model(Vg, chain_lengths, M=M)
    U = onebody_gate_unitary(h, dt, order=order)
    rhalf = np.exp(-kappa * dt / 2)
    R = np.diag(np.sqrt(rhalf))
    Qh = np.diag((1 - rhalf) * nt)
    C = solve_discrete_lyapunov(R @ U @ R, R @ U @ Qh @ U.conj().T @ R + Qh)
    return abs(2 * T.tch * np.imag(C[0, 1]))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    rows = []
    for n in NCHS:
        set_channel(n)
        L = full_chain_lengths()
        for vg in VGS:
            I2 = T.finite_reservoir_current(M, vg)
            I3 = fixed_point_current(vg, L)
            rows.append(dict(Nch=n, Vg=vg, qubits=n + sum(L),
                             reservoir=I2, circuit=I3, ratio=I3 / I2))
            print(f"Nch={n} Vg={vg:.2f}: ratio={I3 / I2:.3f}", flush=True)
    set_channel(4)
    out = os.path.join(here, "reference", "circuit_vs_length.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)
    r = np.array([x["ratio"] for x in rows])
    print(f"ratio range {r.min():.3f} to {r.max():.3f}")


if __name__ == "__main__":
    sys.exit(main())
