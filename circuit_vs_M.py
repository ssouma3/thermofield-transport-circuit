"""Current of the three schemes against the number of reservoir modes M.

For each M the energy-domain current of the finite thermofield reservoir,
scheme (ii), and the exact fixed point of the quantum-gate sequence,
scheme (iii), are computed on the same parent discretization, with the
Lanczos chains kept at their full length.  Writes reference/circuit_vs_M.csv.
"""
import csv
import os
import sys
import time

import numpy as np

import tfd_core as T
from tfd_core import (build_TFD_sector, transport_grid, muL, muR, Nch,
                      T_DEFAULT)
from gate_level import exact_fixed_point_current

VGS = (0.33, 0.48, 0.65)
MS = (14, 16, 20, 24, 28, 32, 40, 56, 72, 92, 112, 140)


def full_chain_lengths(M):
    eps, w = transport_grid(M)
    specs = [(muL, True, 0), (muL, False, 0),
             (muR, True, Nch - 1), (muR, False, Nch - 1)]
    out = []
    for mu, filled, _ in specs:
        _, a, _, _ = build_TFD_sector(eps, w, mu, T_DEFAULT, filled,
                                      chain_length=None)
        out.append(len(a))
    return tuple(out)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "reference", "circuit_vs_M.csv")
    negf = {vg: T.negf_current(vg) for vg in VGS}
    rows = []
    for M in MS:
        t0 = time.time()
        L = full_chain_lengths(M)
        for vg in VGS:
            I2 = T.finite_reservoir_current(M, vg)
            I3 = exact_fixed_point_current(vg, L, M=M)
            rows.append(dict(M=M, Vg=vg, chains="-".join(map(str, L)),
                             qubits=Nch + sum(L), negf=negf[vg],
                             reservoir=I2, circuit=I3))
        print(f"M={M:3d} chains={L} qubits={Nch+sum(L):3d} "
              f"({time.time()-t0:.1f} s)", flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
