#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qubit count against accuracy.

The converged parent discretisation is fixed, and the four Lanczos chains
are truncated to a common length L.  The qubit count is Nch + 4L, and the
error is measured against the continuum NEGF reference.  Because the
untruncated calculation now converges in the number of modes, this curve is
a statement about the representation rather than about one truncation.

The calculation is in the energy domain throughout, so it costs seconds and
is not limited by what a state vector can hold.

Usage
-----
    python resource_curve.py

Writes resource_curve.csv.
"""

import os
import time

import numpy as np
import pandas as pd

import tfd_core as T

HERE = os.path.dirname(os.path.abspath(__file__))

M_PARENT = 140
VGS = (0.33, 0.48, 0.65)
LENGTHS = list(range(2, 31)) + [35, 40, 50, 60, 80]


def main():
    t0 = time.time()
    ref = {v: T.negf_current(v) for v in VGS}
    eps, w = T.transport_grid(M_PARENT)

    full = []
    for mu in (T.muL, T.muR):
        for filled in (True, False):
            _, a, _, _ = T.build_TFD_sector(eps, w, mu, T.T_DEFAULT, filled)
            full.append(len(a))
    print(f"untruncated chain lengths at M = {M_PARENT}: {tuple(full)}  "
          f"({T.Nch + sum(full)} qubits)")

    rows = []
    for L in LENGTHS:
        cl = tuple(min(L, n) for n in full)
        nq = T.Nch + sum(cl)
        r = [T.finite_reservoir_current(M_PARENT, v, chain_lengths=cl)
             / ref[v] for v in VGS]
        err = max(abs(x - 1) for x in r)
        rows.append(dict(L=L, qubits=nq, chain_lengths=str(cl),
                         **{f"ratio_{v}": x for v, x in zip(VGS, r)},
                         worst_error=err))
        print(f"  L={L:3d}  {nq:4d} qubits  "
              + "  ".join(f"{x:7.4f}" for x in r)
              + f"   worst {err*100:7.2f} %")

    df = pd.DataFrame(rows)
    df.to_csv(f"{HERE}/reference/resource_curve.csv", index=False)
    print(f"\nwrote resource_curve.csv  ({time.time()-t0:.0f} s)")

    for target in (0.50, 0.20, 0.10, 0.05, 0.02, 0.01):
        ok = df[df.worst_error < target]
        if len(ok):
            row = ok.iloc[0]
            print(f"  within {target*100:4.0f} % : "
                  f"L = {int(row.L):3d},  {int(row.qubits):4d} qubits")
        else:
            print(f"  within {target*100:4.0f} % : not reached up to "
                  f"{int(df.qubits.max())} qubits")


if __name__ == "__main__":
    main()
