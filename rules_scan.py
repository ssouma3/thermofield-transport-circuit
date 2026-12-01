"""Evidence for the two discretization rules.

Computes the ratio of the finite-reservoir current to the continuum NEGF
current against the number of modes M, for three block structures:

  A  chemical potentials in block interiors, blocks confined to the window
  B  chemical potentials on block boundaries, blocks confined to the window
  C  chemical potentials on block boundaries, blocks over the whole band

Structure C is the one used throughout the paper.  Writes
reference/rules_scan.csv.
"""
import csv
import os
import sys
import time

import numpy as np

import tfd_core as T

# --- the three block structures ------------------------------------------
A_INT = [(-0.20, -0.15), (-0.15, -0.12), (-0.12, -0.08),
         (-0.08, -0.025), (-0.025, 0.0), (0.0, 0.20)]
A_CNT = np.array([4, 10, 16, 10, 6, 34], dtype=float)

B_INT = [(-0.20, -0.15), (-0.15, -0.12), (-0.12, -0.10), (-0.10, -0.08),
         (-0.08, -0.025), (-0.025, 0.0), (0.0, 0.10), (0.10, 0.20)]
B_CNT = np.array([4, 10, 8, 8, 10, 6, 17, 17], dtype=float)

C_INT = list(T.TRANSPORT_INTERVALS)
C_CNT = np.array(T.MREF_COUNTS, dtype=float)

STRUCTS = {"A": (A_INT, A_CNT), "B": (B_INT, B_CNT), "C": (C_INT, C_CNT)}
VGS = (0.33, 0.48, 0.65)
MS = (16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 92, 112, 140, 180)


def counts(frac, M):
    raw = frac / frac.sum() * M
    c = np.maximum(np.floor(raw).astype(int), 1)
    while c.sum() < M:
        c[np.argmax(raw - c)] += 1
    while c.sum() > M:
        cand = np.where(c > 1)[0]
        j = cand[np.argmax(c[cand] - raw[cand])]
        c[j] -= 1
    return c


def grid(intervals, frac, M):
    ee, ww = [], []
    for (a, b), n in zip(intervals, counts(frac, M)):
        e, w = T.block_gl(a, b, int(n))
        ee.extend(e)
        ww.extend(w)
    idx = np.argsort(ee)
    return np.asarray(ee)[idx], np.asarray(ww)[idx]


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "reference", "rules_scan.csv")
    ref = {vg: T.negf_current(vg) for vg in VGS}
    for vg in VGS:
        print(f"NEGF Vg={vg:.2f}: {ref[vg]:.6e}", flush=True)
    rows = []
    for name, (intervals, cnt) in STRUCTS.items():
        for M in MS:
            t0 = time.time()
            g = grid(intervals, cnt, M)
            for vg in VGS:
                I = T.finite_reservoir_current(M, vg, grid=g)
                rows.append(dict(structure=name, M=M, Vg=vg,
                                 I=I, ratio=I / ref[vg]))
            print(f"  {name} M={M:3d}  "
                  + "  ".join(f"{vg:.2f}:{rows[-3 + i]['ratio']:.4f}"
                              for i, vg in enumerate(VGS))
                  + f"   ({time.time() - t0:.1f} s)", flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
