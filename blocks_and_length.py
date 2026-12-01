"""Data for (1) the block-structure comparison and (2) the channel-length scan.

(1) Transfer characteristic computed with two block structures that differ
    only in whether the blocks cover the whole lead band or the bias window
    alone, with the chemical potentials on block boundaries in both cases.
(2) Transfer characteristic at 4 K for several channel lengths, with the
    continuum NEGF reference and the finite thermofield reservoir.
"""
import csv
import os
import sys
import time

import numpy as np

import tfd_core as T

M_FIX = 140
VGS = np.round(np.arange(0.20, 1.001, 0.02), 3)
NCHS = (2, 4, 6, 8)

# blocks on boundaries, window only (the "B" structure of rules_scan.py)
B_INT = [(-0.20, -0.15), (-0.15, -0.12), (-0.12, -0.10), (-0.10, -0.08),
         (-0.08, -0.025), (-0.025, 0.0), (0.0, 0.10), (0.10, 0.20)]
B_CNT = np.array([4, 10, 8, 8, 10, 6, 17, 17], dtype=float)


def counts(frac, M):
    raw = frac / frac.sum() * M
    c = np.maximum(np.floor(raw).astype(int), 1)
    while c.sum() < M:
        c[np.argmax(raw - c)] += 1
    while c.sum() > M:
        cand = np.where(c > 1)[0]
        c[cand[np.argmax(c[cand] - raw[cand])]] -= 1
    return c


def grid(intervals, frac, M):
    ee, ww = [], []
    for (a, b), n in zip(intervals, counts(frac, M)):
        e, w = T.block_gl(a, b, int(n))
        ee.extend(e)
        ww.extend(w)
    idx = np.argsort(ee)
    return np.asarray(ee)[idx], np.asarray(ww)[idx]


def set_channel(n):
    T.Nch = n
    T.channel_H.__defaults__ = (n,)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    t0 = time.time()

    gB = grid(B_INT, B_CNT, M_FIX)
    rows = []
    for vg in VGS:
        rows.append(dict(Vg=vg, negf=T.negf_current(vg),
                         whole_band=T.finite_reservoir_current(M_FIX, vg),
                         window_only=T.finite_reservoir_current(M_FIX, vg,
                                                                grid=gB)))
    out1 = os.path.join(here, "reference", "block_structure_idvg.csv")
    with open(out1, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out1}  ({time.time() - t0:.1f} s)", flush=True)

    rows = []
    for n in NCHS:
        t1 = time.time()
        set_channel(n)
        for vg in VGS:
            rows.append(dict(Nch=n, Vg=vg, negf=T.negf_current(vg),
                             reservoir=T.finite_reservoir_current(M_FIX, vg)))
        print(f"  Nch={n} done ({time.time() - t1:.1f} s)", flush=True)
    set_channel(4)
    out2 = os.path.join(here, "reference", "channel_length_idvg.csv")
    with open(out2, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out2)


if __name__ == "__main__":
    sys.exit(main())
