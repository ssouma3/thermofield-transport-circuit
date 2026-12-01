#!/usr/bin/env python3
"""Minimum subthreshold swing against temperature, for four channel lengths.

Figure 8(b) of the paper shows that the swing saturates below about 30 K.
The saturated value is set by tunneling through the finite channel rather
than by the thermal broadening, and this script produces the evidence for
that statement directly: the swing of each channel length follows the
thermal limit at high temperature and settles onto its own floor at low
temperature.

Scheme (i), the continuum NEGF, is used throughout, so the result is a
property of the device and not of the finite reservoir.

    python swing_vs_length.py        # writes reference/swing_vs_length.csv
"""
import os

import numpy as np
import pandas as pd

import tfd_core as T
from tfd_core import negf_current

HERE = os.path.dirname(os.path.abspath(__file__))

NCHS = (2, 4, 6, 8)
TEMPS = (300., 200., 150., 100., 77., 50., 30., 20., 10., 4., 2.)
VG = np.arange(0.20, 1.001, 0.005)


def set_channel(n):
    T.Nch = n
    T.channel_H.__defaults__ = (n,)


def min_swing(vg, cur):
    """Steepest point of the transfer characteristic, in mV/dec.

    The same definition as make_paper_figures.min_swing: the window runs
    from one decade below the ON current to four decades below it.
    """
    s = 1e3 * np.abs(np.gradient(vg, np.log10(cur)))
    w = (cur < 0.1 * cur[0]) & (cur > 1e-4 * cur[0])
    return s[w].min()


def main():
    rows = []
    for n in NCHS:
        set_channel(n)
        for temp in TEMPS:
            cur = np.array([negf_current(v, T=temp) for v in VG])
            rows.append({"Nch": n, "T": temp,
                         "swing": min_swing(VG, cur)})
            print(f"  Nch={n}  T={temp:5.0f} K  "
                  f"SS={rows[-1]['swing']:7.2f} mV/dec", flush=True)
    out = f"{HERE}/reference/swing_vs_length.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)

    d = pd.DataFrame(rows)
    sat = d[d["T"] == 2.0].set_index("Nch")["swing"]
    print("\nsaturated swing and its scaling with the channel length")
    for n in NCHS:
        print(f"  Nch={n}: {sat[n]:7.2f} mV/dec   "
              f"N*SS={n * sat[n]:6.1f}   N^2*SS={n * n * sat[n]:6.1f}")


if __name__ == "__main__":
    main()
