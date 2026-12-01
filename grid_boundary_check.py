#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnostic for the residual deficit at the transition point.

At the transition operating point (V_G = 0.48 V) the finite reservoir shows
two distinct features: a large, non-monotonic dip at small M, and a systematic
deficit of order ten per cent that persists up to large M.  This script
separates the two by moving one quadrature block boundary by +/- 0.02 eV and
repeating the sweep.

At small M the ratio swings between roughly 0.13 and 1.46, and the pattern
differs between the three boundary choices, so that behaviour is an artefact
of the quadrature grid.  At large M every boundary choice leaves a deficit
that does not close with increasing M, so the deficit itself is a genuine
systematic error of the present absorbing-boundary construction.  Its
magnitude, however, still varies by several per cent between grid choices,
which is why the paper identifies the separation of the absorbing-boundary
shape from the energy-range truncation as the subject of further work.

Usage
-----
    python grid_boundary_check.py

Runtime is a few seconds.  Writes grid_boundary_check.png.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tfd_core import negf_current, finite_reservoir_current, TRANSPORT_INTERVALS

VG = 0.48                       # transition operating point
EDGES = [-0.06, -0.08, -0.10]   # -0.08 eV is the boundary used in the paper
SIZES = [6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 52, 64, 80]

STYLE = {-0.06: ("#CC79A7", "o-", (0, (1.4, 1.6))),
         -0.08: ("#0072B2", "s-", None),
         -0.10: ("#009E73", "^-", (0, (6, 2.5)))}


def shifted_intervals(edge):
    """Return the quadrature blocks with the -0.12/-0.08 boundary moved."""
    iv = list(TRANSPORT_INTERVALS)
    iv[2] = (-0.12, edge)
    iv[3] = (edge, -0.025)
    return iv


def main():
    reference = negf_current(VG)
    curves = {}

    for edge in EDGES:
        intervals = shifted_intervals(edge)
        curves[edge] = np.array([
            finite_reservoir_current(M, VG, intervals=intervals) / reference
            for M in SIZES])
        tag = "  (used in the paper)" if abs(edge + 0.08) < 1e-9 else ""
        print(f"block edge {edge:+.2f} eV{tag}")
        print("   " + "  ".join(f"M={M}:{r:.3f}"
                                for M, r in zip(SIZES, curves[edge])))

    small = np.concatenate([curves[e][:4] for e in EDGES])
    large = {e: curves[e][-4:] for e in EDGES}
    print(f"\nsmall M (6-12), all boundaries:  "
          f"{small.min():.3f} to {small.max():.3f}")
    print("large M (40-80), mean per boundary:  " +
          ",  ".join(f"{e:+.2f} eV -> {v.mean():.3f}"
                     for e, v in large.items()))
    print("\nThe small-M scatter is a grid artefact: its pattern changes with\n"
          "the boundary.  The large-M deficit persists for every boundary\n"
          "choice and does not close with increasing M, although its magnitude\n"
          "retains some grid dependence.")

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.axhspan(0.9, 1.1, color="0.85", zorder=0)
    ax.axhline(1.0, color="0.35", ls="--", lw=1.0, zorder=1)
    for edge in EDGES:
        colour, marker, dash = STYLE[edge]
        label = f"block edge {edge:+.2f} eV"
        if dash is None:
            label += "  (paper)"
            ax.semilogy(SIZES, curves[edge], marker[0], ls="-", color=colour,
                        label=label, zorder=3)
        else:
            ax.semilogy(SIZES, curves[edge], marker[0], ls=dash, color=colour,
                        label=label, zorder=3)
    ax.set_xlabel("Reservoir mode number $M$")
    ax.set_ylabel("Finite reservoir / continuum NEGF")
    ax.set_title(f"Transition point $V_G$ = {VG:.2f} V:\n"
                 "sensitivity to one quadrature block boundary")
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig("grid_boundary_check.png", dpi=300)
    print("\nwrote grid_boundary_check.png")


if __name__ == "__main__":
    main()
