#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Draft figures for the paper, in the order in which they would appear.

    Fig. 1  construction of the three layers, and the gate action
    Fig. 2  agreement of the three layers versus reservoir mode number
    Fig. 3  decomposition of the error (Trotter order, reservoir size)
    Fig. 4  temperature dependence and the subthreshold swing
    Fig. 5  interacting regime

Panels drawn from stored values are read from reference/checkpoints.json.
The transfer characteristics in Fig. 3(b) and the whole of Fig. 4 are
recomputed from tfd_core.py, which takes about ninety seconds in total.

Usage
-----
    python make_paper_figures.py

Figures are written to figures/paper/ next to this file.
"""

import json
import os
import pickle
import sys
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
from matplotlib.lines import Line2D
import matplotlib.transforms as transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tfd_core import (negf_current, finite_reservoir_current, kB, Nch, tch,
                      muL, muR, TRANSPORT_INTERVALS, circuit_grid,
                      CIRCUIT_CHAINS)
import pandas as pd

OUT = os.path.join(HERE, "figures", "paper")
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(HERE, "reference", "checkpoints.json"),
          encoding="utf-8") as _f:
    REF = json.load(_f)

UA = 1.602176634e-19 / 6.582119569e-16 * 1e6

plt.rcParams.update({
    "font.size": 10.5, "axes.labelsize": 11.5,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "legend.fontsize": 9, "lines.linewidth": 1.7,
    "axes.unicode_minus": False, "savefig.dpi": 300,
})
PANEL = dict(fontsize=12, fontweight="bold", loc="left", pad=7)

C = {"0.33": "#0072B2", "0.48": "#E69F00", "0.65": "#009E73"}
MK = {"0.33": "o", "0.48": "s", "0.65": "^"}


# ======================================================================
# The construction: the three schemes, drawn
# ======================================================================
def fig_construction(ax):
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 9.0)
    ax.axis("off")

    CX0, CDX = 5.3, 0.52                      # channel sites
    CX1 = CX0 + CDX * (Nch - 1)

    def channel(y, tag=True):
        ax.plot([CX0, CX1], [y, y], "-", color="#1a1a1a", lw=1.4, zorder=3)
        for i in range(Nch):
            ax.add_patch(Circle((CX0 + CDX * i, y), 0.17,
                                fc="#1a1a1a", ec="none", zorder=4))
        if tag:
            ax.text((CX0 + CX1) / 2, y + 0.40, "channel", ha="center",
                    fontsize=8.5, color="0.25")

    def row_label(y, text, colour):
        ax.text(0.05, y, text, fontsize=9.2, fontweight="bold",
                color=colour, ha="left", va="center")

    # --- layer 1 --------------------------------------------------------
    y = 7.7
    row_label(y, "(i) continuum\n     NEGF", "#0072B2")
    for x0, lab in ((2.5, r"$\Sigma_S$"), (8.1, r"$\Sigma_D$")):
        ax.add_patch(Rectangle((x0, y - 0.45), 1.9, 0.9, fc="#cfe3f5",
                               ec="#0072B2", lw=1.1, zorder=2))
        ax.text(x0 + 0.95, y, lab, ha="center", va="center", fontsize=11)
        ax.text(x0 + 0.95, y - 0.76, "semi-infinite lead", ha="center",
                fontsize=7.6, color="0.35")
    channel(y)
    ax.plot([4.4, CX0], [y, y], "-", color="0.45", lw=1.0, zorder=2)
    ax.plot([CX1, 8.1], [y, y], "-", color="0.45", lw=1.0, zorder=2)

    # --- layer 2 --------------------------------------------------------
    y = 4.6
    row_label(y, "(ii) finite thermofield\n      reservoir", "#009E73")
    for side in (-1, +1):
        xa = CX0 - 0.80 if side < 0 else CX1 + 0.80
        for dy, fill, name in ((+0.70, True, "filled"),
                               (-0.70, False, "empty")):
            xs = [xa + side * 0.60 * k for k in range(4)]
            ax.plot([xs[0], xs[-1]], [y + dy, y + dy], "-",
                    color="#1a1a1a", lw=1.2, zorder=3)
            for k, xc in enumerate(xs):
                if k >= 1:
                    ax.add_patch(Circle((xc, y + dy), 0.30, fc="#D55E00",
                                        ec="none", alpha=0.09 * k, zorder=2))
                ax.add_patch(Circle((xc, y + dy), 0.155,
                                    fc="#1a1a1a" if fill else "white",
                                    ec="#1a1a1a", lw=1.0, zorder=4))
            ax.plot([xs[0], CX0 if side < 0 else CX1], [y + dy, y],
                    "-", color="0.45", lw=1.0, zorder=3)
            if side < 0:
                ax.text(xs[-1] - 0.45, y + dy, name, ha="right",
                        va="center", fontsize=8, color="0.3")
    channel(y, tag=False)
    ax.text((CX0 + CX1) / 2, y + 1.30, "Lanczos chains", ha="center",
            fontsize=8.5, color="0.25")
    ax.text((CX0 + CX1) / 2, y - 1.35, "absorption and refilling "
            "at the chain ends", ha="center", fontsize=8.5, color="#D55E00")

    # --- layer 3 --------------------------------------------------------
    y = 1.4
    row_label(y, "(iii) quantum circuit", "#CC79A7")
    for k in range(5):
        yy = y + 0.80 - 0.40 * k
        ax.plot([2.5, 10.6], [yy, yy], "-", color="0.35", lw=0.9, zorder=2)
    for xg, lab, col in ((3.3, "JW\nhop", "#1a1a1a"),
                         (5.1, r"$V_{nn}$" + "\nphase", "#1a1a1a"),
                         (6.9, "on-site\nphase", "#1a1a1a"),
                         (8.9, "collision\nreset", "#D55E00")):
        ax.add_patch(Rectangle((xg - 0.52, y - 0.80), 1.04, 1.95,
                               fc="white", ec=col, lw=1.2, zorder=3))
        ax.text(xg, y + 0.18, lab, ha="center", va="center", fontsize=7.6,
                color=col, zorder=4)

    # --- arrows between the layers ---------------------------------------
    for y0, y1, text in ((6.95, 6.25, "discretize + thermofield"),
                         (3.00, 2.45, "Jordan\u2013Wigner")):
        ax.add_patch(FancyArrowPatch(((CX0 + CX1) / 2, y0),
                                     ((CX0 + CX1) / 2, y1),
                                     arrowstyle="-|>", mutation_scale=14,
                                     color="0.45", lw=1.3))
        ax.text((CX0 + CX1) / 2 + 0.35, (y0 + y1) / 2, text, fontsize=8,
                color="0.35", va="center")



# ======================================================================
# Band edges against the gate voltage
# ======================================================================
# Not used by the figures of the paper: the band edge against the gate
# voltage is shown instead as panel (a) of Fig. 5, by fig_profile below.
def fig_band_edge(ax):
    vg = np.linspace(0.0, 1.1, 400)
    onsite = -vg
    top = -vg + 2 * tch
    bot = -vg - 2 * tch

    ax.fill_between(vg, bot, top, color="#cfe3f5", alpha=0.65,
                    label="channel band")
    ax.plot(vg, onsite, "-", color="#0072B2", lw=1.6,
            label="on-site energy $-V_G$")
    ax.plot(vg, top, "-", color="#0072B2", lw=0.9, alpha=0.8)
    ax.plot(vg, bot, "-", color="#0072B2", lw=0.9, alpha=0.8)

    ax.axhspan(muR, muL, color="#D55E00", alpha=0.18, zorder=0)
    ax.axhline(muL, color="#D55E00", lw=1.2, ls="--")
    ax.axhline(muR, color="#D55E00", lw=1.2, ls="--")
    ax.text(1.08, muL + 0.035, r"$\mu_S$", color="#D55E00", ha="right",
            fontsize=10)
    ax.text(1.08, muR - 0.075, r"$\mu_D$", color="#D55E00", ha="right",
            fontsize=10)

    for v in (0.33, 0.48, 0.65):
        key = f"{v:.2f}"
        ax.axvline(v, color=C[key], lw=1.0, ls=":", alpha=0.9)
        ax.plot([v], [-v + 2 * tch], MK[key], color=C[key], ms=7,
                mec="white", mew=0.8, zorder=5)
    ax.text(0.33, 0.52, "ON", ha="center", fontsize=9, color=C["0.33"],
            fontweight="bold")
    ax.text(0.48, 0.52, "transition", ha="center", fontsize=9,
            color=C["0.48"], fontweight="bold")
    ax.text(0.65, 0.52, "deep OFF", ha="center", fontsize=9, color=C["0.65"],
            fontweight="bold")

    ax.annotate("band top leaves\nthe bias window",
                xy=(0.50, -0.10), xytext=(0.72, 0.17), fontsize=8.5,
                color="0.25",
                arrowprops=dict(arrowstyle="->", color="0.45", lw=1.0))

    ax.set_xlabel("$V_G$ (V)")
    ax.set_ylabel("Energy (eV)")
    ax.set_xlim(0, 1.1)
    ax.set_ylim(-1.2, 0.62)
    ax.set_title("(b) Gate action on the channel", **PANEL)
    ax.legend(loc="lower left", framealpha=0.92)
    ax.grid(alpha=0.22)


# ======================================================================
# Star and chain geometry of one branch
# ======================================================================
def fig_star_chain(ax):
    """Star geometry before, and chain geometry after, the Lanczos step."""
    from matplotlib.patches import Rectangle as _Rect
    CF, CK = "#0072B2", "#009E73"
    FS, FSL = 13, 12
    ax.set_xlim(-0.6, 27.2)
    ax.set_ylim(-5.4, 5.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.grid(False)

    # ---------------- (a) star ----------------
    Mfig = 12
    xc, xm = 1.0, 4.4
    ys = np.linspace(-4.3, 4.3, Mfig)
    gw = 2.6 * np.exp(-((np.arange(Mfig) - 5.5) / 3.6) ** 2) + 0.35

    ax.annotate("", xy=(xm + 1.5, 4.75), xytext=(xm + 1.5, -4.75),
                arrowprops=dict(arrowstyle="<->", color="0.55", lw=1.1))
    ax.text(xm + 1.8, 0, "energy", rotation=90, va="center",
            fontsize=FSL, color="0.45")

    ax.add_patch(plt.Circle((xc, 0), 0.34, fc="#F0E442", ec="0.2", lw=1.4,
                            zorder=4))
    ax.text(xc, -1.25, "channel end", ha="center", fontsize=FSL)

    for k, (y, lw) in enumerate(zip(ys, gw)):
        ax.plot([xc + 0.34, xm - 0.30], [0, y], "-", color=CF,
                lw=lw, alpha=0.85, zorder=2)
        ax.add_patch(plt.Circle((xm, y), 0.30, fc=CF, alpha=0.78,
                                ec="0.2", lw=1.1, zorder=4))
    for k, lab in ((0, "1"), (Mfig - 1, r"M_X^{\rm (b)}")):
        ax.text(xm + 0.60, ys[k], rf"$\varepsilon_{{{lab}}}$", va="center",
                fontsize=FS)
    ax.text(xm + 0.60, ys[5], r"$\varepsilon_k$", va="center", fontsize=FS)
    ax.text(2.25, 1.95, r"$v_k$", fontsize=FS, color=CF)
    ax.text(2.7, 5.15, "(a) star geometry", ha="center", fontsize=FS + 1,
            fontweight="bold")

    # ---------------- arrow ----------------
    ax.annotate("", xy=(9.7, 0), xytext=(8.0, 0),
                arrowprops=dict(arrowstyle="-|>", color="0.25", lw=2.2))
    ax.text(8.85, 0.55, "Lanczos", ha="center", fontsize=FS)
    ax.text(8.85, -1.25, "orthogonal\n(exact)", ha="center", fontsize=FSL,
            color="0.3")

    # ---------------- (b) chain ----------------
    L, dx = 7, 1.12
    Kfig = int(round(0.7 * L))          # the absorbing region of Eq. (6)
    x0 = 12.9
    xend = x0 + (Mfig - 1) * dx
    xa = x0 + (L - Kfig) * dx - 0.5 * dx
    xb = x0 + (L - 1) * dx + 0.56
    ax.add_patch(_Rect((xa, -0.92), xb - xa, 1.84,
                       fc=CK, alpha=0.13, ec="none", zorder=0))
    ax.text((xa + xb) / 2, 1.14,
            r"absorbing region: $K_X^{\rm (b)} = 0.7\,L_X^{\rm (b)}$ sites",
            ha="center", fontsize=FSL, color="#00674d")

    ax.add_patch(plt.Circle((11.1, 0), 0.34, fc="#F0E442", ec="0.2", lw=1.4,
                            zorder=4))
    ax.text(11.1, -1.25, "channel end", ha="center", fontsize=FSL)
    ax.plot([11.44, x0 - 0.30], [0, 0], "-", color=CF, lw=2.4, zorder=2)
    ax.text((11.44 + x0 - 0.30) / 2, 0.32, r"$\kappa$", ha="center",
            fontsize=FS + 1, color=CF)

    for n in range(Mfig):
        x = x0 + n * dx
        kept = n < L
        absorbing = kept and n >= L - Kfig
        fc = CK if absorbing else CF
        ax.add_patch(plt.Circle((x, 0), 0.30,
                                fc=fc if kept else "0.80",
                                alpha=0.85 if kept else 0.55,
                                ec="0.2" if kept else "0.6",
                                lw=1.1, ls="-" if kept else ":", zorder=4))
        if n < 4 or n == L - 1:
            ax.text(x, -1.25, rf"$\alpha_{{{n+1}}}$", ha="center",
                    fontsize=FS)
        if absorbing and n in (L - Kfig, L - 1):
            ax.text(x, 0.62, rf"$\eta_{{{n+1}}}$", ha="center", fontsize=FSL,
                    color="#00674d")
        if n < Mfig - 1:
            dashed = n >= L - 1
            ax.plot([x + 0.30, x + dx - 0.30], [0, 0],
                    ":" if dashed else "-",
                    color="0.6" if dashed else "k",
                    lw=1.0 if dashed else 1.4, zorder=2)
            if n < 3:
                ax.text(x + dx / 2, 0.30, rf"$\beta_{{{n+1}}}$", ha="center",
                        fontsize=FS)

    for lo, hi, lab, col in ((x0 - 0.45, x0 + (L - 1) * dx + 0.45,
                              r"kept: $L_X^{\rm (b)}$ sites", "0.2"),
                             (x0 + L * dx - 0.45, xend + 0.45,
                              r"deleted: $M_X^{\rm (b)}-L_X^{\rm (b)}$ sites",
                              "0.5")):
        ax.plot([lo, lo, hi, hi], [-2.35, -2.65, -2.65, -2.35], "-",
                color=col, lw=1.1)
        ax.text((lo + hi) / 2, -3.35, lab, ha="center", fontsize=FSL,
                color=col)

    ax.text((x0 + xend) / 2, 5.15, "(b) chain geometry", ha="center",
            fontsize=FS + 1, fontweight="bold")


# ======================================================================
# Energy blocks of the lead discretization
# ======================================================================
WINDOW_ONLY = (-0.20, 0.20)


def fig_blocks(axes):
    """How the lead band is divided into blocks."""
    import tfd_core as TC
    FS, FSL = 11, 9.5
    CB, CO = "#0072B2", "#D55E00"

    ax = axes[0]
    E = np.linspace(-2.05 * TC.tlead, 2.05 * TC.tlead, 4001)
    g = TC.Gamma_exact(E)
    ax.fill_between(E, 0, g, color="0.88", zorder=1)
    ax.plot(E, g, "-", color="0.25", lw=1.8, zorder=4)
    top = float(np.nanmax(g)) * 1.55
    ax.set_ylim(0, top)

    edges = sorted({a for a, _ in TC.TRANSPORT_INTERVALS}
                   | {b for _, b in TC.TRANSPORT_INTERVALS})
    for x in edges:
        ax.plot([x, x], [0, top * 0.60], ":", color=CB, lw=1.0, zorder=3)
    eps, _ = TC.transport_grid(40)
    ax.plot(eps, np.full_like(eps, top * 0.655), "|", color=CB, ms=6,
            mew=1.1, zorder=5)
    ax.text(-2.0, top * 0.695, "quadrature nodes, $M=40$", fontsize=FSL,
            color=CB, ha="left")
    ax.axvspan(TC.muR, TC.muL, color="#F2C14E", alpha=0.55, zorder=0)
    ax.annotate("bias window", xy=(0.0, top * 0.30), xytext=(0.75, top * 0.42),
                fontsize=FSL, color="0.25",
                arrowprops=dict(arrowstyle="->", color="0.45", lw=1.0))

    for y, lo, hi, col, lab in ((top * 0.95, -2 * TC.tlead, 2 * TC.tlead, CB,
                                 "blocks over the whole lead band"),
                                (top * 0.82, -0.20, 0.20, CO,
                                 "blocks confined to the bias window")):
        ax.annotate("", xy=(lo, y), xytext=(hi, y),
                    arrowprops=dict(arrowstyle="<->", color=col, lw=1.5))
        ax.text(lo if col == CB else 0.30, y - top * 0.065, lab,
                ha="left", va="bottom", fontsize=FSL, color=col)

    ax.set_xlim(-2.25, 2.25)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xticklabels([r"$-2t_{\rm lead}$", "$-1$", "0", "1",
                        r"$+2t_{\rm lead}$"])
    ax.set_xlabel("Energy $E$ (eV)")
    ax.set_ylabel(r"$\Gamma(E)$ (eV)")
    ax.set_yticks([])
    ax.set_title("(a) Extent of the blocks", **PANEL)

    ax = axes[1]
    Ez = np.linspace(-0.22, 0.22, 2001)
    fL = TC.fermi(Ez, TC.muL, TC.T_DEFAULT)
    fR = TC.fermi(Ez, TC.muR, TC.T_DEFAULT)
    ax.plot(Ez, fR, "-", color="0.25", lw=1.6, zorder=4)
    ax.plot(Ez, fL, "-", color="0.25", lw=1.6, zorder=4)
    ax.text(-0.155, 0.55, r"$f(E-\mu_D)$", fontsize=FSL, color="0.25")
    ax.text(0.045, 0.55, r"$f(E-\mu_S)$", fontsize=FSL, color="0.25")

    on = [-0.20, -0.15, -0.12, -0.10, -0.08, -0.025, 0.0, 0.10, 0.20]
    inside = [-0.20, -0.15, -0.12, -0.08, -0.025, 0.0, 0.20]
    for y, xs, col, lab in ((1.30, on, CB, r"$\mu$ on block boundaries"),
                            (1.08, inside, CO, r"$\mu$ inside a block")):
        ax.plot([-0.21, 0.21], [y, y], "-", color="0.75", lw=1.0, zorder=2)
        ax.plot(xs, np.full(len(xs), y), "|", color=col, ms=13, mew=1.8,
                zorder=3)
        ax.text(-0.21, y + 0.055, lab, fontsize=FSL, color=col, ha="left")
    for x in (TC.muR, TC.muL):
        ax.plot([x, x], [0, 1.42], "--", color=CO, lw=1.4, zorder=1)
    ax.text(TC.muR, -0.10, r"$\mu_D$", color=CO, fontsize=FS, ha="center")
    ax.text(TC.muL, -0.10, r"$\mu_S$", color=CO, fontsize=FS, ha="center")

    ax.set_xlim(-0.225, 0.225)
    ax.set_ylim(-0.04, 1.50)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Energy $E$ (eV)")
    ax.set_ylabel("Occupation")
    ax.set_title("(b) Position of the chemical potentials", **PANEL)


# ======================================================================
# The three schemes against the number of reservoir modes
# ======================================================================
def fig_schemes_vs_M(ax):
    """The three schemes against the number of reservoir modes."""
    d = pd.read_csv(f"{HERE}/reference/circuit_vs_M.csv")
    for vg in ("0.33", "0.48", "0.65"):
        s = d[np.isclose(d.Vg, float(vg))].sort_values("M")
        ax.axhline(float(s.negf.iloc[0]) * UA, ls=(0, (6, 3)), lw=1.3,
                   color=C[vg], zorder=2)
        ax.loglog(s.M, s.reservoir * UA, MK[vg] + "-", color=C[vg], ms=4.5,
                  lw=1.6, zorder=3, label=f"$V_G$ = {float(vg):.2f} V")
        ax.loglog(s.M, s.circuit * UA, "D", ms=7.5, mfc="none", mec="black",
                  mew=1.0, ls="none", zorder=4)
    ax.set_xlabel("Reservoir mode number $M$")
    ax.set_ylabel(r"$|I_D|$ ($\mu$A)")
    ax.set_xticks([14, 20, 28, 40, 56, 92, 140])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("(a) The three schemes at the three operating points",
                 **PANEL)
    ax.grid(alpha=0.25, which="both")
    handles = [
        Line2D([], [], ls=(0, (6, 3)), color="0.35",
               label="(i) continuum NEGF"),
        Line2D([], [], ls="-", marker="o", color="0.35", ms=4.5,
               label="(ii) finite thermofield reservoir"),
        Line2D([], [], ls="none", marker="D", mfc="none", mec="black",
               mew=1.0, ms=7.5, label="(iii) quantum-gate sequence"),
    ]
    handles += [Line2D([], [], ls="-", marker=MK[v], color=C[v], ms=4.5,
                       label=f"$V_G$ = {float(v):.2f} V")
                for v in ("0.33", "0.48", "0.65")]
    # leave a clear band under the data for the legend
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo / 14.0, hi)
    ax.legend(handles=handles, loc="lower center", framealpha=0.95,
              fontsize=8.0, ncol=2)


# ======================================================================
# Sampled trajectories against the exact fixed point
# ======================================================================
# Not used by the figures of the paper, which report the sampled
# trajectories as numbers in the text.  Kept for a planned figure of the
# finite-shot estimate against the exact fixed point.
def fig_sampling(ax):
    """Sampled trajectories against the exact fixed point of the same gate
    sequence, for the sixteen-qubit configuration."""
    sm = pd.DataFrame(REF["sampling"])
    x = np.arange(len(sm))
    ax.semilogy(x, sm.exact_fixed_point * UA, "D", ms=9.0, mfc="none",
                mec="black", mew=1.2, ls="none",
                label="exact fixed point of the gate sequence")
    ax.errorbar(x + 0.12, sm.circuit * UA, yerr=sm.circuit_sem * UA,
                fmt="x", ms=9, mew=1.8, color="#CC79A7", ls="none",
                capsize=4, label="sampled quantum trajectories")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$V_G$ = {v:.2f} V" for v in sm.Vg])
    ax.set_xlim(-0.5, len(sm) - 0.3)
    ax.set_ylabel(r"$|I_D|$ ($\mu$A)")
    ax.set_title("(b) Cost of estimating the current by sampling", **PANEL)
    ax.set_ylim(sm.exact_fixed_point.min() * UA * 0.35,
                sm.exact_fixed_point.max() * UA * 9.0)
    ax.grid(alpha=0.25, which="both", axis="y")
    ax.legend(loc="upper right", framealpha=0.95, fontsize=8.5)


# ======================================================================
# Trotter error, and the transfer characteristic against M
# ======================================================================
def fig_trotter_error(ax):
    d = pd.DataFrame(REF["trotter"])
    for vg in ("0.33", "0.48", "0.65"):
        s = d[np.isclose(d.Vg, float(vg))].sort_values("dt")
        e2 = np.abs(s.ratio2.values - 1.0) * 100
        e1 = np.abs(s.ratio1.values - 1.0) * 100
        ax.loglog(s.dt, e1, MK[vg] + "--", color=C[vg], ms=5.0, mfc="none")
        ax.loglog(s.dt, e2, MK[vg] + "-", color=C[vg], ms=5.0)
    dt = np.array(sorted(d.dt.unique()))
    def guide(x, p):                      # the two grey reference slopes
        return (2.2 if p == 1 else 0.02) * (x / dt[0]) ** p
    for p, xlab, lab in ((1, 0.047, r"$\propto \Delta t$"),
                         (2, 0.055, r"$\propto \Delta t^{2}$")):
        ax.loglog(dt, guide(dt, p), ":", color="0.55", lw=1.2)
        # sit the label just under its own line rather than at a fixed point
        ax.text(xlab, guide(xlab, p) * 0.60, lab, color="0.4", fontsize=10,
                ha="center", va="top")
    ax.set_xlabel(r"Trotter step $\Delta t$ (1/eV)")
    ax.set_ylabel("Error against the finite reservoir (%)")
    ax.set_title("Error of the Trotter decomposition", **PANEL)
    ax.grid(alpha=0.25, which="both")
    handles = [Line2D([], [], ls="--", marker="o", color="0.35", mfc="none",
                      ms=5.0, label="first-order step"),
               Line2D([], [], ls="-", marker="o", color="0.35", ms=5.0,
                      label="second-order step")]
    handles += [Line2D([], [], ls="-", marker=MK[v], color=C[v], ms=5.0,
                       label=f"$V_G$ = {float(v):.2f} V")
                for v in ("0.33", "0.48", "0.65")]
    ax.legend(handles=handles, loc="lower right", framealpha=0.92,
              fontsize=8.0, ncol=2)


M_SHOWN = (16, 20, 24, 28, 40, 140)
DASH = {16: (0, (1.2, 1.6)), 20: (0, (3.5, 1.8)), 24: (0, (6, 2.5)),
        28: (0, (5, 1.6, 1, 1.6)),
        40: (0, (9, 2.5, 1.5, 2.5)), 140: (0, (3, 1.6, 1.6, 1.6, 1, 1.6))}
CLR = {16: "#4C1D95", 20: "#B5179E", 24: "#1F6FB2", 28: "#E07B00",
       40: "#0E7C6B", 140: "#5E8C1A"}


def compute_transfer_vs_M():
    vg = np.arange(0.20, 1.001, 0.02)
    negf = np.array([negf_current(v) for v in vg]) * UA
    res = {M: np.array([finite_reservoir_current(M, v) for v in vg]) * UA
           for M in M_SHOWN}
    return vg, negf, res


def fig_transfer_vs_M(ax, data):
    vg, negf, res = data
    ax.semilogy(vg, negf, "-", lw=5.0, color="0.78", zorder=1,
                label="(i) continuum NEGF")
    for M in M_SHOWN:
        ax.semilogy(vg, res[M], ls=DASH[M], lw=1.7, color=CLR[M], zorder=4,
                    label=f"(ii) $M$ = {M}")
    for v in (0.33, 0.48, 0.65):
        ax.axvline(v, color=C[f"{v:.2f}"], lw=0.9, ls=":", alpha=0.8)
    ax.set_xlabel("$V_G$ (V)")
    ax.set_ylabel(r"$|I_D|$ ($\mu$A)")
    ax.set_ylim(3e-6, 3e2)
    ax.set_title("(b) Reservoir size", **PANEL)
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="upper right", ncol=2, framealpha=0.92, fontsize=8.2)


# ======================================================================
# Temperature dependence
# ======================================================================
def intervals_for_T(T, n_kT=16.0):
    """Block edges for temperature T.

    The chemical potentials stay block boundaries, and the blocks flanking
    them widen with the Fermi step so that the step is always resolved.
    """
    w = max(0.02, n_kT * kB * T)
    edges = sorted({-1.99, -1.00, -0.50, muR - w, muR, muR + w, 0.0,
                    muL - w, muL, muL + w, 0.50, 1.00, 1.99})
    edges = [e for e in edges if -1.99 <= e <= 1.99]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1e-9]


def counts_for_T(T, M, n_kT=16.0):
    """Mode allocation that favours the blocks around the window."""
    iv = intervals_for_T(T, n_kT)
    w = max(0.02, n_kT * kB * T)
    weight = np.array([4.0 if (muR - w - 1e-9) <= 0.5 * (a + b)
                       <= (muL + w + 1e-9) else 1.0 for a, b in iv])
    raw = weight / weight.sum() * M
    c = np.maximum(np.floor(raw).astype(int), 1)
    while c.sum() < M:
        c[np.argmax(raw - c)] += 1
    while c.sum() > M:
        cand = np.where(c > 1)[0]
        c[cand[np.argmax(c[cand] - raw[cand])]] -= 1
    return iv, c


def reservoir_current_T(M, Vg, T):
    """Finite-reservoir current with temperature-aware blocks."""
    from tfd_core import block_gl, finite_reservoir_current as frc
    iv, c = counts_for_T(T, M)
    ee, ww = [], []
    for (a, b), n in zip(iv, c):
        e, wt = block_gl(a, b, int(n))
        ee.extend(e)
        ww.extend(wt)
    idx = np.argsort(ee)
    grid = (np.asarray(ee)[idx], np.asarray(ww)[idx])
    return frc(None, Vg, T=T, grid=grid)


def min_swing(vg, cur):
    s = 1e3 * np.abs(np.gradient(vg, np.log10(cur)))
    w = (cur < 0.1 * cur[0]) & (cur > 1e-4 * cur[0])
    return s[w].min()


def compute_temperature():
    vg = np.arange(0.20, 1.001, 0.005)
    temps_shown = [300.0, 77.0, 4.0]
    iv = {T: np.array([negf_current(v, T=T) for v in vg]) * UA
          for T in temps_shown}
    rv = {T: np.array([reservoir_current_T(140, v, T) for v in vg]) * UA
          for T in temps_shown}
    temps = np.array([300., 200., 150., 100., 77., 50., 30., 20., 10., 4., 2.])
    swing = np.array([
        min_swing(vg, np.array([negf_current(v, T=T) for v in vg]))
        for T in temps])
    swing_res = [min_swing(vg, rv[T] / UA) for T in temps_shown]
    return vg, temps_shown, iv, rv, temps, swing, swing_res


TC = {300.0: "#D55E00", 77.0: "#009E73", 4.0: "#0072B2"}
TD = {300.0: "-", 77.0: (0, (6, 2.5)), 4.0: (0, (1.4, 1.6))}


def fig_transfer_vs_T(ax, data):
    vg, temps_shown, iv, rv, *_ = data
    for T in temps_shown:
        ax.semilogy(vg, iv[T], ls=TD[T], color=TC[T], lw=1.8,
                    label=f"(i) NEGF, {int(T)} K")
        ax.semilogy(vg[::8], rv[T][::8], "o", ms=3.6, mfc="none",
                    mec=TC[T], mew=1.0, ls="none")
    cq = pd.read_csv(f"{HERE}/reference/circuit_vs_temperature.csv")
    for T in temps_shown:
        s = cq[np.isclose(cq["T"], float(T))]
        ax.semilogy(s.Vg, s.circuit * UA, "D", ms=7.5, mfc="none",
                    mec=TC[T], mew=1.6, ls="none", zorder=5)
    ax.set_xlabel("$V_G$ (V)")
    ax.set_ylabel(r"$|I_D|$ ($\mu$A)")
    ax.set_ylim(1e-7, 3e2)
    ax.set_title("(a) Transfer characteristics", **PANEL)
    ax.grid(alpha=0.25, which="both")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], ls="none", marker="o", mfc="none",
                          mec="0.35", mew=1.0, ms=3.6,
                          label="(ii) reservoir, $M$ = 140"))
    handles.append(Line2D([], [], ls="none", marker="D", mfc="none",
                          mec="0.35", mew=1.6, ms=7.5,
                          label="(iii) gate sequence"))
    ax.legend(handles=handles, loc="lower left", framealpha=0.92, fontsize=8.2)


def fig_swing_vs_T(ax, data):
    *_, temps_shown, temps, swing, swing_res = (
        data[0], data[1], data[4], data[5], data[6])
    line = np.logspace(np.log10(1.5), np.log10(420), 200)
    ax.loglog(line, 1e3 * np.log(10) * kB * line, ":", color="0.45", lw=1.4,
              label=r"Boltzmann limit $\ln 10\,k_BT/e$")
    # one curve per channel length: the floor each one settles onto belongs
    # to the channel, so it is flat in temperature and differs between them
    sl = pd.read_csv(f"{HERE}/reference/swing_vs_length.csv")
    for n, g in sl.groupby("Nch"):
        g = g.sort_values("T")
        ax.loglog(g["T"], g.swing, "o-", ms=4.5, lw=1.6, color=NCH_C[n],
                  label=rf"(i) $N_{{\rm ch}}$ = {n}")
    ax.loglog(temps_shown, swing_res, "s", ms=8, mfc="none", mec="black",
              mew=1.4, ls="none",
              label=r"(ii) reservoir, $N_{\rm ch}$ = 4")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Minimum SS (mV/dec)")
    ax.set_ylim(0.2, 900)
    ax.set_title("(b) Subthreshold swing", **PANEL)
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="upper left", framealpha=0.92, fontsize=8.0, ncol=2)


# ======================================================================
# The nearest-neighbor interaction
# ======================================================================
def _resonance_frame():
    return pd.DataFrame(REF["resonance"])


def fit_peak(v, y, yerr=None):
    """Peak position from a parabola through the three highest points."""
    i = int(np.argmax(y))
    i = min(max(i, 1), len(v) - 2)
    x = np.asarray(v[i - 1:i + 2], float)
    ly = np.log10(np.asarray(y[i - 1:i + 2], float))
    c = np.polyfit(x, ly, 2)
    if c[0] >= 0:
        return float(v[int(np.argmax(y))]), float(abs(x[-1] - x[0]) / 2)
    pk = -0.5 * c[1] / c[0]
    return float(pk), float(abs(x[-1] - x[0]) / 2)


def fig_interacting_idvg(ax):
    d = _resonance_frame()
    s = d[np.isclose(d.Vg, 0.65)].sort_values("Vnn")
    base = s[s.Vnn == 0.0]
    s = s[s.Vnn > 0.0]
    lo, hi = float(s.win_lo.iloc[0]), float(s.win_hi.iloc[0])
    ax.axvspan(lo, hi, color="0.86", zorder=0)
    ax.errorbar(s.Vnn, s.I * UA, yerr=s.SEM * UA, fmt="o-", color="black",
                ms=4.5, lw=1.4, capsize=2.5, zorder=3,
                label="(iii) quantum circuit")
    if len(base):
        y0 = float(base.I.iloc[0]) * UA
        ax.axhline(y0, ls="--", lw=1.2, color="#D55E00")
        ax.annotate("non-interacting OFF current\n(exact fixed point)",
                    xy=(float(s.Vnn.max()), y0), xytext=(-8, 16),
                    textcoords="offset points", fontsize=8.2,
                    color="#A34A00", ha="right")
    ax.set_yscale("log")
    ymax = float((s.I * UA).max())
    ymin = float((s.I * UA).min())
    ax.set_ylim(ymin / 3.0, ymax * 12.0)
    tr = transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text((lo + hi) / 2, 0.955, "predicted window\nfor the 3-to-4 transition",
            transform=tr, ha="center", va="top", fontsize=8.5, color="0.3")
    ax.set_xlabel(r"$V_{nn}$ (eV)")
    ax.set_ylabel(r"$|I_D|$ ($\mu$A)")
    ax.set_title("(a) Resonance out of the OFF state", **PANEL)
    ax.text(0.03, 0.06, "$T$ = 4 K,  $V_G$ = 0.65 V,  16 qubits",
            transform=ax.transAxes, fontsize=8.5, color="0.3", va="bottom")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)


def sector_H(Vg, Vnn, Np):
    from scipy.linalg import eigvalsh  # noqa: F401  (imported for clarity)
    basis = [s for s in range(1 << Nch) if bin(s).count("1") == Np]
    pos = {s: i for i, s in enumerate(basis)}
    H = np.zeros((len(basis), len(basis)))
    for ia, s in enumerate(basis):
        n = [(s >> i) & 1 for i in range(Nch)]
        H[ia, ia] += -Vg * sum(n) + Vnn * sum(n[i] * n[i + 1]
                                              for i in range(Nch - 1))
        for i in range(Nch - 1):
            if n[i] != n[i + 1]:
                sp = s ^ (1 << i) ^ (1 << (i + 1))
                H[pos[sp], ia] += -tch
    return H


def bias_window(Vg, Vmax=0.4, n=801):
    from scipy.linalg import eigvalsh
    Vs = np.linspace(0, Vmax, n)
    mu4 = np.array([eigvalsh(sector_H(Vg, V, 4))[0]
                    - eigvalsh(sector_H(Vg, V, 3))[0] for V in Vs])

    def cross(target):
        for i in range(len(Vs) - 1):
            if (mu4[i] - target) * (mu4[i + 1] - target) <= 0:
                return Vs[i] + (target - mu4[i]) * (Vs[i + 1] - Vs[i]) \
                             / (mu4[i + 1] - mu4[i])
        return np.nan
    return cross(muR), cross(muL)


def fig_interacting_resonance(ax):
    d = _resonance_frame()
    vgs = sorted(d.Vg.unique())
    vline = np.linspace(min(vgs) - 0.02, max(vgs) + 0.02, 61)
    band = np.array([bias_window(float(v)) for v in vline])
    ax.fill_between(vline, band[:, 0], band[:, 1], color="#56B4E9",
                    alpha=0.30,
                    label="predicted window (exact diagonalisation)")
    ax.plot(vline, band.mean(axis=1), "--", color="#0072B2", lw=1.5,
            label="predicted window centre")
    pk, er = [], []
    for v in vgs:
        s = d[np.isclose(d.Vg, v) & (d.Vnn > 0)].sort_values("Vnn")
        a, b = fit_peak(s.Vnn.values, s.I.values)
        pk.append(a)
        er.append(b)
    ax.errorbar(vgs, pk, yerr=er, fmt="o", color="#D55E00", ms=8,
                capsize=3, ls="none", label="observed resonance peak")
    ax.set_xlabel("$V_G$ (V)")
    ax.set_ylabel(r"$V_{nn}$ (eV)")
    ax.set_title("(b) Gate control of the resonance", **PANEL)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)


# ======================================================================
# On-site energy, the register and the cycle, the block structure,
# and the channel length
# ======================================================================
def fig_profile(ax):
    """On-site energy across the structure at the three operating points."""
    import tfd_core as TC
    tch = TC.tch
    xl, xr = -3.2, 7.2
    ch = np.arange(TC.Nch, dtype=float)          # channel sites at 0..Nch-1
    ax.axhspan(TC.muR, TC.muL, color="#F0E442", alpha=0.22, zorder=0)
    ax.axvspan(xl, -0.6, color="0.90", zorder=0)
    ax.axvspan(TC.Nch - 1 + 0.6, xr, color="0.90", zorder=0)
    ax.text((xl - 0.6) / 2, 0.47, "source", ha="center", fontsize=9,
            color="0.35")
    ax.text((TC.Nch - 1 + 0.6 + xr) / 2, 0.47, "drain", ha="center",
            fontsize=9, color="0.35")
    ax.text((TC.Nch - 1) / 2, 0.47, "channel", ha="center", fontsize=9,
            color="0.35")

    ax.plot([xl, -0.6], [TC.muL, TC.muL], "-", color="0.25", lw=1.4, zorder=3)
    ax.plot([TC.Nch - 1 + 0.6, xr], [TC.muR, TC.muR], "-", color="0.25",
            lw=1.4, zorder=3)
    ax.text(xl + 0.1, TC.muL + 0.025, r"$\mu_S$", fontsize=10, color="0.25")
    ax.text(xr - 0.5, TC.muR + 0.025, r"$\mu_D$", fontsize=10, color="0.25")

    for vg, colour, mk, lab in ((0.33, C["0.33"], "o", "0.33 V (ON)"),
                                (0.48, C["0.48"], "s", "0.48 V (transition)"),
                                (0.65, C["0.65"], "^", "0.65 V (deep OFF)")):
        ax.plot(ch, -vg * np.ones_like(ch), mk + "-", color=colour, ms=5,
                lw=1.6, zorder=4, label=rf"$V_G$ = {lab}")
        ax.plot([-0.35, TC.Nch - 1 + 0.35], [2 * tch - vg] * 2, "--",
                color=colour, lw=1.1, zorder=4)
    ax.text(TC.Nch - 1 + 0.42, 2 * tch - 0.33, "band top", fontsize=8,
            color="0.3", va="center")

    ax.set_xlim(xl, xr)
    ax.set_ylim(-0.75, 0.56)
    ax.set_xticks(list(ch))
    ax.set_xticklabels([str(int(i) + 1) for i in ch])
    ax.set_xlabel("channel site")
    ax.set_ylabel("Energy (eV)")
    ax.set_title("(a) On-site energy across the structure", **PANEL)
    ax.legend(fontsize=8.5, loc="lower right", framealpha=0.9)


def fig_register(ax):
    """Qubit register of the circuit configuration."""
    from matplotlib.patches import Rectangle as _Rect
    ax.set_xlim(0.9, 10.6)
    ax.set_ylim(-1.3, 16.8)
    ax.axis("off")
    ax.grid(False)

    groups = [("channel", 4, "#F0E442", 0),
              ("source filled branch", 4, "#0072B2", 1),
              ("source empty branch", 2, "#56B4E9", 0),
              ("drain filled branch", 2, "#D55E00", 1),
              ("drain empty branch", 4, "#E69F00", 0)]
    x0, x1 = 3.0, 9.4
    q = 0
    centres = {}
    for name, n, colour, init in groups:
        ys = []
        for _ in range(n):
            y = 15 - q
            ys.append(y)
            ax.plot([x0, x1], [y, y], "-", color="0.55", lw=0.9, zorder=1)
            ax.add_patch(plt.Circle((x0, y), 0.22, fc=colour, ec="0.2",
                                    lw=0.9, zorder=3))
            ax.text(x0 - 0.45, y, rf"$q_{{{q}}}$", ha="right", va="center",
                    fontsize=8.5)
            if init is not None:
                ax.text(x1 + 0.25, y, rf"$|{init}\rangle$", va="center",
                        fontsize=9, color=colour)
            q += 1
        centres[name] = (max(ys), min(ys))
        ax.add_patch(_Rect((x0 - 1.25, min(ys) - 0.42), 0.30,
                           max(ys) - min(ys) + 0.84, fc=colour, alpha=0.75,
                           ec="none", zorder=2))
        ax.text(x0 - 1.45, (max(ys) + min(ys)) / 2, name, ha="right",
                va="center", fontsize=9)

    ax.text(x1 + 0.25, 15.9, "initial", fontsize=8.5, color="0.35")
    ax.text(x0 - 0.45, 15.9, "16 qubits", ha="right", fontsize=8.5,
            color="0.35")
    ax.text((x0 + x1) / 2, -0.65,
            "the channel ends couple to the head of each chain;\n"
            "those four bonds carry Jordan\u2013Wigner strings,\n"
            "the bonds inside a chain do not",
            ha="center", va="top", fontsize=8.5, color="0.3")
    ax.set_title("(a) Qubit register", **PANEL)


def fig_trotter_cycle(ax):
    """One second-order symmetric Trotter cycle."""
    from matplotlib.patches import Rectangle as _Rect, FancyArrow
    ax.set_xlim(-0.3, 13.0)
    ax.set_ylim(-2.4, 1.9)
    ax.axis("off")
    ax.grid(False)
    blocks = [("collision\nand reset", r"$\Delta t/2$", "#009E73"),
              ("diagonal", r"$\Delta t/2$", "#CC79A7"),
              ("hopping,\nforward", r"$\Delta t/2$", "#0072B2"),
              ("hopping,\nreverse", r"$\Delta t/2$", "#0072B2"),
              ("diagonal", r"$\Delta t/2$", "#CC79A7"),
              ("collision\nand reset", r"$\Delta t/2$", "#009E73")]
    w, gap = 1.75, 0.30
    x = 0.0
    for name, lab, colour in blocks:
        ax.add_patch(_Rect((x, 0), w, 1.5, fc=colour, alpha=0.30,
                           ec=colour, lw=1.2))
        ax.text(x + w / 2, 0.92, name, ha="center", va="center", fontsize=8.5)
        ax.text(x + w / 2, 0.32, lab, ha="center", va="center", fontsize=9,
                color="0.3")
        x += w + gap
    ax.annotate("", xy=(x - gap, -0.45), xytext=(0, -0.45),
                arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.2))
    ax.text((x - gap) / 2, -0.95, r"one cycle, $\Delta t$", ha="center",
            fontsize=9, color="0.3")
    ax.text((x - gap) / 2, -1.45,
            "the cycle is symmetric under reversal, so the error is "
            r"$O(\Delta t^{2})$", ha="center", fontsize=8.5, color="0.3")
    ax.set_title("(b) One Trotter cycle", **PANEL)


def fig_rules(ax):
    """Current at the transition point for two block structures."""
    d = pd.read_csv(f"{HERE}/reference/rules_scan.csv")
    style = {"B": ("#D55E00", "s-", "blocks confined to the bias window"),
             "C": ("#0072B2", "D-", "blocks over the whole lead band")}
    sel = d[np.isclose(d.Vg, 0.48)]
    ref = float(sel.iloc[0].I / sel.iloc[0].ratio) * UA
    ax.axhline(ref, ls=(0, (6, 3)), lw=1.3, color="0.35", zorder=2,
               label="(i) continuum NEGF")
    for k, (colour, mk, lab) in style.items():
        s = sel[sel.structure == k].sort_values("M")
        ax.semilogx(s.M, s.I * UA, mk, color=colour, ms=4.5, lw=1.5,
                    zorder=3, label=lab)
    ax.set_xlabel("Reservoir mode number $M$")
    ax.set_ylabel(r"$|I_D|$ ($\mu$A)")
    ax.set_title("(b) Effect of the block structure, $V_G$ = 0.48 V", **PANEL)
    ax.set_xticks([16, 24, 40, 64, 100, 180])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(ref * 0.78, ref * 1.18)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.92)


NCH_C = {2: "#0072B2", 4: "#D55E00", 6: "#009E73", 8: "#8B5FBF"}


def fig_channel_length(ax):
    """Transfer characteristic at 4 K for several channel lengths."""
    d = pd.read_csv(f"{HERE}/reference/channel_length_idvg.csv")
    for n, g in d.groupby("Nch"):
        g = g.sort_values("Vg")
        ax.semilogy(g.Vg, g.negf * UA, "-", lw=4.0, color=NCH_C[n],
                    alpha=0.33, zorder=2)
        ax.semilogy(g.Vg[::3], g.reservoir[::3] * UA, "o", ms=4.0,
                    mfc="none", mew=1.1, color=NCH_C[n], ls="none", zorder=4,
                    label=f"$N_{{\\rm ch}}$ = {n}")
    cp = pd.read_csv(f"{HERE}/reference/circuit_length_points.csv")
    for n, g in cp.groupby("Nch"):
        ax.semilogy(g.Vg, g.circuit * UA, "D", ms=7.0, mfc="none",
                    mec="black", mew=1.0, ls="none", zorder=5)

    ax.set_xlabel("Gate voltage $V_G$ (V)")
    ax.set_ylabel(r"$|I_D|$ ($\mu$A)")
    ax.set_xlim(0.20, 1.0)
    ax.grid(alpha=0.25, which="both")
    ax.set_title("Channel length dependence at 4 K", **PANEL)
    handles = [Line2D([], [], ls="-", lw=4.0, color="0.6",
                      label="(i) continuum NEGF"),
               Line2D([], [], ls="none", marker="o", mfc="none", mew=1.1,
                      ms=4.0, color="0.3",
                      label="(ii) finite thermofield reservoir"),
               Line2D([], [], ls="none", marker="D", mfc="none", mec="black",
                      mew=1.0, ms=7.0,
                      label="(iii) quantum-gate sequence")]
    handles += [Line2D([], [], ls="-", lw=4.0, color=NCH_C[n], alpha=0.5,
                       label=f"$N_{{\\rm ch}}$ = {n}") for n in NCH_C]
    ax.legend(handles=handles, loc="lower left", fontsize=8.0, ncol=2,
              framealpha=0.95)


def main():
    t0 = time.time()
    cache = os.path.join(HERE, "reference", "figure_cache.pkl")
    if os.path.exists(cache) and "--fresh" not in sys.argv:
        with open(cache, "rb") as fh:
            d3b, d4 = pickle.load(fh)
        print("loaded cached panel data")
    else:
        print("computing ...")
        d3b = compute_transfer_vs_M()
        d4 = compute_temperature()
        with open(cache, "wb") as fh:
            pickle.dump((d3b, d4), fh)
        print(f"  done in {time.time() - t0:.1f} s; "
              f"swing saturates at {d4[5][-1]:.2f} mV/dec")

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    fig_construction(ax)
    fig.savefig(f"{OUT}/fig1_construction.png", bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.2))
    fig_blocks(axs)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_blocks.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12.4, 5.0))
    fig_star_chain(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_starchain.png", bbox_inches="tight")
    plt.close(fig)

    fig = plt.figure(figsize=(12.2, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.85, 1.15], wspace=0.02)
    fig_register(fig.add_subplot(gs[0, 0]))
    fig_trotter_cycle(fig.add_subplot(gs[0, 1]))
    fig.savefig(f"{OUT}/fig4_circuit.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    fig_profile(axes[0])
    fig_transfer_vs_M(axes[1], d3b)
    axes[1].set_title("(b) Transfer characteristic", **PANEL)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5_transfer.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    fig_schemes_vs_M(axes[0])
    fig_rules(axes[1])
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig6_convergence.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    fig_channel_length(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig7_channel_length.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    fig_transfer_vs_T(axes[0], d4)
    fig_swing_vs_T(axes[1], d4)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig8_temperature.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    fig_trotter_error(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig9_trotter.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    fig_interacting_idvg(axes[0])
    fig_interacting_resonance(axes[1])
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig10_interacting.png")
    plt.close(fig)

    for f in sorted(os.listdir(OUT)):
        print("  wrote", f)


if __name__ == "__main__":
    main()
