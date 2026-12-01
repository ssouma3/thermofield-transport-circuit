#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regenerate reference/checkpoints.json.

The file holds the reference values that verify.py checks against, together
with the tabulated data behind the figures that are expensive to recompute.
Run this only when the model or its parameters change; the committed file is
what verify.py compares to.

Usage
-----
    python make_reference.py            # layer-2 quantities only
    python make_reference.py --circuit  # also merge the gate-level CSVs
"""

import argparse
import json
import os
import time

import numpy as np

import tfd_core as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "reference", "checkpoints.json")

VGS = [0.33, 0.48, 0.65]
M_LIST = [16, 20, 24, 28, 32, 40, 56, 72, 92, 112, 140, 180]
M_TRANSFER = [20, 28, 40, 72, 140]
VG_SWEEP = np.round(np.arange(0.20, 1.001, 0.02), 4)
TEMPS = [4.0, 77.0, 300.0]


def intervals_for_T(Temp, n_kT=16.0):
    """Block edges for temperature Temp, with mu on boundaries."""
    w = max(0.02, n_kT * T.kB * Temp)
    edges = sorted({-1.99, -1.00, -0.50, T.muR - w, T.muR, T.muR + w, 0.0,
                    T.muL - w, T.muL, T.muL + w, 0.50, 1.00, 1.99})
    edges = [e for e in edges if -1.99 <= e <= 1.99]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1e-9]


def grid_for_T(Temp, M, n_kT=16.0):
    iv = intervals_for_T(Temp, n_kT)
    w = max(0.02, n_kT * T.kB * Temp)
    weight = np.array([4.0 if (T.muR - w - 1e-9) <= 0.5 * (a + b)
                       <= (T.muL + w + 1e-9) else 1.0 for a, b in iv])
    raw = weight / weight.sum() * M
    c = np.maximum(np.floor(raw).astype(int), 1)
    while c.sum() < M:
        c[np.argmax(raw - c)] += 1
    while c.sum() > M:
        cand = np.where(c > 1)[0]
        c[cand[np.argmax(c[cand] - raw[cand])]] -= 1
    ee, ww = [], []
    for (a, b), n in zip(iv, c):
        e, wt = T.block_gl(a, b, int(n))
        ee.extend(e)
        ww.extend(wt)
    idx = np.argsort(ee)
    return np.asarray(ee)[idx], np.asarray(ww)[idx]


def subthreshold_swing(current_fn, lo=0.2, hi=1.1, n=181):
    """Minimum subthreshold swing in mV/dec over four decades of current."""
    vg = np.linspace(lo, hi, n)
    I = np.array([current_fn(v) for v in vg])
    m = I > 1e-300
    if m.sum() < 5:
        return float("nan")
    slope = np.gradient(np.log10(I[m]), vg[m])
    Im = I[m]
    sel = (Im < Im.max() * 1e-1) & (Im > Im.max() * 1e-5)
    if not sel.any():
        return float("nan")
    return float(1000.0 / abs(np.min(slope[sel])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", action="store_true",
                    help="merge gate_agreement.csv / gate_trotter.csv / "
                         "gate_resonance.csv if present")
    args = ap.parse_args()

    t0 = time.time()
    negf = {f"{v:.2f}": T.negf_current(v) for v in VGS}
    print("continuum NEGF done")

    convergence = {f"{v:.2f}": [T.finite_reservoir_current(M, v) / negf[f"{v:.2f}"]
                                for M in M_LIST] for v in VGS}
    print("convergence done")

    transfer = {"Vg": VG_SWEEP.tolist(),
                "negf": [T.negf_current(float(v)) for v in VG_SWEEP]}
    for M in M_TRANSFER:
        transfer[f"M{M}"] = [T.finite_reservoir_current(M, float(v))
                             for v in VG_SWEEP]
    print("transfer characteristics done")

    temperature = {}
    for Temp in TEMPS:
        temperature[f"{Temp:.0f}"] = {
            "negf_swing_mV_per_dec":
                subthreshold_swing(lambda v: T.negf_current(v, T=Temp)),
            "reservoir_swing_mV_per_dec":
                subthreshold_swing(
                    lambda v, g=grid_for_T(Temp, 140):
                    T.finite_reservoir_current(None, v, T=Temp, grid=g)),
            "thermal_limit_mV_per_dec":
                float(1000 * np.log(10) * T.kB * Temp),
        }
    print("temperature done")

    data = {
        "_description":
            "Reference values for the thermofield finite-reservoir "
            "quantum-circuit representation of open nonequilibrium "
            "transport.  Used by verify.py and by the figure scripts.",
        "_model": {
            "channel_sites": T.Nch,
            "channel_hopping_eV": T.tch,
            "lead_hopping_eV": T.tlead,
            "channel_lead_coupling_eV": T.tau,
            "mu_left_eV": T.muL,
            "mu_right_eV": T.muR,
            "temperature_K": T.T_DEFAULT,
            "absorber_gamma_max_eV": T.GAMMA_MAX,
            "absorber_length_fraction": T.K_ABSORB_FRAC,
            "quadrature_blocks": [list(b) for b in T.TRANSPORT_INTERVALS],
            "reference_allocation": T.MREF_COUNTS.astype(int).tolist(),
            "current_unit": "e/hbar",
        },
        "negf_current": [{"Vg": v, "value": negf[f"{v:.2f}"]} for v in VGS],
        "reservoir_ratio": [
            {"M": 40, "Vg": 0.33,
             "value": T.finite_reservoir_current(40, 0.33) / negf["0.33"]},
            {"M": 140, "Vg": 0.48,
             "value": T.finite_reservoir_current(140, 0.48) / negf["0.48"]},
            {"M": 140, "Vg": 0.65,
             "value": T.finite_reservoir_current(140, 0.65) / negf["0.65"]},
        ],
        "convergence": {"M": M_LIST, "ratio": convergence},
        "transfer": transfer,
        "temperature": temperature,
    }

    if args.circuit:
        import pandas as pd
        for key, fname in [("agreement", "gate_agreement.csv"),
                           ("sampling", "gate_sampling.csv"),
                           ("trotter", "gate_trotter.csv"),
                           ("resonance", "gate_resonance.csv"),
                           ("resource", "resource_curve.csv")]:
            path = os.path.join(HERE, "reference", fname)
            if os.path.exists(path):
                data[key] = pd.read_csv(path).to_dict(orient="list")
                print(f"merged {fname}")
            else:
                print(f"skipped {fname} (not found)")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"wrote {OUT}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
