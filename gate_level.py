#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gate-level quantum circuit for the finite thermofield reservoir model.

The model itself is built by tfd_core.build_circuit_model, so the circuit
and the energy-domain calculation execute the same finite model and differ
only in how they are solved.  The chain truncation sets the qubit count.

Jordan-Wigner fermionic hopping, a nearest-neighbour interaction phase, a
second-order symmetric Trotter step, and collision and reset at the far end
of each Lanczos chain.  For the non-interacting case the exact fixed point
of the same Trotter collision map is also available, from a discrete
Lyapunov equation, which separates the Trotter error from the sampling
error.

Usage
-----
    python gate_level.py --mode agreement   # layer 2 vs layer 3 (Fig. 2b)
    python gate_level.py --mode trotter     # Trotter convergence (Fig. 3a)
    python gate_level.py --mode resonance   # interaction sweep (Fig. 5)
    python gate_level.py --mode all

Add --smoke to shorten every run to a setup check.
Requires numba.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.linalg import solve_discrete_lyapunov

from tfd_core import (Nch, tch, muL, muR, T_DEFAULT, GAMMA_MAX,
                      negf_current, finite_reservoir_current,
                      build_circuit_model, channel_H,
                      circuit_grid, CIRCUIT_CHAINS)

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "reference")

DT = 0.5                      # default Trotter step, eV^-1

# Chain truncations used for the circuit, smallest first.  The qubit count
# is Nch + sum(chain_lengths).
CIRCUIT_CONFIGS = [(2, 2, 2, 2), (3, 2, 2, 3), (4, 2, 2, 4), (4, 3, 3, 4)]
VGS_AGREE = [0.33, 0.48, 0.65]


# ----------------------------------------------------------------------
# Exact fixed point of the second-order Trotter collision map at Vnn = 0
# ----------------------------------------------------------------------
def onebody_hop_gate(n, i, j, t, delta):
    G = np.eye(n, dtype=complex)
    c, s = np.cos(t * delta), -1j * np.sin(t * delta)
    G[i, i] = c
    G[j, j] = c
    G[i, j] = s
    G[j, i] = s
    return G


def onebody_gate_unitary(h, dt, order=2):
    """One-body propagator built from the same gate sequence as the circuit.

    order=2 is the symmetric step the circuit uses: half the diagonal part,
    the hopping gates forward and then in reverse at half the step each, and
    the remaining half of the diagonal part.  order=1 applies the diagonal
    part once and then each hopping gate once, at the full step.
    """
    n = len(h)
    diag = np.real(np.diag(h))
    edges = [(i, j, float(np.real(h[i, j])))
             for i in range(n) for j in range(i + 1, n)
             if abs(h[i, j]) > 1e-14]
    if order == 1:
        U = np.diag(np.exp(-1j * diag * dt))
        for i, j, t in edges:
            U = onebody_hop_gate(n, i, j, t, dt) @ U
        return U
    U = np.diag(np.exp(-1j * diag * dt / 2))
    for i, j, t in edges:
        U = onebody_hop_gate(n, i, j, t, dt / 2) @ U
    for i, j, t in reversed(edges):
        U = onebody_hop_gate(n, i, j, t, dt / 2) @ U
    return np.diag(np.exp(-1j * diag * dt / 2)) @ U


def exact_fixed_point_current(Vg, chain_lengths, dt=DT, order=2, **kw):
    """Steady current at Vnn = 0 from the exact fixed point of the map."""
    h, kappa, nt = build_circuit_model(Vg, chain_lengths, **kw)
    U = onebody_gate_unitary(h, dt, order=order)
    rhalf = np.exp(-kappa * dt / 2)
    R = np.diag(np.sqrt(rhalf))
    Qh = np.diag((1 - rhalf) * nt)
    C = solve_discrete_lyapunov(R @ U @ R,
                                R @ U @ Qh @ U.conj().T @ R + Qh)
    return abs(2 * tch * np.imag(C[1, 2]))


# ----------------------------------------------------------------------
# Gate-level quantum trajectories
# ----------------------------------------------------------------------
@njit(cache=True)
def parity_lower(x, q):
    y = x & ((1 << q) - 1)
    p = 0
    while y:
        p ^= 1
        y &= y - 1
    return -1.0 if p else 1.0


@njit(cache=True)
def apply_hops_symmetric(psi, ei, ej, et, dt):
    dim = psi.shape[0]
    for sweep in range(2):
        for rr in range(ei.shape[0]):
            gg = rr if sweep == 0 else ei.shape[0] - 1 - rr
            i, j, t = ei[gg], ej[gg], et[gg]
            c, sn = np.cos(t * dt / 2), np.sin(t * dt / 2)
            between = ((1 << j) - 1) ^ ((1 << (i + 1)) - 1)
            for s in range(dim):
                if ((s >> i) & 1) == 1 and ((s >> j) & 1) == 0:
                    b = s ^ (1 << i) ^ (1 << j)
                    y = s & between
                    p = 0
                    while y:
                        p ^= 1
                        y &= y - 1
                    sign = -1.0 if p else 1.0
                    aa, bb = psi[s], psi[b]
                    psi[s] = c * aa - 1j * sn * sign * bb
                    psi[b] = c * bb - 1j * sn * sign * aa


@njit(cache=True)
def damping_half(psi, dq, dk, dfill, dt, tmp):
    dim = psi.shape[0]
    for a in range(dq.shape[0]):
        q, kap, filled = dq[a], dk[a], dfill[a]
        r = np.exp(-kap * dt / 2.0)
        targetbit = 0 if filled == 1 else 1
        prob = 0.0
        for s in range(dim):
            if ((s >> q) & 1) == targetbit:
                z = psi[s]
                prob += z.real * z.real + z.imag * z.imag
        pj = (1 - r) * prob
        if np.random.random() < pj and pj > 1e-14:
            for s in range(dim):
                tmp[s] = 0 + 0j
            amp = np.sqrt(1 - r) / np.sqrt(pj)
            for s in range(dim):
                if ((s >> q) & 1) == targetbit:
                    b = s ^ (1 << q)
                    tmp[b] = amp * parity_lower(s, q) * psi[s]
            for s in range(dim):
                psi[s] = tmp[s]
        else:
            scale = np.sqrt(r)
            norm = np.sqrt(max(1 - pj, 1e-14))
            for s in range(dim):
                if ((s >> q) & 1) == targetbit:
                    psi[s] *= scale
                psi[s] /= norm


@njit(cache=True)
def signed_current(psi, tch_):
    dim = psi.shape[0]
    im = 0.0
    for s in range(dim):
        if ((s >> 1) & 1) == 0 and ((s >> 2) & 1) == 1:
            b = s ^ (1 << 1) ^ (1 << 2)
            z = np.conj(psi[b]) * psi[s]
            im += z.imag
    return 2 * tch_ * im


@njit(cache=True)
def run_trajectory(phase_half, init_bits, ei, ej, et, dq, dk, dfill,
                   dt, cycles, seed, tch_):
    np.random.seed(seed)
    dim = phase_half.shape[0]
    psi = np.zeros(dim, np.complex64)
    tmp = np.zeros(dim, np.complex64)
    psi[init_bits] = 1 + 0j
    J = np.zeros(cycles, np.float64)
    for cyc in range(cycles):
        damping_half(psi, dq, dk, dfill, dt, tmp)
        for s in range(dim):
            psi[s] *= phase_half[s]
        apply_hops_symmetric(psi, ei, ej, et, dt)
        for s in range(dim):
            psi[s] *= phase_half[s]
        damping_half(psi, dq, dk, dfill, dt, tmp)
        J[cyc] = signed_current(psi, tch_)
    return J


def prepare(Vg, chain_lengths, **kw):
    h, kappa, nt = build_circuit_model(Vg, chain_lengths, **kw)
    nq = len(h)
    dim = 1 << nq
    idx = np.arange(dim, dtype=np.uint64)
    ei, ej, et = [], [], []
    for i in range(nq):
        for j in range(i + 1, nq):
            if abs(h[i, j]) > 1e-14:
                ei.append(i)
                ej.append(j)
                et.append(float(h[i, j]))
    dq = np.asarray([q for q, x in enumerate(kappa) if x > 1e-14], np.int32)
    dk = np.asarray([kappa[q] for q in dq], np.float32)
    dfill = np.asarray([1 if nt[q] > .5 else 0 for q in dq], np.int8)

    diag1 = np.zeros(dim, np.float32)
    for q, e in enumerate(np.real(np.diag(h))):
        if abs(e) > 1e-15:
            diag1 += np.float32(e) * (((idx >> np.uint64(q)) & 1)
                                      .astype(np.float32))
    Dnn = np.zeros(dim, np.float32)
    for q in range(Nch - 1):
        Dnn += (((idx >> np.uint64(q)) & 1) *
                ((idx >> np.uint64(q + 1)) & 1)).astype(np.float32)

    init_bits = 0
    for q, val in enumerate(nt):
        if val > .5:
            init_bits |= (1 << q)

    return (np.asarray(ei, np.int32), np.asarray(ej, np.int32),
            np.asarray(et, np.float32), dq, dk, dfill, diag1, Dnn, init_bits)


def gate_current(Vg, Vnn, chain_lengths, cycles, avg_start, seed, dt=DT,
                 **kw):
    ei, ej, et, dq, dk, dfill, diag1, Dnn, init_bits = prepare(
        Vg, chain_lengths, **kw)
    phase_half = np.exp(-1j * (dt / 2) *
                        (diag1 + np.float32(Vnn) * Dnn)).astype(np.complex64)
    J = run_trajectory(phase_half, init_bits, ei, ej, et, dq, dk, dfill,
                       dt, cycles, seed, tch)
    x = J[avg_start - 1:cycles]
    return abs(float(x.mean())), float(x.std(ddof=1) / np.sqrt(len(x)))


# ----------------------------------------------------------------------
# Independent prediction: the V_nn interval over which the 3 <-> 4
# charge-addition transition lies inside the bias window
# ----------------------------------------------------------------------
def sector_H(Vg, Vnn, Np):
    from itertools import combinations
    states = list(combinations(range(Nch), Np))
    index = {s: i for i, s in enumerate(states)}
    H = np.zeros((len(states), len(states)))
    Hch = channel_H(Vg)
    for s, i in index.items():
        H[i, i] = sum(Hch[j, j] for j in s) + Vnn * sum(
            1 for j in range(Nch - 1) if j in s and j + 1 in s)
        for j in s:
            for k in (j - 1, j + 1):
                if 0 <= k < Nch and k not in s:
                    t = tuple(sorted(set(s) - {j} | {k}))
                    sign = (-1) ** (sum(1 for x in s if min(j, k) < x < max(j, k)))
                    H[index[t], i] += Hch[k, j] * sign
    return H


def bias_window(Vg, Vmax=0.5, n=1001):
    """Range of Vnn over which mu_4 = E0(4) - E0(3) lies inside the window."""
    V = np.linspace(0.0, Vmax, n)
    mu4 = np.array([np.linalg.eigvalsh(sector_H(Vg, v, 4))[0]
                    - np.linalg.eigvalsh(sector_H(Vg, v, 3))[0] for v in V])
    inside = (mu4 >= muR) & (mu4 <= muL)
    if not inside.any():
        return np.nan, np.nan
    return float(V[inside][0]), float(V[inside][-1])


# ----------------------------------------------------------------------
def run_agreement(smoke):
    """Layer 2 against layer 3 at matched truncations."""
    grid = circuit_grid()
    rows = []
    for cl in CIRCUIT_CONFIGS:
        nq = Nch + sum(cl)
        for Vg in VGS_AGREE:
            res = finite_reservoir_current(None, Vg, grid=grid,
                                           chain_lengths=cl)
            exact = exact_fixed_point_current(Vg, cl)
            rows.append(dict(qubits=nq, chain_lengths=str(cl), Vg=Vg,
                             reservoir=res, exact_fixed_point=exact,
                             negf=negf_current(Vg)))
            print(f"  {nq:2d} qubits  Vg={Vg:.2f}  reservoir={res:.6e}  "
                  f"fixed point={exact:.6e}  ratio={exact/res:.4f}")
    return pd.DataFrame(rows)


def run_sampling(smoke, seeds=8):
    """How close trajectory sampling gets to the exact fixed point."""
    cl = CIRCUIT_CHAINS
    cycles = 600 if smoke else 2200
    burn = 300 if smoke else 1500
    rows = []
    for Vg in VGS_AGREE:
        exact = exact_fixed_point_current(Vg, cl)
        ei, ej, et, dq, dk, dfill, diag1, Dnn, ib = prepare(Vg, cl)
        ph = np.exp(-1j * (DT / 2) * diag1).astype(np.complex64)
        t0 = time.time()
        means = [run_trajectory(ph, ib, ei, ej, et, dq, dk, dfill,
                                DT, cycles, 2200 + 31 * s, tch)[burn:].mean()
                 for s in range(seeds)]
        m = np.asarray(means)
        I, sem = abs(float(m.mean())), float(m.std(ddof=1) / np.sqrt(seeds))
        rows.append(dict(Vg=Vg, seeds=seeds, cycles=cycles,
                         exact_fixed_point=exact, circuit=I, circuit_sem=sem))
        print(f"  Vg={Vg:.2f}  fixed point={exact:.4e}  "
              f"circuit={I:.4e}+-{sem:.1e}  ratio={I/exact:.3f}  "
              f"({time.time()-t0:.0f} s)")
    return pd.DataFrame(rows)


def run_trotter(smoke):
    """Trotter error of the gate sequence, against the energy-domain answer.

    Both the first- and second-order step are compared with the same finite
    model solved in the energy domain, so what is measured is the error the
    Trotter decomposition introduces and nothing else.
    """
    cl = CIRCUIT_CHAINS
    grid = circuit_grid()
    steps = [0.5, 0.25, 0.125] if smoke else [0.5, 0.25, 0.125, 0.0625,
                                              0.03125]
    rows = []
    for Vg in VGS_AGREE:
        res = finite_reservoir_current(None, Vg, grid=grid, chain_lengths=cl)
        for dt in steps:
            e2 = exact_fixed_point_current(Vg, cl, dt=dt, order=2)
            e1 = exact_fixed_point_current(Vg, cl, dt=dt, order=1)
            rows.append(dict(Vg=Vg, dt=dt, reservoir=res,
                             second_order=e2, first_order=e1,
                             ratio2=e2 / res, ratio1=e1 / res))
            print(f"  Vg={Vg:.2f}  dt={dt:.5f}  "
                  f"2nd={abs(e2/res-1)*100:8.3f}%  "
                  f"1st={abs(e1/res-1)*100:10.3f}%")
    return pd.DataFrame(rows)


def run_resonance(smoke, vgs=None, seeds=4, tag=""):
    """Interaction-induced resonance out of the deep-OFF state."""
    cl = CIRCUIT_CHAINS
    VGS = vgs if vgs is not None else [0.60, 0.62, 0.64, 0.65, 0.66, 0.68,
                                       0.70]
    cycles = 300 if smoke else 2200
    avg_start = 200 if smoke else 1501
    dVnn = 0.02 if smoke else 0.01
    rows = []
    for k, Vg in enumerate(VGS):
        lo, hi = bias_window(Vg)
        center = 0.5 * (lo + hi)
        scan = np.round(np.arange(center - 0.05, center + 0.0501, dVnn), 4)
        seed = 40000 + 1000 * k
        print(f"\n  Vg={Vg:.2f}  predicted window [{lo:.4f}, {hi:.4f}]  "
              f"center={center:.4f}  ({len(scan)} points)")
        I0 = exact_fixed_point_current(Vg, cl)
        rows.append(dict(Vg=Vg, Vnn=0.0, I=I0, SEM=0.0, seeds=0,
                         win_lo=lo, win_hi=hi, win_center=center))
        ei, ej, et, dq, dk, dfill, diag1, Dnn, ib = prepare(Vg, cl)
        for Vnn in scan:
            t0 = time.time()
            ph = np.exp(-1j * (DT / 2) *
                        (diag1 + np.float32(Vnn) * Dnn)).astype(np.complex64)
            means = [run_trajectory(ph, ib, ei, ej, et, dq, dk, dfill, DT,
                                    cycles, seed + 37 * s, tch)[avg_start:]
                     .mean() for s in range(seeds)]
            m = np.asarray(means)
            I = abs(float(m.mean()))
            sem = float(m.std(ddof=1) / np.sqrt(seeds))
            rows.append(dict(Vg=Vg, Vnn=float(Vnn), I=I, SEM=sem, seeds=seeds,
                             win_lo=lo, win_hi=hi, win_center=center))
            print(f"    Vnn={Vnn:.3f}  I={I:.6e}  SEM={sem:.1e}  "
                  f"({time.time()-t0:.0f} s)", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all",
                    choices=["agreement", "sampling", "trotter", "resonance",
                             "all"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--vgs", default="", help="comma-separated V_G list "
                    "for the resonance sweep, to split it over processes")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    if args.mode in ("agreement", "all"):
        print("--- finite reservoir against the exact fixed point ---")
        run_agreement(args.smoke).to_csv(f"{REF}/gate_agreement.csv", index=False)
        print("wrote gate_agreement.csv")
    if args.mode in ("sampling", "all"):
        print("--- trajectory sampling against the exact fixed point ---")
        run_sampling(args.smoke, args.seeds).to_csv(f"{REF}/gate_sampling.csv",
                                                    index=False)
        print("wrote gate_sampling.csv")
    if args.mode in ("trotter", "all"):
        print("--- Trotter error ---")
        run_trotter(args.smoke).to_csv(f"{REF}/gate_trotter.csv", index=False)
        print("wrote gate_trotter.csv")
    if args.mode in ("resonance", "all"):
        print("--- interaction sweep ---")
        vgs = [float(x) for x in args.vgs.split(",")] if args.vgs else None
        out = f"{REF}/gate_resonance{args.tag}.csv"
        run_resonance(args.smoke, vgs, args.seeds).to_csv(out, index=False)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
