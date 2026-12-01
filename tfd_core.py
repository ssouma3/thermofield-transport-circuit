#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Continuum NEGF and the finite thermofield (TFD) / Lanczos reservoir model.

Two of the three layers compared in the paper are implemented here:

  negf_current(Vg, ...)
      Transport through the channel with the semi-infinite leads eliminated
      into a self-energy.  This is the reference solution.

  finite_reservoir_current(M, Vg, ...)
      The same transport problem with each lead replaced by M discrete modes.
      The Fermi distribution is split by a thermofield transformation into a
      filled and an empty branch, each branch is mapped by a Lanczos
      transformation onto a nearest-neighbour chain, and the far end of each
      chain carries an absorbing profile.

Running this file directly performs the same reference checks as verify.py.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss

try:
    trapz = np.trapezoid
except AttributeError:
    trapz = np.trapz

# ----------------------------------------------------------------------
# Model parameters.  Energies are in eV throughout.
# ----------------------------------------------------------------------
kB = 8.617333262145e-5   # Boltzmann constant, eV/K
T_DEFAULT = 4.0          # default temperature, K
Nch = 4                  # number of channel sites
tch = 0.20               # channel nearest-neighbour hopping
tlead = 1.0              # lead hopping (semi-infinite tight-binding chain)
tau = 0.25               # channel-to-lead coupling
muL = +0.10              # chemical potential of the left lead
muR = -0.10              # chemical potential of the right lead

# Quadrature blocks used to discretise the lead spectrum.  Two properties
# of this block structure matter, and both were established by testing:
#
#   1. The chemical potentials are block BOUNDARIES, not interior points.
#      The thermofield split multiplies the coupling by sqrt(f) and
#      sqrt(1-f), which at 4 K is a near-step at mu.  Gauss-Legendre
#      converges only algebraically across a step inside a block, so mu
#      must fall on an edge.
#
#   2. The blocks cover the whole lead band [-2t_lead, 2t_lead], not just
#      the bias window.  Modes outside the window carry no current, since
#      f_L - f_R vanishes there, but they carry the weight that fixes
#      Re Sigma.  Restricting the blocks to the window leaves Re Sigma in
#      error by tens of meV against a true value of a few meV, which moves
#      the channel band edge and spoils the transition region.
TRANSPORT_INTERVALS = [
    (-1.99, -1.00),            # outside the window: needed for Re Sigma
    (-1.00, -0.50),
    (-0.50, -0.20),
    (-0.20, -0.15),            # bias window and its surroundings
    (-0.15, -0.12),
    (-0.12, -0.10),            # |
    (-0.10, -0.08),            # +-- mu_R = -0.10 eV is this boundary
    (-0.08, -0.025),
    (-0.025, 0.0),
    (0.0, 0.10),               # |
    (0.10, 0.20),              # +-- mu_L = +0.10 eV is this boundary
    (0.20, 0.50),              # outside the window: needed for Re Sigma
    (0.50, 1.00),
    (1.00, 1.99),
]
# Allocation of the M modes over the blocks above, fixed at the reference
# total M = 140 and scaled proportionally for other M.
MREF_COUNTS = np.array([2, 2, 2,
                        6, 16, 13, 13, 16, 10, 27, 27,
                        2, 2, 2], dtype=float)
MREF_FRAC = MREF_COUNTS / MREF_COUNTS.sum()

# Absorbing boundary at the far end of each Lanczos chain: the damping rate
# rises as a power law over the last K sites of a chain of length L, up to
# GAMMA_MAX.  K is a fraction of that chain's own length.  The four branches
# have very different lengths, because each branch's coupling has support on
# only one side of its own chemical potential, so taking K from the mode
# count M instead would damp the short chains over their whole length.
GAMMA_MAX = 0.10
ABSORBER_POWER = 2
K_ABSORB_FRAC = 0.70

# A mode enters a branch only if its occupation factor in that branch, f for a
# filled branch and 1 - f for an empty one, exceeds OCC_MIN.  Without this the
# Fermi factor never underflows to zero, since fermi() clips its exponent, so
# modes with occupations as small as 1e-300 still enter the Lanczos recursion
# and lengthen the chain without carrying any weight.  The threshold makes the
# mode count of a branch, and therefore the qubit count, well defined.  The
# current at the three operating points changes by at most 0.03 % between no
# threshold and 1e-8.
OCC_MIN = 1e-10


def fermi(E, mu, T=T_DEFAULT):
    x = np.clip((np.asarray(E) - mu) / (kB * T), -700, 700)
    return 1 / (np.exp(x) + 1)


def lead_surface_g(E):
    z = np.asarray(E, dtype=complex) + 1e-12j
    rt = np.sqrt(z * z - 4 * tlead * tlead)
    a = (z - rt) / (2 * tlead * tlead)
    b = (z + rt) / (2 * tlead * tlead)
    return np.where(np.imag(a) <= 0, a, b)


def Gamma_exact(E):
    return np.maximum(-2 * np.imag(tau * tau * lead_surface_g(E)), 0)


def channel_H(Vg, N=Nch):
    H = np.diag(np.full(N, -Vg, dtype=float))
    for j in range(N - 1):
        H[j, j + 1] = H[j + 1, j] = -tch
    return H


def negf_current(Vg, T=T_DEFAULT, Emin=-1.5, Emax=1.5, nE=30001):
    E = np.linspace(Emin, Emax, nE)
    H = channel_H(Vg)
    sigma = tau * tau * lead_surface_g(E)
    gamma = Gamma_exact(E)

    A = np.broadcast_to(-H, (len(E), Nch, Nch)).astype(complex).copy()
    inds = np.arange(Nch)
    A[:, inds, inds] += E[:, None] + 1e-12j
    A[:, 0, 0] -= sigma
    A[:, -1, -1] -= sigma
    G = np.linalg.inv(A)

    integrand = (gamma * gamma * np.abs(G[:, 0, -1]) ** 2
                 * (fermi(E, muL, T) - fermi(E, muR, T)))
    return abs(trapz(integrand, E) / (2 * np.pi))


def block_gl(a, b, n):
    x, w = leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def counts_for_M(M):
    raw = MREF_FRAC * M
    c = np.maximum(np.floor(raw).astype(int), 1)
    while c.sum() < M:
        c[np.argmax(raw - c)] += 1
    while c.sum() > M:
        cand = np.where(c > 1)[0]
        j = cand[np.argmax(c[cand] - raw[cand])]
        c[j] -= 1
    return tuple(c)


def transport_grid(M, intervals=None):
    c = counts_for_M(M)
    intervals = TRANSPORT_INTERVALS if intervals is None else intervals
    ee, ww = [], []
    for (a, b), n in zip(intervals, c):
        e, w = block_gl(a, b, n)
        ee.extend(e)
        ww.extend(w)
    idx = np.argsort(ee)
    return np.asarray(ee)[idx], np.asarray(ww)[idx]


def lanczos_chain(eps, couplings, tol=1e-14):
    norm = np.linalg.norm(couplings)
    if norm < tol:
        return 0.0, np.array([]), np.array([])
    q = couplings / norm
    qprev = np.zeros_like(q)
    beta_prev = 0.0
    alphas, betas, Q = [], [], []
    for n in range(len(eps)):
        z = eps * q
        alpha = np.dot(q, z)
        z = z - alpha * q - beta_prev * qprev
        for qq in Q:
            z -= np.dot(qq, z) * qq
        beta = np.linalg.norm(z)
        alphas.append(alpha)
        Q.append(q.copy())
        if n == len(eps) - 1 or beta < tol:
            break
        betas.append(beta)
        qprev = q
        q = z / beta
        beta_prev = beta
    return norm, np.asarray(alphas), np.asarray(betas)


def absorber_profile(L, gamma_max=GAMMA_MAX, power=ABSORBER_POWER,
                     frac=K_ABSORB_FRAC):
    """Damping profile for one chain of length L.

    The last K = round(frac * L) sites carry a damping rate rising as a
    power law up to gamma_max.  K is taken from this chain's own length.
    """
    eta = np.zeros(L)
    if L == 0:
        return eta
    K = max(1, min(L, int(round(frac * L))))
    x = (np.arange(K) + 1) / K
    eta[L - K:] = gamma_max * x ** power
    return eta


def chain_surface_g(E, onsite, hop, eta):
    E = np.asarray(E, float)
    g = 1 / (E - onsite[-1] + 1j * eta[-1] + 1e-15j)
    for j in range(len(onsite) - 2, -1, -1):
        g = 1 / (E - onsite[j] + 1j * eta[j] - hop[j] ** 2 * g + 1e-15j)
    return g


def build_TFD_sector(eps, w, mu, T, filled, gamma_max=GAMMA_MAX,
                     chain_length=None, occ_min=OCC_MIN):
    """One branch of one lead: Lanczos chain plus its absorbing profile.

    Only the modes whose occupation factor in this branch exceeds occ_min
    enter the branch, so that the number of sites the Lanczos transformation
    returns is the number of modes the branch actually holds.

    chain_length truncates the chain, which is what the gate-level circuit
    does: the qubit count is set by the chain length, not by the number of
    parent modes.  None keeps the full chain.
    """
    v = np.sqrt(np.maximum(Gamma_exact(eps) * w / (2 * np.pi), 0))
    f = fermi(eps, mu, T)
    occ = f if filled else 1 - f
    keep = occ > occ_min
    coup = (v * np.sqrt(occ))[keep]
    g, a, b = lanczos_chain(eps[keep], coup)
    if chain_length is not None:
        L = min(chain_length, len(a))
        a, b = a[:L], b[:max(0, L - 1)]
    eta = absorber_profile(len(a), gamma_max=gamma_max)
    return g, a, b, eta


def finite_reservoir_response(eps, w, E, mu, T, gamma_max=GAMMA_MAX,
                              chain_lengths=(None, None)):
    out = {}
    for (filled, label), Lc in zip([(True, "p"), (False, "h")],
                                   chain_lengths):
        g0, a, b, eta = build_TFD_sector(eps, w, mu, T, filled,
                                         gamma_max=gamma_max,
                                         chain_length=Lc)
        if len(a) == 0:
            S = np.zeros(len(E), complex)
            G = np.zeros(len(E))
        else:
            S = g0 * g0 * chain_surface_g(E, a, b, eta)
            G = np.maximum(-2 * np.imag(S), 0)
        out[label] = (S, G)
    S = out["p"][0] + out["h"][0]
    G = out["p"][1] + out["h"][1]
    feff = out["p"][1] / np.maximum(G, 1e-300)
    return S, G, feff


def finite_reservoir_current(M, Vg, T=T_DEFAULT, Emin=-1.5, Emax=1.5,
                             nE=30001, intervals=None, gamma_max=GAMMA_MAX,
                             chain_lengths=None, grid=None):
    """Current through the channel with each lead replaced by M modes.

    chain_lengths, when given, is (Lp_left, Lh_left, Lp_right, Lh_right)
    and truncates the four chains to the lengths the circuit uses.
    grid, when given, is an explicit (nodes, weights) pair and M is ignored;
    circuit_grid() supplies the one the circuit configuration uses.
    """
    eps, w = transport_grid(M, intervals=intervals) if grid is None else grid
    E = np.linspace(Emin, Emax, nE)
    cl = (None, None, None, None) if chain_lengths is None else chain_lengths

    SL, GL, fL = finite_reservoir_response(eps, w, E, muL, T, gamma_max,
                                           chain_lengths=cl[:2])
    SR, GR, fR = finite_reservoir_response(eps, w, E, muR, T, gamma_max,
                                           chain_lengths=cl[2:])

    H = channel_H(Vg)
    A = np.broadcast_to(-H, (len(E), Nch, Nch)).astype(complex).copy()
    inds = np.arange(Nch)
    A[:, inds, inds] += E[:, None] + 1e-12j
    A[:, 0, 0] -= SL
    A[:, -1, -1] -= SR
    G = np.linalg.inv(A)

    integrand = GL * GR * np.abs(G[:, 0, -1]) ** 2 * (fL - fR)
    return abs(trapz(integrand, E) / (2 * np.pi))


# ----------------------------------------------------------------------
# The finite model that the gate-level circuit executes.
# ----------------------------------------------------------------------
MREF_PARENT = 140      # mode count of the converged reference calculation

# The circuit runs a deliberately small configuration.  Its parent grid
# follows the same two rules as TRANSPORT_INTERVALS -- the chemical
# potentials are block boundaries and the whole lead band is covered -- but
# is coarse enough that the Lanczos chains are short, so that truncating
# them to a qubit budget throws away little.
CIRCUIT_INTERVALS = [
    (-1.99, -0.20),
    (-0.20, -0.10),
    (-0.10, 0.0),
    (0.0, 0.10),
    (0.10, 0.20),
    (0.20, 1.99),
]
CIRCUIT_COUNTS = np.array([2, 1, 2, 2, 1, 2], dtype=float)
CIRCUIT_CHAINS = (4, 2, 2, 4)      # Nch + sum = 16 qubits


def circuit_grid():
    """Parent nodes and weights for the circuit configuration."""
    ee, ww = [], []
    for (a, b), n in zip(CIRCUIT_INTERVALS, CIRCUIT_COUNTS.astype(int)):
        e, w = block_gl(a, b, int(n))
        ee.extend(e)
        ww.extend(w)
    idx = np.argsort(ee)
    return np.asarray(ee)[idx], np.asarray(ww)[idx]


def build_circuit_model(Vg, chain_lengths=CIRCUIT_CHAINS, M=None, T=T_DEFAULT,
                        gamma_max=GAMMA_MAX, intervals=None):
    """One-body description of the finite model, ready for the circuit.

    chain_lengths is (Lp_left, Lh_left, Lp_right, Lh_right).  The parent
    discretisation is the same one the energy-domain calculation uses, so
    the two layers execute the same model; only the chain truncation, which
    sets the qubit count, is specific to the circuit.

    Returns
    -------
    h        : (N, N) real symmetric one-body matrix, N = Nch + sum(L)
    kappa    : (N,) occupation decay rate of each mode, kappa = 2 eta
    ntarget  : (N,) occupation the boundary holds each mode at
    """
    if M is None:
        eps, w = circuit_grid()
    else:
        eps, w = transport_grid(M, intervals=intervals)
    specs = [(muL, True, 0), (muL, False, 0),
             (muR, True, Nch - 1), (muR, False, Nch - 1)]

    chains = []
    for (mu, filled, contact), L in zip(specs, chain_lengths):
        g0, a, b, eta = build_TFD_sector(eps, w, mu, T, filled,
                                         gamma_max=gamma_max,
                                         chain_length=L)
        chains.append((g0, a, b, eta, filled, contact))

    N = Nch + sum(len(c[1]) for c in chains)
    h = np.zeros((N, N))
    kappa = np.zeros(N)
    ntarget = np.zeros(N)
    h[:Nch, :Nch] = channel_H(Vg)

    start = Nch
    for g0, a, b, eta, filled, contact in chains:
        L = len(a)
        if L == 0:
            continue
        idx = np.arange(start, start + L)
        h[idx, idx] = a
        for j in range(L - 1):
            h[start + j, start + j + 1] = b[j]
            h[start + j + 1, start + j] = b[j]
        h[contact, start] = h[start, contact] = g0
        kappa[idx] = 2.0 * eta
        ntarget[idx] = 1.0 if filled else 0.0
        start += L
    return h, kappa, ntarget


if __name__ == "__main__":
    import time
    ref = {0.33: 0.0087704004447232,
           0.48: 0.0001329670598293,
           0.65: 2.739998793793626e-06}
    print("--- ① NEGF reproduction check (T = 4 K) ---")
    for vg, r in ref.items():
        t0 = time.time()
        val = negf_current(vg)
        print(f"  Vg={vg:.2f}  I={val:.10e}  ref={r:.10e}  "
              f"rel.dev={abs(val/r-1):.2e}  ({time.time()-t0:.2f} s)")

    print("--- ② finite reservoir reproduction check ---")
    for M, vg, r in [(28, 0.65, 0.9993497633763828),
                     (80, 0.33, 0.9909022263013492),
                     (12, 0.48, 0.1314797387345798)]:
        t0 = time.time()
        val = finite_reservoir_current(M, vg) / negf_current(vg)
        print(f"  M={M:3d} Vg={vg:.2f}  ratio={val:.10f}  ref={r:.10f}  "
              f"rel.dev={abs(val/r-1):.2e}  ({time.time()-t0:.2f} s)")
