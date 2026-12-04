# Thermofield transport circuit

[![DOI](https://zenodo.org/badge/github/1479122025.svg)](https://doi.org/10.5281/zenodo.24717273)

Code and reference data for

> **Open nonequilibrium quantum transport as a finite fermionic quantum circuit**
> S. Souma, *APL Computational Physics* (submitted).
> DOI: *(added on acceptance)*

Open, nonequilibrium electron transport in a nanoscale transistor is
represented here as a **finite** fermionic system that a quantum circuit can
execute. The semi-infinite electrodes, which the nonequilibrium Green's
function (NEGF) formalism eliminates into a self-energy, are kept explicitly:
the lead spectral density is discretized into a finite set of modes, the
Fermi distribution is carried by a thermofield transformation that splits each
electrode into a filled and an empty branch, each branch is mapped by a
Lanczos transformation onto a nearest-neighbor chain, and the far end of each
chain absorbs and refills so that a nonequilibrium steady state forms. The
model is mapped to qubits by the Jordan–Wigner transformation and propagated
with a second-order symmetric Trotter decomposition.

Three schemes are compared throughout, under identical conditions:

| | |
|---|---|
| **(i)** | continuum NEGF with semi-infinite leads — exact in the non-interacting limit, and the reference for the other two |
| **(ii)** | the finite thermofield reservoir, solved in the energy domain |
| **(iii)** | the same finite model executed as a quantum-gate sequence |

## Checking the installation

```bash
pip install -r requirements.txt
python verify.py
```

`verify.py` recomputes the continuum NEGF currents and the finite-reservoir
ratios at the three operating points of the paper and compares them with the
values stored in `reference/checkpoints.json`. It takes under a second and
should report six checks passed.

## What produces which figure

Each script writes its output into `reference/`; `make_paper_figures.py` reads
those files and draws the figures of the paper into `figures/paper/`.

| Figure | Content | Data from | Drawn by |
|---|---|---|---|
| 1 | the three schemes, drawn | — | `fig_construction` |
| 2 | lead spectral density and the quadrature blocks | — | `fig_blocks` |
| 3 | star and chain geometry of one branch | — | `fig_star_chain` |
| 4 | qubit register and one Trotter cycle | — | `fig_register`, `fig_trotter_cycle` |
| 5(a) | on-site energy across the structure | — | `fig_profile` |
| 5(b) | transfer characteristic against *M* | computed in place | `fig_transfer_vs_M` |
| 6(a) | the three schemes against *M* | `circuit_vs_M.py` | `fig_schemes_vs_M` |
| 6(b) | effect of the block structure | `rules_scan.py` | `fig_rules` |
| 7 | channel length dependence | `blocks_and_length.py`, `circuit_length_points.py` | `fig_channel_length` |
| 8(a) | transfer characteristic against temperature | computed in place | `fig_transfer_vs_T` |
| 8(b) | subthreshold swing against temperature, four channel lengths | `swing_vs_length.py` | `fig_swing_vs_T` |
| 9 | Trotter error against the time step | `gate_level.py --mode trotter` | `fig_trotter_error` |
| 10 | nearest-neighbor interaction, resonance out of the OFF state | `gate_level.py --mode resonance` | `fig_interacting_idvg`, `fig_interacting_resonance` |
| Table I | qubit count against target accuracy | `resource_curve.py` | — |

The drawing functions live in `make_paper_figures.py` and are named after what
they draw rather than after a figure number, so that reordering the figures of
the paper does not leave the names wrong.

The sampled-trajectory numbers quoted in Sec. III B 1 come from
`gate_level.py --mode sampling`, and the per-cycle traces from
`trajectory_traces.py`.

To redraw every figure from the stored data:

```bash
python make_paper_figures.py
```

To regenerate the stored data from scratch, run the scripts in the table
above and then

```bash
python make_reference.py --circuit
```

which rebuilds `reference/checkpoints.json`. The energy-domain sweeps take a
few minutes each; the gate-level sweeps of `gate_level.py` are the expensive
ones, since they propagate a 16-qubit state vector over many cycles and
trajectories.

## The modules

| File | Contents |
|---|---|
| `tfd_core.py` | the model: channel Hamiltonian, continuum NEGF, lead discretization, thermofield splitting, Lanczos chain mapping, graded absorber |
| `gate_level.py` | the quantum-gate sequence: Jordan–Wigner mapping, Trotter cycle, quantum-trajectory sampling, and the exact fixed point from a discrete Lyapunov equation |
| `verify.py` | the reproducibility check described above |
| `make_reference.py` | rebuilds `reference/checkpoints.json` |
| `make_paper_figures.py` | draws every figure of the paper |

A mode enters a thermofield branch only when its occupation factor in that
branch exceeds `tfd_core.OCC_MIN`, which is `1e-10`. Without a threshold the
Fermi factor never underflows to zero, so modes of occupation `1e-300` would
still enter the Lanczos recursion and lengthen the chain without carrying any
weight, and the qubit count would be set by floating-point noise rather than
by the model.

## Use of a large language model

The code in this repository was developed with the assistance of a large
language model (Claude, Anthropic), which drafted and refactored the numerical
scripts. The model was not used to analyze or to interpret the results. Every
number reported in the paper is checked against the continuum NEGF reference
of scheme (i) and is reproduced by `verify.py`. The author is responsible for
the correctness of the code and of all results reported.

## Citing

See `CITATION.cff`. Please cite both the software and the accompanying
paper. The badge above carries the concept DOI, which always resolves to the
latest release; to cite the exact code behind the published numbers, use the
DOI of release v1.0.0.

## License

MIT, see `LICENSE`.
