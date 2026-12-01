"""Current measured from quantum trajectories against the number of cycles.

Runs the sixteen-qubit configuration as quantum trajectories at the ON and
the transition point and stores the per-cycle current of each trajectory,
so that the approach to the exact fixed point can be shown directly.
Writes reference/trajectory_traces.npz.
"""
import os
import sys
import time

import numpy as np

from gate_level import (prepare, run_trajectory, exact_fixed_point_current,
                        DT)
from tfd_core import CIRCUIT_CHAINS, tch

VGS = (0.33, 0.48)
CYCLES = 2200
SEEDS = 8


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for vg in VGS:
        cl = CIRCUIT_CHAINS
        exact = exact_fixed_point_current(vg, cl)
        ei, ej, et, dq, dk, dfill, diag1, Dnn, ib = prepare(vg, cl)
        ph = np.exp(-1j * (DT / 2) * diag1).astype(np.complex64)
        traces = []
        for s in range(SEEDS):
            t0 = time.time()
            traces.append(run_trajectory(ph, ib, ei, ej, et, dq, dk, dfill,
                                         DT, CYCLES, 2200 + 31 * s, tch))
            print(f"Vg={vg:.2f} seed {s}: {time.time() - t0:.0f} s",
                  flush=True)
        key = f"{vg:.2f}"
        out[f"J_{key}"] = np.asarray(traces)
        out[f"exact_{key}"] = exact
    np.savez_compressed(os.path.join(here, "reference",
                                     "trajectory_traces.npz"), **out)
    print("wrote reference/trajectory_traces.npz")


if __name__ == "__main__":
    sys.exit(main())
