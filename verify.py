#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproducibility check.

Runs the continuum-NEGF and finite-thermofield-reservoir calculations at a set
of operating points and compares the results against the reference values
stored in reference/checkpoints.json.  These reference values were produced by
the original implementation used in the paper; agreement to machine precision
therefore confirms that the code in this repository reproduces the published
numbers on the user's machine.

Usage
-----
    python verify.py

Exit status is 0 if every check passes and 1 otherwise, so the script can be
used directly in continuous integration.
"""

import json
import os
import sys
import time

import numpy as np

from tfd_core import negf_current, finite_reservoir_current

TOL = 1e-10          # relative tolerance for a check to count as passed
HERE = os.path.dirname(os.path.abspath(__file__))
REFFILE = os.path.join(HERE, "reference", "checkpoints.json")


def report(label, value, reference):
    """Print one comparison line and return True if it passes."""
    dev = abs(value / reference - 1.0)
    ok = dev < TOL
    print(f"  {'PASS' if ok else 'FAIL'}  {label:<34s} "
          f"value={value:.10e}  reference={reference:.10e}  rel.dev={dev:.2e}")
    return ok


def main():
    with open(REFFILE, encoding="utf-8") as f:
        ref = json.load(f)

    t0 = time.time()
    results = []

    print("Continuum NEGF (T = 4 K)")
    for entry in ref["negf_current"]:
        vg = entry["Vg"]
        value = negf_current(vg)
        results.append(report(f"Vg = {vg:.2f} V", value, entry["value"]))

    print("\nFinite thermofield reservoir, ratio to continuum NEGF (T = 4 K)")
    for entry in ref["reservoir_ratio"]:
        M, vg = entry["M"], entry["Vg"]
        value = finite_reservoir_current(M, vg) / negf_current(vg)
        results.append(report(f"M = {M:3d},  Vg = {vg:.2f} V",
                              value, entry["value"]))

    elapsed = time.time() - t0
    n_pass, n_total = sum(results), len(results)
    print(f"\n{n_pass} of {n_total} checks passed  ({elapsed:.1f} s)")

    if n_pass != n_total:
        print("\nAt least one check failed.  Please report the output above, "
              "together with your Python, NumPy and SciPy versions.")
        return 1

    print("All checks passed.  This installation reproduces the published "
          "reference values.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
