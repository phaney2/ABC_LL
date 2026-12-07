"""Freeze the trilayer results, so the N-layer generalisation can be checked
against them bit for bit.

Run this **before** touching the solver:

    python3 tests/make_baseline.py

It writes ``tests/data/baseline_n3.npz``, which `test_regression_n3.py` then
asserts against with ``atol = 0``.  The point is not to validate the physics
-- `test_validation.py` does that -- but to prove that making `n_layers` a
free parameter changed *nothing* at ``n_layers = 3``.

Keys are written under the **new** canonical model names (`full`,
`full_minimal`), so the baseline survives the rename.

One model is deliberately excluded: the extended `two_band`.  Its dU
correction is being corrected as part of this work (it was O(k^2) where the
exact Loewdin folding gives O(k^4)), so its numbers are *expected* to move.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from abc_ll import dos, landau  # noqa: E402
from abc_ll.params import DEFAULT  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "baseline_n3.npz")

#: old name -> name the generalised code will use
RENAME = {
    "six_band": "full",
    "six_band_minimal": "full_minimal",
    "two_band_minimal": "two_band_minimal",
    "two_band_folded": "two_band_folded",
    "two_band_folded_minimal": "two_band_folded_minimal",
}

#: Small but not trivial: both signs of dU (the hole side is not a mirror of
#: the electron side), both valleys, and two fields.
B_VALUES = (3.0, 8.0)
DU_VALUES = (0.0, 0.10, -0.06)
VALLEYS = (+1, -1)
WINDOW = 0.12

#: (B, dU) points for the DOS stage.  dU = 0 is the hardest case for the
#: Fermi-level solve, since the whole zero-mode multiplet sits at neutrality.
DOS_POINTS = ((6.0, 0.0), (6.0, 0.08), (10.0, -0.05))


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    p = DEFAULT
    out = {}

    for old, new in RENAME.items():
        pp = p.minimal() if old.endswith("minimal") else p
        for B in B_VALUES:
            for du in DU_VALUES:
                for xi in VALLEYS:
                    lv = landau.solve_auto(old, B, du, pp, valley=xi,
                                           window=WINDOW)
                    key = f"lv|{new}|{B:g}|{du:g}|{xi:+d}"
                    out[key] = lv.energy
                    out[key + "|n_ll"] = np.array(lv.n_ll)
                    out[key + "|n_dropped"] = np.array(lv.n_dropped)
        print(f"  {new}: done")

    # layer weights need the eigenvector path, so keep this to one model
    for B in (6.0,):
        for du in (0.0, 0.09):
            e, w = dos.levels_and_layers("six_band", B, du, p,
                                         e_range=(-WINDOW, WINDOW))
            out[f"lw|full|{B:g}|{du:g}|e"] = e
            out[f"lw|full|{B:g}|{du:g}|w"] = w
    print("  layer weights: done")

    # charge neutrality, per model family
    for old, new in RENAME.items():
        pp = p.minimal() if old.endswith("minimal") else p
        out[f"cnp|{new}"] = np.array(
            [dos.cnp_energy(du, pp, model=old) for du in DU_VALUES])
    print("  cnp: done")

    gate = dos.moire_gate()
    br = dos.Broadening(gamma0=1.0e-3, scaling="sqrtB", lineshape="gaussian")
    out["gate_kappa"] = np.array(gate.kappa)
    rows = []
    for B, du in DOS_POINTS:
        mu, d, dl, _ = dos.fermi_level_and_dos("six_band", B, du, p, gate, br,
                                               layers=True)
        rows.append([mu, d, *dl])
    out["dosmap|full"] = np.array(rows)
    print("  dos map points: done")

    out["_meta_B"] = np.array(B_VALUES)
    out["_meta_du"] = np.array(DU_VALUES)
    out["_meta_window"] = np.array(WINDOW)
    np.savez_compressed(OUT, **out)
    size = os.path.getsize(OUT)
    print(f"wrote {OUT}  ({size/1024:.0f} kB, {len(out)} arrays)")


if __name__ == "__main__":
    main()
