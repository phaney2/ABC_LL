"""The trilayer must not move.

Making `n_layers` a free parameter rewrote every Hamiltonian builder, the
bandwidth and basis-size heuristics, the layer bookkeeping and the solver's
truncation caps.  All of that is supposed to reduce to exactly the old code
at ``n_layers = 3`` -- not nearly, *exactly*, because the generic builder
emits the same matrix elements in the same order and floating point is
deterministic.

So these compare against `tests/data/baseline_n3.npz`, frozen from the
pre-generalisation code by `tests/make_baseline.py`, with ``atol = 0``.  A
failure here means the generalisation changed trilayer physics, which is
never intended; regenerate the baseline only if you have decided a trilayer
number *should* change, and say why in the commit.

The extended `two_band` model is deliberately absent: its dU correction is
being corrected as part of this work (O(k^2) where the exact Loewdin folding
gives O(k^4)), so it is expected to move.  See `test_two_band_corrections`.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from abc_ll import dos, landau  # noqa: E402
from abc_ll.params import DEFAULT  # noqa: E402

BASELINE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data", "baseline_n3.npz")

if not os.path.exists(BASELINE):
    pytest.skip(f"no baseline at {BASELINE}; run tests/make_baseline.py",
                allow_module_level=True)

REF = np.load(BASELINE)
P = DEFAULT                      # n_layers defaults to 3
WINDOW = float(REF["_meta_window"])

MODELS = ("full", "full_minimal", "two_band_minimal",
          "two_band_folded", "two_band_folded_minimal")


def _params(model):
    return P.minimal() if model.endswith("minimal") else P


def _points():
    for model in MODELS:
        for B in REF["_meta_B"]:
            for du in REF["_meta_du"]:
                for xi in (+1, -1):
                    yield model, float(B), float(du), xi


@pytest.mark.parametrize("model,B,du,xi", list(_points()))
def test_levels_are_unchanged(model, B, du, xi):
    key = f"lv|{model}|{B:g}|{du:g}|{xi:+d}"
    want = REF[key]
    got = landau.solve_auto(model, B, du, _params(model), valley=xi,
                            window=WINDOW)
    assert len(got) == len(want), (
        f"{model}: level count changed {len(want)} -> {len(got)} at "
        f"B={B} T, dU={du} eV, valley={xi:+d}")
    assert np.array_equal(got.energy, want), (
        f"{model}: energies moved by up to "
        f"{np.max(np.abs(got.energy - want)):.3e} eV")
    # the basis the solver settled on is part of the behaviour: a changed
    # n_ll with unchanged energies means the heuristics drifted and the
    # agreement is luck.
    assert got.n_ll == int(REF[key + "|n_ll"]), "basis size heuristic moved"
    assert got.n_dropped == int(REF[key + "|n_dropped"]), "drop count moved"


@pytest.mark.parametrize("B,du", [(6.0, 0.0), (6.0, 0.09)])
def test_layer_weights_are_unchanged(B, du):
    e, w = dos.levels_and_layers("full", B, du, P,
                                 e_range=(-WINDOW, WINDOW))
    assert w.shape[1] == 3, w.shape
    assert np.array_equal(e, REF[f"lw|full|{B:g}|{du:g}|e"])
    assert np.array_equal(w, REF[f"lw|full|{B:g}|{du:g}|w"])


@pytest.mark.parametrize("model", MODELS)
def test_cnp_is_unchanged(model):
    got = np.array([dos.cnp_energy(float(du), _params(model), model=model)
                    for du in REF["_meta_du"]])
    assert np.array_equal(got, REF[f"cnp|{model}"])


def test_gate_lever_arm_is_unchanged():
    # the 1/(N-1) electrostatic scaling must be anchored so that the
    # trilayer number is untouched
    assert dos.moire_gate().kappa == float(REF["gate_kappa"])


def test_dos_map_points_are_unchanged():
    gate = dos.moire_gate()
    br = dos.Broadening(gamma0=1.0e-3, scaling="sqrtB", lineshape="gaussian")
    want = REF["dosmap|full"]
    for row, (B, du) in zip(want, ((6.0, 0.0), (6.0, 0.08), (10.0, -0.05))):
        mu, d, dl, _ = dos.fermi_level_and_dos("full", B, du, P, gate, br,
                                               layers=True)
        got = np.array([mu, d, *dl])
        assert np.array_equal(got, row), (
            f"B={B} T, dU={du} eV: {got} != {row}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
