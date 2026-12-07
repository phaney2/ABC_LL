"""Measure the basis-truncation artefact counts, as a function of layer count.

`landau.drop_floor` and `landau.artifact_cap` decide when `solve_auto` calls
a basis converged.  Both were empirically tuned for the trilayer, and both
have to grow with the layer count because the artefacts are dangling links
on the dimer chain and the chain gets longer.

Getting them wrong is the nastiest failure mode in the package.  Too low and
`solve_auto` raises on a perfectly good solve.  Too high and spurious states
survive into the DOS as horizontal stripes that look exactly like physics.
So they are measured here rather than guessed, and
`tests/test_multilayer.py::test_truncation_caps_are_calibrated` pins the
result.

Measured on 2026-12-03, window +-120 meV, B in (1.5, 4, 12) T, dU in
(0, 80, -200) meV, both valleys::

    model              N=1  N=2  N=3  N=4  N=6
    full  (drops)        1    2    3    4    6
    full  (fast)         -    2    3    4    6
    full_minimal         1    2    3    4    6
    two_band_minimal     1    2    3    4    6

Exactly ``N`` per valley, for every model and every layer count -- the
dangling-link count is one per layer, which is what the caps assume.  The
fast-path detector is blind for ``two_band_minimal`` at every N and
undercounts for ``full_minimal``, both of which is why `landau.FAST_SAFE`
admits only ``full``; that reasoning was established on the trilayer and
this confirms it still holds at six layers.

Run:  python3 -u scripts/calibrate_truncation.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from abc_ll import landau  # noqa: E402
from abc_ll.params import DEFAULT  # noqa: E402

LAYERS = (1, 2, 3, 4, 6)
#: `two_band_folded` is deliberately absent.  It is dense, so a basis sweep
#: on it costs O((2N-2)^3 n_ll^3) per step and at N = 6 runs into tens of
#: gigabytes before the loop notices; it is also off the production path.
#: Its truncation behaviour is checked pointwise in the test suite instead.
MODELS = ("full", "full_minimal", "two_band_minimal")
B_VALUES = (1.5, 4.0, 12.0)
DU_VALUES = (0.0, 0.08, -0.20)
WINDOW = 0.12

#: Both probes go through the solver's own entry points, so the basis size
#: is whatever `solve_auto` chooses and there is no sweep of our own to
#: run away.  At N = 6, B = 1 T it settles around n_ll = 700 (dimension
#: 8400) and one point costs a few seconds.


def _du_for(n_layers):
    return (0.0,) if n_layers == 1 else DU_VALUES


def eigenvector_path(model, p):
    """Max states `solve_auto` rejects, at the basis it actually settles on.

    Measured through `solve_auto` rather than through a basis sweep of our
    own.  That is the point: the cap governs `solve_auto`, so the number
    that matters is the one `solve_auto` produces, not the one some other
    convergence criterion would.  An independent sweep also has no reason
    to stop where `solve_auto` stops -- an early version of this script
    kept doubling until the level count repeated, which at N = 6 and low
    field drove n_ll past 3000 and had LAPACK trying to allocate ten
    gigabytes for the eigenvector back-transform.
    """
    worst = 0
    for B in B_VALUES:
        for du in _du_for(p.n_layers):
            for xi in (+1, -1):
                lv = landau.solve_auto(model, B, du, p, valley=xi,
                                       window=WINDOW, layers=True)
                worst = max(worst, lv.n_dropped)
    return worst


def fast_path(model, p):
    """Max unmatched levels between two basis sizes, once converged.

    ``None`` if the detector is blind (zero unmatched everywhere), which is
    the signature that the artefacts are exact zero modes -- see
    `landau.FAST_SAFE`.
    """
    worst = None
    for B in B_VALUES:
        n = landau.suggest_n_ll(model, B, p, WINDOW)
        for du in _du_for(p.n_layers):
            for xi in (+1, -1):
                a = landau.solve_levels_vals(model, B, du, p, n_ll=n,
                                             valley=xi, window=WINDOW)
                b = landau.solve_levels_vals(model, B, du, p,
                                             n_ll=int(np.ceil(1.5 * n)),
                                             valley=xi, window=WINDOW)
                n_art = len(b) - landau._common(b, a, 1e-11).size
                if n_art:
                    worst = max(worst or 0, n_art)
    return worst


def main():
    print(f"window +-{WINDOW*1e3:.0f} meV, B in {B_VALUES} T, "
          f"dU in {DU_VALUES} eV, both valleys\n")
    print(f"{'model':<24}{'N':>3}{'drops':>8}{'per N':>8}"
          f"{'fast':>8}{'per N':>8}")
    print("-" * 59)
    rows = []
    for model in MODELS:
        for n_layers in LAYERS:
            p = DEFAULT.with_(n_layers=n_layers)
            if landau.models.is_minimal(model):
                p = p.minimal()
            d = eigenvector_path(model, p)
            f = fast_path(model, p)
            rows.append((model, n_layers, d, f))
            fs = "blind" if f is None else str(f)
            fr = "-" if f is None else f"{f/n_layers:.2f}"
            print(f"{model:<24}{n_layers:>3}{d:>8}{d/n_layers:>8.2f}"
                  f"{fs:>8}{fr:>8}")

    print("\nCurrent caps, and whether every measurement fits under them:")
    ok = True
    for model, n, d, f in rows:
        floor, cap = landau.drop_floor(n), landau.artifact_cap(n)
        bad = []
        if d > floor:
            bad.append(f"drop {d} > drop_floor {floor}")
        if f is not None and f > cap:
            bad.append(f"fast {f} > artifact_cap {cap}")
        if bad:
            ok = False
            print(f"  FAIL {model} N={n}: {', '.join(bad)}")
    if ok:
        tight = min((landau.drop_floor(n) / max(d, 1), m, n)
                    for m, n, d, _ in rows)
        print(f"  all measurements fit. Tightest is {tight[1]} at N={tight[2]}, "
              f"using 1/{tight[0]:.1f} of its cap.")


if __name__ == "__main__":
    main()
