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

Measured on 2026-12-03 (ABC) and 2026-12-18 (both), window +-120 meV, B in
(1.5, 4, 12) T, dU in (0, 80, -200) meV, both valleys::

    stacking  model              N=1  N=2  N=3  N=4  N=6
    ABC       full  (drops)        1    2    3    4    6
    ABC       full  (fast)         -    2    3    4    6
    ABC       full_minimal         1    2    3    4    6
    ABC       two_band_minimal     1    2    3    4    6
    ABA       full  (drops)        1    2    3    4    6
    ABA       full  (fast)         -    2    3    4    6
    ABA       full_minimal         1    2    3    4    6

Exactly ``N`` per valley, for every model, every layer count **and both
stackings** -- the dangling-link count is one per layer, which is what the
caps assume.  So ``drop_floor = 2N`` and ``artifact_cap = 2N+2`` carry over
to Bernal unchanged; they are the same numbers, but they are measured, not
assumed.

``-`` at N = 1 means the fast-path detector found nothing, which is
blindness rather than cleanliness; `solve_auto` has an explicit fallback for
that case.  The detector is blind at every N for ``two_band_minimal`` and
undercounts for ``full_minimal``, which is why `landau.FAST_SAFE` admits
only the full model.

**ABA is still excluded from FAST_SAFE even though the table above looks
clean**, because this script cannot see *partial* blindness.  At ABA N = 3,
dU = 0 the fast path returns one level too many, pinned at exactly
``-gamma2/2``; see the `landau.FAST_SAFE` comment for the mechanism and
`tests/test_bernal.py::test_bernal_is_not_on_the_fast_path`.  A clean row
here is a necessary condition, not a sufficient one.

This script also depends on `landau.suggest_n_ll` being right: it probes at
the suggested basis without `solve_auto`'s growth loop, so an undersized
suggestion shows up as a large "fast" count.  That is how the Bernal
heuristic's original ``lambda_min``/``lambda_max`` mix-up was caught -- it
read 28 at N = 4 and 60 at N = 6 before the fix.

Run:  python3 -u scripts/calibrate_truncation.py      (a few minutes)
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from abc_ll import landau  # noqa: E402
from abc_ll.params import DEFAULT  # noqa: E402

LAYERS = (1, 2, 3, 4, 6)
#: Both stackings.  The artefacts are dangling links on the gamma1 chain,
#: and the Bernal chain is a different chain -- the bond alternates slot, so
#: the dangling end sits on the other sublattice.  Assuming the ABC counts
#: carry over is exactly the kind of guess the caps are not allowed to be.
#: `two_band_minimal` is skipped under ABA, where it does not exist.
STACKINGS = ("ABC", "ABA")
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
    print(f"{'stack':<6}{'model':<20}{'N':>3}{'drops':>8}{'per N':>8}"
          f"{'fast':>8}{'per N':>8}")
    print("-" * 61)
    rows = []
    for stack in STACKINGS:
        for model in MODELS:
            if not landau.stacking.supports_model(stack, model):
                continue
            for n_layers in LAYERS:
                p = DEFAULT.with_(n_layers=n_layers, stacking=stack)
                if landau.models.is_minimal(model):
                    p = p.minimal()
                d = eigenvector_path(model, p)
                f = fast_path(model, p)
                rows.append((stack, model, n_layers, d, f))
                fs = "blind" if f is None else str(f)
                fr = "-" if f is None else f"{f/n_layers:.2f}"
                print(f"{stack:<6}{model:<20}{n_layers:>3}{d:>8}"
                      f"{d/n_layers:>8.2f}{fs:>8}{fr:>8}")
        print()

    print("Current caps, and whether every measurement fits under them:")
    ok = True
    for stack, model, n, d, f in rows:
        floor = landau.drop_floor(n, stack)
        cap = landau.artifact_cap(n, stack)
        bad = []
        if d > floor:
            bad.append(f"drop {d} > drop_floor {floor}")
        if f is not None and f > cap:
            bad.append(f"fast {f} > artifact_cap {cap}")
        if bad:
            ok = False
            print(f"  FAIL {stack} {model} N={n}: {', '.join(bad)}")
    if ok:
        tight = min((landau.drop_floor(n, s) / max(d, 1), s, m, n)
                    for s, m, n, d, _ in rows)
        print(f"  all measurements fit. Tightest is {tight[1]} {tight[2]} "
              f"at N={tight[3]}, using 1/{tight[0]:.1f} of its cap.")

    # FAST_SAFE verdict.  Blindness at N = 1 is NOT disqualifying:
    # `solve_auto` has an explicit fallback for *total* blindness (zero
    # unmatched levels -> hand over to the eigenvector path).  What
    # disqualifies a pair is blindness where artefacts are expected, i.e.
    # at N >= 2, because that is where partial blindness can hide.  This
    # is a necessary condition only -- exactness is checked separately by
    # `tests/test_validation.py::test_fast_solver_matches_eigenvector_solver`
    # and `tests/test_bernal.py::test_fast_path_matches_the_eigenvector_path`.
    print("\nFAST_SAFE: blind at N >= 2 disqualifies "
          "(N = 1 is caught by solve_auto's fallback)")
    for stack in STACKINGS:
        for model in MODELS:
            got = [(n, f) for s_, m, n, _, f in rows
                   if s_ == stack and m == model]
            if not got:
                continue
            blind = [n for n, f in got if f is None and n >= 2]
            verdict = (f"BLIND at N = {blind} -- must NOT be in FAST_SAFE"
                       if blind else "sees artefacts at every N >= 2")
            flag = "in" if (stack, model) in landau.FAST_SAFE else "not in"
            print(f"  {stack} {model:<20} {verdict};  {flag} FAST_SAFE")
    print(f"\n  FAST_SAFE is currently {sorted(landau.FAST_SAFE)}")


if __name__ == "__main__":
    main()
