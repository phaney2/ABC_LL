"""Read the N-layer two-band effective Hamiltonian off the exact folding.

The analytic two-band model is a Schrieffer-Wolff expansion, and hand
derivations of it go wrong quietly.  Rather than derive first and check
later, this measures first: it evaluates the *exact* Loewdin folding of the
full model onto ``(A1, BN)`` at B = 0, decomposes each entry into angular
harmonics in the valley momentum, and fits the radial dependence of each
harmonic as a power of ``|v pi|``.  What comes out is the term structure the
analytic model has to reproduce, with coefficients, for any layer count.

Why harmonics: on a ring of fixed ``|k|`` a term in ``(v pi^dg)^m``
contributes ``e^{-i m theta}`` and a term in ``|v pi|^{2m}`` contributes
nothing (isotropic).  So the harmonic index separates the chiral terms from
the isotropic ones, which a fit along a single k-axis cannot do.

**Rhombohedral only, and it takes no stacking argument.**  The two-band
model exists only for ABC -- a Bernal stack has one non-dimer site per
layer, so its low-energy subspace is ``n_layers``-dimensional and there is
nothing to fold onto.  Everything here builds its own
``DEFAULT.with_(n_layers=n)``, which is ABC; handing it Bernal parameters
would raise in `bands.h_two_band_folded_k` rather than produce a number.

Run:  python3 -u scripts/extract_two_band.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from abc_ll import bands  # noqa: E402
from abc_ll.params import DEFAULT, layer_potentials  # noqa: E402

#: Radii, as hbar*v*k in eV.  Small enough that the leading power dominates,
#: spread over a decade so the exponent fit has leverage.
RADII = np.array([0.005, 0.010, 0.020, 0.040])
NTHETA = 64            # harmonics up to +-32; we need at most +-6
AMP_FLOOR = 1e-14      # below this a harmonic is numerical noise


def harmonics(p, du, t, minimal, ntheta=NTHETA):
    """Angular harmonics of the folded 2x2 at radius ``t`` = hbar*v*k [eV].

    Returns ``(h11, h22, x)``, each a dict ``m -> complex`` over harmonics
    with amplitude above the noise floor.  ``m`` is defined so that the
    entry contains ``e^{+i m theta}``; a ``(v pi^dg)^q`` term therefore lands
    at ``m = -q`` and a ``(v pi)^q`` term at ``m = +q``.
    """
    th = 2 * np.pi * np.arange(ntheta) / ntheta
    k = t / p.hbar_v
    H = bands.h_two_band_folded_k(k * np.cos(th), k * np.sin(th), du, p,
                                  valley=1, minimal=minimal)
    out = []
    for entry in (H[..., 0, 0], H[..., 1, 1], H[..., 0, 1]):
        c = np.fft.fft(entry) / ntheta
        d = {}
        for idx in range(ntheta):
            m = idx if idx <= ntheta // 2 else idx - ntheta
            if abs(c[idx]) > AMP_FLOOR:
                d[m] = c[idx]
        out.append(d)
    return out


def power_fit(ts, vals):
    """``(exponent, coefficient)`` of a pure power law ``c * t**q``.

    Returns the least-squares exponent and the coefficient implied by the
    smallest radius, plus the worst relative deviation from a clean power
    law over the radii -- which is how you tell a single term from a sum.
    """
    a = np.abs(vals)
    q = np.polyfit(np.log(ts), np.log(a), 1)[0]
    qr = round(q)
    c = vals / ts**qr
    spread = float(np.max(np.abs(c - c[0])) / max(np.abs(c[0]), 1e-300))
    return qr, c[0], spread


def report(label, p, du, minimal):
    n = p.n_layers
    print(f"\n=== {label}:  N = {n}, dU = {du*1e3:g} meV, "
          f"{'gamma0/gamma1 only' if minimal else 'full parameters'}")
    per_t = [harmonics(p, du, t, minimal) for t in RADII]
    names = ("h11 (A1)", "h22 (BN)", "x (A1-BN)")
    for slot in range(3):
        ms = sorted({m for h in per_t for m in h[slot]})
        if not ms:
            print(f"  {names[slot]:<12} (zero)")
            continue
        print(f"  {names[slot]}")
        for m in ms:
            vals = np.array([h[slot].get(m, 0.0) for h in per_t])
            if not np.all(np.abs(vals) > AMP_FLOOR):
                continue
            q, c, spread = power_fit(RADII, vals)
            tag = "pure" if spread < 1e-3 else f"mixed ({spread:.1e})"
            cs = (f"{c.real:+.6g}" if abs(c.imag) < 1e-12 * max(abs(c), 1e-99)
                  else f"{c:+.6g}")
            print(f"      m = {m:+d}   ~ t^{q}   coeff {cs:>16}   {tag}")


def main():
    du = 0.05
    print(__doc__.split("\n\n")[0])
    print(f"\nradii (hbar v k): {RADII} eV")

    # --- 1. the chiral term and the dU gap renormalisation, gamma0/gamma1
    for n in (2, 3, 4, 6):
        report("minimal", DEFAULT.with_(n_layers=n).minimal(), du, True)

    # --- 2. what the remote hoppings add, at dU = 0
    for n in (2, 3, 4, 6):
        report("full params", DEFAULT.with_(n_layers=n), 0.0, False)

    # --- 3. candidate closed forms, checked against the measurement
    print("\n\n=== candidate closed forms (minimal params, dU = %g meV)"
          % (du * 1e3))
    print(f"{'N':>3}{'chiral measured':>20}{'1/(-g1)^(N-1)':>20}"
          f"{'ratio':>12}")
    for n in (2, 3, 4, 6):
        p = DEFAULT.with_(n_layers=n).minimal()
        h = harmonics(p, du, RADII[0], True)
        _, c, _ = power_fit(RADII, np.array(
            [harmonics(p, du, t, True)[2].get(-n, 0.0) for t in RADII]))
        want = 1.0 / (-p.gamma1) ** (n - 1)
        print(f"{n:>3}{c.real:>20.6g}{want:>20.6g}{c.real/want:>12.6f}")

    print(f"\n{'N':>3}{'dU-renorm measured':>22}{'(dU/2)/g1^(2(N-1))':>22}"
          f"{'ratio':>12}")
    for n in (2, 3, 4, 6):
        p = DEFAULT.with_(n_layers=n).minimal()
        u = layer_potentials(du, n)
        vals = np.array([harmonics(p, du, t, True)[0].get(0, 0.0)
                         for t in RADII])
        vals = vals - u[0]                       # strip the constant u1
        q, c, spread = power_fit(RADII, vals)
        want = (0.5 * du) / p.gamma1 ** (2 * (n - 1))
        print(f"{n:>3}{c.real:>22.6g}{want:>22.6g}{c.real/want:>12.6f}"
              f"   (t^{q}, {spread:.1e})")


if __name__ == "__main__":
    main()
