"""The *extended* analytic two-band model, for any layer count.

**Rhombohedral only.**  Everything here projects onto the two chain ends
``(A1, BN)``.  A Bernal stack has one non-dimer site per layer, so there are
``N`` low-energy sites and no two of them are privileged; the folding below
would silently discard ``N - 2`` bands sitting at the same energy as the two
it keeps.  :func:`extended_two_band` raises for ``stacking = "ABA"``.


The chiral model (``two_band_minimal``) is one line and lives in the two
builders directly.  This module holds the version that additionally keeps
the corrections of the same order as the features of interest below ~20 meV.
It is its own module because the zero-field and Landau-level forms differ
only in whether ``v*pi`` is a complex number or a ladder matrix -- writing it
twice is how the two drift apart.

How these terms were obtained
-----------------------------
Not by hand.  `scripts/extract_two_band.py` evaluates the *exact* Loewdin
folding of the full model onto ``(A1, BN)`` at B = 0, decomposes each entry
into angular harmonics in the valley momentum, and fits each harmonic's
radial dependence as a power of ``|v pi|``.  Every coefficient below was
read off that measurement and then checked back against it; the closed forms
are exact, not fitted.

This matters, because the hand-derived trilayer version these replace was
**wrong**.  It carried the layer-potential renormalisation as
``-(u1-u2)|v pi|^2 / (2 gamma1^2)`` -- the wrong power of k and ~200x too
large at ``|v pi| = 0.08 eV``.  The correct trilayer term is fourth order,
and falls out of the general formula below as the ``m = 2`` term.

The terms
---------
**Layer potentials.**  Exact at first order in the potentials and to *all*
orders in ``v pi``:

    h11 = sum_{m=0}^{N-1}  u[m]      * (|v pi| / gamma1)^(2m)
    h22 = sum_{m=0}^{N-1}  u[N-1-m]  * (|v pi| / gamma1)^(2m)

with ``u`` the layer potentials, bottom first.  The reading is physical: the
low-energy state sitting on ``A1`` leaks onto layer ``m+1`` with amplitude
``(v pi^dg / gamma1)^m``, so ``A1`` samples each layer's potential with
weight ``(|v pi|/gamma1)^(2m)``.  Verified against the exact folding to
1e-8 relative out to ``|v pi| = 0.34 eV``, for N = 2, 3, 4, 5, 6 and 8.

At ``N = 3`` the middle layer sits at ``u = 0``, so the second-order term
*vanishes* and the leading correction is the fourth-order one -- which is
why the trilayer looked like it had no second-order term to get right, and
why getting it wrong went unnoticed.  The gap between the chain ends is
``(u[N-1] - u[0]) * (1 - (|v pi|/gamma1)^(2(N-1)))``, i.e. it closes as
``|v pi| -> gamma1``.  That is the Mexican hat.

**Dimer on-site energy and gamma4.**  A common (gap-neutral) isotropic
shift, independent of the layer count:

    + (delta / gamma1^2 + 2 (gamma4/gamma0) / gamma1) * |v pi|^2

Measured N-independent to 6 digits for N = 2..8.  The trilayer code omitted
this entirely, which is a +2.0 meV error at ``|v pi| = 0.08 eV``.  Accurate
to ~7%: there is a delta-gamma4-gamma3 cross term at the same order that is
not carried here.

**gamma2.**  There are ``N-2`` vertically aligned ``A(i)-B(i+2)`` bonds, and
each contributes one path to the ``A1-BN`` element:

    + (N-2) * (gamma2/2) * (v pi^dg / (-gamma1))^(N-3)

Exact: the measured coefficient is ``N-2`` to 5 digits at N = 3, 4, 5, 6.
At ``N = 3`` this is the familiar constant ``gamma2/2``, and it is only at
``N = 3`` that gamma2 reaches the low-energy pair without costing a power of
momentum -- which is why the gamma2-induced Dirac-point splitting is a
trilayer story and not a rhombohedral-multilayer one.

**gamma3.**  Trigonal warping reaches the chain ends differently at each
layer count, and the two cases that matter are both exact and both specific:

* ``N = 2``: a *direct* trigonal term ``+ v3 * v pi`` in the off-diagonal --
  the textbook McCann-Falko bilayer term.  Measured coefficient equals
  ``v3 = gamma3/gamma0`` to 8 digits.
* ``N = 3``: an *isotropic* term ``-2 (v3/gamma1) |v pi|^2``, and no direct
  trigonal term at all.

At ``N = 4`` and beyond the leading gamma3 contribution is higher order
(``~ v3^2/gamma1 * (v pi)^2`` at N = 4) and is **not** carried here, which
is the main reason the extended model is only ~3x better than the chiral one
at large N and large momentum.  Both cases above are written with explicit
layer-count conditions rather than quietly generalised.

Operator ordering
-----------------
At B = 0 everything commutes and the orderings below are cosmetic.  At
finite B they are not: ``vpi`` and ``vpi^dg`` are ladder operators with
``[a, a^dg] = 1``.  The choice made here -- ``vpi^dg vpi`` for the ``A1``
diagonal, ``vpi vpi^dg`` for the ``BN`` diagonal -- is the one that keeps
each term Hermitian and matches the old trilayer code, but it is a *choice*,
not something the zero-field derivation determines.

**This model is not trustworthy at finite Landau index** regardless of the
ordering.  Every term is a power of ``(|v pi| / gamma1)^2``, and ``|v pi|^2
-> omega^2 n`` grows without bound with the Landau index, so any truncation
diverges at high index -- and the terms here go up to ``(|v pi|/gamma1)^(2N-2)``,
so the divergence is *worse* at larger N, not better.  In a field use
``two_band_folded`` (numerically exact) or ``full``.  ``'2band'`` maps to
``two_band_minimal`` throughout the pipeline for exactly this reason.
"""

from __future__ import annotations

from .params import ABCParams, layer_potentials


def _power(x, q, eye, matmul):
    """``x**q`` in whatever algebra ``matmul`` belongs to; ``q = 0`` is ``eye``."""
    out = eye
    for _ in range(q):
        out = matmul(out, x)
    return out


def extended_two_band(vpi, vpid, eye, du, p: ABCParams, matmul):
    """``(h11, h22, x)`` of the extended two-band model on ``(A1, BN)``.

    Parameters
    ----------
    vpi, vpid : ``v*pi`` and ``v*pi^dagger``, either complex scalars/arrays
        (zero field) or matrices in the Landau basis.
    eye : the identity in whatever algebra ``vpi`` lives in -- ``ones_like``
        at zero field, ``np.eye(n_ll)`` in a field.
    matmul : how to multiply two of them, ``operator.mul`` at zero field and
        ``operator.matmul`` in a field.

    Returns the two diagonal entries and the upper off-diagonal, so the
    caller can assemble them in its own layout.
    """
    from .stacking import require_model

    require_model(p.stacking, "two_band")

    n = p.n_layers
    if n < 2:
        raise ValueError(
            "the extended two-band model needs at least two layers; at "
            "n_layers = 1 the 'two bands' are the monolayer's own "
            "sublattices and 'two_band_minimal' is already exact")

    u = layer_potentials(du, n)
    g1 = p.gamma1
    v3 = p.gamma3 / p.gamma0
    v4 = p.gamma4 / p.gamma0

    # |v pi|^2 in the two orderings -- see the module docstring
    nn = matmul(vpid, vpi)        # a^dg a  for the A1 diagonal
    mm = matmul(vpi, vpid)        # a a^dg  for the BN diagonal

    # --- diagonal: the layer potentials, exact to all orders in v pi
    h11 = u[0] * eye
    h22 = u[-1] * eye
    acc_n, acc_m = eye, eye
    for m in range(1, n):
        acc_n = matmul(acc_n, nn)
        acc_m = matmul(acc_m, mm)
        scale = g1 ** (2 * m)
        h11 = h11 + (u[m] / scale) * acc_n
        h22 = h22 + (u[n - 1 - m] / scale) * acc_m

    # --- diagonal: the common dimer/gamma4 shift
    common = p.delta / g1**2 + 2.0 * v4 / g1
    h11 = h11 + common * nn
    h22 = h22 + common * mm

    # --- off-diagonal: the chiral term
    x = _power(vpid, n, eye, matmul) / (-g1) ** (n - 1)

    # --- off-diagonal: one path per A(i)-B(i+2) bond, N-2 of them
    if n >= 3:
        x = x + ((n - 2) * 0.5 * p.gamma2 / (-g1) ** (n - 3)
                 * _power(vpid, n - 3, eye, matmul))

    # --- off-diagonal: trigonal warping, in the two forms it takes
    if n == 2:
        x = x + v3 * vpi                     # direct, the bilayer term
    elif n == 3:
        x = x - (v3 / g1) * (mm + nn)        # isotropic

    return h11, h22, x
