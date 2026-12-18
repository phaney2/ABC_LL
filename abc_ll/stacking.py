"""Which stacking order: rhombohedral (ABC) or Bernal (ABA).

The vocabulary and the handful of facts that depend only on the stacking
order and the layer count.  The Hamiltonian matrix elements themselves live
in :func:`params.stack_couplings` and nowhere else -- this module only says
*which sites are which*, so that `params`, `models` and the tests cannot
disagree about it.

Why the stacking order changes more than it looks
-------------------------------------------------
In **ABC** every layer is displaced from the one below it in the same
direction, so the dimer bond is always ``B(i)-A(i+1)``.  The dimer chain runs
``B1-A2-B2-A3-...-A(N)`` and leaves exactly **two** low-energy sites: the
chain ends ``A1`` and ``BN``.  That is what makes a 2x2 chiral
``(v pi^dg)^N`` model meaningful.

In **ABA** the displacement alternates, so the dimer bond alternates with it:
``B1-A2``, ``A2-B3``, ``B3-A4``, ...  Three consequences, and every design
choice in the package follows from them:

1. **Every layer has one dimer and one non-dimer site**, so there are ``N``
   low-energy sites, not 2.  There is no two-band model.  The ``two_band_*``
   family is rejected outright under ABA -- see :func:`require_model`.
2. The *reversed* layer pairs (even ``i``) swap ``pi <-> pi^dg`` in the skew
   gamma3/gamma4 terms and move gamma1 from the ``(B(i), A(i+1))`` slot to
   ``(A(i), B(i+1))``.  See :func:`params.stack_couplings`.
3. The stacking period is 2, so layers ``i`` and ``i+2`` are *exactly*
   vertically aligned on **both** sublattices.  The non-dimer/non-dimer pair
   carries ``gamma2/2`` and the dimer/dimer pair carries ``gamma5/2`` --
   which is why ``gamma5`` exists on :class:`params.ABCParams` at all.  (ABC
   has no gamma5 because its period-3 ``i/i+3`` alignments are dropped by the
   standard rhombohedral continuum convention.)

The exact Bernal decomposition
------------------------------
Keeping only gamma0 and gamma1, at ``dU = 0``, an ``N``-layer Bernal stack
decomposes exactly into ``floor(N/2)`` bilayer-like blocks with effective
interlayer coupling ``lambda_m * gamma1``, ``lambda_m = 2 cos(m pi/(N+1))``
for ``m = 1..floor(N/2)``, plus one monolayer-like Dirac block when ``N`` is
odd.  See :func:`bernal_blocks`.

``N = 1`` gives the monolayer, ``N = 2`` gives ``lambda = 1`` -- the plain
bilayer -- and ``N = 3`` gives the textbook ``sqrt(2) gamma1`` bilayer block
beside a monolayer one.  The decomposition is the mirror symmetry ``z -> -z``
made explicit, so a displacement field breaks it; it is used here only to
size the Landau basis and, in `tests/test_bernal.py`, as an exact check.

Counting zero modes, the result is the *same* as ABC for a different reason:
``floor(N/2)`` bilayer blocks x 2 zero modes, plus 1 if ``N`` is odd, is
``N`` -- matching the ``N`` zero modes of the ABC chiral ``(a^dg)^N``.  So
the gap sequence ``nu = +-(2N, 2N+4, ...)`` is unchanged.  How a field splits
that multiplet is not.
"""

from __future__ import annotations

import math

#: Canonical stacking keys.  ``ABC`` is rhombohedral, ``ABA`` is Bernal.
STACKINGS = ("ABC", "ABA")

#: Accepted spellings that are not the canonical key.  Matched
#: case-insensitively.
ALIASES = {
    "rhombohedral": "ABC",
    "rhomb": "ABC",
    "r": "ABC",
    "abab": "ABA",
    "bernal": "ABA",
    "ab": "ABA",
    "h": "ABA",
}


def canonical(stacking: str) -> str:
    """Resolve an alias to a canonical stacking key, or raise.

    Case-insensitive, so ``aba``, ``ABA``, ``Bernal`` and ``abab`` all work.
    """
    s = str(stacking).strip()
    key = ALIASES.get(s.lower(), s.upper())
    if key not in STACKINGS:
        raise ValueError(
            f"unknown stacking {stacking!r}; expected one of {STACKINGS} "
            f"(or an alias: {sorted(ALIASES)})")
    return key


def is_bernal(stacking: str) -> bool:
    """True for ABA (Bernal) stacking."""
    return canonical(stacking) == "ABA"


# ------------------------------------------------------------ site roles
def dimer_mask(stacking: str, n_layers: int) -> tuple[bool, ...]:
    """Which basis sites are dimer sites, in the ``(A1,B1,A2,B2,...)`` order.

    A *dimer* site is one that a ``gamma1`` bond lands on.  Those sites carry
    the ``delta`` on-site shift and are pushed to ``+-gamma1``; the rest are
    the low-energy sites.

    * **ABC**: the gamma1 chain runs ``B1-A2-B2-...-A(N)``, so every site is a
      dimer except the chain ends ``A1`` and ``B(N)``.
    * **ABA**: the bond alternates, so the dimer site is ``B(i)`` in odd
      layers and ``A(i)`` in even layers (1-indexed).  One per layer.

    ``n_layers = 1`` has no gamma1 bond at all, so nothing is a dimer under
    either stacking -- the odd/even rule would otherwise wrongly mark ``B1``.
    """
    n = int(n_layers)
    ns = 2 * n
    if n < 2:
        return (False,) * ns
    if canonical(stacking) == "ABC":
        return tuple(s not in (0, ns - 1) for s in range(ns))
    # ABA: B(i) for odd i, A(i) for even i.  Site s belongs to layer
    # i = s // 2 + 1 and is sublattice A when s is even.
    return tuple((s % 2 == 1) == ((s // 2) % 2 == 0) for s in range(ns))


def low_energy_sites(stacking: str, n_layers: int) -> tuple[int, ...]:
    """Basis indices of the non-dimer sites, which carry the low-energy bands.

    Two of them for ABC (the chain ends), ``n_layers`` of them for ABA.  Both
    sites of a monolayer.
    """
    return tuple(s for s, d in enumerate(dimer_mask(stacking, n_layers))
                 if not d)


# ------------------------------------------------------- model support
#: Models that only make sense for a stack with exactly two low-energy
#: sites, i.e. rhombohedral.
TWO_BAND_MODELS = frozenset({
    "two_band_minimal", "two_band", "two_band_folded",
    "two_band_folded_minimal",
})


def supports_model(stacking: str, model: str) -> bool:
    """Whether ``model`` is defined for ``stacking``.

    The ``full`` models are just the ``2N x 2N`` Hamiltonian and work for
    either.  The two-band family does not: see :func:`require_model`.
    """
    return not (is_bernal(stacking) and model in TWO_BAND_MODELS)


def require_model(stacking: str, model: str) -> str:
    """Return ``model``, or raise explaining why it has no ABA meaning.

    Deliberately an error rather than a silent fallback.  A 2x2 matrix built
    for a Bernal stack would assemble, diagonalise and plot perfectly
    happily; it would simply not be the physics of the stack it claims to
    describe.
    """
    s = canonical(stacking)
    if supports_model(s, model):
        return model
    raise ValueError(
        f"model {model!r} is not defined for {s} (Bernal) stacking. The "
        f"two-band models project onto the two low-energy chain ends "
        f"(A1, BN), which exist only for ABC: a Bernal stack has one "
        f"non-dimer site per layer, so its low-energy subspace is "
        f"n_layers-dimensional, not 2. Use 'full' or 'full_minimal'.")


# ------------------------------------------------ Bernal block structure
def bernal_blocks(n_layers: int) -> tuple[tuple[float, ...], bool]:
    """``(lambdas, has_monolayer)`` for the exact minimal-model decomposition.

    ``lambdas[m-1] = 2 cos(m pi/(N+1))`` for ``m = 1..floor(N/2)``: each is a
    bilayer-like block whose effective interlayer coupling is
    ``lambdas[m-1] * gamma1``.  ``has_monolayer`` is True for odd ``N``.

    Exact only for gamma0 and gamma1 at ``dU = 0``, where the stack is
    mirror-symmetric about its middle.  ``N = 1`` returns ``((), True)`` and
    ``N = 2`` returns ``((1.0,), False)``.
    """
    n = int(n_layers)
    if n < 1:
        raise ValueError(f"n_layers must be at least 1, got {n_layers}")
    lam = tuple(2.0 * math.cos(m * math.pi / (n + 1))
                for m in range(1, n // 2 + 1))
    return lam, bool(n % 2)


def densest_block_coupling(n_layers: int) -> float:
    """**Largest** ``lambda_m`` of the Bernal decomposition; 0.0 for a monolayer.

    This is the block that sets how large a Landau basis a given energy
    window needs -- see :func:`landau.suggest_n_ll`.

    It is the largest, not the smallest, and getting that backwards
    undersizes the basis badly.  A bilayer block with interlayer coupling
    ``g = lambda_m gamma1`` has effective mass ``g/(2 v^2)`` and levels
    ``E_n ~ omega^2 n / g``.  **Bigger ``g`` means a heavier band, closer
    level spacing, and more levels inside a fixed window** -- so the
    strongest-coupled block is the binding one.  ``lambda_1 =
    2 cos(pi/(N+1))`` is the largest, approaching 2 as N grows.

    Measured consequence of getting it wrong: with ``min`` here,
    `scripts/calibrate_truncation.py` left 28 levels unmatched between basis
    sizes at ABA N = 4 and 60 at N = 6, because the suggested basis was far
    too small and genuine levels were still moving.
    """
    lam, _ = bernal_blocks(n_layers)
    return max(lam) if lam else 0.0
