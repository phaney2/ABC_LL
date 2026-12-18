"""Continuum-model parameters for multilayer graphene, ABC or ABAB.

Two things are free parameters, both carried on :class:`ABCParams`:

* the number of layers ``N`` (``n_layers``, default 3), and
* the **stacking order** (``stacking``, default ``"ABC"``).

Build a six-layer rhombohedral set with ``DEFAULT.with_(n_layers=6)`` and a
four-layer Bernal one with ``DEFAULT.with_(n_layers=4, stacking="ABA")``.

The class is still called ``ABCParams`` and the package ``abc_ll``: those
names are historical and now mean "the multilayer-graphene parameter set",
not "rhombohedral only".  Renaming them would touch every file and move no
physics, so it has not been done.

Conventions used throughout this package
----------------------------------------
* **Energies are in eV.**  Every term in the Hamiltonian is an energy, so we
  never carry a velocity in m/s.  The only place the Fermi velocity appears is
  the combination ``hbar*v = (sqrt(3)/2) * a * gamma0``  [eV m], which divided
  by the magnetic length gives the Landau-level energy scale.
* **Lengths are in metres**, densities in m^-2 (helpers convert to cm^-2).
* **Sublattice basis** is ``(A1, B1, A2, B2, ..., AN, BN)`` -- layer-major,
  A before B.  See :func:`site_labels`.
* **Rhombohedral (ABC) stacking**: each layer is displaced from the one below
  it by one bond vector, always in the same direction, so ``A(i+1)`` sits
  directly above ``B(i)``.  Hence the *dimer*
  pairs are ``(B1, A2), (B2, A3), ..., (B(N-1), AN)``, the low-energy sites
  are the two chain ends ``A1`` and ``BN``, and ``A(i)`` sits directly below
  ``B(i+2)`` -- those vertical pairs are the ones coupled by ``gamma2``.

  At ``N = 3`` the single gamma2 pair is ``A1-B3``, which is exactly the pair
  of low-energy sites, which is why gamma2 splits the cubic band touching
  into separate Dirac points at the ~10 meV scale.  **That is special to the
  trilayer.**  For ``N > 3``, gamma2 never directly connects ``A1`` to
  ``BN``, so it reaches the low-energy pair only at high order and the Dirac
  splitting is not the dominant low-energy structure any more.
* **Not modelled (ABC):** for ``N >= 4`` layer ``i+3`` sits directly above
  layer ``i`` (rhombohedral stacking has period 3), so ``A(i)/A(i+3)`` and
  ``B(i)/B(i+3)`` are genuinely vertically aligned -- the graphite gamma5-like
  couplings.  Standard rhombohedral continuum models drop them and so do we.
  That is why ``gamma5`` never enters an ABC calculation.
* **Bernal (ABAB) stacking**: the displacement *alternates*, so the dimer
  bond alternates with it -- ``B1-A2``, ``A2-B3``, ``B3-A4``, ...  Every
  layer therefore has exactly one dimer and one non-dimer site, and the
  low-energy subspace is ``N``-dimensional rather than 2-dimensional.  The
  stacking period is 2, so layers ``i`` and ``i+2`` are exactly aligned on
  *both* sublattices: the non-dimer pair carries ``gamma2/2`` and the dimer
  pair carries ``gamma5/2``.  See :func:`stack_couplings` for the full table
  and :mod:`abc_ll.stacking` for the site bookkeeping.
* **Valley** ``xi = +1`` is K, ``xi = -1`` is K'.  We define the momentum
  operator ``pi = xi * pi_x + i * pi_y`` with ``pi_vec = p_vec + e A_vec``.
* **Layer potentials** for a linear potential drop are evenly spaced and
  centred on zero -- see :func:`layer_potentials`.  At ``N = 3`` that is
  ``(-du/2, 0, +du/2)``, where ``du = uN - u1`` is the total interlayer
  potential difference (the quantity the user caps at 0.2 eV).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

# ---------------------------------------------------------------- constants
HBAR_EVS = 6.582119569e-16      # hbar  [eV s]
HBAR_SI = 1.054571817e-34       # hbar  [J s]
E_CHARGE = 1.602176634e-19      # e     [C]
H_PLANCK_SI = 6.62607015e-34    # h     [J s]
PHI0 = H_PLANCK_SI / E_CHARGE   # flux quantum h/e [Wb]
EPS0 = 8.8541878128e-12         # eps_0 [C/(V m)]

#: Interlayer spacing of graphite, metres.  An `N`-layer stack is `(N-1)`
#: of these thick, which is what turns a displacement field into a
#: potential difference -- see `dos.backgate`.
D_INTERLAYER = 6.71e-10

#: magnetic length at B = 1 T, in metres:  l_B = LB_1T / sqrt(B[T])
LB_1T = np.sqrt(HBAR_SI / E_CHARGE)     # 25.6556 nm

#: Landau-level degeneracy per unit area, per spin per valley, at B = 1 T
#: (n_phi = e B / h), in m^-2 T^-1.
NPHI_1T = E_CHARGE / H_PLANCK_SI        # 2.41799e14 m^-2 T^-1

M2_PER_CM2 = 1e4                        # multiply m^-2 by this -> ... no:
                                        # n[cm^-2] = n[m^-2] / 1e4


def to_cm2(n_m2):
    """Convert an areal density from m^-2 to cm^-2."""
    return np.asarray(n_m2) / 1e4


def to_m2(n_cm2):
    """Convert an areal density from cm^-2 to m^-2."""
    return np.asarray(n_cm2) * 1e4


@dataclass(frozen=True)
class ABCParams:
    """Slonczewski-Weiss-McClure hoppings (eV) plus the stack size.

    Defaults are the Koshino-McCann trilayer set, which is the one most
    commonly used for rhombohedral continuum calculations.  The hoppings are
    local -- intralayer, nearest-layer or next-nearest-layer -- so the same
    set is used unchanged at any ``n_layers``.

    Attributes
    ----------
    gamma0 : nearest-neighbour intralayer hopping.
    gamma1 : vertical dimer coupling, ``B(i)-A(i+1)``.
    gamma2 : coupling between the vertically aligned ``A(i)`` and ``B(i+2)``
             sites.  Enters the Hamiltonian as ``gamma2 / 2`` (standard SWMc
             convention).  Negative by convention.  At ``n_layers = 3`` this
             is the single pair ``A1-B3``, i.e. the two low-energy sites, and
             it sets the ~10 meV scale on which the cubic band touching
             splits into separate Dirac points; at larger ``n_layers`` it no
             longer connects the low-energy sites directly.
    gamma3 : skew interlayer coupling between the two *non-dimer* sites of a
             neighbouring layer pair, ``A(i)-B(i+1)``.  Trigonal warping.
    gamma4 : skew interlayer coupling ``A(i)-A(i+1)`` and ``B(i)-B(i+1)``.
             Breaks electron-hole symmetry.
    gamma5 : **ABAB only.**  Coupling between the vertically aligned *dimer*
             sites of layers ``i`` and ``i+2``, the partner of ``gamma2``
             (which couples the aligned *non-dimer* sites).  Enters as
             ``gamma5 / 2``, same SWMc convention as gamma2.  The default is
             the graphite value, 0.038 eV.  An ABC calculation never reads
             it: rhombohedral stacking has period 3, so its ``i``/``i+2``
             pairs are not the dimer-dimer ones and its ``i``/``i+3``
             alignments are dropped by convention (see the module
             docstring).  Changing it therefore cannot move any ABC number.
    delta  : on-site energy of the dimer sites.  For ABC that is every site
             except the two chain ends ``A1`` and ``BN``; for ABAB it is one
             site per layer -- ``B(i)`` in odd layers, ``A(i)`` in even ones.
             :func:`abc_ll.stacking.dimer_mask` is the single definition.
    a      : graphene lattice constant [m].
    d0     : interlayer spacing [m] (only used for electrostatics helpers).
    n_layers : number of graphene layers in the stack.  Not a
             hopping parameter, but it rides along here because every
             function in the package already threads an ``ABCParams`` through,
             which is what makes the layer count a free parameter rather than
             an argument on two dozen signatures.  ``n_layers = 1`` is
             monolayer graphene and ``n_layers = 2`` is Bernal bilayer; both
             fall out of the general builders and are used as exact checks.
    stacking : ``"ABC"`` (rhombohedral, the default) or ``"ABA"`` (Bernal).
             Rides along for the same reason ``n_layers`` does.  Aliases --
             ``"ABAB"``, ``"bernal"``, ``"rhombohedral"``, any case -- are
             accepted and canonicalised on construction, so ``p.stacking``
             is always one of the two canonical keys.  At ``n_layers <= 2``
             the two stackings *are* the same stack and the builders produce
             identical matrices; `tests/test_bernal.py` pins that.
    """

    gamma0: float = 3.16
    gamma1: float = 0.39
    gamma2: float = -0.020
    gamma3: float = 0.315
    gamma4: float = 0.044
    delta: float = 0.0366
    a: float = 0.246e-9
    d0: float = 0.335e-9
    n_layers: int = 3
    gamma5: float = 0.038
    stacking: str = "ABC"

    def __post_init__(self):
        if int(self.n_layers) != self.n_layers or self.n_layers < 1:
            raise ValueError(
                f"n_layers must be a positive integer, got {self.n_layers!r}")
        # Canonicalise in place, so `p.stacking` is always "ABC" or "ABA" and
        # every downstream comparison, cache key and filename has one
        # spelling to handle instead of eight.  `object.__setattr__` is the
        # supported way to do this on a frozen dataclass, and it keeps
        # `replace()` -- hence `with_()` -- safe.
        from .stacking import canonical as _canonical_stacking

        object.__setattr__(self, "stacking",
                           _canonical_stacking(self.stacking))

    # ---------------------------------------------------------- derived
    @property
    def n_sites(self) -> int:
        """Size of the full sublattice basis, ``2 * n_layers``."""
        return 2 * self.n_layers

    @property
    def hbar_v(self) -> float:
        """hbar * v_F  [eV m].  v = sqrt(3) a gamma0 / (2 hbar)."""
        return 0.5 * np.sqrt(3.0) * self.a * self.gamma0

    @property
    def v_ms(self) -> float:
        """Fermi velocity in m/s (diagnostic only)."""
        return self.hbar_v / HBAR_EVS

    @property
    def cell_area(self) -> float:
        """Graphene unit-cell area [m^2]  =  sqrt(3)/2 * a^2."""
        return 0.5 * np.sqrt(3.0) * self.a**2

    def omega(self, B):
        """Dirac Landau-level energy scale  sqrt(2) hbar v / l_B  [eV].

        This is the n=1 monolayer Landau level energy; ~36.9 meV * sqrt(B[T])
        for the default parameters.
        """
        return np.sqrt(2.0) * self.hbar_v * np.sqrt(np.asarray(B, float)) / LB_1T

    def chiral_coeff(self) -> float:
        """Coefficient of ``(hbar v k)^N`` in the chiral two-band model.

        ``1 / (-gamma1)^(N-1)``, in eV^(1-N).  The sign comes from N-th order
        perturbation theory along the dimer chain and is a gauge for the
        spectrum (a diagonal unitary removes it), but it is kept so the
        analytic model agrees entry-for-entry with the exact Loewdin folding.
        At ``N = 3`` this is ``+1/gamma1^2``; at ``N = 2`` it reproduces the
        textbook bilayer ``-(v pi^dg)^2 / gamma1``.
        """
        return 1.0 / (-self.gamma1) ** (self.n_layers - 1)

    def with_(self, **kw) -> "ABCParams":
        """Return a copy with some fields replaced."""
        return replace(self, **kw)

    def minimal(self) -> "ABCParams":
        """Copy with all remote hoppings and the dimer on-site shift switched off.

        ``gamma5`` goes too.  It is only read by the ABAB branch, but a
        "minimal" Bernal stack that still carried a dimer-dimer coupling
        would not decompose into the ``2 cos(m pi/(N+1)) gamma1`` blocks that
        `tests/test_bernal.py` checks against -- and would not be the
        gamma0/gamma1-only model the name promises.
        """
        return replace(self, gamma2=0.0, gamma3=0.0, gamma4=0.0, gamma5=0.0,
                       delta=0.0)


#: Alternative parameter set: graphite SWMc values used by Zhang, Jung, Fiete,
#: Niu & MacDonald, PRB 82, 035409 (2010) for ABC trilayer.
ZHANG2010 = ABCParams(
    gamma0=3.16,
    gamma1=0.502,
    gamma2=-0.0171,
    gamma3=-0.377,
    gamma4=-0.099,
    delta=-0.0014,
)

DEFAULT = ABCParams()


def layer_potentials(du: float, n_layers: int = 3) -> np.ndarray:
    """Linear potential drop across ``n_layers`` layers.

    Parameters
    ----------
    du : total interlayer potential difference ``uN - u1`` in eV.
    n_layers : number of layers.

    Returns
    -------
    Array of length ``n_layers``, evenly spaced from ``-du/2`` to ``+du/2``
    and therefore traceless.  Layer 0 is the bottom, layer ``n_layers - 1``
    the top.  At ``n_layers = 3`` this is ``(-du/2, 0, +du/2)``, matching the
    convention the rest of the package was built on.

    A monolayer has no interlayer potential to drop across, so ``n_layers =
    1`` is only valid at ``du = 0``; anything else raises rather than
    silently ignoring the field.
    """
    n = int(n_layers)
    if n == 1:
        if du != 0.0:
            raise ValueError(
                f"n_layers=1 is a monolayer and has no interlayer potential "
                f"difference, but du={du} eV was given")
        return np.zeros(1)
    return np.linspace(-0.5 * du, 0.5 * du, n)


#: Operator each coupling carries, in the notation of the module docstring.
#: ``"I"`` is the identity (an on-site energy or a momentum-independent
#: hopping), ``"pi"`` is ``v*pi`` and ``"pid"`` is ``v*pi^dagger``.
OPS = ("I", "pi", "pid")


def stack_couplings(p: "ABCParams", du: float):
    """Every nonzero matrix element of the stack, once each.

    Returns a list of ``(i, j, kind, coeff)`` with ``i <= j`` -- the upper
    triangle including the diagonal -- where ``i`` and ``j`` index the
    sublattice basis of :func:`site_labels` and the matrix element is
    ``coeff * <operator named by kind>``.  The caller supplies the operator:
    `bands` uses the complex scalar ``v*pi``, `landau` uses the ladder matrix.
    That is the point of this function -- the two builders cannot drift apart
    if they read the same list.

    Pass ``p.minimal()`` to switch off the remote hoppings; the entries are
    still emitted, with zero coefficients, so the assembled matrix is
    identical float for float to one built with the terms written out.

    Dispatches on ``p.stacking``.  The two branches are written out
    separately rather than unified: the ABC branch is pinned bit-for-bit by
    `tests/test_regression_n3.py` (``atol = 0``), so it must keep emitting
    the same entries in the same order, and a clever shared loop is exactly
    how that gets broken.  At ``n_layers <= 2`` the two branches must agree
    entry for entry, which `tests/test_bernal.py` checks.

    Which operator a term carries
    -----------------------------
    Write the three sublattice positions of the honeycomb as ``0``, ``tau``
    and ``2 tau``, where ``tau`` is the A-to-B bond vector.  A pair of sites
    whose in-plane offset is ``+tau`` carries ``v pi^dg``, a pair offset by
    ``-tau`` carries ``v pi``, and a vertically aligned pair (offset 0)
    carries a constant.  That one rule generates both tables below -- note
    that intralayer ``A(i) -> B(i)`` is ``+tau`` and indeed gets ``pi^dg``.
    A *reversed* layer pair negates every offset, which is why the Bernal
    even-``i`` block has ``pi`` and ``pi^dg`` swapped relative to ABC.
    """
    if p.stacking == "ABA":
        return _couplings_aba(p, du)
    return _couplings_abc(p, du)


def _couplings_abc(p: "ABCParams", du: float):
    """Rhombohedral (ABC): the dimer bond is always ``B(i)-A(i+1)``.

    The rules, for layers ``i = 1..N`` (``A(i)`` at basis index ``2(i-1)``,
    ``B(i)`` at ``2(i-1)+1``):

    ====================  =====================  ===========================
    element               value                  what it is
    ====================  =====================  ===========================
    ``A(i), A(i)``        ``u(i) + delta[i>1]``  on-site; chain ends have no
    ``B(i), B(i)``        ``u(i) + delta[i<N]``  dimer shift
    ``A(i), B(i)``        ``v pi^dg``            gamma0, intralayer
    ``B(i), A(i+1)``      ``gamma1``             the dimer bond
    ``A(i), A(i+1)``      ``-v4 pi^dg``          gamma4
    ``B(i), B(i+1)``      ``-v4 pi^dg``          gamma4
    ``A(i), B(i+1)``      ``v3 pi``              gamma3, trigonal warping
    ``A(i), B(i+2)``      ``gamma2 / 2``         the vertically aligned pair
    ====================  =====================  ===========================

    with ``v3 = (gamma3/gamma0) v`` and ``v4 = (gamma4/gamma0) v``.  At
    ``N = 3`` this reproduces the (A1,B1,A2,B2,A3,B3) matrix the package was
    originally written around, entry for entry.  ``gamma5`` does not appear:
    see the module docstring.
    """
    n = int(p.n_layers)
    u = layer_potentials(du, n)
    v3 = p.gamma3 / p.gamma0
    v4 = p.gamma4 / p.gamma0
    out = []
    for i in range(n):
        a, b = 2 * i, 2 * i + 1
        out.append((a, a, "I", u[i] + (p.delta if i > 0 else 0.0)))
        out.append((b, b, "I", u[i] + (p.delta if i < n - 1 else 0.0)))
        out.append((a, b, "pid", 1.0))
        if i + 1 < n:
            out.append((b, a + 2, "I", p.gamma1))
            out.append((a, a + 2, "pid", -v4))
            out.append((b, b + 2, "pid", -v4))
            out.append((a, b + 2, "pi", v3))
        if i + 2 < n:
            out.append((a, 2 * (i + 2) + 1, "I", 0.5 * p.gamma2))
    return out


def _couplings_aba(p: "ABCParams", du: float):
    """Bernal (ABAB): the dimer bond alternates slot with the layer parity.

    Layers ``i = 1..N``; in code ``i`` below is 0-based, so "odd layer" is
    ``i % 2 == 0``.  ``A(i)`` is at basis index ``2(i-1)``, ``B(i)`` at
    ``2(i-1)+1``.

    **Dimer sites** are ``B(i)`` in odd layers and ``A(i)`` in even layers --
    one per layer -- and they are the sites that carry ``delta``.  The single
    definition is :func:`abc_ll.stacking.dimer_mask`, which this function
    calls rather than re-deriving.

    ======================  ===================  ==========================
    element                 value                what it is
    ======================  ===================  ==========================
    ``A(i), A(i)``          ``u(i) + delta*d``   ``d`` = is-a-dimer-site
    ``B(i), B(i)``          ``u(i) + delta*d``
    ``A(i), B(i)``          ``v pi^dg``          gamma0, intralayer
    *forward pair, odd i -- identical to ABC*
    ``B(i), A(i+1)``        ``gamma1``           the dimer bond
    ``A(i), A(i+1)``        ``-v4 pi^dg``        gamma4
    ``B(i), B(i+1)``        ``-v4 pi^dg``        gamma4
    ``A(i), B(i+1)``        ``v3 pi``            gamma3
    *reversed pair, even i -- pi and pi^dg swap*
    ``A(i), B(i+1)``        ``gamma1``           the dimer bond moves slot
    ``A(i), A(i+1)``        ``-v4 pi``           gamma4
    ``B(i), B(i+1)``        ``-v4 pi``           gamma4
    ``B(i), A(i+1)``        ``v3 pi^dg``         gamma3
    *vertically aligned, period 2*
    ``A(i), A(i+2)``        ``gamma2/2`` odd i   non-dimer pair
                            ``gamma5/2`` even i  dimer pair
    ``B(i), B(i+2)``        ``gamma5/2`` odd i   dimer pair
                            ``gamma2/2`` even i  non-dimer pair
    ======================  ===================  ==========================

    Every entry above already has row index < column index, so the "upper
    triangle, once each" contract is unchanged.

    **Not modelled:** the skew ``i``/``i+2`` terms (``A(i)-B(i+2)`` and so
    on), which are linear in k and are dropped for the same reason ABC drops
    its ``i``/``i+3`` ones; and all ``i``/``i+4`` and beyond.
    """
    from .stacking import dimer_mask

    n = int(p.n_layers)
    u = layer_potentials(du, n)
    v3 = p.gamma3 / p.gamma0
    v4 = p.gamma4 / p.gamma0
    dimer = dimer_mask("ABA", n)
    g2, g5 = 0.5 * p.gamma2, 0.5 * p.gamma5
    out = []
    for i in range(n):
        a, b = 2 * i, 2 * i + 1
        forward = (i % 2 == 0)          # layer i+1 is displaced by +tau
        out.append((a, a, "I", u[i] + (p.delta if dimer[a] else 0.0)))
        out.append((b, b, "I", u[i] + (p.delta if dimer[b] else 0.0)))
        out.append((a, b, "pid", 1.0))
        if i + 1 < n:
            skew = "pid" if forward else "pi"        # the gamma4 operator
            anti = "pi" if forward else "pid"        # the gamma3 operator
            if forward:
                out.append((b, a + 2, "I", p.gamma1))
            else:
                out.append((a, b + 2, "I", p.gamma1))
            out.append((a, a + 2, skew, -v4))
            out.append((b, b + 2, skew, -v4))
            if forward:
                out.append((a, b + 2, anti, v3))
            else:
                out.append((b, a + 2, anti, v3))
        if i + 2 < n:
            # Both sublattices align across two layers.  The dimer-dimer
            # pair is gamma5, the non-dimer-non-dimer pair is gamma2; which
            # sublattice is which flips with the layer parity.
            out.append((a, a + 4, "I", g5 if dimer[a] else g2))
            out.append((b, b + 4, "I", g5 if dimer[b] else g2))
    return out


def site_labels(n_layers: int = 3) -> list[str]:
    """Sublattice basis labels, ``['A1', 'B1', 'A2', 'B2', ...]``.

    Layer-major with A before B, which is the ordering every Hamiltonian
    builder in the package uses.  Site index ``s`` belongs to layer
    ``s // 2`` and is sublattice A for even ``s``, B for odd.
    """
    return [f"{ab}{i+1}" for i in range(int(n_layers)) for ab in ("A", "B")]


def nphi(B):
    """Landau-level degeneracy per unit area per spin per valley [m^-2]."""
    return NPHI_1T * np.asarray(B, float)


def filling_factor(n_m2, B):
    """Landau filling factor nu = n h / (e B), counting *all* spin/valley flavours."""
    return np.asarray(n_m2, float) / nphi(B)
