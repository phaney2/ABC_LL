"""Landau-level Hamiltonians for multilayer graphene, ABC or ABAB, at
several levels of approximation, plus a solver.

The number of layers and the stacking order are both free parameters,
carried on ``ABCParams`` as ``n_layers`` (default 3) and ``stacking``
(default ``"ABC"``).  Everything below -- matrix size, bandwidth, basis-size
heuristic, layer bookkeeping, truncation caps -- derives from them.

The ``two_band_*`` models exist for ABC only; the builders raise under
Bernal stacking rather than return a 2x2 matrix for a stack whose
low-energy subspace is ``N``-dimensional.  See :mod:`abc_ll.stacking`.

Ladder-operator conventions
---------------------------
With ``B`` along +z and electron charge -e, the kinetic momentum is
``pi_vec = p_vec + e A_vec`` and ``[pi_x, pi_y] = -i hbar e B``.  Defining

    a    = (l_B / (sqrt(2) hbar)) (pi_x - i pi_y)
    a^dg = (l_B / (sqrt(2) hbar)) (pi_x + i pi_y)

gives ``[a, a^dg] = 1``.  With the valley-resolved combination
``pi = xi pi_x + i pi_y`` this means

    xi = +1 (K) :   v*pi = +omega a^dg ,   v*pi^dg = +omega a
    xi = -1 (K'):   v*pi = -omega a    ,   v*pi^dg = -omega a^dg

with ``omega = sqrt(2) hbar v / l_B``.  Sanity check: monolayer graphene
``H = v(xi pi_x sx + pi_y sy)`` then has levels ``+-omega sqrt(n)``, which is
the textbook ``+-v sqrt(2 hbar e B n)``.

Everything is assembled as an explicit matrix in a truncated oscillator basis
``|0>, ..., |n_ll-1>``.  That is brute force, but it costs nothing (the
matrices are banded) and it removes all the per-sublattice Landau-index
bookkeeping that makes these calculations error-prone once gamma2/gamma3/gamma4
-- which shift the index by different amounts -- are switched on.

Truncation
----------
``a a^dg`` is wrong in its last entry in a truncated basis, so eigenstates with
weight near ``n = n_ll`` are spurious.  :func:`solve_levels` discards any state
with more than ``tail_tol`` of its weight in the top ``tail_frac`` of Landau
indices, and :func:`converged_levels` repeats the calculation with a larger
basis to confirm stability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eig_banded

from . import models, stacking
from .models import DENSE_MODELS, MODELS, layer_of, n_bands
from .params import ABCParams, layer_potentials, stack_couplings
from .stacking import require_model

__all__ = [
    "MODELS", "DENSE_MODELS", "ladder", "pi_matrices", "h_full", "h_chiral",
    "h_two_band", "h_two_band_folded", "build", "Levels", "solve_levels",
    "solve_levels_vals", "solve_auto", "converged_levels", "suggest_n_ll",
    "spectrum_vs", "n_bands", "layer_of",
]


# ------------------------------------------------------------------ ladder
def ladder(n_ll: int) -> np.ndarray:
    """Annihilation operator ``a`` on the truncated basis |0..n_ll-1>."""
    return np.diag(np.sqrt(np.arange(1, n_ll)), 1)


def pi_matrices(n_ll: int, valley: int, omega: float):
    """Return ``(v*pi, v*pi^dagger)`` as real matrices in eV."""
    a = ladder(n_ll)
    vpi = omega * a.T if valley > 0 else -omega * a
    return vpi, vpi.T


# ------------------------------------------------------- model Hamiltonians
def h_chiral(B, du, p: ABCParams, n_ll=256, valley=1):
    """The textbook chiral two-band model on the chain ends ``(A1, BN)``.

    A pure ``N``-chiral band touching plus a rigid ``+-du/2`` layer splitting,

        H = [[ -du/2 ,  (v pi^dg)^N / (-gamma1)^(N-1) ],
             [  h.c. ,  +du/2                         ]]

    At ``N = 1`` this is monolayer graphene, at ``N = 2`` the textbook
    quadratic bilayer, at ``N = 3`` the cubic trilayer touching.  In a
    truncated oscillator basis ``(a^dg)^N`` has exactly ``N`` zero modes,
    which is where the ``4N``-fold zero-mode multiplet (N orbital x 2 spin
    x 2 valley) comes from.

    Rhombohedral only.  A Bernal stack also has ``N`` zero modes, but they
    come from ``floor(N/2)`` bilayer blocks plus a monolayer one -- not from
    a single ``N``-chiral touching -- and there is no 2x2 model for it.
    """
    require_model(p.stacking, "two_band_minimal")
    omega = float(p.omega(B))
    vpi, vpid = pi_matrices(n_ll, valley, omega)
    eye = np.eye(n_ll)
    u = layer_potentials(du, p.n_layers)

    x = vpid
    for _ in range(p.n_layers - 1):
        x = x @ vpid
    x = x / (-p.gamma1) ** (p.n_layers - 1)

    return np.block([[u[0] * eye, x], [x.conj().T, u[-1] * eye]])


def h_two_band(B, du, p: ABCParams, n_ll=256, valley=1, minimal=False):
    """Effective two-band ``(A1, BN)`` Hamiltonian in the Landau-level basis.

    ``minimal=True`` dispatches to :func:`h_chiral`.  ``minimal=False`` adds
    the corrections of the same order as the features of interest below
    ~20 meV -- see :mod:`abc_ll.twoband`, which holds the formulas so the
    zero-field and finite-field versions cannot disagree.

    **Do not use this in a field.**  Every correction is a term in a series
    in ``(|v pi|/gamma1)^2``, and ``|v pi|^2 -> omega^2 n`` grows without
    bound with the Landau index, so the truncation diverges from the exact
    answer at high index.  ``'2band'`` maps to ``two_band_minimal``
    everywhere in the pipeline for exactly this reason.  Use
    :func:`h_two_band_folded` for an honest two-band model in a field.
    """
    if minimal:
        return h_chiral(B, du, p, n_ll, valley)

    require_model(p.stacking, "two_band")

    import operator

    from .twoband import extended_two_band

    omega = float(p.omega(B))
    vpi, vpid = pi_matrices(n_ll, valley, omega)
    eye = np.eye(n_ll)
    h11, h22, x = extended_two_band(vpi=vpi, vpid=vpid, eye=eye, du=du, p=p,
                                    matmul=operator.matmul)
    return np.block([[h11, x], [x.conj().T, h22]])


def h_full(B, du, p: ABCParams, n_ll=256, valley=1, minimal=False):
    """Full ``2N x 2N`` Hamiltonian in basis ``(A1, B1, A2, B2, ..., AN, BN)``.

    ``minimal=True`` keeps only gamma0 and gamma1 (useful as a controlled
    check that the two-band projection is doing what it should).

    The matrix elements come from :func:`params.stack_couplings`, which
    `bands.h_full_k` reads as well.
    """
    p_ = p.minimal() if minimal else p
    omega = float(p.omega(B))
    vpi, vpid = pi_matrices(n_ll, valley, omega)
    ops = {"I": np.eye(n_ll), "pi": vpi, "pid": vpid}

    ns = p.n_sites
    h = np.zeros((ns * n_ll, ns * n_ll))
    for i, j, kind, c in stack_couplings(p_, du):
        block = c * ops[kind]
        h[i * n_ll:(i + 1) * n_ll, j * n_ll:(j + 1) * n_ll] = block
        if i != j:
            h[j * n_ll:(j + 1) * n_ll, i * n_ll:(i + 1) * n_ll] = block.conj().T
    return h


def h_two_band_folded(B, du, p: ABCParams, n_ll=256, valley=1, minimal=False,
                      e_fold=0.0):
    """Exact Loewdin folding of the full model onto the ``(A1, BN)`` subspace.

    ``H_eff(E) = H_LL + H_LH (E - H_HH)^{-1} H_HL``, evaluated at ``E = e_fold``
    (default: charge neutrality).  This is exact for states at ``e_fold`` and
    is the honest "two-band model" in a magnetic field: unlike the analytic
    models above it is derived *after* minimal substitution, so it carries all
    the ladder-operator commutators that the B=0 Schrieffer-Wolff expansion
    silently drops.

    Comparing ``two_band`` against this isolates the error of the ``pi ->
    ladder`` substitution; comparing this against ``full`` isolates the
    error of restricting to two bands at all.

    Rhombohedral only: ``(A1, BN)`` is the whole low-energy subspace for ABC
    and only two of its ``N`` members for Bernal.
    """
    require_model(p.stacking, "two_band_folded")
    h = h_full(B, du, p, n_ll=n_ll, valley=valley, minimal=minimal)
    n = n_ll
    ns = p.n_sites
    lo = np.r_[0:n, (ns - 1) * n:ns * n]    # A1, BN -- the chain ends
    hi = np.r_[n:(ns - 1) * n]              # every dimer site in between
    h_ll = h[np.ix_(lo, lo)]
    h_lh = h[np.ix_(lo, hi)]
    h_hh = h[np.ix_(hi, hi)]
    g = np.linalg.solve(e_fold * np.eye(hi.size) - h_hh, h_lh.conj().T)
    h_eff = h_ll + h_lh @ g
    return 0.5 * (h_eff + h_eff.conj().T)   # symmetrise away round-off


_BUILDER = {
    "two_band_minimal": lambda B, du, p, n, xi: h_chiral(B, du, p, n, xi),
    "two_band": lambda B, du, p, n, xi: h_two_band(B, du, p, n, xi, False),
    "two_band_folded": lambda B, du, p, n, xi: h_two_band_folded(
        B, du, p, n, xi, False),
    "two_band_folded_minimal": lambda B, du, p, n, xi: h_two_band_folded(
        B, du, p, n, xi, True),
    "full_minimal": lambda B, du, p, n, xi: h_full(B, du, p, n, xi, True),
    "full": lambda B, du, p, n, xi: h_full(B, du, p, n, xi, False),
}


def build(model: str, B, du, p: ABCParams, n_ll=256, valley=1):
    """Dispatch to the requested model's Landau-level Hamiltonian."""
    return _BUILDER[models.require_for(model, p)](B, du, p, n_ll, valley)


# ------------------------------------------------------------------ solver
def _to_ll_major(h: np.ndarray, nb: int) -> np.ndarray:
    """Reorder a sublattice-major matrix to Landau-index-major.

    In sublattice-major order the index is ``s*n_ll + n``; we want ``n*nb + s``
    so that the ladder couplings (which change ``n`` by a few) sit near the
    diagonal and the matrix becomes banded.
    """
    n_ll = h.shape[0] // nb
    perm = (np.arange(nb * n_ll).reshape(nb, n_ll).T).ravel()
    return h[np.ix_(perm, perm)]


def _banded_upper(h: np.ndarray, bw: int) -> np.ndarray:
    """Pack the upper triangle of a banded matrix into scipy's ``ab`` form."""
    n = h.shape[0]
    ab = np.zeros((bw + 1, n), dtype=h.dtype)
    for k in range(bw + 1):
        ab[bw - k, k:] = np.diag(h, k)
    return ab


def _bandwidth(model: str, nb: int, n_layers: int) -> int:
    """Max |Delta n| coupling in the model, converted to a matrix bandwidth.

    Full model: only ``I``, ``a`` and ``a^dg`` appear, so ``|Delta n| <= 1``,
    independent of the layer count -- the matrix gets taller but not wider in
    Landau index.  Two-band: the chiral term is ``(a^dg)^N``, so
    ``|Delta n| <= N`` and the band *does* widen with the layer count.
    """
    dn = 1 if models.is_full(model) else int(n_layers)
    return dn * nb + (nb - 1)


@dataclass
class Levels:
    """Landau levels for one (B, du, valley) point."""

    energy: np.ndarray          # eV, sorted
    B: float
    du: float
    valley: int
    model: str
    n_ll: int
    n_layers: int = 3
    stacking: str = "ABC"       # "ABC" (rhombohedral) or "ABA" (Bernal)
    n_dropped: int = 0          # states rejected as truncation artefacts
    #: ``(n_levels, n_layers)`` fraction of each level's weight on each
    #: layer, bottom first.  Rows sum to 1.  ``None`` unless the solve
    #: requested it.
    layer_weight: np.ndarray | None = None

    def __len__(self):
        return self.energy.size

    @property
    def top_weight(self):
        """Fraction of each level residing on the top layer."""
        if self.layer_weight is None:
            raise ValueError("solve with layers=True to get layer weights")
        return self.layer_weight[:, models.top_layer(self.n_layers)]


def _layer_weights(vecs: np.ndarray, model: str, n_ll: int,
                   n_layers: int) -> np.ndarray:
    """Per-level weight on each layer, from LL-major eigenvectors.

    ``vecs`` is ``(nb*n_ll, n_levels)`` indexed as ``n*nb + s``, so reshaping
    to ``(n_ll, nb, n_levels)`` and summing |.|^2 over the Landau index gives
    the weight per sublattice, which then groups into layers.  Returns
    ``(n_levels, n_layers)``.
    """
    nb = n_bands(model, n_layers)
    w = np.abs(vecs.reshape(n_ll, nb, -1)) ** 2
    per_sub = w.sum(axis=0)                       # (nb, n_levels)
    out = np.zeros((n_layers, per_sub.shape[1]))
    for s, layer in enumerate(layer_of(model, n_layers)):
        out[layer] += per_sub[s]
    return (out / out.sum(axis=0, keepdims=True)).T   # (n_levels, n_layers)


def _as_range(window, e_range):
    """Normalise ``window`` / ``e_range`` into an ``(lo, hi)`` pair."""
    if e_range is not None:
        lo, hi = float(e_range[0]), float(e_range[1])
        if hi <= lo:
            raise ValueError(f"e_range must be increasing, got {e_range}")
        return lo, hi
    return -float(window), float(window)


def solve_levels_vals(
    model: str,
    B: float,
    du: float,
    p: ABCParams,
    n_ll: int = 256,
    valley: int = 1,
    window: float = 0.3,
    e_range=None,
) -> np.ndarray:
    """Landau-level energies only -- no eigenvectors, no truncation filter.

    Roughly 20x faster than :func:`solve_levels`, because the eigenvector step
    of the banded solver dominates.  It carries no truncation check of its
    own, so it is only safe behind :func:`solve_auto`, which compares two
    basis sizes instead.
    """
    model = models.require_for(model, p)
    nb = n_bands(model, p.n_layers)
    lo, hi = _as_range(window, e_range)
    h = build(model, B, du, p, n_ll=n_ll, valley=valley)
    h = _to_ll_major(h, nb)
    if model in DENSE_MODELS:
        vals = np.linalg.eigvalsh(h)
        return np.sort(vals[(vals >= lo) & (vals <= hi)])
    ab = _banded_upper(h, _bandwidth(model, nb, p.n_layers))
    return np.sort(eig_banded(ab, lower=False, select="v",
                              select_range=(lo, hi), eigvals_only=True))


def solve_levels(
    model: str,
    B: float,
    du: float,
    p: ABCParams,
    n_ll: int = 256,
    valley: int = 1,
    window: float = 0.3,
    tail_frac: float = 0.15,
    tail_tol: float = 1e-6,
    e_range=None,
    layers: bool = False,
) -> Levels:
    """Landau levels inside the energy window for one (B, du, valley).

    Uses a banded eigensolver on the Landau-index-major reordering, selecting
    only the energy window of interest, then filters out states contaminated by
    the basis truncation.  Computes eigenvectors, so it is ~20x more expensive
    than :func:`solve_levels_vals`.
    """
    model = models.require_for(model, p)
    nb = n_bands(model, p.n_layers)
    lo, hi = _as_range(window, e_range)
    h = build(model, B, du, p, n_ll=n_ll, valley=valley)
    h = _to_ll_major(h, nb)

    if model in DENSE_MODELS:
        vals, vecs = np.linalg.eigh(h)
        sel = (vals >= lo) & (vals <= hi)
        vals, vecs = vals[sel], vecs[:, sel]
    else:
        bw = _bandwidth(model, nb, p.n_layers)
        ab = _banded_upper(h, bw)
        vals, vecs = eig_banded(
            ab, lower=False, select="v", select_range=(lo, hi)
        )

    # weight in the top tail of Landau indices -> truncation artefact
    n_tail = max(1, int(round(tail_frac * n_ll)))
    tail_start = (n_ll - n_tail) * nb
    tail_weight = np.sum(np.abs(vecs[tail_start:, :]) ** 2, axis=0)
    keep = tail_weight <= tail_tol

    vals, vecs = vals[keep], vecs[:, keep]
    order = np.argsort(vals)
    lw = (_layer_weights(vecs[:, order], model, n_ll, p.n_layers)
          if layers else None)

    return Levels(
        energy=vals[order],
        B=float(B),
        du=float(du),
        valley=int(valley),
        model=model,
        n_ll=n_ll,
        n_layers=p.n_layers,
        stacking=p.stacking,
        n_dropped=int(np.sum(~keep)),
        layer_weight=lw,
    )


def suggest_n_ll(model: str, B: float, p: ABCParams, window: float = 0.3,
                 safety: float = 6.0, n_min: int = 96, n_max: int = 4096) -> int:
    """Heuristic *starting* basis size; always refine with :func:`solve_auto`.

    Chiral branch:  ``E_n ~ omega^N n^{N/2} / gamma1^{N-1}``, so
    ``n ~ (window gamma1^{N-1} / omega^N)^{2/N}``.  Full model: the highest
    relevant branch is Dirac-like, ``E_n ~ omega sqrt(n)``, so
    ``n ~ (window / omega)^2``.  Both are evaluated and the larger wins,
    because which one binds depends on B, on the window and on N.

    At ``N = 3`` the chiral estimate is the familiar ``(window gamma1^2 /
    omega^3)^{2/3}``.  It grows quickly with N -- the band flattens as
    ``k^N``, so a fixed energy window holds many more levels -- which is the
    main reason a six-layer solve costs more than a trilayer one.

    The safety factor is deliberately large.  The pure-chiral estimate badly
    undercounts the true number of levels once gamma2 is on: at N = 3 it
    splits the cubic touching into three Dirac cones with a small velocity,
    and the closely spaced levels around them can easily double or triple the
    level count inside a given window.

    **Bernal branch.**  A Bernal stack has no ``k^N`` flattening: it is
    ``floor(N/2)`` *quadratic* bilayer blocks plus, for odd N, a Dirac one.
    A block with interlayer coupling ``g = lam * gamma1`` has levels
    ``E_n ~ omega^2 n / g``, so the block that puts the most levels inside
    the window is the **most strongly** coupled one,
    ``lam_max = 2 cos(pi/(N+1))``
    (:func:`abc_ll.stacking.densest_block_coupling`) -- heavier band, closer
    spacing.  Hence ``n ~ window lam_max gamma1 / omega^2``, taken against
    the Dirac estimate for the remote bands and, at odd N, the monolayer
    block.

    Using ``lam_min`` here instead was a real bug, caught by
    `scripts/calibrate_truncation.py`: it undersized the basis so badly that
    28 levels at N = 4 and 60 at N = 6 were still moving between basis
    sizes.

    The ABC branch is reached by exactly the same arithmetic as before, so
    the basis sizes `tests/test_regression_n3.py` pins do not move.
    """
    n_layers = p.n_layers
    omega = float(p.omega(B))
    n_dirac = (window / omega) ** 2
    if p.stacking == "ABA":
        lam_max = stacking.densest_block_coupling(n_layers)
        n_block = window * lam_max * p.gamma1 / omega ** 2
        n = safety * max(n_block, n_dirac)
    else:
        n_chiral = (window * p.gamma1 ** (n_layers - 1)
                    / omega ** n_layers) ** (2.0 / n_layers)
        n = safety * max(n_chiral, n_dirac)
    return int(np.clip(np.ceil(n), n_min, n_max))


#: Truncation artefacts, as a function of the layer count and the stacking.
#:
#: Cutting the ladder leaves the dimer chain with dangling links, which
#: produce a few spurious SSH-like states near E = 0.  The count is a
#: property of the chain, so it grows with the number of layers: at N = 3 it
#: was measured at 3 per valley for the ABC full model, and the caps below
#: were 6 and 8.  Both are ``per_layer * N + slack``, calibrated by
#: `scripts/calibrate_truncation.py` and pinned by
#: `tests/test_multilayer.py::test_truncation_caps_are_calibrated`.
#:
#: A Bernal chain has the same length but a different topology -- the bond
#: alternates slot, so the dangling link at each end sits on the other
#: sublattice -- so the counts were measured separately rather than assumed
#: to carry over.  They came out **the same**: exactly N per valley at
#: N = 1, 2, 3, 4, 6 for both ``full`` and ``full_minimal``, so the ABC caps
#: are reused.  `scripts/calibrate_truncation.py` sweeps both stackings and
#: its docstring records the measurement; the dicts below are keyed by
#: stacking anyway, so a future divergence has somewhere to go.
#:
#: Getting these wrong is the most dangerous single failure mode in the
#: package: too low and `solve_auto` raises on a perfectly good solve, too
#: high and spurious levels reach the DOS as horizontal stripes that look
#: like physics.  So they are measured, not guessed.
_DROP_PER_LAYER = {"ABC": 2, "ABA": 2}
_ARTIFACT_PER_LAYER = {"ABC": 2, "ABA": 2}
_ARTIFACT_SLACK = {"ABC": 2, "ABA": 2}


def drop_floor(n_layers: int, stack: str = "ABC") -> int:
    """A converged solve still rejects this many genuine edge states.

    More than this means the basis is too small.  ``6`` at ``n_layers = 3``,
    which is what the trilayer code used.
    """
    return _DROP_PER_LAYER[stacking.canonical(stack)] * int(n_layers)


def artifact_cap(n_layers: int, stack: str = "ABC") -> int:
    """Unmatched levels the fast path tolerates as truncation artefacts.

    More than this means the basis is genuinely too small, not merely
    truncated.  ``8`` at ``n_layers = 3``.
    """
    s = stacking.canonical(stack)
    return _ARTIFACT_PER_LAYER[s] * int(n_layers) + _ARTIFACT_SLACK[s]

#: When the fast path sees *zero* unmatched levels, its artefact detector is
#: blind and it must hand over to the eigenvector path -- see `solve_auto`.
#:
#: Cutting the ladder always leaves dangling links, so a truncated solve
#: always carries a few spurious states.  In the full model gamma2
#: pushes them off zero and they drift by ~1e-4 eV between basis sizes, where
#: the matching catches them (genuine levels agree to ~1e-16).  But with
#: gamma2 off -- `full_minimal` -- or in the two-band models, where the
#: truncated ``a^N`` leaves states with no partner at all, the artefacts are
#: *exact* zero modes: pinned to E = 0 in every basis size and
#: indistinguishable from the genuine zero-mode multiplet by energy alone.
#: Finding none is therefore the signature of exactly that blindness, not of
#: a clean solve.
#:
#: That fallback catches total blindness but not *partial* blindness (one
#: artefact drifting while another stays pinned, which `full_minimal`
#: does at finite dU).  So the fast path is additionally restricted to the
#: models where `test_fast_solver_matches_eigenvector_solver` demonstrates
#: exact agreement -- which is the production model, the only one the DOS
#: maps use.  Everything else takes the eigenvector path, which is cheap for
#: a two-band model anyway (N times smaller in each dimension).
#:
#: Entries are ``(stacking, model)`` pairs, because the argument above is
#: about the dimer chain and the Bernal chain is a different chain.
#: `scripts/calibrate_truncation.py` measures whether the detector is blind
#: for each; membership here means it is not.
#:
#: **ABA is deliberately absent, and it is partial blindness that keeps it
#: out.**  `calibrate_truncation.py` reports the Bernal full model seeing
#: exactly N unmatched levels at every N >= 2, the same as ABC, so by that
#: test it looks safe.  It is not.  At N = 3, dU = 0 and every field tried,
#: the fast path returns one level more than the eigenvector path, and the
#: extra one sits at *exactly* ``-gamma2/2`` (+0.010000000 eV with the
#: default parameters): cutting the ladder leaves the vertically aligned
#: non-dimer pair A1-A3 dangling, and that pair's eigenvalue is pinned to
#: ``+-gamma2/2`` in every basis size, so matching across basis sizes can
#: never see it drift.  The eigenvector path rejects it correctly and
#: returns 36 levels from n_ll = 200 all the way to 1000.
#:
#: It shows up only at exactly dU = 0 (by dU = 2 meV the pair has moved and
#: the matching catches it) and only at N = 3 -- but dU = 0 is on every
#: exported grid, so it would put a spurious horizontal stripe straight
#: across the fan, which is the exact failure this whole mechanism exists to
#: prevent.  N = 4 and N = 6 were measured exact to 3e-16, but ABC
#: `full_minimal` is excluded for partial blindness on the same grounds and
#: ABA is treated the same way.  Re-admitting it is a decision to take
#: deliberately, with a measurement, not by assuming the ABC result carries
#: over.
#:
#: Cost of the exclusion is smaller than it looks: anything asking for layer
#: weights already forces ``fast=False``, and both production exporters do.
FAST_SAFE = frozenset({("ABC", "full")})


def _common(b, a, tol):
    """Elements of sorted ``b`` that have a partner in sorted ``a`` within ``tol``."""
    if a.size == 0 or b.size == 0:
        return np.empty(0)
    i = np.clip(np.searchsorted(a, b), 1, a.size - 1)
    near = np.minimum(np.abs(b - a[i - 1]), np.abs(b - a[i]))
    return b[near <= tol]


def solve_auto(
    model: str,
    B: float,
    du: float,
    p: ABCParams,
    valley: int = 1,
    window: float = 0.3,
    n_ll: int | None = None,
    max_doublings: int = 5,
    atol: float = 1e-9,
    strict: bool = True,
    verify: bool = False,
    e_range=None,
    fast: bool | None = None,
    match_tol: float = 1e-11,
    layers: bool = False,
) -> Levels:
    """Solve, growing the basis until no genuine levels are being discarded.

    This is the entry point to use for production runs.  Plain
    :func:`solve_levels` with a hand-picked ``n_ll`` can silently discard
    genuine levels as truncation artefacts, which shifts every branch index
    after them and corrupts anything built on top (filling, DOS, fan plots).

    The number of rejected states is the convergence signal: a converged solve
    rejects a small constant (:func:`drop_floor`, which scales with the layer
    count) of genuine edge states, whereas an undersized basis rejects tens.  ``verify=True`` additionally confirms
    the result against a doubled basis, which is ~10x more expensive and is
    meant for spot checks rather than production grids.

    Raises ``RuntimeError`` if convergence is not reached and ``strict``.
    """
    model = models.require_for(model, p)
    lo, hi = _as_range(window, e_range)
    w_size = max(abs(lo), abs(hi))
    n = n_ll if n_ll is not None else suggest_n_ll(model, B, p, w_size)
    cap = artifact_cap(p.n_layers, p.stacking)
    if fast is None:
        fast = (p.stacking, model) in FAST_SAFE
    if layers:
        # layer weights come from the eigenvectors, which the fast
        # eigenvalue-only path never forms
        fast = False

    if fast:
        # Two eigenvalue-only solves at different basis sizes, keeping only
        # the levels common to both.  Costs far less than one eigenvector
        # solve.
        #
        # The separation is enormous but `match_tol` still has to be chosen
        # with care.  Genuine levels agree to 0 or ~1e-16 eV (pure roundoff).
        # Artefacts typically move by ~1e-3 eV -- but not always: one that
        # lands near a flat valley-polarised zero mode is pinned by the same
        # mechanism as the real level and was measured drifting only 2e-9 eV.
        # So the tolerance sits at 1e-11: ~100x above worst-case roundoff for
        # a large basis, ~200x below the stickiest artefact observed.  At
        # 1e-7 that artefact survived and put a spurious horizontal stripe
        # across the DOS map.
        a = solve_levels_vals(model, B, du, p, n_ll=n, valley=valley,
                              e_range=(lo, hi))
        for _ in range(max_doublings):
            m = int(np.ceil(1.5 * n))
            b = solve_levels_vals(model, B, du, p, n_ll=m, valley=valley,
                                  e_range=(lo, hi))
            keep = _common(b, a, match_tol)
            n_art = len(b) - keep.size
            if n_art == 0:
                fast = False        # detector is blind here; hand over below
                break
            if n_art <= cap:
                return Levels(energy=keep, B=float(B), du=float(du),
                              valley=int(valley), model=model, n_ll=m,
                              n_layers=p.n_layers, stacking=p.stacking,
                              n_dropped=n_art)
            n, a = 2 * n, solve_levels_vals(model, B, du, p, n_ll=2 * n,
                                            valley=valley, e_range=(lo, hi))
        else:
            if strict:
                raise RuntimeError(
                    f"{model} at B={B} T, du={du} eV, valley={valley}: "
                    f"{n_art} levels still unmatched between basis sizes "
                    f"after {max_doublings} doublings (n_ll={n}); expected at "
                    f"most {cap} truncation artefacts ({p.stacking}, "
                    f"n_layers={p.n_layers}). Narrow the energy range or "
                    f"raise `max_doublings`.")
            return Levels(energy=keep, B=float(B), du=float(du),
                          valley=int(valley), model=model, n_ll=n,
                          n_layers=p.n_layers, stacking=p.stacking,
                          n_dropped=n_art)

    cur = solve_levels(model, B, du, p, n_ll=n, valley=valley,
                       e_range=(lo, hi), layers=layers)
    floor = drop_floor(p.n_layers, p.stacking)
    for _ in range(max_doublings):
        if cur.n_dropped <= floor:
            break
        n *= 2
        cur = solve_levels(model, B, du, p, n_ll=n, valley=valley,
                           e_range=(lo, hi), layers=layers)
    else:
        if strict:
            raise RuntimeError(
                f"{model} at B={B} T, du={du} eV, valley={valley}: basis not "
                f"converged after {max_doublings} doublings (n_ll={n}, "
                f"{cur.n_dropped} states rejected). Narrow `window` or raise "
                f"`max_doublings`.")

    if verify:
        # expensive: confirm the level set is unchanged in a doubled basis.
        chk = solve_levels(model, B, du, p, n_ll=2 * n, valley=valley,
                           e_range=(lo, hi), layers=False)
        if len(chk) != len(cur) or not np.allclose(chk.energy, cur.energy,
                                                   atol=atol):
            raise RuntimeError(
                f"{model} at B={B} T, du={du} eV, valley={valley}: level set "
                f"changed on doubling the basis ({len(cur)} -> {len(chk)} "
                f"levels). The drop-count heuristic missed this.")
    return cur


def converged_levels(
    model: str,
    B: float,
    du: float,
    p: ABCParams,
    valley: int = 1,
    window: float = 0.3,
    n_ll: int | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    max_doublings: int = 4,
    verbose: bool = False,
):
    """Solve, doubling the basis until the retained levels stop moving.

    Returns ``(Levels, max_abs_shift)``.
    """
    n = n_ll if n_ll is not None else suggest_n_ll(model, B, p, window)
    prev = solve_levels(model, B, du, p, n_ll=n, valley=valley, window=window)
    for _ in range(max_doublings):
        n *= 2
        cur = solve_levels(model, B, du, p, n_ll=n, valley=valley, window=window)
        m = min(len(prev), len(cur))
        if m == 0:
            return cur, 0.0
        shift = float(np.max(np.abs(cur.energy[:m] - prev.energy[:m])))
        same_count = len(prev) == len(cur)
        if verbose:
            print(f"  n_ll={n:5d}  n_levels={len(cur):4d}  max shift={shift:.3e}")
        if same_count and shift <= atol + rtol * max(1e-12, window):
            return cur, shift
        prev = cur
    return prev, shift


def spectrum_vs(
    model: str,
    p: ABCParams,
    B_values,
    du_values,
    valleys=(+1, -1),
    window: float = 0.3,
    n_ll=None,
):
    """Landau levels on a (B, du) grid.

    Returns a dict ``(iB, idu, valley) -> energy array``.  Basis size is chosen
    per B unless ``n_ll`` is given explicitly.
    """
    B_values = np.atleast_1d(B_values)
    du_values = np.atleast_1d(du_values)
    out = {}
    for ib, B in enumerate(B_values):
        n = n_ll if n_ll is not None else suggest_n_ll(model, B, p, window)
        for iu, du in enumerate(du_values):
            for xi in valleys:
                lv = solve_levels(model, B, du, p, n_ll=n, valley=xi, window=window)
                out[(ib, iu, xi)] = lv.energy
    return out
