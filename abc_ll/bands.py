"""Zero-field band structures for ABC (rhombohedral) multilayer graphene.

These exist mainly to validate the Landau-level code and to make the
two-band / full-model comparison quantitative: at B = 0 the ladder operators
collapse to the complex number ``v*pi = hbar v (xi k_x + i k_y)`` and both
models become small dense matrices that can be diagonalised on a dense k grid.

The matrix elements come from :func:`params.stack_couplings`, which
`landau` reads too -- so the zero-field and finite-field Hamiltonians cannot
drift apart.  The only difference is what ``v*pi`` is: a complex number here,
a ladder matrix there.
"""

from __future__ import annotations

import numpy as np

from . import models
from .params import ABCParams, layer_potentials, stack_couplings
from .stacking import require_model


def vpi_scalar(kx, ky, p: ABCParams, valley=1):
    """``v * pi`` in eV for ``pi = xi p_x + i p_y`` at zero field."""
    return p.hbar_v * (valley * np.asarray(kx) + 1j * np.asarray(ky))


def h_full_k(kx, ky, du, p: ABCParams, valley=1, minimal=False):
    """Zero-field ``2N x 2N`` Hamiltonian; mirrors :func:`landau.h_full`.

    ``minimal=True`` keeps only gamma0 and gamma1 (useful as a controlled
    check that the two-band projection is doing what it should).
    """
    p_ = p.minimal() if minimal else p
    vpi = vpi_scalar(kx, ky, p, valley)
    ops = {"I": np.ones_like(vpi), "pi": vpi, "pid": np.conj(vpi)}

    ns = p.n_sites
    h = np.zeros((ns, ns) + np.shape(vpi), dtype=complex)
    for i, j, kind, c in stack_couplings(p_, du):
        block = c * ops[kind]
        h[i, j] = block
        if i != j:
            h[j, i] = np.conj(block)
    return np.moveaxis(h, [0, 1], [-2, -1])


def h_chiral_k(kx, ky, du, p: ABCParams, valley=1):
    """Zero-field chiral two-band model; mirrors :func:`landau.h_chiral`.

    ``H = [[-du/2, (v pi^dg)^N / (-gamma1)^(N-1)], [h.c., +du/2]]`` on the
    two chain-end sites ``(A1, BN)``.  Rhombohedral only -- there are no two
    chain ends in a Bernal stack.
    """
    require_model(p.stacking, "two_band_minimal")
    vpid = np.conj(vpi_scalar(kx, ky, p, valley))
    u = layer_potentials(du, p.n_layers)
    x = vpid ** p.n_layers / (-p.gamma1) ** (p.n_layers - 1)
    h11 = np.full_like(x, u[0])
    h22 = np.full_like(x, u[-1])
    return np.moveaxis(np.array([[h11, x], [np.conj(x), h22]]),
                       [0, 1], [-2, -1])


def h_two_band_k(kx, ky, du, p: ABCParams, valley=1, minimal=False):
    """Zero-field extended two-band Hamiltonian; mirrors
    :func:`landau.h_two_band`.

    ``minimal=True`` falls through to the chiral model.
    """
    if minimal:
        return h_chiral_k(kx, ky, du, p, valley)

    require_model(p.stacking, "two_band")

    from .twoband import extended_two_band

    vpi = vpi_scalar(kx, ky, p, valley)
    ones = np.ones_like(vpi)
    h11, h22, x = extended_two_band(
        vpi=vpi, vpid=np.conj(vpi), eye=ones, du=du, p=p,
        matmul=lambda a, b: a * b)
    return np.moveaxis(np.array([[h11, x], [np.conj(x), h22]]),
                       [0, 1], [-2, -1])


def h_two_band_folded_k(kx, ky, du, p: ABCParams, valley=1, minimal=False,
                        e_fold=0.0):
    """Exact Loewdin folding of the full model onto ``(A1, BN)`` at B = 0.

    ``H_eff(E) = H_LL + H_LH (E - H_HH)^{-1} H_HL`` at ``E = e_fold``.  This
    is the reference the analytic two-band models in :mod:`twoband` are
    derived against and tested against: it is exact for states at ``e_fold``
    and needs no derivation at all.

    Rhombohedral only.  The subspace it folds onto is ``(A1, BN)``; the
    Bernal low-energy subspace is ``n_layers``-dimensional, so folding onto
    two sites there would throw away ``N - 2`` bands that live at the same
    energy as the two it keeps.
    """
    require_model(p.stacking, "two_band_folded")
    h = h_full_k(kx, ky, du, p, valley, minimal)
    ns = p.n_sites
    lo = np.array([0, ns - 1])
    hi = np.arange(1, ns - 1)
    h_ll = h[..., lo[:, None], lo[None, :]]
    h_lh = h[..., lo[:, None], hi[None, :]]
    h_hh = h[..., hi[:, None], hi[None, :]]
    eye = np.eye(hi.size)
    g = np.linalg.solve(e_fold * eye - h_hh,
                        np.conj(np.swapaxes(h_lh, -1, -2)))
    h_eff = h_ll + h_lh @ g
    return 0.5 * (h_eff + np.conj(np.swapaxes(h_eff, -1, -2)))


_K_BUILDER = {
    "two_band_minimal": lambda kx, ky, du, p, xi: h_chiral_k(kx, ky, du, p, xi),
    "two_band": lambda kx, ky, du, p, xi: h_two_band_k(kx, ky, du, p, xi, False),
    "two_band_folded": lambda kx, ky, du, p, xi: h_two_band_folded_k(
        kx, ky, du, p, xi, False),
    "two_band_folded_minimal": lambda kx, ky, du, p, xi: h_two_band_folded_k(
        kx, ky, du, p, xi, True),
    "full_minimal": lambda kx, ky, du, p, xi: h_full_k(kx, ky, du, p, xi, True),
    "full": lambda kx, ky, du, p, xi: h_full_k(kx, ky, du, p, xi, False),
}


def build_k(model: str, kx, ky, du, p: ABCParams, valley=1):
    """Dispatch to the requested model's zero-field Hamiltonian."""
    return _K_BUILDER[models.require_for(model, p)](kx, ky, du, p, valley)


def bands(model: str, kx, ky, du, p: ABCParams, valley=1):
    """Eigenvalues of the requested model on a (broadcast) k grid."""
    return np.linalg.eigvalsh(build_k(model, kx, ky, du, p, valley))


def low_energy_pair(model: str, kx, ky, du, p: ABCParams, valley=1):
    """The two bands straddling charge neutrality (the A1/BN-derived pair)."""
    e = bands(model, kx, ky, du, p, valley)
    nb = e.shape[-1]
    lo = nb // 2 - 1
    return e[..., lo], e[..., lo + 1]
