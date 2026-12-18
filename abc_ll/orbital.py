"""Modern-theory orbital magnetization of multilayers, valley by valley.

This is a **zero-field** quantity.  It answers "how much orbital magnetic
moment does one valley carry when the chemical potential sits at mu", which is
a different question from anything the Landau-level side of this package
computes, and it needs no magnetic field to ask.

What is computed
----------------
The modern theory of orbital magnetization (Xiao, Chang & Niu,
Rev. Mod. Phys. 82, 1959 (2010), Eq. 3.8) gives, per valley, at T = 0::

    M(mu) = sum_n int d2k/(2 pi)^2  f_n(k) [ m_n(k) + (e/hbar)(mu - E_n(k)) Omega_n(k) ]

with ``f_n = theta(mu - E_n)``.  The two terms are physically distinct and are
returned separately:

* ``m_n(k)`` -- the **self-rotation** moment of the wavepacket.  Local in k.
* ``(e/hbar)(mu - E_n) Omega_n`` -- the **Berry-curvature / edge-current**
  term.  This is the one that carries most of the mu dependence, and it is the
  one the semiclassical engine's ``dL_dE`` does *not* contain, which is why
  that route could not be reused here.

.. warning::

   **Neither term is separately meaningful.**  They are returned apart
   because the split is useful for understanding, not because either is an
   observable.  For a particle-hole-symmetric two-band model
   ``m_v = -(e/hbar)|d| Omega_v`` and ``E_v = -|d|``, so the ``|d|`` weight
   cancels identically between them and the integrand collapses to
   ``(e/hbar) mu Omega_v``.  That weight is exactly what makes each term
   *log-divergent* on its own: ``int |d| Omega d2k`` diverges because ``|d|``
   grows while ``Omega`` falls as ``1/k^2`` times it.

   Measured at dU = 100 meV, mu mid-gap, patch half-width 0.9 -> 2.8 eV:
   ``M_self`` runs 0.771 -> 0.295 at N = 3 and 3.463 -> 1.755 at N = 6, with
   ``M_berry`` tracking it to 3-4 decimals the whole way, while ``dM/dmu``
   converges onto the exact ``-N/2`` to five decimals.  So ``M_self`` has no
   cutoff-independent value and **no layer-count scaling that survives a
   change of patch**.  Quote the total, or the gap slope; never one term.

Both ingredients already exist in :mod:`abc_ll.semiclassical`, which computes
``Oz`` (Berry curvature, m^2) and ``Lz`` (orbital moment, eV m^2) on a k patch
for each valley, by the Kubo sum-over-states.  This module does not recompute
them -- it adds the occupation integral on top, so there is exactly one place
in the package where a velocity matrix element is formed.

Sign and normalization
----------------------
``semiclassical.kubo`` returns, with ``den[n,m] = E_n - E_m`` and
``prod[n,m] = Im <n|dH/dkx|m><m|dH/dky|n>``::

    Oz_n = -2 sum_m prod/den^2          Lz_n = sum_m den*prod/den^2

``Oz_n`` is already the standard Berry curvature ``Omega_n``.  For the moment,
expanding ``|d_x u_n> = sum_{m!=n} |m><m|dH/dkx|n>/(E_n - E_m)`` in

    m_n = -i(e/2 hbar) [ <d_x u|(H - E_n)|d_y u> - <d_y u|(H - E_n)|d_x u> ]

gives ``m_n = -(e/hbar) sum_m prod/den``, that is

    **m_n = -(e/hbar) * Lz_n**

with ``e > 0`` the elementary charge (electron charge ``-e``), matching the
convention of the formula for ``M`` above.  :data:`M_PER_LZ` is that factor.

This sign is not asserted on the strength of the derivation alone.  It is
pinned numerically two ways, both in ``tests/test_orbital.py``:

1. For any two-band model the Kubo sums collapse to the exact identity
   ``Lz = -(E_n - E_m)/2 * Oz``, so ``m`` and ``Omega`` are rigidly locked and
   fixing one fixes the other.
2. ``Omega`` itself is fixed by the **valley Chern number**: integrated over
   the occupied low-energy band with mu in the gap, ``C = 2 pi * int d2k/(2
   pi)^2 Omega`` must come out at ``-xi * N/2`` for an N-layer chiral touching.
   That is a known half-integer, measured here, not assumed.

   That calibration is **rhombohedral, and it does not carry over to
   Bernal.**  The natural guess -- ``floor(N/2)`` bilayer-like blocks
   contributing one each, so ``|C| = N/2`` -- was measured and is wrong.
   Measured ``C_K`` at the CNP, full model, ``scripts/export_orbital.py``:

   =====  ==========  ===========  ================================
   N      guess       measured     note
   =====  ==========  ===========  ================================
   2      -1.0        -0.9994      agrees, but only because a Bernal
                                   bilayer *is* an ABC bilayer
   3      -1.5        -2.4655      eta-converges to -2.4899, i.e. -5/2
   4      -2.0        -0.0119      -> 0 as eta is reduced
   =====  ==========  ===========  ================================

   (``N = 3`` at dU = 200 meV, ``N = 4`` at dU = 150 meV, ``eta = 1e-3``
   eV unless stated.)  So do not predict a Bernal Chern number from the
   layer count; measure it.  The mechanism is **not established** -- see
   the open question in the project ``CLAUDE.md``.

   Two further Bernal facts, both measured, that the rhombohedral text
   above silently assumes away:

   * **Odd N has no inversion centre**, so the inversion check
     ``M_K(dU) = -M_K(-dU)`` does not hold and is skipped, not failed.
   * **The odd-N "ungapped Dirac block" is a minimal-model statement.**
     With ``gamma2``, ``gamma5`` and ``delta`` on, that block acquires a
     mass -- the antisymmetric non-dimer pair sits at ``-gamma2/2`` and
     the dimer pair at ``-gamma5/2 + delta``, which is a sublattice-
     asymmetric on-site splitting -- and :func:`band_edges` returns a
     small *positive*, mesh-converged gap: at N = 3, 1.53 / 2.20 / 3.61
     meV at dU = 50 / 100 / 200 meV, against 39.7 / 78.6 / 141.4 meV for
     ABC at the same N and dU.  Set ``gamma2 = gamma5 = delta = 0`` and
     the gap is exactly 0.0000 at every dU.  It can still go negative at
     larger odd N (N = 5: -4.12 meV at dU = 50, -1.45 at dU = 100,
     +0.42 at dU = 200), so check :func:`band_edges` rather than assuming
     either sign.

Units
-----
``M`` is a two-dimensional magnetization: magnetic moment per unit area, SI
unit **A** (= A m^2 / m^2).  :func:`to_mub_per_nm2` converts to the more
readable Bohr magnetons per square nanometre.

What is *not* well defined
--------------------------
The **absolute** value of ``M`` depends on the k patch, because every occupied
deep band contributes and a continuum k.p model has no Brillouin-zone boundary
to stop the integral.  Differences are the meaningful object, so
:func:`sweep` reports ``M(mu) - M(mu_cnp)`` as well as the raw value and
:func:`patch_convergence` measures how much each of them moves with the patch
size.  Read the convergence numbers before believing a y-axis.

By time reversal ``M_K(mu) = -M_K'(mu)`` exactly, at every dU, so the total
orbital magnetization of the sample vanishes and the physical content is the
**valley-contrasting** moment ``Delta M = M_K - M_K' = 2 M_K``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import semiclassical as sc
from .params import E_CHARGE, HBAR_EVS, ABCParams

#: Magnetic moment per unit of the Kubo ``Lz``:  ``m_n = M_PER_LZ * Lz_n``.
#: ``Lz`` is in eV m^2 and ``e/hbar`` in C/(eV s), so the product is A m^2.
M_PER_LZ = -E_CHARGE / HBAR_EVS

#: ``e/hbar`` in C/(eV s).  Multiplies the ``(mu - E) Omega`` term.
E_OVER_HBAR = E_CHARGE / HBAR_EVS

#: Bohr magneton, A m^2.
MU_B = 9.2740100783e-24


def to_mub_per_nm2(m_amp):
    """Convert a 2-D magnetization from A to Bohr magnetons per nm^2."""
    return np.asarray(m_amp, float) * 1e-18 / MU_B


# ------------------------------------------------------------- band edges


def band_edges(model, du, p: ABCParams, kmax=0.40, nk=1200, nth=121):
    """``(valence_max, conduction_min, gap)`` of the low-energy pair, eV.

    The grid defaults are **`dos.cnp_energy`'s, deliberately and exactly**:
    neutrality is defined as the midpoint of the pair returned here, so the
    two must be evaluated on one grid or every filling derived from an
    orbital export is offset against its own band edges.  Change them
    together; `test_band_edges_midpoint_is_the_neutrality_energy` pins it.

    ``gap`` is ``conduction_min - valence_max`` and is **negative when the
    bands overlap**, which is not a hypothetical: at six layers the valence
    Mexican hat is deep enough that small dU leaves the system a compensated
    semimetal rather than an insulator (gap < 0 up to dU ~ 35 meV at N = 6).

    Do **not** estimate the gap from the spacing of a sorted state list
    instead.  That finds the nearest state in energy over *all* bands and all
    k, so a deep band passing near neutrality anywhere in the patch collapses
    it to the grid's energy resolution and silently reports a gap of order
    1e-5 eV where there is none.
    """
    from . import bands as bandmod

    k = np.linspace(1e-7, kmax, nk) / p.hbar_v
    th = np.linspace(0.0, 2 * np.pi / 3, nth)        # C3 symmetric
    kx = np.outer(k, np.cos(th))
    ky = np.outer(k, np.sin(th))
    vmax, cmin = -np.inf, np.inf
    for xi in (+1, -1):
        lo, hi = bandmod.low_energy_pair(model, kx, ky, du, p, valley=xi)
        vmax = max(vmax, float(lo.max()))
        cmin = min(cmin, float(hi.min()))
    return vmax, cmin, cmin - vmax


# ------------------------------------------------------------------ states


@dataclass(frozen=True)
class ValleyStates:
    """Every single-particle state on one valley's k patch, sorted in energy.

    Built by :func:`states`.  The cumulative sums are what make a chemical
    potential sweep cheap and exact at T = 0: filling up to ``mu`` is a
    ``searchsorted`` and an array lookup, with no re-integration and no
    binning of the energy axis.

    All arrays are length ``Ns = Nk * nb`` and share one ascending ordering.

    Attributes
    ----------
    E : state energies, eV.
    cum_w : cumulative ``w``, where ``w = dk^2/(2 pi)^2`` is the k-space
        weight of one state, m^-2.  Gives the carrier density per valley per
        spin.
    cum_wL : cumulative ``w * Lz``, eV.
    cum_wO : cumulative ``w * Omega``, dimensionless.
    cum_wOE : cumulative ``w * Omega * E``, eV.
    """

    model: str
    du: float
    valley: int
    n_layers: int
    kmax_ev: float
    nk: int
    eta: float
    dk: float
    E: np.ndarray
    cum_w: np.ndarray
    cum_wL: np.ndarray
    cum_wO: np.ndarray
    cum_wOE: np.ndarray

    @property
    def n_states(self) -> int:
        return self.E.size


def states(model, du, p: ABCParams, valley=1, kmax_ev=0.40, nk=400,
           eta=1e-3) -> ValleyStates:
    """Berry curvature and orbital moment on a k patch, ready for a mu sweep.

    Parameters
    ----------
    model : model key, as everywhere else in the package.
    du : interlayer potential difference, eV.  Must be nonzero in practice --
        at ``du = 0`` the touching is gapless and its Berry curvature is a
        delta function that no grid sum can see (see the README), so every
        quantity here collapses to a meaningless zero.
    p : parameters, carrying ``n_layers``.
    valley : ``+1`` for K, ``-1`` for K'.
    kmax_ev : patch half-width as ``hbar*v*k`` in eV, the convention used by
        ``export_zerofield.py`` and ``semiclassical.band_structure``.
    nk : points per axis; the patch is ``nk x nk`` and isotropic.
    eta : level-repulsion cutoff in eV in the Kubo denominators.  Must be well
        below the gap; :func:`eta_convergence` measures the sensitivity.

    Returns
    -------
    :class:`ValleyStates` -- **all** bands of the model, not just the
    low-energy pair.  The occupied deep bands contribute to ``M`` and dropping
    them would be wrong.
    """
    kmax = kmax_ev / p.hbar_v
    kx, ky, dk = sc.kmesh(kmax, nk)
    E, Oz, Lz = sc.kubo(model, kx, ky, du, p, valley=valley, eta=eta)

    w = dk**2 / (2.0 * np.pi) ** 2          # m^-2 per state

    e_flat = E.ravel()
    o_flat = Oz.ravel()
    l_flat = Lz.ravel()

    order = np.argsort(e_flat, kind="stable")
    e_s = e_flat[order]
    o_s = o_flat[order]
    l_s = l_flat[order]

    return ValleyStates(
        model=model, du=float(du), valley=int(valley), n_layers=p.n_layers,
        kmax_ev=float(kmax_ev), nk=int(nk), eta=float(eta), dk=float(dk),
        E=e_s,
        cum_w=np.full(e_s.size, w).cumsum(),
        cum_wL=(w * l_s).cumsum(),
        cum_wO=(w * o_s).cumsum(),
        cum_wOE=(w * o_s * e_s).cumsum(),
    )


def _upto(st: ValleyStates, mu):
    """Index into the cumulative arrays for each mu: number of states below."""
    return np.searchsorted(st.E, np.atleast_1d(np.asarray(mu, float)),
                           side="right")


def _take(cum, idx):
    """``cum[idx-1]`` with ``idx == 0`` mapped to 0.0 (nothing occupied)."""
    out = np.where(idx > 0, cum[np.maximum(idx - 1, 0)], 0.0)
    return out


# ------------------------------------------------------------ observables


def magnetization(st: ValleyStates, mu, g_spin=2):
    """``(M_self, M_berry, M_total)`` in A, at each mu, for one valley.

    ``M_self`` is ``int f * m_n`` and ``M_berry`` is
    ``(e/hbar) int f (mu - E_n) Omega_n``.  Both include the spin factor
    ``g_spin``; the Hamiltonian is spinless and spin-orbit coupling is not in
    this model, so the two spin species are degenerate and simply double it.
    """
    mu = np.atleast_1d(np.asarray(mu, float))
    i = _upto(st, mu)
    m_self = g_spin * M_PER_LZ * _take(st.cum_wL, i)
    m_berry = g_spin * E_OVER_HBAR * (mu * _take(st.cum_wO, i)
                                      - _take(st.cum_wOE, i))
    return m_self, m_berry, m_self + m_berry


def berry_integral(st: ValleyStates, mu, g_spin=1):
    """``int d2k/(2 pi)^2 f Omega`` over occupied states, m^0 (dimensionless).

    With ``g_spin = 1`` this is the per-spin quantity whose ``2 pi`` multiple
    is the valley Chern number; :func:`chern` wraps that.
    """
    i = _upto(st, np.atleast_1d(np.asarray(mu, float)))
    return g_spin * _take(st.cum_wO, i)


def chern(st: ValleyStates, mu):
    """Valley Chern number of the occupied bands, per spin.

    ``C = 2 pi * int d2k/(2 pi)^2 Omega``.  With mu inside the dU-induced gap
    this must come out at ``-xi * N/2`` for an N-layer chiral touching -- a
    known half-integer (half, because a continuum valley is half a Dirac
    point's worth of curvature), and the sharpest available check that
    ``Omega`` is correctly signed and normalized.
    """
    return 2.0 * np.pi * berry_integral(st, mu, g_spin=1)


def density(st: ValleyStates, mu, e_cnp=0.0, g_spin=2):
    """Carrier density relative to charge neutrality, m^-2, for one valley.

    Counted as "states below mu minus states below the neutrality energy", so
    it is a *difference* and therefore insensitive to the patch size in a way
    the absolute state count is not.
    """
    mu = np.atleast_1d(np.asarray(mu, float))
    n_mu = _take(st.cum_w, _upto(st, mu))
    n_0 = _take(st.cum_w, _upto(st, np.atleast_1d(float(e_cnp))))
    return g_spin * (n_mu - n_0[0])


# --------------------------------------------------------------- the sweep


def sweep(model, du, p: ABCParams, mu, e_cnp=0.0, kmax_ev=0.40, nk=400,
          eta=1e-3, g_spin=2):
    """Both valleys at once, on a shared mu axis.

    Returns a dict keyed ``K`` and ``Kp``, each holding ``M_self``,
    ``M_berry``, ``M``, ``M_rel`` (``M`` measured from its value at
    ``e_cnp``), ``n_m2``, ``chern``, plus the shared ``mu``, the
    total density ``n_total_m2`` summed over both valleys, and the
    valley-contrasting moment ``dM = M_K - M_Kp``.

    ``M_rel`` is the one to plot.  The absolute ``M`` carries a
    patch-dependent constant; the difference does not.
    """
    mu = np.atleast_1d(np.asarray(mu, float))
    out = {"mu_eV": mu, "e_cnp_eV": float(e_cnp), "model": model,
           "dU_eV": float(du), "n_layers": p.n_layers, "kmax_ev": kmax_ev,
           "nk": nk, "eta_eV": eta, "g_spin": g_spin}

    for valley, tag in ((+1, "K"), (-1, "Kp")):
        st = states(model, du, p, valley, kmax_ev, nk, eta)
        ms, mb, mt = magnetization(st, mu, g_spin)
        m_cnp = magnetization(st, [e_cnp], g_spin)[2][0]
        out[tag] = {
            "M_self": ms, "M_berry": mb, "M": mt, "M_rel": mt - m_cnp,
            "n_m2": density(st, mu, e_cnp, g_spin),
            "chern": chern(st, mu),
            "states": st,
        }

    out["n_total_m2"] = out["K"]["n_m2"] + out["Kp"]["n_m2"]
    out["dM"] = out["K"]["M"] - out["Kp"]["M"]
    out["dM_rel"] = out["K"]["M_rel"] - out["Kp"]["M_rel"]
    return out


# ------------------------------------------------------------ convergence


def patch_convergence(model, du, p: ABCParams, mu, e_cnp=0.0,
                      kmax_list=(0.30, 0.40, 0.50), nk_list=(300, 400, 600),
                      eta=1e-3, g_spin=2, valley=1):
    """How much ``M`` and ``M_rel`` move with patch half-width and mesh.

    Returns a list of dicts, one per (kmax_ev, nk) pair, each carrying the
    maximum ``|M|`` and ``|M_rel|`` over the mu axis.  The point of separating
    them: ``M`` is expected to drift with ``kmax_ev`` (deep occupied bands in
    a cutoff-free continuum model) while ``M_rel`` should not.
    """
    mu = np.atleast_1d(np.asarray(mu, float))
    rows = []
    for kmax_ev in kmax_list:
        for nk in nk_list:
            st = states(model, du, p, valley, kmax_ev, nk, eta)
            _, _, mt = magnetization(st, mu, g_spin)
            m_cnp = magnetization(st, [e_cnp], g_spin)[2][0]
            rows.append({"kmax_ev": kmax_ev, "nk": nk,
                         "M_max": float(np.abs(mt).max()),
                         "M_rel_max": float(np.abs(mt - m_cnp).max()),
                         "M_rel": mt - m_cnp})
    return rows


def eta_convergence(model, du, p: ABCParams, mu, e_cnp=0.0,
                    eta_list=(4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4),
                    kmax_ev=0.40, nk=400, g_spin=2, valley=1):
    """Sensitivity of ``M_rel`` and the gap Chern number to the Kubo cutoff.

    ``eta`` regularizes degeneracies.  It must be far below the dU-induced
    gap or it smooths away exactly the curvature that carries the signal.
    """
    mu = np.atleast_1d(np.asarray(mu, float))
    rows = []
    for eta in eta_list:
        st = states(model, du, p, valley, kmax_ev, nk, eta)
        _, _, mt = magnetization(st, mu, g_spin)
        m_cnp = magnetization(st, [e_cnp], g_spin)[2][0]
        rows.append({"eta_eV": eta,
                     "M_rel_max": float(np.abs(mt - m_cnp).max()),
                     "chern_at_cnp": float(chern(st, [e_cnp])[0])})
    return rows
