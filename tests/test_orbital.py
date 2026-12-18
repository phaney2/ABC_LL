"""Modern-theory orbital magnetization, valley by valley.

The quantity has no closed form at ABC, so every test here is either an exact
symmetry or an exactly known integer -- nothing is compared against a stored
number that was itself produced by this code.

*Symmetries.*  Time reversal forces ``M_K = -M_K'`` and inversion forces
``M_K(dU) = -M_K(-dU)``, both to machine precision.  They between them pin
every sign in the Kubo sum: a slipped sign on ``gamma3``/``gamma4``, a
mislabelled valley or a wrong conjugation breaks one or the other at once.

*The valley Chern number.*  With mu in the dU-induced gap, the integrated
Berry curvature of an N-layer chiral touching is the known half-integer
``-xi*N/2``.  That fixes the sign *and* the normalization of ``Omega``, which
is the one thing a symmetry cannot do -- both valleys could be wrong by the
same factor and the antisymmetry would still hold.

*The quantized gap slope.*  Inside a gap ``dM/dmu = g_spin*(e/hbar)*C/(2 pi)``
identically, because the self-rotation term is constant there.  This is the
only test that checks the *relative* normalization of the two terms of ``M``,
and it is exact rather than approximate.

*The two-band identity.*  For any 2x2 model the Kubo sums collapse to
``Lz = -(E_n - E_m)/2 * Oz``.  With ``Omega`` pinned by the Chern number, this
pins ``m``, and so the overall sign of ``M_PER_LZ``.

Grids are deliberately small -- the patch convergence of ``M`` is a property
of the physics, reported by `scripts/export_orbital.py`, not something to
re-measure on every test run.  The quantities tested here are either exact at
any grid (the symmetries, the slope) or converge fast (the Chern number).

Run with:  python3 -m pytest tests/test_orbital.py -q
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from abc_ll import dos, models, orbital  # noqa: E402
from abc_ll import semiclassical as sc  # noqa: E402
from abc_ll.params import DEFAULT  # noqa: E402

#: Small but adequate: the symmetries are exact at any grid and the Chern
#: number is within 0.2% here.  A full run takes about a second per call.
GRID = dict(kmax_ev=1.4, nk=200, eta=1e-3)

DU = 0.05


def _mu_axis(du, p, model="full", half=0.08, n=41):
    cnp = dos.cnp_energy(du, p, model=model)
    return cnp, cnp + np.linspace(-half, half, n)


# ------------------------------------------------------------- symmetries


@pytest.mark.parametrize("n_layers", [2, 3])
def test_time_reversal_antisymmetry(n_layers):
    """M_K(mu) = -M_K'(mu), exactly, at every mu."""
    p = DEFAULT.with_(n_layers=n_layers)
    du = DU * (n_layers - 1) / 2.0
    _, mu = _mu_axis(du, p)
    mk = orbital.magnetization(orbital.states("full", du, p, +1, **GRID), mu)[2]
    mkp = orbital.magnetization(orbital.states("full", du, p, -1, **GRID), mu)[2]
    assert np.abs(mk + mkp).max() < 1e-10 * np.abs(mk).max()


def test_inversion_symmetry():
    """M_K(mu; dU) = -M_K(mu; -dU), mu measured from each dU's own CNP.

    Rhombohedral stacking is centrosymmetric, so inversion maps K to K' and
    dU to -dU; composing that with time reversal returns the same valley with
    the field reversed.
    """
    p = DEFAULT
    cnp_p, mu_p = _mu_axis(DU, p)
    cnp_m = dos.cnp_energy(-DU, p, model="full")
    mu_m = cnp_m + (mu_p - cnp_p)
    mp = orbital.magnetization(orbital.states("full", DU, p, +1, **GRID), mu_p)[2]
    mm = orbital.magnetization(orbital.states("full", -DU, p, +1, **GRID), mu_m)[2]
    assert np.abs(mp + mm).max() < 1e-10 * np.abs(mp).max()


# ------------------------------------------------- normalization and sign


@pytest.mark.parametrize("n_layers", [2, 3, 4])
def test_gap_chern_number(n_layers):
    """Occupied-band Berry curvature in the gap is the half-integer -xi*N/2.

    This is what fixes the sign and the normalization of Omega.  The residual
    is a finite-patch effect: the curvature has a power-law tail, so a patch
    of hbar v k <= 1.4 eV leaves a few tenths of a percent outside.
    """
    p = DEFAULT.with_(n_layers=n_layers)
    du = DU * (n_layers - 1) / 2.0
    cnp = dos.cnp_energy(du, p, model="full")
    for valley in (+1, -1):
        c = orbital.chern(orbital.states("full", du, p, valley, **GRID),
                          [cnp])[0]
        assert c == pytest.approx(-valley * n_layers / 2.0, rel=0.01)


def test_gap_slope_is_quantized():
    """dM/dmu = g_spin*(e/hbar)*C/(2 pi) inside the gap, to 1e-9 relative.

    Exact, not approximate: in a gap the occupation does not change, so the
    self-rotation term is constant and the whole mu dependence comes from
    ``(e/hbar) mu * int f Omega`` with a constant integral.  Checks the
    relative normalization of the two terms of M.
    """
    p = DEFAULT
    cnp = dos.cnp_energy(DU, p, model="full")
    st = orbital.states("full", DU, p, +1, **GRID)
    mu = cnp + np.linspace(-0.010, 0.010, 21)        # well inside a ~40 meV gap
    m = orbital.magnetization(st, mu)[2]
    slope = np.gradient(m, mu)
    pred = 2 * orbital.E_OVER_HBAR * orbital.chern(st, [cnp])[0] / (2 * np.pi)
    assert slope.mean() == pytest.approx(pred, rel=1e-9)
    assert slope.std() < 1e-9 * abs(slope.mean())


def test_only_the_sum_of_the_two_terms_is_cutoff_independent():
    """`M_self` drifts with the k patch; `dM/dmu` in the gap does not.

    The `|d|` weight that makes each term separately log-divergent cancels
    identically between them, so the split into self-rotation and Berry
    parts is not an observable while the total is.  Asserted as a *contrast*
    -- one quantity must move and the other must not -- because a future
    change that made `M_self` look convergent would almost certainly have
    broken the physics rather than fixed anything.
    """
    p = DEFAULT
    du = 0.10
    v, c, gap = orbital.band_edges("full", du, p)
    assert gap > 0
    mu = 0.5 * (v + c) + np.array([-0.005, 0.0, 0.005])

    out = {}
    for kmax_ev in (0.9, 2.0):
        st = orbital.states("full", du, p, +1, kmax_ev=kmax_ev, nk=200,
                            eta=1e-4)
        ms, _, mt = orbital.magnetization(st, mu)
        out[kmax_ev] = (ms[1], np.gradient(mt, mu)[1],
                        orbital.chern(st, [mu[1]])[0])

    m_lo, s_lo, c_lo = out[0.9]
    m_hi, s_hi, c_hi = out[2.0]
    # the self-rotation term moves a lot ...
    assert abs(m_hi - m_lo) > 0.15 * abs(m_lo)
    # ... while the gap slope and the Chern number barely move at all
    assert s_hi == pytest.approx(s_lo, rel=5e-3)
    assert c_hi == pytest.approx(c_lo, rel=5e-3)
    # and the slope is the quantized one at both cutoffs
    for s, c in ((s_lo, c_lo), (s_hi, c_hi)):
        assert s == pytest.approx(
            2 * orbital.E_OVER_HBAR * c / (2 * np.pi), rel=1e-9)


def test_self_rotation_term_is_flat_in_the_gap():
    """The ``int f m_n`` term cannot move while no occupation changes."""
    p = DEFAULT
    cnp = dos.cnp_energy(DU, p, model="full")
    st = orbital.states("full", DU, p, +1, **GRID)
    ms = orbital.magnetization(st, cnp + np.linspace(-0.010, 0.010, 21))[0]
    assert np.ptp(ms) < 1e-12 * np.abs(ms).max()


def test_two_band_kubo_identity():
    """Lz = -(E_n - E_m)/2 * Oz, exactly, for a genuinely two-band model.

    With Omega fixed by :func:`test_gap_chern_number`, this fixes m, and so
    the sign of :data:`abc_ll.orbital.M_PER_LZ`.
    """
    p = models.params_for("two_band_minimal", DEFAULT)
    kx, ky, _ = sc.kmesh(0.3 / p.hbar_v, 80)
    E, Oz, Lz = sc.kubo("two_band_minimal", kx, ky, DU, p, valley=1, eta=1e-6)
    for n, sign in ((1, +1.0), (0, -1.0)):
        de = sign * (E[:, 1] - E[:, 0])
        assert np.abs(Lz[:, n] + 0.5 * de * Oz[:, n]).max() < \
            1e-10 * np.abs(Lz[:, n]).max()


# ------------------------------------------------------------- band edges


def test_band_edges_midpoint_is_the_neutrality_energy():
    """`band_edges` and `dos.cnp_energy` must agree by construction.

    They scan the same C3-symmetric polar grid, and neutrality is defined as
    the midpoint of (valence max, conduction min).  If these two ever drift
    apart, every filling derived from an orbital export is offset.
    """
    for n_layers, du in ((3, 0.05), (6, 0.02)):
        p = DEFAULT.with_(n_layers=n_layers)
        v, c, _ = orbital.band_edges("full", du, p)
        assert 0.5 * (v + c) == pytest.approx(
            dos.cnp_energy(du, p, model="full"), abs=1e-9)


@pytest.mark.parametrize("du,overlaps", [(0.005, True), (0.020, True),
                                         (0.050, False), (0.200, False)])
def test_six_layers_overlap_at_small_du(du, overlaps):
    """At N = 6 the valence Mexican hat is deep enough to close the gap.

    Six-layer ABC is a compensated **semimetal** below dU ~ 35 meV, not a
    gapped insulator: the hat sits at hbar v k ~ 0.26-0.28 eV and its maximum
    rises above the conduction minimum.  Measured here: the indirect gap is
    -12.7 meV at dU = 5 meV and -1.5 meV at dU = 20 meV, turning positive by
    dU = 50 meV.

    This is not true at N = 3 over the same range, so it is a genuine
    consequence of the layer count and not a restatement of the trilayer
    band-edge table in the README.  Pinned because every "gapped" statement
    about an orbital export -- quantized Chern number, quantized gap slope --
    is void here, and because it is easy to assume a displacement field
    always opens a gap.
    """
    p6 = DEFAULT.with_(n_layers=6)
    assert (orbital.band_edges("full", du, p6)[2] < 0) is overlaps
    # the trilayer is gapped everywhere in this range, for contrast
    assert orbital.band_edges("full", du, DEFAULT)[2] > 0


# ----------------------------------------------------------- known limits


def test_gapless_du_zero_gives_no_curvature():
    """At dU = 0 the grid sum sees nothing, and that is a documented limit.

    The chiral touching is gapless and its Berry curvature is a delta
    function at the touching point, so `enclosedBC` and every quantity built
    on it collapse to zero -- the same failure the semiclassical fan has (see
    the README).  Pinned here so that "M came out zero" is recognised as this
    known limit rather than investigated as a bug.
    """
    p = DEFAULT
    st = orbital.states("full", 0.0, p, +1, **GRID)
    assert abs(orbital.chern(st, [0.0])[0]) < 0.05


def test_density_is_zero_across_the_gap():
    """Carrier density measured from CNP stays at zero while mu is in a gap."""
    p = DEFAULT
    cnp = dos.cnp_energy(DU, p, model="full")
    st = orbital.states("full", DU, p, +1, **GRID)
    n = orbital.density(st, cnp + np.linspace(-0.010, 0.010, 21), e_cnp=cnp)
    assert np.abs(n).max() == 0.0


def test_sweep_reports_consistent_valley_contrast():
    """`sweep` puts the two valleys on one axis and dM = M_K - M_Kp = 2 M_K."""
    p = DEFAULT
    cnp, mu = _mu_axis(DU, p)
    s = orbital.sweep("full", DU, p, mu, e_cnp=cnp, **GRID)
    assert np.abs(s["dM"] - 2 * s["K"]["M"]).max() < \
        1e-10 * np.abs(s["dM"]).max()
    assert s["K"]["M_rel"][np.argmin(np.abs(mu - cnp))] == pytest.approx(0.0,
                                                                        abs=1e-30)
