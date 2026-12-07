"""The layer count as a free parameter.

Three kinds of test here.

*Exactness at small N.*  A one-layer rhombohedral "stack" is monolayer
graphene and a two-layer one is Bernal bilayer, and both have textbook
closed-form Landau levels.  The generic builders have to reproduce them to
machine precision, which is a far sharper check on the general construction
than anything available at N = 3 or 6.

*Structure at every N.*  Matrix size, bandwidth, hermiticity, zero-mode
count, layer-weight normalisation, inversion symmetry -- the things that
would quietly go wrong if an index were off by one.

*The caps.*  `landau.drop_floor` and `landau.artifact_cap` are empirical and
scale with N.  `scripts/calibrate_truncation.py` measures them; this pins
the measurement so a future change that makes the solver reject more states
fails here rather than in a DOS map six months later.

Trilayer numbers are *not* retested here -- `test_regression_n3.py` asserts
those bit for bit against a frozen baseline.

Run with:  python3 -m pytest tests/test_multilayer.py -q
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from abc_ll import bands, dos, landau, matio, models  # noqa: E402
from abc_ll.params import (DEFAULT, layer_potentials, site_labels,  # noqa: E402
                           stack_couplings)

#: Layer counts swept by the structural tests.  Six is the one that matters;
#: 1 and 2 are the exact checks; 4 catches off-by-ones that 3 and 6 (both
#: multiples of the stacking period) might not.
LAYERS = (1, 2, 3, 4, 6)


def P(n, minimal=False):
    p = DEFAULT.with_(n_layers=n)
    return p.minimal() if minimal else p


def _du(n, du):
    """``du``, or 0 for a monolayer, which has no interlayer potential."""
    return 0.0 if n == 1 else du


# ------------------------------------------------------- exact small cases
def test_monolayer_is_graphene():
    """N = 1 must give the textbook +-omega*sqrt(n) exactly.

    With one layer there is no gamma1, gamma2, gamma3 or gamma4 bond to
    build and no dimer site to carry delta, so the full model collapses to
    ``[[0, v pi^dg], [v pi, 0]]``.  Anything that leaks in -- a remote
    hopping emitted at the wrong layer index, a stray delta -- shows up here
    immediately.
    """
    p = P(1)
    B = 7.0
    lv = landau.solve_auto("full", B, 0.0, p, valley=+1, window=0.15)
    omega = float(p.omega(B))
    n = np.arange(0, 60)
    want = np.sort(np.concatenate([omega * np.sqrt(n), -omega * np.sqrt(n[1:])]))
    want = want[np.abs(want) <= 0.15]
    assert len(lv) == len(want), (len(lv), len(want))
    assert np.max(np.abs(lv.energy - want)) < 1e-15


def test_bilayer_chiral_is_textbook():
    """N = 2 chiral model: ``E = +-(omega^2/gamma1) sqrt(n(n-1))``.

    Two exact zero modes (n = 0 and n = 1) and a quadratic ladder above
    them.  This is the standard gapless bilayer result and it pins both the
    power ``(a^dg)^N`` and the prefactor ``1/(-gamma1)^(N-1)``.
    """
    p = P(2)
    B = 9.0
    lv = landau.solve_auto("two_band_minimal", B, 0.0, p, valley=+1,
                           window=0.12)
    omega = float(p.omega(B))
    n = np.arange(2, 80)
    e = omega**2 / p.gamma1 * np.sqrt(n * (n - 1))
    want = np.sort(np.concatenate([[0.0, 0.0], e, -e]))
    want = want[np.abs(want) <= 0.12]
    assert len(lv) == len(want), (len(lv), len(want))
    assert np.max(np.abs(lv.energy - want)) < 1e-14


# --------------------------------------------------------------- structure
@pytest.mark.parametrize("n", LAYERS)
def test_basis_and_couplings(n):
    p = P(n)
    assert p.n_sites == 2 * n
    assert site_labels(n)[0] == "A1"
    assert site_labels(n)[-1] == f"B{n}"
    assert models.n_bands("full", n) == 2 * n
    assert models.n_bands("two_band_minimal", n) == 2
    assert models.layer_of("full", n) == tuple(s // 2 for s in range(2 * n))
    assert models.layer_of("two_band_minimal", n) == (0, n - 1)

    cp = stack_couplings(p, _du(n, 0.1))
    # upper triangle only, and no element emitted twice -- a duplicate would
    # be silently overwritten by the builder rather than summed
    assert all(i <= j for i, j, _, _ in cp)
    assert len({(i, j) for i, j, _, _ in cp}) == len(cp)
    # one gamma2 bond per A(i)-B(i+2) pair
    n_g2 = sum(1 for i, j, k, c in cp if k == "I" and j == i + 5)
    assert n_g2 == max(0, n - 2), (n, n_g2)


@pytest.mark.parametrize("n", LAYERS)
def test_layer_potentials_are_even_and_traceless(n):
    du = _du(n, 0.2)
    u = layer_potentials(du, n)
    assert len(u) == n
    assert abs(u.sum()) < 1e-15
    if n > 1:
        assert np.allclose(np.diff(u), (u[1] - u[0]), atol=0, rtol=1e-15)
        assert u[-1] - u[0] == pytest.approx(du, rel=1e-15)


def test_monolayer_rejects_a_displacement_field():
    with pytest.raises(ValueError, match="monolayer"):
        layer_potentials(0.1, 1)


@pytest.mark.parametrize("n", LAYERS)
@pytest.mark.parametrize("model", ["full", "full_minimal",
                                   "two_band_minimal"])
def test_hermitian(n, model):
    p = models.params_for(model, P(n))
    h = landau.build(model, 5.0, _du(n, 0.07), p, n_ll=12, valley=-1)
    assert h.shape[0] == models.n_bands(model, n) * 12
    assert np.array_equal(h, h.conj().T)


@pytest.mark.parametrize("n", LAYERS)
@pytest.mark.parametrize("model", ["full", "full_minimal",
                                   "two_band_minimal"])
def test_bandwidth_bound_is_not_exceeded(n, model):
    """Nothing may live outside the band the solver packs.

    `solve_levels` hands `eig_banded` only ``_bandwidth`` diagonals.  If the
    true coupling reaches further, the extra elements are *dropped silently*
    and the eigenvalues are wrong with no warning at all -- so this checks
    the claim rather than trusting it.  It is the reason ``dn`` depends on
    the layer count for the chiral models: ``(a^dg)^N`` reaches N indices.
    """
    p = models.params_for(model, P(n))
    nb = models.n_bands(model, n)
    n_ll = 16
    h = landau.build(model, 6.0, _du(n, 0.05), p, n_ll=n_ll, valley=+1)
    h = landau._to_ll_major(h, nb)
    bw = landau._bandwidth(model, nb, n)
    outside = np.abs(np.triu(h, bw + 1))
    assert outside.max() == 0.0, (
        f"{model} N={n}: {int((outside > 0).sum())} elements beyond "
        f"bandwidth {bw}, largest {outside.max():.3e}")


@pytest.mark.parametrize("n", LAYERS)
def test_zero_mode_multiplet_is_n_fold(n):
    """``(a^dg)^N`` has exactly N zero modes, hence a 4N-fold multiplet.

    This is the whole basis of the filling sequence: the multiplet straddles
    neutrality, so the first gap is at ``nu = +-2N`` and the sequence runs
    ``+-(2N, 2N+4, ...)`` -- ``+-6,10,14`` for a trilayer, ``+-12,16,20``
    for six layers.  `matlab/abc_nu_lines.m` draws exactly that.
    """
    p = P(n)
    for valley in (+1, -1):
        lv = landau.solve_auto("two_band_minimal", 8.0, 0.0, p, valley=valley,
                               window=0.10)
        assert int(np.sum(np.abs(lv.energy) < 1e-13)) == n, lv.energy[:8]


@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_chiral_equals_folded_at_zero_displacement(n):
    """At dU = 0 the analytic chiral model and the exact folding agree.

    The folding is done after minimal substitution and the chiral model
    before it, so this says the ladder commutators the analytic model drops
    genuinely contribute nothing at dU = 0 -- at any layer count.
    """
    p = P(n, minimal=True)
    a = landau.solve_auto("two_band_minimal", 6.0, 0.0, p, valley=+1,
                          window=0.08)
    b = landau.solve_auto("two_band_folded_minimal", 6.0, 0.0, p, valley=+1,
                          window=0.08)
    m = min(len(a), len(b))
    assert m > 4
    assert np.max(np.abs(a.energy[:m] - b.energy[:m])) < 1e-12


@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_layer_weights_are_normalised_and_complete(n):
    p = P(n)
    e, w = dos.levels_and_layers("full", 8.0, _du(n, 0.08), p,
                                 e_range=(-0.06, 0.06))
    assert w.shape == (len(e), n), w.shape
    assert np.all(w >= -1e-12)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 6])
def test_inversion_symmetry(n):
    """``(B, dU, xi) -> (B, -dU, -xi)`` leaves the spectrum alone.

    The stack is inversion symmetric about its midplane and inversion swaps
    the valleys, so flipping the field direction and the valley together has
    to give back the same levels.  A layer index applied from the wrong end
    -- top where bottom was meant -- breaks this and almost nothing else.
    """
    p = P(n)
    du = 0.09
    for xi in (+1, -1):
        a = landau.solve_auto("full", 7.0, du, p, valley=xi, window=0.07)
        b = landau.solve_auto("full", 7.0, -du, p, valley=-xi, window=0.07)
        assert len(a) == len(b), (n, xi, len(a), len(b))
        assert np.max(np.abs(a.energy - b.energy)) < 1e-12


# -------------------------------------------------------------- the caps
@pytest.mark.parametrize("n", LAYERS)
def test_truncation_caps_are_calibrated(n):
    """Measured artefact counts must sit under the caps, with margin.

    `scripts/calibrate_truncation.py` measures exactly N rejected states per
    valley at every layer count tried, for every banded model.  The caps are
    ``2N`` and ``2N + 2``, so this also asserts the margin has not been
    eaten -- a cap that is merely *met* is one bad field away from raising
    on a good solve.
    """
    floor, cap = landau.drop_floor(n), landau.artifact_cap(n)
    assert floor == 2 * n and cap == 2 * n + 2
    p = P(n)
    for B in (1.5, 12.0):
        lv = landau.solve_auto("full", B, _du(n, 0.08), p, valley=+1,
                               window=0.10, layers=True)
        assert lv.n_dropped <= floor, (n, B, lv.n_dropped, floor)
        # margin: the measurement is N, the cap is 2N
        assert lv.n_dropped <= n + 1, (n, B, lv.n_dropped)


def test_fast_path_is_exact_at_six_layers():
    """The eigenvalue-only shortcut must still be exact at N = 6.

    `FAST_SAFE` whitelists the full model on trilayer evidence.  The
    artefact mechanism is a property of the dimer chain, so it has to be
    rechecked once the chain is twice as long -- if the fast path stopped
    agreeing here, the production DOS map would be quietly wrong.
    """
    p = P(6)
    for du in (0.0, 0.1):
        fast = landau.solve_auto("full", 8.0, du, p, valley=+1, window=0.08,
                                 fast=True)
        slow = landau.solve_auto("full", 8.0, du, p, valley=+1, window=0.08,
                                 fast=False)
        assert len(fast) == len(slow), (du, len(fast), len(slow))
        assert np.max(np.abs(fast.energy - slow.energy)) < 1e-12


# ----------------------------------------------------------------- gate
def test_gate_lever_arm_scales_as_one_over_n_minus_one():
    """Same dU over more interlayer gaps is a weaker field, so less density.

    Anchored at the trilayer, which must come out unchanged.
    """
    k3 = dos.moire_gate(n_layers=3).kappa
    for n in (2, 3, 4, 6, 10):
        k = dos.moire_gate(n_layers=n).kappa
        assert k == pytest.approx(k3 * 2.0 / (n - 1), rel=1e-14), n
    # a six-layer stack reaches 1.6 states/moire cell at dU = 200 meV
    g6 = dos.moire_gate(n_layers=6)
    assert g6.n_max * dos.moire_cell_area() == pytest.approx(1.6, rel=1e-12)


def test_monolayer_has_no_gate_axis():
    with pytest.raises(ValueError, match="at least two layers"):
        dos.moire_gate(n_layers=1)
    with pytest.raises(ValueError, match="at least two layers"):
        dos.backgate(n_layers=1)


def test_backgate_density_is_layer_independent():
    """n = C*V is set by the gate; nothing about the stack enters it."""
    ref = dos.BACKGATE_C * dos.BACKGATE_VMAX
    for n in (2, 3, 4, 6, 10):
        assert dos.backgate(n_layers=n).n_max == pytest.approx(ref, rel=1e-12)


def test_backgate_du_range_grows_with_thickness():
    """The same field across N-1 gaps is a proportionally larger dU.

    This is the one that matters for a six-layer run: using the trilayer's
    0.2 eV would cover 40% of the accessible range.
    """
    du3 = dos.backgate(n_layers=3).du_max
    assert du3 == pytest.approx(0.1991, abs=5e-4)
    for n in (2, 3, 4, 6, 10):
        du = dos.backgate(n_layers=n).du_max
        assert du == pytest.approx(du3 * (n - 1) / 2.0, rel=1e-12), n
    assert dos.backgate(n_layers=6).du_max == pytest.approx(0.4978, abs=5e-4)


def test_backgate_and_moire_gate_agree_at_the_trilayer():
    """Two independent calibrations -- moire counting and a capacitance.

    They share no inputs, so agreement is a real cross-check.  Pinned at 5%
    so that changing either one deliberately still trips this.
    """
    k_cap = dos.backgate(n_layers=3).kappa
    k_moire = dos.moire_gate(n_layers=3).kappa
    assert abs(k_cap - k_moire) / k_moire < 0.05


def test_backgate_screening_scales_the_lever_arm_only():
    """Screening raises kappa and lowers du_max; the density is untouched."""
    bare, scr = dos.backgate(n_layers=3), dos.backgate(n_layers=3, screening=3.5)
    assert scr.kappa == pytest.approx(3.5 * bare.kappa, rel=1e-12)
    assert scr.du_max == pytest.approx(bare.du_max / 3.5, rel=1e-12)
    assert scr.n_max == pytest.approx(bare.n_max, rel=1e-12)


def test_exporters_share_one_du_axis():
    """plot_abc_slider.m compares the two dU axes at 1e-9 and refuses to
    run if they differ, so the range must come from one place."""
    sys.path.insert(0, os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from _cli import gate_axis

    for n in (3, 6):
        gate, du_max, du_fine = gate_axis(n)
        assert du_max == pytest.approx(dos.backgate(n_layers=n).du_max, rel=1e-12)
        # the refined window tracks the range, so it spans the same
        # density at every layer count
        assert du_fine / du_max == pytest.approx(0.0714 / 0.1991, rel=1e-3)


# ------------------------------------------------------- the two-band model
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_layer_potential_series_is_exact(n):
    """``h11 = sum_m u[m] (|v pi|/gamma1)^(2m)``, to first order in u.

    This is the term the old trilayer code got wrong -- it carried the
    ``m = 1`` form when the trilayer's ``m = 1`` coefficient is zero and the
    real leading term is ``m = 2``.  Checked against the exact folding at a
    potential small enough that second order in u is negligible, out to
    ``|v pi|`` comparable with gamma1 so every term in the series is
    exercised, not just the first.
    """
    p = P(n, minimal=True)
    du = 1e-4                       # so O(u^2) sits at ~1e-8 relative
    ts = np.linspace(0.08, 0.34, 9)
    u = layer_potentials(du, n)

    got = []
    for t in ts:
        k = t / p.hbar_v
        hp = bands.h_two_band_folded_k(k, 0.0, du, p, 1, minimal=True)[0, 0]
        hm = bands.h_two_band_folded_k(k, 0.0, -du, p, 1, minimal=True)[0, 0]
        got.append(0.5 * (hp - hm).real)
    got = np.array(got)
    want = sum(u[m] * (ts / p.gamma1) ** (2 * m) for m in range(n))
    assert np.max(np.abs(got - want)) / np.max(np.abs(want)) < 1e-7


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_gamma2_contributes_one_path_per_bond(n):
    """The gamma2 off-diagonal term carries a factor ``N-2``.

    There are ``N-2`` vertically aligned ``A(i)-B(i+2)`` bonds and each adds
    one path to the ``A1-BN`` element.  At N = 3 that is the single
    ``gamma2/2`` the trilayer model has always carried.
    """
    p = P(n).with_(gamma3=0.0, gamma4=0.0, delta=0.0)
    q = n - 3
    th = 2 * np.pi * np.arange(32) / 32
    for t in (0.004, 0.012):
        k = t / p.hbar_v
        H = bands.h_two_band_folded_k(k * np.cos(th), k * np.sin(th), 0.0, p,
                                      1, minimal=False)
        c = np.fft.fft(H[..., 0, 1])[-q % 32] / 32
        want = (n - 2) * 0.5 * p.gamma2 * (-1.0 / p.gamma1) ** q * t**q
        assert c.real == pytest.approx(want, rel=2e-4), (n, t)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_extended_two_band_beats_the_chiral_model(n):
    """The corrections have to be an improvement at every layer count.

    They were read off the exact folding, so this is really asking whether
    they were read off correctly -- a term with the wrong sign or the wrong
    power makes the extended model *worse* than the bare chiral one, which
    is exactly what the old trilayer dU term did at large momentum.
    """
    p = P(n)
    th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    t = np.linspace(0.002, 0.05, 10)
    T, TH = np.meshgrid(t, th, indexing="ij")
    k = T / p.hbar_v
    kx, ky = k * np.cos(TH), k * np.sin(TH)

    ref = np.linalg.eigvalsh(
        bands.h_two_band_folded_k(kx, ky, 0.05, p, 1, False))
    ext = np.linalg.eigvalsh(bands.h_two_band_k(kx, ky, 0.05, p, 1, False))
    chi = np.linalg.eigvalsh(bands.h_chiral_k(kx, ky, 0.05, p, 1))
    scale = np.max(np.abs(ref))
    e_ext = np.max(np.abs(ext - ref)) / scale
    e_chi = np.max(np.abs(chi - ref)) / scale
    assert e_ext < 0.3 * e_chi, (n, e_ext, e_chi)
    assert e_ext < 1e-2, (n, e_ext)


def test_extended_two_band_rejects_a_monolayer():
    with pytest.raises(ValueError, match="at least two layers"):
        bands.h_two_band_k(0.0, 0.0, 0.0, P(1), 1, minimal=False)


# ------------------------------------------------------------------ export
def test_mat_export_carries_the_layer_count(tmp_path):
    """A reader must be able to tell how many layers a file describes.

    Array shapes alone do not say: a ``(nB, nU, nlev, 6)`` layer_weight
    could be six layers or a coincidence, and MATLAB silently accepts the
    wrong index either way.
    """
    from scipy.io import loadmat

    n = 6
    p = P(n)
    B = np.array([5.0])
    du = np.array([0.0, 0.08])
    gate = dos.moire_gate(n_layers=n)

    lv, lw = [], []
    for _ in B:
        row_e, row_w = [], []
        for u in du:
            e, w = dos.levels_and_layers("full", 5.0, float(u), p,
                                         e_range=(-0.03, 0.03))
            row_e.append(e)
            row_w.append(w)
        lv.append(row_e)
        lw.append(row_w)

    f = tmp_path / matio.data_name("levels", "full", n)
    assert f.name == "levels_full_6L.mat"
    matio.save_levels(str(f), B, du, lv, lw, p, "full", gate=gate)

    m = loadmat(str(f))
    assert int(np.squeeze(m["n_layers"])) == n
    assert m["layer_weight"].shape[-1] == n
    assert int(np.squeeze(m["params"]["n_layers"][0, 0])) == n
    assert int(np.squeeze(m["params"]["n_sites"][0, 0])) == 2 * n
    # the readme has to say how the filling sequence is built, since the
    # trilayer answer is wrong here
    assert "4*n_layers" in str(m["readme"])


def test_export_rejects_a_wrong_width_layer_array():
    """A too-narrow layer axis must raise, not be written.

    This is a regression test for a bug that shipped: the DOS-map worker in
    `export_for_matlab.py` returned a fixed 5-tuple ``(mu, dos, dl[0],
    dl[1], dl[2])``, so a six-layer run wrote a three-layer
    ``dos_layer_m2_eV``.  Nothing complained -- the array had the right
    rank and dtype, `savemat` wrote it, and MATLAB would have indexed
    ``(..., 6)`` out of bounds or ``(..., 3)`` into a middle layer and
    labelled it "top".  The writer now checks the width against
    ``params.n_layers``.
    """
    p = P(6)
    gate = dos.moire_gate(n_layers=6)
    br = dos.Broadening()
    B, du = np.array([5.0]), np.array([0.0])
    zeros = np.zeros((1, 1))
    good = np.zeros((1, 1, 6))
    bad = np.zeros((1, 1, 3))

    with pytest.raises(ValueError, match="3 layers but params say n_layers=6"):
        matio.save_dos_map(os.devnull, B, du, zeros, zeros, bad, p, gate,
                           br, "full")
    # and the same data at the right width is accepted
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        matio.save_dos_map(os.path.join(d, "ok.mat"), B, du, zeros, zeros,
                           good, p, gate, br, "full")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
