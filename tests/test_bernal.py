"""ABAB (Bernal) stacking, checked against things that are exactly true.

The Bernal Hamiltonian is small and the places it can go wrong are not
obvious by inspection -- the dimer bond alternates slot, the skew gamma3 and
gamma4 terms swap ``pi <-> pi^dg`` on every second layer pair, and gamma2 and
gamma5 trade places with the parity of the layer index.  A sign error in any
of those gives a spectrum that looks entirely reasonable.

So nothing here is checked against a stored number.  Every assertion is
against a closed form or against an independent construction:

* ``N = 1`` and ``N = 2`` must be *identical* to ABC, because a monolayer and
  a Bernal bilayer are both stackings at once.  This is the strongest check
  in the file and it needs no theory at all.
* For ``N >= 3`` the minimal model at ``dU = 0`` must decompose exactly into
  bilayer blocks with ``gamma1 -> 2 cos(m pi/(N+1)) gamma1`` plus, for odd
  ``N``, a monolayer block.  The reference spectrum is built by calling the
  *same* builders at ``n_layers = 2`` and ``n_layers = 1`` with a modified
  gamma1, so a bug in the builder would have to break both ways identically
  to hide.
* The decomposition is a rotation of the layer index only, so it commutes
  with the oscillator truncation: it is exact in a finite Landau basis too,
  not just at B = 0.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from abc_ll import bands, landau, matio, stacking  # noqa: E402
from abc_ll.params import DEFAULT, stack_couplings  # noqa: E402

ABC = "ABC"
ABA = "ABA"


def P(n, stack=ABA, **kw):
    return DEFAULT.with_(n_layers=n, stacking=stack, **kw)


# ------------------------------------------------------------ vocabulary
@pytest.mark.parametrize("spelling,want", [
    ("ABC", "ABC"), ("abc", "ABC"), ("rhombohedral", "ABC"), ("rhomb", "ABC"),
    ("ABA", "ABA"), ("aba", "ABA"), ("ABAB", "ABA"), ("abab", "ABA"),
    ("bernal", "ABA"), ("Bernal", "ABA"), ("AB", "ABA"),
])
def test_stacking_spellings_resolve(spelling, want):
    assert stacking.canonical(spelling) == want


def test_unknown_stacking_raises():
    with pytest.raises(ValueError, match="unknown stacking"):
        stacking.canonical("ABCA")


def test_params_canonicalise_the_stacking():
    assert P(3, "bernal").stacking == "ABA"
    assert P(3, "abc").stacking == "ABC"


# --------------------------------------------------------------- dimers
def test_dimer_sites_abc_are_the_chain_interior():
    # N = 3: dimers are B1, A2, B2, A3 -- everything but the chain ends
    assert stacking.dimer_mask(ABC, 3) == (False, True, True, True, True,
                                           False)
    assert stacking.low_energy_sites(ABC, 3) == (0, 5)
    assert stacking.low_energy_sites(ABC, 6) == (0, 11)


def test_dimer_sites_aba_are_one_per_layer():
    # N = 3: dimers are B1, A2, B3 -- one per layer, alternating sublattice
    assert stacking.dimer_mask(ABA, 3) == (False, True, True, False, False,
                                           True)
    # low-energy sites are A1, B2, A3: n_layers of them, not two
    assert stacking.low_energy_sites(ABA, 3) == (0, 3, 4)
    assert len(stacking.low_energy_sites(ABA, 6)) == 6


@pytest.mark.parametrize("stack", [ABC, ABA])
def test_monolayer_has_no_dimer_sites(stack):
    assert stacking.dimer_mask(stack, 1) == (False, False)


# ------------------------------------------- N <= 2: the stackings agree
@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("du", [0.0, 0.08, -0.15])
def test_small_stacks_have_identical_couplings(n, du):
    """A monolayer is neither stacking and a Bernal bilayer is both.

    Entry for entry, in the same order -- not merely the same spectrum.
    """
    if n == 1 and du != 0.0:
        pytest.skip("a monolayer has no interlayer potential difference")
    assert stack_couplings(P(n, ABC), du) == stack_couplings(P(n, ABA), du)


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("model", ["full", "full_minimal"])
def test_small_stacks_have_identical_spectra(n, model):
    du = 0.0 if n == 1 else 0.07
    kx, ky = 0.9e9, -0.4e9
    for xi in (+1, -1):
        a = bands.bands(model, kx, ky, du, P(n, ABC), valley=xi)
        b = bands.bands(model, kx, ky, du, P(n, ABA), valley=xi)
        assert np.array_equal(a, b)
        ea = landau.solve_levels_vals(model, 7.0, du, P(n, ABC), n_ll=120,
                                      valley=xi, window=0.3)
        eb = landau.solve_levels_vals(model, 7.0, du, P(n, ABA), n_ll=120,
                                      valley=xi, window=0.3)
        assert np.array_equal(ea, eb)


def test_monolayer_landau_levels_are_the_textbook_ones():
    p = P(1, ABA)
    B = 9.0
    # solve_levels, not solve_levels_vals: the eigenvalue-only path carries
    # no truncation filter, so it returns the dangling-link artefact at
    # E = 0 alongside the genuine n = 0 level.
    e = landau.solve_levels("full_minimal", B, 0.0, p, n_ll=200,
                            valley=+1, window=0.25).energy
    omega = float(p.omega(B))
    want = np.sort(np.concatenate(
        [[0.0], omega * np.sqrt(np.arange(1, 60)),
         -omega * np.sqrt(np.arange(1, 60))]))
    want = want[np.abs(want) <= 0.25]
    assert len(e) == len(want), (len(e), len(want))
    assert np.allclose(e, want, atol=1e-12)


# ------------------------------------------------- the block decomposition
def _block_params(lam, p):
    """A bilayer carrying this block's effective interlayer coupling."""
    return p.with_(n_layers=2, gamma1=lam * p.gamma1)


def _block_spectrum_k(kx, ky, p, valley):
    """Reference B = 0 spectrum: the blocks, diagonalised one at a time."""
    lam, mono = stacking.bernal_blocks(p.n_layers)
    out = [bands.bands("full_minimal", kx, ky, 0.0, _block_params(x, p),
                       valley=valley) for x in lam]
    if mono:
        out.append(bands.bands("full_minimal", kx, ky, 0.0,
                               p.with_(n_layers=1), valley=valley))
    return np.sort(np.concatenate(out))


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
@pytest.mark.parametrize("valley", [+1, -1])
def test_bernal_decomposes_into_blocks_at_zero_field(n, valley):
    """Minimal model, dU = 0: the exact mirror-symmetric decomposition.

    ``floor(N/2)`` bilayer blocks with ``2 cos(m pi/(N+1)) gamma1``, plus a
    monolayer block for odd N.  At N = 3 the single bilayer block is the
    textbook ``sqrt(2) gamma1`` one.
    """
    p = P(n, ABA)
    for kx, ky in ((0.0, 0.0), (0.7e9, 0.0), (-0.3e9, 1.1e9)):
        got = np.sort(bands.bands("full_minimal", kx, ky, 0.0, p,
                                  valley=valley))
        want = _block_spectrum_k(kx, ky, p, valley)
        assert np.allclose(got, want, rtol=0, atol=1e-12), (
            n, valley, kx, ky, got - want)


def test_trilayer_bernal_block_is_sqrt2_gamma1():
    """Spelled out separately, because it is the one everybody knows."""
    lam, mono = stacking.bernal_blocks(3)
    assert mono is True
    assert np.isclose(lam[0], np.sqrt(2.0))


@pytest.mark.parametrize("n", [3, 4, 5, 6])
@pytest.mark.parametrize("valley", [+1, -1])
def test_bernal_decomposes_into_blocks_in_a_field(n, valley):
    """The same decomposition, in a truncated Landau basis.

    It survives truncation because it rotates the *layer* index only and so
    commutes with cutting the oscillator ladder.  Same ``n_ll`` on both
    sides, so the two truncations are the same truncation.
    """
    p = P(n, ABA)
    B, n_ll, w = 6.0, 160, 0.22
    lam, mono = stacking.bernal_blocks(n)
    ref = [landau.solve_levels_vals("full_minimal", B, 0.0,
                                    _block_params(x, p), n_ll=n_ll,
                                    valley=valley, window=w) for x in lam]
    if mono:
        ref.append(landau.solve_levels_vals(
            "full_minimal", B, 0.0, p.with_(n_layers=1), n_ll=n_ll,
            valley=valley, window=w))
    want = np.sort(np.concatenate(ref))
    got = landau.solve_levels_vals("full_minimal", B, 0.0, p, n_ll=n_ll,
                                   valley=valley, window=w)
    assert len(got) == len(want), (n, valley, len(got), len(want))
    assert np.allclose(got, want, rtol=0, atol=1e-11), np.abs(got - want).max()


@pytest.mark.parametrize("stack", [ABC, ABA])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_zero_mode_multiplet_is_n_fold(stack, n):
    """N zero modes per valley -- the same count for both stackings.

    ABC gets them from the ``(a^dg)^N`` chiral coupling.  Bernal gets them
    from ``floor(N/2)`` bilayer blocks contributing two each, plus one from
    the monolayer block when N is odd -- which also sums to N.  So the gap
    sequence ``nu = +-(2N, 2N+4, ...)`` that `matlab/abc_nu_lines.m` computes
    is unchanged by the stacking, and the two stackings are checked together
    here so that stays visible.

    ``solve_levels``, not ``solve_levels_vals``: the eigenvalue-only path has
    no truncation filter and returns a further N artefact zero modes, one
    dangling link per layer.  That is measured, not incidental -- it is the
    number `scripts/calibrate_truncation.py` reports and the caps are built
    on.
    """
    p = P(n, stack).minimal()
    for xi in (+1, -1):
        lv = landau.solve_levels("full_minimal", 8.0, 0.0, p, n_ll=200,
                                 valley=xi, e_range=(-1e-9, 1e-9))
        assert len(lv) == n, (stack, n, xi, len(lv), lv.energy)
        assert np.allclose(lv.energy, 0.0, atol=1e-12)
        # the artefacts are exactly one per layer, same as ABC
        assert lv.n_dropped == n, (stack, n, xi, lv.n_dropped)


# ---------------------------------------------------- structural checks
@pytest.mark.parametrize("stack", [ABC, ABA])
@pytest.mark.parametrize("n", [3, 4, 6])
def test_hamiltonian_is_hermitian(stack, n):
    p = P(n, stack)
    h = bands.build_k("full", 0.6e9, -0.9e9, 0.12, p, valley=+1)
    assert np.allclose(h, h.conj().T, atol=0)
    hl = landau.build("full", 5.0, 0.12, p, n_ll=40, valley=-1)
    assert np.allclose(hl, hl.T, atol=0)


def _valley_split(stack, n, du, B=7.0, n_ll=180, window=0.2):
    """max|E_K - E_K'| at fixed B, or ``inf`` if the counts differ."""
    p = P(n, stack)
    a = landau.solve_levels_vals("full", B, du, p, n_ll=n_ll, valley=+1,
                                 window=window)
    b = landau.solve_levels_vals("full", B, du, p, n_ll=n_ll, valley=-1,
                                 window=window)
    if len(a) != len(b):
        return np.inf
    return float(np.abs(a - b).max())


@pytest.mark.parametrize("stack,n", [(ABC, 2), (ABC, 3), (ABC, 4), (ABC, 5),
                                     (ABC, 6), (ABA, 2), (ABA, 4), (ABA, 6)])
def test_valleys_are_degenerate_when_the_stack_has_inversion(stack, n):
    """At dU = 0, inversion plus time reversal pins the two valleys together.

    An ABC stack has an inversion centre at every layer count.  A Bernal
    stack has one only at **even** N -- an ABA trilayer famously does not,
    and the test below measures the splitting that follows.  Inversion and
    time reversal together force ``E_K = E_K'`` at every field, so this is
    an exact statement and is checked at machine precision.

    It is also the sharpest available check on the alternating ``pi`` /
    ``pi^dg`` assignment in the Bernal gamma3 and gamma4 terms: getting one
    of them backwards breaks the symmetry at even N, where it must hold.
    """
    assert _valley_split(stack, n, 0.0) < 1e-13


@pytest.mark.parametrize("n", [3, 5])
def test_odd_bernal_stacks_split_the_valleys_at_zero_field_bias(n):
    """Odd-N Bernal has no inversion centre, so the valleys are inequivalent.

    Measured, not predicted: 8.9 meV at N = 3 and 12.1 meV at N = 5, at
    B = 7 T with the default parameters.  The assertion is only that the
    splitting is large compared with the 1e-13 eV that the even-N stacks
    give -- the point is the qualitative difference, which is real physics
    and not a bug to be chased.
    """
    assert _valley_split(ABA, n, 0.0) > 1e-3


@pytest.mark.parametrize("stack", [ABC, ABA])
@pytest.mark.parametrize("n", [3, 4, 6])
def test_a_displacement_field_splits_the_valleys(stack, n):
    """Finite dU breaks inversion for either stacking, so the valleys split.

    This is the valley-contrasting physics the whole package is about; a
    build in which it vanished would be broken.
    """
    assert _valley_split(stack, n, 0.11) > 1e-3


@pytest.mark.parametrize("n", [3, 4, 6])
def test_every_layer_has_exactly_one_dimer_site(n):
    """The structural statement the whole ABA branch rests on."""
    mask = stacking.dimer_mask(ABA, n)
    for i in range(n):
        assert sum(mask[2 * i:2 * i + 2]) == 1, (n, i, mask)


@pytest.mark.parametrize("n", [3, 4, 6])
def test_gamma1_bonds_match_the_dimer_mask(n):
    """Every gamma1 entry lands on two dimer sites, and they cover them all."""
    p = P(n, ABA)
    mask = stacking.dimer_mask(ABA, n)
    touched = set()
    for i, j, kind, c in stack_couplings(p, 0.0):
        if kind == "I" and c == p.gamma1:
            assert mask[i] and mask[j], (i, j)
            touched |= {i, j}
    assert touched == {s for s, d in enumerate(mask) if d}


@pytest.mark.parametrize("n", [3, 4, 6])
def test_delta_sits_on_the_dimer_sites(n):
    """The on-site shift must follow the dimer mask, not the ABC rule."""
    p = P(n, ABA)
    mask = stacking.dimer_mask(ABA, n)
    for i, j, kind, c in stack_couplings(p, 0.0):
        if i == j:
            assert np.isclose(c, p.delta if mask[i] else 0.0), (i, c)


def test_gamma5_only_appears_for_bernal():
    p3 = P(3, ABC)
    assert all(not np.isclose(c, 0.5 * p3.gamma5)
               for _, _, _, c in stack_couplings(p3, 0.0))
    p4 = P(4, ABA)
    g5 = [(i, j) for i, j, kind, c in stack_couplings(p4, 0.0)
          if kind == "I" and np.isclose(c, 0.5 * p4.gamma5)]
    # N = 4: dimer-dimer vertical pairs are B1-B3 and A2-A4
    assert g5 == [(1, 5), (2, 6)], g5


def test_minimal_switches_gamma5_off():
    assert P(4, ABA).minimal().gamma5 == 0.0


# --------------------------------------------- models that do not exist
@pytest.mark.parametrize("model", sorted(stacking.TWO_BAND_MODELS))
def test_two_band_models_are_rejected_for_bernal(model):
    p = P(4, ABA)
    with pytest.raises(ValueError, match="not defined for ABA"):
        bands.build_k(model, 0.5e9, 0.0, 0.1, p)
    with pytest.raises(ValueError, match="not defined for ABA"):
        landau.build(model, 5.0, 0.1, p, n_ll=40)


@pytest.mark.parametrize("model", ["full", "full_minimal"])
def test_full_models_are_accepted_for_bernal(model):
    stacking.require_model(ABA, model)


# ------------------------------------------------- the fast solver path
def test_bernal_is_not_on_the_fast_path():
    """ABA must take the eigenvector path, and the reason must stay visible.

    The fast path matches eigenvalues across two basis sizes and keeps the
    ones that agree.  At ABA N = 3 and dU = 0 that misses one artefact:
    cutting the ladder leaves the vertically aligned non-dimer pair A1-A3
    dangling, and its eigenvalue is pinned to exactly ``-gamma2/2`` in
    every basis size, so it never drifts and the matching never sees it.
    """
    assert ("ABA", "full") not in landau.FAST_SAFE
    p = P(3, ABA)
    fast = landau.solve_auto("full", 4.0, 0.0, p, valley=+1, window=0.12,
                             fast=True)
    ref = landau.solve_auto("full", 4.0, 0.0, p, valley=+1, window=0.12,
                            fast=False)
    assert len(fast) == len(ref) + 1, (len(fast), len(ref))
    extra = [e for e in fast.energy
             if np.min(np.abs(ref.energy - e)) > 1e-12]
    assert len(extra) == 1
    assert np.isclose(extra[0], -0.5 * p.gamma2, rtol=0, atol=1e-12), extra


def test_the_default_bernal_path_agrees_with_the_slow_one():
    """What `solve_auto` actually does by default must be the right answer.

    With ABA off `FAST_SAFE` the default is already the eigenvector path, so
    this is the guarantee that matters in production: it must agree with an
    explicit ``fast=False`` everywhere, including the N = 3, dU = 0 point
    the fast path gets wrong.
    """
    for n in (3, 4, 6):
        p = P(n, ABA)
        for du in (0.0, 0.1):
            got = landau.solve_auto("full", 4.0, du, p, valley=+1,
                                    window=0.1)
            ref = landau.solve_auto("full", 4.0, du, p, valley=+1,
                                    window=0.1, fast=False)
            assert len(got) == len(ref), (n, du, len(got), len(ref))
            assert np.allclose(got.energy, ref.energy, atol=1e-14)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6])
def test_truncation_caps_cover_bernal(n):
    """The ABA caps are the ABC ones, and that is a measurement.

    `scripts/calibrate_truncation.py` reports exactly N rejected states per
    valley for the Bernal full model at N = 1, 2, 3, 4, 6 -- the same as
    ABC -- so ``drop_floor = 2N`` and ``artifact_cap = 2N+2`` carry over
    unchanged.  This pins both the caps and the margin.
    """
    floor = landau.drop_floor(n, ABA)
    assert floor == 2 * n and landau.artifact_cap(n, ABA) == 2 * n + 2
    p = P(n, ABA)
    for B in (1.5, 12.0):
        du = 0.0 if n == 1 else 0.08
        lv = landau.solve_auto("full", B, du, p, valley=+1, window=0.10,
                               layers=True)
        assert lv.n_dropped <= floor, (n, B, lv.n_dropped, floor)
        # margin: the measurement is N, the cap is 2N
        assert lv.n_dropped <= n + 1, (n, B, lv.n_dropped)


def test_basis_heuristic_uses_the_most_strongly_coupled_block():
    """lambda_max, not lambda_min -- heavier band, denser levels.

    Getting this backwards undersized the basis so badly that
    `calibrate_truncation.py` saw 28 levels unmatched at N = 4 and 60 at
    N = 6.  The check is independent of `suggest_n_ll`: it just asserts the
    helper returns the largest block coupling.
    """
    for n in (2, 3, 4, 5, 6, 7):
        lam, _ = stacking.bernal_blocks(n)
        assert stacking.densest_block_coupling(n) == max(lam)
    assert stacking.densest_block_coupling(1) == 0.0
    # and the suggestion must grow with the layer count, not shrink
    p = [P(n, ABA) for n in (2, 4, 6)]
    got = [landau.suggest_n_ll("full", 1.0, q, 0.16) for q in p]
    assert got == sorted(got), got


# -------------------------------------------------- the odd-N "semimetal"
#
# These two exist because the obvious statement -- "an odd-N Bernal stack
# keeps an ungapped Dirac block, so it never gaps" -- is only true of the
# MINIMAL model, and was written into the docs as though it were general.
# It is not: gamma2, gamma5 and delta give that block a mass.  Both tests
# below check a mechanism, not a stored number.
def test_odd_bernal_minimal_model_never_gaps():
    """gamma2 = gamma5 = delta = 0 leaves the Dirac block exactly massless.

    The monolayer-like block of an odd-N Bernal stack lives on the
    antisymmetric layer combinations.  A displacement field has no diagonal
    element there, and with the remote hoppings off nothing else can split
    its two sublattices, so the block stays massless at every dU -- which is
    the real content of "the ABA trilayer is a semimetal".

    "Massless" here means 1e-8 eV, not 0: measured 9.056e-09 eV at dU = 50
    meV and 3.568e-08 eV at dU = 200 meV, N = 3, and those values do not
    move between nk = 300, 1200 and 4800, so the residual is in the solve,
    not in the mesh failing to land on the node.  It is five orders of
    magnitude below the full model's gap at the same dU, which is the
    comparison that matters, so the bound below is 1e-6 eV rather than a
    pretence of exact zero.
    """
    orbital = pytest.importorskip("abc_ll.orbital")
    for n in (3, 5):
        p = P(n).minimal()
        for du in (0.05, 0.10, 0.20):
            gap = orbital.band_edges("full", du, p, nk=300)[2]
            assert abs(gap) < 1e-6, (n, du, gap)


def test_odd_bernal_full_model_does_gap_a_little():
    """...but the full model does gap, because gamma2 != gamma5.

    Turning the remote hoppings on splits the two sublattices of that block:
    the antisymmetric non-dimer pair sits at -gamma2/2 and the dimer pair at
    -gamma5/2 + delta.  That is a Dirac mass, so the gap is small but real
    and positive, and it survives mesh refinement.  Measured at N = 3:
    1.53 / 2.20 / 3.61 meV at dU = 50 / 100 / 200 meV, against 39.7 / 78.6 /
    141.4 meV for ABC at the same N and dU.

    The assertion is deliberately loose -- a positive gap one to two orders
    of magnitude below the rhombohedral one -- so it pins the mechanism
    without re-freezing a number the parameters can legitimately move.
    """
    orbital = pytest.importorskip("abc_ll.orbital")
    p_aba = P(3)
    p_abc = P(3, ABC)
    assert p_aba.gamma2 != p_aba.gamma5          # the mass, in one line
    for du in (0.05, 0.10, 0.20):
        g_aba = orbital.band_edges("full", du, p_aba, nk=300)[2]
        g_abc = orbital.band_edges("full", du, p_abc, nk=300)[2]
        assert g_aba > 0, (du, g_aba)
        assert g_aba < 0.1 * g_abc, (du, g_aba, g_abc)
    # equalising the two vertical couplings and dropping delta all but
    # closes it again: that is what identifies them as the cause.
    p_flat = p_aba.with_(gamma5=p_aba.gamma2, delta=0.0)
    for du in (0.05, 0.10, 0.20):
        assert abs(orbital.band_edges("full", du, p_flat, nk=300)[2]) < 1e-3


# ------------------------------------------------------------- filenames
def test_data_name_tags_only_bernal():
    assert matio.data_name("levels", "full", 6) == "levels_full_6L.mat"
    assert (matio.data_name("levels", "full", 6, stacking="ABC")
            == "levels_full_6L.mat")
    assert (matio.data_name("levels", "full", 6, stacking="ABA")
            == "levels_ABA_full_6L.mat")
    assert (matio.data_name("dosmap", "full", 4, suffix="_g1meV",
                            stacking="ABA")
            == "dosmap_ABA_full_4L_g1meV.mat")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
