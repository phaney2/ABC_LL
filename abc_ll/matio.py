"""MATLAB (.mat) export.

Everything written here is self-describing: each file carries a ``units``
struct and a ``readme`` string, plus the full parameter set that produced it,
so a .mat can be interpreted without the Python source.

Array orientation follows the natural Python shape and `scipy.io.savemat`
preserves it, so a ``(nB, nU)`` array reads as ``nB x nU`` in MATLAB.
"""

from __future__ import annotations

import numpy as np
from scipy.io import savemat

from .params import ABCParams, NPHI_1T


def _cnp(du, p, model):
    """Charge-neutrality energy for each dU, same shape as ``du``.

    ``model`` matters: the minimal and two-band models have no delta or
    gamma4, so their neutrality is exactly E = 0, while the full model's
    runs +6.3 to +14.8 meV. Defaulting to the full model here would offset
    every filling derived from a minimal-model file.

    Imported lazily to keep this module free of a hard dependency on the
    DOS machinery.  Neutrality is **not** at E = 0 -- see `dos.cnp_energy`
    -- so every export carries it, and the MATLAB side uses it as the
    reference for filling.
    """
    from .dos import cnp_energy

    du = np.asarray(du, float)
    flat = np.array([cnp_energy(float(x), p, model=model) for x in du.ravel()])
    return flat.reshape(du.shape)


CNP_NOTE = (" Charge neutrality is NOT at E = 0: delta and gamma4 shift it "
            "off zero (about +6.3 meV at dU = 0 for the trilayer). cnp_eV "
            "holds it, with the same shape as the dU grid. Measure filling "
            "from cnp_eV, not from zero.")

#: Appended to every readme.  The layer count drives the array shapes *and*
#: the filling sequence, and a reader that assumes three of either gets
#: plausible nonsense rather than an error, so it is spelled out.
LAYER_NOTE = (
    " n_layers gives the number of graphene layers: layer-resolved arrays "
    "are that long, and the Landau-level counting follows from it too. The "
    "zero-mode multiplet is 4*n_layers-fold (n_layers orbital x 2 spin x 2 "
    "valley) and straddles neutrality, so the first gap is at "
    "nu = +-2*n_layers and the sequence runs +-(2*n_layers, 2*n_layers+4, "
    "...) -- NOT plain multiples of 4, and not the trilayer's +-(6,10,14).")

#: Appended to every readme, next to LAYER_NOTE.  The stacking changes the
#: Hamiltonian, not just a label, and an untagged filename means ABC -- so a
#: reader that ignores this field can mistake one for the other.
STACKING_NOTE = (
    " stacking is 'ABC' (rhombohedral) or 'ABA' (Bernal). It changes the "
    "Hamiltonian, not just the label: in ABC the dimer bond is always "
    "B(i)-A(i+1) and there are exactly two low-energy sites, the chain ends "
    "A1 and B(N); in ABA the bond alternates, so every layer has one dimer "
    "and one non-dimer site and the low-energy subspace is n_layers-"
    "dimensional. The filename carries the stacking only for ABA -- an "
    "untagged name means ABC. The zero-mode count, and hence the nu "
    "sequence above, happens to be the same for both; how a displacement "
    "field splits that multiplet is not. At odd n_layers an ABA stack has "
    "an ungapped Dirac block, so it stays a semimetal at every dU.")


def data_name(kind: str, model: str, n_layers: int, suffix: str = "",
              ext: str = ".mat", stacking: str = "ABC") -> str:
    """Canonical filename for a generated data file.

    ``kind`` is ``levels``, ``dosmap``, ``zerofield``, ``semiclassical`` or
    ``orbital``;
    ``suffix`` carries anything that makes two files of the same kind
    different datasets rather than different views of one -- the broadening
    a DOS map was built at, or a screening factor.

        levels_full_6L.mat
        dosmap_full_6L_g1meV_s3.5.mat
        levels_ABA_full_4L.mat

    The layer count is always in the name.  Two layer counts are completely
    different physics and must be able to coexist in ``data/``, and a MATLAB
    script that loads the wrong one gets plausible nonsense rather than an
    error -- so the count is in the filename *and* inside the file, and the
    MATLAB side checks they agree.  `matlab/abc_datafile.m` builds the same
    name; change both together.

    **The stacking tag is present only for ABAB.**  An untagged name means
    ABC, which is what every file generated before stacking became a free
    parameter is.  Tagging ABC too would have been more symmetric, but it
    would have invalidated the existing six-layer runs -- the DOS map alone
    cost 5.4 hours -- for no physics.  So: no tag means ABC, and
    `abc_datafile.m` enforces that an untagged file is only accepted for an
    ABC request.  ``stacking`` is also written *inside* every file, the same
    way ``n_layers`` is, and checked there.
    """
    from .stacking import canonical

    tag = "" if canonical(stacking) == "ABC" else f"{canonical(stacking)}_"
    return f"{kind}_{tag}{model}_{int(n_layers)}L{suffix}{ext}"


def param_struct(p: ABCParams) -> dict:
    """The tight-binding parameter set, the stack size and the stacking."""
    from .params import site_labels
    from .stacking import low_energy_sites

    n = p.n_layers
    labels = site_labels(n)
    if p.stacking == "ABA":
        note = (
            f"Bernal (ABAB) {n}-layer SWMc parameters, eV. Basis "
            f"(A1,B1,...,A{n},B{n}); the dimer bond alternates -- B1-A2, "
            f"A2-B3, B3-A4, ... -- so every layer has exactly one dimer "
            f"site, B(i) for odd i and A(i) for even i. gamma2/2 couples "
            f"the vertically aligned NON-dimer sites of layers i and i+2 "
            f"and gamma5/2 the aligned dimer sites. There are "
            f"{len(low_energy_sites('ABA', n))} low-energy sites, not two, "
            f"so no two-band model applies.")
    else:
        note = (f"Rhombohedral (ABC) {n}-layer SWMc parameters, eV. Basis "
                f"(A1,B1,...,A{n},B{n}); dimers (B(i),A(i+1)); gamma2 "
                f"couples the vertically aligned A(i) and B(i+2) and enters "
                f"as gamma2/2. Low-energy sites are the chain ends A1 and "
                f"B{n}. gamma5 is not used by ABC and is recorded only for "
                f"completeness.")
    return {
        "gamma0": p.gamma0, "gamma1": p.gamma1, "gamma2": p.gamma2,
        "gamma3": p.gamma3, "gamma4": p.gamma4, "gamma5": p.gamma5,
        "delta": p.delta,
        "a_m": p.a, "d0_m": p.d0,
        "n_layers": n,
        "stacking": p.stacking,
        "n_sites": p.n_sites,
        "basis": labels,
        "dimer_sites": [labels[s] for s, d
                        in enumerate(_dimer_mask(p)) if d],
        "low_energy_sites": [labels[s] for s
                             in low_energy_sites(p.stacking, n)],
        "hbar_v_eV_m": p.hbar_v, "v_ms": p.v_ms,
        "cell_area_m2": p.cell_area,
        "note": note,
    }


def _dimer_mask(p: ABCParams):
    from .stacking import dimer_mask

    return dimer_mask(p.stacking, p.n_layers)


def _stack_word(p: ABCParams) -> str:
    """How a readme names the stacking: ``ABC (rhombohedral)`` or similar."""
    return ("ABAB (Bernal)" if p.stacking == "ABA"
            else "ABC (rhombohedral)")


def gate_struct(gate) -> dict:
    return {
        "kappa_m2_per_eV": gate.kappa,
        "du_max_eV": gate.du_max,
        "n_max_m2": gate.n_max,
        "n_max_cm2": gate.n_max / 1e4,
        "label": gate.label,
        "note": ("Single back gate: n = kappa * dU, so density and "
                 "displacement field are locked. dU < 0 is the hole side. "
                 "Densities are absolute (m^-2); filling is NOT recorded "
                 "because it needs a moire cell area, which depends on the "
                 "twist angle and is not comparable between samples. "
                 "When the label names a capacitance C, that C is a generic "
                 "value and must be determined for each device -- every "
                 "density here scales with it."),
    }


def _check_layers(arr, p, what):
    """Reject an array whose layer axis is not ``p.n_layers`` long.

    Worth a hard check rather than a comment.  A caller that builds its
    rows with a hardcoded width produces an array that is the right rank,
    the right dtype and silently too narrow; `savemat` writes it happily,
    MATLAB indexes it happily, and the only symptom is that "the top layer"
    is some middle layer.  That bug shipped once already, in
    `export_for_matlab.py`'s DOS-map worker.
    """
    got = np.shape(arr)[-1]
    if got != p.n_layers:
        raise ValueError(
            f"{what} has {got} layers but params say n_layers={p.n_layers}. "
            f"A caller is building its rows with a fixed layer count.")
    return arr


def broadening_struct(br) -> dict:
    return {
        "gamma0_eV": br.gamma0,
        "scaling": br.scaling,
        "lineshape": br.lineshape,
        "note": ("gamma(B) = gamma0*sqrt(B) for scaling='sqrtB'. gamma0 is "
                 "the HWHM for a Lorentzian, the standard deviation for a "
                 "Gaussian. Gaussian is preferred: Lorentzian 1/E^2 tails "
                 "make the in-gap DOS depend on the retained energy range."),
    }


def save_dos_map(path, B, du, mu, dos, dos_layer, p, gate, broadening, model):
    """Write the (B, dU) DOS map.

    Shapes: ``B`` is (nB,), ``du`` is (nU,), ``mu``/``dos`` are (nB, nU),
    ``dos_layer`` is ``(nB, nU, n_layers)`` ordered bottom to top.
    """
    B = np.asarray(B, float)
    du = np.asarray(du, float)
    dos_layer = _check_layers(np.asarray(dos_layer, float), p, 'dos_layer')
    from .dos import moire_cell_area

    nphi = NPHI_1T * B[:, None]                     # (nB, 1)
    nu = gate.density(du)[None, :] / nphi           # (nB, nU)
    # Two different "fillings". nu is the Landau filling factor and depends
    # on B; filling_moire counts states per moire cell, is linear in gate
    # voltage and is B-independent -- it is the natural x-axis for a gate
    # sweep, running -4 to +4 over the full dU range.
    filling_moire = gate.density(du) * moire_cell_area()
    total = dos_layer.sum(axis=-1)

    cnp = _cnp(du, p, model)
    out = {
        "model": model,
        "n_layers": p.n_layers,
        "stacking": p.stacking,
        "B_T": B,
        "dU_eV": du,
        "dU_meV": du * 1e3,
        "cnp_eV": cnp,
        "cnp_meV": cnp * 1e3,
        "n_m2": gate.density(du),
        "n_cm2": gate.density(du) / 1e4,
        "nu": nu,
        "filling_moire": filling_moire,
        "nphi_m2": NPHI_1T * B,
        "mu_eV": mu,
        "mu_meV": np.asarray(mu) * 1e3,
        "dos_m2_eV": dos,
        "dos_cm2_eV": np.asarray(dos) / 1e4,
        "dos_layer_m2_eV": dos_layer,
        "dos_layer_cm2_eV": dos_layer / 1e4,
        "top_fraction": np.divide(dos_layer[..., -1], total,
                                  out=np.full_like(total, np.nan),
                                  where=total > 0),
        "params": param_struct(p),
        "gate": gate_struct(gate),
        "broadening": broadening_struct(broadening),
        "units": {
            "B_T": "tesla",
            "dU_eV": "eV, total interlayer potential difference u3 - u1",
            "n_m2": "m^-2, carrier density relative to charge neutrality",
            "nu": "Landau filling factor n*h/(e*B), all four flavours; (nB x nU)",
            "filling_moire": "states per moire cell, linear in gate voltage "
                             "and independent of B; (nU,)",
            "mu_eV": "eV, chemical potential, absolute (neutrality = cnp_eV)",
            "cnp_eV": "eV, charge-neutrality energy at each dU -- not zero",
            "dos_m2_eV": "states m^-2 eV^-1, both valleys, spin included",
            "dos_layer_m2_eV": "same, resolved by layer, bottom first; "
                               "size n_layers along dim 3",
            "top_fraction": "dos_layer(:,:,n_layers) ./ dos, dimensionless",
        },
        "readme": (
            f"{_stack_word(p)} {p.n_layers}-layer graphene Landau-level "
            "DOS at the Fermi level, over magnetic field B and interlayer "
            "potential difference dU. Single back gate, so n = kappa*dU is "
            "locked to dU and does not change with B; the chemical potential "
            "moves instead. Lines of constant nu are therefore straight "
            "lines through the origin of the (B, dU) plane. Layers are "
            "ordered bottom to top; the top layer sits at +dU/2. Index "
            "order is (B, dU) and (B, dU, layer). Single-particle, no "
            "interactions, no moire band folding."
            + CNP_NOTE + LAYER_NOTE + STACKING_NOTE),
    }
    savemat(str(path), out, do_compression=True)
    return path


def save_levels_nu(path, B, nu, du2d, levels, layer_weight, valley, p, gate,
                   model, window, note=""):
    """Write levels on a (B, filling) grid, where dU varies with B.

    For a single gate ``nu = kappa*dU / (eB/h)``, so a rectangular grid in
    (B, nu) corresponds to ``dU = nu * (eB/h) / kappa``, which depends on B.
    ``du2d`` is therefore ``(nB, nNu)`` rather than a 1-D axis.
    """
    B = np.asarray(B, float)
    nu = np.asarray(nu, float)
    nB, nN = len(B), len(nu)
    counts = np.array([[len(levels[i][j]) for j in range(nN)]
                       for i in range(nB)], dtype=int)
    nmax = int(counts.max()) if counts.size else 0

    E = np.full((nB, nN, nmax), np.nan)
    W = np.full((nB, nN, nmax, p.n_layers), np.nan)
    V = np.full((nB, nN, nmax), np.nan)
    for i in range(nB):
        for j in range(nN):
            k = counts[i, j]
            E[i, j, :k] = levels[i][j]
            W[i, j, :k, :] = _check_layers(layer_weight[i][j], p,
                                           'layer_weight')
            V[i, j, :k] = valley[i][j]

    cnp = _cnp(du2d, p, model)
    out = {
        "model": model,
        "n_layers": p.n_layers,
        "stacking": p.stacking,
        "B_T": B,
        "nu": nu,
        "dU_eV": du2d,
        "dU_meV": np.asarray(du2d) * 1e3,
        "cnp_eV": cnp,
        "cnp_meV": cnp * 1e3,
        "nphi_m2": NPHI_1T * B,
        "energy_eV": E,
        "energy_meV": E * 1e3,
        "layer_weight": W,
        "valley": V,
        "n_levels": counts,
        "energy_window_eV": window,
        "params": param_struct(p),
        "gate": gate_struct(gate),
        "units": {
            "B_T": "tesla",
            "nu": "Landau filling factor, all four flavours",
            "dU_eV": "eV, (nB x nNu): the dU that gives this nu at this B",
            "energy_eV": "eV, absolute (neutrality = cnp_eV, not zero)",
            "cnp_eV": "eV, charge-neutrality energy, (nB x nNu)",
            "n_levels": "valid entries along dim 3 at each (B, nu)",
        },
        "readme": (
            f"Landau levels of {_stack_word(p)} {p.n_layers}-layer "
            "graphene on a "
            "(B, filling) grid. "
            "Single back gate, so dU is set by nu and B via "
            "dU = nu*(e*B/h)/kappa and varies across the grid -- see dU_eV. "
            "Both valleys merged and sorted by energy, NaN-padded along dim 3 "
            "to the maximum level count; use n_levels. layer_weight is the "
            "fraction on each layer, bottom first, and valley is +1 for K, "
            "-1 for K'. No broadening is applied here: build the DOS in "
            "MATLAB so the linewidth stays a free parameter."
            + CNP_NOTE + LAYER_NOTE + STACKING_NOTE + " " + note),
    }
    savemat(str(path), out, do_compression=True)
    return path


def save_levels(path, B, du, levels, layer_weight, p, model, extra=None,
                gate=None):
    """Write raw Landau levels on a (B, dU) grid, NaN-padded.

    ``levels`` is a nested list indexed ``[iB][iU]`` of 1-D energy arrays
    (any lengths); ``layer_weight`` the matching ``(n_lev, n_layers)``
    arrays, or ``None``.  They are packed into ``(nB, nU, n_max)`` and
    ``(nB, nU, n_max, n_layers)`` arrays padded with NaN, with ``n_levels``
    recording the true count at each point.
    """
    B = np.atleast_1d(np.asarray(B, float))
    du = np.atleast_1d(np.asarray(du, float))
    nB, nU = len(B), len(du)
    counts = np.array([[len(levels[i][j]) for j in range(nU)]
                       for i in range(nB)], dtype=int)
    nmax = int(counts.max()) if counts.size else 0

    E = np.full((nB, nU, nmax), np.nan)
    W = (np.full((nB, nU, nmax, p.n_layers), np.nan)
         if layer_weight is not None else None)
    for i in range(nB):
        for j in range(nU):
            k = counts[i, j]
            E[i, j, :k] = levels[i][j]
            if W is not None:
                W[i, j, :k, :] = _check_layers(layer_weight[i][j], p,
                                           'layer_weight')

    cnp = _cnp(du, p, model)
    out = {
        "model": model,
        "n_layers": p.n_layers,
        "stacking": p.stacking,
        "B_T": B,
        "dU_eV": du,
        "dU_meV": du * 1e3,
        "cnp_eV": cnp,
        "cnp_meV": cnp * 1e3,
        "energy_eV": E,
        "energy_meV": E * 1e3,
        "n_levels": counts,
        "params": param_struct(p),
        "units": {
            "energy_eV": "eV, absolute (neutrality = cnp_eV, not zero)",
            "cnp_eV": "eV, charge-neutrality energy at each dU -- not zero",
            "n_levels": "number of valid entries along dim 3 at each (B, dU)",
        },
        "readme": (
            f"Landau levels of {_stack_word(p)} {p.n_layers}-layer "
            "graphene on a (B, dU) "
            "grid, both valleys merged and sorted by energy, NaN-padded "
            "along the third dimension to the maximum level count. Use "
            "n_levels to find the valid entries. layer_weight, if present, "
            "is the fraction of each level on each layer, bottom first; rows "
            "sum to 1." + CNP_NOTE + LAYER_NOTE + STACKING_NOTE),
    }
    if W is not None:
        out["layer_weight"] = W
    if gate is not None:
        from .dos import moire_cell_area

        # lets the reader turn dU into density, gate voltage and filling
        out["gate"] = gate_struct(gate)
        out["n_m2"] = gate.density(du)
        out["n_cm2"] = gate.density(du) / 1e4
        # density * cell area, matching save_dos_map.  Identical to the old
        # 4*du/du_max for the bare lever arm, but that hardcoded 4 silently
        # ignored a screened gate, where the end point is 4*SCREENING.
        out["filling_moire"] = gate.density(du) * moire_cell_area()
    if extra:
        out.update(extra)
    savemat(str(path), out, do_compression=True)
    return path
