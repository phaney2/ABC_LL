"""Zero-field band structure and density of states, per interlayer potential.

Companion to levels_<model>.mat: same dU grid, so a slider index selects the
same physical point in both files.

Two products per dU:
  bands_eV   E(k) along a cut through K at ky = 0, kx from -kmax to +kmax.
             Both signs of kx are kept because trigonal warping makes the
             two directions inequivalent.
  dos_m2_eV  the zero-field DOS, on the same energy grid the Landau-level
             plots use, so the two panels can be read against each other.

The DOS is a 2D k integral. Two symmetries cut the cost: the model is C3
about K, so one 120-degree sector times three suffices; and time reversal
maps K to K' at the same energy (dU is a scalar potential), so one valley
doubled gives the total.

Run:  python3 scripts/export_zerofield.py full        # trilayer
      python3 scripts/export_zerofield.py full 6      # six layers

Must be run with the same model, layer count and dU grid as the matching
levels file: matlab/plot_abc_slider.m compares the two dU axes at 1e-9 and
refuses to run if they differ.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
from scipy.io import savemat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _cli import (CACHE, banner, du_axis, gate_axis, parse,  # noqa: E402
                  progress, step)
from abc_ll import bands as bandmod, dos as dosmod, matio, models  # noqa: E402

MODEL, P = parse()
NLAYERS = P.n_layers

#: Gate and gate axis.
GATE, DU_MAX, DU_FINE = gate_axis(NLAYERS)

#: The dU axis, from the one helper the levels file also uses, so the two
#: grids are identical *by construction* rather than by both scripts
#: happening to pick the same NDU -- plot_abc_slider.m compares them at
#: 1e-9 and refuses to run if they differ, and they did differ once.
#: Module level so `tests/test_export_grids.py` can compare the two.
DU_LEVELS = du_axis(NLAYERS)
E_WIN = float(os.environ.get("E_WIN", 0.16))      # eV, matches the LL window
NE = int(os.environ.get("NE", 1281))              # 0.25 meV bins over +-160
KMAX_EV = float(os.environ.get("KMAX_EV", 0.40))  # cut extent, as hbar*v*k
NK_CUT = int(os.environ.get("NK_CUT", 801))
NK_DOS = int(os.environ.get("NK_DOS", 900))       # radial samples
NTH_DOS = int(os.environ.get("NTH_DOS", 300))     # over one C3 sector

G_SPIN = 2


def band_cut(du):
    """E(kx) at ky = 0, kx from -kmax to +kmax, valley K."""
    kx = np.linspace(-KMAX_EV, KMAX_EV, NK_CUT) / P.hbar_v
    return bandmod.bands(MODEL, kx, np.zeros_like(kx), du, P, valley=+1)


def zero_field_dos(du, edges):
    """Binned zero-field DOS [states m^-2 eV^-1] on the given energy edges."""
    k = np.linspace(1e-9, KMAX_EV, NK_DOS) / P.hbar_v
    th = np.linspace(0.0, 2 * np.pi / 3, NTH_DOS, endpoint=False)
    dk = k[1] - k[0]
    dth = th[1] - th[0]
    kx = np.outer(k, np.cos(th))
    ky = np.outer(k, np.sin(th))
    e = bandmod.bands(MODEL, kx, ky, du, P, valley=+1)      # (nk, nth, nb)

    # area element k dk dth, shared by every band at that k point;
    # x3 for the other C3 sectors, x2 for the other valley (time reversal),
    # x G_SPIN for spin, and /(2 pi)^2 for the k-space density of states
    w = (np.outer(k, np.ones_like(th)) * dk * dth)[..., None]
    w = np.broadcast_to(w, e.shape)
    scale = 3.0 * 2.0 * G_SPIN / (2 * np.pi) ** 2

    hist, _ = np.histogram(e.ravel(), bins=edges, weights=w.ravel())
    return scale * hist / np.diff(edges)


if __name__ == "__main__":
    du = DU_LEVELS
    ndu = len(du)
    edges = np.linspace(-E_WIN, E_WIN, NE + 1)
    ecen = 0.5 * (edges[:-1] + edges[1:])
    kx_ev = np.linspace(-KMAX_EV, KMAX_EV, NK_CUT)

    print(banner(MODEL, P, f"zero-field bands and DOS at {ndu} dU values"))
    t0 = time.perf_counter()
    nb = models.n_bands(MODEL, NLAYERS)
    bands_out = np.empty((ndu, NK_CUT, nb))
    dos_out = np.empty((ndu, NE))
    cnp = np.empty(ndu)
    # Serial by design -- the k integral inside is already vectorised, so
    # this loop is one busy core for its whole duration and looks exactly
    # like a hang without the progress line.
    for i, u in progress(enumerate(du), ndu, "dU pts"):
        bands_out[i] = band_cut(u)
        dos_out[i] = zero_field_dos(u, edges)
        cnp[i] = dosmod.cnp_energy(float(u), P, model=MODEL)
    print(f"  {time.perf_counter()-t0:.0f} s")

    gate = GATE
    out = {
        "model": MODEL,
        "n_layers": NLAYERS,
        "stacking": P.stacking,
        "dU_eV": du, "dU_meV": du * 1e3,
        "cnp_eV": cnp, "cnp_meV": cnp * 1e3,
        "hbarv_kx_eV": kx_ev,
        "bands_eV": bands_out, "bands_meV": bands_out * 1e3,
        "E_eV": ecen, "E_meV": ecen * 1e3,
        "dos_m2_eV": dos_out, "dos_cm2_eV": dos_out / 1e4,
        "n_m2": gate.density(du), "n_cm2": gate.density(du) / 1e4,
        "filling_moire": gate.density(du) * dosmod.moire_cell_area(),
        "params": matio.param_struct(P),
        "gate": matio.gate_struct(gate),
        "units": {
            "hbarv_kx_eV": "hbar*v*kx in eV; cut through K at ky = 0",
            "bands_eV": "(nDU, nk, nbands) zero-field bands, valley K",
            "dos_m2_eV": "(nDU, nE) zero-field DOS, states m^-2 eV^-1, "
                         "both valleys and spin included",
            "cnp_eV": "charge-neutrality energy -- not zero for the full model",
        },
        "readme": (
            f"Zero-field band structure and DOS for "
            f"{'ABAB (Bernal)' if P.stacking == 'ABA' else 'ABC'} "
            f"{NLAYERS}-layer graphene, on "
            "the same dU grid as the matching levels file, so the same "
            "index selects the same physical point. Bands are a cut at "
            "ky = 0 with kx of both signs, since trigonal warping makes the "
            "two directions inequivalent. The DOS is a full 2D k integral, "
            "using C3 symmetry and time reversal to cut the cost, in the "
            "same units as the Landau-level DOS so the two are comparable."
            + matio.STACKING_NOTE),
    }
    path = os.path.join(CACHE, matio.data_name("zerofield", MODEL, NLAYERS,
                                               stacking=P.stacking))
    step(f"writing {path} (compressed, this is not instant)")
    savemat(path, out, do_compression=True)
    print(f"  wrote {path}")
