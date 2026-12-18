"""Produce the two .mat files the MATLAB scripts need, for one model.

One uniform layout, so matlab/plot_abc.m has a single thing to read:

    levels_[ABA_]<model>_<N>L.mat  raw Landau levels, (B, dU) -> 'Edos'
    dosmap_[ABA_]<model>_<N>L.mat  DOS at E_F, (B, dU)        -> 'ndos'

The ABA_ tag appears only for Bernal stacking; an untagged name is ABC.

The levels file carries no broadening: the MATLAB side builds the DOS from
the levels so the linewidth stays a free parameter.  The DOS map is
necessarily pre-broadened, because finding E_F needs a linewidth.

Run:  python3 scripts/export_for_matlab.py full          # trilayer
      python3 scripts/export_for_matlab.py full 6        # six layers
      NLAYERS=6 python3 scripts/export_for_matlab.py full
      python3 scripts/export_for_matlab.py full 4 ABA    # Bernal

Model, layer count and stacking are parsed by `scripts/_cli.py`; short
names 6band, 6band_minimal and 2band are accepted, matching
matlab/plot_abc.m.  2band does not exist under ABA and is rejected there.

**Cost scales steeply with the layer count.**  The full model is 2N x 2N per
Landau index and the band flattens as k^N, so a fixed energy window holds
many more levels.  Measure one point with `scripts/time_one_point.py` before
launching a six-layer grid.

Other settings come from the environment: BMIN, BMAX, NB, NDU, NB_MAP,
NDU_MAP, WINDOW, SKIP_LEVELS, SKIP_MAP, and the gate-axis refinement
DU_FINE, DU_REFINE (map) and DU_REFINE_LEV (levels).
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _cli import (CACHE, banner, du_axis, gate_axis, parse,  # noqa: E402
                  progress, step)
from abc_ll import dos, landau, matio  # noqa: E402

MODEL, P = parse()
NLAYERS = P.n_layers
STACKING = P.stacking
WINDOW = float(os.environ.get("WINDOW", 0.16))
BMIN = float(os.environ.get("BMIN", 1.0))
BMAX = float(os.environ.get("BMAX", 12.0))
#: Levels grid: B is the plot axis so wants to be dense; dU is only a
#: selector, so a coarse set of values is plenty.
#: NDU is NOT read here -- the levels dU axis comes from `_cli.du_axis`, so
#: it cannot drift away from the zero-field file's.  `NDU` in the
#: environment still overrides it, inside that one function.
NB = int(os.environ.get("NB", 160))
#: DOS map: both axes are plotted, so both need resolution.
NB_MAP = int(os.environ.get("NB_MAP", 100))
NDU_MAP = int(os.environ.get("NDU_MAP", 241))

#: Interlayer screening on the gate lever arm.  This is a RECALCULATION, not
#: a relabel: it scales kappa, so E_F at each dU is solved at S*kappa*dU and
#: the whole fan moves.  A larger S means a given density is reached at a
#: *smaller* dU.
#:
#: Relabelling the axis afterwards cannot reproduce this and is actively
#: wrong: the map would still carry E_F solved at the bare density.
SCREENING = float(os.environ.get("SCREENING", 1.0))

#: The gate, and the dU range it can actually reach, both from the measured
#: back-gate capacitance -- see `_cli.gate_axis` and `dos.backgate`.  The
#: range grows with the layer count (0.199 eV at N = 3, 0.498 eV at N = 6),
#: because the same displacement field is dropped across N-1 gaps.
GATE, DU_MAX, DU_FINE = gate_axis(NLAYERS, screening=SCREENING)

#: Both dU axes are refined near charge neutrality -- see `dos.du_grid` for
#: why.  DU_FINE is the half width of the refined window in eV.
#:
#: The two grids need *separate* refine factors because their base steps
#: differ by 6x: at NDU = 41 the levels base step is 10 meV, at NDU_MAP = 241
#: the map base step is 1.667 meV.  One shared factor would either leave the
#: levels aliased or blow the map up to a quarter-meV grid nobody asked for.
#:
#: Only the map's factor lives here.  The levels factor is DU_REFINE_LEV and
#: is applied inside `_cli.du_axis`, with the zero-field file.
DU_REFINE = int(os.environ.get("DU_REFINE", 4))            # DOS map

#: The levels dU axis, shared verbatim with `export_zerofield.py`.  Module
#: level so `tests/test_export_grids.py` can compare the two directly.
DU_LEVELS = du_axis(NLAYERS)


def _du_grid(n_base, refine):
    return dos.du_grid(n_base, du_max=DU_MAX, fine=DU_FINE, refine=refine)


def _stag():
    """Filename suffix for the screening factor.

    Screened and bare maps are different datasets, not different views of
    one, exactly like the two broadenings -- so they get different names and
    can coexist.  Empty at S = 1 so existing filenames are unchanged.
    """
    return "" if SCREENING == 1.0 else f"_s{SCREENING:g}"


#: Broadening for the DOS map only.  Finding E_F needs a linewidth, so
#: unlike the levels file this one is baked in -- GAMMA0 in plot_abc.m has
#: no effect on 'ndos'.  Sharpen the map by lowering this and re-running.
GAMMA0 = float(os.environ.get("GAMMA0", 1.0e-3))
BROAD = dos.Broadening(gamma0=GAMMA0,
                       scaling=os.environ.get("SCALING", "sqrtB"),
                       lineshape=os.environ.get("LINESHAPE", "gaussian"))


def _levels(args):
    B, du = args
    es, ws, vs = [], [], []
    for xi in (+1, -1):
        lv = landau.solve_auto(MODEL, B, du, P, valley=xi, window=WINDOW,
                               layers=True)
        es.append(lv.energy)
        ws.append(lv.layer_weight)
        vs.append(np.full(len(lv), xi))
    e = np.concatenate(es)
    o = np.argsort(e)
    return e[o], np.concatenate(ws, axis=0)[o], np.concatenate(vs)[o]


#: Columns a worker returns: mu, total DOS, then one per layer.
N_COLS = 2 + NLAYERS


def _dospoint(args):
    B, du = args
    try:
        mu, d, dl, _ = dos.fermi_level_and_dos(MODEL, B, du, P, GATE, BROAD,
                                               layers=True)
    except RuntimeError:
        return (np.nan,) * N_COLS
    return (mu, d, *dl)


SKIP_LEVELS = os.environ.get("SKIP_LEVELS", "") not in ("", "0")
SKIP_MAP = os.environ.get("SKIP_MAP", "") not in ("", "0")


def main():
    if not SKIP_LEVELS:
        _levels_file()
    if not SKIP_MAP:
        _map_file()


def _levels_file():
    B = np.linspace(BMIN, BMAX, NB)
    du = DU_LEVELS
    ndu = len(du)
    print(banner(MODEL, P, f"levels on {NB} x {ndu}, "
                           f"|E| < {WINDOW*1e3:.0f} meV"))
    if ndu > 1:
        d = np.diff(du) * 1e3
        print(f"  dU step {d.min():.3f} meV inside +-{DU_FINE*1e3:.0f} meV, "
              f"{d.max():.3f} meV outside")
    t0 = time.perf_counter()
    pts = [(b, d) for b in B for d in du]
    with ProcessPoolExecutor() as ex:
        res = list(progress(ex.map(_levels, pts, chunksize=4),
                            len(pts), "levels"))
    step("solve finished; assembling arrays (single-threaded from here)")
    lv = [[res[i * ndu + j][0] for j in range(ndu)] for i in range(NB)]
    lw = [[res[i * ndu + j][1] for j in range(ndu)] for i in range(NB)]
    nmax = max(len(x) for r in lv for x in r)
    vv = np.full((NB, ndu, nmax), np.nan)
    for i in range(NB):
        for j in range(ndu):
            v = res[i * ndu + j][2]
            vv[i, j, :len(v)] = v
    path = os.path.join(CACHE, matio.data_name("levels", MODEL, NLAYERS,
                                               _stag(),
                                               stacking=STACKING))
    step(f"writing {path} (up to {nmax} levels per point)")
    matio.save_levels(path, B, du, lv, lw, P, MODEL, gate=GATE,
                      extra={"valley": vv, "energy_window_eV": WINDOW})
    print(f"  {time.perf_counter()-t0:.0f} s, up to {nmax} levels -> {path}")


def _map_file():
    Bm = np.linspace(BMIN, BMAX, NB_MAP)
    dum = _du_grid(NDU_MAP, DU_REFINE)
    ndu = len(dum)
    fine_step = np.min(np.diff(dum)) * 1e3
    coarse_step = np.max(np.diff(dum)) * 1e3
    print(banner(MODEL, P, f"DOS map on {NB_MAP} x {ndu}, "
                           f"gamma0 = {GAMMA0*1e3:.3f} meV, "
                           f"{BROAD.lineshape}, screening x{SCREENING:g}"))
    print(f"  gate: {GATE.label}")
    print(f"  dU step {fine_step:.3f} meV inside +-{DU_FINE*1e3:.0f} meV, "
          f"{coarse_step:.3f} meV outside")
    t0 = time.perf_counter()
    pts = [(b, d) for b in Bm for d in dum]
    with ProcessPoolExecutor() as ex:
        res = list(progress(ex.map(_dospoint, pts, chunksize=8),
                            len(pts), "dos pts"))
    step("solve finished; assembling arrays (single-threaded from here)")
    r = np.array(res).reshape(NB_MAP, ndu, N_COLS)
    bad = int(np.sum(~np.isfinite(r[..., 1])))
    # Tag the filename with the linewidth: the map is pre-broadened, so a
    # file is only meaningful together with the gamma it was built at, and
    # two gammas must be able to coexist.
    path = os.path.join(CACHE, matio.data_name(
        "dosmap", MODEL, NLAYERS, f"_g{GAMMA0*1e3:g}meV{_stag()}",
        stacking=STACKING))
    step(f"writing {path}")
    matio.save_dos_map(path, Bm, dum, r[..., 0], r[..., 1], r[..., 2:],
                       P, GATE, BROAD, MODEL)
    print(f"  {time.perf_counter()-t0:.0f} s, {bad} failed -> {path}")


if __name__ == "__main__":
    main()
