"""What a (B, dU) grid will cost, before you launch it.

The full model is ``2N x 2N`` per Landau index and, for ABC, the chiral band
flattens as ``k^N``, so both the matrix and the basis grow with the layer
count.  A six-layer export is not a trilayer export with a bigger number in
it.  This measures a few representative points and extrapolates, so the
estimate comes from this machine rather than from a guess.

Bernal stacks cost a comparable amount for a different reason: no ``k^N``
flattening, but ``floor(N/2)`` low-energy blocks instead of one chiral pair,
so the window holds more branches.  Measured at N = 6, B = 1 T, |E| < 160
meV: 438 levels for ABA against 334 for ABC, at essentially the same basis
size.

Run:  python3 -u scripts/time_one_point.py full 6
      python3 -u scripts/time_one_point.py full 4 ABA
      NB=100 NDU=241 python3 -u scripts/time_one_point.py full 6
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _cli import banner, parse  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from abc_ll import dos, landau  # noqa: E402

WINDOW = float(os.environ.get("WINDOW", 0.16))
#: Low field is the expensive end: the level spacing shrinks, so the window
#: holds more levels and the basis has to be bigger.
B_PROBE = tuple(float(x) for x in
                os.environ.get("B_PROBE", "1.0,4.0,12.0").split(","))
DU_PROBE = float(os.environ.get("DU_PROBE", 0.10))

#: Grid the estimate is extrapolated to -- the defaults of
#: scripts/export_for_matlab.py.
BMIN = float(os.environ.get("BMIN", 1.0))
BMAX = float(os.environ.get("BMAX", 12.0))
NB = int(os.environ.get("NB", 160))
NDU = int(os.environ.get("NDU", 21))
NB_MAP = int(os.environ.get("NB_MAP", 100))
NDU_MAP = int(os.environ.get("NDU_MAP", 241 + 2 * 4 * 6))   # after refinement


def _grid_hours(B_grid, n_du, t_of_B, n_workers):
    """Wall-clock hours for a (B, dU) grid, integrating over the field axis.

    Cost is dominated by the lowest fields -- the level spacing shrinks, so
    the window holds more levels and the basis grows -- and taking the
    worst field as representative overstates a full grid by an order of
    magnitude.  So the probe costs are interpolated in log(B) and summed
    over the real field axis.
    """
    t = np.exp(np.interp(np.log(B_grid), np.log(B_PROBE), np.log(t_of_B)))
    return float(t.sum()) * n_du / n_workers / 3600.0


def main():
    model, p = parse()
    n_workers = os.cpu_count() or 1
    print(banner(model, p, f"timing, |E| < {WINDOW*1e3:.0f} meV, "
                           f"dU = {DU_PROBE*1e3:.0f} meV"))
    print(f"{n_workers} logical CPUs")
    print()

    print(f"{'B (T)':>7}{'n_ll':>8}{'levels':>9}{'drop':>6}"
          f"{'eigenvalues':>13}{'+eigenvectors':>15}")
    print("-" * 58)
    t_vals, t_vecs = [], []
    for B in B_PROBE:
        t0 = time.perf_counter()
        landau.solve_auto(model, B, DU_PROBE, p, valley=+1, window=WINDOW)
        ta = time.perf_counter() - t0

        t0 = time.perf_counter()
        lv = landau.solve_auto(model, B, DU_PROBE, p, valley=+1,
                               window=WINDOW, layers=True)
        tv = time.perf_counter() - t0

        t_vals.append(ta)
        t_vecs.append(tv)
        print(f"{B:>7.1f}{lv.n_ll:>8}{len(lv):>9}{lv.n_dropped:>6}"
              f"{ta:>13.2f}{tv:>15.2f}")

    print()
    print("The eigenvector path is what layer weights cost. It is the "
          "single biggest lever on a big grid -- see below.")

    B_grid = np.linspace(BMIN, BMAX, NB)
    B_map = np.linspace(BMIN, BMAX, NB_MAP)
    # both valleys at every point
    lev = 2.0 * np.array(t_vecs)
    # the Fermi-level solve re-solves while it brackets mu; measured ~2x
    map_layers = 2.0 * 2.0 * np.array(t_vecs)
    map_plain = 2.0 * 2.0 * np.array(t_vals)

    print()
    print(f"extrapolated over B = {BMIN:g}..{BMAX:g} T, "
          f"{n_workers}-way parallel:")
    print(f"  levels  {NB:>4} x {NDU:<4}  (layer weights, so eigenvectors)"
          f"   {_grid_hours(B_grid, NDU, lev, n_workers):7.1f} h")
    print(f"  DOS map {NB_MAP:>4} x {NDU_MAP:<4} with layer resolution      "
          f"   {_grid_hours(B_map, NDU_MAP, map_layers, n_workers):7.1f} h")
    print(f"  DOS map {NB_MAP:>4} x {NDU_MAP:<4} total DOS only            "
          f"   {_grid_hours(B_map, NDU_MAP, map_plain, n_workers):7.1f} h")

    for floor in (2.0, 4.0):
        if floor <= BMIN:
            continue
        g = np.linspace(floor, BMAX, NB_MAP)
        h = _grid_hours(g, NDU_MAP, map_layers, n_workers)
        print(f"  ... same map but starting at B = {floor:g} T       "
              f"          {h:7.1f} h")

    print()
    why = ("the chiral band goes as k^N" if p.stacking == "ABC" else
           "the heaviest Bernal block is flat")
    print(f"The low-field end dominates: {why}, so a")
    print("fixed window holds many more levels and the basis grows. Raising")
    print("BMIN or dropping the layer resolution are the two cheap ways to")
    print("cut this.")
    if p.stacking == "ABA":
        print()
        print("Note: ABA is not on the fast eigenvalue-only solver path (see")
        print("landau.FAST_SAFE), so a total-DOS-only map costs the same as a")
        print("layer-resolved one here, where for ABC it is ~4x cheaper.")


if __name__ == "__main__":
    main()
