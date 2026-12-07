"""Shared command-line handling for the exporters.

Every exporter takes the same two things -- which model, and how many layers
-- and they have to agree on how those are spelled or the MATLAB side loads
the wrong file.  So it is done once, here.

    python3 scripts/export_for_matlab.py full
    NLAYERS=6 python3 scripts/export_for_matlab.py full
    python3 scripts/export_for_matlab.py full 6

The model may be given as the first positional argument or as ``MODEL`` in
the environment, in any of the spellings `abc_ll.models` accepts (``full``,
``six_band``, ``6band``, ``2band``, ...).  The layer count may be the second
positional argument or ``NLAYERS``; it defaults to 3.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from abc_ll import dos, models  # noqa: E402
from abc_ll.params import DEFAULT  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: Output directory for every export.  Created on import, because `data/` is
#: gitignored and so absent from a fresh checkout -- an exporter that only
#: found out at its closing `savemat` would throw away the whole grid it had
#: just spent hours computing.
CACHE = os.path.join(HERE, "data")
os.makedirs(CACHE, exist_ok=True)


def parse(default_model="full", argv=None):
    """Return ``(model, params)`` from the command line and environment.

    ``params`` already has the right layer count and is reduced with
    :meth:`ABCParams.minimal` when the model is a minimal one, so callers
    never have to remember to pair those correctly.
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    pos = [a for a in argv if not a.startswith("-")]

    raw = pos[0] if pos else os.environ.get("MODEL", default_model)
    # tolerate `MODEL=full` as a positional, which is what you get from
    # typing the env-var form in a shell that does not support prefixes
    raw = raw.split("=", 1)[1] if raw.startswith("MODEL=") else raw
    try:
        model = models.canonical(raw)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    if len(pos) > 1:
        n_layers = int(pos[1])
    else:
        n_layers = int(os.environ.get("NLAYERS", 3))
    if n_layers < 1:
        raise SystemExit(f"NLAYERS must be at least 1, got {n_layers}")

    p = DEFAULT.with_(n_layers=n_layers)
    return model, models.params_for(model, p)


def banner(model, p, what):
    return (f"{model} ({p.n_layers} layers, {p.n_sites}-site basis): {what}")


#: Half-width of the refined dU window at the trilayer, eV.  Scaled by
#: ``(N-1)/2`` below so that it spans the same *density* range at every
#: layer count -- a fixed number of eV would shrink in density terms
#: exactly as fast as the lever arm weakens.
DU_FINE_ANCHOR = 0.0714


def gate_axis(n_layers, screening=1.0):
    """Return ``(gate, du_max, du_fine)`` for an export.

    One function, because the levels file and the zero-field file have to
    land on *identical* dU grids -- `plot_abc_slider.m` compares the two
    axes at 1e-9 and refuses to run if they differ -- and because the
    range is no longer a constant that can simply be repeated in both.

    The range comes from the back-gate capacitance via
    :func:`abc_ll.dos.backgate`, so it grows with the layer count: the
    same displacement field dropped across ``N-1`` gaps is a larger
    potential difference.  Hardcoding the trilayer's 0.2 eV would cover
    only 40% of the accessible range at six layers.

    ``screening`` scales the lever arm but deliberately **not** the grid.
    It is a relabelling of the gate axis, and letting it move the dU range
    would desynchronise the two exporters whenever it was set.

    ``DU_MAX`` and ``DU_FINE`` in the environment override either.
    """
    gate = dos.backgate(n_layers=n_layers, screening=screening)
    unscreened = dos.backgate(n_layers=n_layers).du_max
    du_max = float(os.environ.get("DU_MAX", unscreened))
    du_fine = float(os.environ.get(
        "DU_FINE", DU_FINE_ANCHOR * (n_layers - 1) / 2.0))
    return gate, du_max, du_fine
