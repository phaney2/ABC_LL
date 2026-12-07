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

from abc_ll import models  # noqa: E402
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
