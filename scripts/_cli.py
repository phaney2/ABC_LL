"""Shared command-line handling for the exporters.

Every exporter takes the same three things -- which model, how many layers,
and which stacking -- and they have to agree on how those are spelled or the
MATLAB side loads the wrong file.  So it is done once, here.

    python3 scripts/export_for_matlab.py full
    NLAYERS=6 python3 scripts/export_for_matlab.py full
    python3 scripts/export_for_matlab.py full 6
    python3 scripts/export_for_matlab.py full 4 ABA
    STACKING=ABA python3 scripts/export_for_matlab.py full 4

The model may be given as the first positional argument or as ``MODEL`` in
the environment, in any of the spellings `abc_ll.models` accepts (``full``,
``six_band``, ``6band``, ``2band``, ...).  The layer count may be the second
positional argument or ``NLAYERS``; it defaults to 3.  The stacking may be
the third positional argument or ``STACKING``; it defaults to ``ABC``, and
``ABAB``/``bernal``/``rhombohedral`` are accepted spellings.

A ``two_band_*`` model under ABA is rejected here, before any work is done:
a Bernal stack has one non-dimer site per layer, so its low-energy subspace
is ``n_layers``-dimensional and there is nothing to project onto.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from abc_ll import dos, models, stacking  # noqa: E402
from abc_ll.params import DEFAULT  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: Output directory for every export.  ``ABC_DATA`` in the environment wins;
#: otherwise the repository's own ``data/``.
#:
#: The environment variable is the whole point: generated data is meant to
#: live outside the repository (see the machine-wide CLAUDE.md), and the
#: MATLAB side resolves the *same* variable in ``matlab/abc_datafile.m``, so
#: the two halves of the pipeline cannot end up reading and writing
#: different trees.  Change both together.
#:
#: Created on import, because the directory is absent from a fresh checkout
#: -- an exporter that only found out at its closing `savemat` would throw
#: away the whole grid it had just spent hours computing.
CACHE = os.environ.get("ABC_DATA") or os.path.join(HERE, "data")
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

    raw_stack = pos[2] if len(pos) > 2 else os.environ.get("STACKING", "ABC")
    raw_stack = (raw_stack.split("=", 1)[1]
                 if raw_stack.upper().startswith("STACKING=") else raw_stack)
    try:
        stack = stacking.canonical(raw_stack)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    # Fail here rather than three hours into a grid.
    try:
        stacking.require_model(stack, model)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    p = DEFAULT.with_(n_layers=n_layers, stacking=stack)
    return model, models.params_for(model, p)


def banner(model, p, what):
    return (f"{model} ({p.stacking}, {p.n_layers} layers, "
            f"{p.n_sites}-site basis): {what}")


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


# ----------------------------------------------------------------------
#                              progress
# ----------------------------------------------------------------------
#
# A six-layer export runs for hours and used to print nothing at all
# between its opening banner and its closing line.  That silence is not
# harmless: with no output, "is it still working?" can only be answered
# from the process table, and a snapshot of that is easy to misread -- a
# run was once killed two hours in because the parallel phase had finished
# and the single-threaded tail looked like a hang.
#
# Reporting is by *fraction of the work done*, not on a timer, so a line
# always means the same thing however long the job is: twenty lines, one
# every 5%, whether that is five minutes apart or twenty.

#: One progress line every this fraction of the total work.
#:
#: Deliberately NOT an environment variable.  It is not a physics
#: parameter, nothing downstream depends on it, and no run should ever
#: differ from another because of it.
PROGRESS_FRACTION = 0.05


def hms(seconds):
    """Seconds as h:mm:ss; ``--:--:--`` when not a finite duration."""
    if seconds != seconds or seconds in (float("inf"), float("-inf")) \
            or seconds < 0:
        return "--:--:--"
    s = int(seconds)
    return f"{s // 3600:d}:{(s // 60) % 60:02d}:{s % 60:02d}"


def progress(it, total, what):
    """Pass ``it`` through, printing a line every 5% of ``total``.

    ``total`` is how many items the loop will produce: the flattened
    ``(B, dU)`` grid for the levels and DOS-map exports -- field
    outermost, dU inner -- and the dU axis for the zero-field one.  So
    the percentage is a true fraction of the work, not a guess from a
    clock.

    Wraps the pool iterator rather than replacing it, so the parallel
    structure is untouched: `ProcessPoolExecutor.map` yields in
    submission order as chunks complete, which is what makes the count
    meaningful.

    Elapsed and a linear ETA come along for free.  The ETA is
    *pessimistic early*: the field axis is outermost and its low-field
    end costs far more per point, so the rate climbs as the job runs.
    """
    every = max(1, int(round(total * PROGRESS_FRACTION)))
    t0 = time.perf_counter()
    for i, item in enumerate(it, 1):
        yield item
        if i % every and i != total:
            continue
        el = time.perf_counter() - t0
        eta = (total - i) * el / i if i else float("inf")
        print(f"    {what} {i}/{total} ({100.0 * i / total:5.1f}%)"
              f"  elapsed {hms(el)}  eta {hms(eta)}", flush=True)


def step(msg):
    """Announce a serial phase.

    These are the ones that look like a hang: the pool has shut down, so
    the machine drops to one busy core, and array assembly plus `savemat`
    of a multi-hundred-MB file can run for many minutes with nothing on
    screen.  Say what is happening and when it started.
    """
    print(f"    [{time.strftime('%H:%M:%S')}] {msg}", flush=True)


#: Base point count for the dU axis of the *levels* and *zero-field* files,
#: and its refinement factor.
#:
#: 41 gives a 10 meV base step at N = 3 (the axis spans +-du_max = +-0.199
#: eV, so 0.3983/40 = 9.96 meV).  That is the number the refine-factor
#: reasoning in `export_for_matlab.py` is written against.
#:
#: THIS LIVES HERE, ONCE, ON PURPOSE.  Both exporters used to carry their
#: own NDU default and they drifted -- 21 in the levels file against 41 in
#: the zero-field file -- which silently coarsened the levels dU axis and
#: made `plot_abc_slider.m` refuse the pair, since it compares the two axes
#: at 1e-9.  `gate_axis` already centralised du_max and du_fine for exactly
#: this reason; leaving NDU out was the gap.  Do not reintroduce a
#: per-script default.
NDU_LEVELS = 41
DU_REFINE_LEVELS = 1


def du_axis(n_layers):
    """The dU grid shared by the levels and zero-field exports.

    One definition, so the two files land on *identical* axes --
    `matlab/plot_abc_slider.m` compares them at 1e-9 and refuses to run if
    they differ.  ``NDU`` and ``DU_REFINE_LEV`` in the environment override
    the count and the refinement; both exporters see the same override
    because they both come through here.

    Deliberately takes no ``screening``: it does not enter ``du_max`` or
    ``du_fine`` (see `gate_axis`), and accepting it would be one more way
    for the two callers to disagree.
    """
    _, du_max, du_fine = gate_axis(n_layers)
    n = int(os.environ.get("NDU", NDU_LEVELS))
    refine = int(os.environ.get("DU_REFINE_LEV", DU_REFINE_LEVELS))
    return dos.du_grid(n, du_max=du_max, fine=du_fine, refine=refine)
