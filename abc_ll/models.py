"""The model hierarchy: canonical names and the handful of facts that depend
only on which model you picked and how many layers there are.

Both `bands` (zero field) and `landau` (finite field) implement the same six
models, so the vocabulary lives here rather than in either of them.

Naming
------
The full model is ``full`` -- a ``2N x 2N`` matrix.  It used to be called
``six_band``, which stopped being true the moment the layer count became a
free parameter; the old names are kept as input aliases so nothing that
spells it the old way breaks, but ``full`` is what gets written into files
and error messages.

``two_band_*`` keeps its name: those models really are 2x2 at every ``N``.
They exist **only for ABC**: a Bernal stack has one non-dimer site per
layer, so its low-energy subspace is ``N``-dimensional and there is nothing
for a two-band projection to project onto.  :func:`require_for` is the gate,
and every builder calls it.
"""

from __future__ import annotations

from . import stacking as _stacking

#: Canonical model keys.
MODELS = (
    "two_band_minimal",         # chiral (v pi^dg)^N touching + rigid du/2
    "two_band",                 # + the corrections of the same order
    "two_band_folded",          # exact Loewdin folding of the full model
    "two_band_folded_minimal",  # ditto, gamma0/gamma1 only
    "full_minimal",             # full 2N x 2N, gamma0 and gamma1 only
    "full",                     # full 2N x 2N, gamma0..gamma4 and delta
)

#: Accepted spellings that are not the canonical key.  ``six_band`` predates
#: the layer count being free; ``6band``/``2band`` are the short forms the
#: MATLAB scripts and the exporters take on the command line.
#:
#: ``2band`` deliberately resolves to ``two_band_minimal``, not to the
#: extended ``two_band``: the extended model is unusable at finite Landau
#: index (see `landau.h_two_band`), and the MATLAB side has always mapped it
#: this way.  `scripts/export_for_matlab.py` used to disagree and resolve
#: ``2band`` to the extended model; that was a bug.
ALIASES = {
    "six_band": "full",
    "six_band_minimal": "full_minimal",
    "6band": "full",
    "6band_minimal": "full_minimal",
    "2band": "two_band_minimal",
    "2band_minimal": "two_band_minimal",
    "2band_folded": "two_band_folded",
    "chiral": "two_band_minimal",
}

#: Models whose Hamiltonian is dense (the folding inverts the dimer block, so
#: the result couples all Landau indices) and must use a dense eigensolver.
DENSE_MODELS = frozenset({"two_band_folded", "two_band_folded_minimal"})

#: The full 2N x 2N models, as opposed to the 2x2 effective ones.
FULL_MODELS = frozenset({"full", "full_minimal"})


def canonical(model: str) -> str:
    """Resolve an alias to a canonical model key, or raise."""
    m = ALIASES.get(model, model)
    if m not in MODELS:
        raise ValueError(
            f"unknown model {model!r}; expected one of {MODELS} "
            f"(or an alias: {sorted(ALIASES)})")
    return m


def require_for(model: str, p) -> str:
    """Resolve ``model`` and reject it if ``p.stacking`` has no such model.

    Called at the top of every Hamiltonian builder in `bands` and `landau`,
    so a two-band model under Bernal stacking fails where it is asked for
    rather than producing a 2x2 matrix that assembles, diagonalises and
    plots perfectly happily while describing a different system.
    """
    m = canonical(model)
    _stacking.require_model(getattr(p, "stacking", "ABC"), m)
    return m


def is_full(model: str) -> bool:
    """True for the ``2N x 2N`` models."""
    return canonical(model) in FULL_MODELS


def is_minimal(model: str) -> bool:
    """True if the model keeps only gamma0 and gamma1."""
    return canonical(model).endswith("minimal")


def n_bands(model: str, n_layers: int) -> int:
    """Number of sublattice components: ``2*n_layers`` for the full models."""
    return 2 * int(n_layers) if is_full(model) else 2


def layer_of(model: str, n_layers: int) -> tuple:
    """Which layer each sublattice component belongs to, 0-indexed.

    Layer 0 is the bottom (on-site potential ``-dU/2``), layer
    ``n_layers - 1`` the top.  In the full basis ``(A1,B1,A2,B2,...)`` that is
    just ``s // 2``; the two-band models keep only ``A1`` (bottom) and ``BN``
    (top).
    """
    n = int(n_layers)
    if is_full(model):
        return tuple(s // 2 for s in range(2 * n))
    return (0, n - 1)


def top_layer(n_layers: int) -> int:
    """Index of the top layer -- the one at ``u = +dU/2``."""
    return int(n_layers) - 1


def params_for(model: str, p):
    """The parameter set a model should be evaluated with.

    The ``*_minimal`` models switch off the remote hoppings and the dimer
    on-site shift.  Centralised here so a caller cannot pair a minimal model
    with a full parameter set by accident -- which silently gives a spectrum
    belonging to neither.
    """
    return p.minimal() if is_minimal(model) else p
