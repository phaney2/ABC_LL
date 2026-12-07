"""Landau levels and density of states for ABC (rhombohedral) multilayer
graphene in a perpendicular magnetic field and a vertical displacement field.

The layer count is a free parameter on :class:`ABCParams`::

    from abc_ll import DEFAULT
    P6 = DEFAULT.with_(n_layers=6)
"""

from .params import (ABCParams, DEFAULT, ZHANG2010, layer_potentials, nphi,
                     site_labels, stack_couplings, to_cm2, to_m2)
from .models import MODELS, canonical, layer_of, n_bands, top_layer
from .landau import solve_auto, solve_levels, converged_levels, suggest_n_ll, Levels
from . import bands, dos, models

__all__ = [
    "ABCParams",
    "DEFAULT",
    "ZHANG2010",
    "layer_potentials",
    "site_labels",
    "stack_couplings",
    "nphi",
    "to_cm2",
    "to_m2",
    "MODELS",
    "canonical",
    "layer_of",
    "n_bands",
    "top_layer",
    "solve_auto",
    "solve_levels",
    "converged_levels",
    "suggest_n_ll",
    "Levels",
    "bands",
    "dos",
    "models",
]
