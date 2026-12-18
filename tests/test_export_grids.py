"""The levels and zero-field exports must land on the same dU axis.

`matlab/plot_abc_slider.m` puts the two files side by side and steps one
slider index through both, so it compares their dU axes at 1e-9 and refuses
to run if they differ.  That coupling is invisible from either exporter on
its own, which is how it broke: each script carried its own ``NDU`` default,
21 in `export_for_matlab.py` against 41 in `export_zerofield.py`, and the
pair silently stopped loading.

`_cli.du_axis` is now the single definition.  These tests check both that it
behaves and that both exporters actually go through it -- the second is the
part that stops the drift coming back, since a future edit could easily
reintroduce a bespoke grid in one script and nothing else would notice.
"""

from __future__ import annotations

import importlib
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import _cli  # noqa: E402


def _import_exporters(argv, env, monkeypatch, tmp_path):
    """Import both exporters under a controlled argv/environment.

    They parse the command line and read their settings at *import* time,
    so the only way to exercise them as a pair is to re-import them with
    argv patched.  ABC_DATA is redirected at a tmp_path so importing cannot
    touch the real data tree -- `_cli` creates the directory on import.
    """
    monkeypatch.setattr(sys, "argv", ["prog"] + list(argv))
    for k in ("NDU", "DU_REFINE_LEV", "DU_MAX", "DU_FINE", "NLAYERS",
              "MODEL", "SCREENING", "STACKING"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("ABC_DATA", str(tmp_path))

    out = []
    for name in ("_cli", "export_for_matlab", "export_zerofield"):
        mod = importlib.import_module(name)
        out.append(importlib.reload(mod))
    return out[1], out[2]


@pytest.mark.parametrize("argv", [["full"], ["full", "6"],
                                  ["full_minimal", "4"]])
def test_both_exporters_share_the_du_axis(argv, monkeypatch, tmp_path):
    lev, zf = _import_exporters(argv, {}, monkeypatch, tmp_path)
    assert np.array_equal(lev.DU_LEVELS, zf.DU_LEVELS), (
        f"{argv}: levels dU axis has {len(lev.DU_LEVELS)} points, "
        f"zero-field has {len(zf.DU_LEVELS)}")


@pytest.mark.parametrize("env", [{"NDU": "13"},
                                 {"DU_REFINE_LEV": "3"},
                                 {"NDU": "25", "DU_REFINE_LEV": "2"}])
def test_overrides_reach_both_exporters(env, monkeypatch, tmp_path):
    """An override must move both axes or neither -- the drift, again."""
    lev, zf = _import_exporters(["full"], env, monkeypatch, tmp_path)
    # Copy: reloading below rebinds the attribute on the *same* module
    # object, so holding the module and reading it afterwards compares a
    # value with itself and passes no matter what.
    overridden = np.array(lev.DU_LEVELS)
    assert np.array_equal(overridden, zf.DU_LEVELS)

    base, _ = _import_exporters(["full"], {}, monkeypatch, tmp_path)
    assert not np.array_equal(overridden, np.array(base.DU_LEVELS)), (
        f"{env} did not change the axis at all")


def test_default_base_step_is_10_meV_at_three_layers():
    """41 points over +-du_max is the 10 meV step the refine logic assumes.

    `export_for_matlab.py` justifies its separate map refine factor by the
    levels base step being 10 meV and the map's 1.667 meV.  That reasoning
    is only true at NDU = 41; it is what caught the regression to 21.
    """
    assert _cli.NDU_LEVELS == 41
    _, du_max, _ = _cli.gate_axis(3)
    step = 2.0 * du_max / (_cli.NDU_LEVELS - 1) * 1e3
    assert step == pytest.approx(9.96, abs=0.05), f"{step:.3f} meV"


def test_axis_is_symmetric_and_spans_the_gate_range():
    for n in (3, 6):
        du = _cli.du_axis(n)
        _, du_max, _ = _cli.gate_axis(n)
        assert du[0] == pytest.approx(-du_max)
        assert du[-1] == pytest.approx(+du_max)
        assert np.allclose(du, -du[::-1]), "dU axis is not symmetric"
        assert np.all(np.diff(du) > 0), "dU axis is not increasing"
