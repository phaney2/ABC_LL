# Trilayer-only MATLAB scripts

**These scripts assume three layers and were not updated when the layer
count became a free parameter.** They are kept because they still work for
the trilayer, but they will not read a six-layer file correctly.

Each of them fails *silently* rather than loudly if handed one, which is why
they are quarantined here rather than left alongside the live tools:

* they index `layer_weight(..., 3)` for the top layer, which is layer 3 of 6
  in a six-layer file — a middle layer, plotted under a "top layer" label;
* they hardcode the Landau filling sequence `nu = ±6, 10, 14, ...`, which is
  `±12, 16, 20, ...` for six layers;
* they build filenames as `levels_<model>.mat`, which no longer exists — the
  layer count is now always in the name (`levels_full_3L.mat`).

The last point means that in practice they error out on a missing file
rather than mislead you. That is luck, not design.

## What to use instead

The four tools in `matlab/` are layer-count aware. Set `nlayers` at the top
of each:

| live tool | what it does |
|---|---|
| `plot_abc.m` | Landau fan (`Edos`) and DOS at E_F over (B, dU) (`ndos`) |
| `plot_abc_slider.m` | bands + DOS with a dU slider, model toggle |
| `plot_dos_shifted.m` | DOS vs gate filling, shifted to the Fermi level |
| `plot_gatemap.m` | gate map at fixed field, live broadening |

They share two helpers, also in `matlab/`:

* `abc_datafile.m` — builds the filename and checks the file's own
  `n_layers` against the one you asked for.
* `abc_nu_lines.m` — computes the fan lines from the layer count.

## Reviving one of these

Three changes, in this order:

1. Add an `nlayers` setting and load through `abc_datafile('levels', tag,
   nlayers)` instead of building the path by hand.
2. Replace the literal `3` in every `layer_weight(..., 3)` /
   `dos_layer(..., 3)` with `nlayers`.
3. Replace any hardcoded `nu` line list with `abc_nu_lines(nlayers)`.

`plot_dos_energy_vs_B.m` additionally hardcodes the layer *names*
(`'layer 1 (bottom)'`, `'layer 2 (middle)'`, `'layer 3 (top)'`) in a
three-panel tiled layout, so it needs its figure layout generalised too.

`plot_semiclassical.m` and `plot_semiclassical_compare.m` read the
semiclassical Onsager export, which has its own unresolved conduction-band
problem — see `NOTES_semiclassical_sign.md`. Generalising them to N layers
would not make that any more trustworthy.
