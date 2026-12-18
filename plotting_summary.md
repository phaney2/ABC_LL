# MATLAB plotting scripts

> **Layer count.** Every live tool now has an `nlayers` setting at the top,
> and every data filename carries it (`levels_full_6L.mat`). `abc_datafile.m`
> builds the name and checks it against the `n_layers` inside the file.
> Scripts that were not generalised are in `matlab/trilayer_only/`.

> **Stacking.** Every live tool also has a `stacking` setting, `'ABC'`
> (rhombohedral, the default) or `'ABA'` (Bernal). It picks the data file and
> goes into the figure title, on the same argument as `nlayers` -- a plot that
> does not say which stack it is can be silently wrong. **Only ABA filenames
> carry a tag** (`levels_ABA_full_4L.mat`); an untagged name is ABC, which is
> what every file generated before this change is. `abc_datafile.m` checks the
> `stacking` field inside the file too, and treats a file that has no such
> field as ABC. Its signature is now
> `abc_datafile(kind, tag, nlayers, suffix, stacking)` -- pass `''` for
> `suffix` if you want the stacking and have no suffix.
>
> Setting `stacking = 'ABA'` drops `'2band'` from the model popup: a Bernal
> stack has one non-dimer site per layer, so its low-energy subspace is
> `nlayers`-dimensional and there is no two-band model to generate. Only
> `'6band'` and `'6band_minimal'` exist there.

> **Where the data is.** All four live tools load through `abc_datafile.m`,
> which reads the environment variable `ABC_DATA` and falls back to the
> repository's own `data/` when it is unset. The Python exporters resolve the
> same variable, so the two halves cannot drift onto different trees. Set it
> before starting MATLAB, or from inside:
> `setenv('ABC_DATA', fullfile(getenv('WRK_DATA'), 'ABC_LL'))`. The paths written
> `data/...` below mean "whatever `ABC_DATA` resolves to". See README,
> "Where the data goes".
>
> The superseded scripts in `matlab/trilayer_only/` build their own paths and
> ignore `ABC_DATA`.

Three tools, all reading `.mat` files written by the Python side. They overlap
deliberately: each answers a different question about the same spectrum.

| script | question it answers | x / y | field |
|---|---|---|---|
| `plot_abc.m` | the Landau fan | E vs B, **or** filling vs B | all |
| `plot_abc_slider.m` | how the fan evolves with dU | E vs B | all |
| `plot_dos_shifted.m` | what the Fermi level sits in | E vs filling | one, editable |

All three take a `model` of `'6band'`, `'6band_minimal'` or `'2band'`, with a
settings block at the top and no arguments. Under `stacking = 'ABA'` only the
first two exist.

---

## plot_abc.m

A script. Two modes, chosen by `datatoplot`:

- **`'Edos'`** — DOS against energy (y) and field (x) at one `DU_PLOT`. Reads
  `data/levels_<tag>_<N>L.mat` and builds the DOS here from raw levels, so `GAMMA0`
  is a live knob.
- **`'ndos'`** — DOS at the Fermi level against gate filling (x) and field (y).
  Reads `data/dosmap_<tag>_<N>L_g<gamma>meV.mat`. The broadening is **baked into
  that file** (finding E_F needs a linewidth), so `GAMMA0` does nothing here;
  `MAP_GAMMA0` picks which file to load instead.

Settings: `datatoplot`, `model`, `GAMMA0`, `MAP_GAMMA0`, `SCALING`,
`LINESHAPE`, `DU_PLOT`, `E_LIM`, `B_LIM`, `NORMALISE`, `SCREENING`,
`TOP_LAYER`, `NU_LINES`, `LOGSCALE`, `DECADES`.

`NORMALISE` divides each field by its own median. The oscillations ride on a
large smooth background and the fan is invisible without it.

## plot_abc_slider.m

A function (the callbacks need closures). A 2x2 panel at one dU, with a slider
that steps dU through the values in the file and a popup to switch model:

```
zero-field bands        zero-field DOS
Landau DOS: total       Landau DOS: top layer
```

Reads `data/levels_<tag>_<N>L.mat` and `data/zerofield_<tag>_<N>L.mat`, which share a dU
grid so one slider index means the same thing in both. The DOS is rebuilt from
raw levels on every slider move, so `GAMMA0` is live; `N_E = 1200` keeps it
responsive.

`GATE_D = 300e-9` and `GATE_EPS = 3.9` exist **only** to put a gate voltage in
the title. Nothing in the physics depends on them.

## plot_dos_shifted.m

A function. DOS against energy (x) and gate filling (y) at one field, with each
row shifted by its own chemical potential so **E = 0 is the Fermi level at
every gate**. The field is an editable box; it snaps to the nearest field in
the file and reports what it snapped to.

Reads `data/levels_<tag>_<N>L.mat` only. mu is solved here rather than read from the
DOS map: for each dU the broadened DOS is integrated up from charge neutrality
until it reaches the gate density. That avoids interpolating between two files
with different B and dU grids.

When E_F lands in a gap the integral is flat and mu is not pinned; `mu_at`
takes the middle of the flat stretch, so E = 0 plots mid-gap rather than on the
peak at the gap's lower edge.

Known limitation: the y axis has only as many rows as the dU grid in
`levels_<tag>_<N>L.mat` (41 at the time of writing), which shows as coarse banding.
The DOS maps have a much finer dU grid but store no levels, so they cannot be
used here. Fixing it means regenerating the levels file on a denser dU grid.

---

## Details that are easy to get wrong

**`'2band'` means the *minimal* two-band model**, not the extended one. The
extended model's dU correction is second-order Schrieffer-Wolff and scales as
`omega^2 n/(2 gamma1^2)` under minimal substitution -- about 0.054 per Landau
index at 12 T. It cancels the leading term near n = 18 and changes sign beyond
it, thinning the fan by ~40%. Measured in 70-120 meV at 12 T, dU = 150 meV:
Onsager predicts 7.2 levels, the minimal model gives 7, the extended one 4.

**`SCREENING` scales the filling axis only -- never `n_m2`.** The constant-nu
line slope is `A = fl(end)/n_m2(end)`, so scaling `fl` alone lets `A` pick the
factor up and the lines stay on the gaps. Scaling both cancels it out of `A`
and the lines no longer track the fan. This has already been got wrong once.

The factor is a fudge, not a calculation: it rescales the reported gate label,
while the density the data was computed at is the bare `n = kappa*dU`. 3.5 is
the self-consistent Thomas-Fermi estimate. It appears separately in
`plot_abc.m` and `plot_abc_slider.m` -- change both together.

**`NU_LINES = abc_nu_lines(nlayers)`**, not multiples of 4 and not a constant:
at `nlayers = 3` it is `+-(6,10,14,...)`, at `nlayers = 6` it is
`+-(12,16,20,...)`. The lowest Landau
level of ABC trilayer is 3-fold degenerate in orbital index (n = 0,1,2), so
with spin and valley the zero-mode multiplet holds 12 states and straddles
neutrality, spanning nu = -6 to +6. The first gap is at +-6 and every level
above it is the usual 4-fold.

It takes **no stacking argument**, and that is deliberate rather than an
oversight: an N-layer Bernal stack also has N zero modes (floor(N/2)
bilayer-like blocks with two each, plus one from a monolayer-like block when N
is odd), so the sequence is identical. What differs is how a field splits that
multiplet -- and a Bernal stack above N = 2 barely gaps at all (1.5-7.7 meV at
N = 3 and 4, negative at several dU for N = 5 and 6, against 39-141 meV for ABC
at N = 3), while at odd N it also splits the valleys at dU = 0. So on a Bernal
map the lines mark where gaps *may* open rather than where they do, and you
should expect the minima to be shallow or absent.

**The ndos panel uses `pcolor`, not `imagesc`.** The dU axis of the DOS map is
refined near neutrality (0.42 meV steps inside +-71 meV, 1.67 meV outside), and
`imagesc` reads only the first and last x and assumes even spacing -- it would
spread the dense central third across the whole axis while the nu lines stay at
true coordinates. `pcolor` on cell edges is correct for an uneven grid and
pixel-identical on an even one. `edges()` and `pad()` at the bottom of the file
do this; there is no toolbox dependency.

**Charge neutrality is not at E = 0** for the full model: delta and gamma4 put
it at +6.3 meV at dU = 0, rising to about +14.8 meV. Every export carries
`cnp_eV`; measure filling from it, not from zero. It is exactly zero for the
minimal and two-band models.

**Layers are ordered `[bottom middle top]`**, so the top layer is index 3. It
sits at `u3 = +dU/2`, so it is the one that empties as dU goes negative --
which is why negative dU is interesting when the top layer is the target.
`TOP_LAYER` is a projection, not a separate calculation: level positions do not
move, only their weight in the map.

**Gaussian, not Lorentzian.** Lorentzian 1/E^2 tails make the in-gap DOS depend
on the retained energy range -- it was still drifting at +-0.9 eV.

**Fan lines are straight through the origin** regardless of the Hamiltonian: a
level holds e*B/h states (Streda), and the gate fixes the density independently
of B. Curvature in a fan line is a bug, not physics.

---

## Regenerating the data

```bash
$PY scripts/export_for_matlab.py full 6       # levels_*.mat + dosmap_*.mat
$PY scripts/export_zerofield.py full 6        # zerofield_*.mat (slider)
```

`$PY` is `.venv\Scripts\python.exe` in the repository root -- there is no
`python3` on this machine; see README, "The interpreter". Output lands in
`$ABC_DATA`, or the repository's `data/` if that is unset -- set the same
value here and in MATLAB or the plots will not find the run.

Add a third positional argument for Bernal stacking, which must match the
`stacking` setting in the MATLAB tool that will read it:

```bash
$PY scripts/export_for_matlab.py full 4 ABA   # levels_ABA_*.mat + dosmap_ABA_*
$PY scripts/export_zerofield.py full 4 ABA    # zerofield_ABA_*.mat
```

Model names also accept the short forms. Environment knobs: `BMIN`, `BMAX`,
`NB`, `NDU`, `NB_MAP`, `NDU_MAP`, `DU_FINE`, `DU_REFINE`, `WINDOW`, `GAMMA0`,
`SKIP_LEVELS`, `SKIP_MAP`, `NLAYERS`, `STACKING`.

**The two files share one dU axis, by construction.** `plot_abc_slider.m`
steps one slider index through both, so it compares their dU axes at 1e-9 and
refuses to run if they differ. Both exporters take the axis from
`_cli.du_axis`, so they cannot disagree; `NDU` and `DU_REFINE_LEV` in the
environment override it for both at once. Default is 41 points, a 10 meV base
step at three layers.

> Fixed, was a real bug: the two scripts used to carry separate `NDU`
> defaults, 21 in `export_for_matlab.py` against 41 here, so a plain re-run
> silently coarsened the levels dU axis -- the axis `plot_dos_shifted.m`
> plots against -- and the slider then refused the pair.
> `tests/test_export_grids.py` pins it.

Map filenames carry the linewidth (`dosmap_full_3L_g0.2meV.mat`) because the
map is pre-broadened and is meaningless without knowing the gamma it was built
at. Two broadenings can coexist; `MAP_GAMMA0` selects.
