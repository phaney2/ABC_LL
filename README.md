# Multilayer graphene: Landau levels in a displacement field (ABC and ABAB)

Landau-level spectra and density of states for multilayer graphene in a
perpendicular magnetic field `B` and a vertical displacement field, at
several controlled levels of approximation.

The package is called `abc_ll` and the parameter class `ABCParams` because
it began as rhombohedral-only.  Both names now mean "multilayer graphene";
renaming them would touch every file and move no physics.

**The number of layers is a free parameter.**  It lives on `ABCParams` as
`n_layers` and defaults to 3:

```python
from abc_ll import DEFAULT, landau
P6 = DEFAULT.with_(n_layers=6)
lv = landau.solve_auto('full', 8.0, 0.1, P6, valley=+1, window=0.12)
```

and on the command line as a second argument or `NLAYERS`:

```
$PY scripts/export_for_matlab.py full 6
```

(`$PY` is the repository's own interpreter -- see
[The interpreter](#the-interpreter); there is no `python3` on this machine.)

`n_layers = 1` is monolayer graphene and `n_layers = 2` is Bernal bilayer;
both fall out of the same builders and are used as exact tests.  See
[Layer count](#layer-count) for what changes with N.

**The stacking order is a free parameter too**, `stacking`, either `"ABC"`
(rhombohedral, the default) or `"ABA"` (Bernal):

```python
P4 = DEFAULT.with_(n_layers=4, stacking="ABA")
```

```
$PY scripts/export_for_matlab.py full 4 ABA
```

It changes considerably more than a label -- the dimer bond alternates, so
there are `n_layers` low-energy sites rather than two and there is no
two-band model at all.  See [Stacking order](#stacking-order).

```
abc_ll/params.py      parameters, constants, unit helpers
abc_ll/landau.py      Landau-level Hamiltonians + banded eigensolver
abc_ll/bands.py       zero-field band structures (validation + band edges)
abc_ll/dos.py         broadening, filling, chemical potential, DOS,
                      layer projection, moire gate calibration
abc_ll/models.py      model names, aliases, per-model layer bookkeeping
abc_ll/stacking.py    ABC vs ABA: names, which sites are dimers, which
                      models exist, the Bernal block decomposition
abc_ll/twoband.py     the extended analytic two-band model
abc_ll/orbital.py     modern-theory orbital magnetization vs mu, per valley
abc_ll/plotstyle.py   plot style and continuous Landau-branch tracing
abc_ll/matio.py       self-describing .mat export for MATLAB
scripts/              exporters and diagnostics; _cli.py parses
                      "<model> <nlayers>" for all of them
scripts/trilayer_only/  superseded / not layer-aware -- see its README
matlab/               the four live plotting tools, base MATLAB
matlab/trilayer_only/   not layer-aware -- see its README
tests/                206 tests -- run these first
figures/              generated output
data/                 generated .mat exports
```

Three more documents: [`CLAUDE.md`](CLAUDE.md) is the short working brief
(conventions, traps, how to work on this); [`plotting_summary.md`](plotting_summary.md)
covers the MATLAB side in detail; [`NOTES_semiclassical_sign.md`](NOTES_semiclassical_sign.md)
records the one open issue.

## Running it

Python 3.13 with **numpy, scipy and matplotlib** -- nothing else, no
packaging step.  `scipy` is not optional: `scipy.linalg.eig_banded` is the
solver and `scipy.io` writes the exports.

### The interpreter

On the Windows workstation there is **no working `python3` or `python` on
PATH** -- the Store stub shadows everything, see the machine-wide
`CLAUDE.md` section 3.  Use the virtualenv in the repository root,
referred to below as `$PY`.  It is repository-relative, so nothing here
names a machine:

```bash
# bash, from the repository root
PY="$PWD/.venv/Scripts/python.exe"        # Windows
PY="$PWD/.venv/bin/python"                # Linux (cluster, WSL2)
$PY scripts/export_for_matlab.py full 6
```

```powershell
# PowerShell, from the repository root
$PY = ".\.venv\Scripts\python.exe"
& $PY scripts\export_for_matlab.py full 6
```

Or activate it once and just say `python`, which is the same thing with
less typing:

```powershell
.\.venv\Scripts\Activate.ps1      # source .venv/bin/activate on Linux
python scripts/export_for_matlab.py full 6
```

The Windows venv is Python 3.13.18 with numpy 2.5.5, scipy 1.18.1 and
matplotlib 3.11.2.  `pyproject.toml` and `uv.lock` are committed, so on a
machine that has no `.venv` yet you do not build one by hand -- see
[Starting from nothing](#starting-from-nothing-a-fresh-machine).

### Starting from nothing: a fresh machine

A clone plus `uv` is everything.  `uv` will fetch Python 3.13 itself if the
machine has none, so there is no separate Python install step.

```bash
git clone https://github.com/phaney2/ABC_LL.git
cd ABC_LL
uv sync --locked --dev          # creates .venv from uv.lock
export ABC_DATA="$HOME/wrk/data/ABC_LL"     # anywhere you like; see below
uv run pytest tests -q          # the acceptance gate -- read the next paragraph
```

```powershell
git clone https://github.com/phaney2/ABC_LL.git
cd ABC_LL
uv sync --locked --dev
$env:ABC_DATA = "$HOME\wrk\data\ABC_LL"
uv run pytest tests -q
```

**What a correct test result looks like.**  `321 passed, 18 failed,
2 skipped`, or `315 passed, 18 failed, 8 skipped` without the optional
semiclassical engine.  **The 18 failures are expected** -- they are all in
`test_regression_n3.py`, which compares against a baseline frozen on
different hardware at `atol = 0`, and they differ by ~4e-13, i.e. BLAS
rounding.  See [The n=3 baseline has
drifted](#the-n3-baseline-has-drifted).  If you see *more* than 18, or any
failure outside `test_regression_n3.py`, something is actually wrong.
Expect slightly different last digits on different hardware; that is the
whole reason those 18 fail here too.

`uv.lock` pins numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2 and pytest
9.2.0.  `requires-python` is `>=3.13,<3.14` because 3.13.18 is the only
version this has been run on.  `tool.uv.package = false`: `abc_ll` is
imported from the repository root rather than installed, since every script
and test puts the root on `sys.path` itself.

After that, `uv run python scripts/...` works from anywhere in the tree and
is interchangeable with the `$PY scripts/...` form used throughout this
file.

#### The six-layer ABC run, specifically

This is the production calculation.  From the repository root:

```bash
uv run python -u scripts/time_one_point.py full 6      # cost probe, seconds
uv run python -u scripts/export_zerofield.py full 6    # companion file, minutes
uv run python -u scripts/export_for_matlab.py full 6   # the long one
```

`full 6` means the six-band model at six layers, rhombohedral -- **no
stacking argument means ABC**, which is what you want here.

| | measured on 32 cores |
|---|---|
| `export_zerofield.py full 6` | minutes |
| `export_for_matlab.py full 6`, levels stage, 160 x 41 | **0.3 h** |
| `export_for_matlab.py full 6`, DOS map, 100 x 289, layer-resolved | **5.4 h** |

Both stages run in one invocation, so budget about **6 hours** end to end
and start it detached.  It writes

```
$ABC_DATA/levels_full_6L.mat          a few hundred MB
$ABC_DATA/dosmap_full_6L_g1meV.mat
$ABC_DATA/zerofield_full_6L.mat
```

Things worth knowing before you launch it:

* **It saturates every core.**  `ProcessPoolExecutor` is used with its
  default worker count, so it will take the whole machine for 6 hours.  On
  a shared box or a scheduler, size the allocation accordingly.
* **Memory is modest** -- the arrays are assembled in one process at the
  end, a few hundred MB, not tens of GB.
* **The low-field end dominates completely.**  Raising `BMIN` is the single
  cheapest lever if you want a quicker answer; dropping the layer
  resolution is the other.
* **The single-threaded tail is not a hang.**  When the solve finishes the
  pool shuts down, CPU drops to near zero, and array assembly plus
  `savemat` of a several-hundred-MB file run on one core for a while.
  Sample CPU twice before concluding anything.  The `[hh:mm:ss]` phase
  lines exist so this question never has to be answered by guesswork.
* **Use `-u`.**  Without it a detached run's log stays empty.
* **Killing the wrapper does not kill the pool.**  Stop the Python
  processes themselves and re-check, or the next run contends with the old
  one.
* Rerunning **overwrites** those three files in place.

To check it worked, the file carries its own provenance:

```bash
uv run python -c "
from scipy.io import loadmat; import os, numpy as np
M = loadmat(os.path.join(os.environ['ABC_DATA'],'levels_full_6L.mat'), squeeze_me=True)
print(M['stacking'], M['n_layers'], M['model'], np.shape(M['energy_meV']))"
```

It should print `ABC 6 full` and the grid shape.  A file with no `stacking`
field predates that convention and is ABC by definition.

Every setting below the model and layer count is passed as an environment
variable, and the examples use the `VAR=value cmd` prefix form, which is
**bash only**.  In PowerShell set them first (`$env:NB = 4`) and remember to
clear them afterwards -- they persist for the rest of the session.

Scripts and tests insert the repository root on `sys.path` themselves, so
they run from any working directory.  The output directories are created on
demand.

### Where the data goes: `ABC_DATA`

**Every generated `.mat` goes to `$ABC_DATA` if that is set in the
environment, and to the repository's own `data/` if it is not.**  Both
halves of the pipeline resolve the same variable -- `scripts/_cli.py` on
the Python side, `matlab/abc_datafile.m` on the MATLAB side -- so the
exporters and the plotting tools cannot drift onto different trees.  It is
read at process start, so set it before launching MATLAB, or from inside
with `setenv`.

```bash
export ABC_DATA="$WRK_DATA/ABC_LL"                 # bash
```
```powershell
$env:ABC_DATA = "$env:WRK_DATA\ABC_LL"             # PowerShell
```
```matlab
setenv('ABC_DATA', fullfile(getenv('WRK_DATA'), 'ABC_LL'))   % MATLAB
```

This is what keeps generated data out of the source tree, which is the
machine-wide layout rule (`wrk/CLAUDE.md` section 7): code under
`projects/`, generated data under `data/`, and **no literal absolute path
anywhere in the repository**.  `$WRK_DATA` is already set on the
workstation, and setting it is the only thing that has to change to run
this on the cluster or under WSL2.

Filenames already carry the model and the layer count
(`levels_full_6L.mat`), so **one directory holds every stack** and there is
no need to separate three- and six-layer output.  If you want runs kept
apart anyway -- two grids, two broadenings -- point `ABC_DATA` at a
subdirectory for the run; nothing else changes.

Two things this does *not* cover.  `figures/` from `plot_spectra.py` still
lands in the repository, and the superseded scripts in
`matlab/trilayer_only/` build their own paths and ignore `ABC_DATA`; both
are left as they are deliberately.

### Order to run things in

Start with the tests (about 4.5 minutes, or 1 minute without the
semiclassical engine -- see [Status](#status)):

```
$PY -m pytest tests -q
```

Then, cheapest first:

```
$PY scripts/calibrate_truncation.py            # artefact counts vs N, both stackings
$PY scripts/time_one_point.py full 6           # cost, before a big grid
$PY scripts/compare_models.py                  # model-error tables
$PY scripts/export_orbital.py full 3           # orbital magnetization, ~2 min
$PY scripts/plot_spectra.py                    # Landau fans -> figures/
$PY scripts/export_for_matlab.py full 6        # levels + DOS map -> .mat
$PY scripts/export_zerofield.py full 6         # companion zero-field file
```

Add a third positional argument for Bernal stacking, e.g.
`$PY scripts/export_for_matlab.py full 4 ABA` -- see
[Stacking order](#stacking-order).

The last two are the long ones -- see [Cost](#layer-count) and measure with
`time_one_point.py` before committing to a grid.  `compare_models.py` is
quick at `N = 3`, but its `two_band_folded` rows invert a dense block, so
at `NLAYERS=6` it is minutes per point; it takes no window environment
variable, so narrow the `window=0.3` default in
`landau_error_decomposition` instead.

### Settings

Model, layer count and stacking are positional
(`<model> <nlayers> <stacking>`) or `MODEL` / `NLAYERS` / `STACKING` in the
environment, on every script.  Everything else is an environment variable;
these are the ones worth knowing:

| | |
|---|---|
| `BMIN`, `BMAX`, `NB`, `NB_MAP` | field axis.  **`BMIN` is the big cost lever** -- the low-field end dominates completely |
| `NDU`, `DU_REFINE_LEV` | the dU axis of the levels **and** zero-field files, which is one shared axis -- see [The shared dU axis](#the-shared-du-axis).  Default 41 points, 10 meV base step at N = 3 |
| `NDU_MAP`, `DU_FINE`, `DU_REFINE` | the DOS map's own, finer dU axis, refined near neutrality |
| `WINDOW` | retained energy window, eV.  The other big lever |
| `GAMMA0`, `SCALING`, `LINESHAPE` | broadening for the DOS map (baked into that file, unlike the levels file) |
| `SCREENING` | gate-axis fudge factor; tags the filename |
| `STACKING` | `ABC` (default) or `ABA`; tags the filename only for `ABA` -- see [Stacking order](#stacking-order).  Rejected together with any `two_band_*` model, at parse time |
| `SKIP_LEVELS`, `SKIP_MAP` | run half of `export_for_matlab.py` -- how to smoke-test it cheaply |
| `ABC_DATA` | where generated `.mat` files are written and read; see [Where the data goes](#where-the-data-goes-abc_data).  Not per-script -- the MATLAB side reads it too |
| `DU_LIST`, `MU_MAX`, `NMU`, `KMAX_EV`, `NK`, `ETA`, `CONVERGE` | `export_orbital.py` only -- see [Orbital magnetization](#orbital-magnetization) |

Each script's docstring lists its own full set.  A fast end-to-end check of
the six-layer pipeline -- tiny grid, high field, both products -- which
writes real `.mat` files in well under a minute:

```
NB=4 NDU=3 NB_MAP=3 NDU_MAP=3 BMIN=8 $PY scripts/export_for_matlab.py full 6
```

Delete the two files it writes afterwards, or leave them: the real run
overwrites them, since the filename does not record the grid.

### Watching a long run

A six-layer export runs for hours.  Every solve loop prints a line each
**5% of the work done** -- twenty lines per job, whatever its size -- and
each serial phase announces itself:

```
    levels 18750/75000 ( 25.0%)  elapsed 0:31:04  eta 1:33:12
    [15:52:11] solve finished; assembling arrays (single-threaded from here)
    [15:58:40] writing .../levels_full_6L.mat (up to 284 levels per point)
```

The unit is the loop's own iteration count, so the percentage is real
rather than a guess from a clock: the flattened `(B, dU)` grid for the
levels and DOS-map exports -- field outermost, dU inner -- and the dU
axis for the zero-field one.  There is **no setting** for this; it is not
a physics parameter and no two runs should differ by it.

Two things to know before concluding a run has died:

* **The ETA is pessimistic early.**  The field axis is outermost and its
  low-field end costs far more per point, so the rate climbs as it goes.
  The percentage is exact; only the ETA drifts.
* **The tail is single-threaded and can last many minutes.**  When the
  pool shuts down the worker processes *disappear* and the machine drops
  to one busy core, while array assembly and `savemat` of a several
  hundred MB file run to completion.  An empty process table and ~2% CPU
  at that stage are normal, not a hang -- the `[hh:mm:ss]` markers above
  are there so you do not have to guess.  A run was once killed two hours
  in for exactly this misreading.

## Status

341 tests in seven files.  Measured 2026-12-18 with the semiclassical engine
present: **321 pass, 18 fail, 2 skip** in 5.5 minutes.  All 18 failures are
in `test_regression_n3.py` and all pre-existing -- see [The n=3 baseline has
drifted](#the-n3-baseline-has-drifted) immediately below.  The count was
214 pass / 18 fail before ABAB stacking was added; the 109 new tests are
`tests/test_bernal.py`, and **the 18 did not move**, which is the check
that the rhombohedral path is untouched bit for bit.
`tools/diag_abc_baseline.py` agrees: worst relative difference still
4.351e-13.

### The n=3 baseline has drifted

`test_regression_n3.py` compares against `tests/data/baseline_n3.npz` with
`atol = 0`, so it fails identically for a 1-ULP wobble and for broken physics.
It is currently the former.  `tools/diag_abc_baseline.py` (run it with **this
repository's** interpreter, not `sci`) separates the two:

```
20 quantities differ.  worst relative = 4.351e-13,  worst ULP = 3159
```

against `eps = 2.22e-16`.  The affected quantities are almost entirely
`two_band_folded`, which inverts a dense block and so accumulates rounding
that depends on the BLAS build and its threading.  The cause is already on
record in the 96f914d commit message: the baseline was frozen **on different
hardware**.  **This is rounding, not changed physics.**

It still wants a decision, which has not been made: either regenerate the
baseline with `tests/make_baseline.py` and record the reason, or give the
`two_band_folded` rows a tolerance instead of `atol = 0`.  Until then the
suite does not come back clean, and a genuine regression would hide among
these 18.

* `tests/test_validation.py` -- the physics, at the default trilayer.
* `tests/test_regression_n3.py` -- asserts, with `atol = 0`, that making
  the layer count free changed **nothing** at `n_layers = 3`, against a
  baseline frozen from the pre-generalisation code
  (`tests/make_baseline.py`).  The extended `two_band` is deliberately
  exempt; it was corrected, see [The extended two-band
  model](#the-extended-two-band-model).
* `tests/test_multilayer.py` -- the layer count itself: monolayer and
  bilayer exactness, structure at N = 1, 2, 3, 4, 6, and the truncation
  caps.
* `tests/test_bernal.py` -- ABAB stacking, against closed forms and
  independent constructions only, never against a stored number: ABA == ABC
  at N <= 2, the exact `2cos(m*pi/(N+1))` block decomposition at B = 0 and
  in a field, the zero-mode count, the inversion/valley-degeneracy split at
  odd N, the dimer and gamma5 bookkeeping, the model guards, and why ABA
  stays off the fast solver path.  105 tests, 17 s.
* `tests/test_semiclassical.py` -- the Onsager route, including the two
  settled conventions (`Bmultiplier = 1`, `vol_M`).
* `tests/test_orbital.py` -- orbital magnetization, by exact symmetries and
  exactly known integers only: time reversal, inversion, the valley Chern
  number, and the quantized gap slope -- plus the six-layer band overlap.
  18 tests, 31 s.

**`321 passed, 18 failed, 2 skipped` (about 5.5 minutes) is the number with
the semiclassical engine present.  Without it six more tests skip, in about
a minute, and that is correct, not a failure.**  The engine is an external
tree (see [Semiclassical Onsager fan](#semiclassical-onsager-fan)); nothing
in this repository ships it, `abc_ll/semiclassical.py` looks for it at
`ABC_SEMICLASSICAL_DIR`, and the six tests that need it skip with a
message naming the path they wanted.  Everything else -- the Landau
solver, the DOS stage, the exporters -- is self-contained.

`data/` and `figures/` are gitignored -- large (one export is 75 MB) and
fully reproducible.  The export pipeline writes the charge-neutrality
energy (`cnp_eV`) itself, so a run from a clean checkout needs no extra
step.

## Conventions

* Energies in **eV**, lengths in **m**, densities in **m^-2**.
* Sublattice basis `(A1, B1, A2, B2, ..., AN, BN)`, layer-major, A before B,
  for **both** stackings.
  Rhombohedral stacking makes the dimer pairs `(B(i), A(i+1))`, so the
  low-energy sites are the chain ends `A1` and `BN`, and `A(i)` sits
  directly below `B(i+2)` -- those pairs carry `gamma2`.  Bernal stacking
  alternates the dimer bond, so there is one dimer and one non-dimer site
  per layer; `abc_ll.stacking.dimer_mask` is the single definition and
  `delta` follows it.  See [Stacking order](#stacking-order).
* Valley `xi = +1` is K, `-1` is K'; `pi = xi*pi_x + i*pi_y`.
* Linear potential drop: `u` evenly spaced from `-dU/2` to `+dU/2`, with
  `dU = uN - u1` the total interlayer potential difference.  At `N = 3`
  that is `(-dU/2, 0, +dU/2)`.
* `E = 0` is charge neutrality, and `n` is measured from it.  The `4N`-fold
  zero-mode multiplet is therefore **half filled** at `n = 0`, spanning
  `nu = -2N .. +2N`.

Every matrix element comes from one place, `params.stack_couplings`, which
both `bands` (zero field) and `landau` (finite field) read.  They differ
only in whether `v*pi` is a complex number or a ladder matrix, so they
cannot drift apart.  It dispatches on `p.stacking` into two branches that
are written out separately on purpose: the rhombohedral one is pinned bit
for bit by `tests/test_regression_n3.py`, and a clever shared loop is
exactly how that would get broken.

### Not modelled

For `N >= 4`, rhombohedral stacking repeats with period 3, so layer `i+3`
sits directly above layer `i` and `A(i)/A(i+3)`, `B(i)/B(i+3)` are
genuinely vertically aligned -- the graphite `gamma5`-like couplings.
Standard rhombohedral continuum models drop them and so do we.  (At `N = 3`
the question does not arise, which is why the old note here said there is
"no `gamma5` in ABC".)

## The model hierarchy

| key | what it is |
|---|---|
| `two_band_minimal` | chiral band touching `(v pi^dg)^N/(-gamma1)^(N-1)` + rigid `+-dU/2`.  The textbook model. |
| `two_band` | + the corrections of the same order; see [The extended two-band model](#the-extended-two-band-model) |
| `two_band_folded` | exact Loewdin folding of the full model onto `(A1, BN)` at `E=0` |
| `two_band_folded_minimal` | the same folding of `full_minimal` -- isolates the remote hoppings |
| `full_minimal` | full `2N x 2N`, `gamma0` and `gamma1` only |
| `full` | full `2N x 2N`, `gamma0..gamma4` and `delta` (plus `gamma5` under ABAB) |

**Under ABAB stacking only `full` and `full_minimal` exist.** Every
`two_band_*` key raises, from `bands.build_k`, `landau.build`,
`twoband.extended_two_band` and `scripts/_cli.py`. See
[Stacking order](#stacking-order).

`full` and `full_minimal` used to be called `six_band` and
`six_band_minimal`, which stopped being true once the layer count was free.
The old names are kept as input aliases, along with the short forms:

| alias | resolves to |
|---|---|
| `six_band`, `6band` | `full` |
| `six_band_minimal`, `6band_minimal` | `full_minimal` |
| `2band`, `2band_minimal`, `chiral` | `two_band_minimal` |
| `2band_folded` | `two_band_folded` |

Note `2band` means the *minimal* two-band model, deliberately -- the
extended one diverges in a field, see below.  `full` is what gets written
into files.  `abc_ll.models.canonical()` does the resolution and is what
every script and the MATLAB side agree on.

`two_band_folded` exists to separate two error sources that are otherwise
confounded: it is derived *after* minimal substitution, so comparing it to
`two_band` isolates the cost of substituting `pi -> ladder` into a zero-field
effective Hamiltonian, while comparing it to `full_minimal` isolates the
cost of keeping only two bands.  It is also the *reference the analytic
two-band terms were measured against* -- see below.

A useful exact result falls out, and it holds at every layer count: **at
`dU = 0` the analytic chiral model and the folded model are identical to
machine precision.**  The dimer block of the rhombohedral chain has a
determinant with no momentum dependence, so the `N`-th order
Schrieffer-Wolff chiral term is exact rather than perturbative.  The two
diverge only once `dU != 0`.  Checked for `N = 2, 3, 4, 6` in
`tests/test_multilayer.py`.

## Stacking order

`ABCParams.stacking` is `"ABC"` (rhombohedral, the default) or `"ABA"`
(Bernal). Aliases `ABAB`, `bernal`, `AB`, `rhombohedral`, `rhomb`, any case,
are accepted and canonicalised when the parameter set is constructed, so
`p.stacking` is always one of the two canonical keys.

```python
from abc_ll.params import DEFAULT
p = DEFAULT.with_(n_layers=4, stacking="ABA")
```

```powershell
& $PY scripts/export_for_matlab.py full 4 ABA
$env:STACKING = "ABA"; & $PY scripts/export_for_matlab.py full 4
```

and a `stacking` setting at the top of each live MATLAB tool, beside
`nlayers`.

### What actually changes

In **ABC** every layer is displaced in the same direction, so the dimer bond
is always `B(i)-A(i+1)`. The chain runs `B1-A2-B2-...-A(N)` and leaves
exactly **two** low-energy sites, the chain ends `A1` and `BN`.

In **ABAB** the displacement alternates, so the dimer bond alternates with
it: `B1-A2`, `A2-B3`, `B3-A4`, ... Three consequences, and everything else
follows from them.

**1. Every layer has one dimer and one non-dimer site**, so the low-energy
subspace is `N`-dimensional, not 2. Dimers are `B(i)` for odd `i` and `A(i)`
for even `i` (none at `N = 1`); `abc_ll.stacking.dimer_mask` is the single
definition and `delta` goes wherever it says. **So there is no two-band
model** -- there is nothing privileged for a 2x2 projection to project onto,
and all four `two_band_*` keys raise under ABA rather than return a matrix
that would assemble, diagonalise and plot perfectly happily while describing
a different system.

**2. Reversed layer pairs swap `pi` and `pi^dg`.** One rule generates both
coupling tables: writing the three sublattice positions as `0`, `tau`,
`2 tau`, a pair whose in-plane offset is `+tau` carries `v pi^dg`, a pair
offset by `-tau` carries `v pi`, and a vertically aligned pair carries a
constant. (This is already implicit in the ABC table: intralayer `A -> B` is
`+tau` and gets `pi^dg`, while `A(i) -> B(i+1)` is `-tau` and gets `pi`.) A
reversed layer pair negates every offset, so:

| element | odd `i` (forward, = ABC) | even `i` (reversed) |
|---|---|---|
| dimer bond | `B(i),A(i+1) = gamma1` | `A(i),B(i+1) = gamma1` |
| gamma4 | `A(i),A(i+1)` and `B(i),B(i+1) = -v4 pi^dg` | the same pairs, `-v4 pi` |
| gamma3 | `A(i),B(i+1) = v3 pi` | `B(i),A(i+1) = v3 pi^dg` |

**3. The period is 2, so layers `i` and `i+2` align on both sublattices.**
The non-dimer pair carries `gamma2/2`, the dimer pair carries **`gamma5/2`**.
`gamma5` exists on `ABCParams` only for this; it defaults to 0.038 eV
(graphite SWMc) and `minimal()` zeroes it with the rest. ABC never reads it
-- rhombohedral has period 3 and its `i`/`i+3` alignments are dropped by the
standard convention -- so its value cannot move any ABC number. The skew
`i`/`i+2` terms and everything at `i`/`i+4` are dropped, same convention.

### What is exactly true, and checked

`tests/test_bernal.py` asserts all of this against closed forms or against
independent constructions. Nothing in it is compared to a stored number.

| statement | where |
|---|---|
| `N <= 2`: ABA and ABC are identical entry for entry -- a monolayer is neither stacking and a Bernal bilayer is both | `test_small_stacks_have_identical_couplings` |
| minimal model at `dU = 0` decomposes exactly into `floor(N/2)` bilayer blocks with `gamma1 -> 2cos(m*pi/(N+1))*gamma1`, plus a monolayer block for odd `N` | `test_bernal_decomposes_into_blocks_at_zero_field` |
| ... and it survives the oscillator truncation, because it rotates the layer index only | `..._in_a_field` |
| `N = 3` gives the textbook `sqrt(2)*gamma1` block | `test_trilayer_bernal_block_is_sqrt2_gamma1` |
| `N` zero modes per valley -- same count as ABC | `test_zero_mode_multiplet_is_n_fold` |
| valleys degenerate at `dU = 0` for ABC at every `N` and ABA at even `N` | `test_valleys_are_degenerate_when_the_stack_has_inversion` |

### Three things to know before reading an ABAB plot

**The filling sequence is unchanged.** `floor(N/2)` bilayer blocks give two
zero modes each, plus one from the monolayer block when `N` is odd: that
also sums to `N`. So `nu = +-(2N, 2N+4, ...)` holds for both stackings and
`abc_nu_lines.m` needs no stacking argument. *How a field splits that
multiplet is not the same*, which is why the function's docstring says so.

**Odd-N ABAB splits the valleys even at `dU = 0`**, because it has no
inversion centre. Measured at B = 7 T with the default parameters:

```
  ABC, any N        max|E_K - E_K'| ~ 1e-15 eV   (degenerate)
  ABA, N = 4, 6     max|E_K - E_K'| ~ 1e-15 eV   (degenerate)
  ABA, N = 3        max|E_K - E_K'| =  8.9 meV
  ABA, N = 5        max|E_K - E_K'| = 12.1 meV
```

**ABAB barely gaps at all above `N = 2`.** This is the biggest practical
difference from rhombohedral, and the one most likely to surprise. Measured
with `orbital.band_edges` at `nk = 1200`, gap in meV:

```
                   dU = 50   dU = 100   dU = 200
  ABC, N = 3         39.68      78.60     141.38
  ABA, N = 3          1.53       2.20       3.61
  ABA, N = 4          2.49       4.21       7.66
  ABA, N = 5         -4.10      -1.45       0.42
  ABA, N = 6 *       -1.62       0.63       0.22      (* at dU = 62.5/125/250)
```

Two orders of magnitude below ABC, and negative -- a compensated semimetal
-- at several points. This is the known result that only the bilayer and the
rhombohedral stacks gap cleanly under a displacement field. So **anything
assuming a gap at neutrality is void for Bernal above `N = 2`**: a quantized
valley Chern number, the quantized gap slope, a clean in-gap DOS minimum.
Exactly the situation ABC is already in at `N = 6` below ~35 meV. Call
`orbital.band_edges`, which returns a negative gap rather than pretending;
never infer one from a sorted state list.

**The odd-N "ungapped Dirac block" is a minimal-model statement.** An
earlier version of this file said an odd-N Bernal stack never gaps however
large `dU` gets. That is wrong for the full model. `gamma2`, `gamma5` and
`delta` put the antisymmetric non-dimer pair at `-gamma2/2` and the dimer
pair at `-gamma5/2 + delta`, which is a sublattice-asymmetric on-site
splitting -- a Dirac mass -- so the block gaps by the few meV in the table.
Turn those three off and the gap falls to ~1e-8 eV, unchanged from
`nk = 300` to `4800`. Both halves are pinned by `tests/test_bernal.py`
(`test_odd_bernal_minimal_model_never_gaps`,
`test_odd_bernal_full_model_does_gap_a_little`).

### Filenames: no tag means ABC

`levels_full_6L.mat` is ABC; `levels_ABA_full_4L.mat` is Bernal. Tagging ABC
too would have been more symmetric but would have invalidated every existing
run -- the six-layer DOS map alone cost 5.4 hours -- for no physics. The
stacking is also written **inside** every `.mat`, next to `n_layers`, and
`matlab/abc_datafile.m` checks it: a file with no `stacking` field predates
this and is accepted only for an ABC request. `matio.data_name` and
`abc_datafile.m` build the same name -- change them together.

## Layer count

Everything below derives from `n_layers`; none of it is a setting of its own.

| quantity | value |
|---|---|
| basis size (full model) | `2N` |
| matrix bandwidth | `1*nb + (nb-1)` full, `N*nb + (nb-1)` chiral |
| chiral dispersion | `k^N` |
| zero-mode multiplet | `4N`-fold (`N` orbital x 2 spin x 2 valley) |
| first Landau gap | `nu = +-2N`, then steps of 4 |
| truncation artefacts | exactly `N` per valley (measured, see below) |
| gate lever arm | `kappa(N) = kappa(3) * 2/(N-1)` |
| accessible `dU` | `dU_max(N) = D * (N-1) * d0`, so 0.199 eV at N=3, 0.498 eV at N=6 |
| accessible density | `C * V_max` -- **independent of N** |

**The filling sequence is the one that bites.**  A trilayer gaps at
`nu = +-6, 10, 14, ...`; six layers gap at `+-12, 16, 20, ...`.  Nothing
errors if you draw the trilayer lines on a six-layer map -- it just looks
slightly off.  `matlab/abc_nu_lines.m` computes them, and the `.mat`
`readme` field spells the rule out.

**The gate lever arm scales, and so does the dU range.**  A single gate
induces `n = eps eps0 E / e`, and the potential it drops across the stack
is `dU = e E d0 (N-1)` -- over `N-1` interlayer gaps.  At fixed `dU` the
internal field, and so the density, goes as `1/(N-1)`.  Read the other way
round, which is the useful direction: the gate reaches the *same density*
at every layer count, and a thicker stack converts that into a *larger*
`dU` -- 0.199 eV at N = 3, 0.498 eV at N = 6.

That is why the `dU` axis of an export is no longer a constant.  Running
six layers over the trilayer's 0.2 eV would cover 40% of the accessible
range, silently.  See [What comes from the
experiment](#what-comes-from-the-experiment).

**Six layers is a semimetal at small dU -- a displacement field does not
immediately open a gap.**  The valence Mexican hat deepens with N and sits
further out (`hbar v k ~ 0.26-0.28 eV` at N = 6 against ~0.15 eV at N = 3),
and below `dU ~ 35 meV` its maximum rises *above* the conduction minimum, so
the indirect gap is negative and the system is a compensated semimetal with
coexisting electron and hole pockets.  Measured with `orbital.band_edges`:

```
         dU (meV)     5      20      50     100     200
  N = 3  gap (meV)  +4.05  +15.72  +39.68  +78.60  +141.38
  N = 6  gap (meV) -12.73   -1.49  +21.59  +58.68  +115.06
```

The trilayer is gapped across this whole range, so this is a genuine
consequence of the layer count.  It matters well beyond the band structure:
anything that assumes a gap at neutrality -- a quantized valley Chern number,
the quantized gap slope of the orbital magnetization, a clean in-gap DOS
minimum -- is **void** at six layers below ~35 meV.  `scripts/export_orbital.py`
detects it and says `BANDS OVERLAP -- semimetal` rather than reporting an
unquantized Chern number as if it were a convergence failure.
`test_six_layers_overlap_at_small_du` pins it.

**gamma2 stops mattering the way it does at N = 3.**  `gamma2` couples
`A(i)` to `B(i+2)`.  At `N = 3` that single bond *is* the pair of
low-energy sites, which is why gamma2 splits the cubic touching into
separate Dirac points at the ~10 meV scale.  At `N > 3` it never connects
`A1` to `BN` directly -- it reaches the low-energy pair only at order
`(v pi^dg)^(N-3)` -- so the Dirac-splitting story is a trilayer story, not
a rhombohedral-multilayer one.  Expect the low-energy structure near
neutrality to look qualitatively different at six layers.

**Cost.**  The matrix is `2N x 2N` per Landau index *and* the band flattens
as `k^N`, so a fixed window holds more levels and the basis grows.  Measure
before launching a grid:

```
$PY -u scripts/time_one_point.py full 6
```

Measured on a 28-core machine, `|E| < 160 meV`, `dU = 100 meV`:

| | N = 3 | N = 6 |
|---|---|---|
| `n_ll` at 1 T | 549 | 493 |
| levels in window at 1 T | 207 | 332 |
| eigenvalue solve at 1 T | 0.4 s | 6.3 s |
| eigenvector solve at 1 T | ~9 s | 111 s |
| levels file, 160 x 21 | minutes | 0.3 h |
| DOS map, 100 x 289, layer-resolved | ~0.5 h | 5.4 h |
| same, from `B = 2 T` | | 1.2 h |
| same, total DOS only (no layers) | | 0.8 h |

The low-field end dominates completely.  Raising `BMIN` and dropping the
layer resolution are the two cheap levers.

**Bernal costs more than the probe says -- by a lot.**  Measured end to end
for `full 4 ABA` on the production grids:

| stage | `time_one_point.py` said | actually took |
|---|---|---|
| zero-field file | | 71 s |
| levels, 160 x 41 | 0.0 h | **976 s (0.27 h)** |
| DOS map, 100 x 499, layer-resolved | 0.2 h | **6076 s (1.69 h)** |

That is an **8.4x** miss on the map, against the 1.7x already recorded for
ABC at `N = 6`.  Same cause -- the probe uses `DU_PROBE = 0.10` eV while
the `N = 4` axis runs to +-0.299 eV, and `NDU_MAP` is finer than the levels
axis -- but Bernal amplifies it, because the extra low-energy blocks put
more levels in the window as `|dU|` grows.  **Treat a Bernal estimate as a
lower bound and multiply by about 5.**

**The Bernal map loses the `dU = 0` column at low field.**  That run
reported `12 failed` of 49 900 points (0.024%), every one at exactly
`dU = 0` and `B = 1.0-2.78 T`.  All six ABC maps have zero failed points.
It is not basis truncation -- `solve_auto` succeeds at those points -- it
is the Fermi-level search in `dos.fermi_level_and_dos`, which at
`n_target = 0` opens its bracket only upward from the `B = 0` neutrality
energy and leaves 20 meV below.  `gamma5`, which exists only for ABA,
breaks the particle-hole symmetry of the zero-mode multiplet about that
energy: at `N = 4`, `B = 1 T`, the ten levels nearest `e0 = -5.0426 meV`
all sit *below* it, so `mu` has to run further down than the bracket
allows.  By `B = 1.78 T` it settles at `e0` again.  The thrown error blames
"large |dU|", which is wrong here -- `|dU|` is zero.  Those 12 points come
back as `NaN` in `dos_m2_eV`; MATLAB renders them as gaps.

### Truncation artefacts scale with N

Cutting the ladder leaves the dimer chain with dangling links, which produce
spurious near-zero states.  `scripts/calibrate_truncation.py` measures
**exactly `N` per valley**, for every banded model, every layer count tried
(N = 1, 2, 3, 4, 6) **and both stackings**, so
`landau.drop_floor(N, stacking) = 2N` and
`landau.artifact_cap(N, stacking) = 2N + 2` carry a factor-2 margin.  At
`N = 3` those are 6 and 8, which is what the trilayer code used.  The
Bernal numbers came out identical to the rhombohedral ones -- but they were
measured, not assumed, because the Bernal chain has a different topology
(the bond alternates slot, so the dangling end sits on the other
sublattice).  The caps are keyed by stacking anyway, so a future divergence
has somewhere to go.

The fast eigenvalue-only path stays restricted to `("ABC", "full")`.  The
detector is blind for `two_band_minimal` at every N (its artefacts are
exact zero modes) and undercounts for `full_minimal`.  That restriction was
established on the trilayer; the calibration confirms it still holds at six
layers, and `tests/test_multilayer.py` checks the fast path is exact there.

**ABAB is excluded too, and the calibration table alone does not show
why.** The Bernal full model reports exactly `N` unmatched levels at every
`N >= 2`, which looks clean, but the script cannot see *partial* blindness.
At `N = 3`, `dU = 0` and every field tried, the fast path returns one level
too many, and it sits at exactly `-gamma2/2` (+0.010000000 eV at the
defaults): cutting the ladder leaves the vertically aligned non-dimer pair
`A1-A3` dangling, and its eigenvalue is pinned to `+-gamma2/2` in *every*
basis size, so matching across basis sizes can never catch it drifting.
The eigenvector path rejects it correctly and returns the same 36 levels
from `n_ll = 200` to `n_ll = 1000`.  It appears only at exactly `dU = 0`
(by 2 meV the pair has moved) and only at `N = 3` -- but `dU = 0` is on
every exported grid, so it would lay a spurious horizontal stripe straight
across the fan.  `N = 4` and `N = 6` were measured exact to 3e-16; ABA is
excluded anyway, on the same grounds that exclude ABC `full_minimal`.
Pinned by `tests/test_bernal.py::test_bernal_is_not_on_the_fast_path`.

The cost of that exclusion is small: anything asking for layer weights
already forces the eigenvector path, and both production exporters do.

One more thing the calibration caught, worth recording because it would
have been invisible otherwise.  The script probes at whatever
`landau.suggest_n_ll` returns, without `solve_auto`'s growth loop, so an
undersized suggestion shows up as a large unmatched count.  The first
Bernal heuristic sized the basis from the *weakest*-coupled block, and read
28 unmatched at `N = 4` and 60 at `N = 6`.  It is the **strongest**-coupled
block that binds: a block with interlayer coupling `g = lambda*gamma1` has
levels `E_n ~ omega^2 n / g`, so larger `g` means a heavier band, closer
spacing and more levels inside a fixed window.  The right quantity is
`lambda_max = 2cos(pi/(N+1))`, which is what
`abc_ll.stacking.densest_block_coupling` returns.

## The extended two-band model

`two_band` keeps the corrections of the same order as the features of
interest below ~20 meV.  **The terms were measured, not hand-derived**:
`scripts/extract_two_band.py` evaluates the exact Loewdin folding at B = 0,
decomposes each entry into angular harmonics in the valley momentum, and
fits each harmonic's radial dependence as a power of `|v pi|`.

That mattered, because the hand-derived trilayer version this replaces was
wrong.  It carried the layer-potential renormalisation as
`-(u1-u2)|v pi|^2/(2 gamma1^2)` -- the wrong power of `k` and ~200x too
large at `|v pi| = 0.08 eV` -- and omitted the dimer/`gamma4` shift
entirely, a +2.0 meV error at the same momentum.

| term | form | status |
|---|---|---|
| chiral | `(v pi^dg)^N / (-gamma1)^(N-1)` | exact |
| layer potentials | `h11 = sum_m u[m] (&#124;v pi&#124;/gamma1)^(2m)`, `h22` the same with `u` reversed | exact to first order in `u`, **all** orders in `v pi`; verified to 1e-8 out to `&#124;v pi&#124; = 0.34 eV` for N = 2..8 |
| dimer + gamma4 | `+(delta/gamma1^2 + 2 v4/gamma1) &#124;v pi&#124;^2` | N-independent; ~7% (a delta-gamma4-gamma3 cross term is not carried) |
| gamma2 | `(N-2)(gamma2/2)(v pi^dg/(-gamma1))^(N-3)` | exact; one path per `A(i)-B(i+2)` bond |
| gamma3 | `+v3 v pi` at N = 2; `-2(v3/gamma1)&#124;v pi&#124;^2` at N = 3; nothing beyond | exact where kept; the leading N >= 4 term is higher order and is not carried |

The layer-potential series has a clean reading: the low-energy state on
`A1` leaks onto layer `m+1` with amplitude `(v pi^dg/gamma1)^m`, so `A1`
samples each layer's potential with weight `(|v pi|/gamma1)^(2m)`.  The gap
between the chain ends is `(u[N-1] - u[0]) * (1 - (|v pi|/gamma1)^(2(N-1)))`,
i.e. it closes as `|v pi| -> gamma1` -- that is the Mexican hat.  At
`N = 3` the middle layer sits at `u = 0`, so the `m = 1` term vanishes and
the leading correction is `m = 2`; that is why the trilayer looked like it
had no second-order term to get right, and why getting it wrong went
unnoticed.

Measured improvement over the bare chiral model, worst relative error on
the low-energy pair over a `|v pi| <= 50 meV` disc at `dU = 50 meV`: 93x at
N = 2, 72x at N = 3, ~11x at N = 4, 5, 6.

**It is still not usable in a field.**  Every term is a power of
`(|v pi|/gamma1)^2` and `|v pi|^2 -> omega^2 n`, so any truncation diverges
at high Landau index -- and the series now runs to `(|v pi|/gamma1)^(2N-2)`,
so it is *worse* at larger N, not better.  `'2band'` maps to
`two_band_minimal` throughout the pipeline.  In a field use
`two_band_folded` (numerically exact) or `full`.

## Numerics

Everything is built as an explicit matrix in a truncated oscillator basis via
`a` and `a^dg`.  That is brute force, but it is cheap -- reordered to
Landau-index-major the Hamiltonian is banded, so `scipy.linalg.eig_banded`
with an energy-window selection is fast -- and it removes all per-sublattice
Landau-index bookkeeping, which is what makes these calculations
error-prone once `gamma2/gamma3/gamma4` (which shift the index by different
amounts) are switched on.

The bandwidth is `dn*nb + (nb-1)` with `dn = 1` for the full model (only
`I`, `a`, `a^dg` appear) and `dn = N` for the chiral models (`(a^dg)^N`
does).  At `N = 3` that is 11 and 7, as before; at `N = 6` it is 23 and 13.
Too small a bandwidth would make `eig_banded` silently drop the elements
outside the band, so `tests/test_multilayer.py` asserts directly that
nothing lives beyond it, at every model and layer count.

**Always use `landau.solve_auto`, not `solve_levels` with a hand-picked
`n_ll`.**  A truncated `a a^dg` is wrong in its last entry, so states with
weight near the top of the basis are spurious and get filtered out.  If the
basis is too small that filter starts eating *genuine* levels -- silently,
and in a B-dependent way, which shifts every branch index after them and
corrupts the filling, the DOS and the fan plots downstream.  This is a real
trap here: the natural `E_n ~ omega^N n^{N/2}/gamma1^{N-1}` estimate
undercounts badly at `N = 3` once `gamma2` is on, because `gamma2` splits
the cubic touching into three Dirac cones whose small velocity packs many
extra levels into the same window.  At `B = 1.5 T` the naive estimate lost
~45 of 103 real levels.
`solve_auto` grows the basis until the rejected-state count falls to its
floor; `verify=True` additionally confirms against a doubled basis.

## What the models are worth

From `scripts/compare_models.py`, errors in meV against the full model, on
the 6 lowest conduction and 6 highest valence levels.  **These numbers are
for the trilayer**; rerun with `NLAYERS=6` for six layers, where the
extended two-band row in particular gets relatively worse (its gamma3
correction is exact only at N = 2 and 3):

```
    B     dU      E1 | (a) ladder (b) 2-band (c) remote |   total
  1.0   0.00     6.2 |    0.00       1.00       5.40    |    5.79
  1.0   0.20    85.4 |    0.34      19.08      24.88    |   33.84
  4.0   0.10    49.1 |    0.77       5.89      15.52    |   16.65
 12.0   0.00     2.8 |    0.00      58.69      60.83    |   99.21
 12.0   0.20    82.8 |   12.76      26.88      24.77    |   37.10
```

* **(a)** the `pi -> ladder` substitution is a non-issue below ~4 T and stays
  under ~13 meV even at 12 T.  Refining the zero-field projection is not where
  the accuracy is.
* **(b)** restricting to two bands is the dominant error at high field.
* **(c)** the remote hoppings cost a roughly `dU`-independent 15-25 meV and are
  the *largest* single error at low field.

At zero field the extended two-band model is worth having at low energy
(0.97 meV vs 11.89 meV error below `hbar v k = 50 meV` at `dU = 0`), but by
`hbar v k = 0.25 eV` both two-band models are 60-90 meV off and the minimal
full model is the better approximation.

### Band-edge structure (full model, zero field, trilayer)

```
    dU |  gap (meV)   hat_c    hat_v  | 2b-min gap
  0.00 |       0.04    3.63    16.32  |      0.00
  0.05 |      39.68   -0.00    14.17  |     50.00
  0.10 |      78.60    1.90    21.48  |    100.00
  0.20 |     141.38   15.04    44.58  |    200.00
```

The gap is strongly **sublinear** in `dU` -- 141 meV at `dU = 200 meV`, where
the minimal two-band model says 200 meV, a 42% overestimate.  Both band edges
sit at finite `k` (Mexican hat), the valence one much more so (`hat_v` up to
45 meV), which puts a van Hove peak right at the valence edge.  Note the
minimal two-band model has **no hat at all**: `sqrt((dU/2)^2 + c^2 k^6)` is
monotonic.  The hat needs either the `k`-dependent diagonal or `gamma2`.

## What comes from the experiment

Three numbers set the whole gate axis.  They live in `abc_ll/dos.py` and
everything else is derived:

| | default | what it is |
|---|---|---|
| `BACKGATE_C` | `6.15e15 m^-2 V^-1` | back-gate capacitance, as induced density per volt |
| `BACKGATE_VMAX` | `8 V` | largest gate voltage the measurement reaches |
| `EPS_GRAPHITE` | `3.0` | permittivity of the stack, for density -> field only |

**`BACKGATE_C` is a generic value, not a measurement of any particular
device.**  It depends on the oxide thickness and dielectric constant and
has to be determined independently for each sample.  It is the first thing
to change when moving to a real device; every number below scales with it.

`dos.backgate(n_layers=...)` turns those into a `GateModel`, by the short
electrostatic chain

```
n   = C * V                  density, from Q = CV
rho = e * n                  sheet charge
D   = rho / (2 eps_r eps0)   displacement field
dU  = D * (N-1) * d0         potential across the stack, d0 = 6.71 A
```

Two consequences, and they are the reason this is worth writing down:

**The accessible density does not depend on the layer count.**  It is
`C*V = 4.92e12 cm^-2` at 8 V, whatever the stack is -- the gate fixes it
and nothing about the sample enters.

**The accessible `dU` does**, because the same field is dropped across
`N-1` gaps:

| | `dU_max` | `kappa` |
|---|---|---|
| N = 3 | 0.199 eV | `2.47e17 m^-2 eV^-1` |
| N = 4 | 0.299 eV | `1.65e17` |
| N = 6 | **0.498 eV** | `9.89e16` |

So a six-layer export must run out to ~0.5 eV to cover what the gate
reaches.  The exporters now take their `dU` range from the gate
(`_cli.gate_axis`) rather than a hardcoded 0.2 eV, which at six layers
would have covered only 40% of the accessible range at the same density.
`DU_MAX` overrides it.

**Densities, not fillings.**  Filling divides by a moire cell area that
depends on the twist angle, so it is not comparable between samples; the
absolute density is what the gate fixes and what transfers.  Exports carry
`n_m2` and `n_cm2`, and filling can be recovered afterwards for a known
cell area.

The older filling-anchored constructor `dos.moire_gate` is still there --
ABC/hBN at 9.45 nm, four states per 77.34 nm^2 cell at `dU = 0.2 eV`,
`kappa = 2.586e17`.  It is kept because the trilayer regression baseline is
locked to it, and because the **two independent calibrations agree to
4.4%**, which is a real cross-check: one counts moire superlattice states,
the other measures a capacitance, and they know nothing about each other.

## The DOS stage

At the full gate range the Landau filling factor is `nu = 13.6` at 15 T,
rising to 204 at 1 T.  Since `n ~ dU`, lines of constant `nu` are
**straight lines through the origin** of the (B, dU) plane -- the classic
single-gate fan.

`E_F` reaches only 111 meV at `dU = 0.2 eV`, just 26 meV above the conduction
edge: the Mexican hat packs the carriers near the band edge.  That is what
keeps the energy window -- and so the whole map -- affordable.

**Lineshape: use the Gaussian.**  A Lorentzian's tails fall only as 1/E^2, so
the DOS *inside a gap* -- which is exactly what the minima of a Landau fan
are -- picks up contributions from levels arbitrarily far away and never
converges as the retained energy range grows (measured: still drifting
several percent at +-0.9 eV, 7-20% at the ranges one would actually use).
The Gaussian is window-independent to machine precision.  Both are
implemented; `test_lorentzian_tails_do_not_converge` pins the difference.

**Layer projection.**  `solve_auto(..., layers=True)` returns
`Levels.layer_weight`, the `(n_levels, N)` fraction of each level on each
layer, ordered bottom first, so the last column is the top layer at
`u = +dU/2`; `dos.dos_layers` projects the DOS at `E_F` onto them.  This
needs eigenvectors, which cost 5-20x more than eigenvalues alone.  It is
the single most expensive option in the pipeline -- at six layers it is the
difference between a 0.8 h and a 5.4 h DOS map.

The paragraphs below are **trilayer** measurements, kept because they are
what the layer physics was worked out on; `gamma2` in particular does not
behave this way at `N > 3`, for the reason given under
[Layer count](#layer-count).

The valley splitting of the zero multiplet **is** a layer polarisation: at
`dU = 0` the near-zero triplet of K sits 85% on the top layer and that of K'
85% on the bottom, exactly mirrored.  A displacement field pulls them apart
in energy without undoing the locking, though `gamma4`/`delta` break the
mirror by ~8 percentage points at `dU = 0.1 eV`.

The most prominent feature of the map follows from this.  Going up in gate
voltage from neutrality, the states at `E_F` are **bottom**-polarised
(L1 ~ 0.77 at `nu = 1`), then switch abruptly to **top** (L3 ~ 0.89) at
`nu ~ 3`, and depolarise slowly thereafter (L3 ~ 0.50 by `dU = 0.2 eV`, as
`E_F` climbs into the bulk conduction band).

The naive reading -- that electrons added above neutrality go straight into
the upper, top-polarised sextet -- is wrong, and instructively so.  At small
`dU`, `gamma2 = -20 meV` is *larger* than `dU` and reshuffles the multiplet:
at `dU = 9.4 meV` and 10 T the K' triplet sits at (-0.44, +1.88, +5.38) meV
and K at (+7.4, +9.9, +12.8) meV, nothing like `+-dU/2`.  Charge neutrality
therefore lands **inside** the K' triplet, so the first couple of filling
factors go on filling bottom-polarised states before `E_F` clears them.
This is a case where the two-band model, which has no `gamma2`, gets the
layer character of the first few filling factors qualitatively wrong.

## Negative dU: the hole side

Rhombohedral stacking is **centrosymmetric** -- the inversion centre sits in
the middle layer and maps A1 <-> B3, hence K <-> K'.  So

    E(dU, xi) = E(-dU, -xi)       layer weights reverse

exactly (verified to 1e-13 eV and 1e-11 in weight; `test_inversion_symmetry`).
That makes the symmetry a sharp check on the whole Hamiltonian assembly: a
sign slip in `gamma3`/`gamma4`, or a mislabelled layer, breaks it at once.

Negative `dU` is nevertheless **not** a redundant mirror of positive `dU`,
for two reasons.  First, inversion relates the *spectra*, not the *filling*:
with a single gate `n = kappa*dU < 0`, so `dU < 0` is the hole side, which
inversion does not map to the electron side.  Second, once you care about the
top layer specifically, the mirror is exactly what you want to see.

The result is that **the carriers sit on the top layer on both sides**, for
mirror-image reasons: for `dU > 0` the conduction edge is B3-derived (top)
and the added electrons go there; for `dU < 0` the valence edge is B3-derived
and the holes go there.  At `dU = 0` the two valleys balance exactly
(bottom = top = 0.461).

Note the caveat this exposes: in the unscreened linear-drop model the
carriers accumulate on the layer *furthest* from the gate.  Real screening
would push back on that and reduce the effective `dU`; a self-consistent
Hartree treatment is the fix, and is not implemented here.

The solver needed one change for this.  `n(mu)` is monotonic with
`n(0) = 0`, so `sign(mu) == sign(n)` exactly; the adaptive energy range now
opens the valence side when `n < 0`.  The earlier version opened the
conduction side regardless and simply could not find the Fermi level for
`dU < 0`.

## MATLAB export

`abc_ll/matio.py` writes self-describing `.mat` files -- each carries a
`units` struct, a `readme` string, and the full `params` / `gate` /
`broadening` structs that produced it, so a file can be read without the
Python source.  `scipy.io.savemat` preserves shape, so a `(nB, nU)` array
reads as `nB x nU` in MATLAB.

Both sides find the directory the same way, through `ABC_DATA` -- see
[Where the data goes](#where-the-data-goes-abc_data).  If `abc_datafile.m`
reports a file missing it prints the directory it looked in and whether
that came from `ABC_DATA` or the fallback, because with a configurable
location "not found" is as often the wrong tree as a missing run.  It also
prints the generating command with **absolute paths, runnable as shown** --
no `python3`, no `$PY` placeholder.  Neither of those is a command on this
machine, and both have been pasted into a prompt and failed.

Filenames always carry the layer count, and carry the stacking when it is
Bernal.  Built by `matio.data_name` on the Python side and
`matlab/abc_datafile.m` on the MATLAB side -- change both together:

```
levels_full_6L.mat            dosmap_full_6L_g1meV.mat
zerofield_full_6L.mat         dosmap_full_6L_g1meV_s3.5.mat
levels_ABA_full_4L.mat        dosmap_ABA_full_4L_g1meV.mat
```

Two layer counts are entirely different physics and have to coexist in
`data/`.  The count is in the filename **and** in the file as `n_layers`,
and `abc_datafile.m` checks they agree -- a six-layer file read as a
trilayer produces a plot that looks reasonable and is wrong.

The same argument applies to the stacking, with one asymmetry: **an
untagged name means ABC.**  Tagging ABC too would have invalidated every
existing run -- the six-layer DOS map alone cost 5.4 hours -- for no
physics.  The stacking is in the file as `stacking` and checked the same
way, and a file with no `stacking` field predates this change, so it is
ABC and is accepted only for an ABC request.  The signature is
`abc_datafile(kind, tag, nlayers, suffix, stacking)`; pass `''` for
`suffix` if you want the stacking and have no suffix.

* `scripts/export_for_matlab.py` writes both products: `levels_*` (raw
  levels on a (B, dU) grid, `energy_eV` as `nB x nU x n_max` NaN-padded
  with an `n_levels` count, plus `layer_weight` of `... x n_layers` with
  rows summing to 1, and `valley` +1 for K, -1 for K') and `dosmap_*`
  (`mu_eV`, `dos_m2_eV`, `dos_layer_m2_eV` of `nB x nU x n_layers` ordered
  bottom to top, `top_fraction`).
* `scripts/export_zerofield.py` writes the companion `zerofield_*` on the
  same dU grid, so a slider index selects the same physical point in both.

### The shared dU axis

`plot_abc_slider.m` puts `levels_*` and `zerofield_*` side by side and steps
one slider index through both, so it compares their dU axes at 1e-9 and
refuses to run if they differ.  That makes the axis a *shared* quantity, not
a per-script setting.

It is defined once, in `_cli.du_axis`, and both exporters call it.  41 points
spanning `+-du_max`, a 10 meV base step at `N = 3`.  `NDU` and
`DU_REFINE_LEV` override it for both at once; the DOS map is separate and
keeps its own `NDU_MAP` / `DU_REFINE`, because its base step is 6x finer.

> This was broken.  The two scripts each carried their own `NDU` default --
> 21 in the levels exporter against 41 in the zero-field one -- so running
> both at their defaults produced a pair the slider rejected, and also
> silently halved the resolution of the axis `plot_dos_shifted.m` plots
> against.  `gate_axis` had already centralised `du_max` and `du_fine` for
> exactly this reason; `NDU` was the one that got left behind.
> `tests/test_export_grids.py` now asserts the two axes are bit-identical,
> at three layer counts and under overrides.
>
> **Any `levels_*.mat` generated before this fix is on the old 21-point
> axis** and will not pair with a new zero-field file.  Regenerating just
> the levels half is cheap -- `SKIP_MAP=1` skips the DOS map, which is ~90%
> of the runtime.

Valleys are merged and sorted by energy in the level exports; use `valley` to
separate them again.

### MATLAB plotting scripts (`matlab/`)

Four live tools, all layer-count and stacking aware.  Set `nlayers` at the
top of each; it picks the data file, the top-layer index and the Landau
filling sequence -- all three, which is why it is one setting and not
three.  Set `stacking` next to it (`'ABC'` or `'ABA'`); it picks the data
file and goes into the figure title, on the same argument -- a plot that
does not say which stack it is can be silently wrong.  Selecting `'ABA'`
also drops `'2band'` from the model popup, because no such file will ever
exist.

| file | what it does |
|---|---|
| `plot_abc.m` | Landau fan (`Edos`) and DOS at `E_F` over (B, dU) (`ndos`) |
| `plot_abc_slider.m` | bands + DOS with a dU slider and a model toggle |
| `plot_dos_shifted.m` | DOS vs gate filling, shifted to the Fermi level |
| `plot_gatemap.m` | gate map at fixed field, live broadening |
| `abc_datafile.m` | builds the filename, checks the file's own `n_layers` |
| `abc_nu_lines.m` | the fan lines, computed from the layer count |

Everything else is in `matlab/trilayer_only/`, which has its own README
saying why, and how to revive one.

The scripts build the DOS **from the raw levels**, applying the broadening
themselves, which is the whole reason the exports carry levels rather than a
pre-broadened DOS: the linewidth stays a live parameter.

Base MATLAB only -- no toolboxes.  (In particular `prctile` is deliberately
avoided; it needs Statistics and Machine Learning.)

Two things to know about the colour scaling.  A Gaussian decays to ~1e-50
between levels, so those pixels are numerically nonzero but physically
meaningless; a percentile-based log range would stretch the colour map over
~60 dead decades and the figure comes out uniformly saturated.  Both scripts
therefore floor the log scale a fixed number of `DECADES` below the peak.
And `plot_dos_filling_vs_B.m` shows `dU` as its own panel, because with a
single gate `dU` is not a free axis -- it is set by the filling and the
field, `dU = nu*(e*B/h)/kappa`, and so varies across the plot.

## Performance notes

The eigenvector step of `eig_banded` dominates everything, so two
optimisations matter:

1. **Asymmetric energy ranges.**  In `n(mu) = sum [CDF(mu-E) - CDF(-E)]` a
   level far above `mu` contributes nothing and one far below contributes
   equally at both ends, so only `[0, mu]` plus a few linewidths is needed.
   `e_range=(lo, hi)` exploits that; it both shrinks the basis and cuts the
   number of levels solved for.
2. **`solve_levels_vals`**, an eigenvalue-only path (~20x faster), used by
   `solve_auto` when layer weights are not requested.  It cannot use the
   eigenvector tail filter, so it identifies truncation artefacts as the
   levels that *move* when the basis size changes.

That second one has two traps worth knowing about, both found the hard way:

* **The matching tolerance is load-bearing.**  Genuine levels agree to 0 or
  ~1e-16 eV; artefacts usually move by ~1e-3.  But an artefact that lands
  near a flat valley-polarised zero mode is pinned by the same mechanism as
  the real level, and one was measured drifting only **2e-9 eV**.  At the
  original tolerance of 1e-7 it survived and drew a spurious horizontal
  stripe across the DOS map.  The tolerance is now 1e-11.
* **The detector can be blind.**  Where the artefacts are *exact* zero modes
  -- the two-band models, and `full_minimal` -- they are pinned to E = 0
  in every basis size and invisible to energy matching.  `solve_auto` falls
  back to the eigenvector path when it finds no artefacts at all, and the
  fast path is restricted to `FAST_SAFE` (the full model), where
  `test_fast_solver_matches_eigenvector_solver` demonstrates exact agreement
  over 24 cases and a 442-point grid scan found zero mismatches.

## Why the Landau fan lines are straight

A natural worry: the Hamiltonian varies drastically with gate voltage (dU
runs over 400 meV across these maps), so the fan lines ought to warp away
from straight.  They do not, and the reason is worth stating because it is
more general than it first looks.

**Gaps sit at integer filling, whatever the Hamiltonian is doing.**  A
Landau level holds `e*B/h` states per unit area regardless of the
dispersion, so "k levels filled" means `n = 2k * e*B/h` -- a straight line
through the origin of the (n, B) plane.  This is the Streda relation and it
is insensitive to the band structure entirely.  Measured over 405 gaps
spanning B = 2-12 T and dU = 20-200 meV in `full_minimal`, every gap
centre lands on an even integer `nu` with deviation **exactly zero**.

So the dU dependence of the Hamiltonian cannot bend a fan line.  What it
controls instead is *which* `nu` are gapped and *how wide* the gaps are:

```
  nu   gaps   min    median    max      (gap width, meV)
   6     42   2.02     3.73   17.52
  10     44   2.05     4.02   19.44
  14     43   2.00     6.95   19.54
```

A tenfold spread in width at fixed `nu`, and lines that come and go: at
B = 8 T, dU = 50 meV there are gaps at nu = 8, 10, 12, 14, 16, 18, but at
dU = 120 meV only nu = 6 and 16 survive.  Level crossings terminate a line;
they never bend it.

**The second reason is an assumption, not physics.**  These maps impose
`n = kappa * dU` exactly, so the gate-voltage-to-density step is linear by
construction.  In a real device it is not -- gate charge splits between
adding carriers and raising E_F (quantum capacitance), which is the
mechanism that would warp a fan in the (V_gate, B) plane.  For this
geometry it is negligible: crossing a 10 meV gap costs ~10 mV out of a
~72 V sweep for a 300 nm oxide, about 0.01%.  A thin top gate, or a much
lower DOS, would make it visible.

**What is actually missing is the moire.**  Streda lines emanate from
*every* B = 0 gap, not only charge neutrality.  A real ABC/hBN sample has
moire band gaps at filling +-4, which launch their own fans from
(filling = +-4, B = 0) -- the satellite fans characteristic of these
systems -- plus Hofstadter structure at higher flux.  This model has only
the dU-induced gap at filling 0, so every line radiates from a single
origin.  That is a direct consequence of treating the sample as weakly
perturbed ABC, and it is the main qualitative feature the model cannot
produce.


## Orbital magnetization

A **zero-field** quantity, and the only one in this package that is: how much
orbital magnetic moment one valley carries when the chemical potential sits at
`mu`.  `abc_ll/orbital.py` computes it, `scripts/export_orbital.py` drives it.

```
$PY scripts/export_orbital.py full 3
DU_LIST=0.05,0.10 NK=800 $PY scripts/export_orbital.py full 6
```

Three outputs in `$ABC_DATA`:

```
orbital_full_3L.mat                 mu axis, both terms, density, filling, Chern
orbital_full_3L.pdf                 four panels against mu and density
orbital_full_3L_vs_filling.pdf      the Lz term, the Oz term and M, against filling
```

About **two minutes** at the trilayer defaults, single process -- this is a
k-grid calculation, not a Landau-level solve, and none of the cost warnings
elsewhere in this file apply to it.  Six layers is roughly 8x that (a 12x12
matrix per k-point instead of 6x6).

The filling axis is states per moire cell at the documented 9.45 nm ABC/hBN
period, carried in the `.mat` as `filling` alongside `moire_cell_area_m2`.
It is **not transferable between samples** -- it divides by a cell area that
depends on the twist angle -- so `n_total_cm2` is there too and is the axis
to compare devices on.  1 state/cell = 1.29e12 cm^-2; the gate reaches
filling 3.81.

The definition is the modern theory (Xiao, Chang & Niu, RMP 82, 1959 (2010),
Eq. 3.8), per valley, at `T = 0`:

```
M(mu) = sum_n int d2k/(2 pi)^2 f_n(k) [ m_n(k) + (e/hbar)(mu - E_n(k)) Omega_n(k) ]
```

**Both terms are kept.**  They are reported separately as `M_self_K` and
`M_berry_K`, but read the warning below before using either on its own: a
calculation that keeps only `int f m_n` does not merely lose magnitude, it
gets the sign wrong.

### The two terms are individually cutoff-divergent -- only the sum is physical

This is the single most important thing to know about these numbers, and it
is easy to miss because each term looks perfectly well behaved on its own.

For a particle-hole-symmetric two-band model, `m_v = -(e/hbar)|d| Omega_v`
and `E_v = -|d|`, so in the integrand

```
m_v + (e/hbar)(mu - E_v) Omega_v  =  -(e/hbar)|d| Omega_v + (e/hbar)(mu + |d|) Omega_v
                                  =  (e/hbar) mu Omega_v
```

**the `|d|` weight cancels exactly.**  That weight is what makes each term
separately log-divergent -- `int |d| Omega d^2k` diverges logarithmically
because `|d|` keeps growing while `Omega` falls as `1/k^2` times it.  Measured
at dU = 100 meV, valley K, mu mid-gap, over patch half-widths 0.9 to 2.8 eV:

```
  N   kmax_ev   M_self   M_berry   M_total    dM/dmu / (e/hbar) * 2pi
  3     0.9     0.7706   -0.7578    0.0128           -1.49594
  3     1.4     0.7177   -0.7068    0.0109           -1.49915
  3     2.0     0.5855   -0.5757    0.0098           -1.49980
  3     2.8     0.2946   -0.2857    0.0089           -1.49999
  6     0.9     3.4629   -3.4273    0.0357           -2.99533
  6     1.4     3.2565   -3.2230    0.0335           -2.99910
  6     2.0     2.7858   -2.7535    0.0322           -2.99980
  6     2.8     1.7551   -1.7238    0.0314           -2.99999
```

The two terms each fall by a factor of ~2.6 across that range and track each
other to three or four decimals the whole way.  The mesh is fully converged
here (nk 250/400/700 agree to 4 decimals), so this is cutoff, not resolution.

**Consequences.**  `M_self` and `M_berry` have no cutoff-independent value and
no N scaling that survives a change of patch -- at `kmax_ev = 1.4` the ratio
`M_self(N=6)/M_self(N=3)` is 4.54, at 2.8 it is 5.96.  Do not quote either
alone, and do not read a layer-count trend off them.  The gap slope is the
opposite: it converges onto the exact `-N/2` as the patch grows, to five
decimals, because it is the one combination `|d|` drops out of.

So the physical orbital magnetization in the gap is fixed entirely by the
valley Chern number, `dM/dmu = g_spin (e/hbar) C/(2 pi)` with `C = -xi N/2`,
and is therefore **exactly linear in the layer count** -- for the same
winding reason the Berry curvature is.

### Settings

| | |
|---|---|
| `DU_LIST` | comma-separated dU in eV.  Default `0.025,0.05,0.10,0.20` scaled by `(N-1)/2`, so the same *density* range is covered at every layer count.  **dU = 0 is rejected** -- see below |
| `MU_MAX`, `NMU` | mu axis, half-width in eV about charge neutrality and point count.  Default 0.15 eV, 601 |
| `KMAX_EV` | k-patch half-width as `hbar v k` in eV.  Default **1.4**, much larger than the 0.40 used for orbit tracing -- see the convergence table |
| `NK` | points per k axis; the patch is `NK x NK`.  Default 600 |
| `ETA` | Kubo level-repulsion cutoff, eV.  Default 1e-3 |
| `CONVERGE` | 1 (default) to run and print the convergence study, 0 to skip |

### Units and sign

`M` is a **two-dimensional** magnetization -- moment per unit area, SI unit
**A**.  `orbital.to_mub_per_nm2` converts to `mu_B/nm^2`, which is what the
figure uses.  The spin factor of 2 is included (the Hamiltonian is spinless
and there is no spin-orbit coupling here, so the two species are degenerate).

The moment is `m_n = -(e/hbar) * Lz_n`, with `Lz` the Kubo sum that
`abc_ll/semiclassical.py` already computed for the Onsager route and `e > 0`
the elementary charge.  That sign is derived in the module docstring and then
*pinned numerically* -- it is not taken on trust.  See the validation below.

### Two things that are exactly true, and one that is not

**`M_K(mu) = -M_K'(mu)`, at every dU.**  Time reversal is unbroken at `B = 0`,
so the two valley curves are exact mirrors, the total orbital magnetization of
the sample is zero, and the physical content is the **valley-contrasting**
moment `M_K - M_K' = 2 M_K`.  Verified to 2.4e-14.

**`M_K(mu; dU) = -M_K(mu; -dU)`**, from centrosymmetry composed with time
reversal, the same argument as `test_inversion_symmetry` on the spectra.
Verified to 1.8e-15.

**The absolute `M` is not patch-independent.**  Every occupied deep band
contributes and a continuum k.p model has no zone boundary to stop the
integral.  So the exports carry `M_rel = M(mu) - M(mu_CNP)` and **that is what
should be plotted**; the convergence table below is printed on every run so
the question is never left open.  In practice both converge acceptably, but
only `M_rel` is guaranteed to.

### What is validated, and how

Nothing here is checked against a stored number this code produced.

| check | what it pins | measured |
|---|---|---|
| time reversal | every sign in the Kubo sum | 2.4e-14 |
| inversion | the same, independently | 1.8e-15 |
| **valley Chern number** `C = -xi*N/2` in the gap | the sign **and normalization** of `Omega` -- a symmetry cannot do this, since both valleys could be wrong by one factor | -1.4983 to -1.4993 vs -1.5 over dU = 25-200 meV |
| **quantized gap slope** `dM/dmu = g_spin (e/hbar) C/(2 pi)` | the *relative* normalization of the two terms of `M` | measured/predicted = **1.00000000** at every dU |
| two-band identity `Lz = -(dE/2) Oz` | `m` given `Omega`, hence the overall sign | exact, 0.00e+00 |

The chain closes: the Chern number fixes `Omega`, the two-band identity then
fixes `m`, and the gap slope fixes how the two combine.

The numbers above are rhombohedral. The machinery itself is model-generic
and goes through `bands.build_k`, so it runs unchanged under ABAB -- but the
**physics it validates against does not carry over**, in three ways.

**1. The Bernal valley Chern number is not `N/2`.** The natural guess --
`floor(N/2)` bilayer-like blocks contributing one each -- was measured and
is wrong. `C_K` at the CNP, full model:

```
   N   guess   measured   eta: 4e-3 -> 2.5e-4 eV            verdict
   2    -1.0    -0.9994   -0.9969 -> -0.9996                converged
   3    -1.5    -2.4655   -2.170  -> -2.490  (~ -5/2)       converged
   4    -2.0    -0.0119   -0.159  -> -0.0023 (-> 0)         converged
   5    -2.5       --     -0.94, -0.32, +2.00, +5.93, +8.84 DIVERGES
   6    -3.0       --     +0.047 -> +0.556, still climbing  NOT CONVERGED
```

`N = 2` agrees only because a Bernal bilayer *is* an ABC bilayer; it is the
control that shows the machinery is sound, not a confirmation of the rule.
`N = 3` and `N = 4` are converged in all three knobs (kmax, nk and eta all
monotone) and those two stand. At `N >= 5` the gap is below ~1 meV, so the
default `eta = 1e-3` eV is *larger than the gap* and the Chern number is not
computable here at all -- **do not quote a value for `N >= 5`.** The
mechanism behind -5/2 and 0 is **not established**.

Because there is no trustworthy prediction, the `expect` column prints `--`
for ABA at `N >= 3` rather than a number that would invite calling a real
result a discrepancy. The hard check never used it: the printed `meas/pred`
ratio divides by the *measured* `C`.

**2. At odd N the inversion check is skipped, not run.** An odd-N Bernal
stack has no inversion centre, so `M_K(dU) = -M_K(-dU)` is not expected to
hold. It was reported as `FAIL` (ratio 1.01) until that guard existed.

**3. Most Bernal rows report no gap to quantize.** With gaps of 0.2-7.7 meV
the `(gap too narrow to sample the slope)` and `BANDS OVERLAP -- semimetal`
branches fire on nearly every row above `N = 2`. That is the honest outcome,
not a failure.

The ABC path is unaffected by all of this -- `full 3` still gives `-1.4983`
to `-1.4993` against `-1.5`, ratio `1.00000000`.

**Runtimes** at defaults, measured: `N = 2` 1.1 min, `N = 3` 2.9 min,
`N = 4` 6.2 min, `N = 5` 9.4 min, `N = 6` 19.1 min.

### Convergence (trilayer, dU = 100 meV, `max|M_rel|` in mu_B/nm^2)

```
 kmax_ev    nk     C(gap)   max|M_rel|
     0.4   600   -1.42738     0.468665      <- the orbit-tracing patch is too small
     0.9   600   -1.49583     0.492356
     1.4   600   -1.49906     0.493978      <- default
     2.0   600   -1.49971     0.493770
     1.4   300   -1.49906     0.494253
     1.4   900   -1.49905     0.493606
```

The error is **patch size, not mesh**: tripling `NK` moves nothing, while
`KMAX_EV` matters a lot.  The Berry curvature has a power-law tail, so the
`kmax_ev = 0.40` that is right for tracing orbits (where only the enclosed
area matters) leaves 2.4% of the curvature outside the patch.  `eta` is
likewise a non-issue -- 4e-3 to 2.5e-4 eV moves `max|M_rel|` by 0.1%.

### Where it does not apply

* **dU = 0.**  Same limitation as the semiclassical fan, for the same reason:
  the chiral touching is gapless, its Berry curvature is a delta function that
  no grid sum resolves, and every quantity collapses to zero.  `du_list`
  **raises** rather than returning a plausible zero, and
  `test_gapless_du_zero_gives_no_curvature` pins the behaviour so it is
  recognised as this known limit rather than investigated as a bug.
* **Single particle, as everywhere else here.**  No interaction-driven
  valley polarisation; this is the moment a valley would carry *if* it were
  the occupied one.
* **Bernal stacks above `N = 2`, for the in-gap statements.**  The gap is
  0.2-7.7 meV and often negative (see the table under "Stacking order"), so
  there is usually no plateau to read a quantized Chern number or gap slope
  off, and above `N = 4` the default `eta = 1e-3` eV exceeds the gap and the
  Chern number stops converging altogether.  `M(mu)` itself is still
  computed and still meaningful.  The exporter skips the affected checks
  with a printed reason rather than reporting a number, and prints `--`
  where it has no prediction to offer.
* **Odd-N Bernal stacks, additionally, for the inversion check.**  No
  inversion centre, so `M_K(dU) = -M_K(-dU)` does not hold and the check is
  skipped rather than failed.

Scale, for orientation: `max|M_rel|` runs 0.13, 0.26, 0.49, 0.88 mu_B/nm^2 at
dU = 25, 50, 100, 200 meV -- roughly linear in dU over this range.

## Semiclassical Onsager fan

An independent route to the same spectrum: trace constant-energy orbits at
B = 0 and quantize their areas, instead of diagonalizing in a Landau basis.
The machinery is the engine in `hofstadter/source_code/semiclassical`, which is
otherwise driven by a moire bilayer.  Nothing in that tree is modified --
`abc_ll.semiclassical.engine()` imports `isoenergy.get_energy_resolved_data`
and `onsager.onsager_fan_band` and calls them directly, which is its documented
post-processing API.

**Which half computes what.**  Worth being explicit, because it is easy to
assume the engine owns the band-geometry quantities and it does not.
`abc_ll/semiclassical.py::kubo` computes the Berry curvature `Oz` and the
orbital moment `Lz` **here**, by a Kubo sum over states on a k patch, mirroring
the engine's `bandstructure.py::_kpoint_worker` term for term; the engine is
handed those arrays and contributes the contour tracing, the orbit areas and
the quantization.  So `Oz` and `Lz` are available without the engine present,
which is what `abc_ll/orbital.py` uses.  Note also that the engine's `dL_dE` is
`int d2k (-df/dE) Lz` -- a Fermi-surface derivative of the **self-rotation part
only**, with no `(mu - E) Omega` term.  It is the right object for the Onsager
condition and the wrong one for a magnetization; see
[Orbital magnetization](#orbital-magnetization).  Point `ABC_SEMICLASSICAL_DIR` elsewhere if the engine
moves -- its default is one machine's local path, so **on any other machine
this section needs that variable set**, and without it the exporter raises
and the six tests that use it skip.

```
$PY scripts/export_semiclassical.py full 3     # -> data/semiclassical_full_3L.mat
$PY scripts/trilayer_only/compare_semiclassical.py six_band
matlab -batch "addpath('matlab/trilayer_only'); plot_semiclassical"
```

The exporter takes a layer count like the others, but **the conduction-band
problem below is unresolved at every layer count** -- making it layer-aware
did not touch `bc_sign()`.  The comparison script and the MATLAB plotters
for it were not generalised and live in the `trilayer_only/` directories.

The condition solved is

```
S(E)/(2 pi)^2 = (|B|/phi0) * [ (n + 1/2) - sign(B)*Phi_B/(2 pi) - (dL/dE)/(2 pi) ]
```

with no susceptibility term.  Levels come out cumulatively as `_S` (area only),
`_SB` (+ Berry phase) and `_SBM` (+ orbital moment).

### Read `_SBM`

Scored against the exact levels, as a fraction of the local level spacing,
split by Landau index (the lowest three on each side of neutrality are dropped
-- the zero-mode multiplet is not a semiclassical object):

| model | term | index 3-7 | index 8+ |
|---|---|---|---|
| `full` | S | 0.336 | 0.221 |
| `full` | SB | 0.302 | 0.316 |
| `full` | **SBM** | 0.256 | **0.043** |
| `full_minimal` | **SBM** | 0.113 | **0.061** |
| `two_band_minimal` | S | 0.351 | 0.551 |
| `two_band_minimal` | SB | 0.149 | 0.230 |
| `two_band_minimal` | **SBM** | 0.094 | **0.059** |

The index split is the whole story.  Semiclassics is an expansion in 1/n, so a
correct treatment must get *better* with index.  Only `SBM` does: 0.26 -> 0.04
for the full model.  `S` barely moves and `SB` does not improve at all.  The
Berry phase and the orbital moment are both first order in B and are not
alternatives -- taking one without the other leaves an error that does not
vanish at large n, which is why `_SB` scores no better asymptotically than
bare Onsager despite looking better on a lumped average.

### Three things that had to be got right

**`Bmultiplier = 1`, not the engine's default of 4.**  That 4 is an untraced
empirical factor tied to the Hofstadter flux convention (`doc_technical.md`,
"The Bmultiplier factor").  There is no moire cell here, so the textbook value
applies.  It is checkable: for the minimal two-band model at dU = 0,
`E = (hbar v k)^3/gamma1^2` gives `S = pi k^2`, and with the chirality-3 Berry
phase `3 pi` the condition yields `E_n ∝ (n-1)^(3/2)` against the exact
`sqrt(n(n-1)(n-2))` -- agreeing to 0.35% by n = 13.  At `Bmultiplier = 4` every
energy is out by `4^(3/2) = 8`.  `tests/test_semiclassical.py` pins both.

**`vol_M` is a normalization handle, not a cell area.**  The engine uses it only
through `cell_area = (2 pi)^2/(vol_M nk1 nk2)`.  With a uniform patch we set
`vol_M = (2 pi)^2/(nk1 nk2 dk^2)`.  The mesh must therefore be **isotropic**:
`isoenergy._shoelace_area` works in grid-index coordinates and applies one
`cell_area`, so unequal `dkx`, `dky` would scale every orbit area silently.

**The patch is not a torus**, so contours are traced with `periodic=False` and
orbits reaching the border are dropped *silently*.  The patch is sized at
`hbar v k = 0.50 eV` because the worst case in the dU grid -- the 160 meV orbit
at dU = 200 meV -- reaches 0.4002, and a 0.40 patch loses exactly that one.

### Where it does not apply

* **dU = 0.**  A gapless chiral touching has its Berry curvature concentrated
  in a delta function at the touching point, which no grid sum can see:
  `enclosedBC` comes out identically zero and `_SB`/`_SBM` collapse to `_S`.
  Every dU is still computed, but `flux_converged` in the output flags the
  gapless ones and they must not be read as Berry-corrected.  Recovering this
  case needs a Wilson loop along the contour rather than a surface integral.
* **The zero-mode multiplet.**  No orbit-area argument produces the 4N-fold
  level at neutrality; expect the fan to be wrong at the lowest few indices.
* **Multiple pockets.**  `onsager_fan_band` quantizes only the largest orbit,
  but a Mexican-hat band has a second one and trigonal warping adds satellites
  below the Lifshitz energy.  The exporter calls the engine once per pocket
  column and tags the output `_p0`, `_p1` -- extra calls, not a change to the
  engine.


## Physics worth knowing before trusting a plot

* The zero-mode multiplet is 4N-fold (N orbital x 2 spin x 2 valley) -- 12
  at three layers, 24 at six -- and a displacement field splits it **by
  valley, not by orbital index**: in the minimal model all `N` zero modes of
  K sit at exactly `+dU/2` and all `N` of K' at `-dU/2`.  They stay flat in
  `B`.  The full model keeps this structure but moves and disperses the
  levels.
* Everything here is **single-particle**.  The 4N-fold multiplet is exactly the
  degeneracy that interactions are known to lift in rhombohedral graphene; any
  symmetry breaking within it is outside this model.
