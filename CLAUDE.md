# ABC multilayer Landau levels — working notes

## What this is

Landau level spectra of ABC (rhombohedral) graphene in a vertical
displacement field, and plots of the resulting density of states. Single back
gate, so density and interlayer potential are locked together.

**The layer count is a free parameter**, `ABCParams.n_layers`, default 3.
`DEFAULT.with_(n_layers=6)` in Python; `<model> <nlayers>` or `NLAYERS=` on
every exporter's command line; an `nlayers` setting at the top of each live
MATLAB tool. The 6-layer device is the reason it was made free.

**Scope: quick, rough calculations.** This is a small continuum-model
calculation to get a feel for the landscape, not a research codebase. The
physics is textbook; what takes the effort is the pile of small conventions
that each silently give a wrong-but-plausible answer. Keep additions
proportionate — a one-line fix should be a one-line fix.

The sample is ABC graphene weakly perturbed by an hBN moire (period 9.45 nm).
The moire is **not** modelled; it enters only as the gate calibration, 4 states
per moire cell at dU = 200 meV. Hofstadter physics is deliberately out of scope
— the user has separate machinery for that.

## How to work on this

- Do what was asked, nothing adjacent. If extra work looks warranted, say what
  and why and wait. This has been a repeated problem.
- Before launching anything that takes more than a few minutes, estimate the
  cost and say what will be overwritten.
- Don't re-derive settled things. `README.md` records why the conventions are
  what they are; `plotting_summary.md` covers the MATLAB side.

## Layout

```
abc_ll/          params, models, bands (B=0), landau (LL solver), twoband,
                 dos, matio, plotstyle
abc_ll/semiclassical.py   ABC bands fed to the external Onsager engine
scripts/         exporters + diagnostics; _cli.py parses "<model> <nlayers>"
scripts/trilayer_only/    superseded / not layer-aware (has its own README)
matlab/          plot_abc, plot_abc_slider, plot_dos_shifted, plot_gatemap,
                 abc_datafile, abc_nu_lines
matlab/trilayer_only/     not layer-aware (has its own README)
tests/           test_validation, test_regression_n3, test_multilayer,
                 test_semiclassical, test_export_grids
data/            generated .mat — not small, not in git history by design.
                 Only the fallback: `$ABC_DATA` overrides it, and is the
                 intended setup (generated data belongs outside the repo).
```

`ABC_DATA` is resolved in exactly two places — `scripts/_cli.py` for the
exporters and `matlab/abc_datafile.m` for the plotting tools — so both
halves of the pipeline always agree on one tree. Change them together.
`matlab/trilayer_only/` ignores it, as does `figures/`.

Run tests with `$PY -m pytest tests/ -q`, where `$PY` is the repository's own
`.venv\Scripts\python.exe` — there is no `python3` or `python` on this
machine's PATH. See README, "The interpreter". Takes about 4.5 minutes, or
1 minute without the semiclassical engine, when 6 tests skip.

`tests/test_regression_n3.py` asserts with `atol = 0` that nothing moved at
`n_layers = 3`, against `tests/data/baseline_n3.npz` (committed, 59 kB,
regenerate only with `tests/make_baseline.py` and a reason).

## Conventions that bite

- Basis `(A1,B1,...,AN,BN)`, layer-major; dimers `(B(i),A(i+1))`; low-energy
  sites are the chain ends `A1`, `BN`. `gamma2` couples the vertically
  aligned `A(i)`/`B(i+2)` and enters as `gamma2/2`. Every matrix element
  comes from `params.stack_couplings`, which both `bands` and `landau` read
  — do not write a Hamiltonian entry anywhere else.
- Omitted for `N >= 4`: layer `i+3` is vertically aligned with layer `i`
  (stacking period 3), so `A(i)/A(i+3)` and `B(i)/B(i+3)` couplings exist.
  Standard continuum models drop them; so do we. (At N=3 this is the old
  "no gamma5 in ABC" statement.)
- Layer potentials evenly spaced `-dU/2 .. +dU/2`; at N=3 that is
  `(-dU/2, 0, +dU/2)`. Layers ordered bottom first; the top layer is the one
  of interest, so negative dU is a physically meaningful half of the range,
  not a mirror.
- Model keys are `full`, `full_minimal`, `two_band_minimal`, `two_band`,
  `two_band_folded(_minimal)`. `six_band`/`6band`/`2band` still resolve as
  aliases; `full` is what gets written to files.
- Valley `xi = +1` is K. `pi = xi*pi_x + i*pi_y`; at `xi = +1`, `v*pi = omega a†`.
- Energies eV internally, meV in exports. Lengths m, densities m^-2.
- **Charge neutrality is not E = 0** for the full model: delta and gamma4 put
  it at +6.3 meV. Every export carries `cnp_eV`. Exactly zero for the minimal
  and two-band models.
- The zero-mode multiplet is `4N`-fold (N orbital x 2 spin x 2 valley) and
  straddles neutrality, so the first gap is at `nu = +-2N` and the sequence
  is `+-(2N, 2N+4, ...)`, not multiples of 4. Trilayer +-(6,10,14);
  six layers +-(12,16,20). `matlab/abc_nu_lines.m` computes it — never
  hardcode the sequence.
- The gate axis comes from the back-gate capacitance, `dos.backgate()`:
  `n = C*V` (C = 6.15e15 m^-2 V^-1, V_max = 8 V) and
  `dU = D*(N-1)*d0`. So the **density** the gate reaches is independent
  of N, and the **dU** is not: 0.199 eV at N=3, 0.498 eV at N=6. Never
  hardcode 0.2 — exporters get the range from `_cli.gate_axis`.
  C is a generic number, not this sample's; it must be measured per
  device. Report absolute density, not filling, which needs a twist
  angle and is not comparable between samples.
  `dos.moire_gate()` is the older filling-anchored gate, kept because
  the regression baseline locks to it; the two agree to 4.4%.
- `gamma2` only reaches the low-energy pair directly at N=3, where `A1-B3`
  *is* that pair. At N>3 it costs `(v pi^dg)^(N-3)`, so the ~10 meV
  Dirac-splitting story is trilayer-specific. Do not expect it at six
  layers.
- Gaussian broadening, not Lorentzian: 1/E^2 tails make the in-gap DOS depend
  on the retained energy range.
- The dU axis of the levels and zero-field files is **one shared axis**,
  defined in `_cli.du_axis` (41 points, 10 meV base step at N=3).
  `plot_abc_slider.m` compares the two at 1e-9 and refuses the pair if they
  differ. Never give either exporter its own `NDU` default again — that is
  exactly how it broke. The DOS map keeps its own, finer `NDU_MAP`.

## Numerical traps already hit

- **Basis truncation.** `suggest_n_ll` undersized at low field discarded 45 of
  103 genuine levels at 1.5 T. `solve_auto` now grows the basis until the drop
  count is acceptable. Three distinct artifact mechanisms exist; the fast
  energy-matching path is only safe for `full` (`FAST_SAFE`) — reconfirmed
  at six layers, where the detector is still blind for `two_band_minimal`
  and undercounts for `full_minimal`.
- **Adaptive energy windows** are bounded at `e_max = 0.45` eV. Unbounded
  growth OOM-killed the worker pool.
- **`cnp_energy` is model-aware.** Using full-model bands for a minimal-model
  file offsets every filling derived from it.
- **The extended `two_band` model is unusable at finite Landau index.**
  Every term is a power of `(|v pi|/gamma1)^2` and `|v pi|^2 -> omega^2 n`,
  so any truncation diverges at high index — and it is *worse* at larger N,
  since the series now runs to `(|v pi|/gamma1)^(2N-2)`. `'2band'` maps to
  `two_band_minimal` everywhere. See `plotting_summary.md`.
- Its terms were **measured, not derived**: `scripts/extract_two_band.py`
  reads them off the exact Loewdin folding by angular-harmonic decomposition.
  The previous hand-derived trilayer dU term was wrong (O(k^2) where the
  folding gives O(k^4), ~200x too large at |v pi| = 0.08 eV) and the
  delta/gamma4 shift was missing. If you touch `abc_ll/twoband.py`, re-run
  that script rather than re-deriving.
- **Truncation artefacts are exactly N per valley**, measured for every
  banded model at N = 1,2,3,4,6 by `scripts/calibrate_truncation.py`. Hence
  `drop_floor(N) = 2N`, `artifact_cap(N) = 2N+2` (6 and 8 at N=3, as
  before). Too low and good solves raise; too high and spurious levels reach
  the DOS as horizontal stripes that look like physics.
- **Cost grows steeply with N**: the matrix is 2N x 2N per Landau index *and*
  the band flattens as k^N. Run `scripts/time_one_point.py full 6` before any
  grid. Measured: six-layer levels file 0.3 h, layer-resolved DOS map 5.4 h
  (1.2 h from B = 2 T, 0.8 h without layer resolution). The low-field end
  dominates completely.
- **Background jobs**: `nohup bash script.sh` works; backgrounded compound
  commands with `&&` die silently. Use `$PY -u` or the log stays empty.
  A task-completion notification refers to the shell wrapper, not the detached
  job — check the log before assuming it finished.
- **Killing the wrapper does not kill the pool.** Stopping the shell that
  launched an exporter leaves its 61 worker processes running, detached and
  invisible to whatever stopped it. Kill the python processes themselves, and
  re-check, or the next run contends with the old one.
- **The single-threaded tail is not a hang.** When the solve finishes the
  pool shuts down, every worker vanishes, and the machine drops to ~2% CPU
  while array assembly and `savemat` of a several-hundred-MB file run on one
  core. This cost two hours of six-layer compute once, killed on the strength
  of a *snapshot* of the process table. Sample CPU twice before concluding
  anything; a process accumulating CPU between two samples is working. The
  progress and `[hh:mm:ss]` phase lines (`_cli.progress` / `_cli.step`, one
  line per 5% of the loop's iterations) exist so this question never has to
  be answered forensically again. `PROGRESS_FRACTION` is a constant on
  purpose — progress is not a physics parameter and gets no env var.
- **`time_one_point.py` is optimistic at six layers.** It probes at
  `DU_PROBE = 0.10` eV, but the N=6 gate axis runs to ±0.498 eV, where the
  window holds many more levels. Measured: it predicted ~69 min for a
  150×500 levels grid that actually took ~2 h. Probe at the dU you will
  actually run, or treat its number as a lower bound.

## State

Working and tested at any layer count: the Landau solver, the DOS stage, the
exporters, and the four live MATLAB plotting tools. 206 tests pass.

Data filenames always carry the layer count — `levels_full_6L.mat`,
`dosmap_full_6L_g1meV.mat`. Built by `matio.data_name` and
`matlab/abc_datafile.m`; change both together. The count is in the file too,
and `abc_datafile.m` checks they agree.

**Open issue — semiclassical conduction band.** `scripts/export_semiclassical.py`
feeds the ABC bands to the orbit-area/Onsager engine — the `semiclassical`
directory of the Hofstadter repo, located via `$ABC_SEMICLASSICAL_DIR` or, if
that is unset, a sibling checkout at `../Hofstadter/semiclassical` (imported,
never modified; see `abc_ll/semiclassical.py`). It matches
the exact levels well on the valence side of every model and poorly on the
conduction side. `NOTES_semiclassical_sign.md` records what has been ruled out:
Oz, Lz, dL/dmu, the orbit areas and `Bmultiplier` are all verified correct, so
the remaining freedom is the per-orbit sign of the first-order-in-B terms.
`bc_sign()` in that exporter is a partial and probably wrong fix. Trust
`two_band_minimal` and six-band valence; do not trust six-band conduction.

Two settled points worth not relitigating: `Bmultiplier = 1` here, not the
engine's default of 4 (verified analytically against `(n-1)^(3/2)`); and the
engine's `vol_M` is a normalisation handle, which forces an isotropic k-mesh.

## Things that are NOT bugs

- Straight fan lines radiating from one origin. A level holds e*B/h states
  whatever the Hamiltonian does, and the gate fixes density independently of B.
- Only one fan origin. A real ABC/hBN sample has satellite fans from the moire
  gaps at filling +-4; this model has only the dU-induced gap at filling 0.
- Zero Berry curvature at dU = 0. The band touching is gapless there and the
  curvature is a delta function no grid sum can see.
- The 3.5 screening factor being a relabel rather than a recalculation. It is
  a fudge on the gate axis, by choice.
