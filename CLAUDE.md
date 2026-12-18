# Multilayer graphene Landau levels (ABC and ABAB) — working notes

## What this is

Landau level spectra of multilayer graphene in a vertical
displacement field, and plots of the resulting density of states. Single back
gate, so density and interlayer potential are locked together.

**The layer count is a free parameter**, `ABCParams.n_layers`, default 3.
`DEFAULT.with_(n_layers=6)` in Python; `<model> <nlayers>` or `NLAYERS=` on
every exporter's command line; an `nlayers` setting at the top of each live
MATLAB tool. The 6-layer device is the reason it was made free.

**The stacking order is a free parameter too**, `ABCParams.stacking`, default
`"ABC"` (rhombohedral); the other value is `"ABA"` (Bernal).
`DEFAULT.with_(n_layers=4, stacking="ABA")` in Python; `<model> <nlayers>
<stacking>` or `STACKING=` on every exporter's command line; a `stacking`
setting at the top of each live MATLAB tool. Aliases (`ABAB`, `bernal`,
`rhombohedral`, any case) are accepted and canonicalised on construction.
See "Stacking" under *Conventions that bite* — it changes more than it looks.

The name `abc_ll`, the class `ABCParams` and the `abc_*.m` prefix are
historical and now mean "multilayer graphene", not "rhombohedral only".
Renaming them would touch every file and move no physics.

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
abc_ll/stacking.py        ABC vs ABA vocabulary and site bookkeeping: which
                 sites are dimers, which models exist, the Bernal block
                 decomposition. The matrix elements are NOT here -- they are
                 in params.stack_couplings, as always
abc_ll/semiclassical.py   ABC bands fed to the external Onsager engine;
                 also computes Berry curvature Oz and orbital moment Lz
                 (Kubo, on a k patch) -- those live HERE, not in the engine
abc_ll/orbital.py         modern-theory orbital magnetization M(mu) per
                 valley, B = 0; builds on semiclassical.kubo
scripts/         exporters + diagnostics; _cli.py parses
                 "<model> <nlayers> <stacking>"
scripts/trilayer_only/    superseded / not layer-aware (has its own README)
matlab/          plot_abc, plot_abc_slider, plot_dos_shifted, plot_gatemap,
                 abc_datafile, abc_nu_lines
matlab/trilayer_only/     not layer-aware (has its own README)
tests/           test_validation, test_regression_n3, test_multilayer,
                 test_semiclassical, test_export_grids, test_orbital,
                 test_bernal (ABAB; checks nothing against a stored number)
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
machine's PATH. See README, "The interpreter". Takes about 5.5 minutes, or
1 minute without the semiclassical engine, when 6 tests skip.

**On a machine with no `.venv` yet**: `pyproject.toml` and `uv.lock` are
committed, so `uv sync --locked --dev` builds the environment and `uv run`
works thereafter. `uv` fetches Python 3.13 itself. Full recipe, and the
six-layer ABC production run with its 6 h budget and its traps, are in
README, "Starting from nothing: a fresh machine". The whole dependency set
is numpy, scipy, matplotlib, pytest — `isoenergy`/`onsager` come from the
optional external semiclassical engine, not from here.

`tests/test_regression_n3.py` asserts with `atol = 0` that nothing moved at
`n_layers = 3`, against `tests/data/baseline_n3.npz` (committed, 59 kB,
regenerate only with `tests/make_baseline.py` and a reason).

## Conventions that bite

- Basis `(A1,B1,...,AN,BN)`, layer-major, for **both** stackings. Every
  matrix element comes from `params.stack_couplings`, which both `bands` and
  `landau` read — do not write a Hamiltonian entry anywhere else. It
  dispatches on `p.stacking` into `_couplings_abc` and `_couplings_aba`; the
  two branches are deliberately written out separately, because the ABC one
  is pinned bit-for-bit by `test_regression_n3.py` and a clever shared loop
  is exactly how that gets broken.
- **ABC**: dimers `(B(i),A(i+1))`; low-energy sites are the chain ends `A1`,
  `BN` — only two of them, which is what makes a 2x2 chiral model
  meaningful. `gamma2` couples the vertically aligned `A(i)`/`B(i+2)` and
  enters as `gamma2/2`.
- Omitted for ABC, `N >= 4`: layer `i+3` is vertically aligned with layer `i`
  (stacking period 3), so `A(i)/A(i+3)` and `B(i)/B(i+3)` couplings exist.
  Standard continuum models drop them; so do we. (At N=3 this is the old
  "no gamma5 in ABC" statement.) **`gamma5` is never read by ABC**, so its
  value cannot move any ABC number.

### Stacking: ABAB is not ABC with a different label

The displacement alternates, so **the dimer bond alternates with it** —
`B1-A2`, `A2-B3`, `B3-A4`, … Three things follow, and everything else in
this section is downstream of them:

1. **Every layer has one dimer and one non-dimer site**, so there are `N`
   low-energy sites, not 2. Dimers are `B(i)` for odd `i` and `A(i)` for
   even `i`; `stacking.dimer_mask` is the single definition and `delta` sits
   wherever it says. **There is therefore no two-band model.** Every
   `two_band_*` key raises under ABA, from `bands.build_k`, `landau.build`,
   `twoband.extended_two_band` and `_cli.parse`. Only `full` and
   `full_minimal` exist.
2. **Reversed layer pairs swap `pi` and `pi^dg`.** The rule that generates
   both tables: writing the sublattice positions as `0, tau, 2tau`, an
   in-plane offset of `+tau` carries `v pi^dg`, `-tau` carries `v pi`, and
   `0` carries a constant. A reversed pair negates every offset. So at even
   `i` (0-based: odd), gamma1 moves from the `(B(i),A(i+1))` slot to
   `(A(i),B(i+1))`, gamma3 moves the other way and becomes `v3 pi^dg`, and
   both gamma4 terms become `-v4 pi`.
3. **Period 2, so `i`/`i+2` are exactly aligned on both sublattices.** The
   non-dimer pair carries `gamma2/2` and the dimer pair carries **`gamma5/2`**
   — a parameter that exists on `ABCParams` only for this. Default 0.038 eV
   (graphite SWMc); `minimal()` zeroes it along with the rest. The skew
   `i`/`i+2` terms and everything at `i`/`i+4` are dropped, same convention
   as ABC's `i`/`i+3`.

Other consequences, all **measured** by `tests/test_bernal.py`:

- **`N <= 2` the two stackings are identical**, entry for entry — a monolayer
  is neither and a Bernal bilayer is both. The strongest regression net there
  is.
- **The minimal model at `dU = 0` decomposes exactly** into `floor(N/2)`
  bilayer blocks with `gamma1 -> 2cos(m*pi/(N+1))*gamma1` plus, for odd `N`,
  a monolayer Dirac block (`stacking.bernal_blocks`). At `N=3` that is the
  textbook `sqrt(2)*gamma1`. It rotates the layer index only, so it survives
  the oscillator truncation and is exact in a finite Landau basis too.
- **The zero-mode count is `N` per valley, same as ABC** (`floor(N/2)` blocks
  x 2, plus 1 if odd). So the `nu = +-(2N, 2N+4, ...)` sequence is unchanged
  and `abc_nu_lines.m` needs no stacking argument. *How a field splits that
  multiplet is not the same* — see below.
- **Odd-N ABA has no inversion centre, so the valleys split at `dU = 0`.**
  Measured 8.9 meV at N=3 and 12.1 meV at N=5, B = 7 T, default parameters.
  ABC at every N and ABA at even N are degenerate to ~1e-15 eV there.
- **Bernal barely gaps at all, at any `N > 2`.** This is the single biggest
  practical difference from ABC and it is measured, not assumed
  (`orbital.band_edges`, nk=1200, gaps in meV):

  | | dU=50 | dU=100 | dU=200 |
  |---|---|---|---|
  | ABC N=3 | 39.68 | 78.60 | 141.38 |
  | ABA N=3 | 1.53 | 2.20 | 3.61 |
  | ABA N=4 | 2.49 | 4.21 | 7.66 |
  | ABA N=5 | **-4.10** | **-1.45** | 0.42 |
  | ABA N=6 (at dU=62.5/125/250) | **-1.62** | 0.63 | 0.22 |

  Two orders of magnitude below rhombohedral, and often negative (band
  overlap, i.e. semimetal). This is the known result that only the bilayer
  and the rhombohedral stacks gap cleanly under a displacement field. So
  **anything assuming a gap at neutrality is void for Bernal at N>2**, the
  same way it is for ABC at N=6 and small dU. Always call
  `orbital.band_edges`; never infer a gap from a sorted state list.
- **Odd-N ABA's "ungapped Dirac block" is a MINIMAL-model statement.** The
  docs here said for a while that an odd-N Bernal stack never gaps however
  large dU gets. That is wrong for the full model. With `gamma2`, `gamma5`
  and `delta` on, the antisymmetric non-dimer pair sits at `-gamma2/2` and
  the dimer pair at `-gamma5/2 + delta` — a sublattice-asymmetric on-site
  splitting, i.e. a Dirac mass — so the block gaps. Set
  `gamma2 = gamma5 = delta = 0` and the gap drops to ~1e-8 eV, mesh-
  independent from nk=300 to 4800 (so: the solve's residual, not the grid
  missing the node). `tests/test_bernal.py` pins both halves.
- **Filenames: an untagged name means ABC.** `levels_full_6L.mat` is ABC;
  `levels_ABA_full_4L.mat` is Bernal. Tagging ABC too would have invalidated
  the existing six-layer runs (the DOS map alone cost 5.4 h) for no physics.
  `stacking` is written *inside* every `.mat` as well, and `abc_datafile.m`
  checks it; a file with no `stacking` field predates this and is accepted
  only for an ABC request. `matio.data_name` and `matlab/abc_datafile.m`
  build the same name — change them together, as with the layer count.
- Layer potentials evenly spaced `-dU/2 .. +dU/2`; at N=3 that is
  `(-dU/2, 0, +dU/2)`. Layers ordered bottom first; the top layer is the one
  of interest, so negative dU is a physically meaningful half of the range,
  not a mirror.
- Model keys are `full`, `full_minimal`, `two_band_minimal`, `two_band`,
  `two_band_folded(_minimal)`. `six_band`/`6band`/`2band` still resolve as
  aliases; `full` is what gets written to files. **Under ABA only `full` and
  `full_minimal` exist** — see "Stacking".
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
- **At N=6 a small displacement field does NOT open a gap.** The valence
  Mexican hat deepens with N and moves out (`hbar v k ~ 0.26-0.28` eV at
  N=6 vs ~0.15 at N=3); below `dU ~ 35 meV` its maximum sits above the
  conduction minimum, so the indirect gap is *negative* and the system is a
  compensated semimetal. Measured gap: -12.7 meV at dU=5, -1.5 at dU=20,
  +21.6 at dU=50, +115.1 at dU=200. The trilayer is gapped throughout.
  Anything assuming a gap at neutrality — quantized valley Chern number,
  the quantized gap slope, a clean in-gap DOS minimum — is void there.
  Use `orbital.band_edges`, which returns a negative gap rather than
  pretending; never infer a gap from the spacing of a sorted state list.
- `gamma2` only reaches the low-energy pair directly at N=3, where `A1-B3`
  *is* that pair. At N>3 it costs `(v pi^dg)^(N-3)`, so the ~10 meV
  Dirac-splitting story is trilayer-specific. Do not expect it at six
  layers.
- Gaussian broadening, not Lorentzian: 1/E^2 tails make the in-gap DOS depend
  on the retained energy range.
- **Orbital magnetization** (`abc_ll/orbital.py`, B = 0) keeps **both** terms
  of the modern theory, `m_n` and `(e/hbar)(mu-E_n)Omega_n`.
  **Neither is separately an observable.** For a PH-symmetric two-band model
  `m_v = -(e/hbar)|d|Omega_v` and `E_v = -|d|`, so the `|d|` weight cancels
  identically and the integrand is just `(e/hbar) mu Omega_v`. That weight
  is what makes each term *log-divergent* alone: across patch half-widths
  0.9 -> 2.8 eV, `M_self` runs 0.771 -> 0.295 (N=3) and 3.463 -> 1.755
  (N=6) while `M_berry` tracks it to 3-4 decimals and `dM/dmu` converges
  onto the exact `-N/2` to five decimals. **So there is no cutoff-independent
  layer-count scaling of `M_self` — do not quote it or read a trend off it.**
  The physical in-gap result is fixed by the Chern number,
  `dM/dmu = g_spin (e/hbar) C/(2pi)`, hence exactly *linear* in N. `m_n =
  -(e/hbar)*Lz_n`; `M` is a 2-D magnetization in amperes, reported in
  mu_B/nm^2, spin factor 2 included. `M_K = -M_K'` exactly (time reversal),
  so the total is zero and the content is `2*M_K`. The **absolute** `M` is
  weakly patch-dependent -- plot `M_rel`, measured from charge neutrality.
  Needs a much bigger k patch than orbit tracing does (`KMAX_EV = 1.4`, not
  0.40: the curvature tail puts the valley Chern number 2.4% off at 0.40).
  dU = 0 is rejected, same gapless-touching reason as the semiclassical fan.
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
  banded model at N = 1,2,3,4,6 **and both stackings** by
  `scripts/calibrate_truncation.py`. Hence `drop_floor(N, stacking) = 2N`,
  `artifact_cap(N, stacking) = 2N+2` (6 and 8 at N=3, as before). The
  Bernal numbers came out identical to the rhombohedral ones, but they were
  measured, not assumed. Too low and good solves raise; too high and
  spurious levels reach the DOS as horizontal stripes that look like
  physics.
- **ABA is NOT on the fast solver path, and the calibration table does not
  show why.** `FAST_SAFE` is `{("ABC","full")}`. The Bernal full model
  looks clean in the table — exactly N unmatched at every N ≥ 2 — but the
  script cannot see *partial* blindness. At ABA N=3, dU=0 and every field
  tried, the fast path keeps one level too many, at exactly `-gamma2/2`
  (+0.010000000 eV): the ladder cut leaves the aligned non-dimer pair
  `A1-A3` dangling and its eigenvalue is pinned there in every basis size,
  so cross-basis matching can never see it drift. Only at exactly dU=0 and
  only at N=3 — but dU=0 is on every exported grid. N=4 and N=6 were exact
  to 3e-16; excluded anyway, same grounds as ABC `full_minimal`. Cost is
  small: anything wanting layer weights already forces the slow path, and
  both production exporters do.
- **The Bernal basis heuristic keys on the *strongest*-coupled block.**
  `lam_max = 2cos(pi/(N+1))`, not `lam_min`. A block with coupling
  `g = lam*gamma1` has `E_n ~ omega^2 n/g`, so bigger `g` is a heavier
  band with closer spacing and more levels in the window. Getting it
  backwards left 28 levels unmatched at N=4 and 60 at N=6 —
  `calibrate_truncation.py` caught it, because it probes at the suggested
  basis with no growth loop.
- **Cost grows steeply with N**: the matrix is 2N x 2N per Landau index *and*
  the band flattens as k^N. Run `scripts/time_one_point.py full 6` before any
  grid. Measured: six-layer levels file 0.3 h, layer-resolved DOS map 5.4 h
  (1.2 h from B = 2 T, 0.8 h without layer resolution). The low-field end
  dominates completely.
- **ABA costs about the same as ABC, for a different reason.** No k^N
  flattening, but `floor(N/2)` low-energy blocks instead of one chiral
  pair, so the window holds more branches: at N=6, B=1 T, |E|<160 meV it is
  438 levels against ABC's 334, at essentially the same n_ll (490 vs 493).
  `time_one_point.py full 6 ABA` extrapolates the layer-resolved map at
  0.8 h, same as ABC. The one real difference is the **total-DOS-only**
  map, where ABC uses the fast path and ABA cannot: 0.2 h vs 0.8 h. The
  production exporter writes layer weights, so it is unaffected.
  Measured end to end at **N=4 ABA**: zero-field file 71 s, levels file
  **976 s**, DOS map **6076 s (1.69 h)**.
- **`time_one_point.py` is far more optimistic for ABA than for ABC.** At
  N=4 ABA it predicted 0.0 h for the levels file and 0.2 h for the map;
  measured 0.27 h and **1.69 h** — an 8.4x miss on the map, against the
  1.7x miss already recorded for ABC at N=6. Same cause (it probes at
  `DU_PROBE = 0.10` eV while the N=4 axis runs to ±0.299 eV, and `NDU_MAP`
  is finer than the levels axis), but Bernal amplifies it because the
  extra low-energy blocks put more levels in the window as |dU| grows.
  **Treat its Bernal number as a lower bound and multiply by ~5.**
- **The Bernal DOS map loses the `dU = 0` column at low field.** The 4-layer
  ABA map came out with **12 bad points of 49 900 (0.024%)**, every one of
  them at exactly `dU = 0` and `B = 1.0-2.78 T`. All six ABC maps have
  **zero** bad points, so this is Bernal-specific, and it is **not** a
  basis-truncation problem — `solve_auto` succeeds at those points.
  It is `dos.fermi_level_and_dos`. At `dU = 0` the gate asks for exactly
  `n_target = 0`, and `dos.py` brackets on the comment *"n(mu) is monotonic
  and vanishes at e0"*, opening the range only upward and leaving just
  `pad = 20 meV` below `e0`. That assumption needs the zero-mode multiplet
  to be particle-hole symmetric about the **B = 0** neutrality energy.
  **`gamma5` breaks it** — it exists only for ABA. Measured at N=4, B=1 T,
  `dU=0`: the ten levels nearest `e0 = -5.0426 meV` are *all below* it
  (-1.07, -1.82, -1.96, -2.80, -4.74 meV, each a valley pair), so with 1 meV
  broadening `n(e0) > 0` and `mu` must run further down than the bracket
  allows. By B = 1.78 T it settles at `e0` again. The thrown error blames
  "large |dU|", which is wrong here — `|dU|` is zero.
  **Undecided: widen the bracket when `n_target == 0`, or leave it.** The
  fix is one condition, but it moves `e_range` at the `dU = 0` column for
  **ABC too**, and `test_regression_n3.py` compares at `atol = 0`.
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

Working and tested at any layer count **and either stacking**: the Landau
solver, the DOS stage, the exporters, the orbital-magnetization stage, and
the four live MATLAB plotting tools. 341 tests; **321 pass, 18 fail, 2
skip** as of 2026-12-18 (was 214/18 before ABAB was added; the 109 new
tests are `tests/test_bernal.py`).

All 18 failures are pre-existing and in `test_regression_n3.py`, which
compares at `atol = 0`. `tools/diag_abc_baseline.py` puts the worst
relative difference at 4.4e-13 against eps = 2.2e-16, almost all of it in
`two_band_folded` (dense block inversion, BLAS-dependent rounding) — so it
is rounding, not physics. The baseline was frozen on different hardware;
the 96f914d commit message already records that, and the same 18 failed
there. **Undecided: regenerate the baseline, or loosen the
`two_band_folded` rows off `atol = 0`.** Until then a real regression would
hide among these 18.

`scripts/export_orbital.py` (~2 min, zero-field) writes
`orbital_<model>_<N>L.mat` and a four-panel `.pdf`. It validates itself on
every run -- time reversal, inversion, the valley Chern number `-xi*N/2`, and
the quantized gap slope (measured/predicted = 1.00000000) -- and prints a
patch/mesh/eta convergence table. Trusted; nothing here depends on the
unresolved semiclassical conduction-band sign, because it never goes through
the Onsager condition.

**Open question — the Bernal valley Chern number is not `N/2`.** The
plan for ABAB predicted `|C| = N/2` from "`floor(N/2)` bilayer-like blocks
contributing one each". That was measured and it is **wrong**. `C_K` at the
CNP, full model, from `scripts/export_orbital.py`:

| N | guess `N/2` | measured | eta 4e-3 -> 2.5e-4 eV | verdict |
|---|---|---|---|---|
| 2 | -1.0 | **-0.9994** | -0.9969 -> -0.9996 | converged; agrees only because a Bernal bilayer *is* an ABC bilayer |
| 3 | -1.5 | **-2.4655** | -2.170 -> -2.490 | converged, `~ -5/2` |
| 4 | -2.0 | **-0.0119** | -0.159 -> -0.0023 | converged, `-> 0` |
| 5 | -2.5 | — | -0.94, -0.32, +2.00, +5.93, +8.84 | **diverges — no value** |
| 6 | -3.0 | — | +0.047 -> +0.556, still climbing | **not converged — no value** |

(N=3 at dU=200 meV, N=4 at dU=150, N=2 at dU=50; the eta columns are from
each run's convergence table.) At N>=5 the gap is below ~1 meV, so
`eta = 1e-3` eV is larger than the gap and the Chern number is simply not
computable with this machinery — **do not quote a number for N>=5**. N=3
and N=4 are converged in all three knobs (kmax, nk, eta all monotone) and
those two stand. **The mechanism is not established.** Because there is no
trustworthy prediction, the `expect` column prints `--` for ABA at N>=3
rather than a number that invites calling a real result a discrepancy; the
hard check was always independent of it, since the printed `meas/pred`
ratio divides by the *measured* C.

Also under ABA: at odd N the **inversion check is skipped**, not run — an
odd-N Bernal stack has no inversion centre, so `M_K(dU) = -M_K(-dU)` is not
expected to hold. It was reported as `FAIL` (ratio 1.01) until that guard
was added. The ABC path is untouched: N=3 ABC still gives `-1.4983` to
`-1.4993` against `-1.5` with ratio `1.00000000`.

Orbital runtimes measured at defaults: N=2 1.1 min, N=3 2.9 min, N=4 6.2
min, N=5 9.4 min, N=6 19.1 min — so the "~2 min" above is N=3 only.

Data filenames always carry the layer count — `levels_full_6L.mat`,
`dosmap_full_6L_g1meV.mat` — and carry the stacking when it is Bernal:
`levels_ABA_full_4L.mat`. **No tag means ABC.** Built by
`matio.data_name` and `matlab/abc_datafile.m`; change both together. Both
the count and the stacking are in the file too, and `abc_datafile.m`
checks they agree; a file with no `stacking` field predates this and is
accepted only as ABC.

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
- **ABA at N <= 2 giving bit-identical numbers to ABC.** A monolayer is
  neither stacking and a Bernal bilayer is both. `test_bernal.py` asserts it.
- **A Bernal stack at N>2 barely gapping, or showing a negative gap, however
  large dU gets.** 1.5-7.7 meV at N=3 and N=4, negative at several dU for
  N=5 and N=6, against 39-141 meV for ABC at N=3. Real physics: only the
  bilayer and the rhombohedral stacks gap cleanly under a displacement
  field. See the gap table under "Stacking".
  (Earlier wording here claimed an odd-N Bernal stack *never* gaps. That
  holds only for the minimal model — `gamma2`, `gamma5` and `delta` give
  the Dirac block a mass. Corrected 2026-12-18.)
- **`export_orbital.py` printing `--` in the `expect` column under ABA, and
  skipping the inversion check at odd N.** Both deliberate: there is no
  trustworthy Chern-number prediction for Bernal (the `N/2` guess is
  measured wrong), and an odd-N Bernal stack has no inversion centre.
- **An odd-N ABA stack showing split valleys at dU = 0.** It has no
  inversion centre. 8.9 meV at N=3 and 12.1 meV at N=5, B = 7 T. ABC at
  every N and ABA at even N are degenerate to ~1e-15 eV there.
- **A `two_band_*` model refusing to run under ABA.** There are N
  low-energy sites, not two; there is nothing to project onto. Deliberate,
  and it raises rather than quietly returning a 2x2 matrix.
