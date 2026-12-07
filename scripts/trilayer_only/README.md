# Trilayer-only scripts

**These assume three layers and were not updated when the layer count became
a free parameter.** They still run correctly for the trilayer — the model
aliases (`six_band` → `full`) resolve, and `ABCParams` defaults to
`n_layers = 3` — but none of them takes a layer count, and they write
filenames without one.

They are kept rather than deleted because each still does something the live
scripts do not, and reviving one is a small job (see below).

| script | what it is | superseded by |
|---|---|---|
| `dos_map.py` | DOS(E_F) over (B, dU), own caching | `export_for_matlab.py` (`_map_file`) |
| `export_levels.py` | raw levels on a (B, nu) grid | `export_for_matlab.py` (`_levels_file`) |
| `export_minimal_lowB.py` | focused low-field minimal-model export | — |
| `compare_semiclassical.py` | semiclassical vs exact level comparison | — |
| `add_cnp_to_mat.py` | repair utility: patches `cnp_eV` into old files | — (obsolete; current exports carry it) |

`add_cnp_to_mat.py` is doubly obsolete: it repairs `.mat` files written
before `cnp_eV` was exported, and no such file can be produced by the
current code.

## Reviving one

Two changes:

1. Replace the hand-rolled argument/alias parsing with
   ```python
   from _cli import CACHE, parse
   MODEL, P = parse()
   ```
   which gives you the canonical model name and an `ABCParams` with the
   right `n_layers`, already reduced by `.minimal()` where the model calls
   for it.
2. Build output names with `matio.data_name(kind, MODEL, P.n_layers, ...)`
   so the layer count lands in the filename, and pass `n_layers=P.n_layers`
   to `dos.moire_gate` so the lever arm gets its `1/(N-1)` scaling.

Anything that indexes a layer dimension as `3`, or counts Landau fillings as
`±6, 10, 14`, needs the layer count too — see `matlab/trilayer_only/README.md`
for why those two fail silently rather than loudly.

`compare_semiclassical.py` reads the semiclassical Onsager export, whose
conduction-band problem is unresolved — see `NOTES_semiclassical_sign.md`.
Generalising it would not make that more trustworthy.
