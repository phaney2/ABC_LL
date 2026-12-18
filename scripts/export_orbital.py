"""Valley-resolved orbital magnetization vs chemical potential, at B = 0.

Computes the modern-theory orbital magnetization of each valley as a function
of chemical potential, for a list of interlayer potentials, and writes both a
self-describing ``.mat`` and a four-panel figure.

    $PY scripts/export_orbital.py full 3
    DU_LIST=0.05,0.10 NK=800 $PY scripts/export_orbital.py full 6

The physics is in :mod:`abc_ll.orbital`; this script is the driver, the
validation report and the plot.  See that module's docstring for the
definition, the sign convention and why the Berry-curvature term cannot be
taken from the semiclassical engine.

Settings (environment)
----------------------
===============  ==========================================================
``DU_LIST``      comma-separated dU values in eV.  Default ``0.025,0.05,
                 0.10,0.20`` scaled by ``(N-1)/2`` so the same *density*
                 range is covered at every layer count.  dU = 0 is rejected:
                 the touching is gapless there and its Berry curvature is a
                 delta function no grid sum can see.
``MU_MAX``       half-width of the mu axis about charge neutrality, eV
                 (default 0.15).
``NMU``          points on the mu axis (default 601).
``KMAX_EV``      k-patch half-width as hbar*v*k in eV (default 1.4).  The
                 Berry curvature has a long tail, so this must be far larger
                 than the 0.40 used for orbit tracing -- at 0.40 the valley
                 Chern number is 2.4% off its exact value, at 1.4 it is
                 0.05%.
``NK``           points per k axis; the patch is NK x NK (default 600).
``ETA``          Kubo level-repulsion cutoff, eV (default 1e-3).
``CONVERGE``     1 (default) to run and report the patch/mesh/eta
                 convergence study, 0 to skip it.
``ABC_DATA``     where the outputs are written, as for every other exporter.
===============  ==========================================================

Outputs, in ``$ABC_DATA`` (or the repository's ``data/``)::

    orbital_full_3L.mat     mu axis, M per valley, both terms, density, Chern
    orbital_full_3L.pdf     the four-panel figure

Cost is minutes, not hours -- this is a zero-field k-grid calculation, not a
Landau-level solve.  At the defaults (4 dU x 2 valleys, 600x600 patch) it is
about two minutes on this machine, single process.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib                                              # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
from scipy.io import savemat                                   # noqa: E402

import _cli                                                    # noqa: E402
from abc_ll import dos, matio, orbital                         # noqa: E402

MU_MAX = float(os.environ.get("MU_MAX", 0.15))
NMU = int(os.environ.get("NMU", 601))
KMAX_EV = float(os.environ.get("KMAX_EV", 1.4))
NK = int(os.environ.get("NK", 600))
ETA = float(os.environ.get("ETA", 1e-3))
CONVERGE = os.environ.get("CONVERGE", "1") not in ("0", "", "no")

#: dU values at the trilayer, eV.  Scaled by (N-1)/2 below, the same way
#: `_cli.DU_FINE_ANCHOR` is, so a six-layer run covers the same *density*
#: range rather than the same number of eV -- the gate lever arm carries a
#: 1/(N-1), so a fixed dU means a different doping at every layer count.
DU_ANCHOR = (0.025, 0.05, 0.10, 0.20)


def du_list(n_layers):
    raw = os.environ.get("DU_LIST")
    if raw:
        out = [float(x) for x in raw.split(",") if x.strip()]
    else:
        out = [d * (n_layers - 1) / 2.0 for d in DU_ANCHOR]
    if any(d == 0.0 for d in out):
        raise SystemExit(
            "dU = 0 is not a valid point for this calculation: the chiral "
            "touching is gapless there, its Berry curvature is a delta "
            "function that no grid sum resolves, and every quantity here "
            "collapses to zero.  Use a nonzero dU.")
    return out


def main():
    model, p = _cli.parse()
    dus = du_list(p.n_layers)
    print(_cli.banner(model, p, "orbital magnetization vs mu (B = 0)"))
    print(f"    dU         : {', '.join(f'{d*1e3:g}' for d in dus)} meV")
    print(f"    mu axis    : cnp +- {MU_MAX*1e3:g} meV, {NMU} points")
    print(f"    k patch    : hbar v k <= {KMAX_EV:g} eV, {NK} x {NK}, "
          f"eta = {ETA:g} eV")
    t0 = time.time()

    mu_rel = np.linspace(-MU_MAX, MU_MAX, NMU)
    ndu = len(dus)
    shape = (ndu, NMU)
    res = {k: np.zeros(shape) for k in
           ("M_K", "M_Kp", "M_self_K", "M_berry_K", "M_rel_K", "M_rel_Kp",
            "n_total_m2", "chern_K", "chern_Kp")}
    cnp = np.zeros(ndu)
    gap = np.zeros(ndu)

    for i, du in enumerate(dus):
        _cli.step(f"dU = {du*1e3:g} meV")
        cnp[i] = dos.cnp_energy(du, p, model=model)
        mu = cnp[i] + mu_rel
        s = orbital.sweep(model, du, p, mu, e_cnp=cnp[i],
                          kmax_ev=KMAX_EV, nk=NK, eta=ETA)
        K, Kp = s["K"], s["Kp"]
        res["M_K"][i] = K["M"]
        res["M_Kp"][i] = Kp["M"]
        res["M_rel_K"][i] = K["M_rel"]
        res["M_rel_Kp"][i] = Kp["M_rel"]
        res["M_self_K"][i] = K["M_self"]
        res["M_berry_K"][i] = K["M_berry"]
        res["n_total_m2"][i] = s["n_total_m2"]
        res["chern_K"][i] = K["chern"]
        res["chern_Kp"][i] = Kp["chern"]

        # The indirect gap of the low-energy pair, from the band edges.  NOT
        # from the spacing of the sorted state list: that picks up any band
        # passing near neutrality anywhere in the patch and reports a gap of
        # order the grid's energy resolution where there is none.
        gap[i] = orbital.band_edges(model, du, p)[2]

    # ------------------------------------------------------- validation
    print("\n  VALIDATION")
    ok = True

    scale = np.abs(res["M_K"]).max()
    tr = np.abs(res["M_K"] + res["M_Kp"]).max() / scale
    print(f"    time reversal   max|M_K + M_Kp|/max|M_K|   = {tr:.2e}"
          f"   {'PASS' if tr < 1e-10 else 'FAIL'}")
    ok &= tr < 1e-10

    # inversion: M_K(mu; dU) = -M_K(mu; -dU), mu measured from each own CNP.
    #
    # This needs an inversion centre, and an ODD-N Bernal stack does not have
    # one -- reversing the layer order of ABA maps the stack onto itself only
    # when N is even.  (The same asymmetry is what splits the valleys at
    # dU = 0 there: 8.9 meV at N = 3, measured in tests/test_bernal.py.)  So
    # the check is skipped with its reason rather than run and failed; it was
    # reported as FAIL at ABA N=3 before this guard existed.
    du_t = dus[len(dus) // 2]
    ip = dus.index(du_t)
    bernal = p.stacking == "ABA"
    bernal_odd = bernal and bool(p.n_layers % 2)
    if bernal_odd:
        print(f"    inversion       skipped -- {p.n_layers} layers, Bernal: "
              f"odd N has no inversion centre, so M_K(dU) = -M_K(-dU) is "
              f"not expected to hold")
    else:
        cnp_m = dos.cnp_energy(-du_t, p, model=model)
        sm = orbital.sweep(model, -du_t, p, cnp_m + mu_rel, e_cnp=cnp_m,
                           kmax_ev=KMAX_EV, nk=NK, eta=ETA)
        inv = np.abs(res["M_K"][ip] + sm["K"]["M"]).max() / scale
        print(f"    inversion       max|M_K(dU)+M_K(-dU)|/..   = {inv:.2e}"
              f"   {'PASS' if inv < 1e-10 else 'FAIL'}   "
              f"(dU = {du_t*1e3:g} meV)")
        ok &= inv < 1e-10

    # gap slope: dM/dmu = g_spin*(e/hbar)*C/(2 pi), exactly, inside the gap.
    # Only meaningful where there IS a gap: a negative one means the valence
    # hat overlaps the conduction minimum and the system is a semimetal, where
    # the Chern number is not quantized and the slope is not constant.  That
    # is physics, not a failure, so it is reported and skipped, not asserted.
    #
    # The `expect` column is what the valley Chern number should be inside
    # the gap.  For ABC it is -sign(dU)*N/2, from the N-chiral touching, and
    # it is reproduced to ~1e-3.
    #
    # For BERNAL there is no prediction to print, and the obvious guess is
    # measured to be wrong.  "floor(N/2) bilayer-like blocks contributing one
    # each, so |C| = N/2" does NOT hold.  Measured C_K(cnp):
    #
    #   N=4   -0.0119 (dU=150 meV), -0.0037 (dU=300); the dU=150
    #         convergence table runs -0.159 -> -0.0023 as eta goes
    #         4e-3 -> 2.5e-4 eV, i.e. -> 0, against a guess of -2.
    #   N=3   -2.4655 (dU=200 meV); the dU=100 convergence table runs
    #         -2.170 -> -2.490 over the same eta range, i.e. ~ -5/2,
    #         against a guess of -1.5.
    #   N=2   -0.9994, which DOES match -- but only because a Bernal
    #         bilayer IS an ABC bilayer.  It is the control, not a
    #         confirmation of the rule.
    #   N>=5  not computable here: the gap is under ~1 meV, so the default
    #         eta exceeds it and C never converges (at N=5 the eta sweep
    #         runs -0.94, -0.32, +2.00, +5.93, +8.84).  No value is quoted.
    #
    # The mechanism behind -5/2 and 0 is NOT established.  So for ABA at
    # N >= 3 the column prints "--" rather than a number that would invite
    # the reader to call a real result a discrepancy.  The hard check is
    # unaffected either way -- the printed ratio meas/pred divides by the
    # MEASURED C, never by `expect`.
    if bernal_odd:
        print(f"    note: {p.n_layers} layers, Bernal.  The monolayer-like "
              f"Dirac block is ungapped only in the MINIMAL model; gamma2, "
              f"gamma5 and delta give it a mass, so the full model has a "
              f"small real gap here (a few meV, mesh-converged) rather than "
              f"none.")
    print(f"    {'dU (meV)':>9} {'gap (meV)':>10} {'C_K(cnp)':>10} "
          f"{'expect':>7} {'dM/dmu meas/pred':>18}")
    for i, du in enumerate(dus):
        if gap[i] <= 0:
            print(f"    {du*1e3:9g} {gap[i]*1e3:10.2f}   BANDS OVERLAP -- "
                  f"semimetal, no quantized C and no gap slope")
            continue
        half = 0.3 * gap[i]
        m_in = np.abs(mu_rel) < half
        if m_in.sum() < 5:
            print(f"    {du*1e3:9g} {gap[i]*1e3:10.2f}  (gap too narrow to "
                  f"sample the slope)")
            continue
        sl = np.gradient(res["M_K"][i][m_in], mu_rel[m_in]).mean()
        c = res["chern_K"][i][m_in].mean()
        pred = 2 * orbital.E_OVER_HBAR * c / (2 * np.pi)
        r = sl / pred
        if bernal and p.n_layers >= 3:
            expect = "--"            # no prediction; see the note above
        else:
            expect = f"{-np.sign(du) * p.n_layers / 2.0:.1f}"
        print(f"    {du*1e3:9g} {gap[i]*1e3:10.2f} {c:10.4f} {expect:>7} "
              f"{r:18.8f}")
        ok &= abs(r - 1.0) < 1e-6

    if CONVERGE:
        print("\n  CONVERGENCE (valley K, dU = "
              f"{du_t*1e3:g} meV, max|M_rel| in mu_B/nm^2)")
        print(f"    {'kmax_ev':>8} {'nk':>5} {'C(at cnp)':>10} "
              f"{'max|M_rel|':>12}")
        cnp_t = cnp[ip]
        mu_t = cnp_t + mu_rel
        for kmax_ev, nk in ((0.4, NK), (0.9, NK), (1.4, NK), (2.0, NK),
                            (KMAX_EV, 300), (KMAX_EV, 900)):
            st = orbital.states(model, du_t, p, +1, kmax_ev, nk, ETA)
            _, _, mt = orbital.magnetization(st, mu_t)
            mrel = mt - orbital.magnetization(st, [cnp_t])[2][0]
            print(f"    {kmax_ev:8.1f} {nk:5d} "
                  f"{orbital.chern(st, [cnp_t])[0]:10.5f} "
                  f"{np.abs(orbital.to_mub_per_nm2(mrel)).max():12.6f}")
        print(f"    {'eta (eV)':>8} {'':>5} {'C(at cnp)':>10} {'max|M_rel|':>12}")
        for row in orbital.eta_convergence(model, du_t, p, mu_t, cnp_t,
                                           kmax_ev=KMAX_EV, nk=300):
            print(f"    {row['eta_eV']:8.1e} {'':>5} "
                  f"{row['chern_at_cnp']:10.5f} "
                  f"{orbital.to_mub_per_nm2(row['M_rel_max']):12.6f}")

    print(f"\n  overall: {'PASS' if ok else 'FAIL'}")

    # ------------------------------------------------------------ figure
    _cli.step("plotting")
    fig = figure(model, p, dus, mu_rel, res, cnp, gap)
    base = matio.data_name("orbital", model, p.n_layers, ext="",
                           stacking=p.stacking)
    fig_path = os.path.join(_cli.CACHE, base + ".pdf")
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    cell = dos.moire_cell_area()
    filling = res["n_total_m2"] * cell
    fig2 = figure_vs_filling(model, p, dus, filling, res, gap, cell)
    fig2_path = os.path.join(_cli.CACHE, base + "_vs_filling.pdf")
    fig2.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig2)

    # -------------------------------------------------------------- save
    mat_path = os.path.join(_cli.CACHE, base + ".mat")
    out = {k: v for k, v in res.items()}
    out.update({
        "mu_rel_eV": mu_rel, "dU_eV": np.array(dus), "cnp_eV": cnp,
        "gap_eV": gap, "n_total_cm2": res["n_total_m2"] / 1e4,
        "filling": filling, "moire_cell_area_m2": cell,
        "kmax_ev": KMAX_EV, "nk": NK, "eta_eV": ETA, "g_spin": 2,
        "model": model, "n_layers": p.n_layers, "stacking": p.stacking,
        "params": matio.param_struct(p),
        "units": {"M": "A (2-D magnetization: magnetic moment per area)",
                  "M_mub_per_nm2": "divide M by 9.2740100783e-24/1e-18",
                  "mu_rel_eV": "eV, relative to cnp_eV",
                  "n_total_m2": "m^-2, both valleys and spins, from cnp",
                  "filling": ("states per moire cell of "
                              "moire_cell_area_m2 (ABC/hBN, 9.45 nm). "
                              "NOT transferable between samples -- the "
                              "cell area depends on the twist angle. Use "
                              "n_total_cm2 to compare devices."),
                  "gap_eV": ("indirect gap of the low-energy pair, "
                             "conduction min minus valence max. NEGATIVE "
                             "means the bands overlap and the system is a "
                             "compensated semimetal, where the Chern "
                             "number is not quantized."),
                  "chern": "dimensionless, per spin, per valley"},
        "readme": (
            "Modern-theory orbital magnetization of ABC multilayer graphene "
            "at B = 0, resolved by valley. M = int d2k/(2pi)^2 sum_n f_n "
            "[m_n + (e/hbar)(mu-E_n) Omega_n], spin factor 2 included. "
            "M_self_K is the first term, M_berry_K the second. mu_rel_eV is "
            "measured from cnp_eV, which is NOT zero for the full model. "
            "M_rel_* is M measured from its value at charge neutrality and "
            "is the patch-converged quantity; absolute M carries a weakly "
            "patch-dependent constant. By time reversal M_K = -M_Kp exactly, "
            "so the total is zero and the physical content is the "
            "valley-contrasting moment M_K - M_Kp = 2 M_K. For ABC, chern_K "
            "inside the gap equals -xi*n_layers/2; for ABA the same "
            "magnitude is expected at even n_layers (n_layers/2 bilayer-"
            "like blocks, one each) and there is no gap at all at odd "
            "n_layers, so read the measured chern_K rather than assuming "
            "either." + matio.LAYER_NOTE + matio.STACKING_NOTE),
    })
    savemat(mat_path, out, do_compression=True)

    print(f"\n  wrote {mat_path}")
    print(f"  wrote {fig_path}")
    print(f"  total {_cli.hms(time.time() - t0)}")
    return 0 if ok else 1


def figure(model, p, dus, mu_rel, res, cnp, gap):
    """Four panels: the headline comparison, the decomposition, and the
    dU and density dependences."""
    mub = orbital.to_mub_per_nm2
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ip = len(dus) // 2
    du_t = dus[ip]
    x = mu_rel * 1e3

    a = ax[0, 0]
    a.plot(x, mub(res["M_rel_K"][ip]), lw=2, label="K  ($\\xi=+1$)")
    a.plot(x, mub(res["M_rel_Kp"][ip]), lw=2, ls="--", label="K' ($\\xi=-1$)")
    a.axvspan(-gap[ip] / 2 * 1e3, gap[ip] / 2 * 1e3, color="0.9", zorder=0)
    a.axhline(0, color="0.6", lw=0.8)
    a.set_title(f"$dU$ = {du_t*1e3:g} meV   (shaded: gap, "
                f"{gap[ip]*1e3:.0f} meV)")
    a.legend(frameon=False)

    a = ax[0, 1]
    a.plot(x, mub(res["M_self_K"][ip] - res["M_self_K"][ip][NMU_MID(mu_rel)]),
           lw=2, label="self-rotation  $m_n$")
    a.plot(x, mub(res["M_berry_K"][ip]
                  - res["M_berry_K"][ip][NMU_MID(mu_rel)]),
           lw=2, label="Berry  $(e/\\hbar)(\\mu-E_n)\\Omega_n$")
    a.plot(x, mub(res["M_rel_K"][ip]), lw=2, color="k", label="total")
    a.axhline(0, color="0.6", lw=0.8)
    a.set_title(f"valley K, decomposition, $dU$ = {du_t*1e3:g} meV")
    a.legend(frameon=False)

    a = ax[1, 0]
    for i, du in enumerate(dus):
        a.plot(x, mub(res["M_rel_K"][i]), lw=1.8,
               label=f"$dU$ = {du*1e3:g} meV")
    a.axhline(0, color="0.6", lw=0.8)
    a.set_title("valley K, all $dU$")
    a.legend(frameon=False, fontsize=9)

    a = ax[1, 1]
    for i, du in enumerate(dus):
        a.plot(res["n_total_m2"][i] / 1e4, mub(res["M_rel_K"][i]), lw=1.8,
               label=f"$dU$ = {du*1e3:g} meV")
    a.axhline(0, color="0.6", lw=0.8)
    a.axvline(0, color="0.6", lw=0.8)
    a.set_xlabel("carrier density $n$ from neutrality  (cm$^{-2}$, "
                 "both valleys and spins)")
    a.set_title("valley K vs density\n(vertical segment at $n=0$ is the gap: "
                "$\\mu$ sweeps, $n$ does not)")
    a.legend(frameon=False, fontsize=9)

    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.set_xlabel("$\\mu - \\mu_{\\rm CNP}$  (meV)")
    for a in ax.ravel():
        a.set_ylabel("$M - M_{\\rm CNP}$  ($\\mu_B$/nm$^2$)")

    fig.suptitle(
        f"Valley-resolved orbital magnetization, {model}, "
        f"{p.n_layers} layers, $B$ = 0   "
        f"(patch $\\hbar vk \\leq$ {KMAX_EV:g} eV, {NK}$\\times${NK}, "
        f"$\\eta$ = {ETA:g} eV)", y=1.00)
    fig.tight_layout()
    return fig


def figure_vs_filling(model, p, dus, filling, res, gap, cell):
    """The two band-geometry quantities against filling, both valleys.

    Left: the ``Lz`` term, ``int f m_n``, as a magnetization.  Middle: the
    ``Oz`` term, ``C = 2 pi int d2k/(2 pi)^2 f Omega``.  Right: the full
    modern-theory ``M``, which is neither of them alone.

    Filling is states per moire cell at the documented 9.45 nm ABC/hBN
    period.  It is **not** a transferable axis -- it divides by a cell area
    that depends on the twist angle -- so the density is printed alongside.
    """
    mub = orbital.to_mub_per_nm2
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    styles = ("-", "--", "-.", ":")

    for i, du in enumerate(dus):
        ls = styles[i % len(styles)]
        tag = f"$dU$ = {du*1e3:g} meV"
        ov = " (semimetal)" if gap[i] <= 0 else ""
        ax[0].plot(filling[i], mub(res["M_self_K"][i]), ls, lw=1.8,
                   color="C0", label=f"K, {tag}{ov}")
        ax[0].plot(filling[i], -mub(res["M_self_K"][i]), ls, lw=1.2,
                   color="C1", label=f"K', {tag}")
        ax[1].plot(filling[i], res["chern_K"][i], ls, lw=1.8, color="C0",
                   label=f"K, {tag}{ov}")
        ax[1].plot(filling[i], res["chern_Kp"][i], ls, lw=1.2, color="C1",
                   label=f"K', {tag}")
        ax[2].plot(filling[i], mub(res["M_rel_K"][i]), ls, lw=1.8,
                   color="C0", label=f"K, {tag}{ov}")
        ax[2].plot(filling[i], mub(res["M_rel_Kp"][i]), ls, lw=1.2,
                   color="C1", label=f"K', {tag}")

    ax[0].set_ylabel("$\\int f\\, m_n\\ \\ (\\mu_B$/nm$^2)$")
    ax[0].set_title("$L_z$ term: self-rotation moment")
    ax[1].set_ylabel("$C = 2\\pi \\int \\frac{d^2k}{(2\\pi)^2} f\\,\\Omega$")
    ax[1].set_title("$O_z$ term: integrated Berry curvature\n"
                    "(per spin, per valley)")
    ax[2].set_ylabel("$M - M_{\\rm CNP}\\ \\ (\\mu_B$/nm$^2)$")
    ax[2].set_title("full modern-theory $M$\n(= $L_z$ term + Berry term)")
    for a in ax:
        a.set_xlabel("filling  (states per moire cell, 9.45 nm)")
        a.axhline(0, color="0.6", lw=0.8)
        a.axvline(0, color="0.6", lw=0.8)
        a.legend(frameon=False, fontsize=7.5)

    fig.suptitle(
        f"$L_z$ and $O_z$ vs filling, {model}, {p.n_layers} layers, $B$ = 0  "
        f"(1 state/cell = {1/cell/1e4:.3g} cm$^{{-2}}$;  patch "
        f"$\\hbar vk\\leq${KMAX_EV:g} eV, {NK}$\\times${NK}, "
        f"$\\eta$={ETA:g} eV)", y=1.04)
    fig.tight_layout()
    return fig


def NMU_MID(mu_rel):
    """Index of mu closest to charge neutrality, for referencing the two
    terms to their own value there (each alone carries an offset; only the
    sum is referenced in `M_rel`)."""
    return int(np.argmin(np.abs(mu_rel)))


if __name__ == "__main__":
    raise SystemExit(main())
