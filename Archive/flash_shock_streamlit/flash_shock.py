#!/usr/bin/env python3
"""Flash-to-shock solver (command line): explosive yield or height of burst.
UNCLASSIFIED    Author: C.J. Miko

  python flash_shock.py yield --time 4.125 --time-unc 0.026 --distance 1500 --distance-unc 20 --temp 0
  python flash_shock.py hob --timing results/timing.json --temp 0 --yield-kt 0.1
"""
import argparse
import datetime
import json
import threading
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

FT = 0.3048                      # m per ft
KT = 4.184e12                    # J per kt (TNT convention)
E_TNT = 4.6e6                    # J/kg, TNT heat of detonation used by Wei & Hargather
P0, H, RS, GAM, LAPSE = 101325.0, 8000.0, 287.05, 1.4, 0.0065
U, V, W_, P, Q = 0.45, 1.0, 15.0, 1.4, 0.3   # Wei & Hargather (2021), eq. 16
MODEL_ERR = 0.20   # default 1-sigma fractional error of the Wei-Hargather energy mapping (assumed,
                   # not a published fit error: the paper gives none; see README)


# ---------------- Physics ----------------
def atmos(alt_msl, t_c, ref_msl):
    """Pressure, temperature, density, sound speed (dry air). t_c is at ref_msl."""
    T = np.maximum(216.65, t_c + 273.15 - LAPSE * (alt_msl - ref_msl))
    press = P0 * np.exp(-alt_msl / H)
    return press, T, press / (RS * T), np.sqrt(GAM * RS * T)


def rstar_weak(ts):
    return ts + U * np.log(V + W_ * ts**P)**Q


def mach_weak(ts):
    z = V + W_ * ts**P
    return 1 + U * Q * W_ * P * ts**(P - 1) / (z * np.log(z)**(1 - Q))


# Lookup table r* -> Mach (replaces thousands of root solves)
_TS = np.logspace(-9, 7, 6000)
_RS, _M = rstar_weak(_TS), mach_weak(_TS)


def mach_of_r(rs, model):
    if model == "strong":
        return np.maximum(0.4 * np.maximum(rs, 1e-6)**-1.5, 1.0)  # never subsonic
    return np.interp(np.log(np.maximum(rs, _RS[0])), np.log(_RS), _M)


def solve_yield(d, t, rho, a, model):
    """Energy (kt, free air) and t*. NaN where mean speed <= sound speed."""
    d, t, rho, a = np.broadcast_arrays(*map(np.atleast_1d, (d, t, rho, a)))
    ratio = d / (a * t)
    ok = (t > 0) & (ratio > 1)
    ts = np.full(d.shape, np.nan)
    if model == "strong":
        ts[ok] = ratio[ok]**(-5 / 3)
    else:
        lo, hi = np.full(ok.sum(), -9.0), np.full(ok.sum(), 12.0)
        for _ in range(60):          # vectorised bisection in log10(t*)
            mid = 0.5 * (lo + hi)
            x = 10**mid
            high = rstar_weak(x) - x * ratio[ok] > 0
            lo, hi = np.where(high, mid, lo), np.where(high, hi, mid)
        ts[ok] = 10**(0.5 * (lo + hi))
    lc = a * t / ts
    return lc**3 * rho * a**2 / KT, ts


def arrival_time(hob, w_kt, t_c, terr, model, n=200):
    """Vertical-path arrival time (s); hob and w_kt may be arrays."""
    hob, w_kt = np.atleast_1d(hob).astype(float), np.atleast_1d(w_kt).astype(float)
    z = (np.arange(n) + 0.5) / n * hob[:, None]          # AGL layer midpoints
    _, _, rho, a = atmos(z + terr, t_c, terr)
    lc = (w_kt[:, None] * KT / (rho * a**2))**(1 / 3)
    speed = a * mach_of_r((hob[:, None] - z) / lc, model)
    return (hob[:, None] / n / speed).sum(axis=1)


def solve_hob(t, w_kt, t_c, terr, model):
    t, w_kt = np.broadcast_arrays(np.atleast_1d(t), np.atleast_1d(w_kt))
    lo, hi = np.full(t.shape, 0.1), np.full(t.shape, 50000.0)
    valid = (arrival_time(lo, w_kt, t_c, terr, model) < t) & \
            (arrival_time(hi, w_kt, t_c, terr, model) > t)
    for _ in range(35):
        mid = 0.5 * (lo + hi)
        low = arrival_time(mid, w_kt, t_c, terr, model) < t
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return np.where(valid, 0.5 * (lo + hi), np.nan)


# ---------------- Plot helpers ----------------
def new_fig(title, ncols=1):
    fig = Figure(figsize=(10, 6))
    axes = fig.subplots(1, ncols)
    fig.suptitle(title, fontweight="bold")
    for x, y in ((0.02, 0.97), (0.86, 0.015)):
        fig.text(x, y, "UNCLASSIFIED", color="green", fontsize=10, fontweight="bold")
    for ax in np.atleast_1d(axes):
        ax.grid(True, which="both", ls=":")
    return fig, axes


FIGURE_SINK = None   # the Streamlit app sets this to a list to collect figures for display
LAST_SUMMARY = {}    # headline numbers of the latest analyze() call, for display by the app
MPL_LOCK = threading.Lock()   # matplotlib's text parser is not thread-safe; the app serialises drawing


def emit(fig, pdf, top=0.96):
    fig.tight_layout(rect=(0, 0.03, 1, top))
    pdf.savefig(fig)
    if FIGURE_SINK is not None:
        FIGURE_SINK.append(fig)


def banner(fig, headline, detail1, detail2):
    """Result printed under the title of a figure (display only)."""
    fig.text(0.5, 0.925, headline, ha="center", va="center", fontsize=13, fontweight="bold",
             color="navy")
    fig.text(0.5, 0.893, detail1, ha="center", va="center", fontsize=9.5)
    fig.text(0.5, 0.868, detail2, ha="center", va="center", fontsize=8.5, color="dimgray")


def plot_atmos(top, t_c, terr, pdf):
    fig, axes = new_fig("Atmospheric Profile", 3)
    z = np.linspace(0, top, 100)
    _, T, rho, a = atmos(z + terr, t_c, terr)
    for ax, x, name in zip(axes, (T - 273.15, a, rho),
                           ("Temperature (°C)", "Sound speed (m/s)", "Density (kg/m³)")):
        ax.plot(x, z)
        ax.set_xlabel(name)
    axes[0].set_ylabel("Height AGL (m)")
    emit(fig, pdf)


def pct(x):
    return np.nanpercentile(x, [2.5, 16, 50, 84, 97.5])


# ---------------- Command line ----------------
def add_solver_args(p):
    p.add_argument("mode", choices=["yield", "hob"])
    p.add_argument("--temp", type=float, required=True, help="ground temperature, C")
    p.add_argument("--temp-unc", type=float, default=2.0, help="1 sigma, C")
    p.add_argument("--distance", type=float, help="source to observer (yield mode)")
    p.add_argument("--distance-unc", type=float, help="1 sigma (yield mode)")
    p.add_argument("--unit", choices=["m", "ft"], default="m", help="distance unit")
    p.add_argument("--wind", type=float, default=0.0, help="m/s toward observer")
    p.add_argument("--wind-unc", type=float, default=3.0)
    p.add_argument("--burst", choices=["surface", "air"], default="surface")
    p.add_argument("--refl", type=float, nargs=2, default=[1.6, 2.0], metavar=("LO", "HI"),
                   help="surface reflection factor range (free-air equivalent / true yield)")
    p.add_argument("--yield-kt", type=float, help="nominal yield (hob mode)")
    p.add_argument("--yield-unc", type=float, default=0.0, help="1 sigma, kt")
    p.add_argument("--model", choices=["weak", "strong"], default="weak")
    p.add_argument("--model-err", type=float, default=MODEL_ERR,
                   help="1 sigma fractional error of the Wei-Hargather energy mapping, applied as a "
                        "lognormal factor (0 = statistical uncertainty only)")
    p.add_argument("--elevation", type=float, default=80.0, help="ground, m MSL")
    p.add_argument("--samples", type=int, default=5000, help="Monte Carlo samples")
    p.add_argument("--out", type=Path, default=Path("results"))


def check_args(a, ap):
    if not 0.0 <= a.model_err <= 1.0:
        ap.error("--model-err must be between 0 and 1")
    if a.mode == "yield" and (a.distance is None or a.distance_unc is None):
        ap.error("yield mode needs --distance and --distance-unc")
    if a.mode == "hob" and a.yield_kt is None:
        ap.error("hob mode needs --yield-kt")


def analyze(a, t_m, t_u):
    rng = np.random.default_rng(1)
    n = a.samples
    temp, terr, model = a.temp, a.elevation, a.model
    sm = float(getattr(a, "model_err", MODEL_ERR))   # model-error sigma, fractional
    if not 0.0 <= sm <= 1.0:
        raise SystemExit("model error must be between 0 and 1")
    t_s = np.maximum(rng.normal(t_m, t_u, n), 1e-4)
    temp_s = rng.normal(temp, a.temp_unc, n)
    a.out.mkdir(parents=True, exist_ok=True)
    lines = ["UNCLASSIFIED",
             f"Solve for {a.mode} ({model}) {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
             f"t = {t_m:.4f} +/- {t_u:.4f} s (1 sigma); T = {temp:.1f} +/- {a.temp_unc:.1f} C"]

    with PdfPages(a.out / "flash_shock_plots.pdf") as pdf:
        if a.mode == "yield":
            k = FT if a.unit == "ft" else 1.0
            d_m, d_u = a.distance * k, a.distance_unc * k
            wind = a.wind
            r_lo, r_hi = a.refl if a.burst == "surface" else (1.0, 1.0)
            refl = 0.5 * (r_lo + r_hi)
            _, _, rho, c = atmos(terr, temp, terr)
            _, _, rho_s, c_s = atmos(terr, temp_s, terr)
            d_s = rng.normal(d_m, d_u, n)
            w_s = rng.normal(wind, a.wind_unc, n)
            y_s = solve_yield(d_s - w_s * t_s, t_s, rho_s, c_s, model)[0]
            y_s = y_s / rng.uniform(r_lo, r_hi, n)
            f_s = np.exp(rng.normal(0.0, sm, n))   # model error, drawn last: other samples unchanged
            none = np.isnan(y_s).mean()
            y_s = np.nan_to_num(y_s, nan=0.0)
            y_stat = y_s                           # statistical uncertainty only
            y_s = y_stat / f_s                     # plus Wei-Hargather model error
            y_nom, ts_nom = solve_yield(d_m - wind * t_m, t_m, rho, c, model)
            y_nom, ts_nom = y_nom[0] / refl, ts_nom[0]
            q, q_stat = pct(y_s), pct(y_stat)
            tnt = q * KT / E_TNT / 1000
            lines += [
                f"d = {d_m:.1f} +/- {d_u:.1f} m; wind {wind:.1f} +/- {a.wind_unc:.1f} m/s",
                f"{a.burst} burst, reflection factor {r_lo:.2f} to {r_hi:.2f}",
                f"Sound speed {c:.1f} m/s; acoustic range {c * t_m:.0f} m; "
                f"mean Mach {(d_m - wind * t_m) / (c * t_m):.3f}",
                f"Nominal source yield: {y_nom:.4g} kt TNT equivalent (1 kt = 4.184e12 J)",
                f"Median: {q[2]:.4g} kt; 68%: {q[1]:.4g} to {q[3]:.4g}; 95%: {q[0]:.4g} to {q[4]:.4g}",
                f"TNT mass at 4.6 MJ/kg: median {tnt[2]:.3g} t; 95% {tnt[0]:.3g} to {tnt[4]:.3g} t",
                f"Samples with no shock solution: {100 * none:.1f}%"]
            if sm > 0:
                lines += [f"Model error: {100 * sm:.0f}% (1 sigma, lognormal) on the Wei-Hargather energy "
                          "mapping is INCLUDED in the intervals above (assumed value; see README).",
                          f"Statistical only (no model error): median {q_stat[2]:.4g} kt; "
                          f"68%: {q_stat[1]:.4g} to {q_stat[3]:.4g}; 95%: {q_stat[0]:.4g} to {q_stat[4]:.4g}"]
            else:
                lines.append("Model error: NOT included (--model-err 0); intervals are statistical only.")
            if none > 0.025:
                lines.append("WARNING: consistent with a sound wave; quote an UPPER LIMIT only.")
            if np.isnan(y_nom):
                lines.append("WARNING: no nominal solution (arrival not faster than sound).")
            if model == "strong" and not ts_nom < 0.02:
                lines.append("WARNING: strong model invalid here; use --model weak.")

            LAST_SUMMARY.clear()
            LAST_SUMMARY.update(
                mode="yield", unit="kt", nominal=float(y_nom), median=float(q[2]), p16=float(q[1]),
                p84=float(q[3]), p2_5=float(q[0]), p97_5=float(q[4]),
                tnt_t=[float(v) for v in tnt], none_fraction=float(none), model_err=sm,
                p2_5_stat=float(q_stat[0]), p97_5_stat=float(q_stat[4]),
                mean_mach=float((d_m - wind * t_m) / (c * t_m)),
                warnings=[ln for ln in lines if ln.startswith("WARNING")])
            if np.isnan(y_nom):
                head = "No nominal solution (arrival not faster than sound): quote an upper limit only"
            else:
                head = f"Source yield (nominal): {y_nom:.4g} kt TNT equivalent"
            det1 = (f"median {q[2]:.4g} kt   |   68%: {q[1]:.4g} to {q[3]:.4g} kt   |   "
                    f"95%: {q[0]:.4g} to {q[4]:.4g} kt")
            det2 = (f"inputs: t = {t_m:.3f} +/- {t_u:.3f} s,  d = {d_m:.0f} +/- {d_u:.0f} m,  "
                    f"T = {temp:.1f} +/- {a.temp_unc:.1f} C,  {a.burst} burst,  {model} model,  "
                    + (f"incl. {100 * sm:.0f}% model error" if sm > 0 else "no model error"))

            fig, ax = new_fig("Yield vs. Distance")
            d = np.linspace(max(1, d_m - 3 * d_u - 1), d_m + 3 * d_u + 1, 400)
            for dt_, style, label in ((0, "b-", "t"), (-2 * t_u, "b:", "t - 2 sigma"),
                                      (2 * t_u, "b--", "t + 2 sigma")):
                y = solve_yield(d - wind * t_m, t_m + dt_, rho, c, model)[0] / refl
                ax.plot(d, y, style, label=label)
            ax.axvspan(d_m - d_u, d_m + d_u, color="green", alpha=0.12, label="distance 1 sigma")
            if not np.isnan(y_nom):
                ax.plot([d_m], [y_nom], "ro", ms=8, zorder=5, label="nominal")
            ax.set(yscale="log", xlabel="Distance (m)", ylabel="Source yield (kt)")
            ax.legend()
            banner(fig, head, det1, det2)
            emit(fig, pdf, top=0.85)

            pos = y_s[y_s > 0]
            if pos.size > 10:
                fig, ax = new_fig("Monte Carlo Yield Distribution (samples with a solution)")
                ax.hist(pos, np.logspace(np.log10(np.percentile(pos, .5)), np.log10(pos.max()), 60))
                lab95 = "95% interval"
                for v, kw in ((q[2], dict(color="k", ls="-", label="median")),
                              (q[0], dict(color="k", ls="--")),
                              (q[4], dict(color="k", ls="--")),
                              (y_nom, dict(color="r", ls=":", lw=2, label="nominal"))):
                    if np.isfinite(v) and v > 0:
                        if kw.get("ls") == "--":
                            kw, lab95 = dict(kw, label=lab95), None
                        ax.axvline(v, **kw)
                ax.set(xscale="log", xlabel="Yield (kt)", ylabel="Count")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend()
                banner(fig, head, det1, det2)
                emit(fig, pdf, top=0.85)

            if not np.isnan(y_nom):
                fig, ax = new_fig("Nondimensional Regime Map")
                x = np.logspace(-4, 3, 500)
                ax.loglog(x, x**0.4, "r--", label="Strong (Taylor)")
                ax.loglog(x, rstar_weak(x), color="orange", label="Wei-Hargather")
                ax.loglog(x, x, "g:", label="Acoustic")
                lc = (y_nom * refl * KT / (rho * c**2))**(1 / 3)   # free-air energy
                ax.scatter(t_m * c / lc, (d_m - wind * t_m) / lc, zorder=5, label="Measurement")
                ax.set(xlabel="t*", ylabel="r*")
                ax.legend()
                banner(fig, head, det1, det2)
                emit(fig, pdf, top=0.85)
            plot_atmos(500, temp, terr, pdf)

        else:
            w_nom, w_u = a.yield_kt, a.yield_unc
            y_s = np.maximum(rng.normal(w_nom, w_u, n), 1e-6)
            f_s = np.exp(rng.normal(0.0, sm, n))   # model error, drawn last: other samples unchanged
            t_adj = t_s * np.sqrt((temp_s + 273.15) / (temp + 273.15))
            h_stat = solve_hob(t_adj, y_s, temp, terr, model)      # statistical uncertainty only
            h_s = h_stat if sm == 0 else solve_hob(t_adj, y_s * f_s, temp, terr, model)
            h_nom = solve_hob(t_m, w_nom, temp, terr, model)[0]
            if np.isnan(h_nom):
                raise SystemExit("No HOB solution for these inputs.")
            q, q_stat = pct(h_s), pct(h_stat)
            lines += [f"Yield = {w_nom:.4g} +/- {w_u:.4g} kt", f"Nominal HOB: {h_nom:.1f} m AGL",
                      f"Median: {q[2]:.1f} m; 68%: {q[1]:.1f} to {q[3]:.1f}; 95%: {q[0]:.1f} to {q[4]:.1f}"]
            if sm > 0:
                lines += [f"Model error: {100 * sm:.0f}% (1 sigma, lognormal) on the Wei-Hargather energy "
                          "mapping is INCLUDED in the intervals above (assumed value; see README).",
                          f"Statistical only (no model error): median {q_stat[2]:.1f} m; "
                          f"68%: {q_stat[1]:.1f} to {q_stat[3]:.1f}; 95%: {q_stat[0]:.1f} to {q_stat[4]:.1f}"]
            else:
                lines.append("Model error: NOT included (--model-err 0); intervals are statistical only.")
            LAST_SUMMARY.clear()
            LAST_SUMMARY.update(
                mode="hob", unit="m", nominal=float(h_nom), median=float(q[2]), p16=float(q[1]),
                p84=float(q[3]), p2_5=float(q[0]), p97_5=float(q[4]), none_fraction=0.0, model_err=sm,
                p2_5_stat=float(q_stat[0]), p97_5_stat=float(q_stat[4]),
                warnings=[ln for ln in lines if ln.startswith("WARNING")])

            fig, ax = new_fig("HOB vs. Yield")
            wg = np.linspace(max(1e-6, w_nom - 3 * w_u), w_nom + 3 * w_u + 1e-6, 60)
            ax.plot(wg, solve_hob(t_m, wg, temp, terr, model), "b", label="t")
            ax.fill_between(wg, solve_hob(t_m - 2 * t_u, wg, temp, terr, model),
                            solve_hob(t_m + 2 * t_u, wg, temp, terr, model),
                            alpha=0.2, label="t +/- 2 sigma")
            ax.plot([w_nom], [h_nom], "ro", ms=8, zorder=5, label="nominal")
            ax.set(xlabel="Yield (kt)", ylabel="HOB AGL (m)")
            ax.legend()
            banner(fig, f"Height of burst (nominal): {h_nom:.1f} m AGL",
                   f"median {q[2]:.1f} m   |   68%: {q[1]:.1f} to {q[3]:.1f} m   |   "
                   f"95%: {q[0]:.1f} to {q[4]:.1f} m",
                   f"inputs: yield = {w_nom:.4g} +/- {w_u:.4g} kt,  t = {t_m:.3f} +/- {t_u:.3f} s,  "
                   f"T = {temp:.1f} +/- {a.temp_unc:.1f} C,  {model} model,  "
                   + (f"incl. {100 * sm:.0f}% model error" if sm > 0 else "no model error"))
            emit(fig, pdf, top=0.85)
            plot_atmos(max(100, h_nom), temp, terr, pdf)

    report = "\n".join(lines) + "\n"
    (a.out / "flash_shock_results.txt").write_text(report)
    print("\n" + report + f"Saved to {a.out.resolve()}")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_solver_args(ap)
    ap.add_argument("--timing", type=Path, help="timing.json from the extractor")
    ap.add_argument("--time", type=float, help="flash-to-bang time, s")
    ap.add_argument("--time-unc", type=float, help="1 sigma, s")
    a = ap.parse_args()
    check_args(a, ap)
    tj = json.loads(a.timing.read_text()) if a.timing else {}
    t = a.time if a.time is not None else tj.get("dt_s")
    u = a.time_unc if a.time_unc is not None else tj.get("u_dt_s")
    if t is None or u is None:
        ap.error("give --timing, or both --time and --time-unc")
    analyze(a, t, u)


if __name__ == "__main__":
    main()
