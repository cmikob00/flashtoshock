# Flash to Shock Analysis Streamlit App (v3)
# Author: C.J. Miko, 15 December 2026
# Unified application for determining Yield or Height of Burst.
# UNCLASSIFIED
#
# Run:  python -m streamlit run flashtoshock_streamlit_v3.py
# Needs: streamlit>=1.43 numpy matplotlib

import datetime
import io
import json

import numpy as np
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

FT = 0.3048                      # m per ft
KT = 4.184e12                    # J per kt (TNT convention)
E_TNT = 4.6e6                    # J/kg, TNT heat of detonation used by Wei & Hargather
P0, H, RS, GAM, LAPSE = 101325.0, 8000.0, 287.05, 1.4, 0.0065
U, V, W_, P, Q = 0.45, 1.0, 15.0, 1.4, 0.3   # Wei & Hargather (2021), eq. 16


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


def emit(fig, pdf):
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    pdf.savefig(fig)
    st.pyplot(fig)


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


# ---------------- UI ----------------
st.set_page_config(page_title="Flash-to-Shock Analysis", layout="wide")
st.title("Flash-to-Shock Analysis Tool")
st.markdown("**UNCLASSIFIED** - Explosive Yield or Height of Burst from flash-to-shock time.")
st.markdown("Author: C.J. Miko, AFTAC/23 ANS/ANA. Current as of: 15 December 2026.")

up = st.file_uploader("Optional: load timing.json from extract_flash_bang.py", type="json")
timing = json.load(up) if up else {}

c1, c2 = st.columns(2)
with c1:
    mode = st.radio("Computation", ["Solve for Yield", "Solve for HOB"])
    t_m = st.number_input("Measured time (s)", 0.001, value=float(timing.get("dt_s", 4.125)), format="%.4f")
    t_u = st.number_input("Time uncertainty, 1σ (s)", 0.0, value=float(timing.get("u_dt_s", 0.026)), format="%.4f")
    temp = st.number_input("Ground temperature (°C)", -80.0, 60.0, 2.0)
    temp_u = st.number_input("Temperature uncertainty, 1σ (°C)", 0.0, value=2.0)
    model = st.selectbox("Shock model", ["weak", "strong"])
with c2:
    terr = st.number_input("Ground elevation MSL (m)", value=80.0)
    n_mc = st.select_slider("Monte Carlo samples", [1000, 5000, 20000], 5000)
    if mode == "Solve for Yield":
        unit = st.selectbox("Distance unit", ["m", "ft"])
        k = FT if unit == "ft" else 1.0
        d_m = st.number_input("Distance", 1.0, value=1500.0) * k
        d_u = st.number_input("Distance uncertainty, 1σ", 0.0, value=100.0) * k
        wind = st.number_input("Wind toward observer (m/s, negative = away)", value=0.0)
        wind_u = st.number_input("Wind uncertainty, 1σ (m/s)", 0.0, value=3.0)
        burst = st.selectbox("Burst type", ["surface", "free air"])
        # surface burst of yield W ~ free-air burst of refl * W
        r_lo, r_hi = st.slider("Surface reflection factor (range)", 1.0, 2.0, (1.6, 2.0), 0.05) \
            if burst == "surface" else (1.0, 1.0)
        refl = 0.5 * (r_lo + r_hi)
    else:
        w_nom = st.number_input("Nominal yield (kt)", 1e-6, value=0.25, format="%.4f")
        w_u = st.number_input("Yield uncertainty, 1σ (kt)", 0.0, value=0.05, format="%.4f")

if st.button("Run Analysis", type="primary"):
    rng = np.random.default_rng(1)
    t_s = np.maximum(rng.normal(t_m, t_u, n_mc), 1e-4)
    temp_s = rng.normal(temp, temp_u, n_mc)
    buf = io.BytesIO()
    lines = [f"UNCLASSIFIED", f"{mode} ({model}) {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
             f"t = {t_m:.4f} ± {t_u:.4f} s (1σ); T = {temp:.1f} ± {temp_u:.1f} °C"]

    with PdfPages(buf) as pdf:
        if mode == "Solve for Yield":
            _, _, rho, a = atmos(terr, temp, terr)
            _, _, rho_s, a_s = atmos(terr, temp_s, terr)
            d_s = rng.normal(d_m, d_u, n_mc)
            w_s = rng.normal(wind, wind_u, n_mc)
            # wind advects the front: remove it from the path length
            y_s = solve_yield(d_s - w_s * t_s, t_s, rho_s, a_s, model)[0] / rng.uniform(r_lo, r_hi, n_mc)
            none = np.isnan(y_s).mean()
            y_s = np.nan_to_num(y_s, nan=0.0)       # acoustic-consistent = no resolvable yield
            y_nom, ts_nom = solve_yield(d_m - wind * t_m, t_m, rho, a, model)
            y_nom, ts_nom = y_nom[0] / refl, ts_nom[0]
            q = pct(y_s)
            mach = (d_m - wind * t_m) / (a * t_m)

            nom = "no solution" if np.isnan(y_nom) else f"{y_nom:.4g} kt"
            lines += [f"d = {d_m:.1f} ± {d_u:.1f} m; {burst} burst, reflection factor {r_lo:.2f} to {r_hi:.2f}",
                      f"Sound speed {a:.1f} m/s; acoustic range {a * t_m:.0f} m; mean Mach {mach:.3f}",
                      f"TRUE (source) yield, nominal: {nom}",
                      f"Free-air equivalent, nominal: {y_nom * refl:.4g} kt",
                      f"True yield median: {q[2]:.4g} kt; 68%: {q[1]:.4g} to {q[3]:.4g}; 95%: {q[0]:.4g} to {q[4]:.4g}",
                      f"Samples with no shock solution: {100 * none:.1f}%",
                      f"As TNT mass at {E_TNT / 1e6} MJ/kg: median {q[2] * KT / E_TNT / 1000:.3g} t, "
                      f"95% {q[0] * KT / E_TNT / 1000:.3g} to {q[4] * KT / E_TNT / 1000:.3g} t"]
            if none > 0.025:
                st.warning("Data are consistent with a pure sound wave: treat the result as an UPPER LIMIT.")
            if model == "strong" and not ts_nom < 0.02:
                st.error("Strong-shock model is invalid here (needs t* < 0.02, Mach > ~5). Use 'weak'.")

            # yield vs distance with timing envelope
            fig, ax = new_fig("Yield vs. Distance")
            d = np.linspace(d_m - 2 * d_u - 1, d_m + 2 * d_u + 1, 400)
            for dt_, style, label in ((0, "b-", "t"), (-2 * t_u, "b:", "t - 2σ"), (2 * t_u, "b--", "t + 2σ")):
                y = solve_yield(d - wind * t_m, t_m + dt_, rho, a, model)[0] / refl
                ax.plot(d, y, style, label=label)
            ax.axvspan(d_m - d_u, d_m + d_u, color="green", alpha=0.12, label="distance ±1σ")
            ax.set(yscale="log", xlabel="Distance (m)", ylabel="True source yield (kt)")
            ax.legend()
            emit(fig, pdf)

            pos = y_s[y_s > 0]
            if pos.size > 10:
                fig, ax = new_fig("Monte Carlo Yield Distribution (samples with a solution)")
                ax.hist(pos, np.logspace(np.log10(np.percentile(pos, .5)), np.log10(pos.max()), 60))
                ax.set(xscale="log", xlabel="Yield (kt)", ylabel="Count")
                emit(fig, pdf)

            if not np.isnan(y_nom):
                fig, ax = new_fig("Nondimensional Regime Map")
                x = np.logspace(-4, 3, 500)
                ax.loglog(x, x**0.4, "r--", label="Strong (Taylor)")
                ax.loglog(x, rstar_weak(x), color="orange", label="Wei-Hargather")
                ax.loglog(x, x, "g:", label="Acoustic")
                lc = (y_nom * refl * KT / (rho * a**2))**(1 / 3)   # free-air energy
                ax.scatter(t_m * a / lc, (d_m - wind * t_m) / lc, zorder=5, label="Measurement")
                ax.set(xlabel="t*", ylabel="r*")
                ax.legend()
                emit(fig, pdf)
            plot_atmos(500, temp, terr, pdf)

        else:
            y_s = np.maximum(rng.normal(w_nom, w_u, n_mc), 1e-6)
            temp_mean = temp
            # temperature effect applied as a sound-speed time scaling
            t_adj = t_s * np.sqrt((temp_s + 273.15) / (temp_mean + 273.15))
            h_s = solve_hob(t_adj, y_s, temp, terr, model)
            h_nom = solve_hob(t_m, w_nom, temp, terr, model)[0]
            if np.isnan(h_nom):
                st.error("No HOB solution for these inputs.")
                st.stop()
            q = pct(h_s)
            lines += [f"Yield = {w_nom:.4g} ± {w_u:.4g} kt", f"Nominal HOB: {h_nom:.1f} m AGL",
                      f"Median: {q[2]:.1f} m; 68%: {q[1]:.1f} to {q[3]:.1f}; 95%: {q[0]:.1f} to {q[4]:.1f}"]

            fig, ax = new_fig("HOB vs. Yield")
            wg = np.linspace(max(1e-6, w_nom - 3 * w_u), w_nom + 3 * w_u + 1e-6, 60)
            ax.plot(wg, solve_hob(t_m, wg, temp, terr, model), "b", label="t")
            ax.fill_between(wg, solve_hob(t_m - 2 * t_u, wg, temp, terr, model),
                            solve_hob(t_m + 2 * t_u, wg, temp, terr, model), alpha=0.2, label="t ± 2σ")
            ax.axvline(w_nom, color="red", label="nominal yield")
            ax.set(xlabel="Yield (kt)", ylabel="HOB AGL (m)")
            ax.legend()
            emit(fig, pdf)

            fig, ax = new_fig("Shock Speed Profile")
            z = np.linspace(0, h_nom * 0.999, 300)
            _, _, rho, a = atmos(z + terr, temp, terr)
            lc = (w_nom * KT / (rho * a**2))**(1 / 3)
            ax.plot(a * mach_of_r((h_nom - z) / lc, model), z, label="shock speed")
            ax.plot(a, z, "k--", label="sound speed")
            ax.set(xscale="log", xlabel="Speed (m/s)", ylabel="Height AGL (m)")
            ax.legend()
            emit(fig, pdf)
            plot_atmos(max(100, h_nom), temp, terr, pdf)

    report = "\n".join(lines) + "\n"
    st.subheader("Results")
    st.code(report, language="text")
    st.download_button("Download PDF plots", buf.getvalue(), "flash_to_shock_plots.pdf",
                       "application/pdf", on_click="ignore")
    st.download_button("Download results", report, "flash_to_shock_results.txt", on_click="ignore")
