#!/usr/bin/env python3
"""Flash-to-shock analysis: Streamlit front end.   UNCLASSIFIED   Author: C.J. Miko

One fixed layout: every control is always on the page in the same place. Controls that do
not apply to the current choices are greyed out rather than hidden.

All physics and timing logic lives in flash_shock.py and extract_flash_bang.py (imported
unchanged); this file only collects inputs and displays results.

    python3 -m streamlit run flash_shock_app.py
"""
import argparse
import io
import json
import math
import re
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

import flash_shock as fs
from extract_flash_bang import add_extract_args, extract

VIDEO_TYPES = ["mov", "mp4", "m4v", "avi", "mkv", "webm"]
SOURCES = {"Video file(s)": "video",
           "timing.json from an earlier run": "json",
           "Type the time": "typed"}
MODES = {"Yield (given distance)": "yield", "Height of burst (given yield)": "hob"}
MODEL_LABELS = {"auto": "auto-sense (recommended)", "weak": "weak (force)",
                "strong": "strong (force; close-in only)"}
MODEL_HELP = ("Auto (default): senses whether the shock is strong or weak and uses the matching model. "
              "It uses the weak model unless the shock is clearly strong (t* below 0.0133, a mean Mach "
              "number above about 13). Weak: always the full Wei-Hargather fit. Strong: always the "
              "strong-shock power law (radius grows as time^0.4), valid only very close to the "
              "source. The report says which model was used and warns if a forced choice disagrees "
              "with what was sensed.")


# ---------------------------------------------------------------- defaults
class _Parser(argparse.ArgumentParser):
    """Raise instead of exiting, so the app can show the message."""

    def error(self, message):
        raise ValueError(message)


def _make_parser():
    ap = _Parser()
    fs.add_solver_args(ap)
    ap.add_argument("video", type=Path)
    add_extract_args(ap)
    return ap


# Defaults come from the same argument definitions the command line uses.
DEFAULTS = _make_parser().parse_args(["yield", "video.mov", "--temp", "0"])


# ---------------------------------------------------------------- helpers
def num(label, text, *, required=True, positive=False, nonneg=False):
    """Parse a text box: plain numbers or simple fractions such as 1/30."""
    text = (text or "").strip()
    if not text:
        if required:
            raise ValueError(f"{label}: enter a value.")
        return None
    try:
        if "/" in text:
            n, d = text.split("/")
            v = float(n) / float(d)
        else:
            v = float(text)
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"{label}: '{text}' is not a valid number.") from None
    if not math.isfinite(v):
        raise ValueError(f"{label}: '{text}' is not a finite number.")
    if positive and v <= 0:
        raise ValueError(f"{label}: must be greater than zero.")
    if nonneg and v < 0:
        raise ValueError(f"{label}: must not be negative.")
    return v


def safe(name):
    return re.sub(r"[^\w.\- ]", "_", name).strip() or "video"


def zip_folder(out):
    """Zip of a results folder, without the (large) frames."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            rel = f.relative_to(out)
            if f.is_file() and "frames" not in rel.parts:
                z.write(f, rel)
    return buf.getvalue()


def read_timing_json(f):
    """(flash-to-bang, 1 sigma) in seconds from an uploaded timing.json."""
    try:
        d = json.loads(f.getvalue())
        return float(d["dt_s"]), float(d["u_dt_s"])
    except (ValueError, KeyError, TypeError):
        raise ValueError("timing.json: this does not look like a timing file from the extractor "
                         "(needs 'dt_s' and 'u_dt_s').") from None


def unique_labels(names):
    seen, out = {}, []
    for lab in names:
        n = seen.get(lab, 0)
        seen[lab] = n + 1
        out.append(lab if not n else f"{Path(lab).stem} ({n + 1}){Path(lab).suffix}")
    return out


def gather(source, mode, labels, paths, tj_file):
    """Validate every input that applies to the current choices.

    Returns (settings, problems). Nothing is raised: all problems are collected so the
    operator sees everything that is still needed at once.
    """
    ss = st.session_state
    problems = []

    def get(label, text, **kw):
        try:
            return num(label, text, **kw)
        except ValueError as e:
            problems.append(str(e))

    p = dict(mode=mode, source=source, model=ss["model"], samples=int(ss["samples"]))
    p["temp"] = get("Ground temperature", ss["temp"])
    p["temp_unc"] = get("Temperature uncertainty", ss["temp_unc"], nonneg=True)
    p["elevation"] = get("Ground elevation", ss["elev"])

    if mode == "yield":
        p["distance"] = get("Distance", ss["dist"], required=False, positive=True)
        p["distance_unc"] = get("Distance uncertainty", ss["dist_unc"], required=False, nonneg=True)
        p["unit"] = ss["unit"]
        p["wind"] = get("Wind", ss["wind"])
        p["wind_unc"] = get("Wind uncertainty", ss["wind_unc"], nonneg=True)
        p["burst"] = ss["burst"]
        if p["burst"] == "surface":
            lo = get("Reflection factor (low)", ss["refl_lo"], positive=True)
            hi = get("Reflection factor (high)", ss["refl_hi"], positive=True)
            if lo is not None and hi is not None and lo > hi:
                problems.append("Reflection factor: the low value must not exceed the high value.")
            p["refl"] = [lo, hi]
        else:
            p["refl"] = list(DEFAULTS.refl)       # not used for an air burst
    else:
        p["yield_kt"] = get("Nominal yield", ss["yld"], positive=True)
        p["yield_unc"] = get("Yield uncertainty", ss["yld_unc"], nonneg=True)

    def need_distance():
        if p.get("distance") is None or p.get("distance_unc") is None:
            problems.append("Distance: enter a value and its uncertainty.")

    if source == "video":
        p["save_frames"] = ss["save_frames"]
        w = get("Saved frame width", ss["frame_w"], positive=True)
        p["width"] = int(w) if w is not None else DEFAULTS.width
        p["av_sync"] = get("Audio/video sync error", ss["av_sync"], nonneg=True)
        p["pick"] = get("Audio onset pick uncertainty", ss["pick"], nonneg=True)
        if not labels:
            problems.append("Add at least one video file (browse, or paste a path).")
        for pth in paths:
            if not pth.is_file():
                problems.append(f"Video not found: {pth}")
        ov = {}
        for lab in labels:
            g = ss.get
            row = dict(
                distance=get(f"{lab}: distance", g(f"ov_d_{lab}"), required=False, positive=True),
                distance_unc=get(f"{lab}: distance uncertainty", g(f"ov_du_{lab}"),
                                 required=False, nonneg=True),
                flash=get(f"{lab}: flash time", g(f"ov_f_{lab}"), required=False, nonneg=True),
                bang=get(f"{lab}: arrival time", g(f"ov_b_{lab}"), required=False, nonneg=True))
            if mode == "yield" and (row["distance"] is None and p.get("distance") is None
                                    or row["distance_unc"] is None and p.get("distance_unc") is None):
                problems.append(f"{lab}: enter a distance and its uncertainty (shared boxes or "
                                "this video's settings).")
            ov[lab] = row
        p["overrides"] = ov
    else:
        if mode == "yield":
            need_distance()
        if source == "json":
            if tj_file is None:
                problems.append("Load a timing.json file.")
            else:
                try:
                    p["t"], p["u"] = read_timing_json(tj_file)
                except ValueError as e:
                    problems.append(str(e))
        else:
            p["t"] = get("Flash-to-bang time", ss["t_man"], positive=True)
            p["u"] = get("Time uncertainty", ss["u_man"], nonneg=True)
    return p, problems


def build_args(p, out, video=None, row=None):
    """A namespace identical to what the command-line parsers produce."""
    row = row or {}
    a = argparse.Namespace(**vars(DEFAULTS))
    a.mode, a.model, a.samples = p["mode"], p["model"], p["samples"]
    a.temp, a.temp_unc, a.elevation = p["temp"], p["temp_unc"], p["elevation"]
    a.out = out
    a.video = video
    if p["mode"] == "yield":
        a.distance = row.get("distance") if row.get("distance") is not None else p["distance"]
        a.distance_unc = (row.get("distance_unc") if row.get("distance_unc") is not None
                          else p["distance_unc"])
        a.unit, a.wind, a.wind_unc = p["unit"], p["wind"], p["wind_unc"]
        a.burst, a.refl = p["burst"], p["refl"]
    else:
        a.yield_kt, a.yield_unc = p["yield_kt"], p["yield_unc"]
    a.flash, a.bang = row.get("flash"), row.get("bang")
    a.no_frames = not p.get("save_frames", True)
    a.width = p.get("width", DEFAULTS.width)
    a.av_sync = p.get("av_sync", DEFAULTS.av_sync)
    a.pick = p.get("pick", DEFAULTS.pick)
    return a


def process(label, a, t_manual=None, method="entered manually"):
    """Run extraction (if a video was given) and the solver; return a result dict."""
    figs = []
    fs.FIGURE_SINK = figs
    try:
        if a.video is not None:
            timing = extract(a)
            kind = "video"
        else:
            timing = dict(dt_s=t_manual[0], u_dt_s=t_manual[1], method=method)
            kind = "manual"
        with fs.MPL_LOCK:
            report = fs.analyze(a, timing["dt_s"], timing["u_dt_s"])
        summary = dict(fs.LAST_SUMMARY)
    finally:
        fs.FIGURE_SINK = None
    out = Path(a.out)
    rd = lambda n: (out / n).read_bytes() if (out / n).is_file() else None
    hand = (a.flash is not None, a.bang is not None) if kind == "video" else (False, False)
    return dict(name=label, kind=kind, timing=timing, report=report, summary=summary, figs=figs,
                out=str(out.resolve()),
                hand=hand, frames_saved=(kind == "video" and not a.no_frames),
                png=rd("timing.png"), pdf=rd("flash_shock_plots.pdf"), tjson=rd("timing.json"),
                txt=rd("flash_shock_results.txt"), zip=zip_folder(out))


def group_title(text, active=True):
    """Bold title; greyed with a note when the group does not apply."""
    st.markdown(f"**{text}**" if active else f":gray[**{text}** · not used with the current choices]")



_SCROLL_JS = ("<script>setTimeout(function(){var e=window.parent.document.getElementById('results');"
              "if(e){e.scrollIntoView({behavior:'smooth',block:'start'});}}, 400);</script>")


def scroll_to_results():
    """Convenience only: scroll the page to the Results heading. Never allowed to break the page."""
    try:
        if hasattr(st, "iframe"):                 # current Streamlit
            st.iframe(_SCROLL_JS, height=1)
        else:                                     # older Streamlit
            import streamlit.components.v1 as components
            components.html(_SCROLL_JS, height=0)
    except Exception:
        pass

# ---------------------------------------------------------------- display
def g4(x):
    return f"{x:.4g}"


def one_line(run):
    """Headline of a run in one sentence, for the banner under the Run button."""
    s = run["summary"]
    if s["mode"] == "yield":
        nom = f"{g4(s['nominal'])} kt" if math.isfinite(s["nominal"]) else "no nominal solution"
        return (f"nominal source yield {nom}, 95% interval {g4(s['p2_5'])} to {g4(s['p97_5'])} kt "
                f"({s['regime']} shock model)")
    return (f"nominal height of burst {s['nominal']:.1f} m AGL, "
            f"95% interval {s['p2_5']:.1f} to {s['p97_5']:.1f} m ({s['regime']} shock model)")


def show_headline(run):
    """The answer, first and large: nominal value, median, intervals, warnings."""
    s = run["summary"]
    t = run["timing"]
    with st.container(border=True):
        if s["mode"] == "yield":
            st.markdown("### Result: source yield")
            nom = f"{g4(s['nominal'])} kt" if math.isfinite(s["nominal"]) else "no solution"
            m = st.columns(4)
            m[0].metric("Nominal source yield", nom)
            m[1].metric("Median", f"{g4(s['median'])} kt")
            m[2].metric("TNT mass, median", f"{s['tnt_t'][2]:.3g} t")
            m[3].metric("Mean Mach number", f"{s['mean_mach']:.3f}")
            st.markdown(
                "| Interval | Yield (kt TNT equivalent) | TNT mass (t, at 4.6 MJ/kg) |\n|---|---|---|\n"
                f"| **68%** | {g4(s['p16'])} to {g4(s['p84'])} | {s['tnt_t'][1]:.3g} to {s['tnt_t'][3]:.3g} |\n"
                f"| **95%** | {g4(s['p2_5'])} to {g4(s['p97_5'])} | {s['tnt_t'][0]:.3g} to {s['tnt_t'][4]:.3g} |")
            st.caption("True source yield (1 kt = 4.184e12 J). Nominal uses the central input values. "
                       "The median and intervals come from the Monte Carlo, so the median can sit below "
                       f"the nominal value when the result is skewed. Samples with no shock solution: "
                       f"{100 * s['none_fraction']:.1f}%.")
        else:
            st.markdown("### Result: height of burst")
            m = st.columns(3)
            m[0].metric("Nominal height of burst", f"{s['nominal']:.1f} m AGL")
            m[1].metric("Median", f"{s['median']:.1f} m")
            m[2].metric("Mean Mach number", "n/a")
            st.markdown(
                "| Interval | Height of burst (m above ground) |\n|---|---|\n"
                f"| **68%** | {s['p16']:.1f} to {s['p84']:.1f} |\n"
                f"| **95%** | {s['p2_5']:.1f} to {s['p97_5']:.1f} |")
            st.caption("Vertical-path model for a sensor directly below the burst. Nominal uses the "
                       "central inputs; the median and intervals come from the Monte Carlo.")
        tx = f"t* = {s['t_star']:.3g}" if math.isfinite(s["t_star"]) else "t* undefined"
        st.caption(f"Shock model used: **{s['regime']}** ({s['regime_source']}; {tx}).")
        if s["model"] == "auto" and s["regime"] == "strong":
            st.info("The shock was sensed to be in the strong regime, so the strong-shock model was used.")
        for note in s.get("regime_notes", []):
            if note.startswith(("Note:", "Nominal under")):
                st.caption(note)
        for w in s.get("warnings", []):
            st.warning(w.replace("WARNING: ", ""))
        st.caption(f"Based on flash-to-bang = {t['dt_s']:.4f} ± {t['u_dt_s']:.4f} s (1σ).")


def show_run(run, i):
    """Same sections, same order, for every kind of run."""
    if run.get("error"):
        st.error(run["error"])
        return
    t = run["timing"]
    is_video = run["kind"] == "video"

    show_headline(run)
    st.markdown("#### Timing")
    c = st.columns(4)
    c[0].metric("Flash (s)", f"{t['flash_s']:.4f}" if is_video else "n/a")
    c[1].metric("Arrival (s)", f"{t['bang_s']:.4f}" if is_video else "n/a")
    c[2].metric("Flash-to-bang (s)", f"{t['dt_s']:.3f}")
    c[3].metric("1σ (s)", f"{t['u_dt_s']:.3f}")
    if is_video:
        note = f"Arrival picked by: {t['method']}."
        if t.get("camera_jolt_s"):
            note += (f" Camera-jolt cross-check: {t['camera_jolt_s']:.3f} s "
                     f"(flash-to-jolt {t['camera_jolt_s'] - t['flash_s']:.3f} s).")
        st.caption(note)
    else:
        st.caption(f"Time source: {t['method']}. Flash and arrival times are not available because "
                   "no video was analysed.")
    if any(run.get("hand", ())):
        which = " and ".join(n for n, f in zip(("flash", "arrival"), run["hand"]) if f)
        st.warning(f"The {which} time was entered by hand. The label above and the uncertainty "
                   "budget below still assume the automatic picks (frame interval, audio-onset "
                   "and sync terms). If your hand pick is more or less certain than that, adjust "
                   "the sync and pick settings under Frame extraction.")
    with st.expander("Uncertainty budget (1σ components)"):
        if is_video:
            st.dataframe(pd.DataFrame({"Component": list(t["budget_s"]),
                                       "1σ (ms)": [round(v * 1000, 1) for v in t["budget_s"].values()]}),
                         hide_index=True)
        else:
            st.caption("Not available: the time and its uncertainty were supplied, not measured here.")
    if is_video and run["png"]:
        st.image(run["png"])
        st.caption("Check that the red arrival line sits on the sharp audio onset from the same "
                   "explosion as the flash. If not, enter the arrival time under Per-video "
                   "settings and run again.")

    st.markdown("#### Full solver report")
    st.code(run["report"], language="text")
    with st.expander("Solver plots", expanded=True):
        for fig in run["figs"]:
            with fs.MPL_LOCK:                 # matplotlib's text parser is not thread-safe
                st.pyplot(fig)

    with st.expander("Frame viewer"):
        frames = sorted((Path(run["out"]) / "frames").glob("f*_t*.jpg")) if is_video else []
        if frames:
            times = [float(f.stem.split("_t")[1]) for f in frames]
            k0 = min(range(len(times)), key=lambda k: abs(times[k] - t["flash_s"]))
            k = st.slider("Frame", 0, len(frames) - 1, k0, key=f"frame_{i}") if len(frames) > 1 else 0
            st.image(str(frames[k]), caption=f"frame {k}   t = {times[k]:.4f} s", width=800)
            st.caption(f"Opens on the flash (frame {k0}). Frames are saved in {Path(run['out']) / 'frames'}.")
        elif is_video:
            st.caption("No frames were saved (\"Save every frame\" was off).")
        else:
            st.caption("No frames: no video was analysed.")

    st.markdown("#### Downloads")
    base = safe(Path(run["name"]).stem)
    d = st.columns(4)
    for col, label, data, fname, mime, key in (
            (d[0], "Report (.txt)", run["txt"], f"{base}_results.txt", "text/plain", "txt"),
            (d[1], "Solver plots (.pdf)", run["pdf"], f"{base}_plots.pdf", "application/pdf", "pdf"),
            (d[2], "timing.json", run["tjson"], f"{base}_timing.json", "application/json", "json"),
            (d[3], "All results (.zip, no frames)", run["zip"], f"{base}_results.zip",
             "application/zip", "zip")):
        col.download_button(label, data or b"", fname, mime, key=f"dl_{key}_{i}",
                            on_click="ignore", disabled=not data)
    st.caption(f"Everything is also saved on this computer in: {run['out']}")


# ---------------------------------------------------------------- help
@st.dialog("How to use this tool", width="large")
def how_to():
    quick, options, reading = st.tabs(["Quick start", "Choosing options", "Reading the results"])
    with quick:
        st.markdown(
            "**What it does.** It finds the flash-to-bang time (the delay between the explosion's "
            "flash and the arrival of its blast wave) from a video, then works out the explosive "
            "yield, or the height of burst, with the Wei-Hargather blast-wave model. Uncertainties "
            "are carried through with a Monte Carlo.\n\n"
            "**The usual job: yield from a video**\n"
            "1. **Section 1.** Leave *Video file(s)* selected. Click Browse and pick the video. For a very "
            "large file, paste its path instead.\n"
            "2. **Section 2.** Leave *Yield* selected. Enter the ground temperature, the distance from "
            "the explosion to the camera, and the uncertainty of each. Check the elevation.\n"
            "3. **Section 3.** Skip it unless you need it (see *Choosing options*).\n"
            "4. **Section 4.** Read the message above the Run button. When it says *Ready*, click "
            "**Run analysis**.\n"
            "5. **Results.** The page jumps to the result. Read the yield and its intervals first, then "
            "look at the timing plot: the red arrival line must sit on the sharp bang from the same "
            "explosion as the flash.\n\n"
            "**Greyed-out boxes** are not used with your current choices. Nothing moves or disappears, "
            "so the page always looks the same.\n\n"
            "**Other jobs**\n"
            "- *timing.json from an earlier run*: reuse a timing result, for example to try a different "
            "temperature or distance without decoding the video again.\n"
            "- *Type the time*: you already know the flash-to-bang time and its uncertainty.\n"
            "- *Height of burst*: you know the yield and want the burst height. This assumes a vertical "
            "path to a sensor directly below the burst, so it does not fit a horizontal range to a "
            "ground-level event.")
    with options:
        st.markdown(
            "**Temperature and distance matter most.** When the shock has slowed to near the speed of "
            "sound, small changes in either change the yield a lot. Use the best values you have and "
            "honest uncertainties.\n\n"
            "**Shock model: auto, weak or strong?**\n"
            "- **Auto** (default) senses the regime and picks for you. It uses the weak model unless "
            "the shock is clearly strong (t* below 0.0133, a mean Mach number above about 13). Almost "
            "every distant observation is weak: a 1500 m range with a 4 s delay is only about Mach 1.1.\n"
            "- **Weak** forces the full Wei-Hargather fit, which works from the near field out to the "
            "acoustic far field.\n"
            "- **Strong** forces the strong-shock power law, valid only close to the source. The report "
            "warns if a forced choice disagrees with what was sensed, and shows what the other model "
            "would have given when the shock is strong or near the switch.\n\n"
            "**Burst type.** A *surface* burst reflects off the ground and acts like a free-air burst of "
            "1.6 to 2.0 times its yield (the *reflection factor*). The tool divides by it so you get "
            "the true source yield. Choose *air* for a burst well above the ground (factor 1).\n\n"
            "**When do I need Section 3 (Video options)?** Only when:\n"
            "- several videos were filmed at **different distances**: give each video its own distance;\n"
            "- the **red arrival line** on the timing plot is **not on the right bang** (an echo, a "
            "second explosion, a shout): type the correct arrival time for that video and run again;\n"
            "- you want to change how frames are saved or the **audio/video sync assumption**. The sync "
            "assumption is the biggest part of the time uncertainty for a screen recording; use the "
            "original camera file if you can.\n\n"
            "Otherwise leave Section 3 alone: the defaults are sensible.")
    with reading:
        st.markdown(
            "**Nominal** is the answer computed from the central input values. **Median** and the "
            "**68% / 95% intervals** come from the Monte Carlo, which varies time, temperature, "
            "distance, wind and reflection factor within their uncertainties. When the answer is "
            "skewed the median sits below the nominal value.\n\n"
            "**TNT mass** is the yield expressed as a mass of TNT at 4.6 MJ/kg.\n\n"
            "**Mean Mach number** is the average shock speed over the path divided by the speed of "
            "sound. Near 1, the answer becomes extremely sensitive to the inputs and the interval "
            "gets very wide.\n\n"
            "**Samples with no solution** are those where the wave averaged no faster than sound. If "
            "more than 2.5% of samples have no solution, the tool warns you to quote an *upper limit "
            "only*.\n\n"
            "**Model error.** The intervals include a 20% (1σ) error on the Wei-Hargather energy "
            "mapping. This is an assumed value: the authors publish no numerical fit error. The full "
            "solver report also gives the statistical-only interval for comparison. Temperature sets "
            "the sound speed and density together in the Monte Carlo, so they are not treated as "
            "separate uncertainties.\n\n"
            "**Shock model used.** The result card names the model that produced the answer and "
            "whether auto-sense or you chose it. Near the strong/weak switch, or when the shock is "
            "strong, the card also shows what the other model would have given. The two agree at the "
            "switch, so the answer does not jump across it.\n\n"
            "**Where the files go.** The folder named in Section 4 is created if it is missing, with one "
            "sub-folder per video. It holds the report, the plots (PDF), `timing.json`, the timing "
            "diagnostics and, if saved, the frames. You can also download them from the Results "
            "section.")


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Flash-to-Shock Analysis", layout="wide")
top_l, top_r = st.columns([5, 1], vertical_alignment="bottom")
top_l.title("Flash-to-Shock Analysis")
if top_r.button("ⓘ How to use", help="Step-by-step guide to this page"):
    how_to()
st.markdown("**UNCLASSIFIED**  ·  Explosive yield from video flash-to-bang timing and the "
            "Wei-Hargather blast-wave scaling.  Author: C.J. Miko, AFTAC/23 ANS/ANA.")
st.caption("New here? Click ⓘ How to use. Work from top to bottom. Nothing moves or disappears: "
           "controls that do not apply to your choices are greyed out.")

# ---- 1. timing source
st.header("1. Timing source")
st.caption("Where the flash-to-bang time comes from. Choose one; the other two boxes grey out.")
source = SOURCES[st.radio("Take the flash-to-bang time from:", list(SOURCES), horizontal=True,
                          key="source")]

with st.container(border=True):
    group_title("A. Video file(s)", source == "video")
    uploads = st.file_uploader("Browse for video file(s)", type=VIDEO_TYPES, accept_multiple_files=True,
                               disabled=source != "video", key="uploads",
                               help="Several videos are processed one after another.")
    raw = st.text_area("Or full path(s) of video files already on this computer, one per line "
                       "(no upload; best for very large files)", key="paths", height=80,
                       disabled=source != "video", placeholder="/Users/you/Movies/Screen Recording.mov")
    paths = [Path(l.strip().strip('"').strip("'")).expanduser() for l in raw.splitlines() if l.strip()]

with st.container(border=True):
    group_title("B. timing.json from an earlier run", source == "json")
    tj_file = st.file_uploader("Browse for timing.json", type=["json"], disabled=source != "json",
                               key="tj_file")
    if tj_file is None:
        st.caption("No file loaded.")
    else:
        try:
            tj_t, tj_u = read_timing_json(tj_file)
            st.caption(f"Loaded: flash-to-bang {tj_t:.4f} s ± {tj_u:.4f} s (1σ).")
        except ValueError as e:
            st.caption(f":red[{e}]")

with st.container(border=True):
    group_title("C. Type the time", source == "typed")
    c = st.columns(2)
    c[0].text_input("Flash-to-bang time (s)", key="t_man", placeholder="e.g. 4.125",
                    disabled=source != "typed")
    c[1].text_input("Time uncertainty, 1σ (s)", key="u_man", placeholder="e.g. 0.026",
                    disabled=source != "typed")

# ---- 2. analysis inputs
st.header("2. Analysis inputs")
st.caption("What to solve for, and the conditions at the site. Ground temperature has no default "
           "because it changes the answer a lot; you must enter it.")
mode = MODES[st.radio("Compute:", list(MODES), horizontal=True, key="mode")]

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown("**Atmosphere and model** (always used)")
        st.text_input("Ground temperature (°C)", key="temp", placeholder="required, e.g. 0",
                      help="Strongly affects the result: sound speed and density both depend on it.")
        st.text_input("Temperature uncertainty, 1σ (°C)", key="temp_unc", value=str(DEFAULTS.temp_unc))
        st.text_input("Ground elevation (m above sea level)", key="elev", value=str(DEFAULTS.elevation),
                      help="Set this to the real elevation at the camera.")
        st.selectbox("Shock model", list(MODEL_LABELS), key="model", format_func=MODEL_LABELS.get,
                     help=MODEL_HELP)
        _m = st.session_state.get("model", "auto")
        if _m == "strong":
            st.caption(":orange[Strong is forced: valid only close to the source (mean Mach number above "
                       "about 13). The report warns if it is used outside that range. Not for a video "
                       "taken from far away.]")
        elif _m == "weak":
            st.caption("Weak is forced. The report warns if the shock is sensed to be strong.")
        else:
            st.caption("Auto uses weak unless the shock is sensed to be strong. The result shows which "
                       "was used (see ⓘ How to use).")
        st.selectbox("Monte Carlo samples", [1000, 5000, 20000], index=1, key="samples",
                     help="More samples give smoother intervals but take longer. 5000 is a good default.")
with right:
    with st.container(border=True):
        group_title("Yield mode: geometry and burst", mode == "yield")
        off = mode != "yield"
        st.text_input("Distance, source to camera", key="dist", placeholder="e.g. 1500", disabled=off)
        st.text_input("Distance uncertainty, 1σ", key="dist_unc", placeholder="e.g. 20", disabled=off)
        st.selectbox("Distance unit", ["m", "ft"], key="unit", disabled=off)
        st.text_input("Wind toward the camera (m/s, negative = away)", key="wind",
                      value=str(DEFAULTS.wind), disabled=off)
        st.text_input("Wind uncertainty, 1σ (m/s)", key="wind_unc", value=str(DEFAULTS.wind_unc),
                      disabled=off, help="Default is a guess; use a local observation if you have one.")
        burst = st.selectbox("Burst type", ["surface", "air"], key="burst", disabled=off)
        r1, r2 = st.columns(2)
        r_off = off or burst == "air"
        r1.text_input("Reflection factor, low", key="refl_lo", value=str(DEFAULTS.refl[0]), disabled=r_off)
        r2.text_input("Reflection factor, high", key="refl_hi", value=str(DEFAULTS.refl[1]), disabled=r_off,
                      help="A surface burst of yield W behaves like a free-air burst of (factor × W). "
                           "Not used for an air burst.")
    with st.container(border=True):
        group_title("Height-of-burst mode: source", mode == "hob")
        st.text_input("Nominal yield (kt TNT equivalent)", key="yld", placeholder="e.g. 0.1",
                      disabled=mode != "hob")
        st.text_input("Yield uncertainty, 1σ (kt)", key="yld_unc", value=str(DEFAULTS.yield_unc),
                      disabled=mode != "hob")
        st.caption("Assumes a vertical path to a sensor directly below the burst. It does not fit a "
                   "horizontal range to a ground-level event; use Yield mode for that.")

# ---- 3. per-video settings and frame extraction
is_video = source == "video"
labels = unique_labels([u.name for u in (uploads or [])] + [p_.name for p_ in paths])

st.header("3. Video options (optional)")
st.caption("Used only when the timing source is Video file(s). The defaults suit most recordings, so "
           "you can usually skip this section.")
with st.container(border=True):
    group_title("Per-video corrections", is_video)
    st.caption("Use these only if (a) your videos were filmed at different distances, or (b) the red "
               "arrival line on the timing plot is not on the right bang, so you need to give the "
               "time yourself. A blank box means the shared distance from section 2 or the automatic "
               "pick. Times are in seconds on the recording clock.")
    for lab in (labels or [None]):
        key = lab or "none"
        with st.expander(lab or "No video loaded", expanded=True):
            cc = st.columns(4)
            no_video = (not is_video) or lab is None
            cc[0].text_input("Distance (blank = shared)", key=f"ov_d_{key}",
                             disabled=no_video or mode != "yield")
            cc[1].text_input("Distance uncertainty, 1σ (blank = shared)", key=f"ov_du_{key}",
                             disabled=no_video or mode != "yield")
            cc[2].text_input("Flash time override (s)", key=f"ov_f_{key}", disabled=no_video)
            cc[3].text_input("Arrival time override (s)", key=f"ov_b_{key}", disabled=no_video)

with st.container(border=True):
    group_title("Frame extraction (advanced)", is_video)
    st.caption("The defaults are fine for normal use.")
    e1, e2 = st.columns(2)
    save = e1.checkbox("Save every frame as a JPEG", value=True, key="save_frames", disabled=not is_video)
    e2.text_input("Saved frame width (pixels)", value=str(DEFAULTS.width), key="frame_w",
                  disabled=(not is_video) or (not save))
    e1.text_input("Assumed audio/video sync error, half-width (s)", value=str(DEFAULTS.av_sync),
                  key="av_sync", disabled=not is_video)
    e2.text_input("Audio onset pick uncertainty (s)", value=str(DEFAULTS.pick), key="pick",
                  disabled=not is_video)
    st.caption("The sync term is an assumption and is the largest contributor to the time "
               "uncertainty for a screen recording. Use the original file if you can.")

# ---- 4. run
st.header("4. Run")
st.caption("Check the message below. When it says Ready, click Run analysis.")
out_root = Path(st.text_input("Results folder", value="results",
                              help="Created automatically if it does not exist. Each video gets its "
                                   "own sub-folder. A relative name starts from the folder where this "
                                   "app was launched.")).expanduser()
st.markdown(f"Results will be written to **`{out_root.resolve()}`**")
st.caption("This folder is created if it does not exist. A relative name such as `results` is "
           "relative to the folder this app was launched from.")

settings, problems = gather(source, mode, labels, paths, tj_file)
if problems:
    st.info("**Still needed before you can run:**\n\n" + "\n".join(f"- {x}" for x in problems))
else:
    what = {"video": f"{len(labels)} video(s)",
            "json": f"time from timing.json ({settings.get('t', 0):.4f} ± {settings.get('u', 0):.4f} s)",
            "typed": f"typed time ({settings.get('t', 0):.4f} ± {settings.get('u', 0):.4f} s)"}[source]
    st.success(f"**Ready.** {what}; "
               f"{'yield' if mode == 'yield' else 'height of burst'} mode, "
               f"{'auto-sense' if settings['model'] == 'auto' else settings['model']} shock model.")

b1, b2 = st.columns([1, 6])
run_clicked = b1.button("Run analysis", type="primary")
if b2.button("Clear results"):
    st.session_state.pop("runs", None)

if run_clicked:
    st.session_state.pop("runs", None)
    if problems:
        st.error("Cannot run yet:\n\n" + "\n".join(f"- {x}" for x in problems))
        st.stop()
    p = settings
    runs = []
    with st.status("Running...", expanded=True) as status, tempfile.TemporaryDirectory() as tmp:
        if source == "video":
            sources = [u for u in (uploads or [])] + list(paths)
            used = {}
            for i, src in enumerate(sources):
                label = labels[i]
                stem = safe(Path(label).stem)
                n = used.get(stem, 0)
                used[stem] = n + 1
                stem += f"_{n + 1}" if n else ""
                st.write(f"**{label}**: decoding video and audio, then solving...")
                try:
                    if isinstance(src, Path):
                        vpath = src
                    else:
                        vpath = Path(tmp) / f"{i}_{safe(src.name)}"
                        vpath.write_bytes(src.getbuffer())
                    a = build_args(p, out_root / stem, video=vpath, row=p["overrides"][label])
                    fs.check_args(a, _Parser())
                    runs.append(process(label, a))
                except (Exception, SystemExit) as e:
                    runs.append(dict(name=label, error=f"{label}: {e}"))
        else:
            name = "from_timing_json" if source == "json" else "typed_time"
            st.write("Solving...")
            try:
                a = build_args(p, out_root / name)
                fs.check_args(a, _Parser())
                runs.append(process(name, a, t_manual=(p["t"], p["u"]),
                                    method="timing.json" if source == "json" else "entered manually"))
            except (Exception, SystemExit) as e:
                runs.append(dict(name=name, error=str(e)))
        failed = sum(1 for r in runs if r.get("error"))
        status.update(label="Done" if not failed else f"Done, {failed} problem(s)",
                      state="complete" if not failed else "error", expanded=False)
    st.session_state["runs"] = runs
    st.session_state["scroll_to_results"] = True

# ---- one-line answer where the operator is already looking
_done = [r for r in st.session_state.get("runs", []) if not r.get("error")]
if _done:
    st.success("**Done.** The full result is in the Results section below.\n\n" + "\n".join(
        f"- **{r['name']}**: {one_line(r)}.  Saved in `{r['out']}`" for r in _done))

# ---- results (kept in session state so sliders and downloads do not clear them)
st.header("Results", anchor="results")
runs = st.session_state.get("runs", [])
if st.session_state.pop("scroll_to_results", False):
    scroll_to_results()
if not runs:
    st.caption("No results yet. Fill in the sections above and click Run analysis.")
else:
    ok = [r for r in runs if not r.get("error") and r["kind"] == "video"]
    if len(ok) > 1:
        st.dataframe(pd.DataFrame([dict(Video=r["name"], **{
            "Nominal": (f"{g4(r['summary']['nominal'])} kt" if r["summary"]["mode"] == "yield"
                        else f"{r['summary']['nominal']:.1f} m"),
            "95% interval": (f"{g4(r['summary']['p2_5'])} to {g4(r['summary']['p97_5'])} kt"
                             if r["summary"]["mode"] == "yield"
                             else f"{r['summary']['p2_5']:.1f} to {r['summary']['p97_5']:.1f} m"),
            "Flash (s)": r["timing"]["flash_s"], "Arrival (s)": r["timing"]["bang_s"],
            "Shock model": r["summary"]["regime"],
            "Flash-to-bang (s)": r["timing"]["dt_s"], "1σ (s)": r["timing"]["u_dt_s"],
            "Arrival picked by": r["timing"]["method"]}) for r in ok]), hide_index=True)
    if len(runs) > 1:
        for tab, (i, r) in zip(st.tabs([r["name"] for r in runs]), enumerate(runs)):
            with tab:
                show_run(r, i)
    else:
        show_run(runs[0], 0)
