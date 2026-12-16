#!/usr/bin/env python3
"""Frame extraction and flash-to-bang timing. No system ffmpeg needed.

Install:  python -m pip install av numpy pillow matplotlib
Run:      python extract_flash_bang.py video.mov
Override: add --flash 2.250 or --bang 6.374 (seconds) after inspecting the plot.
"""
import argparse, csv, json, math
from pathlib import Path
import av
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_video(path, outdir, width, save):
    """Decode every frame once; keep true timestamps and a small grey copy."""
    t, small = [], []
    with av.open(str(path)) as c:
        for i, f in enumerate(c.decode(video=0)):
            ts = float(f.time)
            h = int(f.height * width / f.width) // 2 * 2
            if save:
                f.to_image().resize((width, h)).save(
                    outdir / f"f{i:05d}_t{ts:09.4f}.jpg", quality=90)
            g = f.reformat(width=256, height=144, format="gray").to_ndarray()
            t.append(ts)
            small.append(g[10:-24, 8:-8].astype(np.float32))  # drop player UI
    return np.array(t), np.stack(small)


def read_audio(path):
    """Mono audio on the same clock as the video, or None."""
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return None, None, None
        rs = av.AudioResampler(format="fltp", layout="mono", rate=44100)
        chunks, t0 = [], None
        for f in c.decode(audio=0):
            if t0 is None:
                t0 = float(f.time or 0.0)
            chunks += [r.to_ndarray()[0] for r in rs.resample(f)]
        chunks += [r.to_ndarray()[0] for r in rs.resample(None)]
    x = np.concatenate(chunks)
    return t0 + np.arange(x.size) / 44100, x, 44100


def image_shift(a, b):
    """Global translation between frames (phase correlation), in pixels."""
    R = np.fft.rfft2(a - a.mean()) * np.conj(np.fft.rfft2(b - b.mean()))
    c = np.fft.irfft2(R / (np.abs(R) + 1e-9), s=a.shape)
    y, x = np.unravel_index(np.argmax(c), c.shape)
    y = y - a.shape[0] if y > a.shape[0] // 2 else y
    x = x - a.shape[1] if x > a.shape[1] // 2 else x
    return math.hypot(x, y)


def find_events(t, v, ta, x, sr, flash, bang):
    lum = v.mean(axis=(1, 2))
    diff = np.r_[0, np.abs(np.diff(v, axis=0)).mean(axis=(1, 2))]
    shift = np.r_[0, [image_shift(v[i], v[i - 1]) for i in range(1, len(v))]]

    if flash is None:                      # largest sudden brightening
        i = int(np.argmax(np.r_[0, np.diff(lum)]))
        flash = t[i]
    i_flash = int(np.searchsorted(t, flash - 1e-6))

    # camera jolt: first large global shift well after the flash
    cand = np.where((t > flash + 0.5) & (shift > 15) & (diff > 3))[0]
    shake = float(t[cand[0]]) if cand.size else None

    if bang is None and x is not None:
        # sharpest onset: 5 ms peak relative to the preceding 100 ms RMS,
        # searched near the camera jolt when one exists
        lo, hi = ((shake - .35, shake + .05) if shake else (flash + .3, ta[-1]))
        n, m = int(.005 * sr), int(.1 * sr)
        best, k_best = 0, None
        for k in range(max(m, np.searchsorted(ta, lo)),
                       min(x.size - n, np.searchsorted(ta, hi)), n // 2):
            pk = np.abs(x[k:k + n]).max()
            score = pk**2 / (np.sqrt(np.mean(x[k - m:k]**2)) + 1e-3)
            if score > best:
                best, k_best = score, k
        if k_best is not None:             # refine to first 20 %-of-peak sample
            seg = np.abs(x[k_best - n:k_best + 2 * n])
            bang = float(ta[k_best - n + np.argmax(seg > .2 * seg.max())])
    method = "audio onset"
    if bang is None:
        bang, method = shake, "camera jolt (video only)"
    if bang is None:
        raise SystemExit("No arrival found. Supply --bang.")

    # source frame interval: screen recordings repeat frames
    changed = t[(diff > 1.0) & (t > flash) & (t < bang)]
    src_dt = float(np.median(np.diff(changed))) if changed.size > 3 else 1 / 30
    src_dt = min(max(src_dt, float(np.median(np.diff(t)))), 0.1)
    return dict(flash=float(flash), bang=float(bang), shake=shake, src_dt=src_dt,
                cap_dt=float(t[i_flash] - t[max(i_flash - 1, 0)]),
                method=method, lum=lum, shift=shift)


def budget(e, av_sync, pick):
    """1-sigma timing components (s). Uniform errors divide by sqrt(n)."""
    b = {"flash: source frame interval": e["src_dt"] / math.sqrt(12),
         "flash: capture interval": e["cap_dt"] / math.sqrt(12)}
    if e["method"] == "audio onset":
        b["bang: audio onset pick"] = pick
        b["audio/video sync"] = av_sync / math.sqrt(3)
    else:
        b["bang: video frame"] = e["src_dt"] / math.sqrt(12)
        b["bang: camera reaction"] = 0.05
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, default=Path("fb_output"))
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--no-frames", action="store_true")
    ap.add_argument("--flash", type=float)
    ap.add_argument("--bang", type=float)
    ap.add_argument("--av-sync", type=float, default=0.040,
                    help="assumed half-width of A/V sync error, s")
    ap.add_argument("--pick", type=float, default=0.003)
    a = ap.parse_args()

    frames = a.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    t, v = read_video(a.video, frames, a.width, not a.no_frames)
    ta, x, sr = read_audio(a.video)
    e = find_events(t, v, ta, x, sr, a.flash, a.bang)

    dt = e["bang"] - e["flash"]
    b = budget(e, a.av_sync, a.pick)
    u = math.sqrt(sum(s * s for s in b.values()))

    with open(a.out / "frame_times.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "mean_luminance", "shift_px"])
        w.writerows(zip(range(len(t)), t, e["lum"], e["shift"]))
    result = dict(video=a.video.name, flash_s=e["flash"], bang_s=e["bang"],
                  dt_s=round(dt, 4), u_dt_s=round(u, 4),
                  u_dt_k2_s=round(2 * u, 4), method=e["method"],
                  camera_jolt_s=e["shake"], budget_s=b)
    (a.out / "timing.json").write_text(json.dumps(result, indent=2))

    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    ax[0].plot(t, e["lum"]); ax[0].set_ylabel("Mean luminance")
    ax[1].plot(t, e["shift"]); ax[1].set_ylabel("Frame shift (px)")
    if x is not None:
        ax[2].plot(ta, x, lw=.5)
    ax[2].set_ylabel("Audio"); ax[2].set_xlabel("Recording time (s)")
    for p in ax:
        p.axvline(e["flash"], color="orange", label="flash")
        p.axvline(e["bang"], color="red", ls="--", label="arrival")
    ax[0].legend()
    ax[0].set_title(f"Flash-to-bang = {dt:.3f} ± {u:.3f} s (1σ)")
    fig.tight_layout(); fig.savefig(a.out / "timing.png", dpi=130)

    print(f"Flash   {e['flash']:.4f} s\nArrival {e['bang']:.4f} s  ({e['method']})")
    for k, s in b.items():
        print(f"  {k:32s}{s*1000:6.1f} ms")
    print(f"Flash-to-bang = {dt:.3f} ± {u:.3f} s (1σ), ± {2*u:.3f} s (k=2)")
    if e["shake"]:
        print(f"Cross-check, camera jolt: {e['shake'] - e['flash']:.3f} s")
    print(f"Results in {a.out.resolve()}  (inspect timing.png)")


if __name__ == "__main__":
    main()
