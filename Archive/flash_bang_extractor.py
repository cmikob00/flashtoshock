#!/usr/bin/env python3
"""
flash_bang_diagnostics.py
Diagnostic analysis of flash onset + blast-wave candidates in a video.
Produces plots and numerical candidate tables so you can choose the arrival.
"""

import subprocess, tempfile, os, glob
import numpy as np
from PIL import Image
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def extract_frames(video_path, fps=10, out_dir=None):
    if out_dir is None:
        out_dir = tempfile.mkdtemp(prefix="frames_")
    pattern = os.path.join(out_dir, "f%05d.jpg")
    cmd = ["ffmpeg", "-y", "-i", video_path, "-vf", f"fps={fps}", "-q:v", "5", pattern]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    files = sorted(glob.glob(os.path.join(out_dir, "f*.jpg")))
    times = np.arange(len(files)) / fps
    return times, files, out_dir

def content_brightness(path, crop=(0.12, 0.78, 0.04, 0.96)):
    img = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    h, w = img.shape
    t, b, l, r = crop
    return float(img[int(t*h):int(b*h), int(l*w):int(r*w)].mean())

def extract_audio(video_path):
    wav = tempfile.mktemp(suffix=".wav")
    cmd = ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
           "-ar", "44100", "-ac", "1", wav]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return wav

def analyze(video_path, fps=10, out_png="flash_bang_diagnostics.png"):
    print(f"=== Analyzing {video_path} ===\n")

    # ---- Video brightness ----
    times_v, files, frame_dir = extract_frames(video_path, fps=fps)
    brightness = np.array([content_brightness(f) for f in files])

    # Candidate flashes = large positive differences
    diff = np.diff(brightness)
    jump_idxs = np.where(diff > 40)[0]
    print("Brightness jump candidates (Δmean > 40):")
    for i in jump_idxs:
        print(f"  t = {times_v[i+1]:.2f} s   {brightness[i]:.1f} → {brightness[i+1]:.1f}")
    if len(jump_idxs) == 0:
        print("  (none found – try lowering threshold)")
    flash_t = times_v[jump_idxs[0] + 1] if len(jump_idxs) else None
    print(f"\nPrimary flash candidate: {flash_t:.2f} s\n" if flash_t else "\n")

    # ---- Audio energy ----
    wav_path = extract_audio(video_path)
    sr, data = wavfile.read(wav_path)
    data = data.astype(np.float64)
    if data.ndim > 1:
        data = data.mean(axis=1)

    win = int(0.050 * sr)          # 50 ms
    hop = win // 2
    times_a, rms = [], []
    for i in range(0, len(data) - win, hop):
        times_a.append(i / sr)
        rms.append(np.sqrt(np.mean(data[i:i+win]**2)))
    times_a = np.array(times_a)
    rms = np.array(rms)
    os.remove(wav_path)

    # High-energy windows after the flash
    print("High audio RMS candidates after flash (RMS > 1500):")
    post = (times_a > (flash_t or 0) + 0.2) & (rms > 1500)
    for t, e in zip(times_a[post][::2], rms[post][::2]):  # subsample
        print(f"  t = {t:.2f} s   RMS = {e:.0f}")

    # Peak-picking for main candidates
    from scipy.signal import find_peaks
    peaks, props = find_peaks(rms, height=1500, distance=int(0.3 / (hop/sr)))
    print("\nDetected RMS peaks (height>1500, min separation 0.3 s):")
    for p in peaks:
        print(f"  t = {times_a[p]:.2f} s   RMS = {rms[p]:.0f}")

    # Suggested Δt for the strongest post-flash peaks
    if flash_t is not None:
        print("\n--- Suggested flash-to-bang Δt values ---")
        for p in peaks:
            if times_a[p] > flash_t + 0.3:
                dt = times_a[p] - flash_t
                print(f"  Flash @ {flash_t:.2f}s  →  Peak @ {times_a[p]:.2f}s   Δt = {dt:.2f} s")

    # ---- Plots ----
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.plot(times_v, brightness, "b-", lw=1.4, label="Mean luminance (content crop)")
    if flash_t:
        ax1.axvline(flash_t, color="orange", ls="--", lw=2, label=f"Flash ≈ {flash_t:.2f} s")
    ax1.set_ylabel("Mean pixel value")
    ax1.set_title("Video Brightness – Flash Detection")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, times_v[-1])

    ax2.plot(times_a, rms, "g-", lw=1.0, label="RMS energy (50 ms)")
    if flash_t:
        ax2.axvline(flash_t, color="orange", ls="--", lw=1.5, alpha=0.8)
    for p in peaks:
        ax2.axvline(times_a[p], color="red", ls=":", alpha=0.7)
    # highlight the ~8 s region the user mentioned
    ax2.axvspan(7.8, 8.8, color="brown", alpha=0.15, label="~8 s region")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("RMS")
    ax2.set_title("Audio Energy – Blast Candidate Detection")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=140)
    print(f"\nDiagnostic plot saved → {out_png}")

    # cleanup frames
    for f in files:
        os.remove(f)
    os.rmdir(frame_dir)

    return {"flash_time": flash_t, "rms_peaks": list(zip(times_a[peaks], rms[peaks]))}

if __name__ == "__main__":
    import sys
    video = sys.argv[1] if len(sys.argv) > 1 else \
        "/prva_iskra_1.mov"
    analyze(video, fps=10, out_png="/home/workdir/artifacts/flash_bang_diagnostics.png")