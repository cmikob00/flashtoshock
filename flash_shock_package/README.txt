UNCLASSIFIED - Flash-to-shock package

Install once (no system ffmpeg needed):
  python3 -m pip install -r requirements.txt

Run everything (from this folder; drag the video in to fill its path):
  python3 run_analysis.py yield "video.mov" --distance 1500 --distance-unc 20 --temp 0

Outputs (results/):
  frames/                    every frame, time stamp in the file name
  timing.png                 light and audio intensity overlaid, with zooms
  timing.json                flash, arrival, time and uncertainty budget
  frame_times.csv            per-frame light level and image shift
  audio_envelope.csv         10 ms audio RMS
  flash_shock_results.txt    yield or HOB report
  flash_shock_plots.pdf      solver plots

Options: python3 run_analysis.py -h   (flash_shock.py and extract_flash_bang.py also run alone)
Light and audio levels are relative (screen recording, auto exposure), not calibrated.
