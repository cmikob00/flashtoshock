UNCLASSIFIED - Flash-to-shock package (Streamlit app + command line)

INSTALL (once; no system ffmpeg needed)
  python3 -m pip install -r requirements.txt

START THE APP (run this from inside this folder)
  python3 -m streamlit run flash_shock_app.py

HOW THE PAGE WORKS
The page has one fixed layout. Every control is always in the same place; controls that do
not apply to your choices are greyed out (and their title says "not used with the current
choices") instead of disappearing. Work from top to bottom:

  1. Timing source   Pick one:  Video file(s)  |  timing.json from an earlier run  |  Type the time
                     Only the matching box (A, B or C) is active.
  2. Analysis inputs Pick Yield or Height of burst. Atmosphere and model are always used.
                     Only the matching group (yield: geometry and burst; HOB: source) is active.
                     Reflection factors grey out for an air burst.
  3. Per-video settings and frame extraction
                     Active only for Video file(s). Optional per-video distance, flash time and
                     arrival time; blank means "use the shared value / automatic pick".
  4. Run             A checklist says "Still needed: ..." or "Ready." Then click Run analysis.
  Results            Same sections for every kind of run: Timing, Solver result, Solver plots,
                     Frame viewer, Downloads. Items that do not exist for a run (for example
                     flash and arrival times when no video was analysed) show "n/a" or are greyed.

Ground temperature has no default on purpose: it strongly affects the answer.
Results are also saved on this computer in the results folder (default ./results/).

FILES
  flash_shock_app.py       Streamlit interface (inputs, display, downloads only)
  flash_shock.py           solver: yield / height of burst, Monte Carlo uncertainty
  extract_flash_bang.py    frame extraction, flash and arrival picks, timing uncertainty
  run_analysis.py          command-line driver (still works, same results)
  .streamlit/config.toml   allows uploads up to 5 GB
  requirements.txt

NOTES
  - The physics in flash_shock.py and the timing logic in extract_flash_bang.py are the same
    as in the command-line package. The only edit is a 3-line hook in flash_shock.py that lets
    the app display the solver's figures.
  - Large videos: paste the file path in box A instead of uploading it.
  - Light and audio levels are relative (screen recording, auto exposure), not calibrated.
  - Height-of-burst mode assumes a vertical path to a sensor below the burst.
  - If you enter a flash or arrival time by hand, the label and uncertainty budget still assume
    the automatic picks; the app warns you.
