UNCLASSIFIED - Flash-to-shock package (Streamlit app + command line)

INSTALL (once; no system ffmpeg needed)
  python3 -m pip install -r requirements.txt

START THE APP (run this from inside this folder)
  python3 -m streamlit run flash_shock_app.py

FIRST TIME? Click "How to use" at the top right of the page. It opens a three-tab guide:
Quick start, Choosing options (auto / weak / strong shock model, burst type, when Section 3
is needed) and Reading the results.

HOW THE PAGE WORKS
The page has one fixed layout. Every control is always in the same place; controls that do
not apply to your choices are greyed out (and their title says "not used with the current
choices") instead of disappearing. Work from top to bottom. Each section has a one-line note
under its heading saying what it is for.

  1. Timing source   Pick one:  Video file(s)  |  timing.json from an earlier run  |  Type the time
                     Only the matching box (A, B or C) is active.
  2. Analysis inputs Pick Yield or Height of burst. Atmosphere and model are always used.
                     Only the matching group (yield: geometry and burst; HOB: source) is active.
                     Reflection factors grey out for an air burst.
  3. Video options (optional)
                     Active only for Video file(s) and normally skipped. Per-video corrections are
                     needed only for videos filmed at different distances, or when the red arrival
                     line on the timing plot is not on the right bang. Frame extraction is advanced.
  4. Run             A checklist says "Still needed: ..." or "Ready." The page also shows the full
                     path where the results will be written. Then click Run analysis.
                     When the run finishes, a one-line answer appears under the buttons and the page
                     scrolls to the Results section.
  Results            The RESULT card comes first: nominal value, median, 68% and 95% intervals, TNT
                     mass and mean Mach number (yield) or height of burst with intervals (HOB), plus
                     any warnings. Below it, the same sections for every kind of run: Timing,
                     Full solver report, Solver plots, Frame viewer, Downloads. Items that do not
                     exist for a run (for example flash and arrival times when no video was
                     analysed) show "n/a" or are greyed.

Ground temperature has no default on purpose: it strongly affects the answer.
Results are also saved on this computer in the results folder (default ./results/, created if
missing, relative to the folder the app was started from; the page shows the full path).

SHOCK MODEL  (--model auto|weak|strong, default auto)
  auto   (default)  Senses the regime and uses the matching model. It is weak unless the shock is
                    clearly strong, so for essentially every distant observation it IS the weak
                    model and gives exactly the weak numbers.
  weak              Always the full Wei-Hargather fit (near field out to the acoustic far field).
  strong            Always the strong-shock power law r* = t*^0.4 (Taylor-Sedov), valid only close
                    to the source. The report warns if it is used where t* > 0.02.

  How auto senses the regime. The rule is on the nondimensional arrival time t* = t*c/lc at the
  sensor (lc = (E/(rho c^2))^(1/3)). Strong model when t* < 0.0133 (--strong-below), weak
  otherwise.
    Yield mode: t* is the weak-model solution for each Monte Carlo sample, so the rule is on
      the measured mean Mach number: strong above about 13 (a 1500 m range with a 4 s delay is
      only about Mach 1.1).
    HOB mode: t* follows directly from the yield and the time, using the ground atmosphere.
  Why 0.0133. It is where the weak and strong r*(t*) curves intersect, so the answer is
  continuous across the switch (yield steps by 0.09%; in a 1 kt HOB test the two models agree to 0.01%) and the Monte Carlo
  has no artificial jump. It also lies inside the strong model's range (t* < 0.02). It is a
  design choice, not a value from the Wei-Hargather paper. --strong-below changes it (maximum
  0.02).
  How much it matters. At the same measurement the strong model gives 13% more yield than the
  weak model at t* = 0.02 (Mach 11), about 29% less at Mach 30, and about half at Mach 100. Near
  Mach 1 to 5 the strong model is not valid at all and auto never uses it.
  Each Monte Carlo sample is sensed on its own, so an event near the switch can have some samples
  strong and some weak; the report says what fraction. The report always names the model used and
  whether auto or you chose it. A forced weak model on a strong shock gets a WARNING. When the
  shock is strong or near the switch it also prints the nominal under the other model.
  Not covered: the weak fit has about 20% model error (see below); the strong-shock constant is
  taken as 1, as in the paper (the exact Taylor-Sedov constant for gamma = 1.4 is about 1.03).

UNCERTAINTY TERMS
Sampled by Monte Carlo (independent, Gaussian unless stated): flash-to-bang time, ground
temperature, distance, wind, and (surface burst) reflection factor (uniform).

  Temperature, sound speed and density are NOT independent terms. One temperature draw sets the
  sound speed c = sqrt(gamma*R*T) and the density together (correlation of T with c is 1.0), and
  because rho*c^2 = gamma*p, density cancels out of the yield. Temperature therefore acts only
  through c (a 2 C error is a 0.37% error in c). A separate sound-speed uncertainty would count
  the same thing twice. What this does not model is a ground temperature that differs from the
  path-average temperature (for example a temperature inversion); widen the temperature
  uncertainty to cover that.

  Wei-Hargather model error (--model-err, default 0.20). Wei and Hargather (2021) publish NO
  numerical fit error: they say the weak-shock coefficients are "in no sense exact" and that
  "more data are required". The 2023 follow-up study (Shock Waves, doi 10.1007/s00193-023-01149-y)
  also gives no fit error; it reports energy from the W-H fit within about 20% of a CHEETAH
  calculation (C4 shots after reflection correction: -17.2% and +6.7%). The default 20% (1 sigma,
  lognormal, applied to the energy the
  model infers) is anchored to that and is an ASSUMPTION, not a measured fit error. It is
  equivalent to roughly a 6% error in the lag coefficient a = 0.45, because near Mach 1 the
  yield changes by about -15% / +18% for a +5% / -5% change in a. Replace it with a calibrated
  value when you have shots of known size. --model-err 0 gives statistical uncertainty only,
  and when the model error is on the report also prints the statistical-only interval.

THE PLOTS
The yield / height-of-burst result and its 68% and 95% intervals are printed under the title of
the Yield vs. Distance, Monte Carlo distribution, Regime map and HOB vs. Yield plots, in the PDF
as well as on screen. The nominal point is marked, and the histogram shows the median, 95%
interval and nominal lines. The same plots come from the command-line tool.

FILES
  flash_shock_app.py       Streamlit interface (inputs, display, downloads only)
  flash_shock.py           solver: yield / height of burst, Monte Carlo uncertainty
  extract_flash_bang.py    frame extraction, flash and arrival picks, timing uncertainty
  run_analysis.py          command-line driver (still works, same results)
  .streamlit/config.toml   allows uploads up to 5 GB
  requirements.txt

NOTES
  - The physics functions in flash_shock.py (atmos, rstar_weak, solve_yield, solve_hob, ...) and
    the timing logic in extract_flash_bang.py are unchanged. The model error is applied to the
    Monte Carlo samples afterwards, using random numbers drawn after all the others, so the
    statistical samples are identical to the previous version and --model-err 0 reproduces its
    report exactly. The nominal value never changes with the model error. Auto mode only chooses
    between the existing weak and strong solvers (new functions solve_yield_any, solve_hob_any);
    --model weak and --model strong reproduce the previous version's numbers exactly.
  - Large videos: paste the file path in box A instead of uploading it.
  - Light and audio levels are relative (screen recording, auto exposure), not calibrated.
  - Height-of-burst mode assumes a vertical path to a sensor below the burst.
  - If you enter a flash or arrival time by hand, the label and uncertainty budget still assume
    the automatic picks; the app warns you.
  - The intervals do not include: a ground temperature that differs from the path-average, humidity
    or barometric-pressure departures from the standard atmosphere (yield is proportional to
    pressure), or errors in the A/V sync assumption beyond the stated budget.
