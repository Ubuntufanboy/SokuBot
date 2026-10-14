# Headless Soku CPU levers (measured on box D, 2026-10-13, load ~270, --cpus-per-game 2)
Cost is ~0.25 core-s per decision whatever the knob (base 3.7-4.0 dec per core-s). Knobs only trade dec/s for cores.
- Capture/readback: already OFF in vscom loop (session.cpp:3055 skips unless SFE_AGENT_CAPTURE). The dd to /dev/null idles.
- LP_NUM_THREADS defaults to 61 per game on D (runner/wine.py mesa_env reads SFE_LP_NUM_THREADS, else available_cpus()//SFE_WORKERS).
  SFE_LP_NUM_THREADS=1: 0.85 cores, 3.3 dec/s. =2: 1.3 cores, 5.1-5.7. =3: 1.4 cores, 5.6. default: 1.8-1.9 cores, 6.4-7.8. =0: 0.88 cores.
- LP_PERF=no_tex,no_blend,no_depth,no_alphatest: no change (196% vs 194%, 8.2 vs 7.8 dec/s).
- LP_NATIVE_VECTOR_WIDTH=128: no change (3.7 dec/core-s).
- WINEDLLOVERRIDES dsound=d (patched copy sfe-fast: SFE_EXTRA_OVERRIDES): game HANGS at startup (0% CPU). Do not use.
