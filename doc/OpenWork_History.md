# qchem-GUI OpenWork history

Closed rows, moved verbatim from `doc/OpenWork.md` the day they close.

## ✅ 2026-12-01: teach ENERGY convergence vs STATIONARITY
Closed by GUI e7e02eb (qviz/stationarity.py: the Setup panel's "This run certifies" line, amber on an energy-only run, with a "?" help paragraph; after a run, the run list marks "⚠ energy only" and the status bar gives the verdict with the last [F,D]) and the library's `result.gates` (qchem de5c5f95a, lane G df5da617c), which the GUI reads, falling back to the last SCF row's cells.  The row, verbatim:

| Row | Why | Next |
|---|---|---|
| **GUI: teach the difference between ENERGY convergence and STATIONARITY ([F,D] / Δρ)** (user 2026-11-30, ruling on lane B's rastermiss item (a): *"I lean towards: (b) Leave them on energy only, as now.  I think there is no easy around the new grad student learning (the hard way!) the difference between E and [F,D]/rho convergence.  If we can guide them in GUI app, that helps."*) | A run whose [F,D] gate is OFF stops on ΔE/Δρ, and the pilot judges its grids on |dE| only (no stationarity condition, by the ruling above).  An energy converged to ε can still sit on a non-stationary D: β-MnO₂ dense-d settled 84 µHa high with |dE| audits of 1.5e-7 (row "The density-raster miss"); NaF Γ_Imp_Anchor reads [ΔH,D] 3e-3 on the ball's rasters with a correct energy.  Nothing in the GUI explains which gate a run used or what it certifies | lane G: in the run setup, show which convergence gates are on and what each certifies (E to ε vs a stationary D: needed for forces, GDM, restarts, properties); after a run, flag a converged-on-energy-only result with its last [F,D] from the run report; a one-paragraph help text.  Read the gates from the run report, never rebuild them · qchem-GUI run panel, `src/Common/Reporting.C` |

## GUI Setup panel clips at its narrowest; the sash stops early ✅ 2026-12-01 (lane G)

Measured offscreen (each widget's minimumSizeHint, walking the panel's layout, scroll areas not entered): the dock's minimum width was
390 px, and three things outside the scrolled pages set it.  (1) The "Run on" row: five back-end checkboxes in ONE row, 369 px -- now a
grid three to a row (238 px).  (2) The run title BESIDE New draft / Copy to new draft / Back to draft, 382 px -- the title now wraps on
its own line above the buttons.  (3) The Spec page (not in a scroll area) with its unwrapped title, 324 px -- it wraps.  The tab bar
SCROLLS (full names, never elided) instead of setting a width.  The minimum is now 301 px, the three buttons a viewed run shows (a draft
shows only New draft).  Inside a page a row wider than the dock (the long Core / Spin checkbox labels) still runs past the right edge;
the page's scroll area scrolls it sideways, which is honest overflow rather than a clipped dock.  Suite 259 OK.

Original row: | **GUI Setup panel clips at its narrowest; something stops the dock sash early** (user via lane G, 2026-11-03: "not very concerned … right now") | with the dock sash at its limit the upper tab bar, the Method drop-down and the Core checkbox label ("pseudopotential …") are slightly clipped, and the sash stops before it should (cause unknown) | lane G, when picked up: find what sets the dock's minimum width (likely one widget's minimumSizeHint), then let the tabs scroll and long labels elide or wrap.  GUI-side only · `~/Code/qchem-GUI` (Setup panel) |

## Crystal field sample's cost ✅ (2026-12-02, lane G)

qchem 13b5c228f (landed ace19ea22): `pybind/qchem_bridge.cpp` `sample_box` hands the box to the field's batch `operator()(rvec3vec_t)`
in slabs of at least 65536 points, threaded over the points (`InnerThreads`, so `Threads(openmp=N)` applies); `tSpinDensity` got
the same batch override (user ruling 2026-12-02), gated bit-identical to pointwise on triplet O2.  NaF rocksalt (valence_lowq_sph,
k111) 80³ density through the GUI path: 21.7 s → 8.0 s wall, CPU unchanged (~21 s).  The GUI needed no change.

Original row: | **GUI 3D view: the crystal field sample's cost** (user 2026-11-12; the visible "sampling…" state ✅ 2026-12-01, lane G) | the overlay is done: the atoms show under "sampling ρ … N s", the field-shaping controls grey until the field lands, a refresh during a sample no longer queues another 80³ sweep on the serial pool (one sample per field key), and the status bar says how long it took (`tests/test_sampling_overlay.py`).  What is left is the WAIT: NaF (valence_lowq_sph, k111) samples 80³ in 25 s, and `Threads(openmp=4)` gives 20 s at CPU = wall, i.e. serial.  Cause: the binding's `sample_box` (`pybind/qchem_bridge.cpp`) calls the density POINTWISE, 512k times, and the converged crystal density has no batched `operator()(rvec3vec_t)` (the default loops the pointwise one), so the run's threads have nothing to thread.  A cancel was considered and not built: the sample is one uninterruptible library call, so a cancel would only stop the waiting, not the work | (1) library: a batched, threaded evaluation of the crystal density on a point list (Φ = basis at the points, ρ = Σ (ΦD)∘Φ, as the SCF's samplers already do); (2) binding (pybind/, owner's call): `sample_box` hands the whole box to that batch call; then time NiO · `pybind/qchem_bridge.cpp` `sample_box`, `src/Math/ScalarFunction.C` |

