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
