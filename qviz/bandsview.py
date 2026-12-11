"""
qviz.bandsview -- the Output panel's "Bands" tab: e_n(k) − E_F along a k-path of a converged crystal (OpenWork item 3; lane G
2026-12-11, SolidCalculation::MakeBands through SolidRun.bands).

The bands cost a Hamiltonian build on a path basis and one diagonalisation per k, so they are computed when the user presses
"Compute", never on selection.  The path is the crystal's STANDARD one when the back end gives it (SOLID²: Hinuma et al.'s HPKOT
convention on spglib, every crystal, jumps included), else a preset for the cell's family (qviz.bandpaths: fcc, bcc, simple cubic,
hexagonal), which a cell outside them does not get.  Energies are drawn in eV against the run's own Fermi level (a gapped channel's VBM),
spin up solid and spin down dashed, with a vertical line and a label at each corner.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from . import bandpaths

HARTREE_EV = 27.211386245988


class BandsView(QtWidgets.QWidget):
    """The tab.  `set_run(run)` shows what a run can do; `compute_requested(run, corners, labels, points, bands, breaks)` asks the app to
    run the (slow) library call off the GUI thread; `show_bands(run, bands)` / `show_error(run, text)` draw its answer."""

    compute_requested = QtCore.Signal(object, object, object, int, int, object)
    STANDARD = "standard"   #: the preset box's first entry: the crystal's standard (HPKOT) path, from the back end

    def __init__(self, parent=None):
        super().__init__(parent)
        self._run = None
        self.preset = QtWidgets.QComboBox()
        self.preset.addItem("standard path (HPKOT, from the space group)", self.STANDARD)
        for fam in bandpaths.FAMILIES:
            self.preset.addItem(bandpaths.NAMES[fam], fam)
        self.points = QtWidgets.QSpinBox(); self.points.setRange(1, 200); self.points.setValue(20)
        self.points.setToolTip("k-points per segment of the path")
        self.nbands = QtWidgets.QSpinBox(); self.nbands.setRange(1, 500); self.nbands.setValue(16)
        self.nbands.setToolTip("the lowest bands drawn at each k")
        self.go = QtWidgets.QPushButton("Compute bands")
        self.go.setToolTip("e_n(k) at the converged density, no SCF: one Hamiltonian build over the path and one diagonalisation per k")
        self.go.clicked.connect(self._compute)
        self.note = QtWidgets.QLabel(""); self.note.setWordWrap(True)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Path")); bar.addWidget(self.preset, 1)
        bar.addWidget(QtWidgets.QLabel("points/segment")); bar.addWidget(self.points)
        bar.addWidget(QtWidgets.QLabel("bands")); bar.addWidget(self.nbands)
        bar.addWidget(self.go)
        self.plot = pg.PlotWidget(title="Bands")
        self.plot.setLabel("left", "E − E_F (eV)"); self.plot.showGrid(x=False, y=True, alpha=0.2)
        self.plot.setMouseEnabled(x=False, y=True)
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(bar); lay.addWidget(self.note); lay.addWidget(self.plot, 1)
        self.set_run(None)

    # -- the selection ----------------------------------------------------------
    def set_run(self, run) -> None:
        """Show `run`'s state: computable (a converged crystal whose back end gives bands), or why not."""
        if run is self._run and run is not None:
            return
        self._run = run
        self.plot.clear(); self.plot.setTitle("Bands")
        ok, why = self._can(run)
        self.go.setEnabled(ok)
        self.preset.setEnabled(ok)
        if ok:
            standard = getattr(run.result, "band_path", None) is not None
            self.preset.model().item(0).setEnabled(standard)
            fam = bandpaths.guess(run.result.structure.lattice)
            if standard:
                self.preset.setCurrentIndex(0)
                self.note.setText("The crystal's standard path (Hinuma et al.'s HPKOT convention, from its space group) is picked; "
                                  "the family presets are offered beside it.")
            elif fam is not None:
                self.preset.setCurrentIndex(1 + bandpaths.FAMILIES.index(fam))
                self.note.setText(f"The cell is {fam}: the preset path is picked for it.")
            else:
                self.preset.setCurrentIndex(1)
                self.note.setText("The cell is none of fcc, bcc, simple cubic or hexagonal and the back end gives no standard path: "
                                  "a preset path is a guess here.")
        else:
            self.note.setText(why)

    @staticmethod
    def _can(run) -> tuple[bool, str]:
        if run is None:
            return False, "Select a converged crystal to draw its bands."
        if not run.is_ready:
            return False, "The run is not ready."
        if run.result.bands is None:
            return False, ("Bands need a converged crystal on a back end that computes them (SOLID²)."
                           if run.result.structure.lattice is not None else "A molecule or an atom has levels, not bands.")
        return True, ""

    def _compute(self) -> None:
        run = self._run
        if run is None:
            return
        fam = self.preset.currentData()
        breaks: list[int] = []
        try:
            if fam == self.STANDARD:
                p = run.result.band_path()
                corners, labels, breaks = p["corners"], p["labels"], list(p["breaks"])
                self._source = p.get("source", "")
            else:
                corners, labels = bandpaths.corners(fam, run.result.structure.lattice)
                self._source = bandpaths.NAMES[fam]
        except (ValueError, RuntimeError) as e:
            self.show_error(run, str(e)); return
        self.go.setEnabled(False)
        n = 1 + (len(corners) - 1 - len(set(breaks))) * self.points.value() + len(set(breaks))
        self.note.setText(f"Computing {n} k-points ...")
        self.compute_requested.emit(run, corners, labels, self.points.value(), self.nbands.value(), breaks)

    # -- the answer -------------------------------------------------------------
    def show_error(self, run, text: str) -> None:
        if run is not self._run:
            return
        self.go.setEnabled(True)
        self.note.setText(f"Not drawn: {text}")

    def show_bands(self, run, bands: dict) -> None:
        if run is not self._run:
            return
        self.go.setEnabled(True)
        p = self.plot; p.clear()
        x = np.asarray(bands["distance"], float)
        up_edges, down_edges = bands["edges"]
        down = bands.get("down")
        ef = up_edges["e_fermi"] if down is None else max(up_edges["e_fermi"], down_edges["e_fermi"])
        for E, pen in ((bands["up"], pg.mkPen("#4dd0e1", width=2)),
                       (down, pg.mkPen("#ff7043", width=2, style=QtCore.Qt.DashLine))):
            if E is None:
                continue
            E = (np.asarray(E, float) - ef) * HARTREE_EV
            for j in range(E.shape[1]):
                p.plot(x, E[:, j], pen=pen)
        ticks = [(float(x[i]), lab) for i, lab in bands["ticks"]]
        for xi, _ in ticks:
            p.addItem(pg.InfiniteLine(pos=xi, angle=90, pen=pg.mkPen("#666", width=1)))
        p.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen("#7CFC00", width=1, style=QtCore.Qt.DotLine)))
        p.getAxis("bottom").setTicks([ticks])
        p.setXRange(float(x[0]), float(x[-1]), padding=0)
        p.setTitle(f"Bands — {run.summary}" + (f" — {self._source}" if getattr(self, "_source", "") else ""))
        self.note.setText(_edges_line(up_edges, down_edges if down is not None else None))


def _edges_line(up: dict, down: dict | None) -> str:
    """One line: each channel's gap (or 'metallic') in eV, against the zero the plot draws."""
    def one(e):
        if e["gapped"] and e["vbm"] is not None and e["cbm"] is not None:
            return f"gap {(e['cbm'] - e['vbm']) * HARTREE_EV:.3f} eV (VBM {e['vbm']:.5f}, CBM {e['cbm']:.5f} Ha)"
        return f"metallic (E_F {e['e_fermi']:.5f} Ha)"
    if down is None:
        return "Bands at the converged density: " + one(up) + ".  Zero is E_F (an insulator's VBM)."
    return "Bands at the converged density: up " + one(up) + "; down " + one(down) + ".  Zero is the higher channel's E_F."
