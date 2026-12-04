"""qviz.usage_dialog -- the basis-usage heat map: one row per basis function, one column per recorded SCF iteration, each cell red
in proportion to the population that function carries (the record's own numbers, qviz.basisusage).  A row that stays white the
whole run is a function the occupied space never used: a trim candidate, or a sign the basis is wrong for this structure."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from .basisusage import Usage, summary


class _Num(QtWidgets.QTableWidgetItem):
    """A cell that sorts by its value, not its text."""
    def __lt__(self, other):
        return (self.data(QtCore.Qt.UserRole) or 0.0) < (other.data(QtCore.Qt.UserRole) or 0.0)


class UsageDialog(QtWidgets.QDialog):
    def __init__(self, usage: Usage, source: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Basis usage")
        self.resize(900, 600)
        lay = QtWidgets.QVBoxLayout(self)
        head = QtWidgets.QLabel(f"{summary(usage)} ({source}).  Red: the population a function carries, scaled to the largest; "
                                "a row white throughout is a function the occupied space never used.")
        head.setWordWrap(True)
        lay.addWidget(head)
        cols = [f"it {i}" for i in usage.iterations] + ["final"]
        grid = QtWidgets.QTableWidget(len(usage.functions), 1 + len(cols))
        grid.setHorizontalHeaderLabels(["function"] + cols)
        grid.verticalHeader().setVisible(False)
        grid.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        top = max([max(r) for r in usage.history if r] + [max(usage.final or [0.0])]) or 1.0
        for r, fn in enumerate(usage.functions):
            grid.setItem(r, 0, QtWidgets.QTableWidgetItem(fn.label()))
            for c, p in enumerate([row[r] for row in usage.history] + [usage.final[r]]):
                it = _Num(f"{p:.4f}")
                it.setData(QtCore.Qt.UserRole, p)
                if p > 0:
                    it.setBackground(QtGui.QColor(207, 34, 46, int(200 * min(p / top, 1.0))))
                grid.setItem(r, c + 1, it)
        grid.setSortingEnabled(True)
        grid.resizeColumnsToContents()
        lay.addWidget(grid, 1)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        lay.addWidget(close, 0, QtCore.Qt.AlignRight)
        self.grid = grid
