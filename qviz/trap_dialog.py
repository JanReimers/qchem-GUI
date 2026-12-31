"""qviz.trap_dialog -- the modal popup for a run (or a Build) an invalid floating-point operation ended (user 2026-12-30: "GUI app needs
to show a modal popup explaining what happened, and where in the code if possible")."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from .traps import TrapReport


class TrapDialog(QtWidgets.QDialog):
    """`restart_requested` is emitted when the user asks to start again from the saved state; the dialog then closes."""
    restart_requested = QtCore.Signal()

    def __init__(self, t: TrapReport, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Invalid operation trapped")
        self.setModal(True)
        self.resize(760, 420)
        lay = QtWidgets.QVBoxLayout(self)
        head = QtWidgets.QLabel(t.headline)
        bold = head.font(); bold.setBold(True); head.setFont(bold)
        head.setWordWrap(True)
        lay.addWidget(head)

        rows = QtWidgets.QGridLayout()
        rows.setColumnStretch(1, 1)
        self.rows: dict[str, str] = {}
        state = f"{t.state_file}\n({t.state_is})" if t.state_file else "none: this run can only be started from scratch"
        for name, text in (("What happened", t.happened), ("Run", t.summary), ("When", t.when), ("Where in the code", t.place),
                           ("Saved state", state)):
            label = QtWidgets.QLabel(text)
            label.setTextFormat(QtCore.Qt.PlainText)               # a C++ name may hold <...>
            label.setWordWrap(True)
            label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            at = rows.rowCount()
            rows.addWidget(QtWidgets.QLabel(name + ":"), at, 0, QtCore.Qt.AlignTop)
            rows.addWidget(label, at, 1)
            self.rows[name] = text
        lay.addLayout(rows)

        note = QtWidgets.QLabel("This is most likely a defect in the code, not in your input.  Nothing was saved from this run after it "
                                "happened, and your other runs are not affected.  Please send the report with the bug report.")
        note.setWordWrap(True)
        lay.addWidget(note)

        self.details = QtWidgets.QPlainTextEdit(t.text())
        self.details.setReadOnly(True)
        self.details.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.details.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        lay.addWidget(self.details, 1)

        buttons = QtWidgets.QHBoxLayout()
        self.copy_btn = QtWidgets.QPushButton("Copy report")
        self.copy_btn.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(t.text()))
        self.restart_btn = QtWidgets.QPushButton("Start again from the saved state…")
        self.restart_btn.setToolTip("The spec into the Setup draft, starting from that state: look it over, then ▶ Run")
        self.restart_btn.setVisible(t.state_file is not None and not t.building)
        self.restart_btn.clicked.connect(self._restart)
        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.setDefault(True)
        self.close_btn.clicked.connect(self.reject)
        buttons.addWidget(self.copy_btn); buttons.addWidget(self.restart_btn); buttons.addStretch(1); buttons.addWidget(self.close_btn)
        lay.addLayout(buttons)

    def _restart(self) -> None:
        self.accept()
        self.restart_requested.emit()
