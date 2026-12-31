"""A run (or a Build) an invalid floating-point operation ended: what the popup says, and that the app and its other runs go on.

    .venv/bin/python -m unittest tests.test_traps
"""
import os as _os, tempfile as _tempfile
_os.environ.setdefault("QCHEM_GUI_STATES", _tempfile.mkdtemp(prefix="qchem-gui-states-"))   # saved SCF states: never ~
import ctypes
import ctypes.util
import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets                                     # noqa: E402

from qviz import traps                                            # noqa: E402
from qviz.backends import FakeBackend, Solid2Backend                                # noqa: E402
from qviz.backends.base import Trapped                            # noqa: E402
from qviz.backends.solid2 import _import_qchem_py                 # noqa: E402
from qviz.trap_dialog import TrapDialog                           # noqa: E402
from qviz.traps import Frame, TrapReport                          # noqa: E402
from qviz.workspace import Run, RunStatus                         # noqa: E402
from qviz.spec import RunSpec                                     # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
QC, _ = _import_qchem_py()

NAN = "FE_INVALID: an operation made a NaN (0/0, inf-inf, 0*inf, sqrt(-1), a libm domain error)"
LIBM = Frame("log", "??", "libm.so.6", False)
OURS = Frame("qchem::Climb::Tail", "src/Calculation/Imp/Climb.C:41", "qchem_py.so", True)


def water() -> RunSpec:
    return RunSpec.from_dict({"label": "H2O", "structure": {"kind": "molecule", "sites": [
        {"element": "O", "xyz": [0, 0, 0]}, {"element": "H", "xyz": [0, 1.43, 1.11]}, {"element": "H", "xyz": [0, -1.43, 1.11]}]}})


def report(**kw) -> TrapReport:
    return TrapReport(**({"what": NAN, "run": "Si@1", "log": "[FP trap] SIGFPE\n", "summary": "Si · SOLID²"} | kw))


class Wording(unittest.TestCase):
    def test_the_place_is_ours_or_the_call_that_led_to_another_library(self):
        self.assertEqual(report(stack=[OURS]).place, "qchem::Climb::Tail, src/Calculation/Imp/Climb.C:41")
        self.assertEqual(report(stack=[LIBM, OURS]).place,
                         "log in libm.so.6, called from qchem::Climb::Tail, src/Calculation/Imp/Climb.C:41")

    def test_an_unnamed_place_says_so_and_keeps_the_backtrace(self):
        t = report(why_no_names="no symbolizer")
        self.assertIn("could not be named (no symbolizer)", t.place)
        self.assertIn("[FP trap] SIGFPE", t.text())

    def test_it_says_what_was_trapped_and_never_that_a_number_was_wrong(self):
        t = report(iterations=3)
        self.assertEqual(t.happened, NAN.removeprefix("FE_INVALID: ").replace("an op", "An op", 1) + ".")
        self.assertEqual(t.when, "after 3 completed SCF iterations")
        self.assertNotIn("wrong", t.text())


class Popup(unittest.TestCase):
    def test_modal_with_every_row_and_the_report_on_the_clipboard(self):
        t = report(stack=[OURS], state_file="/x/Si.h5", state_is="the state this run started from")
        d = TrapDialog(t)
        self.assertTrue(d.isModal())
        self.assertEqual(d.rows["Where in the code"], t.place)
        self.assertIn("/x/Si.h5", d.rows["Saved state"])
        d.show(); APP.processEvents()
        for label in d.findChildren(QtWidgets.QLabel):             # no row is cut: each is as tall as its wrapped text needs
            self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()), label.text())
        d.copy_btn.click()
        self.assertEqual(QtWidgets.QApplication.clipboard().text(), t.text())

    def test_restart_is_offered_only_with_a_state(self):
        without = TrapDialog(report())
        self.assertTrue(without.restart_btn.isHidden())
        d, asked = TrapDialog(report(state_file="/x/Si.h5")), []
        self.assertFalse(d.restart_btn.isHidden())
        d.restart_requested.connect(lambda: asked.append(True))
        d.restart_btn.click()
        self.assertEqual(asked, [True])


class TheRunFailsAndTheNextOneRuns(unittest.TestCase):
    def test_a_trapped_run_carries_its_report_and_a_recompute_clears_it(self):
        class Trapping(FakeBackend):
            traps_now = True

            def run(self, job, on_step=None):
                if self.traps_now:
                    raise Trapped(report(stack=[OURS]), {"Si@1": {"scf": {}}})
                return super().run(job, on_step)
        be = Trapping()
        run = Run(water(), be)
        run.compute()
        self.assertIs(run.status, RunStatus.FAILED)
        self.assertEqual(run.trap.stack, [OURS])
        self.assertIn("Climb.C:41", run.error)
        self.assertEqual(run.result.record, {"Si@1": {"scf": {}}})
        be.traps_now = False
        run.compute()
        self.assertIsNone(run.trap)
        self.assertIs(run.status, RunStatus.READY, run.error)


class State(unittest.TestCase):
    class Raised(Exception):
        what, run, log = NAN, "Si@1", ""

    def test_the_inputs_own_state_first_then_the_one_it_started_from(self):
        with tempfile.TemporaryDirectory() as d:
            own, parent = os.path.join(d, "own.h5"), os.path.join(d, "parent.h5")
            native = {"state_save": own, "restart_from": parent}
            self.assertIsNone(traps.read(self.Raised(), None, native, "Si", 0).state_file)
            open(parent, "w").close()
            self.assertEqual(traps.read(self.Raised(), None, native, "Si", 0).state_file, parent)
            open(own, "w").close()
            self.assertEqual(traps.read(self.Raised(), None, native, "Si", 0).state_file, own)


@unittest.skipUnless(QC is not None and hasattr(QC, "nan_trap_canary"), "qchem_py with the NaN trap not built (QCHEM_BUILD)")
class TheLibrary(unittest.TestCase):
    def test_a_nan_raises_and_names_its_line(self):
        with self.assertRaises(QC.InvalidOperation) as got:
            QC.nan_trap_canary()
        t = traps.read(got.exception, QC.__file__, {}, "canary", 0)
        self.assertIn("made a NaN", t.happened)
        self.assertRegex(t.place, r"pybind/qchem_bridge\.cpp:\d+", t.text())

    def test_a_nan_in_a_real_scf_fails_the_run_with_its_report(self):
        """Planted from the row sink, on the run's own thread: the binding suspends the trap there, so the sink arms it again."""
        libm = ctypes.CDLL(ctypes.util.find_library("m"))
        libm.sqrt.restype, libm.sqrt.argtypes = ctypes.c_double, [ctypes.c_double]
        rows = []

        def plant(row):
            rows.append(row)
            if len(rows) == 2:
                libm.feenableexcept(1)                             # FE_INVALID
                libm.sqrt(-1.0)
        run = Run(water(), Solid2Backend())             # the recording form, in this process; a worker's: tests/test_worker.py
        run.compute(on_step=plant)
        self.assertIs(run.status, RunStatus.FAILED)
        self.assertIsNotNone(run.trap, run.error)
        self.assertEqual((len(rows), run.trap.iterations), (2, 2))
        self.assertIsNone(run.trap.state_file)
        self.assertTrue(run.result.record, "the record filed up to the trap is kept")
        run.compute()                                              # the session goes on: the same run, clean
        self.assertIs(run.status, RunStatus.READY, run.error)


if __name__ == "__main__":
    unittest.main()
