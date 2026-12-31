"""Each SOLID² calculation in a process of its own (qviz.worker): one that dies costs that run, and the session goes on.

    .venv/bin/python -m unittest tests.test_worker
"""
import os as _os, tempfile as _tempfile
_os.environ.setdefault("QCHEM_GUI_STATES", _tempfile.mkdtemp(prefix="qchem-gui-states-"))   # saved SCF states: never ~
import os
import pathlib
import signal
import unittest
from unittest import mock

import numpy as np

from qviz import worker
from qviz.backends import Solid2Backend, Solid2Process
from qviz.backends.solid2_process import GONE
from qviz.workspace import Run, RunStatus
from tests.test_traps import water

QC = Solid2Backend()._qc
FATAL = QC is not None and (pathlib.Path(QC.__file__).parent / worker.TRAP_LIBRARY).exists()

#: a child whose second SCF row makes a NaN, trapped as the library's own would be (its row callback suspends the trap: switched on again)
PLANTED = """
import ctypes, qviz.worker as w
def go(child, *message, send=w._Child.send, rows=[]):
    if message[0] == "row":
        rows.append(1)
        if len(rows) == 2:
            m = ctypes.CDLL("libm.so.6"); m.sqrt.restype = ctypes.c_double; m.sqrt.argtypes = [ctypes.c_double]
            m.feenableexcept(1); m.sqrt(-1.0)
    send(child, *message)
w._Child.send = go
w.main()
"""


def label(name: str):
    from dataclasses import replace
    return replace(water(), label=name)                  # a saved state of its own: its file is named by label and input


@unittest.skipUnless(QC is not None, "qchem_py not built (QCHEM_BUILD)")
class Session(unittest.TestCase):
    def setUp(self):
        self.be = Solid2Process()
        self.addCleanup(self.be.close)

    def run_(self, spec=None, on_step=None) -> Run:
        r = Run(spec or water(), self.be)
        r.compute(on_step)
        return r

    def goes_on(self):
        """The session after a death: the next run of the same back end is an ordinary one."""
        r = self.run_(label("after"))
        self.assertIs(r.status, RunStatus.READY, r.error)
        self.assertGreater(r.density(16).values.max(), 0.1)

    def test_a_killed_process_costs_its_run_only(self):
        before = self.run_(label("before"))
        r = self.run_(label("killed"), lambda row: os.kill(self.be._newest.pid, signal.SIGKILL))
        self.assertIs(r.status, RunStatus.FAILED)
        self.assertTrue(r.trap.crashed)
        self.assertIn("SIGKILL", r.trap.happened)
        self.assertIn("memory ran out", r.trap.happened)
        self.goes_on()
        self.assertIsNone(before.fields_why_not)
        self.assertGreater(before.density(16).values.max(), 0.1)

    def test_a_users_stop_settles_the_run_and_keeps_its_process(self):
        r = Run(label("stopped"), self.be)
        r.compute(lambda row: r.stop())
        self.assertIs(r.status, RunStatus.FAILED)
        self.assertIsNone(r.trap)
        self.assertIn("stop", r.error)
        self.assertLess(len(r.result.scf), 6)
        self.assertTrue(self.be._newest.alive)
        self.goes_on()

    def test_end_now_is_the_users_and_no_crash(self):
        r = Run(label("ended"), self.be)
        r.compute(lambda row: r.end_now())
        self.assertEqual((r.status, r.error, r.trap), (RunStatus.FAILED, "stopped by the user", None))
        self.goes_on()

    @unittest.skipUnless(FATAL, "this qchem build has no fatal trap to preload")
    def test_a_trap_ends_its_process_and_names_the_place(self):
        with mock.patch.object(worker, "ENTRY", PLANTED):
            r = self.run_(label("trapped"))
        self.assertIs(r.status, RunStatus.FAILED)
        self.assertFalse(r.trap.crashed, r.trap.text())
        self.assertIn("made a NaN", r.trap.happened)
        self.assertRegex(r.trap.place, r"in libm.*called from .*\.(C|cpp):\d+")
        self.assertEqual(r.trap.when, "after 1 completed SCF iteration")
        self.assertFalse(self.be._newest.alive)
        self.goes_on()

    def test_an_older_run_draws_from_its_saved_state_or_says_it_is_gone(self):
        old = self.run_(label("old"))
        live = np.array(old.density(20).values)
        orbital = np.array(old.result.orbital(2, 16, 4.0).values)
        self.run_(label("newer"))
        old._cache.clear()
        self.assertIsNone(old.fields_why_not)
        # the state holds the SCF's returned density and orbitals: what the live calculation drew, to the state's own rounding
        self.assertLess(np.abs(old.density(20).values - live).max(), 1e-9)
        again = np.array(old.result.orbital(2, 16, 4.0).values)
        self.assertLess(min(np.abs(again - orbital).max(), np.abs(again + orbital).max()), 1e-9)
        self.assertEqual(self.be._viewer.alive, True)
        os.remove(old.result.state_file)
        self.assertEqual(old.fields_why_not, GONE)
        old._cache.clear()
        with self.assertRaisesRegex(RuntimeError, "let go for a newer one"):
            old.density(20)

    def test_fields_and_rows_are_the_in_process_ones(self):
        here, there = Run(label("same"), Solid2Backend()), self.run_(label("same"))
        here.compute()
        self.assertEqual(set(here.result.fields), set(there.result.fields))
        self.assertEqual([len(r.cells) for r in here.scf], [len(r.cells) for r in there.scf])
        self.assertLess(abs(here.energy - there.energy), 1e-10)
        for name in here.result.fields:
            a, b = (np.asarray(getattr(f, "values", getattr(f, "vectors", None))) for f in
                    (r.result.fields[name].sample(16, 4.0) for r in (here, there)))
            self.assertLess(np.abs(a - b).max(), 1e-9, name)

    def test_a_crystal_with_its_bands_and_an_atom(self):
        from tests.test_solid2_deck import si_inline
        from tests.test_atom import atom
        si = self.run_(si_inline())
        self.assertIs(si.status, RunStatus.READY, si.error)
        live = np.array(si.result.fields["vbm"].sample(12, 0.0).values)
        path = si.result.band_path()
        bands = si.result.bands(path["corners"], path["labels"], 3, 6, path["breaks"])
        self.assertEqual(len(bands["up"]), len(bands["k"]))
        he = self.run_(atom("He"))
        self.assertIs(he.status, RunStatus.READY, he.error)
        self.assertGreater(he.result.fields["density"].sample(12, 3.0).values.max(), 0.1)
        # the crystal is the older run now: its band edge from its saved orbitals, its bands not at all, and it says so
        np.testing.assert_allclose(si.result.fields["vbm"].sample(12, 0.0).values, live, rtol=1e-9, atol=1e-12)
        with self.assertRaisesRegex(RuntimeError, "let go for a newer one"):
            si.result.bands(path["corners"], path["labels"], 3, 6, path["breaks"])

    def test_a_build_is_converged_by_its_run_in_the_same_process(self):
        spec = label("built")
        record = self.be.build(self.be.translate(spec))
        self.assertTrue(record)
        pid = self.be._newest.pid
        r = self.run_(spec)
        self.assertIs(r.status, RunStatus.READY, r.error)
        self.assertEqual(self.be._newest.pid, pid)

    def test_a_snapshot_comes_from_the_running_scf(self):
        r, got = Run(label("snapped"), self.be), []

        def step(row):
            if not got:
                got.append(None)
                self.assertIsNone(r.snapshot(lambda it, f, why: got.append((it, f, why)), n=12))
        r.compute(step)
        self.assertEqual(len(got), 2)
        it, f, why = got[1]
        self.assertIsNone(why)
        self.assertEqual(max(f.values.shape), 12)
        self.assertGreater(it, 0)

    def test_a_refusal_crosses_with_its_record(self):
        from dataclasses import replace
        from qviz.backends.base import Refused
        job = self.be.translate(label("refused"))
        bad = replace(job, native=job.native | {"basis": "no such basis"})
        with self.assertRaises(Refused):
            self.be.build(bad)
        self.goes_on()


if __name__ == "__main__":
    unittest.main()
