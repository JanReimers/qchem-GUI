"""The 3D view while a field is being sampled (user 2026-11-12: a crystal's 80³ sample left the pane showing bare atoms with dead
controls -- "The wires just appeared"): the atoms show under a "sampling …" overlay that counts the seconds, the controls that only
SHAPE a field are greyed, a refresh while it runs (a slider drag) does not queue a second sample, and when the field lands the overlay
goes, the controls wake and the status bar says how long it took.

The 3D widget is stubbed (VTK needs a display); everything else is the real MainWindow on the Fake back end.
"""
import os
import sys
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class WhileAFieldIsSampled(unittest.TestCase):
    def test_overlay_greyed_controls_one_sample_then_the_field(self):
        from PySide6 import QtWidgets
        import app_desktop as A
        from qviz import molecules
        from qviz.backends import BackendRegistry, FakeBackend
        from qviz.workspace import Workspace

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        texts = []

        def plotter(*_a, **_k):
            p = mock.MagicMock()
            p.interactor = QtWidgets.QWidget()
            p.add_text.side_effect = lambda t, **kw: texts.append(t) if kw.get("name") == "sampling" else None
            return p

        def settle(w, limit=20.0):
            t0 = time.time()
            while w._sampling and time.time() - t0 < limit:
                app.processEvents(); time.sleep(0.02)
            app.processEvents()

        with mock.patch.object(A, "QtInteractor", plotter), mock.patch.object(A.scene, "style", lambda *a, **k: None):
            w = A.MainWindow()
            w._set_workspace(Workspace("t", registry=BackendRegistry([FakeBackend()])))
            run = w.ws.add_run(molecules.preset_spec(next(iter(molecules.MOLECULES))))
            w.ws.select(run); w.field_box.setCurrentText("Electron density")
            settle(w)                                    # the first (fast) sample lands; now make the next one slow
            w._fld_cache.clear(); run._cache.clear(); texts.clear()
            calls, fast = [], run.density

            def slow(n=64, pad=5.0):
                calls.append(n); time.sleep(1.5); return fast(n, pad)
            run.density = slow

            w._refresh_3d(); w.iso.setValue(w.iso.value() + 5); w._refresh_3d()
            self.assertEqual(len(w._sampling), 1, "one sample in flight, however often the view refreshes")
            self.assertIsNotNone(w._sampling_key, "the view is waiting for its field")
            self.assertFalse(w.iso.isEnabled(), "the iso slider shapes a field there is not yet")
            self.assertFalse(w.rep_box.isEnabled())
            self.assertTrue(w.field_box.isEnabled(), "the field can still be changed")
            self.assertTrue(texts and texts[0].startswith("sampling the electron density"), texts)

            settle(w)
            self.assertEqual(len(calls), 1, "the refreshes during the sample did not queue another")
            self.assertIsNone(w._sampling_key)
            self.assertTrue(w.iso.isEnabled() and w.rep_box.isEnabled(), "the controls wake with the field")
            self.assertIn("sampled in", w.statusBar().currentMessage())
            self.assertGreaterEqual(len(texts), 2, "the overlay counted the seconds")


if __name__ == "__main__":
    unittest.main()
