"""The Bands tab: it offers Compute only for a converged crystal whose back end gives bands, picks the cell's preset path, asks the app
(never computes on the GUI thread), and draws an answer with its corner ticks and the gap line.

    QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest tests.test_bandsview
"""
import os
import unittest
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets  # noqa: E402

from qviz.bandsview import BandsView, HARTREE_EV  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

A = 10.26
FCC = np.array([[0, A / 2, A / 2], [A / 2, 0, A / 2], [A / 2, A / 2, 0]])


STANDARD = {"corners": [[0, 0, 0], [0.5, 0, 0.5], [0.625, 0.25, 0.625], [0.375, 0.375, 0.75], [0, 0, 0]],
            "labels": ["Γ", "X", "U", "K", "Γ"], "breaks": [2], "source": "HPKOT cF2, Fd-3m (227)"}


def fake_run(lattice=FCC, bands=True, ready=True, standard=False):
    """What the tab reads off a workspace Run: its readiness, its structure and its Result's bands and band-path doors."""
    result = SimpleNamespace(bands=(lambda *a: None) if bands else None, structure=SimpleNamespace(lattice=lattice),
                             band_path=(lambda: STANDARD) if standard else None)
    return SimpleNamespace(is_ready=ready, result=result, summary="Si · solid2")   # Run.structure is a METHOD: the tab reads result.structure


class BandsTab(unittest.TestCase):
    def test_compute_is_offered_only_where_bands_exist(self):
        v = BandsView()
        self.assertFalse(v.go.isEnabled())
        v.set_run(fake_run(bands=False, lattice=None))
        self.assertFalse(v.go.isEnabled())
        self.assertIn("levels, not bands", v.note.text())
        v.set_run(fake_run(ready=False))
        self.assertFalse(v.go.isEnabled())
        v.set_run(fake_run())
        self.assertTrue(v.go.isEnabled())
        self.assertEqual(v.preset.currentData(), "fcc", "the cell's own family is picked")

    def test_compute_asks_the_app_with_the_preset_s_corners(self):
        v = BandsView()
        run = fake_run()
        v.set_run(run)
        asked = []
        v.compute_requested.connect(lambda *a: asked.append(a))
        v.points.setValue(3); v.nbands.setValue(6)
        v.go.click()
        self.assertEqual(len(asked), 1)
        r, corners, labels, points, nb, breaks = asked[0]
        self.assertIs(r, run)
        self.assertEqual(labels[:3], ["Γ", "X", "W"])
        self.assertEqual(corners[1], [0.5, 0.0, 0.5])
        self.assertEqual((points, nb, breaks), (3, 6, []))
        self.assertFalse(v.go.isEnabled(), "one computation at a time")

    def test_the_standard_path_is_picked_when_the_back_end_gives_one_and_its_jump_rides_along(self):
        v = BandsView()
        run = fake_run(standard=True)
        v.set_run(run)
        self.assertEqual(v.preset.currentData(), BandsView.STANDARD)
        asked = []
        v.compute_requested.connect(lambda *a: asked.append(a))
        v.go.click()
        _r, corners, labels, _p, _nb, breaks = asked[0]
        self.assertEqual(labels, STANDARD["labels"])
        self.assertEqual(breaks, [2])
        v2 = BandsView()
        v2.set_run(fake_run(standard=False))
        self.assertEqual(v2.preset.currentData(), "fcc", "no standard path: the family preset")

    def test_an_answer_draws_with_its_ticks_and_gap(self):
        v = BandsView()
        run = fake_run()
        v.set_run(run)
        up = np.array([[-0.2, 0.1], [-0.25, 0.15], [-0.3, 0.12]])
        edges = {"gapped": True, "vbm": -0.2, "cbm": 0.1, "e_fermi": -0.2}
        v.show_bands(run, {"k": np.zeros((3, 3)), "distance": np.array([0.0, 0.5, 1.0]), "up": up, "down": None,
                           "ticks": [(0, "Γ"), (2, "X")], "edges": (edges, edges)})
        self.assertTrue(v.go.isEnabled())
        self.assertIn(f"gap {0.3 * HARTREE_EV:.3f} eV", v.note.text())
        ticks = v.plot.getAxis("bottom")._tickLevels[0]
        self.assertEqual([lab for _, lab in ticks], ["Γ", "X"])
        v.show_error(fake_run(), "a stale run's answer")             # another run's answer is ignored
        self.assertIn("gap", v.note.text())
        v.show_error(run, "corner 1 is not a fraction")
        self.assertIn("Not drawn: corner 1", v.note.text())


if __name__ == "__main__":
    unittest.main()
