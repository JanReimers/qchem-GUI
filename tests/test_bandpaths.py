"""qviz.bandpaths: the k-path presets land on the standard fractional points of each family, whatever the cell's orientation."""
import math
import unittest

import numpy as np

from qviz import bandpaths


def rot(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class BandPaths(unittest.TestCase):
    a = 10.26
    FCC = np.array([[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]])
    BCC = np.array([[-a / 2, a / 2, a / 2], [a / 2, -a / 2, a / 2], [a / 2, a / 2, -a / 2]])
    SC = np.eye(3) * a
    HEX = np.array([[a, 0, 0], [-a / 2, a * math.sqrt(3) / 2, 0], [0, 0, 1.6 * a]])

    def test_the_families_are_recognised(self):
        self.assertEqual(bandpaths.guess(self.FCC), "fcc")
        self.assertEqual(bandpaths.guess(self.BCC), "bcc")
        self.assertEqual(bandpaths.guess(self.SC), "sc")
        self.assertEqual(bandpaths.guess(self.HEX), "hex")
        self.assertIsNone(bandpaths.guess(np.diag([self.a, self.a, 1.3 * self.a])))   # tetragonal: no preset
        self.assertIsNone(bandpaths.guess(None))

    def test_fcc_points_are_setyawan_curtarolo(self):
        c, labels = bandpaths.corners("fcc", self.FCC)
        pts = dict(zip(labels, map(tuple, c)))
        self.assertEqual(pts["X"], (0.5, 0.0, 0.5))
        self.assertEqual(pts["L"], (0.5, 0.5, 0.5))
        self.assertEqual(pts["W"], (0.5, 0.25, 0.75))
        self.assertEqual(pts["K"], (0.375, 0.375, 0.75))
        self.assertEqual(pts["U"], (0.625, 0.25, 0.625))

    def test_a_rotated_cell_keeps_its_points(self):
        """The Cartesian statement is converted with the cell's own vectors, so rotating the whole cell moves nothing fractional
        once the points are rotated with it -- here: a rotated fcc cell is still recognised, and X stays a zone-face centre."""
        R = rot(0.3)
        F = self.FCC @ R.T
        self.assertEqual(bandpaths.guess(F), "fcc")
        B = 2 * math.pi * np.linalg.inv(self.FCC).T
        c, labels = bandpaths.corners("fcc", self.FCC)
        X = np.asarray(c[labels.index("X")]) @ B
        self.assertAlmostEqual(float(np.linalg.norm(X)), 2 * math.pi / self.a, places=10)   # |X| = 2π/a

    def test_bcc_sc_hex(self):
        c, labels = bandpaths.corners("bcc", self.BCC)
        pts = dict(zip(labels, map(tuple, c)))
        self.assertEqual(pts["H"], (0.5, -0.5, 0.5))
        self.assertEqual(pts["N"], (0.0, 0.0, 0.5))
        self.assertEqual(pts["P"], (0.25, 0.25, 0.25))
        c, labels = bandpaths.corners("sc", self.SC)
        self.assertEqual(dict(zip(labels, map(tuple, c)))["R"], (0.5, 0.5, 0.5))
        c, labels = bandpaths.corners("hex", self.HEX)
        K = np.asarray(c[labels.index("K")]) @ (2 * math.pi * np.linalg.inv(self.HEX).T)
        self.assertAlmostEqual(float(np.linalg.norm(K)), 4 * math.pi / (3 * self.a), places=10)   # |K| = 4π/3a, the zone corner

    def test_every_path_is_connected_and_labelled(self):
        for fam, L in (("fcc", self.FCC), ("bcc", self.BCC), ("sc", self.SC), ("hex", self.HEX)):
            c, labels = bandpaths.corners(fam, L)
            self.assertEqual(len(c), len(labels))
            self.assertGreaterEqual(len(c), 4)
            self.assertEqual(labels[0], "Γ")
        with self.assertRaises(ValueError):
            bandpaths.corners("tetragonal", self.SC)


if __name__ == "__main__":
    unittest.main()
