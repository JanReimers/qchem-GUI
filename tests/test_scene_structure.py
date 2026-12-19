"""Which nucleus is which, and the crystal's cell (user 2026-11-12; qchem-GUI OpenWork "GUI 3D view: which nucleus is which"):
`scene.add_structure(..., by_element=True)` colours every atom by its element -- the small grey markers drawn under a field too -- and
adds a legend naming each element once; `scene.add_cell_edges` draws a crystal's unit cell (12 edges on the lattice ROWS from the
origin) and nothing for a molecule.  The app shows each behind its own switch, the cell switch only for a crystal.

Real PyVista, off screen (no window).  Skipped where VTK cannot render off screen.
"""
import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


def _rocksalt_nio():
    from qviz.data import Structure
    a = 7.89                                    # bohr; the fcc a/2 rows, two atoms
    L = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    return Structure(symbols=["Ni", "O"], positions=np.array([[0.0, 0.0, 0.0], 0.5 * L.sum(axis=0)]),
                     numbers=np.array([28, 8]), lattice=L)


def _water():
    from qviz.data import Structure
    return Structure(symbols=["O", "H", "H"], positions=np.array([[0.0, 0.0, 0.0], [1.43, 1.11, 0.0], [-1.43, 1.11, 0.0]]),
                     numbers=np.array([8, 1, 1]))


def _plotter():
    import pyvista as pv
    try:
        return pv.Plotter(off_screen=True)
    except Exception as e:                       # pragma: no cover -- a box with no off-screen VTK
        raise unittest.SkipTest(f"no off-screen VTK: {e}")


def _sphere_colours(p):
    return [tuple(np.round(a.prop.color.float_rgb, 3)) for n, a in p.actors.items() if n.startswith("atom_")]


class CellEdges(unittest.TestCase):
    def test_the_cell_is_the_twelve_edges_on_the_lattice_rows_from_the_origin(self):
        from qviz import scene
        s = _rocksalt_nio()
        e = scene.cell_edges(s.lattice)
        self.assertEqual(e.n_points, 8)
        self.assertEqual(e.n_lines, 12)
        far = s.lattice.sum(axis=0)
        self.assertTrue(any(np.allclose(q, far) for q in e.points), "the corner a + b + c")
        self.assertTrue(any(np.allclose(q, 0.0) for q in e.points), "the origin, where the atoms and the field box start")
        lengths = sorted(np.linalg.norm(e.points[j] - e.points[i]) for i, j in e.lines.reshape(-1, 3)[:, 1:])
        np.testing.assert_allclose(lengths, sorted(np.repeat(np.linalg.norm(s.lattice, axis=1), 4)))

    def test_a_crystal_draws_its_cell_and_a_molecule_draws_none(self):
        from qviz import scene
        p = _plotter(); scene.add_cell_edges(p, _rocksalt_nio())
        self.assertIn("cell_edges", p.actors)
        q = _plotter(); scene.add_cell_edges(q, _water())
        self.assertNotIn("cell_edges", q.actors)


class ByElement(unittest.TestCase):
    def test_under_a_field_the_markers_are_grey_unless_coloured_by_element(self):
        from qviz import scene
        import matplotlib.colors as mc
        s = _rocksalt_nio()
        p = _plotter(); scene.add_structure(p, s, nuclei=True)
        self.assertEqual(set(_sphere_colours(p)), {tuple(np.round(mc.to_rgb(scene._NUCLEUS_COLOUR), 3))})
        self.assertIsNone(p.legend)
        q = _plotter(); scene.add_structure(q, s, nuclei=True, by_element=True)
        want = {tuple(np.round(mc.to_rgb(scene.element_colour(x)), 3)) for x in ("Ni", "O")}
        self.assertEqual(set(_sphere_colours(q)), want)
        self.assertIsNotNone(q.legend)

    def test_the_legend_names_each_element_once_in_the_structure_s_order(self):
        from qviz import scene
        p = _plotter(); scene.add_structure(p, _water(), by_element=True)
        legend = p.legend
        self.assertEqual([legend.GetEntryString(i) for i in range(legend.GetNumberOfEntries())], ["O", "H"])

    def test_every_element_of_the_shipped_materials_has_its_own_colour(self):
        from qviz import scene
        for sym in ("Ni", "Mn", "Co", "F", "Ti", "Al", "Fe", "Zn", "Cu", "S"):
            self.assertNotEqual(scene.element_colour(sym), scene._DEFAULT[0], sym)


if __name__ == "__main__":
    unittest.main()
