"""The basis-usage reader (qviz/basisusage.py): an SCF's scf.basisUsage joined to the build's basis.functions (lane B, main ff35c4564)."""
import unittest

from qviz import gridinfo
from qviz.basisusage import basis_usage, summary

LABELS = {"A1": [{"index": 0, "l": 0, "sites": [0], "elements": ["O"], "exponents": [5.0, 1.2]},
                 {"index": 1, "l": 1, "sites": [1], "elements": ["H"], "exponents": [0.3]}],
          "B2": "none"}
RECORD = {
    "h2o build@1": {"basis": {"nFunctions": 3, "functions": LABELS}, "hamiltonian": {}},
    "gridPilot reference@2": {"reference": {"by": "gridPilot", "parent": "h2o@3", "at": "gridPilot/rounds[0]"},
                              "scf": {"basisUsage": {"usage": [{"irrep": "A1↑", "index": 0, "pop": 9.0}]}}},
    "h2o@3": {"gridPilot": {"sizes": "xcMesh", "rounds": [{"scf": {"basisUsage": {"usage": [{"irrep": "A1↑", "index": 0, "pop": 7.0}]}}}]},
              "scf": {"basisUsage": {"usage": [{"irrep": "A1↑", "index": 0, "pop": 1.5}, {"irrep": "A1↓", "index": 1, "pop": 0.0004},
                                               {"irrep": "B2↑", "index": 0, "pop": 0.5}],
                                     "usageHistory": {"irreps": ["A1↑", "A1↓", "B2↑"], "every": 1, "iterations": [1, 2],
                                                      "pop": [[[1.0], [0.5], [0.5]], [[1.5], [0.0004], [0.5]]]}},
                      "result": {"converged": True}}},
}


class BasisUsage(unittest.TestCase):
    def test_the_last_scfs_usage_joins_the_builds_labels_by_spatial_block(self):
        u = basis_usage(RECORD)
        self.assertEqual(u.final, [1.5, 0.0004, 0.5], "the run's own last SCF, not its pilot's or its reference's")
        self.assertEqual((u.functions[0].l, u.functions[0].elements), (0, ["O"]), "A1↑ #0 reads the A1 labels")
        self.assertEqual(u.functions[1].elements, ["H"], "A1↓ #1 reads A1's second row")
        self.assertIsNone(u.functions[2].l, "a block the build could not name has no labels, but still a row")
        self.assertEqual(u.functions[0].label(), "A1↑ #0  O1 s α=1.2")
        self.assertEqual(u.iterations, [1, 2])
        self.assertEqual(u.history, [[1.0, 0.5, 0.5], [1.5, 0.0004, 0.5]], "each iteration's blocks flattened in row order")
        self.assertEqual(summary(u), "3 functions, 1 carry under 0.001 electrons in the last fill; history over 2 iteration(s)")

    def test_a_build_alone_has_no_usage(self):
        self.assertIsNone(basis_usage({"h2o build@1": RECORD["h2o build@1"]}))
        self.assertIn("no basis usage yet", summary(None))


class RunPicking(unittest.TestCase):
    def test_runs_are_picked_by_the_scopes_they_hold(self):
        self.assertEqual(gridinfo._runs(RECORD, True), [RECORD["h2o build@1"]], "a build holds no scf")
        self.assertEqual(gridinfo._runs(RECORD, False), [RECORD["h2o@3"]], "the SCF run; the reference run is skipped")

    def test_the_grid_pilot_under_its_one_name(self):
        self.assertEqual(gridinfo.grid_pilot(RECORD["h2o@3"])["sizes"], "xcMesh")
        self.assertEqual(gridinfo.grid_pilot({"rasterPilot": {"settled": True}}), {"settled": True}, "a record saved before B4")


class FitRows(unittest.TestCase):
    """A fit files its own facts inside its fitbasis row (lane B's B3, main ff35c4564): shapes copied from real runs at ff35c4564,
    with each term under its rule name and its `operator` (the term-name ruling D4, 2026-12-04)."""
    SI = {"si build@1": {"hamiltonian": {"Vee_Fit": {"operator": "Vee", "fitbasis": [{"role": "Hartree ρ fit", "name": "PlaneWaveFit", "nFunctions": 113,
                                                                   "densityFit": {"kind": "Uniform", "N": [8, 8, 8], "points": 512}}]},
                                         "Vxc_DFT": {"operator": "Vxc", "fitbasis": [{"role": "Vxc fit", "name": "PlaneWaveFit", "nFunctions": 113,
                                                                   "vxcFitGrid": {"kind": "Uniform", "N": [8, 8, 8], "points": 512}}]}}}}
    H2O = {"h2o build@1": {"hamiltonian": {"Vee_Exact": {"operator": "Vee", "coulombRoute": "exact four-centre J"}},
                           "seedHamiltonian": {"Vee_Fit_Dunlap": {"operator": "Vee", "fitbasis": [{"role": "Hartree ρ fit", "name": "A1_coul", "nFunctions": 42,
                                                                         "elements": [{"element": "O", "contractions": "7s 3p 3d"},
                                                                                      {"element": "H", "shells": "4s"}]}]}}}}

    def test_a_plane_wave_fit_reads_its_grid_from_its_row(self):
        self.assertIn("Hartree ρ fit: its plane waves sampled Uniform 8×8×8 = 512 points", gridinfo.coulomb_fit_details(self.SI))
        self.assertNotIn("Hartree ρ fit: projected by analytic 3-centre Coulomb integrals (no grid)", gridinfo.coulomb_fit_details(self.SI))
        self.assertIn("Vxc fit: Uniform 8×8×8 = 512 points", gridinfo.built(self.SI)[0])

    def test_a_molecules_exact_J_and_its_seeds_fit_with_elements(self):
        from qviz import basisinfo, molecules
        from qviz.spec import RunSpec
        d = molecules.preset_spec("Water (H2O)").to_dict(); d["physics"] |= {"theory": "DFT", "functional": "LDA"}
        self.assertEqual(basisinfo.fits(RunSpec.from_dict(d), self.H2O),
                         ["seed's Hartree ρ fit: A1_coul, 42 functions (O: 7s 3p 3d; H: 4s)", "Vee_Exact: exact four-centre J (no fit)"])

    def test_the_coulomb_term_is_found_by_its_operator_and_a_saved_record_by_its_old_key(self):
        h = self.H2O["h2o build@1"]["hamiltonian"]
        self.assertEqual(gridinfo.term_section(h, "Vee")[0], "Vee_Exact")
        self.assertEqual(gridinfo.term_section({"Hartree": {"coulombRoute": "exact four-centre J"}}, "Vee")[0], "Hartree",
                         "a record saved before D4 (no operator field) is still read")
        self.assertEqual(gridinfo.term_section({}, "Vee"), ("", {}))


if __name__ == "__main__":
    unittest.main()
