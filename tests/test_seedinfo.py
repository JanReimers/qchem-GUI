"""The density each SCF of a run started from, read from its record (doc/OpenWork.md, "The run report never files the SEED a run
took"): the seed it built, or the saved state it restored and how; a reference run's seeds are not the run's.

    .venv/bin/python -m unittest tests.test_seedinfo
"""
import unittest

from qviz import seedinfo

#: the contract's shape: a polarized ionic guess, a pilot's carried re-convergence, and a reference run that is skipped
RECORD = {
    "inline NiO@1": {
        "basis": {"nFunctions": 52},
        "seed": {"role": "Guess", "strategy": "IonicSAD", "polarized": True, "formalCharges": [2, -2, 2, -2], "siteSpins": [1, 1, -1, -1]},
        "pilot": {"seed": {"role": "WorkingDensity"}, "scf": {"result": {"converged": True}}},
        "scf": {"result": {"converged": True}},
    },
    "gridAudit reference 1": {"seed": {"role": "Guess", "strategy": "Uniform", "default": True}},
}


class SeedInfo(unittest.TestCase):
    def test_every_seed_in_run_sequence_without_the_reference_runs(self):
        self.assertEqual([s["role"] for s in seedinfo.seeds(RECORD)], ["Guess", "WorkingDensity"])

    def test_a_guess_names_its_strategy_charges_and_spins(self):
        self.assertEqual(seedinfo.lines(RECORD),
                         ["IonicSAD: charges +2 -2 +2 -2, spins +1 +1 -1 -1", "the density carried from the previous SCF"])

    def test_a_default_guess_says_so(self):
        self.assertEqual(seedinfo.line({"role": "Guess", "strategy": "CoreGuess", "default": True}), "CoreGuess (the default)")

    def test_a_restore_names_its_file_and_how(self):
        src = {"path": "/x/states/NaF.h5", "exact": False, "warm": ["Ecut 40 -> 60"], "maxDisplacement": 0.0, "electrons": 16.0}
        self.assertEqual(seedinfo.line({"role": "WorkingDensity", "restoredFrom": src}), "restored NaF.h5: a warm start (1 difference)")
        self.assertEqual(seedinfo.line({"role": "ExactResume", "restoredFrom": {**src, "exact": True, "warm": []}}),
                         "restored NaF.h5: an exact resume")

    def test_no_record_no_lines(self):
        self.assertEqual(seedinfo.lines(None), [])


if __name__ == "__main__":
    unittest.main()
