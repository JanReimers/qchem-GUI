"""The one reader of a run report's SCF results (qviz/scfresults.py): no root `result`; the last in run sequence is the answer."""
import unittest

from qviz.scfresults import last_scf_result, scf_results


class SCFResults(unittest.TestCase):
    def test_every_scf_files_its_own_result_and_the_last_in_sequence_is_the_answer(self):
        first = {"converged": True, "iterations": 9, "Etot": -7.10}
        again = {"converged": True, "iterations": 5, "Etot": -7.11}
        record = {"si build@t": {"basis": {}},
                  "si@t": {"scf": {"result": first},                                        # the run's own SCF
                           "gridPilot": {"rounds": [{"round": 0}, {"round": 1, "scf": {"result": again}}]}}}
        self.assertEqual(scf_results(record), [first, again], "in run sequence, wherever each SCF ran")
        self.assertIs(last_scf_result(record), again, "the re-convergence came last: it is the answer")

    def test_a_reference_runs_scf_is_not_the_answer(self):
        ref = {"converged": True, "iterations": 3, "Etot": -7.0}
        own = {"converged": True, "iterations": 9, "Etot": -7.1}
        record = {"si@t": {"scf": {"result": own}},
                  "gridPilot reference (x + 2)@u": {"reference": {"by": "gridPilot", "parent": "si@t", "at": "gridPilot/rounds[0]"},
                                                    "scf": {"result": ref}}}
        self.assertEqual(scf_results(record), [own], "a run picks its references by the `reference` scope they hold")
        self.assertIs(last_scf_result(record), own)

    def test_a_record_saved_with_a_root_result_still_reads(self):
        res = {"converged": False, "iterations": 100}
        self.assertIs(last_scf_result({"h2o@t": {"result": res}}), res)

    def test_no_scf_no_result(self):
        self.assertIsNone(last_scf_result({"build@t": {"basis": {"result": {"not": "an scf"}}}}))
        self.assertEqual(scf_results(None), [])


if __name__ == "__main__":
    unittest.main()
