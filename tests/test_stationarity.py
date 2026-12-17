"""Energy convergence vs stationarity (qviz.stationarity): what a run's gates certify, read from the code's own report.

    .venv/bin/python -m unittest tests.test_stationarity
"""
import math
import unittest
from types import SimpleNamespace

from qviz import stationarity
from qviz.data import SCFCell, SCFRow


def run(converged=True, gates=None, rows=(), pilot=None, legacy=False):
    """A run's record as the library files it: the SCF's own result, and the run's scfTotal (pilotIterations: the pilot's share).
    `legacy`: a record saved before scfTotal, the pilot's share on the last result."""
    res = {"converged": converged, "iterations": 9}
    if gates is not None: res["gates"] = gates
    run = {"scf": {"result": res}}
    if legacy:
        if pilot: res["pilotIterations"] = pilot
    else:
        run["scfTotal"] = {"converged": converged, "iterations": 9 + (pilot or 0)} | ({"pilotIterations": pilot} if pilot else {})
    return SimpleNamespace(converged=converged, record={"H2O": run}, scf=list(rows))


def gate(name, threshold, last, met):
    return {"name": name, "threshold": threshold, "last": last, "met": met}


class Certifies(unittest.TestCase):
    def test_the_defaults_certify_a_stationary_density(self):
        text, eo = stationarity.certifies({"gate_fd": 1e-5, "gate_drho": 1e-4, "gate_de": "off", "gate_dfd": "off"})
        self.assertFalse(eo); self.assertIn("[F,D] < 1e-5 and Δρ < 1e-4", text); self.assertIn("forces", text)

    def test_energy_alone_certifies_the_energy_only(self):
        text, eo = stationarity.certifies({"gate_fd": "off", "gate_drho": "off", "gate_de": 1e-8, "gate_dfd": "off"})
        self.assertTrue(eo); self.assertTrue(text.startswith("the ENERGY to 1e-8 only"), text)

    def test_every_gate_off_certifies_nothing(self):
        self.assertTrue(stationarity.certifies({"gate_fd": "off", "gate_drho": "off", "gate_de": "off"})[1])


class Verdict(unittest.TestCase):
    def test_the_report_says_stationary(self):
        v = stationarity.verdict(run(gates=[gate("[F,D]", 1e-5, 4e-6, True), gate("Δρ", 1e-4, 2e-6, True),
                                            gate("ΔE/E", None, 1e-10, None)]))
        self.assertEqual(v, ("Stationary: [F,D] 4e-6 < 1e-5, Δρ 2e-6 < 1e-4", False))

    def test_the_report_says_energy_only_with_its_last_fd(self):
        v = stationarity.verdict(run(gates=[gate("[F,D]", None, 3e-3, None), gate("Δρ", None, 1e-5, None),
                                            gate("ΔE/E", 1e-9, 5e-11, True)]))
        self.assertEqual(v, ("Converged on energy only: last [F,D] = 3e-3 (not gated)", True))

    def test_a_pilot_says_its_grids_were_chosen_on_the_energy(self):
        v = stationarity.verdict(run(gates=[gate("[F,D]", 1e-5, 4e-6, True)], pilot=6))
        self.assertTrue(v[0].endswith("its grids were chosen on |dE| alone"), v[0])
        v = stationarity.verdict(run(gates=[gate("[F,D]", 1e-5, 4e-6, True)], pilot=6, legacy=True))
        self.assertTrue(v[0].endswith("its grids were chosen on |dE| alone"), "a record saved before scfTotal: " + v[0])
        v = stationarity.verdict(run(gates=[gate("[F,D]", 1e-5, 4e-6, True)]))
        self.assertFalse(v[0].endswith("alone"), v[0])

    def test_without_the_report_write_the_last_rows_cells_answer(self):
        rows = [SCFRow(7, -76.0, (SCFCell("Etotal", -76.0), SCFCell("[F,D]", 2.5e-3, "log"),
                                  SCFCell("ΔE/E", 1e-11, "log", tolerance=1e-9), SCFCell("Δρ", 1e-5, "log")))]
        self.assertEqual(stationarity.verdict(run(rows=rows)), ("Converged on energy only: last [F,D] = 2.5e-3 (not gated)", True))
        rows = [SCFRow(7, -76.0, (SCFCell("[F,D]", 2e-6, "log", tolerance=1e-5), SCFCell("ΔE/E", math.nan, "log")))]
        self.assertEqual(stationarity.verdict(run(rows=rows)), ("Stationary: [F,D] 2e-6 < 1e-5", False))

    def test_no_claim_for_an_unconverged_run_or_a_code_without_gates(self):
        self.assertIsNone(stationarity.verdict(run(converged=False, gates=[gate("[F,D]", None, 1e-2, None)])))
        other = [SCFRow(3, -10.0, (SCFCell("Convergence", 1e-7, "log"),))]   # CP2K's own column: no claim
        self.assertIsNone(stationarity.verdict(run(rows=other)))
        self.assertIsNone(stationarity.verdict(None))


if __name__ == "__main__":
    unittest.main()
