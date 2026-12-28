"""The Setup panel is a VIEW of the shared SpecDraft, beside the Agent dock (offscreen): one spec, one undo stack, one
refusal path; a run's spec shows read-only; the Spec tab is the same draft as JSON; the Codes tab each code's translation.

    .venv/bin/python -m unittest tests.test_setup_panel
"""
import os as _os, tempfile as _tempfile
_os.environ.setdefault("QCHEM_GUI_STATES", _tempfile.mkdtemp(prefix="qchem-gui-states-"))   # saved SCF states: never ~
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtWidgets                             # noqa: E402

from qviz import molecules                                        # noqa: E402
from qviz.agent.client import OfflinePlanner                      # noqa: E402
from qviz.agent.panel import AgentPanel                           # noqa: E402
from qviz.agent.session import AgentSession                       # noqa: E402
from qviz.agent.tools import Toolset                              # noqa: E402
from qviz.backends import FakeBackend                             # noqa: E402
from qviz.backends.base import BackendRegistry                    # noqa: E402
from qviz.draft import SpecDraft                                  # noqa: E402
from qviz import setup_panel                                      # noqa: E402
from qviz.backends.solid2 import gate_defaults                    # noqa: E402
from qviz.setup_panel import SetupPanel                          # noqa: E402
from qviz.workspace import Workspace                             # noqa: E402
import tempfile as _bse_tmp; from qviz import bse as _bse; _bse.BASES_DIR = _bse_tmp.mkdtemp(prefix="qchem-gui-bases-")   # never ~/.solid2/bases

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class OneDraftTwoViews(unittest.TestCase):
    def setUp(self):
        reg = BackendRegistry([FakeBackend()])
        self.draft = SpecDraft(molecules.preset_spec("Water (H2O)"))
        self.reg = reg
        self.insp = SetupPanel(self.draft, reg)
        self.agent = AgentPanel(AgentSession(OfflinePlanner(), Toolset(self.draft, reg)), self.draft)
        self.asked = []
        self.insp.run_requested.connect(lambda spec, names: self.asked.append((spec, names)))

    def say(self, line):
        self.agent.entry.setText(line)
        self.agent._send()

    def test_an_agent_edit_shows_in_the_setup_and_a_setup_edit_in_the_agents_draft(self):
        self.say("molecule F2")
        self.assertEqual(self.insp.structure_box.currentText(), "Fluorine (F2)")
        self.assertTrue(self.insp.pp_check.isChecked())
        self.assertEqual(self.insp.method_box.currentText(), "LDA")
        self.insp.basis_box.setCurrentText("sipp_sr"); self.insp.basis_box.activated.emit(0)
        self.assertEqual(self.draft.spec.accuracy.representation["basis"], "sipp_sr")
        self.assertIn('"sipp_sr"', self.insp.spec_view.toPlainText(), "the Spec tab is the same draft")
        self.assertEqual([e.author for e in self.draft.history], ["agent", "user"])

    def test_a_refused_setup_edit_leaves_the_draft_and_the_widgets_as_they_were(self):
        before = self.draft.spec
        self.insp.mult_spin.setValue(2)                         # wrong parity for water
        self.assertIs(self.draft.spec, before)
        self.assertEqual(self.insp.mult_spin.value(), 0, "the widget re-renders from the draft")
        self.assertIn("parity", self.insp.reason.text())

    def test_the_alpha_rows_show_for_linear_mixing_only(self):
        self.say("molecule F2")
        form, rows = self.insp._scf_form, (self.insp.alpha, self.insp.alpha_max)
        self.assertTrue(all(form.isRowVisible(b) for b in rows), "a molecule's Auto mixer is linear")
        self.insp.alpha_max.setValue(0.3); self.insp.alpha_max.editingFinished.emit()
        self.assertEqual(self.draft.spec.accuracy.scf["mixing_alpha_max"], 0.3)
        self.assertEqual(self.insp.mix_box.itemText(0), "Auto: Linear", "Auto says what it resolves to")
        k = self.insp.mix_box.findText("Kerker"); self.insp.mix_box.setCurrentIndex(k); self.insp.mix_box.activated.emit(k)
        self.assertTrue(form.isRowVisible(self.insp.alpha), "Kerker mixes at α start")
        self.assertFalse(form.isRowVisible(self.insp.alpha_max), "the adaptive bounds are linear mixing's only")
        self.assertTrue(form.isRowVisible(self.insp.kerker_g0), "Kerker reads its G0")

    def test_a_new_draft_states_alpha_0_2_and_names_its_seed_and_gaussians(self):
        self.say("molecule F2")
        s = self.draft.spec
        self.assertEqual(s.accuracy.scf["mixing_alpha"], 0.2, "the user's default linear start")
        self.assertAlmostEqual(self.insp.alpha.value(), 0.2)
        self.assertTrue(self.insp.seed_box.itemText(0).startswith("Auto: SAD"), "a valence (LDA + PP) preset seeds from SAD")
        self.assertTrue(self.insp.seed_box.isEnabled(), "the seed is structure-neutral: a molecule states it too")
        self.assertTrue(self.insp.angular_box.isEnabled())
        self.assertEqual(self.insp.seed_box.count(), 1 + 4, "Auto, then every seed the library offers")
        self.assertEqual(self.insp.angular_box.currentText(), "Cartesian")

    def test_a_pseudopotential_run_names_the_functional_its_pps_were_fitted_with(self):
        from qviz.backends.solid2 import _import_qchem_py
        qc, why = _import_qchem_py()
        if qc is None:
            self.skipTest(why)
        panel = SetupPanel(self.draft, BackendRegistry([FakeBackend()]), qc=qc)
        self.say("molecule F2")                                 # a valence preset: LDA + GTH pseudopotentials
        self.assertEqual(panel.pp_fitted.text(), "GTH PPs (gth-lda-valence) fitted with PADE (libxc 20)")
        # the library's check (Hamiltonian::PPFunctionalChecks): LDA = Dirac + VWN5 {1, 7} is not the PPs' PADE {20} -- warned, and fixed in one click
        form = panel._hform
        self.assertTrue(form.isRowVisible(panel.pp_mismatch) and form.isRowVisible(panel.pp_match_btn))
        self.assertIn("libxc 1 7", panel.pp_mismatch.text())
        self.assertEqual(panel.pp_match_btn.text(), "Use PADE, the pseudopotentials' functional")
        panel.pp_match_btn.click()
        self.assertEqual((self.draft.spec.physics.theory, self.draft.spec.physics.functional), ("DFT", "PADE"))
        self.assertFalse(form.isRowVisible(panel.pp_mismatch) or form.isRowVisible(panel.pp_match_btn), "PADE matches the fit")

    def test_one_undo_stack(self):
        self.say("set accuracy.epsilon_Ha_per_atom=1e-6")
        self.insp.sym_check.click()
        self.insp.undo_btn.click()                              # the user's symmetry edit
        self.assertTrue(self.insp.sym_check.isChecked())
        self.say("undo")                                        # the agent's ε edit
        self.assertEqual(self.draft.spec.accuracy.epsilon_Ha_per_atom, 1e-5)

    def test_add_asks_for_the_draft_and_a_crystal_draft_greys_the_molecular_controls(self):
        self.insp.add_btn.click()
        self.assertEqual(self.asked, [(self.draft.spec, ["Fake"])])
        self.say("set structure.kind=crystal")                 # refused: a crystal needs a lattice
        self.assertEqual(self.draft.spec.structure.kind, "molecule")
        Toolset(self.draft, BackendRegistry([FakeBackend()])).call(
            "build_structure", {"kind": "crystal", "prototype": "rocksalt", "elements": ["Na", "F"], "a_bohr": 8.73})
        self.assertFalse(self.insp.method_box.isEnabled())
        self.assertTrue(self.insp.structure_box.currentText().startswith("draft:"))

    def test_the_spec_tab_applies_through_the_draft_and_refuses_in_the_panel(self):
        text = self.insp.spec_view.toPlainText().replace('"epsilon_Ha_per_atom": 1e-05', '"epsilon_Ha_per_atom": 1e-07')
        self.insp.spec_view.setPlainText(text); self.insp.apply_btn.click()
        self.assertEqual(self.draft.spec.accuracy.epsilon_Ha_per_atom, 1e-7)
        self.assertEqual(self.insp.eps_box.currentText(), "1e-7")
        self.insp.spec_view.setPlainText("{not json"); self.insp.apply_btn.click()
        self.assertIn("not applied", self.insp.reason.text())

    def test_a_run_shows_read_only_and_copies_to_a_new_draft(self):
        ws = Workspace("t", registry=self.reg)
        run = ws.add_run(molecules.preset_spec("Oxygen (O2, triplet)"), backend="Fake", compute=False)
        self.insp.show_run(run)
        self.assertFalse(self.insp.method_box.isEnabled(), "a run's spec is not editable")
        self.assertFalse(self.insp._foot.isVisibleTo(self.insp), "no ▶ Run while viewing a run")
        self.assertTrue(self.insp.spec_view.isReadOnly())
        self.assertEqual(self.insp.mult_spin.value(), 3, "the run's spec, not the draft's")
        self.assertEqual(self.draft.spec.label, "Water", "viewing changes nothing")
        self.insp.copy_btn.click()
        self.assertIsNone(self.insp.viewing_run)
        self.assertEqual(self.draft.spec, run.spec)
        self.assertTrue(self.insp.method_box.isEnabled())

    def test_new_draft_starts_fresh_from_a_preset_even_while_a_run_is_shown(self):
        ws = Workspace("t", registry=self.reg)
        run = ws.add_run(molecules.preset_spec("Oxygen (O2, triplet)"), backend="Fake", compute=False)
        self.insp.show_run(run)
        self.insp._fill_new_menu()
        mol = next(a.menu() for a in self.insp.new_menu.actions() if a.text() == "Molecule")
        next(a for a in mol.actions() if a.text() == "Methane (CH4)").trigger()
        self.assertIsNone(self.insp.viewing_run, "the new draft is shown, editable")
        self.assertEqual(self.draft.spec, molecules.preset_spec("Methane (CH4)"), "the preset's default settings")
        self.assertTrue(self.insp.method_box.isEnabled())
        self.assertEqual(self.draft.history[-1].rationale, "new draft: preset Methane (CH4)")

    def test_the_codes_tab_shows_each_ticked_code_s_translation(self):
        self.assertEqual([self.insp.codes.horizontalHeaderItem(j).text() for j in range(self.insp.codes.columnCount())], ["Fake"])
        self.assertEqual(self.insp.code_pick.currentText(), "Fake")
        self.assertTrue(self.insp.native.toPlainText())

    def test_the_structure_tab_lists_the_sites_and_says_detection_needs_the_extension(self):
        self.assertEqual(self.insp.sites.rowCount(), 3)
        self.assertIn("qchem_py", self.insp.sym_detected.text(), "no extension handed in: the readout says so")


class CrystalBasis(unittest.TestCase):
    """A picked crystal states no basis (the orbital basis is user selected): the Basis box offers the periodic bases that
    cover its elements, and picking one unlocks Build and SOLID² -- the way out of item 26 (2026-11-11)."""

    def test_a_crystal_picks_a_periodic_basis_covering_its_elements_and_build_says_why_until_then(self):
        from qviz.backends.solid2 import Solid2Backend
        from qviz.spec import RunSpec
        nio = RunSpec.from_dict({"label": "NiO", "structure": {"kind": "crystal",
                                 "lattice_bohr": [[0, 3.94, 3.94], [3.94, 0, 3.94], [3.94, 3.94, 0]],
                                 "sites": [{"element": "Ni", "frac": [0, 0, 0]}, {"element": "O", "frac": [0.5, 0.5, 0.5]}]},
                                 "physics": {"theory": "DFT", "functional": "LDA", "core": "pseudopotential"},
                                 "accuracy": {"kmesh": [1, 1, 1]}}).validate()
        draft = SpecDraft(nio)
        be = Solid2Backend()
        if be._qc is None or not hasattr(be._qc, "basis_offers"):
            self.skipTest("qchem_py with basis_offers not built (QCHEM_BUILD): the crystal menu is the library's")
        panel = SetupPanel(draft, BackendRegistry([FakeBackend(), be]), qc=be._qc)
        box = panel.basis_box
        self.assertTrue(box.isEnabled())
        items = [box.itemText(i) for i in range(box.count())]
        self.assertEqual(items[0], "— choose a basis —")
        self.assertIn("valence_lowq_va", items)
        enabled = lambda name: box.model().item(items.index(name)).isEnabled()
        tip = lambda name: box.model().item(items.index(name)).toolTip()
        self.assertTrue(enabled("valence_lowq_va"))
        self.assertFalse(enabled("dzvp"), "an all-electron file is listed greyed, never dropped")
        self.assertIn("all-electron", tip("dzvp"))
        self.assertFalse(enabled("sipp_sr"))
        self.assertIn("has no block for Ni", tip("sipp_sr"), "sipp_sr covers Si and O, not Ni")
        self.assertFalse(enabled("plane waves"), "the crystal deck the GUI writes names a Gaussian file")
        self.assertFalse(panel.method_box.isEnabled())
        self.assertIn("periodic facade", panel.method_box.toolTip(), "a disabled control says why")
        if be.why_no_build(nio) != "Orbital basis must be user selected":
            self.skipTest(be.why_no_build(nio))       # SOLID² not built here
        self.assertFalse(panel.build_btn.isEnabled())
        self.assertIn("Orbital basis must be user selected", panel.build_why.text(), "the reason in plain sight, not a tooltip")
        box.setCurrentIndex(items.index("valence_lowq_va")); box.activated.emit(0)
        self.assertEqual(draft.spec.accuracy.representation, {"basis": "valence_lowq_va"})
        self.assertTrue(panel.build_btn.isEnabled())
        self.assertFalse(panel.build_why.isVisibleTo(panel))
        self.assertTrue(panel.be_checks["SOLID²"].isEnabled())
        box = panel.trim_box                           # the vet-stage trim presets, through the deck
        self.assertEqual([box.itemText(i).split()[0] for i in range(box.count())], ["off", "light", "medium", "ruthless"])
        box.setCurrentIndex(3); box.activated.emit(3)
        deck = draft.spec.accuracy.representation["solid2"]["deck"]
        self.assertEqual((deck["basis"], deck["orthoTol"]), ({"autoTrim": True}, 1e-4))
        self.assertNotIn("solid", deck, "orthoTol is a top-level key (deck schema 2)")
        from qviz.backends import solid2_deck
        self.assertTrue(solid2_deck.to_deck(draft.spec)["basis"]["autoTrim"])
        self.assertEqual(box.currentText(), "ruthless (orthoTol 0.0001)", "the box shows the draft's preset")
        box.setCurrentIndex(0); box.activated.emit(0)
        self.assertFalse(solid2_deck.to_deck(draft.spec)["basis"].get("autoTrim"), "unticked: no trim stated")


class DetectedSymmetry(unittest.TestCase):
    def test_the_library_detects_and_the_classes_are_named(self):
        from qviz.backends.solid2 import _import_qchem_py
        from qviz.symmetry import detected
        qc, why = _import_qchem_py()
        if qc is None:
            self.skipTest(why)
        self.assertIn("C2v", detected(molecules.preset_spec("Water (H2O)"), qc)[0])
        from qviz.spec import molecule
        self.assertIn("O(3)", detected(molecule("Ne", [10], [0.0, 0.0, 0.0]), qc)[0])
        from tests.test_solid2_deck import SI, crystal, mno_plus_u
        si = detected(crystal("Si", *SI, accuracy={"representation": {"basis": "sipp_sr"}}), qc)
        self.assertEqual(si, ["space group: 48 operations, class m-3m (Oh), non-symmorphic"])
        mno = detected(mno_plus_u(), qc)
        self.assertEqual(len(mno), 2, "the AFM moments are seen")
        self.assertIn("class -3m (D3d)", mno[1])



class BasisDetails(unittest.TestCase):
    def test_the_shells_per_element_are_the_library_s_and_add_up_to_its_function_count(self):
        from qviz import basisinfo, gridinfo
        from qviz.backends.solid2 import Solid2Backend, _import_qchem_py
        from qviz.spec import Accuracy, molecule
        qc, why = _import_qchem_py()
        if qc is None:
            self.skipTest(why)
        w = molecule("water", [8, 1, 1], [0, 0, 0, 0, 1.431, 1.107, 0, -1.431, 1.107],
                     accuracy=Accuracy(representation={"basis": "dzvp"}))
        self.assertEqual(basisinfo.element_rows(w), [], "before a Build the GUI reads no basis file of its own")
        self.assertIn("Build (or Run) shows the shells per element", basisinfo.summary(w)[0])
        be = Solid2Backend()
        record = be.build(be.translate(w))
        rows = basisinfo.element_rows(w, record)
        self.assertEqual(rows, [("O", 1, "3s 2p 1d", 15), ("H", 2, "2s", 2)], "basis.elements, as the library read dzvp.bsd")
        total = sum(b["nFunctions"] for b in gridinfo._section(record, "basis").get("perIrrep") or [])
        self.assertEqual(sum(n * f for _, n, _, f in rows), total, "the rows add up to the library's per-irrep count")

    def test_a_crystal_s_shells_are_the_library_s_rows_too_never_a_parse_of_its_bsd(self):
        """A crystal's Build files basis.elements (qchem f9903af40, both basis paths): the tab reads those rows, as a molecule's,
        and has nothing before a Build (its .bsd parse, Cartesian counts of the UNTRIMMED basis, is gone)."""
        from qviz import basisinfo, gridinfo
        from qviz.backends.solid2 import Solid2Backend, _import_qchem_py
        from tests.test_solid2_deck import SI, crystal
        qc, why = _import_qchem_py()
        if qc is None:
            self.skipTest(why)
        si = crystal("Si", *SI, accuracy={"representation": {"basis": "sipp_sr"}})
        self.assertEqual(basisinfo.element_rows(si), [], "before a Build the GUI reads no basis file of its own")
        self.assertIn("Build (or Run) shows the shells per element", basisinfo.summary(si)[0])
        be = Solid2Backend()
        record = be.build(be.translate(si))
        rows = basisinfo.element_rows(si, record)
        self.assertEqual(rows, [("Si", 2, "3s 3p", 12)], "basis.elements, as the library built sipp_sr (spherical p: 3 per shell)")
        self.assertEqual(sum(n * f for _, n, _, f in rows), gridinfo._section(record, "basis")["nFunctions"],
                         "the rows add up to the library's function count per cell")


class ScfKnobs(unittest.TestCase):
    def setUp(self):
        from qviz.backends.solid2 import Solid2Backend
        self.be = Solid2Backend()
        self.draft = SpecDraft(molecules.preset_spec("Water (H2O)"))
        self.panel = SetupPanel(self.draft, BackendRegistry([FakeBackend(), self.be]), qc=self.be._qc)
        self.gate_defaults = gate_defaults(self.be._qc)           # the library's own; None without the extension

    def test_diis_and_mom_knobs_reach_the_facade_s_arguments(self):
        p = self.panel
        p.acc_box.setCurrentText("Ladder"); p.acc_box.activated.emit(0)
        self.assertFalse(p.ladder_info.isHidden(), "the Ladder says what it does")
        p.diis_depth.setValue(8); p.diis_depth.editingFinished.emit()
        p.diis_sv.setCurrentText("1e-7"); p.diis_sv.activated.emit(0)
        p.mom_check.setChecked(True)
        self.assertFalse(p.mom_start.isHidden())
        p.mom_start.setValue(5); p.mom_start.editingFinished.emit()
        scf = self.draft.spec.accuracy.scf
        self.assertEqual((scf["diis_depth"], scf["diis_sv_tol"], scf["mom"], scf["mom_start"]), (8, 1e-7, True, 5))
        n = self.be.translate(self.draft.spec).native
        self.assertEqual((n["diis_depth"], n["diis_sv_tol"], n["diis_engage_fd"], n["mom"], n["mom_start"]), (8, 1e-7, 0.0, True, 5))
        p.mom_check.setChecked(False)
        self.assertNotIn("mom", self.draft.spec.accuracy.scf, "unticking removes the key (the lib's default)")

    def test_a_crystal_takes_mom_diis_and_the_ladder_through_its_deck(self):
        from qviz.backends import solid2_deck
        from tests.test_solid2_deck import SI, crystal
        si = crystal("Si", *SI, accuracy={"representation": {"basis": "sipp_sr"}, "scf": {
            "mom": True, "mom_start": 4, "diis_depth": 6, "diis_sv_tol": 1e-7, "accelerator": "Ladder", "ladder_switch_at": 1e-5,
            "mixer": "Linear", "mixing_alpha_min": 0.05}})
        deck = solid2_deck.to_deck(si)
        self.assertEqual({k: v for k, v in deck["scf"].items() if "MOM" in k or "mom" in k}, {"useMOM": True, "momStartIter": 4})
        self.assertEqual(deck["acceleratorOptions"], {"diis": {"nProj": 6, "svTol": 1e-7}, "ladder": {"switchAt": 1e-5}})
        self.assertEqual(deck["scf"]["minRelaxRo"], 0.05)
        self.assertTrue(self.be.capabilities().can_run(si))

    def test_the_gates_reach_the_facade_and_the_deck(self):
        from qviz.backends import solid2_deck
        from tests.test_solid2_deck import SI, crystal
        p = self.panel
        p.gates["gate_de"].setCurrentText("1e-8"); p.gates["gate_de"].activated.emit(p.gates["gate_de"].currentIndex())
        p.gates["gate_fd"].setCurrentText("off"); p.gates["gate_fd"].activated.emit(p.gates["gate_fd"].currentIndex())
        scf = self.draft.spec.accuracy.scf
        self.assertEqual((scf["gate_de"], scf["gate_fd"]), (1e-8, "off"))
        n = self.be.translate(self.draft.spec).native
        self.assertEqual((n["gate_fd"], n["gate_drho"], n["gate_de"], n["gate_dfd"]), (0.0, -1.0, 1e-8, -1.0))
        p.gates["gate_fd"].setCurrentText("1e-5"); p.gates["gate_fd"].activated.emit(p.gates["gate_fd"].currentIndex())
        self.assertEqual(self.draft.spec.accuracy.scf["gate_fd"], 1e-5)
        si = crystal("Si", *SI, accuracy={"representation": {"basis": "sipp_sr"}, "scf": {"gate_drho": 1e-6, "gate_dfd": "off"}})
        deck = solid2_deck.to_deck(si)["scf"]
        self.assertEqual((deck["minDeltaRhoPerElectron"], deck["minDeltaFD"]), (1e-6, "off"))

    def test_the_certifies_line_turns_amber_on_an_energy_only_run(self):
        p = self.panel
        fd, drho = (setup_panel._sci(self.gate_defaults[k]) for k in ("gate_fd", "gate_drho"))
        self.assertTrue(p.certifies.text().startswith(f"a stationary density ([F,D] < {fd} and Δρ < {drho})"), p.certifies.text())
        self.assertEqual(p.certifies.styleSheet(), "")
        for k, v in (("gate_de", "1e-8"), ("gate_fd", "off"), ("gate_drho", "off")):
            p.gates[k].setCurrentText(v); p.gates[k].activated.emit(p.gates[k].currentIndex())
        self.assertTrue(p.certifies.text().startswith("the ENERGY to 1e-8 only"), p.certifies.text())
        self.assertNotEqual(p.certifies.styleSheet(), "", "energy only: the line is amber")

    def test_an_unstated_gate_shows_the_library_s_value(self):
        self.assertEqual({k: b.currentText() for k, b in self.panel.gates.items()},
                         {k: v if v == "off" else setup_panel._sci(v) for k, v in self.gate_defaults.items()})

    def test_a_picked_gate_is_stated_even_at_the_library_s_default(self):
        """A later library default must not change what the user chose (2026-12-28: 1e-5 was dropped as "the default" and ran at 2e-6)."""
        for key, box in self.panel.gates.items():
            self.assertNotIn(key, self.draft.spec.accuracy.scf or {})
            box.activated.emit(box.currentIndex())                  # the value already shown: the default's
            self.assertEqual(self.draft.spec.accuracy.scf[key], self.gate_defaults[key], key)

    def test_without_the_library_an_unstated_gate_names_no_number(self):
        p = SetupPanel(self.draft, BackendRegistry([FakeBackend()]))
        self.assertEqual({b.currentText() for b in p.gates.values()}, {"default"})
        self.assertIn("[F,D] at the library's default", p.certifies.text())
        fd = p.gates["gate_fd"]
        fd.setCurrentText("1e-6"); fd.activated.emit(fd.currentIndex())
        self.assertEqual(self.draft.spec.accuracy.scf["gate_fd"], 1e-6)
        fd.setCurrentText("default"); fd.activated.emit(fd.currentIndex())
        self.assertNotIn("gate_fd", self.draft.spec.accuracy.scf)

    def test_auto_and_default_say_what_they_resolve_to(self):
        p = self.panel                                                     # the fixture's draft: water, HF, all-electron
        self.assertEqual(p.mult_spin.text(), "auto: 1, singlet, unpolarized")
        self.assertEqual((p.diis_depth.text(), p.diis_sv.itemText(0), p.diis_engage.itemText(0)),
                         ("default (8)", "default (off; relative 1e-4)", "default (0.25, Z-scaled)"))
        self.draft.patch({"physics": {"theory": "DFT", "functional": "LDA"}}, "test")
        self.assertEqual(p.diis_engage.itemText(0), "default (from the start)")

    def test_the_xc_mesh_knobs_show_eps_s_mesh_and_state_both_when_one_is_set(self):
        from qviz.backends.solid2 import mesh_for
        p = self.panel
        self.draft.patch({"physics": {"theory": "DFT", "functional": "LDA"}}, "test")
        mr, ma = mesh_for(self.draft.spec.accuracy.epsilon_Ha_per_atom)
        self.assertEqual((p.mesh_radial.value(), p.mesh_angular.currentText()), (mr, str(ma)))
        self.assertTrue(p.mesh_reset.isHidden(), "ε's own mesh: nothing to go back to")
        self.assertFalse(p.mesh_auto.isHidden())
        self.assertEqual(p.mesh_auto.text(), f"auto, from ε = {self.draft.spec.accuracy.epsilon_Ha_per_atom:g}")
        p.mesh_angular.setCurrentText("17"); p.mesh_angular.activated.emit(p.mesh_angular.currentIndex())
        own = self.draft.spec.accuracy.representation["solid2"]
        self.assertEqual((own["mesh_radial"], own["mesh_angular"]), (mr, 17))
        self.assertEqual((self.be.translate(self.draft.spec).native["mesh_radial"],
                          self.be.translate(self.draft.spec).native["mesh_angular"]), (mr, 17))
        self.assertFalse(p.mesh_reset.isHidden()); self.assertTrue(p.mesh_auto.isHidden())
        p.mesh_reset.click()
        self.assertFalse(p.mesh_auto.isHidden())
        self.assertNotIn("mesh_angular", (self.draft.spec.accuracy.representation or {}).get("solid2") or {})

    def test_the_ladder_switch_over_and_alpha_min_reach_the_molecular_facade(self):
        p = self.panel
        p.acc_box.setCurrentText("Ladder"); p.acc_box.activated.emit(0)
        self.assertFalse(p.ladder_switch.isHidden(), "the Ladder's hand-off is a knob")
        p.ladder_switch.setCurrentText("1e-5"); p.ladder_switch.activated.emit(p.ladder_switch.currentIndex())
        self.assertEqual(self.be.translate(self.draft.spec).native["ladder_switch_at"], 1e-5)
        p.ladder_switch.setCurrentIndex(p.ladder_switch.count() - 1); p.ladder_switch.activated.emit(p.ladder_switch.currentIndex())
        self.assertEqual(self.be.translate(self.draft.spec).native["ladder_switch_at"], 0.0, "off = on stall only")
        p.ladder_switch.setCurrentIndex(0); p.ladder_switch.activated.emit(0)
        self.assertEqual(self.be.translate(self.draft.spec).native["ladder_switch_at"], -1.0, "default = the lib's")
        p.mix_box.setCurrentText("Linear"); p.mix_box.activated.emit(0)
        p.alpha_min.setValue(0.1); p.alpha_min.editingFinished.emit()
        self.assertEqual(self.be.translate(self.draft.spec).native["relax_min"], 0.1)

    def test_the_offline_agent_explains_itself_in_plain_lines(self):
        from qviz.agent.client import OfflinePlanner, _offline_help
        text = _offline_help()
        self.assertTrue(text.startswith("No language model is connected"))
        self.assertIn("ANTHROPIC_API_KEY", text, "it says how to connect Claude")
        self.assertIn("\n  molecule water", text)


class XyzExport(unittest.TestCase):
    def test_a_molecule_round_trips_and_a_crystal_carries_its_cell(self):
        import tempfile, pathlib
        from qviz.molecules import from_xyz, to_xyz
        w = molecules.preset_spec("Water (H2O)")
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "water.xyz"
            p.write_text(to_xyz(w))
            Z, pos, _ = from_xyz(str(p))
        self.assertEqual(Z, [s.Z for s in w.structure.sites])
        for a, b in zip(pos, [c for s in w.structure.sites for c in s.xyz]):
            self.assertAlmostEqual(a, b, places=6)
        from tests.test_solid2_deck import SI, crystal
        text = to_xyz(crystal("Si", *SI))
        self.assertIn('Lattice="', text.splitlines()[1])
        self.assertEqual(text.splitlines()[0], "2")

def gridinfo_built(rec):
    from qviz import gridinfo
    return gridinfo.built(rec)[0]


class GridsTab(unittest.TestCase):
    def setUp(self):
        from qviz.backends.solid2 import _import_qchem_py
        self.qc, self.why = _import_qchem_py()

    def test_a_molecule_plans_its_mesh_from_epsilon_and_hf_has_none(self):
        from qviz import gridinfo
        from qviz.spec import molecule
        lda = molecule("water", [8, 1, 1], [0, 0, 0, 0, 1.431, 1.107, 0, -1.431, 1.107], theory="DFT", functional="LDA")
        self.assertRegex(gridinfo.planned(lda)[0], r"XC mesh: \d+ radial × Lebedev \d+ per atom")
        hf = molecule("water", [8, 1, 1], [0, 0, 0, 0, 1.431, 1.107, 0, -1.431, 1.107])
        self.assertIn("no XC mesh", gridinfo.planned(hf)[0])

    def test_hartree_says_how_it_is_done_in_grids_and_basis(self):
        from qviz import basisinfo, gridinfo
        from qviz.spec import molecule
        xyz = [0, 0, 0, 0, 1.431, 1.107, 0, -1.431, 1.107]
        lda = molecule("water", [8, 1, 1], xyz, theory="DFT", functional="LDA")
        hf = molecule("water", [8, 1, 1], xyz)
        # the user, 2026-11-11: a Coulomb fit has NO integration grid -- its basis is a Basis-tab fact, never a Grids line
        self.assertEqual(len(gridinfo.planned(lda)), 1, "the Grids tab lists the XC mesh only")
        mesh = {"kind": "Becke", "natom": 3, "nRadial": 50, "nDirs": 194, "L": 23, "points": 29100}
        dunlap = {"r": {"hamiltonian": {"Hartree": {"fit": "A1_coul", "auxiliaryFit": mesh,
                                                    "fitbasis": [{"role": "Hartree ρ fit", "name": "A1_coul", "nFunctions": 70}]}}}}
        self.assertFalse(any("Hartree" in l for l in gridinfo.built(dunlap)[0]), gridinfo.built(dunlap)[0])
        self.assertIn("Hartree ρ fit: projected by analytic 3-centre Coulomb integrals (no grid)", basisinfo.fits(lda, dunlap))
        delta = {"r": {"hamiltonian": {"Hartree": {"coulombFit": "delta", "auxiliaryFit": mesh,
                                                   "fitbasis": [{"role": "Hartree ρ fit", "name": "DeltaFit", "nFunctions": 29100}]}}}}
        self.assertFalse(any("Hartree" in l for l in gridinfo.built(delta)[0]), "δ points are the fit basis, not a grid")
        self.assertTrue(any(l.startswith("Hartree ρ fit: delta functions at Becke, 3 atoms") for l in basisinfo.fits(lda, delta)),
                        basisinfo.fits(lda, delta))
        self.assertIn("Hartree: analytic", gridinfo.planned(hf)[1])
        self.assertIn("analytic", basisinfo.fits(hf, None)[0])
        self.assertIn("Build (or Run) fills this", basisinfo.fits(lda, None)[0])
        rec = {"run": {"hamiltonian": {"Vxc_DFT": {"fitbasis": [{"role": "Vxc fit", "name": "DeltaFit", "nFunctions": 900}]},
                                        "Hartree": {"fitbasis": [{"role": "Hartree ρ fit", "name": "A1_coul", "nFunctions": 70}]}}}}
        self.assertEqual(basisinfo.fits(lda, rec)[:2], ["Hartree ρ fit: A1_coul, 70 functions", "Vxc fit: DeltaFit, 900 functions"],
                         "read by key: the record's member order is construction order")

    def test_build_fills_the_tabs_and_run_runs_that_build(self):
        if self.qc is None:
            self.skipTest(self.why)
        from qviz.backends.solid2 import Solid2Backend
        from tests.test_solid2_deck import SI, crystal
        si = crystal("Si", *SI, accuracy={"representation": {"basis": "sipp_sr"}, "scf": {"max_iter": 1}})   # Build -> Run, not the answer
        be = Solid2Backend()
        panel = SetupPanel(SpecDraft(si), BackendRegistry([FakeBackend(), be]), qc=self.qc)
        self.assertTrue(panel.build_btn.isEnabled())
        self.assertIn("not built yet", panel.grids_source.text())
        panel.build_btn.click()                        # no `serial`: runs here, synchronously
        APP.processEvents()
        self.assertEqual(panel.grids_source.text(), "from this spec's Build (no SCF)")
        rows = [[panel.grids_table.item(r, c).text() for c in range(5)] for r in range(panel.grids_table.rowCount())]
        self.assertTrue(rows and rows[0][4] == "reference", rows)
        self.assertIn("density Ecut floor", panel.grids_built.text())
        self.assertIn("condition number", panel.basis_summary.text(), "a crystal's per-k overlap, from the same record")

        made = []
        real = self.qc.SolidRun
        self.qc.SolidRun = lambda deck: made.append(deck) or real(deck)
        try:
            job = be.translate(si)
            res = be.run(job)                          # the kept Build of this deck: run on, not rebuilt
            self.assertEqual(made, [])
            self.assertTrue(any(k.split("@")[0].endswith(" build") for k in res.record), "the build run stays in the record")
            self.assertIn("density Ecut floor", "\n".join(gridinfo_built(job.live)))
            be.run(be.translate(si))                   # the Build was consumed: a second Run builds afresh
            self.assertEqual(len(made), 1)
        finally:
            self.qc.SolidRun = real

    def test_the_draft_reads_the_newest_run_of_its_own_spec(self):
        from qviz.backends.base import Result
        from qviz.workspace import Run
        spec = molecules.preset_spec("Water (H2O)")
        run = Run(spec, FakeBackend())
        run.result = Result(converged=True, energy_Ha=-1.0, structure=None,
                            record={"water@t": {"hamiltonian": {"nonlinearMesh": {"kind": "Becke", "natom": 3, "nRadial": 50,
                                                                           "nDirs": 194, "L": 23, "points": 29100}}}})
        runs = []
        panel = SetupPanel(SpecDraft(spec), BackendRegistry([FakeBackend()]), runs=lambda: runs)
        self.assertNotIn("XC mesh", panel.grids_built.text())
        runs.append(run); panel.refresh_records()
        self.assertIn("from the run of this spec", panel.grids_source.text())
        self.assertIn("29,100 points", panel.grids_built.text())

    def test_a_molecule_builds_and_run_runs_that_build(self):
        if self.qc is None:
            self.skipTest(self.why)
        from qviz import gridinfo
        from qviz.backends.solid2 import Solid2Backend
        from qviz.spec import Accuracy, molecule
        w = molecule("water", [8, 1, 1], [0, 0, 0, 0, 1.431, 1.107, 0, -1.431, 1.107], theory="DFT", functional="LDA",
                     accuracy=Accuracy(representation={"basis": "dzvp"}, scf={"max_iter": 2}))      # Build -> Run, not the answer
        be = Solid2Backend()
        panel = SetupPanel(SpecDraft(w), BackendRegistry([FakeBackend(), be]), qc=self.qc)
        self.assertTrue(panel.build_btn.isEnabled(), panel.build_btn.toolTip())
        panel.build_btn.click()                        # no `serial`: runs here, synchronously
        APP.processEvents()
        self.assertEqual(panel.grids_source.text(), "from this spec's Build (no SCF)")
        self.assertRegex(panel.grids_built.text(), r"XC mesh: Becke, 3 atoms", "the mesh, from the build run")
        self.assertIn("19 functions (dzvp)", panel.basis_summary.text())
        self.assertIn("condition number", panel.basis_summary.text(), "basis.perIrrep, from the same record")

        made = []
        real = self.qc.Calculator
        self.qc.Calculator = lambda *a, **k: made.append(k) or real(*a, **k)
        try:
            rows = []
            res = be.run(be.translate(w), rows.append)   # the kept Build of this job: run on, not rebuilt
            self.assertEqual(made, [])
            self.assertEqual(rows[0].iteration, 1, "the SCF on the built graph streams from its first iteration")
            self.assertTrue(any(k.split("@")[0].endswith(" build") for k in res.record), "the build run stays in the record")
            self.assertTrue(gridinfo.built(res.record)[0], "the SCF run's own mesh report")
            again = []
            be.run(be.translate(w), again.append)      # the Build was consumed: a second Run builds afresh
            self.assertEqual(len(made), 1)
            self.assertEqual([r.energy for r in again], [r.energy for r in rows], "Build -> Run is the same calculation, iterate by iterate")
        finally:
            self.qc.Calculator = real

    def test_a_molecule_run_carries_its_record(self):
        if self.qc is None:
            self.skipTest(self.why)
        from qviz import gridinfo
        from qviz.backends.solid2 import Solid2Backend
        from qviz.spec import Accuracy, molecule
        w = molecule("water", [8, 1, 1], [0, 0, 0, 0, 1.431, 1.107, 0, -1.431, 1.107], theory="DFT", functional="LDA",
                     accuracy=Accuracy(representation={"basis": "dzvp"}, scf={"max_iter": 1}))      # the record, not the answer
        be = Solid2Backend()
        job = be.translate(w)
        res = be.run(job)
        self.assertIn("scf", job.live["running@live"], "the record so far, taken at iteration 1 on the run's own thread")
        # (not "basis": a run files basis.usage after its last fill, so its basis section appears only at the end)
        lines, rows = gridinfo.built(res.record)
        self.assertRegex(lines[0], r"^XC mesh: Becke, 3 atoms × \d+ radial × \d+ directions \(Lebedev L=\d+\) = [\d,]+ points",
                         "the mesh's own report (hamiltonian.nonlinearMesh), filed before iteration 1")
        self.assertEqual(gridinfo.built(job.live)[0][0], lines[0], "the live snapshot already has it")
        self.assertEqual(rows, [], "a molecule has no density ladder")
        cond = gridinfo.conditioning(res.record)
        self.assertEqual(cond[0], "19 functions (dzvp)", "the run's basis section, read")
        self.assertIn("condition number", cond[1])
        used = next(r["scf"]["standard"] for r in reversed(res.record.values()) if (r.get("scf") or {}).get("standard"))
        self.assertEqual((used["minDE"], used["minDFD"]), ("off", "off"), "the two gates the line must leave out")
        self.assertEqual(res.resolved["SCF gates"], f"run: [F,D] {used['minFD']:g}, density change {used['minDrho']:g}; at most 1 iterations",
                         "the gates the record says the SCF used (the library's defaults, read, not repeated); off gates are not listed")
        self.assertTrue(be.translate(w).resolved["SCF gates"].startswith("planned:"))

    def test_a_build_says_the_pilot_has_not_sized_its_rasters_yet(self):
        from qviz import gridinfo
        g = {"raster": {"x": 0, "vlocX": 0, "xcX": 0}, "rasterSource": "pilot"}
        built = gridinfo.built({"nio build@1": {"grids": g}})[0]
        self.assertIn("rasters: the ball's own for now -- ε sizes them in the raster pilot at the start of Run (Build stops before it)", built)
        ran = gridinfo.built({"nio@2": {"grids": g, "gridPilot": {"sizes": "rasters", "settled": True}, "scf": {}}})[0]
        self.assertIn("rasters: the ball's own (sized by the pilot)", ran)

    def test_a_fit_grid_is_named_for_whose_it_is(self):
        from qviz import gridinfo
        fit = {"kind": "uniform", "N": [8, 8, 8], "points": 512}
        rec = {"si@t": {"hamiltonian": {"Hartree": {"densityFit": fit}, "Vxc_DFT": {"vxcFitGrid": fit}},
                        "seedDensity": {"densityFit": fit}, "densityMixer": {"vxcFitGrid": fit}}}
        self.assertEqual([l.split(":")[0] for l in gridinfo.built(rec)[0]], ["Vxc fit", "mixer's Vxc fit"])
        self.assertEqual([l.split(":")[0] for l in gridinfo.coulomb_fit_details(rec)], ["Hartree ρ fit", "seed's ρ fit"],
                         "a crystal's density fit is a plane-wave fit BASIS (its G ball sampled), reported on the Basis tab")
        mixer_only = {"si@t": {"hamiltonian": {"nonlinearMesh": {"kind": "Becke"}}, "densityMixer": {"vxcFitGrid": fit}}}
        self.assertFalse(any(l.startswith("Vxc fit") for l in gridinfo.built(mixer_only)[0]), "a Becke run's only raster is the mixer's")
        rec["si@t"]["densityMixer"] = {"densityFit": fit}       # since qchem 94c6d49fe (V-MIXER-GBALL) the mixer files its density fit
        self.assertEqual([l.split(":")[0] for l in gridinfo.built(rec)[0]], ["Vxc fit", "mixer's ρ fit"],
                         "densityFit is read first; vxcFitGrid stays the fallback for older reports")

    def test_fold_rows_are_found_where_each_builder_filed_them(self):
        from qviz import gridinfo
        scf = {"site": "XC mesh", "ops": 4, "raw": 1000, "reps": 260, "factor": 1000 / 260}
        seed = {"site": "XC mesh", "ops": 0, "raw": 1200, "reps": 1200, "factor": 1.0}
        run = {"basis": {"seedHamiltonian": {"Vxc_DFT": {"folds": [seed]}}},
               "hamiltonian": {"nonlinearMesh": {"kind": "Becke", "natom": 3, "radial": "MHL", "nRadial": 50, "angular": "Lebedev",
                                                 "L": 23, "nDirs": 194, "points": 1000, "dropped": 0},
                               "Vxc_DFT": {"folds": [scf]}}}
        self.assertEqual(gridinfo.fold_rows(run), [seed, scf], "a tree search, in filing order")
        self.assertEqual(gridinfo.fold_rows(run["hamiltonian"]), [scf], "the SCF mesh's row sits under its hamiltonian, not the seed's")
        lines, _ = gridinfo.built({"water build@t": run})
        self.assertEqual(lines[0], "XC mesh: Becke, 3 atoms × 50 radial × 194 directions (Lebedev L=23) = 1,000 points, "
                                   "260 after the 4-operation fold")

    def test_the_radial_atoms_mesh_reads_as_radial_only(self):
        from qviz import gridinfo
        rec = {"Ne@t": {"hamiltonian": {"nonlinearMesh": {"kind": "Becke", "natom": 1, "radial": "MHL", "nRadial": 50,
                                                      "angular": "none (radial-only)", "L": 0, "nDirs": 1, "points": 50}}}}
        self.assertEqual(gridinfo.built(rec)[0][0], "XC mesh: Becke, radial only, 50 radial (MHL) = 50 points")

    def test_a_mesh_that_reports_itself_is_read_as_filed(self):
        from qviz import gridinfo
        rec = {"water@t": {"hamiltonian": {"nonlinearMesh": {"kind": "Becke", "natom": 3, "radial": "MHL", "nRadial": 50,
                                                      "angular": "Lebedev", "L": 23, "nDirs": 194, "points": 29100,
                                                      "dropped": 0}},
                           "folds": {"XC mesh": {"ops": 0, "raw": 29100, "reps": 29100, "factor": 1.0}}}}
        lines, _ = gridinfo.built(rec)
        self.assertEqual(lines, ["XC mesh: Becke, 3 atoms × 50 radial × 194 directions (Lebedev L=23) = 29,100 points"])

if __name__ == "__main__":
    unittest.main()


class ShellWhatIf(unittest.TestCase):
    """The Shells… pop-out reads the library's basisTrimAnalysis RECORD (the user, 2026-11-11): NiO's Cartesian valence_lowq_va is
    near-singular untrimmed; the deck's autoTrim cuts the three diffuse Ni s shells, the table shows them off and marks them as
    autoTrim's pick, and switching them back on turns the verdict."""

    def test_the_table_shows_the_trim_autotrims_pick_and_what_toggling_does(self):
        from qviz.backends.solid2 import _import_qchem_py
        from qviz.basis_shells import ShellDialog, ShellTable, summary, contraction_rows, what_if_class
        from qviz.spec import RunSpec
        qc, why = _import_qchem_py()
        if qc is None or what_if_class(qc) is None:
            self.skipTest(why or "this qchem_py has no BasisContractions")
        nio = RunSpec.from_dict({"label": "NiO", "structure": {"kind": "crystal",
                                 "lattice_bohr": [[0, 3.94, 3.94], [3.94, 0, 3.94], [3.94, 3.94, 0]],
                                 "sites": [{"element": "Ni", "frac": [0, 0, 0]}, {"element": "O", "frac": [0.5, 0.5, 0.5]}]},
                                 "physics": {"theory": "DFT", "functional": "LDA", "core": "pseudopotential"},
                                 "accuracy": {"kmesh": [1, 1, 1], "representation": {"basis": "valence_lowq_va", "solid2": {"deck": {
                                     "basis": {"autoTrim": True, "spherical": False}, "solid": {"orthoTol": 1e-6}}}}}}).validate()
        t = ShellTable(qc, nio)
        a = t.first
        self.assertTrue(a["healthy"], summary(a))
        self.assertTrue(summary(a).startswith("✓ good to go"))
        cut = [(s["Z"], s["l"], s["exponents"][0]) for s, on in zip(t.shells, t.deck_kept) if not on]
        self.assertEqual(sorted(e for _, _, e in cut)[0], 0.06, "the most diffuse Ni s goes first")
        self.assertTrue(all(Z == 28 and l == 0 for Z, l, _ in cut), cut)
        self.assertEqual(t.deck_kept, t.auto_kept, "the deck's trim IS autoTrim's pick at the same floor")
        untrimmed = t.query([True] * len(t.shells))
        self.assertFalse(untrimmed["healthy"])
        self.assertLess(untrimmed["lambdaMin"], a["lambdaMin"])
        self.assertEqual(t.stated_trim(t.deck_kept), [{"Z": 28, "l": 0, "alpha": e} for _, _, e in cut])
        applied = []
        dlg = ShellDialog(t, applied.append)
        self.assertEqual(dlg.grid.rowCount(), len(t.shells))
        self.assertEqual(sum(dlg.grid.item(r, 5).text() == "✂" for r in range(dlg.grid.rowCount())), len(cut))
        dlg.grid.item(0, 0).setCheckState(QtCore.Qt.Checked if not dlg.kept[0] else QtCore.Qt.Unchecked)   # toggle one shell
        self.assertNotEqual(dlg.kept, t.deck_kept)
        self.assertEqual(contraction_rows(dlg.record)[0]["kept"], dlg.kept[0], "the shown record is the toggled query's")
        dlg.auto_btn.click()
        self.assertEqual(dlg.kept, t.auto_kept)
        dlg.apply_btn.click()
        self.assertEqual(applied, [t.stated_trim(t.auto_kept)])
