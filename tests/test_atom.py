"""A lone atom is the RADIAL atom facade (qchem AtomCalculation, bound as qchem_py.Calculator.atom): the spec's third structure
kind, its options in the deck's spelling, Build -> Run, save / continue, its fields, and the Setup panel's atom-only basis menu
(the user, 2026-11-21: "for a single atom structure the user should automatically see only atom friendly orbital basis sets").

    QCHEM_BUILD=~/Code/qchem-lane-g/build/Release .venv/bin/python -m unittest tests.test_atom
"""
import os as _os, tempfile as _tempfile
_os.environ.setdefault("QCHEM_GUI_STATES", _tempfile.mkdtemp(prefix="qchem-gui-states-"))   # saved SCF states: never ~
import dataclasses
import os
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets                                     # noqa: E402

from qviz import basismenu, molecules                                        # noqa: E402
from qviz.agent.tools import Toolset                              # noqa: E402
from qviz.backends import FakeBackend, solid2_atom as A          # noqa: E402
from qviz.backends import solid2_deck                             # noqa: E402
from qviz.backends.base import BackendRegistry                    # noqa: E402
from qviz.backends.cp2k import Cp2kBackend                        # noqa: E402
from qviz.draft import SpecDraft                                  # noqa: E402
from qviz.setup_panel import SetupPanel                          # noqa: E402
from qviz.spec import Accuracy, RunSpec, SpecError, Site, Structure, atom  # noqa: E402
from tests.test_solid2_deck import solid2                         # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class TheSpec(unittest.TestCase):
    def test_an_atom_is_one_site_and_round_trips(self):
        s = atom("Li")
        self.assertEqual((s.structure.kind, s.label, s.physics.spin.polarized), ("atom", "Li", True))
        self.assertEqual(RunSpec.from_dict(s.to_dict()), s)

    def test_two_sites_or_a_multiplicity_are_refused(self):
        two = Structure("atom", (Site("He", xyz=(0, 0, 0)), Site("He", xyz=(0, 0, 3))))
        with self.assertRaisesRegex(SpecError, "exactly one site"):
            RunSpec("He2", two).validate()
        d = atom("Li").to_dict(); d["physics"]["spin"]["multiplicity"] = 2
        with self.assertRaisesRegex(SpecError, "configuration"):
            RunSpec.from_dict(d).validate()


class TheCharge(unittest.TestCase):
    def test_an_ion_is_an_atom_with_a_charge(self):
        s = atom("Li", charge=1)
        self.assertEqual((s.label, s.structure.charge, s.num_electrons), ("Li+", 1, 2))
        self.assertEqual(atom("O", charge=-2).label, "O-2")
        self.assertEqual(RunSpec.from_dict(s.to_dict()), s)

    def test_no_electron_left_is_refused(self):
        with self.assertRaisesRegex(SpecError, "no electron"):
            atom("He", charge=2)


class TheOptions(unittest.TestCase):
    def test_the_deck_spelling_with_the_deck_block_merged_and_no_state(self):
        d = atom("C", theory="DFT", functional="LDA").to_dict()
        d["accuracy"]["representation"] = {"basis": "Gaussian", "solid2": {"deck": {"atom": {"basisPool": "High"},
                                                                                     "state": {"restartFrom": "x.h5"}}}}
        d["accuracy"]["scf"] = {"accelerator": "GDM"}
        o = A.to_options(RunSpec.from_dict(d))
        self.assertEqual(o, {"schema": 2, "spin": "Polarized", "model": "LDA", "accelerator": "GDM",
                             "atom": {"type": "Gaussian", "basisPool": "High"}})

    def test_what_the_radial_atom_cannot_run_says_why(self):
        pp = RunSpec.from_dict(atom("O").to_dict() | {"physics": atom("O").to_dict()["physics"] | {"core": "pseudopotential"}})
        self.assertIn("a pseudo-atom needs a functional with a pseudopotential set", A.why_not(pp), "HF has no set")
        dzvp = RunSpec.from_dict(atom("O").to_dict() | {"accuracy": {"representation": {"basis": "dzvp"}}})
        self.assertIn("not a radial atom basis", A.why_not(dzvp))
        self.assertIsNone(A.why_not(atom("O")))

    def test_a_pseudo_atom_states_the_top_level_pp_set(self):
        d = atom("O", theory="DFT", functional="LDA").to_dict()
        d["physics"]["core"] = "pseudopotential"
        s = RunSpec.from_dict(d)
        self.assertIsNone(A.why_not(s))
        o = A.to_options(s)
        self.assertEqual(o["pp"], "gth-lda-valence", "the top-level set (lane A's Atom options), never atom.pseudopotential")
        self.assertNotIn("pseudopotential", o["atom"]); self.assertNotIn("valence", o["atom"])
        self.assertEqual(A.resolved(s)["core"], "pseudopotential gth-lda-valence (valence electrons only)")

    def test_a_fermi_dirac_atom_states_its_kT_in_the_decks_scf_block(self):
        # The library takes an atom's smearing kT (the deck's one-stage scf block); the GUI passes it the same way (CleanCode, controller
        # 2026-12-04: a capability the deck reaches and the GUI could not is a defect, not a note).
        d = atom("O", theory="DFT", functional="LDA").to_dict()
        d["physics"]["occupations"] = {"smearing": "fermi-dirac", "kT_Ha": 0.01}
        s = RunSpec.from_dict(d)
        self.assertIsNone(A.why_not(s))
        self.assertEqual(A.to_options(s)["scf"], {"smearing": {"kind": "fd", "width": 0.01}})
        self.assertEqual(A.resolved(s)["occupations"], "smeared (fd), width 0.01 Ha")
        d["physics"]["occupations"] = {"smearing": "gaussian", "kT_Ha": 0.01}   # another flavour: the deck's name, no GUI refusal
        self.assertIsNone(A.why_not(RunSpec.from_dict(d)))
        self.assertEqual(A.to_options(RunSpec.from_dict(d))["scf"], {"smearing": {"kind": "gaussian", "width": 0.01}})
        self.assertNotIn("scf", A.to_options(atom("O")), "an integer fill states no scf block")

    def test_another_code_refuses_the_radial_atom_by_name(self):
        s = atom("Ne", theory="DFT", functional="LDA")
        reasons = [c.reason for c in Cp2kBackend().capabilities().features if not c.check(s)]
        self.assertTrue(any("radial atom" in str(why) for why in reasons), reasons)


@unittest.skipUnless(solid2()._qc is not None, "qchem_py not built (QCHEM_BUILD)")
class BuildRunContinue(unittest.TestCase):
    """The radial atom through the binding: Build, Run on the build, the cation's charge, save and continue.  No energy is pinned
    (user ruling 2026-11-26: the library's anchors are ITMain's -- He in A_HF_U, Li in A_HF_P, Li+ in A_HF_U_Cation)."""
    def test_he_build_then_run_runs_that_build(self):
        be = solid2()
        job = be.translate(atom("He", polarized=False, accuracy=Accuracy(scf={"max_iter": 2})))
        record = be.build(job)
        self.assertTrue(any(k.endswith(tuple("0123456789")) and " build@" in k for k in record), list(record))
        rows = []
        r = be.run(job, rows.append)
        self.assertEqual([row.iteration for row in rows], [1, 2], "the run streams on the build, capped as stated")
        self.assertEqual([L["label"] for L in r.levels][:2], ["s", "s"])
        self.assertIsNotNone(r.orbital, "a radial atom's level draws in 3-D: phi(|r|) Y_lm (AtomCalculation::MakeOrbitalField)")
        s = r.orbital(0, 16, 3.0)                        # He 1s: spherical, one sign
        v = np.asarray(s.values)
        self.assertEqual(v.shape, (16, 16, 16))
        self.assertTrue(np.all(v >= -1e-12) or np.all(v <= 1e-12), "an s orbital has one sign")
        self.assertIsNone(be.why_no_snapshot(atom("He")), "an atom's SCF iterate draws live, as a molecule's")

    def test_a_p_level_draws_lobed(self):
        """B's 2p level draws as its m partner, phi(|r|) Y_1m with the real harmonic: two lobes of opposite sign (the user, 2026-11-14:
        "Homo lumo would be fed by op(r) as for mol.").  Its spin density stays spherical: the radial model averages the open shell."""
        be = solid2()
        r = be.run(be.translate(atom("B", polarized=True)), None)
        p = [i for i, L in enumerate(r.levels) if L["label"].startswith("p")]
        self.assertTrue(p, [L["label"] for L in r.levels])
        v = np.asarray(r.orbital(p[0], 24, 4.0).values)
        self.assertLess(float(v.min()), 0.0)
        self.assertGreater(float(v.max()), 0.0)
        self.assertAlmostEqual(float(v.max()), -float(v.min()), delta=1e-6 * float(v.max()) + 1e-12)   # odd through the nucleus

    def test_a_smeared_atom_runs_at_its_stated_kT(self):
        be = solid2()
        s = atom("C", theory="DFT", functional="LDA", accuracy=Accuracy(scf={"max_iter": 3}))
        d = s.to_dict(); d["physics"]["occupations"] = {"smearing": "fermi-dirac", "kT_Ha": 0.02}
        r = be.run(be.translate(RunSpec.from_dict(d)))
        stds = [run["scf"]["standard"] for k, run in r.record.items() if isinstance(run, dict) and "standard" in (run.get("scf") or {})]
        self.assertTrue(stds, "the run filed its scf header")
        self.assertEqual(stds[-1]["smearingkT"], 0.02, "the stated kT reached the atom's SCF")

    def test_a_cation_runs_with_its_charge(self):
        be = solid2()
        r = be.run(be.translate(atom("Li", charge=1, polarized=False, accuracy=Accuracy(scf={"max_iter": 1}))))
        self.assertAlmostEqual(sum(L["occ"] for L in r.levels), 2.0, places=10, msg="Li+ holds two electrons: the charge reached the facade")

    def test_li_polarized_saves_and_continues_exactly(self):
        # That an exact resume of a converged state takes one iteration is the library's claim; here the file, the path and the
        # library's verdict on it.
        be = solid2()
        s = atom("Li", accuracy=Accuracy(scf={"max_iter": 2}))
        r = be.run(be.translate(s))
        self.assertTrue(r.polarized, "both spin channels are listed")
        self.assertTrue(r.state_file and os.path.exists(r.state_file), "converged or not, a run saves its state")
        again = be.run(be.translate(solid2_deck.continued(s, r.state_file)))
        self.assertEqual(again.provenance["restartedFrom"]["path"], r.state_file)
        self.assertTrue(again.provenance["restartedFrom"]["exact"])
        view = dataclasses.replace(r, fields={})     # a reopened run: its fields come back from the saved state
        self.assertIsNone(be.fields_from_state(s, view))
        rho = view.fields["density"].sample(16, 4.0)
        self.assertGreater(float(rho.values.max()), 0.0)


class TheSetupPanel(unittest.TestCase):
    def setUp(self):
        self.draft = SpecDraft()
        self.panel = SetupPanel(self.draft, BackendRegistry([FakeBackend()]))

    def test_the_picker_offers_atoms_and_their_menu_is_radial_only(self):
        i = self.panel.structure_box.findData("atom:Li")
        self.assertGreater(i, 0)
        self.panel.structure_box.setCurrentIndex(i); self.panel.structure_box.activated.emit(i)
        self.assertEqual(self.draft.spec.structure.kind, "atom")
        box = self.panel.basis_box
        self.assertEqual([box.itemText(k) for k in range(box.count())], list(A.RADIAL_TYPES))
        self.assertEqual(self.panel.structure_box.currentData(), "atom:Li")
        box.setCurrentText("Gaussian"); box.activated.emit(box.currentIndex())
        self.assertEqual(self.draft.spec.accuracy.representation["basis"], "Gaussian")
        self.assertFalse(self.panel.mult_spin.isVisibleTo(self.panel), "an atom's spin is its configuration")

    def test_the_charge_box_makes_an_ion(self):
        self.draft.set(molecules.atom_spec("Li"), "user", "Li")
        self.panel.charge_spin.setValue(1)
        self.assertEqual((self.draft.spec.label, self.draft.spec.structure.charge), ("Li+", 1))

    def test_a_one_atom_xyz_imports_as_the_radial_atom(self):
        self.panel.set_structure("neon", [10], [0.0, 0.0, 0.0])
        self.assertEqual((self.draft.spec.structure.kind, self.draft.spec.label), ("atom", "Ne"))


QC = solid2()._qc


@unittest.skipUnless(QC is not None and hasattr(QC, "basis_offers"), "qchem_py with basis_offers not built (QCHEM_BUILD)")
class TheLibrarysMenu(unittest.TestCase):
    """The Basis box is the library's answer (qchem::OrbitalBasisOffers); the GUI only orders and shows it."""
    def setUp(self):
        self.draft = SpecDraft()
        self.panel = SetupPanel(self.draft, BackendRegistry([FakeBackend()]), qc=QC)

    def test_the_fallback_list_is_the_librarys(self):
        got = basismenu.offers(atom("Ne"), QC)
        self.assertEqual([o["name"] for o in got if o["route"] == "atom"], list(A.RADIAL_TYPES))
        self.assertEqual([o for o in got if o["optIn"]][0]["route"], "molecule")

    def test_an_atom_shows_the_rkb_note_and_the_opt_in_molecule_leads_to_the_gaussian_menu(self):
        self.draft.set(molecules.atom_spec("Ne"), "user", "Ne")
        box = self.panel.basis_box
        texts = [box.itemText(k) for k in range(box.count())]
        self.assertIn("Slater_RKB  — four-component (RKB): relativistic", texts)
        k = next(k for k in range(box.count()) if box.itemData(k)["offer"]["optIn"])
        self.assertEqual(k, box.count() - 1, "the opt-in route sorts after the admitted families")
        box.setCurrentIndex(k); box.activated.emit(k)
        self.assertEqual(self.draft.spec.structure.kind, "molecule")
        offers = {box.itemData(i)["offer"]["name"]: i for i in range(box.count()) if isinstance(box.itemData(i), dict)}
        self.assertIn("dzvp", offers)
        vb = box.model().item(offers["valence_lowq_vb"])                 # F Na Al Mn O: no Ne block
        self.assertFalse(vb.isEnabled())
        self.assertIn("has no block for Ne", vb.toolTip())


class TheAgent(unittest.TestCase):
    def test_build_structure_makes_a_radial_atom(self):
        draft = SpecDraft()
        got = Toolset(draft, BackendRegistry([FakeBackend()])).call("build_structure", {"kind": "atom", "name": "fe"})
        self.assertTrue(got.get("applied"), got)
        self.assertEqual((draft.spec.structure.kind, draft.spec.label), ("atom", "Fe"))


if __name__ == "__main__":
    unittest.main()
