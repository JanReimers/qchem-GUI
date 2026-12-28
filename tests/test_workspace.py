"""The Workspace/Run model on the Backend seam: a spec runs on the first back end that can run it, a refused spec
FAILS with the strip's reasons, the trace streams once and is kept, the project round-trips specs and back ends,
and SOLID² (when the qchem extension is built) runs through it.

SCOPE (user ruling 2026-11-26): the GUI suite tests the binding's and the workspace's CONTRACT, never the library's numbers -- no
energy is pinned here (the library's anchors live in ITMain: water HF/dzvp in M_HF_U).  A workspace keeps only a FINISHED run, so
the READY-flow cases converge water HF/dzvp (~0.1 s); anything costlier is capped at a couple of iterations.

    QCHEM_BUILD=~/Code/qchem-lane-g/build/Release .venv/bin/python -m unittest discover -s tests
"""
import os as _os, tempfile as _tempfile
_os.environ.setdefault("QCHEM_GUI_STATES", _tempfile.mkdtemp(prefix="qchem-gui-states-"))   # saved SCF states: never ~
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np

from qviz import project
from qviz.backends import BackendRegistry, FakeBackend, Solid2Backend
from qviz.backends.solid2 import gate_defaults
from qviz.spec import Accuracy, RunSpec, atom, molecule
from qviz.workspace import RunStatus, Workspace

WATER = ([8, 1, 1], [0, 0, 0, 0, 1.431, 1.107, 0, -1.431, 1.107])
ROOT = pathlib.Path(__file__).resolve().parents[1]
SOLID2 = Solid2Backend()


def water(**kw):
    return molecule("water", *WATER, **kw)


class WorkspaceOnFake(unittest.TestCase):
    def ws(self):
        return Workspace("t", registry=BackendRegistry([FakeBackend()]))

    def test_a_run_streams_its_trace_once_and_keeps_it(self):
        steps = []
        run = self.ws().add_run(water(), compute=False)
        run.compute(on_step=steps.append)
        self.assertIs(run.status, RunStatus.READY, run.error)
        self.assertEqual(len(steps), len(run.scf))
        self.assertEqual(run.scf[0].iteration, 1)
        self.assertAlmostEqual(run.energy, run.scf[-1].energy)
        self.assertEqual(run.density(16).values.shape, (16, 16, 16))
        self.assertIsNone(run.spin_density(16), "no spin field offered")
        rep = run.report("orbitals")
        self.assertEqual(rep["num_occupied"], 5)

    def test_a_spec_no_back_end_can_run_fails_with_the_reasons(self):
        bad = RunSpec.from_dict(json.loads(water().to_json()) | {"task": {"kind": "relax"}})
        run = self.ws().add_run(bad)
        self.assertIs(run.status, RunStatus.FAILED)
        self.assertIn("single-point energy only", run.error)

    def test_the_project_round_trips_specs_and_back_ends(self):
        ws = self.ws()
        ws.add_run(water())
        ws.add_run(water(theory="DFT", functional="LDA", multiplicity=3))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.qproj.h5")
            project.save_workspace(path, ws)
            back = project.load_workspace(path, ws.registry, compute=False)
        self.assertEqual([r.spec for r in back.runs], [r.spec for r in ws.runs])
        self.assertEqual([r.backend_name for r in back.runs], ["Fake", "Fake"])

    def test_a_finished_run_comes_back_with_its_result_and_no_compute(self):
        ws = self.ws()
        done = ws.add_run(water())
        done.result.record = {"water@t": {"hamiltonian": {"nonlinearMesh": {"points": 100}}}}
        quit_mid_run = ws.add_run(water(theory="DFT", functional="LDA"), compute=False)   # still pending at quit
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.qproj.h5")
            project.save_workspace(path, ws)
            self.assertEqual(ws.path, path)
            back = project.load_workspace(path, ws.registry, compute=False)
        a, b = back.runs
        self.assertIs(a.status, RunStatus.READY)
        self.assertTrue(a.restored, "no compute: the result came from the file")
        self.assertEqual(a.energy, done.energy)
        self.assertEqual([(c.title, c.text, c.tolerance) for c in a.scf[-1].cells],
                         [(c.title, c.text, c.tolerance) for c in done.scf[-1].cells], "printed text and gates survive")
        self.assertEqual(a.result.record, done.result.record)
        self.assertEqual(a.report("orbitals")["num_occupied"], done.report("orbitals")["num_occupied"])
        self.assertFalse(a.offers("density"), "fields need the live calculation")
        self.assertIs(b.status, RunStatus.FAILED)
        self.assertIn("quit", b.error)
        self.assertEqual(back.path, path)
        a.compute()
        self.assertFalse(a.restored)
        self.assertTrue(a.offers("density"), "a recompute brings the fields back")

    def test_the_view_a_run_was_left_in_comes_back_with_it(self):
        ws = self.ws()
        a = ws.add_run(water())
        b = ws.add_run(water(theory="DFT", functional="LDA"))
        a.view = {"field": "HOMO", "representation": "Wireframe", "iso": 73, "slice": True,
                  "camera": [[1.5, -2.0, 3.25], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]]}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.qproj.h5")
            project.save_workspace(path, ws)
            back = project.load_workspace(path, ws.registry, compute=False)
        self.assertEqual(back.runs[0].view, a.view)
        self.assertEqual(back.runs[1].view, {}, "a run never viewed has no view")
        self.assertEqual(back.runs[0].fields_why_not, "Fake keeps no saved state")

    def test_a_v1_workspace_is_refused_and_the_converter_makes_a_v2_one(self):
        with tempfile.TemporaryDirectory() as d:
            v1, v2 = os.path.join(d, "v1.h5"), os.path.join(d, "v2.h5")
            with h5py.File(v1, "w") as h:
                h.attrs.update(format="qviz-workspace/1", title="old", selected=0)
                rg = h.create_group("runs").create_group("run000")
                rg.attrs.update(label="water", method="LDA", basis="dzvp", symmetry=True, multiplicity=0,
                                energy=np.nan, status="ready")
                rg.create_dataset("numbers", data=np.asarray(WATER[0]))
                rg.create_dataset("positions", data=np.asarray(WATER[1], float))
            with self.assertRaisesRegex(ValueError, "convert_workspace_v1"):
                project.load_workspace(v1, BackendRegistry([FakeBackend()]), compute=False)
            subprocess.run([sys.executable, str(ROOT / "scripts/convert_workspace_v1.py"), v1, v2],
                           check=True, capture_output=True)
            ws = project.load_workspace(v2, BackendRegistry([FakeBackend()]), compute=False)
        s = ws.runs[0].spec
        self.assertEqual((s.physics.theory, s.physics.functional), ("DFT", "LDA"))
        self.assertEqual(s.accuracy.representation, {"basis": "dzvp"})
        self.assertTrue(s.accuracy.scf["impose_symmetry"])


@unittest.skipUnless(SOLID2.capabilities().installed, "the qchem extension is not built (set QCHEM_BUILD)")
class Solid2EndToEnd(unittest.TestCase):
    def ws(self):
        return Workspace("t", registry=BackendRegistry([SOLID2, FakeBackend()]))

    def test_water_HF_dzvp_streams_from_iteration_1_and_lists_its_orbitals(self):
        steps = []
        run = self.ws().add_run(water(accuracy=Accuracy(representation={"basis": "dzvp"})), compute=False)
        self.assertEqual(run.backend_name, "SOLID²", "SOLID² is the default when it can run the spec")
        run.compute(on_step=steps.append)
        self.assertIs(run.status, RunStatus.READY, run.error)
        self.assertEqual(run.energy, steps[-1].energy, "the run's energy is its last row's")
        self.assertEqual(steps[0].iteration, 1)
        self.assertEqual(len(steps), len(run.scf))
        rec = run.result.record
        self.assertFalse([k for k in rec if " state save@" in k], "the save files inside the SCF's run, not as a run of its own")
        self.assertTrue(any("stateSave" in r and "scf" in r for r in rec.values()), "stateSave sits in the SCF run, as rundeck's does")
        rep = run.report("orbitals")
        self.assertEqual(rep["num_occupied"], 5)
        self.assertGreater(rep["num_orbitals"], 5, "virtuals are listed")

    def test_a_live_snapshot_is_the_running_scf_s_density_at_its_next_iteration(self):
        run = self.ws().add_run(water(accuracy=Accuracy(representation={"basis": "dzvp"})), compute=False)
        self.assertEqual(run.snapshot(lambda *a: None), "the run is not running")
        got = []

        def watch(row):
            if row.iteration == 2:
                self.assertIsNone(run.snapshot(lambda it, f, err: got.append((it, f, err)), n=48))
        run.compute(on_step=watch)
        self.assertIs(run.status, RunStatus.READY, run.error)
        self.assertEqual(len(got), 1)
        it, f, err = got[0]
        self.assertIsNone(err)
        self.assertEqual(it, 3, "asked at iteration 2: served on the compute thread at the next one")
        self.assertEqual(f.values.shape, (48, 48, 48))
        self.assertIn("iteration 3", f.name)
        final = run.density(n=48)
        self.assertEqual(f.origin, final.origin, "the same box as the converged density")
        n_snap, n_final = (float(x.values.sum()) * float(np.prod(x.spacing)) for x in (f, final))
        self.assertAlmostEqual(n_snap, n_final, delta=0.02 * n_final,      # a 48^3 grid misses part of the O core either way
                               msg="an iterate holds about the same electrons on this grid as the answer")
        self.assertGreater(float(np.abs(f.values - final.values).max()), 0.0, "an iterate, not the answer")

    def test_an_atom_s_density_is_sampled_live(self):
        """The radial atom's SCF iterate draws live, as a molecule's (Calculation::MakeIterateDensity, a pure virtual since
        2026-12-10): a snapshot asked at iteration 2 arrives at 3, on the converged density's box, and it is an iterate, not the
        answer."""
        run = self.ws().add_run(atom("O", polarized=False), compute=False)
        self.assertIsNone(SOLID2.why_no_snapshot(run.spec))
        got = []

        def watch(row):
            if row.iteration == 2:
                self.assertIsNone(run.snapshot(lambda it, f, err: got.append((it, f, err)), n=48))
        run.compute(on_step=watch)
        self.assertIs(run.status, RunStatus.READY, run.error)
        self.assertEqual(len(got), 1)
        it, f, err = got[0]
        self.assertIsNone(err)
        self.assertEqual(it, 3, "asked at iteration 2: served on the compute thread at the next one")
        self.assertEqual(f.values.shape, (48, 48, 48))
        self.assertIn("iteration 3", f.name)
        self.assertTrue(np.isfinite(f.values).all() and float(f.values.min()) >= -1e-12, "a density is a density")
        # No electron count on the box: the O atom's early iterates swing charge into a diffuse function and back (measured 2026-12-10,
        # 6.1 / 8.0 / 7.7 electrons inside the 5-bohr box at iterations 3 / 4 / 5 on 96^3), so a box count is the SCF path, not the
        # sampler.  The iterate's own N is the library's gate (FacadeMatrix.Cell/Atom_IterateDensityIsSampleable).
        final = run.density(n=48)
        self.assertEqual(f.origin, final.origin, "the same box as the converged density")
        self.assertGreater(float(np.abs(f.values - final.values).max()), 0.0, "an iterate, not the answer")

    def test_a_crystal_s_density_is_sampled_live(self):
        """SolidRun.field over the cell's bounding box: Si's conventional cube holds 8 atoms x 4 valence electrons, so a sampled
        iterate integrates to 32 (measured 32.000000 at 24^3, 15 us/point); a snapshot asked at iteration 2 arrives at 3.  Capped
        at 3 iterations: the converged field is the library's (and a reopened crystal's, test_solid2_deck)."""
        from tests.test_solid2_deck import si_inline
        run = self.ws().add_run(si_inline(max_iter=3), compute=False)
        self.assertIsNone(SOLID2.why_no_snapshot(run.spec))
        got = []

        def watch(row):
            if row.iteration == 2:
                self.assertIsNone(run.snapshot(lambda it, f, err: got.append((it, f, err)), n=24))
        run.compute(on_step=watch)
        self.assertIn("not converged after 3 iterations", run.error)
        it, f, err = got[0]
        self.assertIsNone(err)
        self.assertEqual(it, 3)
        self.assertEqual(f.values.shape, (24, 24, 24), "the fcc cell's bounding box is the conventional cube")
        self.assertAlmostEqual(float(f.values.sum()) * float(np.prod(f.spacing)), 32.0, places=4,
                               msg="every iterate holds the cell's electrons")

    def test_a_crystal_s_homo_and_lumo_are_its_band_edge_band_densities(self):
        """A converged crystal draws its HOMO / LUMO as the VBM / CBM band density (SolidRun.band_density; the user's pick
        2026-12-09): the band-edge level's degenerate set summed, each level counted full, so over the conventional cube (four
        primitive cells) the HOMO's band density holds 4 x sum(weight x 2) of its levels -- Si's VBM is Γ's three-fold p set."""
        from tests.test_solid2_deck import si_inline
        import app_desktop
        run = self.ws().add_run(si_inline(), compute=False)
        run.compute()
        self.assertIs(run.status, RunStatus.READY, run.error)
        self.assertTrue(run.offers("vbm") and run.offers("cbm"), "a converged crystal offers its band edges")
        self.assertFalse(run.offers("vbm_moment"), "an unpolarized crystal has one spin channel")
        levels = run.result.levels
        e_vbm = max(L["e"] for L in levels if L["occ"] > 0)
        edge = [L for L in levels if abs(L["e"] - e_vbm) <= 1e-4]
        homo = run.band("vbm", n=32)
        self.assertEqual(homo.values.shape, (32, 32, 32))
        self.assertGreaterEqual(float(homo.values.min()), -1e-12, "a band density is a density")
        self.assertAlmostEqual(float(homo.values.sum()) * float(np.prod(homo.spacing)), 4 * sum(L["weight"] * 2 for L in edge), places=3)
        self.assertGreater(float(run.band("cbm", n=16).values.max()), 0.0, "an empty band draws: it is counted full")
        W = app_desktop.MainWindow
        self.assertEqual([W._band_key(n) for n in ("HOMO", "LUMO", "HOMO (ρ↑−ρ↓)", "LUMO (ρ↓)", "HOMO-1", "LUMO+2")],
                         ["vbm", "cbm", "vbm_moment", "cbm_down", None, None])

    def test_a_crystal_s_bands_along_its_preset_path(self):
        """A converged crystal's bands along its family's preset path (SolidRun.bands, SolidCalculation::MakeBands; OpenWork item 3):
        Si is fcc, so the fcc path; the bands are the converged density's, so at Γ (a run k-point) they are the run's own Γ levels;
        Si is an insulator, its gap open and its Fermi level at the VBM."""
        from tests.test_solid2_deck import si_inline
        from qviz import bandpaths
        run = self.ws().add_run(si_inline(), compute=False)
        run.compute()
        self.assertIs(run.status, RunStatus.READY, run.error)
        self.assertIsNotNone(run.result.bands, "a converged crystal offers its bands")
        self.assertEqual(bandpaths.guess(run.result.structure.lattice), "fcc")
        corners, labels = bandpaths.corners("fcc", run.result.structure.lattice)
        B = run.result.bands(corners[:3], labels[:3], 2, 8)            # Γ - X - W, two points a segment
        self.assertEqual(B["k"].shape, (5, 3))
        self.assertEqual(B["up"].shape, (5, 8))
        self.assertIsNone(B["down"], "an unpolarized crystal has one channel")
        self.assertEqual([t for t in B["ticks"]], [(0, "Γ"), (2, "X"), (4, "W")])
        self.assertTrue(np.all(np.diff(B["distance"]) > 0))
        gamma = sorted(L["e"] for L in run.result.levels if all(abs(float(x)) < 1e-12 for x in L.get("k", (0, 0, 0))))
        # a Γ level appears once per degenerate partner in the band list; the band pass is at the CONVERGED density, the levels the
        # last Fock's: apart by the SCF's own stop
        for e in gamma[:8]:
            self.assertLess(min(abs(B["up"][0] - e)), 1e-5, f"the Γ level {e} is a band at Γ")
        up = B["edges"][0]
        self.assertTrue(up["gapped"])
        self.assertLess(up["vbm"], up["cbm"])
        self.assertEqual(up["e_fermi"], up["vbm"])
        with self.assertRaises((ValueError, RuntimeError)):           # refused (the binding checks a break before the facade does)
            run.result.bands([[0, 0, 0], [0.5, 0, 0]], [], 2, 4, [1])    # a break past the last corner
        # THE STANDARD PATH (HPKOT on spglib): Si is cF2, Γ-X-U|K-Γ-L-W-X, its jump one tick "U|K" with no arc length across it
        p = run.result.band_path()
        self.assertIn("cF2", p["source"])
        self.assertEqual(p["labels"], ["Γ", "X", "U", "K", "Γ", "L", "W", "X"])
        self.assertEqual(p["breaks"], [2])
        S = run.result.bands(p["corners"], p["labels"], 2, 6, p["breaks"])
        self.assertEqual([t[1] for t in S["ticks"]], ["Γ", "X", "U|K", "Γ", "L", "W", "X"])
        u = S["ticks"][2][0]
        self.assertEqual(S["distance"][u + 1], S["distance"][u], "no arc length across the jump")

    def test_stop_ends_the_scf_at_the_next_iteration(self):
        steps = []
        run = self.ws().add_run(water(accuracy=Accuracy(representation={"basis": "dzvp"})), compute=False)

        def watch(row):
            steps.append(row)
            if row.iteration == 2:
                run.stop()                                     # the Stop button, from the GUI thread
        run.compute(on_step=watch)
        self.assertIs(run.status, RunStatus.FAILED)
        # through the library's run control (lane G 2026-12-12): the SCF ends cleanly at iteration 2's end, in its own words, and the
        # run keeps its result (the last attempt) instead of unwinding
        self.assertTrue(run.error.startswith("stopped by run control"), run.error)
        self.assertIsNotNone(run.result, "a run stopped through its run control keeps its last attempt")
        self.assertEqual([r.iteration for r in steps], [1, 2], "the stop lands at iteration 2's end")

    def test_save_and_stop_saves_the_state_and_a_rerun_continues_from_it(self):
        steps = []
        spec = water(accuracy=Accuracy(representation={"basis": "dzvp"}))
        run = self.ws().add_run(spec, compute=False)
        self.assertEqual(run.save_and_stop(), "the run is not running", "nothing to save before it runs")

        def watch(row):
            steps.append(row)
            if row.iteration == 2:
                self.assertIsNone(run.save_and_stop())         # the Save & stop button, from the GUI thread
        run.compute(on_step=watch)
        self.assertIs(run.status, RunStatus.FAILED)
        self.assertIn("save-and-stop", run.error)
        self.assertEqual([r.iteration for r in steps], [1, 2])
        state = run.result.state_file
        self.assertTrue(state and os.path.exists(state), "the run saved its state where it saves")
        from qviz.backends import solid2_deck
        again = self.ws().add_run(solid2_deck.continued(spec, state), compute=False)   # "Continue from this state"
        again.compute()
        self.assertIs(again.status, RunStatus.READY, again.error)
        self.assertEqual(again.result.provenance["restartedFrom"]["path"], state)

    def test_alpha_max_caps_the_linear_mixing_step(self):
        steps = []
        spec = water(theory="DFT", functional="LDA",
                     accuracy=Accuracy(representation={"basis": "dzvp"}, scf={"mixing_alpha": 0.2, "mixing_alpha_max": 0.3,
                                                                              "max_iter": 4}))
        run = self.ws().add_run(spec, compute=False)
        run.compute(on_step=steps.append)                       # capped: the step each iteration printed is the claim
        alphas = [float(c.text.split()[1]) for r in steps for c in r.cells if c.title == "ρ_mix" and c.text.strip().startswith("Lin")]
        self.assertTrue(alphas, "a linear-mixing run prints its step")
        self.assertAlmostEqual(alphas[0], 0.2)
        self.assertLessEqual(max(alphas), 0.3)

    def test_the_row_is_the_console_s_cells_and_a_capped_run_says_why(self):
        steps = []
        run = self.ws().add_run(water(accuracy=Accuracy(representation={"basis": "dzvp"})), compute=False)
        run.compute(on_step=steps.append)
        self.assertEqual(steps[-1].titles[:5], ("Etotal", "[F,D]", "[F,D]max", "ΔE/E", "‖ΔD‖"), "the molecular HF console's columns")
        fd = steps[-1].cells[1]
        self.assertEqual((fd.scale, fd.tolerance), ("log", gate_defaults(SOLID2._qc)["gate_fd"]))
        self.assertAlmostEqual(steps[-1].value("Etotal"), steps[-1].energy)
        state = {c.title: c for c in steps[-1].cells if c.title in ("ρ_mix", "accel", "cfg")}
        self.assertEqual(set(state), {"ρ_mix", "accel", "cfg"})
        self.assertTrue(all(math.isnan(c.value) for c in state.values()), "solver STATE is table-only: no number to plot")
        self.assertTrue(state["ρ_mix"].text.strip() and state["accel"].text.strip(), "the printed text is kept")
        capped = self.ws().add_run(water(accuracy=Accuracy(representation={"basis": "dzvp"}, scf={"max_iter": 2})))
        self.assertIs(capped.status, RunStatus.FAILED)
        self.assertIn("not converged after 2 iterations", capped.error, "the SCFFailure's reason, through the bridge")
        self.assertIsNone(capped.result.energy_Ha, "a failed SCF hands back no plausible number")

    def test_the_O2_triplet_offers_a_spin_density(self):
        run = self.ws().add_run(molecule("O2", [8, 8], [0, 0, 1.141, 0, 0, -1.141], multiplicity=3,
                                         accuracy=Accuracy(representation={"basis": "dzvp"})))
        self.assertIs(run.status, RunStatus.READY, run.error)
        m = run.spin_density(20)
        self.assertIsNotNone(m)
        self.assertGreater(m.values.max(), 1e-3)

    def test_a_polarized_closed_shell_runs_spin_native_and_has_no_moment(self):
        polarized = RunSpec.from_dict(json.loads(water(accuracy=Accuracy(representation={"basis": "dzvp"})).to_json()))
        d = polarized.to_dict(); d["physics"]["spin"]["polarized"] = True
        run = self.ws().add_run(RunSpec.from_dict(d).validate())
        self.assertIs(run.status, RunStatus.READY, run.error)
        self.assertTrue(run.result.polarized, "both spin channels are listed")
        self.assertLess(np.abs(run.spin_density(16).values).max(), 1e-8)

    def test_a_built_crystal_runs_in_process_through_the_deck(self):
        h = 5.13
        spec = RunSpec.from_dict({
            "label": "Si cell", "structure": {"kind": "crystal", "lattice_bohr": [[0, h, h], [h, 0, h], [h, h, 0]],
                                              "sites": [{"element": "Si", "frac": [0, 0, 0]}, {"element": "Si", "frac": [0.25, 0.25, 0.25]}]},
            "physics": {"theory": "DFT", "functional": "LDA", "core": "pseudopotential", "spin": {"polarized": False}},
            "accuracy": {"kmesh": [1, 1, 1], "scf": {"max_iter": 2},
                         "representation": {"basis": "sipp_sr", "solid2": {"deck": {"solid": {"densityEcut": 20.0}}}}}})
        steps = []
        run = self.ws().add_run(spec, compute=False)
        self.assertEqual(run.backend_name, "SOLID²")
        run.compute(on_step=steps.append)                       # capped: the deck path, not the answer (the library's GPW_Si gates)
        self.assertEqual([r.iteration for r in steps], [1, 2])
        self.assertEqual(steps[0].titles[:4], ("Etotal", "[F,D]", "[F,D]max", "ΔE/E"), "the periodic console's columns")
        # a cell whose stated electron count is not its valence sum: the setup refuses it, in its own words, before any SCF
        bad = RunSpec.from_dict(spec.to_dict() | {"accuracy": {"kmesh": [1, 1, 1], "representation": {
            "basis": "sipp_sr", "solid2": {"deck": {"solid": {"densityEcut": 20.0, "Nelec": 7}}}}}})
        refused, steps = self.ws().add_run(bad, compute=False), []
        refused.compute(on_step=steps.append)
        self.assertIs(refused.status, RunStatus.FAILED)
        self.assertIn("Nelec 7 disagrees with the species", refused.error)
        self.assertEqual(steps, [], "refused at setup: no iteration ran")

    def test_a_crystal_the_deck_cannot_say_is_refused_by_capability_not_by_a_crash(self):
        v = SOLID2.capabilities().can_run(RunSpec.from_dict({
            "label": "Si", "structure": {"kind": "crystal", "lattice_bohr": [[0, 5.13, 5.13], [5.13, 0, 5.13], [5.13, 5.13, 0]],
                                         "sites": [{"element": "Si", "frac": [0, 0, 0]}, {"element": "Si", "frac": [0.25, 0.25, 0.25]}]}}))
        self.assertFalse(v)
        self.assertTrue(any("accuracy.kmesh" in r for r in v.reasons), v.reasons)   # the deck translator's own reason



class Solid2BasisCoverage(unittest.TestCase):
    def test_a_basis_without_a_block_for_an_element_is_the_library_s_refusal_by_name(self):
        from qviz import policyinfo
        from qviz.backends.base import Refused
        be = Solid2Backend()
        pp = molecule("water", *WATER, theory="DFT", functional="LDA", core="pseudopotential",
                      accuracy=Accuracy(representation={"basis": "valence_lowq_vb"}))
        self.assertTrue(be.capabilities().can_run(pp).ok, "the GUI no longer pre-empts the basis reader")
        with self.assertRaises(Refused) as got:
            be.run(be.translate(pp))
        self.assertIn("basis valence_lowq_vb has no block for H", str(got.exception))
        self.assertIn("BasisCoverage", " ".join(f"[{d['name']}]" for d in policyinfo.decisions(got.exception.record)),
                      "the refusal files its policy row, which the Setup Policy box shows")


class TheRunnerStops(unittest.TestCase):
    def test_a_stopped_stream_terminates_the_process(self):
        import time
        from qviz.runner import MpiRunner
        from qviz.workspace import RunStopped

        class Direct(MpiRunner):                               # no mpirun: the stream, not the launcher, is under test
            def argv(self, command):
                return list(command)

        def on_line(line):
            raise RunStopped()
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory() as d, self.assertRaises(RunStopped):
            Direct().run((sys.executable, "-u", "-c", "import time\nwhile True: print('x'); time.sleep(0.05)"),
                         pathlib.Path(d), "p", {}, {}, on_line)
        self.assertLess(time.monotonic() - t0, 5, "terminated, not waited out")

if __name__ == "__main__":
    unittest.main()
