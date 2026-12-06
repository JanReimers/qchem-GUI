"""
qviz.gridinfo -- the grids a spec's ε resolves to: what is PLANNED (read from the spec and the back end's ε rules, no
library call) and what was BUILT (read from the library's own run record, report::GlobalReport, as qchem_py.report()
hands it back).

The record is the library speaking for itself: the Hamiltonian's build files under the run's "hamiltonian" section (the
XC and PP meshes, and under each term that needs one its fit basis, mesh or raster), the solid's density ladder and grid
audits under "grids", the seed's and the mixer's own fit grids under "seedDensity" and "densityMixer", and the molecular
XC mesh's point count under "folds".  This module only picks rows out of it; it never re-derives a grid.

The record comes from a run, or from SOLID²'s Build (every pre-SCF step, no SCF: Solid2Backend.build).
"""
from __future__ import annotations

from typing import Optional

from .backends import solid2_deck
from .backends.solid2 import code_block, mesh_for
from .scfresults import is_reference
from .spec import RunSpec

#: A COULOMB FIT HAS NO INTEGRATION GRID (the user, 2026-11-11: "any Coulomb fit (to any fit basis set) has no *integration*
#: grid.  Sometimes the fit basis set looks like a grid (PW G ball, delta function) but that is a fit basis detail").  So the
#: Grids tab never lists the Hartree fit: its basis -- A1_coul Gaussians, a G ball, δ points -- is reported with the fit bases
#: on the Basis tab (coulomb_fit_details).

LADDER_COLUMNS = ("Level", "FFT grid", "Ecut (Ha)", "G vectors", "Role")


def fold_rows(node) -> list[dict]:
    """Every fold row under \a node, in filing order: each builder files its own `folds` rows [{site, ops, raw, reps, factor}] in
    its own scope (lane B's A2, main d5ac998fc), so a reader SEARCHES the section it cares about (a run's `hamiltonian`, a seed)
    instead of reading one run-root list.  `ops` = the ops the DENSITY is averaged over (0 = none); a mesh's own invariance is
    its `pointGroupOps`."""
    out: list[dict] = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "folds" and isinstance(v, list):
                    out.extend(r for r in v if isinstance(r, dict))
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(node)
    return out


def planned(spec: RunSpec) -> list[str]:
    """What the spec asks for, before anything is built: the molecular XC mesh, or a crystal's k-mesh and density Ecut."""
    st, ph, ac = spec.structure, spec.physics, spec.accuracy
    if st.kind == "atom":
        if not (ph.theory == "DFT" or ph.core == "pseudopotential"):
            return ["no XC mesh: Hartree-Fock exchange is analytic"]
        return ["XC mesh: the radial atom's own (radial points only; the library's default) -- Build (or Run) shows it"]
    if st.kind == "molecule":
        if not (ph.theory == "DFT" or ph.core == "pseudopotential"):
            return ["no XC mesh: Hartree-Fock exchange is analytic",
                    "Hartree: analytic four-centre integrals, no mesh"]
        own = code_block(spec, "solid2")
        mr, ma = mesh_for(ac.epsilon_Ha_per_atom)
        mr, ma = int(own.get("mesh_radial", mr)), int(own.get("mesh_angular", ma))
        why = "stated" if own else f"from ε = {ac.epsilon_Ha_per_atom:g} Ha/atom (provisional rule)"
        return [f"XC mesh: {mr} radial × Lebedev {ma} per atom, Becke-partitioned ({why})"]
    deck = solid2_deck.to_deck(spec)
    k = deck.get("kmesh", [1, 1, 1])
    ecut = (deck.get("solid") or {}).get("densityEcut")
    return [f"k-mesh: {k[0]}×{k[1]}×{k[2]}",
            f"density Ecut: {ecut:g} Ha (stated)" if ecut else "density Ecut: the library's floor (cutoff factor × the basis's tightest exponent)"]


def _runs(record: dict, build: bool) -> list[dict]:
    """The record's build runs or its SCF run, picked by the scopes each holds: an SCF run files its `scf` (the facade's
    header, then each result one level in); a build files what it built (basis, hamiltonian, seedDensity, grids) and no `scf`.
    The SCF run is the last filed: an earlier one is a helper's (a +U crystal's pseudo-atom SCFs file a basis and gates of
    their own).  Reference runs (a pilot's or audit's) are skipped; a state save files inside its SCF run (`stateSave`)."""
    out = []
    for key, run in (record or {}).items():
        if not isinstance(run, dict) or is_reference(key, run):
            continue
        if ("scf" not in run and "result" not in run) == build:     # a root `result`: an SCF run saved before A1
            out.append(run)
    return out if build else out[-1:]


def _section(record: Optional[dict], name: str) -> dict:
    """A section of the record, from its SCF run when that filed it, else from its build run ({}: not filed).  The SCF run's is
    the one that RAN: the raster pilot raises a crystal's grids after the build (cutoffFactor, rasters), and only the SCF run
    files the raised ones; before the SCF (a Build alone, or a run still in setup) the build run's are all there is."""
    for build in (False, True):
        for run in _runs(record, build):
            if run.get(name):
                return run[name]
    return {}


def grid_pilot(run: dict) -> dict:
    """A run's grid pilot ({}: none ran): `gridPilot` in every facade, its `sizes` naming the grid it sized (atomRadial | xcMesh
    | rasters; lane B's B4).  A record saved before B4 named the solid's rasterPilot (still read)."""
    return run.get("gridPilot") or run.get("rasterPilot") or {}


#: a record saved before the term-name ruling (D-REPORT-TREE-REVIEW D4, user 2026-12-04) named the Coulomb term's section
#: "Hartree" and carried no `operator`; these are the pre-ruling keys, read for saved workspaces only
_PRE_D4 = {"Vee": "Hartree", "Vxc": "Vxc_DFT"}


def term_sections(h: Optional[dict], operator: str) -> list[tuple[str, dict]]:
    """A Hamiltonian report's term sections for one OPERATOR ("Vee", "Vxc"), as (section name, section).  Each term files under its
    own rule name (`<Operator>_<Qualifier>[_<Variant>]`, the qualifier naming what distinguishes the formula: Vee_Exact, Vee_Fit, Vee_Fit_Dunlap, Vxc_DFT; user ruling D4, 2026-12-04) with
    `operator` inside, so a reader finds "the Coulomb term" without branching on the route."""
    h = h or {}
    found = [(k, v) for k, v in h.items() if isinstance(v, dict) and v.get("operator") == operator]
    old = _PRE_D4.get(operator)
    if not found and old and isinstance(h.get(old), dict):
        found = [(old, h[old])]
    return found


def term_section(h: Optional[dict], operator: str) -> tuple[str, dict]:
    """The one term section for \a operator (its name and its facts), or ("", {}) when the Hamiltonian has none."""
    found = term_sections(h, operator)
    return found[0] if found else ("", {})


#: the record's sections about grids, by key: a molecule files no "grids" at all
GRID_SECTIONS = ("hamiltonian", "grids", "seedDensity", "densityMixer")


def basis_elements(record: Optional[dict]) -> list[dict]:
    """The orbital basis's shells per element as the library read them while it built the basis (basis.elements:
    [{element, Z, atoms, shells "3s 2p 1d", nFunctions per atom}]; a crystal's too, the trimmed basis after autoTrim); [] when
    not filed (no build yet)."""
    for build in (False, True):        # the run that built the basis filed them (an SCF's usage files under its scf)
        for run in _runs(record, build):
            if (run.get("basis") or {}).get("elements"):
                return run["basis"]["elements"]
    return []


def fit_bases(record: Optional[dict]) -> list[dict]:
    """The fit bases the Hamiltonian built, as its terms file them ([]: none filed)."""
    h = _section(record, "hamiltonian")
    own = [f for op in ("Vee", "Vxc") for _, t in term_sections(h, op) for f in t.get("fitbasis") or []]
    seed = _section(record, "seedHamiltonian")         # the seed's own Hamiltonian (a molecule's: its Coulomb term on A1_coul)
    return own + [f | {"role": "seed's " + f.get("role", "fit")} for op in ("Vee", "Vxc")
                  for _, t in term_sections(seed, op) for f in t.get("fitbasis") or []]


def _fit_fact(term: dict, key: str):
    """A fact a term's fit filed about itself (its densityFit / coulombFit / auxiliaryFit / vxcFitGrid): inside the term's own
    `fitbasis` row since lane B's B3 (the row opens before the fit builds); a record saved before B3 filed it beside the row."""
    for row in term.get("fitbasis") or []:
        if isinstance(row, dict) and key in row:
            return row[key]
    return term.get(key)


def coulomb_fit_details(record: Optional[dict]) -> list[str]:
    """The Coulomb fit as its FIT BASIS (for the Basis tab), from the term's own record: the Gaussian (Dunlap) route's
    analytic 3-centre integrals, the δ points or multipoles a stated mesh route fits on (the Vee term's coulombFit), or a
    crystal's plane-wave density fit (its G ball on a raster).  None of these is an integration grid."""
    h = _section(record, "hamiltonian")
    name, hartree = term_section(h, "Vee")
    out = [f"{name}: {hartree['coulombRoute']} (no fit)"] if hartree.get("coulombRoute") and not hartree.get("fitbasis") else []
    route = _fit_fact(hartree, "coulombFit")
    aux = _fit_fact(hartree, "auxiliaryFit") or _fit_fact(hartree, "nonlinearMesh")   # the δ points: the fit's own mesh (a radial atom's Hartree mesh)
    if route:
        out.append(f"Hartree ρ fit: {route} functions" + (f" at {_mesh_line('', aux)[2:]}" if aux and "points" in aux else ""))
    elif hartree.get("fitbasis") and not _fit_fact(hartree, "densityFit"):
        out.append("Hartree ρ fit: projected by analytic 3-centre Coulomb integrals (no grid)")
    for what, f in (("Hartree ρ fit", _fit_fact(hartree, "densityFit")), ("seed's ρ fit", _section(record, "seedDensity").get("densityFit"))):
        if f and "N" in f:
            n = f["N"]
            out.append(f"{what}: its plane waves sampled {f.get('kind', '')} {n[0]}×{n[1]}×{n[2]} = "
                       f"{f.get('points', n[0] * n[1] * n[2]):,} points" + (f", spacing {f['dr'][0]:.3f} bohr" if f.get("dr") else ""))
    return out


def _mesh_line(what: str, m: dict) -> str:
    """One mesh as its report states it: atom-centred (radial × directions) or uniform (N)."""
    if str(m.get("angular", "")).startswith("none"):     # the radial atom's mesh: "none (radial-only)", nDirs 1
        return f"{what}: {m.get('kind', 'Becke')}, radial only, {m.get('nRadial', m.get('radial'))} radial ({m.get('radial', '')}) = {m['points']:,} points"
    if "nDirs" in m:
        return (f"{what}: {m.get('kind', 'Becke')}, {m.get('natom', '?')} atoms × {m.get('nRadial', m.get('radial'))} radial"
                f" × {m['nDirs']} directions (Lebedev L={m.get('L', '?')}) = {m['points']:,} points"
                + (f", {m['dropped']:,} dropped" if m.get("dropped") else ""))
    n = m.get("N")
    return f"{what}: {m.get('kind', '')} " + (f"{n[0]}×{n[1]}×{n[2]} " if n else "") + f"= {m['points']:,} points"


def built(record: Optional[dict]) -> tuple[list[str], list[tuple]]:
    """(summary lines, density-ladder rows) from a run record; ([], []) when it holds no grids."""
    if not record:
        return [], []
    lines, rows = [], []
    h, g = _section(record, "hamiltonian"), _section(record, "grids")
    vxc = term_section(h, "Vxc")[1]
    q = h.get("nonlinearMesh") or {}
    for what, m in (("XC mesh", q), ("PP mesh", h.get("ppQuadrature")), ("Vxc fit mesh", _fit_fact(vxc, "auxiliaryFit"))):
        if m and "points" in m:                 # each integration mesh's own report (a Coulomb fit has none: see the top)
            lines.append(_mesh_line(what, m))
    xc = next((r for r in fold_rows(vxc) if r.get("site") == "XC mesh" and r.get("ops")), None)
    if xc and lines and lines[0].startswith("XC mesh"):    # the XC term's own fold row: the density averaged over ops
        lines[0] += f", {xc['reps']:,} after the {xc['ops']}-operation fold"
    if "densityEcut" in g:                      # {value, source: stated | floor}; a run saved before lane B's 4303815f6: the floor, a number
        de = g["densityEcut"] if isinstance(g["densityEcut"], dict) else {"value": g["densityEcut"], "source": "floor"}
        lines.append(f"density Ecut: {de['value']:g} Ha (stated)" if de.get("source") == "stated" else
                     f"density Ecut floor: {de['value']:g} Ha (cutoff factor {g.get('cutoffFactor', 0):g})")
    if "raster" in g:                           # the demands (0 = the ball's own), and who set them: grids.rasterSource (lane G, 2026-11-07)
        r, src = g["raster"], g.get("rasterSource")
        xs = (r.get("x", 0), r.get("vlocX", 0), r.get("xcX", 0))
        what = "the ball's own" if not any(xs) else "x(density, V_long, XC) = (" + ", ".join(f"{x:.3g}" if x else "ball" for x in xs) + ")"
        piloted = any(grid_pilot(run) for b in (False, True) for run in _runs(record, b))
        if src == "pilot" and not piloted:      # a Build stops before the pilot: ε has not sized these yet (GUI item 28)
            lines.append(f"rasters: {what} for now -- ε sizes them in the raster pilot at the start of Run (Build stops before it)")
        else:
            lines.append(f"rasters: {what}" + (f" ({RASTER_SOURCES.get(src, src)})" if src else ""))
    if q.get("kind") and "points" not in q:
        lines.append(f"nonlinear mesh: {q['kind']}")
    mixer = _section(record, "densityMixer")    # the mixer mixes on the density's G-ball fit (lane B V-MIXER-GBALL, qchem 94c6d49fe);
    mixfit = ("mixer's ρ fit", mixer["densityFit"]) if "densityFit" in mixer else ("mixer's Vxc fit", mixer.get("vxcFitGrid"))  # older runs
    for what, f in (("Vxc fit", _fit_fact(vxc, "vxcFitGrid")), mixfit):
        if f and "N" in f:
            n = f["N"]
            lines.append(f"{what}: {f.get('kind', '')} {n[0]}×{n[1]}×{n[2]} = {f.get('points', n[0] * n[1] * n[2]):,} points"
                         + (f", spacing {f['dr'][0]:.3f} bohr" if f.get("dr") else ""))
    for k, a in g.items():
        if isinstance(a, dict) and "status" in a:
            lines.append(f"{'⚠ ' if a['status'] != 'OK' else ''}audit {a.get('term', k)}: {a['status']}")
    for L in g.get("ladder") or []:
        n = L["N"]
        rows.append((L["level"], f"{n[0]}×{n[1]}×{n[2]}", f"{L['ecut']:g}", L["nG"], L["role"]))
    return lines, rows


def conditioning(record: Optional[dict]) -> list[str]:
    """Overlap conditioning from a record's basis section, one row per block (S has no spin; a crystal's blocks are per k), under
    a verdict line (OK / near-singular) and the library's facts on the whole: the vet-stage trim (basisTrim: the shells it removed,
    S's min eigenvalue before -> after) and the redundant functions a pivoted Cholesky would drop (basis.redundant: a report,
    nothing removed).  Below the library's floor is a run to look at, not a wrong one."""
    out = []
    for build in (True, False):
        for run in _runs(record, build):
            basis = run.get("basis") or {}
            whole = basis.get("conditioning") or {}
            for b in basis.get("perIrrep") or []:
                if "lambdaMin" in b:
                    out.append(f"{b['irrep'].strip()}: {b['nFunctions']} functions, S min eigenvalue {b['lambdaMin']:.3e}, "
                               f"condition number {b['cond']:.3g}"
                               + ("  ⚠ near-linear dependence" if b["lambdaMin"] < whole.get("floor", 0.0) else ""))
            if out and whole:
                out.insert(0, f"worst: S min eigenvalue {whole['lambdaMin']:.3e} at {whole['lambdaMinAt'].strip()}, condition number "
                              f"{whole['cond']:.3g} at {whole['condAt'].strip()}; {whole['wouldDrop']} function(s) would drop "
                              f"at floor {whole['floor']:g}")
            if out and "nFunctions" in basis:
                out.insert(0, f"{basis['nFunctions']} functions" + (f" ({basis['name']})" if basis.get("name") else ""))
            trim = run.get("basisTrim") or {}
            if trim:                            # the vet stage REMOVED shells: which, and S before -> after (its own record)
                gone = [p["removes"] for p in trim.get("passes") or []]
                out.append(f"trimmed at orthoTol {trim['orthoTol']:g}: " + ("; ".join(gone) if gone else "nothing to remove")
                           + f" -- S min eigenvalue {trim['lambdaMinBefore']:.3e} → {trim['lambdaMinAfter']:.3e}")
            redundant = basis.get("redundant")
            if redundant:                       # a REPORT: what a pivoted Cholesky would drop; nothing was removed
                out.append(f"⚠ {len(redundant)} function(s) redundant (a pivoted Cholesky would drop them; nothing removed): "
                           + ", ".join(f"{r['irrep'].strip()} #{r['index']}" for r in redundant[:8]) + (" …" if len(redundant) > 8 else ""))
            if out and whole:                   # the verdict the person asked for: is this basis good to go?
                ok = whole.get("wouldDrop", 0) == 0 and whole.get("lambdaMin", 0.0) >= whole.get("floor", 0.0)
                out.append("✓ conditioning OK: no function near-dependent at the floor" if ok else
                           "⚠ near-singular: " + ("pick a trim (Basis tab: Trim near-dependent shells) and Build again" if not trim
                                                     else "still near-dependent after the trim"))

            if out:
                return out
    return out


# -- the grids a run settled, as deck keys, and whether a re-run reproduced them ---------------------------------------
def restate(record: Optional[dict]) -> tuple[Optional[dict], bool]:
    """(the deck keys that restate the run's grids, whether the pilot settled) from its gridPilot section (None: no pilot).
    Not settled still restates THIS run's grids, but not grids that met the target."""
    for run in reversed(_runs(record, False) + _runs(record, True)):
        pilot = grid_pilot(run)
        if pilot.get("restate"):
            return pilot["restate"], bool(pilot.get("settled"))
    return None, False


def restated_by(deck: dict, keys: dict) -> bool:
    """Whether a deck states every key of `keys` with its value: the deck restates those grids."""
    return all(restated_by(deck.get(k) or {}, v) if isinstance(v, dict) and isinstance(deck.get(k), dict)
               else deck.get(k) == v for k, v in keys.items())


#: what "the same grids" means: the grids section and the meshes the Hamiltonian was built on (a restated run converges
#: COLD, so its energy agrees with the pilot's only to the SCF's gate: the grids are what must be identical)
GRID_FACTS = (("grids", None), ("hamiltonian", "nonlinearMesh"), ("hamiltonian", "ppQuadrature"))
#: entries of the grids section that report WORK done on the grids, not the grids: boxTasks (the collocation's task count) is
#: filed root-anchored by the evaluator into whichever run is open, so one run of two identical grids may lack it
#: and rasterSource says WHO set the rasters, not what they are: a deck restating a pilot's rasters states the same grids
NOT_GRIDS = ("boxTasks", "rasterSource")

#: grids.rasterSource, in words
RASTER_SOURCES = {"stated": "stated", "calibration": "from the stated calibration", "pilot": "sized by the pilot",
                  "savedState": "from the saved state", "conditioning": "raised for the overlap's conditioning"}


def grid_differences(a: Optional[dict], b: Optional[dict]) -> list[str]:
    """The paths where two records' grids differ ([] = the same grids).  A restated value is the same grid as the derived one
    it restates: an entry {value, source, ...} compares by its value."""
    def facts(rec):
        out = {}
        for sec, key in GRID_FACTS:
            v = _section(rec, sec)
            out[sec if key is None else f"{sec}.{key}"] = {k: x for k, x in v.items() if k not in NOT_GRIDS} if key is None else v.get(key)
        return out

    def chosen(v):                                 # {value, source: derived | stated | floor, ...}: the grid is the value, not how it was chosen
        return isinstance(v, dict) and "value" in v and "source" in v

    def diff(x, y, path):
        if chosen(x) or chosen(y):                 # either side may be a saved run's bare number (densityEcut before lane B's 4303815f6)
            x, y = (x["value"] if chosen(x) else x), (y["value"] if chosen(y) else y)
        if isinstance(x, dict) and isinstance(y, dict):
            return [p for k in sorted(set(x) | set(y)) for p in diff(x.get(k), y.get(k), f"{path}.{k}" if path else k)]
        return [] if x == y else [path]
    return diff(facts(a), facts(b), "")
