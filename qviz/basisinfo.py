"""
qviz.basisinfo -- what a spec's orbital basis IS, before any SCF.  The shells on each element, its size and the overlap's
conditioning are the library's own record (a Build's or a run's basis section: basis.elements, gridinfo.conditioning), never
recomputed here -- for a crystal too since qchem f9903af40 (lane B, 2026-12-02): its rows describe the basis the run uses, the
TRIMMED one after basis.autoTrim, which a parse of the .bsd file could not.

A small S eigenvalue is a near-linear dependence: diffuse functions on neighbouring atoms spanning almost the same
space.  The condition number s_max/s_min says how much the SCF's orthogonalization amplifies round-off.
"""
from __future__ import annotations

from typing import Optional

from . import gridinfo
from .backends.solid2 import basis_for
from .spec import RunSpec


def basis_name(spec: RunSpec) -> str:
    """The basis SOLID² will use: the stated one, else its ε rule's (an atom's: its radial family, solid2_atom)."""
    if spec.structure.kind == "atom":
        from .backends.solid2_atom import radial_type
        return radial_type(spec)
    return (spec.accuracy.representation or {}).get("basis") or basis_for(spec.accuracy.epsilon_Ha_per_atom)


def basis_file(spec: RunSpec) -> Optional[str]:
    """The downloaded .bsd a spec runs on (representation['solid2']['basis_file'], qviz.bse), None for a shipped basis."""
    return ((spec.accuracy.representation or {}).get("solid2") or {}).get("basis_file")


def element_rows(spec: RunSpec, record: Optional[dict] = None) -> list[tuple[str, int, str, int]]:
    """(element, atoms of it, contracted shells like "3s 2p 1d", functions per atom) per element: the library's own rows
    (basis.elements) from \a record (a Build's or a run's), for a molecule and a crystal alike.  With no record yet there are none
    (summary() says Build fills them): the GUI reads no basis file of its own."""
    return [(r["element"], r["atoms"], contractions_of(r), r["nFunctions"]) for r in gridinfo.basis_elements(record)]


def contractions_of(row: dict) -> str:
    """A basis.elements row's contractions per l ("3s 2p 1d").  The library files them as "contractions" since V-NO-SHELL
    (2026-12-07, "shell" is refused in names); a report banked before that says "shells".  "" when the row has neither."""
    return row.get("contractions", row.get("shells", "")) or ""


def fits(spec: RunSpec, record: Optional[dict]) -> list[str]:
    """The Basis tab's other bases -- what the run fits ρ (Hartree) and Vxc in -- as the record files them
    (hamiltonian.<term>.fitbasis: [{role, name, nFunctions, elements}]).  Hartree-Fock has none: its Coulomb and exchange are analytic."""
    ph = spec.physics
    if spec.structure.kind != "crystal" and not (ph.theory == "DFT" or ph.core == "pseudopotential"):
        return ["fit bases: none -- Hartree-Fock's Coulomb and exchange are analytic four-centre integrals"]
    got = gridinfo.fit_bases(record)
    if not got:
        return ["fit bases (Hartree ρ fit, Vxc fit): Build (or Run) fills this from the library's record"]
    return [f"{f.get('role', 'fit')}: {f.get('name', '?')}" + (f", {f['nFunctions']} functions" if "nFunctions" in f else "")
            + _fit_shells(f) for f in got] + gridinfo.coulomb_fit_details(record)


def _fit_shells(row: dict) -> str:
    """A fit basis's shells per element, as it read them from its file while it built: they file inside its own fitbasis row
    (lane B's B3; "" when it files none, e.g. a plane-wave fit)."""
    els = [e for e in row.get("elements") or [] if isinstance(e, dict) and contractions_of(e)]
    return " (" + "; ".join(f"{e.get('element', '?')}: {contractions_of(e)}" for e in els) + ")" if els else ""


def summary(spec: RunSpec) -> list[str]:
    """The Basis tab's lines before the library has built this spec: its conditioning is the build's own record
    (basis.perIrrep, gridinfo.conditioning), so Build (or Run) fills them."""
    name = basis_name(spec)
    if spec.structure.kind == "atom":
        return [f"{name} radial basis (the radial atom: blocked by l, m analytic): Build (or Run) shows its functions per l "
                "and the overlap's conditioning"]
    if spec.structure.kind != "molecule":
        return [f"{name}: Build (or Run) shows the shells per element, the function count and the overlap's conditioning "
                "(a crystal's is per k: the [basis trim] report)"]
    return [f"{name}: Build (or Run) shows the shells per element, the function count and the overlap's conditioning per irrep"]
