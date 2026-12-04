"""
qviz.backends.solid2_atom -- a spec of kind "atom" as the RADIAL atom facade's options (qchem AtomSetup / AtomCalculation).

The library reads the options in the deck's own spelling (schema 2, `deck::FromJson(json, RunOptions&)`): the shared top-level
keys an atom consumes (spin, model, accuracy, accelerator, seed, xc, pp) and its `atom` block (type, basisPool, N / emin / emax,
exponents, configuration).  A key the atom does not take is the LIBRARY's to refuse, in its own words, never the GUI's to
drop: so the per-code deck block (accuracy.representation.solid2.deck) is merged in as stated.

A PSEUDO-ATOM (physics.core = "pseudopotential") states its set where every kind does, the top-level `pp` (lane A's "Atom
options", qchem main b77b281ec): the crystal's LDA set for the spec's functional.  Its q is the set's own; the structure's charge
is the ion's REAL net charge either way.

The radial atom's orbital basis is its `atom.type`: the spec's shared representation.basis names it ("Slater", "Gaussian",
"BSpline6", ...), the GUI's basis menu offers them for a one-site structure (the user, 2026-11-21: "for a single atom structure the
user should automatically see only atom friendly orbital basis sets").  The menu is the LIBRARY's answer (qviz.basismenu, over
qchem_py.basis_offers); RADIAL_TYPES is its fallback when qchem_py is absent, held equal to it by test.
"""
from __future__ import annotations

import copy
import json
from typing import Optional

from ..spec import RunSpec
from .base import code_block, shared_representation
from .solid2_deck import _PP_SET, LIB_EPS, _merge

#: the radial atom's basis families (deck atom.type), the FALLBACK when qchem_py is absent: the menu itself is the library's
#: answer (qchem_py.basis_offers, qchem::OrbitalBasisOffers), RKB types included with their relativistic note (user ruling Q3).
RADIAL_TYPES = ("Slater", "Gaussian", "BSpline6", "BSpliner6", "Gaussian_RKB", "Slater_RKB")
#: the preset exponent pools (atom.basisPool); the library's default is Medium
POOLS = ("Low", "Medium", "High")
DEFAULT_TYPE = "Slater"           # RunOptions::Atom::type's default

#: the spec's (theory, functional) -> the library's model name (Hamiltonian::Name), as the molecule's
MODELS = {("HF", None): "HF", ("DFT", "LDA"): "LDA", ("DFT", "PADE"): "PADE", ("DFT", "Xalpha"): "Xalpha"}


def radial_type(spec: RunSpec) -> str:
    """The atom's basis family: the shared representation's basis, else the library's default."""
    return shared_representation(spec).get("basis") or DEFAULT_TYPE


def why_not(spec: RunSpec) -> Optional[str]:
    """Why the radial atom cannot run `spec` as stated (None: the library decides the rest)."""
    ph, sc = spec.physics, spec.accuracy.scf or {}
    if (ph.theory, ph.functional if ph.theory == "DFT" else None) not in MODELS:
        return "the radial atom's models are HF, LDA, PADE and Xalpha"
    if radial_type(spec) not in RADIAL_TYPES:
        return f"{radial_type(spec)!r} is not a radial atom basis ({', '.join(RADIAL_TYPES)})"
    if ph.core == "pseudopotential" and not (ph.theory == "DFT" and ph.functional in _PP_SET):
        return f"a pseudo-atom needs a functional with a pseudopotential set ({', '.join(_PP_SET)})"
    if ph.hubbard:
        return "no DFT+U on the radial atom"
    if ph.occupations.smearing not in ("none", "fermi-dirac"):
        return f"smearing {ph.occupations.smearing}: the radial atom smears Fermi-Dirac only"
    if sc.get("impose_symmetry") is False:
        return "the radial atom is spherical by construction: it cannot run unimposed"
    if set(code_block(spec, "solid2")) - {"deck", "threads"}:
        return "the radial atom takes only a deck block (and threads) under representation['solid2']"
    return None


def to_options(spec: RunSpec) -> dict:
    """The atom's options, in the deck's schema-2 spelling (without `state`: the start says where it continues from)."""
    ph, ac = spec.physics, spec.accuracy
    sc = ac.scf or {}
    o: dict = {"schema": 2, "spin": "Polarized" if ph.spin.polarized else "UnPolarized",
               "model": MODELS[(ph.theory, ph.functional if ph.theory == "DFT" else None)],
               "atom": {"type": radial_type(spec)}}
    if ac.epsilon_Ha_per_atom != LIB_EPS:
        o["accuracy"] = ac.epsilon_Ha_per_atom
    if ph.core == "pseudopotential":
        o["pp"] = _PP_SET[ph.functional]                 # the top-level set, as a molecule's and a crystal's; q is the set's own
    if sc.get("accelerator") and sc["accelerator"] != "Auto":
        o["accelerator"] = sc["accelerator"]
    if sc.get("seed"):
        o["seed"] = sc["seed"]
    if ph.occupations.smearing == "fermi-dirac":            # the deck's one-stage scf block: the bridge reads it as a deck does
        o["scf"] = {"smearingkT": float(ph.occupations.kT_Ha)}
    deck = copy.deepcopy(code_block(spec, "solid2").get("deck") or {})
    deck.pop("state", None)
    return _merge(o, deck)


def options_text(spec: RunSpec) -> str:
    return json.dumps(to_options(spec), sort_keys=True)


def resolved(spec: RunSpec) -> dict:
    """The settings a person reads beside the run."""
    o = to_options(spec)
    a = o.get("atom") or {}
    q = spec.structure.charge
    return {"facade": "the radial atom (spherical; radial bases, blocked by l)",
            "ion": (f"charge {q:+d}" + ("" if o.get("pp") else f" ({spec.num_electrons} electrons)")) if q else "neutral",
            "core": f"pseudopotential {o['pp']} (valence electrons only)" if o.get("pp") else "all-electron",
            "basis": f"{a.get('type')} radial, pool {a.get('basisPool', 'Medium (default)')}"
                     + (f", N={a['N']}" if a.get("N") else ""),
            "model": o["model"],
            "spin": ("polarized" if o["spin"] == "Polarized" else "unpolarized")
                    + ", configuration " + (a.get("configuration") or "Hund's rules (the library's)"),
            "ε": f"{o.get('accuracy', LIB_EPS):g} Ha/atom" + (" (stated)" if "accuracy" in o else " (the library's default)"),
            "accelerator": o.get("accelerator", "Auto (the facade's policy)"),
            "occupations": f"Fermi-Dirac, kT = {o['scf']['smearingkT']:g} Ha" if "smearingkT" in (o.get("scf") or {})
                           else "integer (the configuration's fill)"}
