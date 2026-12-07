"""
qviz.seedinfo -- the density each SCF of a run STARTED from, as its run record states it.

The library files a `seed` object one level into the scope that built the SCF (doc/OpenWork.md, "The run report never files the SEED
a run took"; the caller sets the scope, the seeding code writes into it):
    {role: Guess | ExactResume | WorkingDensity | Adopted,
     strategy?: SAD | IonicSAD | Uniform | CoreGuess, default?: true,     -- a Guess: what was built (default = nothing was stated)
     polarized?: bool, formalCharges?: [q per site], siteSpins?: [+1|-1 per site],
     restoredFrom?: {path, exact, warm: [difference, ...], maxDisplacement, electrons}}
A run holds one per SCF it built (a raster pilot's re-convergence, each geometry step), in run sequence.  This module only reads
that contract; it never works the seed out from the spec (the Setup tab's "Auto: ..." names the deck default before a run; after
one, this is what the run actually took).
"""
from __future__ import annotations

import os
from typing import Optional

from .scfresults import is_reference


def seeds(record: Optional[dict]) -> list[dict]:
    """Every `seed` object in the record's own runs (a reference run's are skipped), in run sequence."""
    out: list[dict] = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "seed" and isinstance(v, dict) and "role" in v:
                    out.append(v)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for key, run in (record or {}).items():
        if not (isinstance(run, dict) and is_reference(key, run)):
            walk(run)
    return out


def _signed(xs) -> str:
    return " ".join(f"{x:+d}" if x else "0" for x in xs)


def line(seed: dict) -> str:
    """One seed as the user reads it."""
    role = seed.get("role", "?")
    src = seed.get("restoredFrom") or {}
    name = os.path.basename(src.get("path") or "") or "a saved state"
    if role == "Guess":
        text = seed.get("strategy", "?") + (" (the default)" if seed.get("default") else "")
        extra = []
        if seed.get("formalCharges"):
            extra.append("charges " + _signed(seed["formalCharges"]))
        if seed.get("siteSpins"):
            extra.append("spins " + _signed(seed["siteSpins"]))
        elif seed.get("polarized"):
            extra.append("polarized")
        return text + (f": {', '.join(extra)}" if extra else "")
    if role == "ExactResume":
        return f"restored {name}: an exact resume"
    if role == "Adopted":
        return f"adopted the converged orbitals of {name}"
    if role == "WorkingDensity":
        if not src:
            return "the density carried from the previous SCF"
        warm = src.get("warm") or []
        moved = src.get("maxDisplacement") or 0.0
        return f"restored {name}: a warm start ({len(warm)} difference{'s' if len(warm) != 1 else ''}" \
            + (f", atoms moved up to {moved:.3g} bohr" if moved > 0.0 else "") + ")"
    return role


def lines(record: Optional[dict]) -> list[str]:
    """One line per SCF the run built, in run sequence; a line two SCFs repeat is listed once."""
    out: list[str] = []
    for s in seeds(record):
        t = line(s)
        if t not in out:
            out.append(t)
    return out
