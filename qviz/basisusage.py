"""
qviz.basisusage -- how much of the occupied space each basis function carries, iteration by iteration: the library's own
record of an SCF's basis usage, joined to the labels of the basis it ran in.  This module only reads; nothing is recomputed.

Where the record files them (lane B, main ff35c4564; CleanCode D-USAGE-LABELS):
- each SCF files `scf.basisUsage` one level into the scope that ran it: `usage` (the last fill's rows {irrep, index, pop})
  and `usageHistory` ({irreps, every, iterations, pop[iteration][block][function]}, pop rounded to 1e-4);
- the build files the basis's labels ONCE, as `basis.functions`: {spatial block label: [{index, l, sites, elements, exponents}]}
  or the string "none" for a block it cannot name.  A usage block's irrep is that label plus a spin arrow (↑ / ↓) when the run
  is polarized: strip the arrow to find the block's labels.

The run's answer is its LAST SCF (scfresults' rule): a grid pilot's re-convergence files its own usage first.  Reference runs
(a pilot's or an audit's comparison) are not the run's and are skipped.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .scfresults import is_reference

SPIN_ARROWS = ("↑", "↓")
L_NAMES = "spdfghik"


def _spatial(irrep: str) -> str:
    """A usage block's key in basis.functions: its irrep label less the spin arrow."""
    for a in SPIN_ARROWS:
        if irrep.endswith(a):
            return irrep[: -len(a)]
    return irrep


def _last(record: Optional[dict], key: str, parent: str) -> Optional[dict]:
    """The last `key` filed directly under a `parent` scope, in run sequence, in the record's own runs (not its references)."""
    found: list = []

    def walk(x, up: str):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == key and up == parent:
                    found.append(v)
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, up)
    for name, run in (record or {}).items():
        if isinstance(run, dict) and not is_reference(name, run):
            walk(run, "")
    return found[-1] if found else None


@dataclass
class Function:
    """One basis function: its block and index, and what the build said it is (None fields: the block has no labels)."""
    irrep: str
    index: int
    l: Optional[int] = None
    sites: list = field(default_factory=list)
    elements: list = field(default_factory=list)
    exponents: list = field(default_factory=list)

    def label(self) -> str:
        """A short row label: block, index, then centre and shell when the build named them."""
        head = f"{self.irrep} #{self.index}"
        if self.l is None:
            return head
        where = ",".join(f"{e}{s + 1}" for e, s in zip(self.elements, self.sites)) or "?"
        lname = L_NAMES[self.l] if 0 <= self.l < len(L_NAMES) else f"l={self.l}"
        alpha = f" α={min(self.exponents):.3g}" if self.exponents else ""
        return f"{head}  {where} {lname}{alpha}"


@dataclass
class Usage:
    """An SCF's basis usage: one row per function (in the record's block order), the last fill's populations, and the history."""
    functions: list[Function]
    final: list[float]
    iterations: list[int]
    history: list[list[float]]          # history[iteration][function], the functions flattened in block order
    every: int = 1


def basis_usage(record: Optional[dict]) -> Optional[Usage]:
    """The run's basis usage joined to its labels; None when no SCF filed any (a Build alone, or a record saved before it)."""
    bu = _last(record, "basisUsage", "scf")
    if not isinstance(bu, dict) or not bu.get("usage"):
        return None
    labels = _last(record, "functions", "basis") or {}
    fns, final = [], []
    for u in bu["usage"]:
        irrep, i = u["irrep"], int(u["index"])
        rows = labels.get(_spatial(irrep))
        lab = rows[i] if isinstance(rows, list) and i < len(rows) else {}
        fns.append(Function(irrep, i, lab.get("l"), list(lab.get("sites") or []), list(lab.get("elements") or []),
                            list(lab.get("exponents") or [])))
        final.append(float(u["pop"]))
    h = bu.get("usageHistory") or {}
    history = [[float(p) for block in it for p in block] for it in h.get("pop") or []]
    history = [row for row in history if len(row) == len(fns)]      # a history whose blocks do not match the rows is not drawn
    return Usage(fns, final, [int(i) for i in h.get("iterations") or []][: len(history)], history, int(h.get("every") or 1))


def summary(u: Optional[Usage], unused: float = 1e-3) -> str:
    """One line for the agent and the Basis tab: how many functions carry almost nothing in the final fill."""
    if u is None:
        return "no basis usage yet (an SCF files it; a Build alone does not)"
    idle = sum(1 for p in u.final if p < unused)
    return (f"{len(u.final)} functions, {idle} carry under {unused:g} electrons in the last fill"
            + (f"; history over {len(u.iterations)} iteration(s)" if u.iterations else ""))
