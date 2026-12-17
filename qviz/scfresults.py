"""THE ONE READER of a run report's SCF results (user ruling 2026-12-03, relayed by the controller): a run's report has NO root
`result`.  Each SCF files its `result` one level into the scope that ran it -- the run's own SCF, each raster-pilot re-convergence,
each geometry step or session point -- and the run's final answer is the LAST result in run sequence.  So no reader looks up
`run["result"]`: it asks here.  A result is a `result` object carrying `converged`; the walk follows the record's own order (a run
report is ordered json, and Python dicts keep it), so "in order" is run sequence.

Each `scf.result` is THAT SCF's own (user ruling (c) 2026-12-17, lane B c49426e27): its iterations and energies, never the run's.
The RUN's total -- {converged, iterations, pilotIterations?, stoppedStageIterations?, Etot, Esigma0?} -- is filed ONCE where the run
ends, as `scfTotal`: read it with scf_total().  A record saved before then has none, and kept the pilot's share as the last
result's `pilotIterations`."""
from __future__ import annotations

from typing import Optional


def is_reference(key: str, run: dict) -> bool:
    """Whether a run of the record is a REFERENCE another operation started (a grid pilot's or audit's comparison run): it files
    `reference: {by, parent, at}` at its own root (report::SubRun, lane B, main ff35c4564).  A reader picks runs by the scopes
    they hold, never by their ID strings; a record saved before SubRun named them "gridAudit reference ..." (still read)."""
    return "reference" in run or key.startswith("gridAudit")


def scf_results(record) -> list[dict]:
    """Every SCF result in the record's own runs, in run sequence (a record of several runs: each run in its filing order).  A
    reference run's SCF (a pilot's or audit's comparison) is not the run's answer: its runs are skipped."""
    out: list[dict] = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "result" and isinstance(v, dict) and "converged" in v:
                    out.append(v)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for key, run in (record or {}).items():
        if not (isinstance(run, dict) and is_reference(key, run)):
            walk(run)
    return out


def last_scf_result(record) -> Optional[dict]:
    """The run's final answer: the last SCF result in run sequence, or None when no SCF ran."""
    rs = scf_results(record)
    return rs[-1] if rs else None


def scf_total(record) -> Optional[dict]:
    """The run's SCF total: the last `scfTotal` in run sequence (a session or a restart files one per run end), or None for a record
    saved before scfTotal existed or a run that never reached its end (a Build).  Reference runs are skipped, as in scf_results."""
    out: list[dict] = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "scfTotal" and isinstance(v, dict):
                    out.append(v)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for key, run in (record or {}).items():
        if not (isinstance(run, dict) and is_reference(key, run)):
            walk(run)
    return out[-1] if out else None


def pilot_iterations(record) -> int:
    """The iterations a grid pilot spent re-converging (0: none ran or none re-converged), from scfTotal; a record saved before
    scfTotal kept them on its last result."""
    total = scf_total(record)
    src = total if total is not None else (last_scf_result(record) or {})
    return int(src.get("pilotIterations") or 0)
