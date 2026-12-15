"""
qviz.cacheinfo -- what a run's integral caches hold: the library's own `cache` tallies, totalled.  This module only reads.

WHERE THE RECORD FILES THEM (D-REPORT-TREE-REVIEW D6, lane G 2026-12-04).  A table reports itself as it fills
(`report::Accumulate("cache", <kind>Bytes / <kind>Entries)`), cursor-relative, so each tally lands where the table was FIRST
FILLED, which is the run sequence:
- `basis.cache`: the basis build (its overlap, and the kinetic table of a radial atom);
- the build run's root `cache`: the seed, which fills the kinetic and 3-centre tables after the basis section closes;
- an SCF run's root `cache`: fills during the iterations (the 4-centre tensors, a pilot's re-convergence tables);
- inside a grid pilot's `reconvergences` rows: the re-converged basis's own tables.
The places are kept (nesting = run sequence, as the policy rows' three places are); the reader totals them.
PEAKS (`cachePeak`, beside `cache`; CleanCode D-CACHE-BYTES-MATRIXFREE, 2026-12-15): what a TRANSIENT holder held at most -- a
density's projection memo, which dies with its density -- filed with `report::Max` at store time.  A peak is never summed: the
reader takes the MAX over every place it was filed, and shows it apart from the cache total.  Reference runs (a
pilot's or an audit's comparison) are not the run's and are skipped, as everywhere else.
"""
from __future__ import annotations

from typing import Optional

from .scfresults import is_reference

_SUFFIXES = ("Bytes", "Entries", "Blocks")


def caches(record: Optional[dict], key: str = "cache") -> list[tuple[str, dict]]:
    """Every `cache` tally (or, with \a key, every `cachePeak`) in the record's own runs, in run order, as (where, tally):
    where = "<run> ▸ <path>"."""
    found: list[tuple[str, dict]] = []

    def walk(x, path: str):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == key and isinstance(v, dict):
                    found.append((path, v))
                else:
                    walk(v, f"{path} ▸ {k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")
    for name, run in (record or {}).items():
        if isinstance(run, dict) and not is_reference(name, run):
            walk(run, name)
    return found


def totals(record: Optional[dict]) -> dict[str, float]:
    """Each tally key summed over every place it was filed."""
    out: dict[str, float] = {}
    for _, tally in caches(record):
        for k, v in tally.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = out.get(k, 0.0) + float(v)
    return out


def peaks(record: Optional[dict]) -> dict[str, float]:
    """Each `cachePeak` key's MAX over every place it was filed (a peak is never summed): {"densityProjectionBytes": ..}."""
    out: dict[str, float] = {}
    for _, tally in caches(record, "cachePeak"):
        for k, v in tally.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = max(out.get(k, 0.0), float(v))
    return out


def memo_depth(record: Optional[dict]) -> Optional[int]:
    """The GPW replay memos' depth (`cache.memoDepth`: the GPW_COLLOC_MEMO resource knob, filed by each GPW block as it is built;
    user ruling 2026-12-04 "(a) Keep, report it"); None when the run has no GPW block."""
    for _, tally in caches(record):
        if isinstance(tally.get("memoDepth"), (int, float)):
            return int(tally["memoDepth"])
    return None


def by_kind(record: Optional[dict]) -> dict[str, dict[str, float]]:
    """The totals regrouped per table kind: {"overlap": {"Bytes": .., "Entries": ..}, "primitive": {"Bytes": ..}, ...}."""
    out: dict[str, dict[str, float]] = {}
    for k, v in totals(record).items():
        if k == "memoDepth":            # a setting, not a table: see memo_depth
            continue
        suffix = next((s for s in _SUFFIXES if k.endswith(s) and len(k) > len(s)), "")
        kind = k[: -len(suffix)] if suffix else k
        out.setdefault(kind, {})[suffix or "value"] = v
    return out


def _mb(b: float) -> str:
    return f"{b / 1048576.0:.1f} MB" if b >= 104857.6 else f"{b / 1024.0:.0f} kB"


def summary(record: Optional[dict]) -> str:
    """One line for the Basis tab and the agent: the total held, then the kinds by size."""
    kinds = by_kind(record)
    sized = sorted(((k, d.get("Bytes", 0.0)) for k, d in kinds.items() if d.get("Bytes")), key=lambda t: -t[1])
    if not kinds:
        return "integral caches: none recorded yet (a Build or an SCF files them as tables fill)"
    places = len(caches(record))
    # A kind with entries but no bytes (Si's repulsion3C, 2026-12-04: one entry, 0 bytes) holds no dense storage the tally can size:
    # named, so a reader does not take its absence for "never built".
    unsized = sorted(k for k, d in kinds.items() if d.get("Entries") and not d.get("Bytes"))
    peak = peaks(record).get("densityProjectionBytes")
    return (f"integral caches {_mb(sum(b for _, b in sized))} in {places} place(s): "
            + ", ".join(f"{k} {_mb(b)}" for k, b in sized)
            + (f"; filled with 0 bytes counted: {', '.join(unsized)}" if unsized else "")
            + (f" (replay memo depth {memo_depth(record)})" if memo_depth(record) is not None else "")
            + (f"; density projection memo peak {_mb(peak)} (transient, not in the total)" if peak else ""))
