"""ENERGY CONVERGENCE vs STATIONARITY -- what a run's convergence gates certify, before and after it runs (lane G, 2026-11-30).

The user, ruling on lane B's raster-miss item (2026-11-30): "Leave them on energy only, as now.  I think there is no easy around the
new grad student learning (the hard way!) the difference between E and [F,D]/rho convergence.  If we can guide them in GUI app, that
helps."  So the GUI says, in the Setup panel, what the gates that are on certify, and after a run, whether it converged on the
energy alone and what its last [F,D] was.

Everything after a run is READ from the code: SOLID²'s run report files `result.gates` ({name, threshold, last, met}, threshold null
= that gate is off); a run without it (a library older than the write, a reopened workspace) falls back to the last SCF row's
cells, whose `tolerance` is the gate the code held that column to (None = off).  Qt-free, so the tests drive it directly.
"""
from __future__ import annotations

import math
from typing import Optional

#: the Setup panel's "?" beside the gates: one paragraph
HELP_TEXT = (
    "<b>Energy convergence is not stationarity.</b>  An SCF can stop on three kinds of gate.  <b>|ΔE/E|</b> watches the total "
    "energy settle.  <b>[F,D]</b> (the orbital gradient: the commutator of the Fock and density matrices) and the <b>density "
    "change</b> (Δρ, or ‖ΔD‖ without a quadrature) watch the density itself stop moving.  The energy is variational, so its error "
    "is SECOND order in the density's: a density that is still visibly wrong can give an energy right to your ε.  Measured here: "
    "β-MnO₂ settled 84 µHa high while its energy audits read |dE| 1.5e-7, and NaF at Γ read [ΔH,D] 3e-3 with a correct "
    "energy.  So a run converged on the energy alone certifies THE ENERGY.  Anything that needs a stationary density does not "
    "follow from it: forces and stress (first order in the density error), a GDM or exact restart from the saved state, and "
    "properties read off the density or the orbitals (moments, charges, levels).  For those, keep the [F,D] gate on (default "
    "1e-5) or tighten it.")

_DENSITY_PREFIXES = ("Δρ", "‖ΔD")   # the density-change column's title is the Hamiltonian's DeltaRhoLabel


def _sci(v: float) -> str:
    """Two significant digits in scientific notation, as the gate menus spell them: 1e-5, 2.5e-3 (never 0.0025)."""
    t = f"{v:.1e}".replace(".0e", "e")
    return t.replace("e-0", "e-").replace("e+0", "e+")


def _is_stationarity(name: str) -> bool:
    """A gate on the density itself: the orbital gradient, or the density change."""
    return name == "[F,D]" or name.startswith(_DENSITY_PREFIXES)


# -- before the run ------------------------------------------------------------------------------------------------------
def certifies(gates: dict) -> tuple[str, bool]:
    """What a run with these gates certifies once it converges: (text, energy_only).

    `gates` maps the Setup panel's keys (gate_fd, gate_drho, gate_de, gate_dfd) to a threshold or "off" -- the RESOLVED
    values, defaults filled in.  energy_only is True when no gate on the density is on (the panel shows the line amber)."""
    def on(k):
        v = gates.get(k, "off")
        return None if v in (None, "off") else float(v)
    fd, drho, de = on("gate_fd"), on("gate_drho"), on("gate_de")
    if fd is not None or drho is not None:
        held = " and ".join(s for s in ((f"[F,D] < {_sci(fd)}" if fd is not None else ""),
                                        (f"Δρ < {_sci(drho)}" if drho is not None else "")) if s)
        return (f"a stationary density ({held}): the energy AND the forces, a GDM restart, properties", False)
    if de is not None:
        return (f"the ENERGY to {_sci(de)} only: the density may not be stationary, so forces, restarts and properties are "
                "not certified", True)
    return ("nothing: every gate is off, so the run can only stop at Max iterations (and fails there)", True)


# -- after the run -------------------------------------------------------------------------------------------------------
def _last_result(record) -> Optional[dict]:
    """The LAST `result` section anywhere in a run record (a run report nests its runs; a pilot's re-convergence comes last)."""
    found = None
    def walk(x):
        nonlocal found
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "result" and isinstance(v, dict) and "converged" in v:
                    found = v
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(record or {})
    return found


def gates_of(result) -> Optional[list[dict]]:
    """The gates of a finished run's last iterate, [{name, threshold, last, met}], from its run report's `result.gates`; else
    from the last SCF row's cells (a gate cell = a log-scale convergence measure the code CAN gate on); None when the code
    reports neither (another code's run: no claim either way)."""
    res = _last_result(getattr(result, "record", None))
    if res is not None and isinstance(res.get("gates"), list):
        return [{"name": g.get("name"), "threshold": g.get("threshold"), "last": g.get("last"), "met": g.get("met")}
                for g in res["gates"]]
    rows = getattr(result, "scf", None) or []
    if not rows or not any(c.title == "[F,D]" for c in rows[-1].cells):
        return None
    out = []
    for c in rows[-1].cells:
        if not (_is_stationarity(c.title) or c.title in ("ΔE/E", "Δ[F,D]")):
            continue
        last = abs(c.value) if c.value == c.value else None
        met = None if c.tolerance is None or last is None else last < c.tolerance
        out.append({"name": c.title, "threshold": c.tolerance, "last": last, "met": met})
    return out


def verdict(result) -> Optional[tuple[str, bool]]:
    """A converged run's badge: (text, energy_only), or None for an unconverged run or a code that reports no gates."""
    if result is None or not getattr(result, "converged", False):
        return None
    gates = gates_of(result)
    if gates is None:
        return None
    held = [g for g in gates if _is_stationarity(g["name"] or "") and g["threshold"] is not None and g["met"]]
    pilot = (_last_result(getattr(result, "record", None)) or {}).get("pilotIterations")
    tail = "; its grids were chosen on |dE| alone" if pilot else ""
    if held:
        return ("Stationary: " + ", ".join(f"{g['name']} {_sci(g['last'])} < {_sci(g['threshold'])}" for g in held) + tail, False)
    fd = next((g for g in gates if g["name"] == "[F,D]"), None)
    last = fd["last"] if fd is not None and fd["last"] is not None and math.isfinite(fd["last"]) else None
    return ("Converged on energy only: last [F,D] = " + (_sci(last) if last is not None else "not measured") + " (not gated)" + tail,
            True)
