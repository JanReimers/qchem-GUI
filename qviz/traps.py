"""
qviz.traps -- an invalid floating-point operation trapped in a library call, as the popup tells it.

The library's own programs die at the first NaN (qchem.FPTrap).  Inside this app the same trap ends only the run: the binding raises
qchem_py.InvalidOperation with `what` (which of three things happened, in words), `run` (the report run) and `log` (the trap's lines,
backtrace included).  `read` turns it into a TrapReport: where it happened as function, file and line, which run and how far it was,
and the saved state a new run can start from.  The names come from qchem's scripts/fptrap-symbolize, run on the log AFTER the run ended.

An invalid operation is not proof of a wrong number: the optimizer may compute a division its guard then discards (doc/Records/FPTrap.md),
so the wording says what was trapped, never that a result was wrong.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Frame:
    function: str
    where: str            # file:line, or "??"
    object: str           # the library or program file it is in
    ours: bool            # qchem's own code, not libm, libxc, OpenBLAS, ...

    @property
    def named(self) -> bool:
        return self.function not in ("", "??") and not self.where.startswith("??")

    def __str__(self) -> str:
        return f"{self.function}  {self.where}  ({self.object})"


@dataclass
class TrapReport:
    what: str                                             # the library's words
    run: str                                              # the library's report run ("" = none)
    log: str                                              # the trap's raw lines
    stack: list[Frame] = field(default_factory=list)      # innermost first; [] when the place could not be named
    why_no_names: Optional[str] = None                    # why `stack` is empty
    summary: str = ""                                     # the app's run
    iterations: int = 0                                   # the SCF iterations the run had completed
    building: bool = False                                # a Build (no SCF)
    crashed: bool = False                                 # its process died of something else than the trap; no place was recorded
    state_file: Optional[str] = None                      # a saved state a new run can start from
    state_is: str = ""                                    # which one that is

    @property
    def headline(self) -> str:
        return ("The Build" if self.building else "The run") + " was ended: " + (
            "its process crashed." if self.crashed else "an invalid floating-point operation was trapped.")

    @property
    def happened(self) -> str:
        """`what` as a sentence, without the hardware's name for the exception."""
        w = self.what.removeprefix("FE_INVALID: ")
        return w[:1].upper() + w[1:] + "."

    @property
    def when(self) -> str:
        if self.building:
            return "during the Build, before any SCF"
        if not self.iterations:
            return "before the first SCF iteration was complete"
        return f"after {self.iterations} completed SCF iteration" + "s" * (self.iterations != 1)

    @property
    def place(self) -> str:
        """The innermost frame, and qchem's own line that led there when that frame is another library's."""
        top = next((f for f in self.stack if f.named or not f.ours), None)
        ours = next((f for f in self.stack if f.ours and f.named), None)
        if self.crashed:
            return "No place was recorded: this was not the trap for invalid operations.  The report holds the last lines the run wrote."
        if top is None:
            return "The place could not be named" + (f" ({self.why_no_names})" if self.why_no_names else "") \
                   + ".  The report holds the raw backtrace."
        if top.ours:
            return f"{top.function}, {top.where}"
        return f"{top.function} in {top.object}" + (f", called from {ours.function}, {ours.where}" if ours else "")

    def text(self) -> str:
        """The full report, for a bug report."""
        out = [self.headline, self.happened, f"run: {self.summary}  (library run: {self.run or 'none'})", f"when: {self.when}",
               f"where: {self.place}"]
        if self.state_file:
            out.append(f"state: {self.state_file} ({self.state_is})")
        if self.stack:
            out += ["", "stack, innermost first:"] + [f"  {f}" for f in self.stack]
        return "\n".join(out + ["", "the last lines it wrote:" if self.crashed else "the trap's own lines:", self.log.rstrip(), ""])


def symbolize(log: str, module_file: Optional[str]) -> tuple[list[Frame], Optional[str]]:
    """The backtrace's frames by name, or ([], why).  The script is qchem's, found above the loaded qchem_py's own file."""
    script = next((p / "scripts/fptrap-symbolize" for p in (pathlib.Path(module_file).resolve().parents if module_file else ())
                   if (p / "scripts/fptrap-symbolize").exists()), None)
    if script is None:
        return [], "scripts/fptrap-symbolize was not found beside this qchem_py"
    path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            path = f.name
            f.write(log)
        got = subprocess.run([str(script), "--json", path], capture_output=True, text=True, timeout=120)
        if got.returncode:
            return [], (got.stderr.strip().splitlines() or ["fptrap-symbolize failed"])[-1]
        traps = json.loads(got.stdout)
        if not traps or not traps[0]["stack"]:
            return [], "the backtrace holds no frames"
        return [Frame(s["function"], s["where"], s["object"], s["ours"]) for s in traps[0]["stack"]], None
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError) as e:
        return [], str(e)
    finally:
        if path:
            os.unlink(path)


def _states(native: dict) -> list[tuple[str, str]]:
    """The saved states this job names: its own deck's file, then the one it started from."""
    deck = json.loads(native["deck"]).get("state") or {} if "deck" in native else {}
    own = native.get("atom") or native
    return [(p, is_) for p, is_ in (
        (deck.get("save") or own.get("state_save"), "saved for this same input, by this run or an earlier one"),
        (deck.get("restartFrom") or own.get("restart_from"), "the state this run started from")) if p]


#: what ends a process from outside or by a defect, in words, by signal
SIGNALS = {"SIGKILL": "the system killed it, most often because memory ran out (or somebody ended it by hand)",
           "SIGSEGV": "it read or wrote memory that is not its own", "SIGABRT": "it stopped itself at a failed internal check",
           "SIGILL": "it stopped itself at an array access out of bounds", "SIGBUS": "it read a file or memory that went away"}
_KIND = re.compile(r"\[FP trap\] SIGFPE, (.*)")
_RUN = re.compile(r"\[FP trap\] in run (.*)")


def read_death(signal: Optional[str], returncode: int, stderr: str, module_file: Optional[str], native: dict, summary: str,
               iterations: int, building: bool = False) -> TrapReport:
    """The report of a calculation's process that died (qviz.worker.WorkerDied): the trap's own lines when it was the trap, else the
    signal in words and the end of what the process wrote."""
    lines = stderr.splitlines()
    first = next((i for i, l in enumerate(lines) if _KIND.search(l)), None)
    t = TrapReport(what="", run="", log="", summary=summary, building=building, iterations=iterations)
    if first is not None:
        end = next((i for i, l in enumerate(lines[first:], first) if l.startswith("[FP trap] end")), len(lines) - 1)
        t.log = "\n".join(l for l in lines[first:end + 1] if l.startswith("[FP trap]")) + "\n"
        t.what = _KIND.search(lines[first]).group(1)
        run = _RUN.search(t.log)
        t.run = run.group(1) if run else ""
        t.stack, t.why_no_names = symbolize(t.log, module_file)
    else:
        t.crashed = True
        t.what = f"{signal}: {SIGNALS.get(signal, 'it was ended by this signal')}" if signal else f"it exited with code {returncode}"
        t.log = "\n".join(lines[-60:]) or "(nothing)"
    t.state_file, t.state_is = _newest_state(native)
    return t


def _newest_state(native: dict) -> tuple[Optional[str], str]:
    """The saved state a new run can start from: what is on disk is from before the end (a trapped run saves nothing)."""
    return next(((p, is_) for p, is_ in _states(native) if os.path.exists(p)), (None, ""))


def read(e: Exception, module_file: Optional[str], native: dict, summary: str, iterations: int, building: bool = False) -> TrapReport:
    """The report of `e`, a qchem_py.InvalidOperation.  `iterations`: the SCF rows the run had handed over."""
    t = TrapReport(what=e.what, run=e.run, log=e.log, summary=summary, building=building, iterations=iterations)
    t.stack, t.why_no_names = symbolize(e.log, module_file)
    t.state_file, t.state_is = _newest_state(native)
    return t
