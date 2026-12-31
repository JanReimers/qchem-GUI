"""
qviz.backends.solid2_process -- SOLID² with each calculation in a process of its own (qviz.worker).

The same back end to the app: specs, decks, capabilities and the quick library questions stay in the app's process.  A Build, an SCF, a
field, an orbital and a band plot run in a worker, so a NaN trap or a crash costs that run, never the session.

WHO KEEPS A CALCULATION: the newest run (or Build) only.  Its worker stays to draw from it, and to converge a kept Build; starting
another run or Build lets it go.  An older run is drawn from its SAVED STATE, in a second worker that holds one state at a time.  An older
run that saved none has no fields any more, and says so (Result.fields_gone).
"""
from __future__ import annotations

import os
import pathlib
from dataclasses import replace
from typing import Optional

from .. import traps
from ..spec import RunSpec
from ..worker import Snapshots, Worker, WorkerDied
from .base import FieldRef, Job, Result, RunStopped, StepSink, Trapped
from .solid2 import NAME, Solid2Backend

GONE = "its calculation was let go for a newer one, and there is no saved state to draw from"


class Solid2Process(Solid2Backend):
    ends_now = True                                              # Job.control["end"]: a run can be ended at once

    def __init__(self):
        super().__init__()
        self._newest: Optional[Worker] = None                    # the newest run's or Build's calculation
        self._viewer: Optional[Worker] = None                    # draws from saved states
        self._key = None                                         # the job of the Build `_newest` holds, not yet run

    def _start(self) -> Worker:
        return Worker(pathlib.Path(self._qc.__file__).parent)

    def _take(self, job: Job) -> Worker:
        """The worker for `job`: the one holding its Build, else a fresh one (the newest calculation so far is let go)."""
        kept, self._key = self._key, None
        if kept == job.native and self._newest is not None and self._newest.alive:
            return self._newest
        if self._newest is not None:
            self._newest.close()
        self._newest = self._start()
        return self._newest

    def close(self) -> None:
        """Let every calculation go (the app is closing)."""
        for w in (self._newest, self._viewer):
            if w is not None:
                w.end(by_user=True)                              # a run in progress was stopped, it did not crash
                w.close()
        self._newest = self._viewer = self._key = None

    def _dead(self, e: WorkerDied, w: Worker, job: Job, iterations: int, building: bool = False) -> Exception:
        if w.ended_by_user:
            return RunStopped()
        return Trapped(traps.read_death(e.signal, e.returncode, e.stderr, self._qc.__file__, job.native,
                                        f"{job.spec.summary} · {NAME}", iterations, building), dict(job.live))

    def _undrawn(self, e: WorkerDied) -> RuntimeError:
        """Why a picture failed, in a line: a trap's place, or what ended the process."""
        t = traps.read_death(e.signal, e.returncode, e.stderr, self._qc.__file__, {}, "", 0)
        return RuntimeError(f"its process crashed: {t.what}" if t.crashed else f"an invalid floating-point operation was trapped: {t.place}")

    # -- build, run ---------------------------------------------------------------------------------------------------------------
    def build(self, job: Job) -> dict:
        w = self._take(job)
        try:
            record = w.ask("build", _plain(job))
        except WorkerDied as e:
            raise self._dead(e, w, job, 0, building=True) from None
        self._key = job.native
        return record

    def translate(self, spec: RunSpec) -> Job:
        return replace(super().translate(spec), snapshots=_Requests())

    def run(self, job: Job, on_step: Optional[StepSink] = None) -> Result:
        if self._qc is None:
            raise RuntimeError(self._why_absent)
        w, rows = self._take(job), 0
        relay = Snapshots(w)

        def row(r):
            nonlocal rows
            rows += 1
            if on_step:
                on_step(r)
        job.control["post"] = lambda kind: _told(w, kind)
        job.control["end"] = lambda: w.end(by_user=True)
        job.snapshots.serve(relay)
        try:
            bare = w.ask("run", _plain(job), on={"row": row, "live": job.live.update, "snapshot": relay.got})
        except WorkerDied as e:
            raise self._dead(e, w, job, rows) from None
        finally:
            job.control.clear()
            job.snapshots.serve(None)
            relay.drop()
        return self._drawable(job.spec, bare, w)

    # -- drawing --------------------------------------------------------------------------------------------------------------------
    def _drawable(self, spec: RunSpec, r: Result, w: Worker) -> Result:
        """`r` with its fields, orbitals and bands: from `w` while it is the newest calculation, else from the saved state."""
        stateful = replace(r, fields={}, scf=[], record={}, orbital=None, bands=None, band_path=None)      # what a state's view needs

        def live() -> bool:
            return w is self._newest and w.alive

        def gone() -> Optional[str]:
            return None if live() or (r.state_file and os.path.exists(r.state_file)) else GONE

        def draw(kind: str, *args):
            try:
                if live():
                    return w.ask(kind, None, *args)
                if (why := gone()) is not None:
                    raise RuntimeError(why)
                return self._view(spec, replace(stateful, state_file=r.state_file), kind, *args)
            except WorkerDied as e:
                raise self._undrawn(e) from None

        def while_live(kind: str):
            def ask(*args):
                if not live():
                    raise RuntimeError("its calculation was let go for a newer one: continue from this run, or recompute it, for its bands")
                try:
                    return w.ask(kind, *args)
                except WorkerDied as e:
                    raise self._undrawn(e) from None
            return ask
        return replace(r, fields_gone=gone,
                       fields={k: FieldRef(f.name, f.signed, lambda n, pad, k=k: draw("field", k, n, pad)) for k, f in r.fields.items()},
                       orbital=(lambda i, n, pad: draw("orbital", i, n, pad)) if r.orbital else None,
                       bands=(lambda *a: while_live("bands")(*a)) if r.bands else None,
                       band_path=while_live("band_path") if r.band_path else None)

    def _view(self, spec: RunSpec, stateful: Result, kind: str, *args):
        if self._viewer is None or not self._viewer.alive:
            if self._viewer is not None:
                self._viewer.close()
            self._viewer = self._start()
        return self._viewer.ask(kind, (spec, stateful), *args)

    def fields_from_state(self, spec: RunSpec, result: Result) -> Optional[str]:
        """As Solid2Backend's (which says what a state offers), each draw in the viewer's process."""
        why = super().fields_from_state(spec, result)
        if why is not None:
            return why
        stateful = replace(result, fields={}, scf=[], record={}, orbital=None, bands=None, band_path=None)

        def draw(kind: str, *args):
            try:
                return self._view(spec, stateful, kind, *args)
            except WorkerDied as e:
                raise self._undrawn(e) from None
        result.fields = {k: FieldRef(f.name, f.signed, lambda n, pad, k=k: draw("field", k, n, pad)) for k, f in result.fields.items()}
        if result.orbital is not None:
            result.orbital = lambda i, n, pad: draw("orbital", i, n, pad)
        return None


class _Requests:
    """A job's `snapshots` in the app: an append goes to the running calculation, or is told that none runs."""
    def __init__(self):
        self._to: Optional[Snapshots] = None

    def serve(self, to: Optional[Snapshots]) -> None:
        self._to = to

    def append(self, request) -> None:
        to = self._to
        if to is None:
            request[3](0, None, "the run is not running")
        else:
            to.append(request)


def _plain(job: Job) -> Job:
    """The job as data: what the app hangs on it stays here."""
    return replace(job, live={}, snapshots=[], control={})


def _told(w: Worker, kind: str) -> None:
    if not w.tell(kind):
        raise RuntimeError("the calculation's process is gone")
