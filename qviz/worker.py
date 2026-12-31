"""
qviz.worker -- one SOLID² calculation in a process of its own (user 2026-12-30; design: qchem lane G, the same day).

A NaN trap, a segfault or the system running out of memory then costs that run and not the session.  Two sides, one file:

  * the CHILD (`qviz.worker.main()`, started by Worker) serves requests with the ordinary Solid2Backend.  The library's NaN trap is preloaded
    (LD_PRELOAD, TRAP_LIBRARY), so it is armed before numpy, OpenBLAS's threads and qchem_py exist, and it is fatal, as in any qchem
    program.  A qchem build without that file still ends a run at its first NaN, by the exception (qviz.traps);
  * the PARENT's handle (`Worker`): starts one, sends it requests, relays rows, and turns its death into an exception that says why.

One pipe, one pickled message at a time.  Requests: run, build, field, bands, band_path (each answered by "done" or "failed", with rows,
the record so far and snapshots streamed before it), and CONTROLS, which are not answered and act at once: stop, save_and_stop, snapshot.
The child reads the pipe on a thread of its own, so a control reaches the run control of an SCF in progress.  The parent closing the pipe
(or dying) ends the child.

stdout is the parent's, as it was when the library ran inside the app; stderr goes to a file the parent reads after a death.
"""
from __future__ import annotations

import itertools
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import traceback
from multiprocessing.connection import Connection
from typing import Callable, Optional

TRAP_LIBRARY = "libqcFPTrapPreload.so"           # beside qchem_py: the program's trap, armed by its constructor

ENTRY = "from qviz.worker import main; main()"   # what the child runs (a test plants a NaN here)


class WorkerDied(RuntimeError):
    """The worker process ended before it answered.  `signal`: the signal that ended it (None: it exited); `stderr`: what it wrote there."""
    def __init__(self, returncode: int, stderr: str):
        self.returncode, self.stderr = returncode, stderr
        self.signal = signal.Signals(-returncode).name if returncode < 0 else None
        super().__init__("the calculation's process ended " + (f"by {self.signal}" if self.signal else f"with exit code {returncode}"))


# -- the parent's side ---------------------------------------------------------------------------------------------------------------
class Worker:
    """A running child.  `ask` is for one thread at a time (a lock keeps it so); `tell` (a control) is safe from any thread."""

    def __init__(self, module_dir: pathlib.Path):
        """`module_dir`: where the parent's qchem_py is, so both sides run the same library."""
        self._stderr = tempfile.NamedTemporaryFile("w+", prefix="qviz-worker-", suffix=".err", errors="replace")
        ours, theirs = _pipe()
        root = pathlib.Path(__file__).resolve().parents[1]
        env = os.environ | {"PYTHONPATH": os.pathsep.join([str(root)] + [p for p in (os.environ.get("PYTHONPATH"),) if p]),
                            "QCHEM_BUILD": str(module_dir)}
        trap = module_dir / TRAP_LIBRARY
        if trap.exists():
            env["LD_PRELOAD"] = os.pathsep.join([str(trap)] + [p for p in (os.environ.get("LD_PRELOAD"),) if p])
        self._p = subprocess.Popen([sys.executable, "-c", ENTRY, str(theirs.fileno())], pass_fds=[theirs.fileno()],
                                   stdin=subprocess.DEVNULL, stderr=self._stderr, env=env)
        theirs.close()                                   # the child's death then reads as end-of-file here
        self._c = ours
        self._asking, self._sending = threading.RLock(), threading.Lock()
        self.ended_by_user = False

    @property
    def pid(self) -> int:
        return self._p.pid

    @property
    def alive(self) -> bool:
        return self._p.poll() is None

    def tell(self, *message) -> bool:
        """Send a control; False when the child is gone."""
        try:
            with self._sending:
                self._c.send(message)
            return True
        except (OSError, ValueError):
            return False

    def ask(self, *message, on: Optional[dict[str, Callable]] = None):
        """Send a request and return its answer; the messages before it go to `on[kind](*args)`.  Raises what the child raised, or
        WorkerDied.  An exception from `on` ends the child: its request cannot be left half answered."""
        with self._asking:
            if not self.tell(*message):
                raise self._died()
            while True:
                try:
                    kind, *args = self._c.recv()
                except (EOFError, OSError):
                    raise self._died() from None
                if kind == "done":
                    return args[0]
                if kind == "failed":
                    raise args[0]
                if on and kind in on:
                    try:
                        on[kind](*args)
                    except BaseException:
                        self.end()
                        raise

    def _died(self) -> WorkerDied:
        try:
            code = self._p.wait(timeout=10)
        except subprocess.TimeoutExpired:                # the pipe is closed and the process hangs: nothing more will come from it
            self._p.kill()
            code = self._p.wait()
        return WorkerDied(code, self.stderr())

    def stderr(self) -> str:
        try:
            with open(self._stderr.name, errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def end(self, by_user: bool = False) -> None:
        """End the child now, whatever it is doing.  Safe from any thread."""
        self.ended_by_user |= by_user
        if self.alive:
            self._p.kill()

    def close(self) -> None:
        """Let an idle child go and collect it."""
        self.end()
        self._p.wait()
        with self._asking:                               # an answer another thread waits for has just failed
            self._c.close()
        said = self.stderr()
        if said:
            sys.stderr.write(said)                       # the library's warnings still reach the terminal the app was started from
        self._stderr.close()


def _pipe() -> tuple[Connection, Connection]:
    import multiprocessing
    return multiprocessing.Pipe(duplex=True)


# -- the child's side ----------------------------------------------------------------------------------------------------------------
class _Child:
    def __init__(self, c: Connection):
        from .backends.solid2 import Solid2Backend
        self.c, self.send_lock = c, threading.Lock()
        self.backend = Solid2Backend()
        self.job = None                                  # the job in progress (its run control, its snapshot requests)
        self.waiting: list[str] = []                     # controls that came before the run had a handle to post to
        self.result = None                               # the last run's, with the calculation behind it
        self.view = (None, None)                         # (its key, a saved state's Result): one at a time
        self.requests, self.arrived = [], threading.Condition()

    def send(self, *message) -> None:
        with self.send_lock:
            self.c.send(message)

    def read(self) -> None:
        """The reader thread: controls act now, requests queue for the main thread."""
        while True:
            try:
                message = self.c.recv()
            except (EOFError, OSError):
                os._exit(0)                              # the app is gone, and nobody waits for this answer
            if message[0] in ("stop", "save_and_stop"):
                self.control(message[0])
            elif message[0] == "snapshot":
                self.snapshot(*message[1:])
            else:
                with self.arrived:
                    self.requests.append(message)
                    self.arrived.notify()

    def control(self, kind: str) -> None:
        post = self.job.control.get("post") if self.job is not None else None
        if post is None:
            self.waiting.append(kind)
        else:
            post(kind)

    def snapshot(self, ident: int, spin: bool, n: int, pad: float) -> None:
        job = self.job
        if job is None:
            self.send("snapshot", ident, 0, None, "the run is not running")
        else:
            job.snapshots.append((spin, n, pad, lambda it, f, why: self.send("snapshot", ident, it, f, why)))

    def serve(self) -> None:
        while True:
            with self.arrived:
                while not self.requests:
                    self.arrived.wait()
                kind, *args = self.requests.pop(0)
            try:
                answer = getattr(self, "do_" + kind)(*args)
            except Exception as e:                       # noqa: BLE001 -- the parent raises it
                self.send("failed", _sendable(e))
            else:
                self.send("done", answer)

    def do_build(self, job) -> dict:
        return self.backend.build(job)

    def do_run(self, job):
        from .backends.base import RunStopped
        self.result, self.view, told = None, (None, None), [False]

        def step(row):
            while self.waiting:                          # asked while the run was being set up
                kind = self.waiting.pop(0)
                if "post" not in job.control:
                    raise RunStopped()
                job.control["post"](kind)
            if job.live and not told[0]:
                told[0] = True
                self.send("live", dict(job.live))
            self.send("row", row)
        self.job = job
        try:
            self.result = self.backend.run(job, step)
        finally:
            self.job = None
            self.waiting.clear()
        return _bare(self.result)

    def _drawn_from(self, state):
        """The Result that draws: the last run's, or a saved state's (`state` = (spec, a bare Result))."""
        if state is None:
            return self.result
        spec, bare = state
        key = (spec.to_json(), bare.state_file)
        if self.view[0] != key:
            why = self.backend.fields_from_state(spec, bare)
            if why:
                raise RuntimeError(why)
            self.view = (key, bare)
        return self.view[1]

    def do_field(self, state, key: str, n: int, pad: float):
        r = self._drawn_from(state)
        if key not in r.fields:
            raise RuntimeError(f"the saved state does not give {key!r}: recompute the run to see it")
        return r.fields[key].sample(n, pad)

    def do_orbital(self, state, index: int, n: int, pad: float):
        r = self._drawn_from(state)
        if r.orbital is None:
            raise RuntimeError("the saved state does not give this run's orbitals: recompute the run to see them")
        return r.orbital(index, n, pad)

    def do_bands(self, *args):
        return self.result.bands(*args)

    def do_band_path(self):
        return self.result.band_path()


def _bare(r):
    """A Result without what draws it: the parent puts its own closures there.  `fields` keeps each name and sign."""
    from dataclasses import replace
    return replace(r, fields={k: replace(f, sample=None) for k, f in r.fields.items()}, orbital=r.orbital is not None or None,
                   bands=r.bands is not None or None, band_path=r.band_path is not None or None)


def _sendable(e: Exception) -> Exception:
    """`e`, or its text when it does not survive the pipe (a qchem_py exception type)."""
    from .backends.base import Refused, RunStopped, Trapped
    if type(e) in (Refused, RunStopped, Trapped, RuntimeError, ValueError):
        e.__cause__ = e.__context__ = None
        return e
    return RuntimeError(str(e) or "".join(traceback.format_exception_only(e)).strip())


def main() -> None:
    os.environ.pop("LD_PRELOAD", None)                   # for this process only, not for what it may start
    signal.signal(signal.SIGINT, signal.SIG_IGN)         # Ctrl-C in the terminal is the app's; the pipe then closes
    child = _Child(Connection(int(sys.argv[1])))
    threading.Thread(target=child.read, daemon=True).start()
    child.serve()


_snapshot_ids = itertools.count(1)                       # an id counter: next() is atomic under the GIL


class Snapshots:
    """What a job's `snapshots` list is in the parent: an append asks the child, and `deliver` waits here for its answer."""
    def __init__(self, worker: Worker):
        self._worker, self._waiting = worker, {}

    def append(self, request) -> None:
        spin, n, pad, deliver = request
        ident = next(_snapshot_ids)
        self._waiting[ident] = deliver
        if not self._worker.tell("snapshot", ident, spin, n, pad):
            self._waiting.pop(ident)(0, None, "the run is not running")

    def got(self, ident: int, iteration: int, f, why: Optional[str]) -> None:
        self._waiting.pop(ident)(iteration, f, why)

    def drop(self) -> None:
        """The run ended first: say so to whoever still waits."""
        while self._waiting:
            self._waiting.popitem()[1](0, None, "the run ended before its next iteration")

