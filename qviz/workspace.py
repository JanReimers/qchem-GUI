"""
qviz.workspace -- the Workspace{Run} model (Pillar 2).

The load-bearing foundation: the app is multi-run from line one. Everything
(layouts, compare, optimizer, papermill) hangs off this.

Deliberately **Qt-agnostic** -- pure Python, observer callbacks.  It obeys DIP: a Run
depends on the `Backend` abstraction (qviz.backends.base), never on a concrete code; the
Workspace holds a `BackendRegistry` and asks it by name.

A Run is ONE spec on ONE back end: `compute()` translates the spec (a Job: the native input
and the resolved settings, inspectable before anything runs), runs it -- streaming each SCF
iteration to the caller -- and keeps the neutral Result.  Lifecycle pending → running →
ready / failed, so the GUI never assumes compute is instant; the Qt layer calls
`compute()` on a worker thread.
"""
from __future__ import annotations

from enum import Enum
from typing import Callable, Optional

from .backends.base import Backend, BackendRegistry, Job, Refused, Result, RunStopped, data_structure
from .data import ScalarField, SCFRow, Structure, VectorField
from .spec import RunSpec


class RunStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    READY   = "ready"
    FAILED  = "failed"


class Run:
    """One calculation: a spec + the back end it runs on + a lifecycle + (when ready) the Result.
    Fields are sampled lazily on access and memoized -- a 64^3 grid is built only when a panel asks."""

    def __init__(self, spec: RunSpec, backend: Backend):
        self.spec = spec
        self.backend = backend
        self.status: RunStatus = RunStatus.PENDING
        self.error: Optional[str] = None
        self.trap = None                  # why it FAILED, when an invalid operation ended it (qviz.traps.TrapReport)
        self.job: Optional[Job] = None
        self.result: Optional[Result] = None
        self._cache: dict = {}
        self._listeners: list[Callable[["Run"], None]] = []
        self._stop = False                # set by stop() from the GUI thread; read at the next SCF iteration
        self._restored = False            # reopened from a file: result without its calculation
        self._fields_why_not: Optional[str] = None   # a reopened run: why its 3D fields are not drawn from its saved state
        #: The 3D view the user left this run in -- {"field", "representation", "iso", "slice", "camera"} -- kept with the
        #: workspace so a reopened run comes back the way it was left.  The app reads and writes it; {} = never viewed.
        self.view: dict = {}

    @property
    def backend_name(self) -> str:
        return self.backend.name

    @property
    def summary(self) -> str:
        return f"{self.spec.summary} · {self.backend_name}"

    @property
    def energy(self) -> Optional[float]:
        return self.result.energy_Ha if self.result else None

    # -- observer (Qt-agnostic) -------------------------------------------
    def on_change(self, cb: Callable[["Run"], None]) -> None:
        self._listeners.append(cb)

    def _notify(self) -> None:
        for cb in self._listeners:
            cb(self)

    # -- lifecycle --------------------------------------------------------
    @property
    def restored(self) -> bool:
        """Reopened from a workspace file with its result but without its calculation (see fields_why_not)."""
        return self._restored

    @property
    def fields_why_not(self) -> Optional[str]:
        """Why this run's 3D fields cannot be drawn (None: they can): a REOPENED run whose saved state is gone (or whose back end keeps
        none), or a run whose calculation was let go for a newer one and left no saved state.  Only a recompute brings them back."""
        if self._restored:
            return self._fields_why_not
        gone = self.result.fields_gone if self.result is not None else None
        return gone() if gone is not None else None

    def restore(self, result, status: "RunStatus", error: Optional[str]) -> None:
        """Take a saved result (workspace reopen): no compute.  A ready run whose saved state is still on disk gets its 3D
        fields back from it (drawn on first use); otherwise they come back with compute()."""
        self.result, self.status, self.error, self._restored = result, status, error, True
        self._fields_why_not = None                   # a run that did not finish draws nothing anyway (is_ready)
        if result is not None and status is RunStatus.READY:
            attach = getattr(self.backend, "fields_from_state", None)
            try:
                self._fields_why_not = attach(self.spec, result) if attach else f"{self.backend_name} keeps no saved state"
            except Exception as e:                    # noqa: BLE001 -- a spec the back end no longer takes: no fields, and why
                self._fields_why_not = str(e)
        self._notify()

    def stop(self) -> None:
        """Ask a running (or queued) run to stop: it does at its next SCF iteration (a queued one, before it starts).
        A run whose back end offers run control (Job.control) stops through it -- the code ends its SCF cleanly and the run
        keeps its last attempt (its fields, its saved state); otherwise the stream raises RunStopped.  Safe from any thread."""
        if not self._post("stop"):
            self._stop = True

    def save_and_stop(self) -> Optional[str]:
        """Ask the running solve to SAVE its state and stop at its next SCF iteration (a later run continues from it).
        Returns why it cannot (None: asked): only a back end with run control can save mid-run.  Safe from any thread."""
        if self.status is not RunStatus.RUNNING:
            return "the run is not running"
        return None if self._post("save_and_stop") else f"{self.backend_name} offers no save-and-stop for this run"

    def end_now(self) -> bool:
        """End the running solve at once, whatever it is doing; it settles FAILED, "stopped by the user".  False when its back end cannot
        (it runs inside this process).  Safe from any thread."""
        end = self.job.control.get("end") if self.status is RunStatus.RUNNING and self.job is not None else None
        if end is None:
            return False
        end()
        return True

    def _post(self, kind: str) -> bool:
        """Post `kind` through the running job's run control; False when there is none (or it refused)."""
        post = self.job.control.get("post") if self.job is not None else None
        if post is None:
            return False
        try:
            post(kind)
            return True
        except Exception:                            # noqa: BLE001 -- a handle that cannot take it: the caller falls back
            return False

    def snapshot(self, deliver: Callable, spin: bool = False, n: int = 64, pad: float = 5.0) -> Optional[str]:
        """Ask the RUNNING SCF for its current iterate's density (spin: its spin density), sampled on an n^3 grid at its next
        iteration on the compute thread: deliver(iteration, ScalarField | None, error | None) is called THERE (marshal it).
        Returns why it cannot (None: asked).  Safe from any thread."""
        if self.status is not RunStatus.RUNNING or self.job is None:
            return "the run is not running"
        why = getattr(self.backend, "why_no_snapshot", lambda s: f"{self.backend_name} offers no live snapshot")(self.spec)
        if why:
            return why
        self.job.snapshots.append((spin, n, pad, deliver))
        return None

    def compute(self, on_step: Optional[Callable[[SCFRow], None]] = None) -> None:
        """Translate + run.  Blocking: the Qt layer calls it on a worker thread.  `on_step(SCFRow)` streams the
        SCF live.  Any failure (a refused capability, a throw in the code) becomes the FAILED state."""
        self.status = RunStatus.RUNNING
        self.error = None
        self.trap = None
        self._restored = False
        self._notify()
        live = [False]

        def step(row: SCFRow) -> None:
            if self._stop:
                raise RunStopped()
            if not live[0] and self.job is not None and self.job.live:
                live[0] = True
                self._notify()                       # the run's record so far is readable (the Setup ▸ Grids tab)
            if on_step:
                on_step(row)
        try:
            if self._stop:
                raise RunStopped()
            verdict = self.backend.capabilities().can_run(self.spec)
            if not verdict:
                raise RuntimeError(f"{self.backend_name} cannot run this spec: " + "; ".join(verdict.reasons))
            self.job = self.backend.translate(self.spec)
            self.result = self.backend.run(self.job, step)
            self._cache.clear()
            if not self.result.converged:
                raise RuntimeError(self.result.failure or f"SCF did not converge in {len(self.result.scf)} iterations")
            self.status = RunStatus.READY
        except Refused as e:             # the code refused: a failed Result keeps its record (policy rows), saved with the run
            self.result = Result(converged=False, energy_Ha=None, structure=data_structure(self.spec), failure=str(e), record=e.record)
            self.error = str(e)
            self.trap = getattr(e, "report", None)
            self.status = RunStatus.FAILED
        except Exception as e:           # noqa: BLE001 -- surface any back-end failure as a state
            self.error = str(e)
            self.status = RunStatus.FAILED
        self._notify()

    @property
    def is_ready(self) -> bool:
        return self.status is RunStatus.READY

    # -- results (valid only when READY) ----------------------------------
    def structure(self) -> Structure:
        self._require_ready()
        return self.result.structure

    @property
    def scf(self) -> list[SCFRow]:
        """The trace recorded during the one run (no re-run: a replay is a UI animation over this)."""
        self._require_ready()
        return self.result.scf

    def offers(self, field: str) -> bool:
        """Can this run give `field` ('density', 'spin_density', ...)?  False until READY; a back end that samples no
        fields (CP2K today) offers none, so the UI never asks it for a Δρ."""
        return self.is_ready and field in self.result.fields

    def density(self, n: int = 64, pad: float = 5.0) -> ScalarField:
        return self._field("density", n, pad)

    def density_gradient(self, n: int = 22, pad: float = 4.0) -> VectorField:
        return self._field("gradient", n, pad)

    def spin_density(self, n: int = 64, pad: float = 5.0) -> Optional[ScalarField]:
        """Signed ρ↑−ρ↓, or None when the run is unpolarized (or the back end cannot sample it)."""
        self._require_ready()
        return self._field("spin_density", n, pad) if "spin_density" in self.result.fields else None

    def band(self, key: str, n: int = 64) -> ScalarField:
        """A crystal's band-edge field ('vbm', 'cbm', or with '_up' / '_down' / '_moment' when polarized): the HOMO / LUMO band
        density over the cell's bounding box (the back end's BAND_EDGES); raises when the run offers no such field."""
        return self._field(key, n, 0.0)

    def orbital(self, index: int = 0, n: int = 64, pad: float = 5.0) -> ScalarField:
        """Level `index` in report('orbitals') order (0 = lowest)."""
        self._require_ready()
        if self.result.orbital is None:
            raise RuntimeError(f"{self.backend_name} does not sample orbitals")
        key = ("orbital", index, n, pad)
        if key not in self._cache:
            self._cache[key] = self.result.orbital(index, n, pad)
        return self._cache[key]

    def report(self, kind: str) -> dict:
        """'orbitals': every level (lowest first) + counts, the shape the orbital panel reads; {} otherwise."""
        self._require_ready()
        if kind != "orbitals":
            return {}
        r = self.result
        return {"energy": r.energy_Ha, "levels": r.levels, "num_occupied": r.num_occupied,
                "num_orbitals": len(r.levels)}

    def _field(self, name: str, n: int, pad: float):
        self._require_ready()
        key = (name, n, pad)
        if key not in self._cache:
            ref = self.result.fields.get(name)
            if ref is None:
                raise RuntimeError(f"{self.backend_name} gives no '{name}' field")
            self._cache[key] = ref.sample(n, pad)
        return self._cache[key]

    def _require_ready(self) -> None:
        if not self.is_ready:
            raise RuntimeError(f"Run '{self.summary}' is {self.status.value}, not ready")


class Workspace:
    """A collection of Runs + selection. The unit saved to a .qproj.h5 (see project.py)."""

    def __init__(self, title: str = "Untitled", registry: Optional[BackendRegistry] = None):
        self.title = title
        self.registry = registry or BackendRegistry()
        self.runs: list[Run] = []
        self.selected: Optional[Run] = None
        self.path: Optional[str] = None           # the file it was opened from / last saved to (None: never saved)
        #: this workspace's own materials library (materials.json schema), layered over the shipped materials and the user's
        #: ~/.solid2 one (OpenWork §2, ruled 2026-11-09); None = none.  Saved with the workspace.
        self.materials: Optional[str] = None
        self._listeners: list[Callable[["Workspace"], None]] = []

    def on_change(self, cb: Callable[["Workspace"], None]) -> None:
        self._listeners.append(cb)

    def _notify(self) -> None:
        for cb in self._listeners:
            cb(self)

    def add_run(self, spec: RunSpec, backend: Optional[str] = None, compute: bool = True) -> Run:
        """Add `spec` on the back end named `backend`, else on the registry's default for it (the first that can run
        it).  With no back end able to run it, the Run is still added -- and fails with the strip's reasons."""
        name = backend or self.registry.default_for(spec) or self.registry.names()[0]
        run = Run(spec, self.registry.get(name))
        run.on_change(lambda _r: self._notify())     # run state changes bubble up to the workspace
        self.runs.append(run)
        if self.selected is None:
            self.selected = run
        self._notify()
        if compute:
            run.compute()
        return run

    def select(self, run: Optional[Run]) -> None:
        if run is not None and run not in self.runs:
            raise ValueError("run is not in this workspace")
        self.selected = run
        self._notify()

    def remove(self, run: Run) -> None:
        self.runs.remove(run)
        if self.selected is run:
            self.selected = self.runs[0] if self.runs else None
        self._notify()
