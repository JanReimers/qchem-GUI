"""qviz.backends -- the codes a RunSpec can run on (doc/RunSpecPlan.md §2-4)."""
from .base import Backend, BackendRegistry, FieldRef, Job, Result, data_structure
from .fake import FakeBackend
from .solid2 import Solid2Backend
from .solid2_process import Solid2Process
from .cp2k import Cp2kBackend
from .qe import QeBackend
from .abinit import AbinitBackend


def default_registry() -> BackendRegistry:
    """SOLID² first, each calculation in a process of its own (the default when several can run a spec -- PROVISIONAL, RunSpecPlan §10 Q6), then CP2K, QE, ABINIT, then the
    analytic stand-in."""
    return BackendRegistry([Solid2Process(), Cp2kBackend(), QeBackend(), AbinitBackend(), FakeBackend()])


__all__ = ["Backend", "BackendRegistry", "FieldRef", "Job", "Result", "data_structure",
           "FakeBackend", "Solid2Backend", "Solid2Process", "Cp2kBackend", "QeBackend", "AbinitBackend", "default_registry"]
