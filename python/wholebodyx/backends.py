"""Explicit, per-application factories for independent WBC and MPC libraries."""

from dataclasses import dataclass
from typing import Callable

from .mpc import JointMPC
from .types import Controller, JointLimits, Planner
from .wbc import KinematicWBC


def _native_controller(limits, **settings):
    from .native import NativeWBC
    return NativeWBC(limits, **settings)


def _native_planner(limits, **settings):
    from .native import NativeMPC
    return NativeMPC(limits, **settings)


def _sparse_planner(limits, **settings):
    from .sparse_mpc import SparseJointMPC
    return SparseJointMPC(limits, **settings)


def _native_sparse_planner(limits, **settings):
    from .native import NativeSparseMPC
    return NativeSparseMPC(limits, **settings)


def _reach_planner(limits, **settings):
    from .reach_mpc import ReachabilityJointMPC
    return ReachabilityJointMPC(limits, **settings)


def _peak_planner(limits, **settings):
    from .minimax_mpc import MinimaxJointMPC
    return MinimaxJointMPC(limits, **settings)


def _native_peak_planner(limits, **settings):
    from .native import NativeMinimaxJointMPC
    return NativeMinimaxJointMPC(limits, **settings)


def _smooth_planner(limits, **settings):
    from .preview_mpc import SmoothJointMPC
    return SmoothJointMPC(limits, **settings)


def _blocked_planner(limits, **settings):
    from .preview_mpc import MoveBlockingMPC
    return MoveBlockingMPC(limits, **settings)


def _stopping_planner(limits, **settings):
    from .preview_mpc import StoppingJointMPC
    return StoppingJointMPC(limits, **settings)


def _feedforward_planner(limits, **settings):
    from .preview_mpc import FeedforwardJointMPC
    return FeedforwardJointMPC(limits, **settings)


def _cem_planner(limits, **settings):
    from .sampling_mpc import CrossEntropyMPC
    return CrossEntropyMPC(limits, **settings)


def _mppi_planner(limits, **settings):
    from .sampling_mpc import PathIntegralMPC
    return PathIntegralMPC(limits, **settings)


def _hierarchical_controller(limits):
    from .task_wbc import HierarchicalWBC
    return HierarchicalWBC(limits)


def _minimax_controller(limits):
    from .task_wbc import MinimaxWBC
    return MinimaxWBC(limits)


def _huber_controller(limits, **settings):
    from .huber_wbc import HuberWBC
    return HuberWBC(limits, **settings)


def _task_scaling_controller(limits, **settings):
    from .task_scaling import TaskScalingWBC
    return TaskScalingWBC(limits, **settings)


def _constrained_controller(limits, **settings):
    from .constrained_wbc import ConstrainedWBC
    return ConstrainedWBC(limits, **settings)


def _barrier_controller(limits, **settings):
    from .barrier_wbc import BrakingBarrierWBC
    return BrakingBarrierWBC(limits, **settings)


def _check_native():
    from .native import _extension
    _extension()


def _check_native_sparse():
    from .native import _sparse_extension
    _sparse_extension()


def _check_native_peak():
    from .native import _minimax_extension
    _minimax_extension()


@dataclass(frozen=True)
class BackendStatus:
    name: str
    controller: bool
    planner: bool
    available: bool
    detail: str = ""


@dataclass(frozen=True)
class _Backend:
    controller: Callable[[JointLimits], Controller] | None
    planner: Callable[[JointLimits], Planner] | None
    check: Callable[[], None] | None


# Only built-in factories can be reconstructed in a spawned MPC process.
# Each application receives a private copy and may register more factories.
_PREVIEW_PLANNERS = {
    "smooth": _Backend(None, _smooth_planner, None),
    "blocked": _Backend(None, _blocked_planner, None),
    "stopping": _Backend(None, _stopping_planner, None),
    "feedforward": _Backend(None, _feedforward_planner, None),
    "cem": _Backend(None, _cem_planner, None),
    "mppi": _Backend(None, _mppi_planner, None),
    "peak": _Backend(None, _peak_planner, None),
    "native-peak": _Backend(None, _native_peak_planner, _check_native_peak),
}

_BUILTINS = {
    "python": _Backend(KinematicWBC, JointMPC, None),
    "native": _Backend(_native_controller, _native_planner, _check_native),
    "sparse": _Backend(None, _sparse_planner, None),
    "native-sparse": _Backend(None, _native_sparse_planner, _check_native_sparse),
    **_PREVIEW_PLANNERS,
    "reach": _Backend(None, _reach_planner, None),
    "hierarchical": _Backend(_hierarchical_controller, None, None),
    "minimax": _Backend(_minimax_controller, None, None),
    "huber": _Backend(_huber_controller, None, None),
    "task-scaling": _Backend(_task_scaling_controller, None, None),
    "constrained": _Backend(_constrained_controller, None, None),
    "barrier": _Backend(_barrier_controller, None, None),
}


def _builtin_planner(name):
    backend = _BUILTINS.get(name) if isinstance(name, str) else None
    if backend is None or backend.planner is None:
        raise ValueError("process planner requires a built-in joint MPC backend")
    return backend.planner


class BackendRegistry:
    """Factories must create a fresh, single-owner instance on each call.

    Registration never imports an optional library or executes a factory.
    Availability checks are explicit; they establish loadability, not solver quality.
    """

    def __init__(self):
        self._backends = _BUILTINS.copy()

    def default_planner(self, controller):
        """Pair a controller-only backend with the Python joint planner."""
        return controller if controller in self.names("planner") else "python"

    def register(self, name, *, controller=None, planner=None, check=None):
        if not isinstance(name, str) or not name or name.strip() != name:
            raise ValueError("backend name must be a nonempty string without surrounding whitespace")
        if name in self._backends:
            raise ValueError(f"backend already registered: {name}")
        if controller is None and planner is None:
            raise ValueError("register at least one controller or planner factory")
        if any(value is not None and not callable(value) for value in (controller, planner, check)):
            raise TypeError("backend factories and check must be callable")
        self._backends[name] = _Backend(controller, planner, check)
        return self

    def copy(self):
        result = object.__new__(BackendRegistry)
        result._backends = self._backends.copy()
        return result

    def status(self):
        results = []
        for name, backend in self._backends.items():
            detail = ""
            try:
                if backend.check is not None:
                    backend.check()
            except Exception as exc:
                # Diagnostics must retain failures from third-party import checks.
                detail = f"{type(exc).__name__}: {exc}"
            results.append(BackendStatus(name, backend.controller is not None,
                                         backend.planner is not None, not detail, detail))
        return tuple(results)

    def names(self, role, *, available_only=False):
        if role not in ("controller", "planner"):
            raise ValueError("role must be controller or planner")
        if available_only:
            return tuple(s.name for s in self.status() if s.available and getattr(s, role))
        return tuple(name for name, backend in self._backends.items() if getattr(backend, role) is not None)

    def _create(self, name, limits, role, **settings):
        if name not in self._backends:
            raise ValueError(f"unknown backend: {name}")
        factory = getattr(self._backends[name], role)
        if factory is None:
            raise ValueError(f"backend {name!r} does not provide a {role}")
        instance = factory(limits, **settings)
        methods = ("reset", "step" if role == "controller" else "solve")
        if not all(callable(getattr(instance, method, None)) for method in methods):
            raise TypeError(f"backend {name!r} must implement {role} methods: {', '.join(methods)}")
        return instance

    def create_controller(self, name, limits, **settings) -> Controller:
        """Pass explicitly requested settings to the selected controller factory."""
        return self._create(name, limits, "controller", **settings)

    def create_planner(self, name, limits, **settings) -> Planner:
        """Pass explicitly requested settings to the selected planner factory."""
        return self._create(name, limits, "planner", **settings)
