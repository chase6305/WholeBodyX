"""WholeBodyX Python API. Native extensions are loaded only on explicit request."""

from importlib import import_module as _import_module

from .mpc import FrameTrajectory, JointMPC, JointPlan, JointTrajectory, PlanResult
from .qp import OSQPSolver, QPResult, QPSolver, QuadraticProgram
from .runtime import MPCReferenceManager, ReferenceUpdate
from .types import Controller, JointLimits, LinearTask, Planner, RobotState, VelocityCommand
from .wbc import ControlResult, KinematicWBC
from .backends import BackendRegistry, BackendStatus
from .joint_order import JointOrder, ReorderedController, ReorderedPlanner
from .hardware import (CommandGate, CycleResult, ExecutionDeadlineError, ModelOrderRobotBackend,
                       VelocityControlLoop, VelocityRobotBackend)
from .dynamics_types import (CoMReference, CoMState, ContactFormulation, DynamicsControlResult,
                             DynamicsController, DynamicsState, DynamicsTerms, TorqueCommand)

# Keep optional formulations out of the basic velocity API's import path.
# Values are cached after first access, preserving normal class identity and
# from-import behavior without loading contact geometry for every application.
_LAZY_EXPORTS = {
    "ProcessMPCWorker": ".process_mpc", "PlanningToken": ".process_mpc", "PlanningReply": ".process_mpc",
    "AsyncMPCReferenceManager": ".async_runtime",
    "VelocitySession": ".execution", "VelocityStep": ".execution",
    "ContactSpec": ".contact",
    "RobustContactWBC": ".contact_wbc", "PriorityContactWBC": ".contact_wbc",
    "TubeContactWBC": ".contact_wbc",
    "JointEncoderFilter": ".encoder", "BufferedJointEncoderFilter": ".encoder",
    "FixedContactTracker": ".contact_tracking",
    "estimate_fixed_contact_velocity": ".contact_wbc",
    "estimate_fixed_contact_position": ".contact_wbc",
    "HierarchicalWBC": ".task_wbc", "MinimaxWBC": ".task_wbc", "HuberWBC": ".huber_wbc",
    "TaskScalingWBC": ".task_scaling",
    "ConstrainedWBC": ".constrained_wbc", "VelocityConstraint": ".constrained_wbc",
    "IntervalTask": ".interval_task",
    "SmoothJointMPC": ".preview_mpc", "MoveBlockingMPC": ".preview_mpc",
    "StoppingJointMPC": ".preview_mpc", "FeedforwardJointMPC": ".preview_mpc",
    "ReachabilityJointMPC": ".reach_mpc", "KernelJointPredictor": ".prediction",
    "TubeJointMPC": ".tube_mpc",
    "MinimaxJointMPC": ".minimax_mpc",
    "JointCorridor": ".corridor", "CorridorWBC": ".corridor",
    "CrossEntropyMPC": ".sampling_mpc", "PathIntegralMPC": ".sampling_mpc",
    "BallObstacle": ".obstacles", "ClearanceCost": ".obstacles",
    "BrakingBarrierWBC": ".barrier_wbc",
    "FrameTrackingMPC": ".frame_mpc", "FramePoint": ".points",
    "SparseQuadraticProgram": ".sparse_qp", "SparseJointMPC": ".sparse_mpc",
    "CoMReferenceManager": ".centroidal_runtime", "CoMReferenceUpdate": ".centroidal_runtime",
    "CoMPlan": ".centroidal", "CoMPlanner": ".centroidal", "CoMPreviewMPC": ".centroidal",
    "TorqueCommandGate": ".torque", "TorqueControlLoop": ".torque",
    "TorqueCycleResult": ".torque", "TorqueRobotBackend": ".torque",
    "FixedContactSimulator": ".dynamics_simulation",
}


def __getattr__(name):
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))

__all__ = [
    "ProcessMPCWorker", "PlanningToken", "PlanningReply", "AsyncMPCReferenceManager",
    "BackendRegistry", "BackendStatus",
    "CoMReference", "CoMState", "CoMReferenceManager", "CoMReferenceUpdate",
    "CoMPlan", "CoMPlanner", "CoMPreviewMPC",
    "DynamicsControlResult", "DynamicsController", "DynamicsState", "TorqueCommand",
    "DynamicsTerms", "ContactFormulation",
    "RobustContactWBC", "PriorityContactWBC", "TubeContactWBC",
    "JointEncoderFilter", "BufferedJointEncoderFilter",
    "FixedContactTracker", "estimate_fixed_contact_velocity", "estimate_fixed_contact_position",
    "VelocitySession", "VelocityStep",
    "ContactSpec",
    "HierarchicalWBC", "MinimaxWBC", "HuberWBC", "TaskScalingWBC",
    "ConstrainedWBC", "VelocityConstraint", "IntervalTask",
    "SmoothJointMPC", "MoveBlockingMPC", "StoppingJointMPC", "FeedforwardJointMPC",
    "CrossEntropyMPC", "PathIntegralMPC", "BallObstacle", "ClearanceCost", "BrakingBarrierWBC",
    "TubeJointMPC", "ReachabilityJointMPC", "FrameTrackingMPC", "FramePoint",
    "MinimaxJointMPC", "JointCorridor", "CorridorWBC",
    "FrameTrajectory", "JointTrajectory", "KernelJointPredictor",
    "SparseQuadraticProgram", "SparseJointMPC",
    "TorqueCommandGate", "TorqueControlLoop", "TorqueCycleResult", "TorqueRobotBackend",
    "FixedContactSimulator",
    "JointOrder", "ReorderedController", "ReorderedPlanner",
    "CommandGate", "CycleResult", "ExecutionDeadlineError", "ModelOrderRobotBackend",
    "VelocityControlLoop", "VelocityRobotBackend",
    "ControlResult", "Controller", "JointLimits", "JointMPC", "JointPlan",
    "KinematicWBC", "LinearTask", "OSQPSolver", "PlanResult", "Planner",
    "MPCReferenceManager", "ReferenceUpdate", "QPResult", "QPSolver", "QuadraticProgram", "RobotState", "VelocityCommand",
]
