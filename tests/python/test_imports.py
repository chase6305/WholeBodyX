"""The basic API keeps optional geometry and native loaders out of startup."""

import os
import subprocess
import sys


def test_optional_root_exports_load_on_demand_and_keep_class_identity():
    code = '''
import sys
import osqp
linear_algebra_loaded = "scipy.sparse.linalg" in sys.modules
import wholebodyx as wbx
assert "scipy.spatial" not in sys.modules
assert "wholebodyx.centroidal" not in sys.modules
assert "wholebodyx.sparse_mpc" not in sys.modules
assert "wholebodyx.process_mpc" not in sys.modules
assert "wholebodyx.async_runtime" not in sys.modules
assert "wholebodyx_native" not in sys.modules
assert "pinocchio" not in sys.modules
assert ("scipy.sparse.linalg" in sys.modules) == linear_algebra_loaded
assert set(wbx.__all__) <= set(dir(wbx))
registry = wbx.BackendRegistry()
assert "sparse" in registry.names("planner")
assert "smooth" in registry.names("planner")
assert "hierarchical" in registry.names("controller")
assert "wholebodyx.preview_mpc" not in sys.modules
assert "wholebodyx.reach_mpc" not in sys.modules
assert "wholebodyx.tube_mpc" not in sys.modules
assert "wholebodyx.minimax_mpc" not in sys.modules
assert "wholebodyx.corridor" not in sys.modules
assert "wholebodyx.sampling_mpc" not in sys.modules
assert "wholebodyx.obstacles" not in sys.modules
assert "wholebodyx.barrier_wbc" not in sys.modules
assert "wholebodyx.frame_mpc" not in sys.modules
assert "wholebodyx.points" not in sys.modules
assert "wholebodyx.task_wbc" not in sys.modules
assert "wholebodyx.huber_wbc" not in sys.modules
assert "wholebodyx.prediction" not in sys.modules
assert "wholebodyx.task_scaling" not in sys.modules
assert "wholebodyx.constrained_wbc" not in sys.modules
assert "wholebodyx.interval_task" not in sys.modules
assert "wholebodyx.contact_wbc" not in sys.modules
assert "wholebodyx.sparse_mpc" not in sys.modules
planner = wbx.JointMPC(wbx.JointLimits([-1.], [1.], [1.]), horizon=3)
assert ("scipy.sparse.linalg" in sys.modules) == linear_algebra_loaded
from wholebodyx import ContactSpec, SparseJointMPC, CoMReferenceManager
from wholebodyx.contact import ContactSpec as DirectContact
from wholebodyx.sparse_mpc import SparseJointMPC as DirectMPC
assert ContactSpec is DirectContact is wbx.ContactSpec
from wholebodyx.contact_wbc import RobustContactWBC, PriorityContactWBC, TubeContactWBC
assert RobustContactWBC is wbx.RobustContactWBC
assert PriorityContactWBC is wbx.PriorityContactWBC
assert TubeContactWBC is wbx.TubeContactWBC
assert SparseJointMPC is DirectMPC is wbx.SparseJointMPC
assert CoMReferenceManager is wbx.CoMReferenceManager
from wholebodyx.preview_mpc import SmoothJointMPC
from wholebodyx.prediction import KernelJointPredictor
assert KernelJointPredictor is wbx.KernelJointPredictor
from wholebodyx.reach_mpc import ReachabilityJointMPC
assert ReachabilityJointMPC is wbx.ReachabilityJointMPC
from wholebodyx.minimax_mpc import MinimaxJointMPC
from wholebodyx.corridor import JointCorridor, CorridorWBC
assert MinimaxJointMPC is wbx.MinimaxJointMPC
assert JointCorridor is wbx.JointCorridor and CorridorWBC is wbx.CorridorWBC
from wholebodyx.barrier_wbc import BrakingBarrierWBC
from wholebodyx.obstacles import BallObstacle, ClearanceCost
from wholebodyx.sampling_mpc import CrossEntropyMPC, PathIntegralMPC
assert BrakingBarrierWBC is wbx.BrakingBarrierWBC
assert BallObstacle is wbx.BallObstacle and ClearanceCost is wbx.ClearanceCost
assert CrossEntropyMPC is wbx.CrossEntropyMPC and PathIntegralMPC is wbx.PathIntegralMPC
from wholebodyx.tube_mpc import TubeJointMPC
assert TubeJointMPC is wbx.TubeJointMPC
from wholebodyx.frame_mpc import FrameTrackingMPC
assert FrameTrackingMPC is wbx.FrameTrackingMPC
from wholebodyx.points import FramePoint
assert FramePoint is wbx.FramePoint
from wholebodyx.task_wbc import MinimaxWBC
from wholebodyx.huber_wbc import HuberWBC
from wholebodyx.task_scaling import TaskScalingWBC
assert TaskScalingWBC is wbx.TaskScalingWBC
from wholebodyx.constrained_wbc import ConstrainedWBC, VelocityConstraint
assert ConstrainedWBC is wbx.ConstrainedWBC
assert VelocityConstraint is wbx.VelocityConstraint
from wholebodyx.interval_task import IntervalTask
assert IntervalTask is wbx.IntervalTask
assert HuberWBC is wbx.HuberWBC
assert SmoothJointMPC is wbx.SmoothJointMPC
assert MinimaxWBC is wbx.MinimaxWBC
assert "pinocchio" not in sys.modules
assert "wholebodyx_native" not in sys.modules
try:
    wbx.unknown_export
except AttributeError:
    pass
else:
    raise AssertionError("unknown exports must raise AttributeError")
namespace = {}
exec("from wholebodyx import *", namespace)
assert set(wbx.__all__) <= set(namespace)
'''
    environment = os.environ.copy()
    result = subprocess.run([sys.executable, "-c", code], env=environment,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
