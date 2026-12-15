"""Exercise native WBC measurements without depending on host timing."""

from types import SimpleNamespace
import time

import numpy as np
import pytest


@pytest.mark.parametrize("integrate", ["python", "native"])
def test_soak_integrates_the_selected_command(monkeypatch, integrate):
    pytest.importorskip("wholebodyx_native")
    from soak_wbc import Case

    case = Case(6, 42, integrate)
    controller = getattr(case, integrate)
    step = controller.step
    commands = []

    def record(*args):
        result = step(*args)
        commands.append(result.command.velocity.copy())
        return result

    monkeypatch.setattr(controller, "step", record)
    for _ in range(4):
        previous = case.state
        case.step()
        np.testing.assert_array_equal(case.state.v, commands[-1])
        np.testing.assert_array_equal(case.state.q, previous.q + case.dt * commands[-1])
    assert case.report["box_solves"] == case.report["steps"] == 4
    assert case.report["max_box_projected_gradient"] <= 1e-9


def test_pacing_waits_once_per_round_and_respects_deadline(tmp_path, monkeypatch):
    pytest.importorskip("wholebodyx_native")
    import soak_wbc

    waits = []
    clock = SimpleNamespace(monotonic=lambda: sum(waits), perf_counter=time.perf_counter,
                            sleep=waits.append)
    monkeypatch.setattr(soak_wbc, "time", clock)
    report = soak_wbc.run(.025, tmp_path / "run.json", [1, 6], 42, paced=True)
    assert waits == pytest.approx([.01, .01, .005])
    assert report["integrate"] == "python"
    assert report["steps"] == 6 and report["pacing_resets"] == 0


def test_benchmark_random_regularization_and_direct_step_counts():
    pytest.importorskip("wholebodyx_native")
    from benchmark_native_validation import benchmark

    report, traces = benchmark([6], 20, workload="random", regularization=1e-6, target_amplitude=2.)
    sample = report["results"][0]
    assert report["regularization"] == 1e-6
    assert sample["box_solves"] == len(traces["6"]) == 20
    assert 0 < sample["max_box_updates"] <= 16
    assert sample["max_projected_gradient"] < 1e-9
    assert sample["p95_us"] <= sample["p99_us"] <= sample["max_us"]
    assert sample["p999_us"] is None
