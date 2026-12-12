import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from control_loop import SafetyAwareCoolingController  # noqa: E402
from tachometer import TachometerMonitor  # noqa: E402


def rollout(sequence):
    cooling = sequence.sum(axis=1)
    return (85.0 - 0.2 * cooling).reshape(-1, 1)


def test_integrated_controller_isolates_faulted_fan_before_mpc():
    monitor = TachometerMonitor(2, fault_debounce=1, recovery_debounce=3)
    controller = SafetyAwareCoolingController(monitor)
    candidates = np.array([
        [[50.0, 50.0], [50.0, 50.0]],
        [[50.0, 0.0], [50.0, 0.0]],
        [[90.0, 0.0], [90.0, 0.0]],
    ])
    result = controller.step(
        [80.0, 80.0],
        [2400.0, 0.0],
        candidates,
        rollout=rollout,
        temperature_limits=[80.0],
        target_temperatures=[70.0],
        fallback_sequence=[[50.0, 50.0], [50.0, 50.0]],
    )

    assert result.faulted_fans == (False, True)
    assert result.fan_command is not None
    assert result.fan_command[1] == 0.0
    assert result.mpc.feasible


def test_integrated_controller_returns_no_action_when_no_safe_sequence_exists():
    controller = SafetyAwareCoolingController(
        TachometerMonitor(1, fault_debounce=1)
    )
    result = controller.step(
        [100.0], [0.0], np.zeros((1, 2, 1)),
        rollout=lambda sequence: np.full((2, 1), 100.0),
        temperature_limits=[80.0],
        target_temperatures=[70.0],
        fallback_sequence=np.zeros((2, 1)),
    )
    assert result.faulted_fans == (True,)
    assert result.fan_command is None
